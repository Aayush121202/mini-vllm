"""Where a constrained decode step's extra time goes.

For each configuration, the same batch decodes constrained (every request under a
JSON-schema grammar with the UTF-8 guard) and unconstrained. Each decode step is split
with CUDA events and host timers, without changing the engine (the pieces are wrapped):

    forward      ev_fwd: recorded when runner.execute returns (completes at forward end)
    mask fill    host time of _fill_token_masks; whether the forward was still running
                 on the GPU when it ended; and the fill time NOT hidden behind the
                 forward, elapsed(ev_fwd, event recorded at fill end)
    sampler      host time of Sampler.forward; GPU span of apply_token_mask (from the
                 event before it to the event after it) and the gap from the forward's
                 end to that first event
    accept       host time of _advance_grammar (xgrammar accept + the UTF-8 guard)

With --trace, also a torch.profiler Chrome trace of a few steps per configuration.

    python bench/profile_structured.py --dtype float16 --cuda-graphs --backends default paged \\
        --batch-sizes 8 32 --trace --out results/profile_structured
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mini_vllm
import mini_vllm.sampler as sampler_mod
from bench.structured_overhead import SCHEMA_FORMAT, build_engine, warm_up
from mini_vllm import structured
from mini_vllm.engine import LLMEngine
from mini_vllm.request import SamplingParams


class Probe:
    """Wraps the engine's pieces; collects one record per step."""

    def __init__(self, engine: LLMEngine) -> None:
        self.engine = engine
        self.cuda = engine.runner.device.type == "cuda"
        self.step: dict = {}
        self.records: list[dict] = []
        runner, eng = engine.runner, engine
        execute, fill, advance = runner.execute, eng._fill_token_masks, eng._advance_grammar
        sample, apply = eng.sampler.forward, sampler_mod.apply_token_mask

        def event():
            if not self.cuda:
                return None
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e

        def w_execute(*a, **k):
            out = execute(*a, **k)
            self.step["ev_fwd"] = event()
            return out

        def w_fill(*a, **k):
            t0 = time.perf_counter()
            out = fill(*a, **k)
            if out is None:  # nothing constrained this step: no mask was filled
                return out
            self.step["fill_s"] = time.perf_counter() - t0
            ev_fwd = self.step.get("ev_fwd")
            if ev_fwd is not None:
                self.step["fwd_running_at_fill_end"] = not ev_fwd.query()
                self.step["ev_fill"] = event()
            return out

        def w_sample(*a, **k):
            t0 = time.perf_counter()
            out = sample(*a, **k)
            self.step["sampler_s"] = time.perf_counter() - t0
            return out

        def w_apply(*a, **k):
            self.step["ev_mask0"] = event()
            out = apply(*a, **k)
            self.step["ev_mask1"] = event()
            return out

        def w_advance(*a, **k):
            t0 = time.perf_counter()
            out = advance(*a, **k)
            self.step["advance_s"] = self.step.get("advance_s", 0.0) + time.perf_counter() - t0
            return out

        runner.execute, eng._fill_token_masks, eng._advance_grammar = w_execute, w_fill, w_advance
        eng.sampler.forward = w_sample
        sampler_mod.apply_token_mask = w_apply

    def run_step(self, batch: int) -> bool:
        self.step = {}
        t0 = time.perf_counter()
        outputs = self.engine.step()
        self.step["step_s"] = time.perf_counter() - t0
        if len(outputs) == batch:  # a decode step over the whole batch
            self.records.append(self.step)
        return bool(outputs)

    def summary(self) -> dict:
        if self.cuda:
            torch.cuda.synchronize()

        def ms(a, b):
            return a.elapsed_time(b) if a is not None and b is not None else None

        rows = []
        for s in self.records:
            rows.append({
                "step_ms": s["step_s"] * 1000,
                "fill_ms": s.get("fill_s", 0.0) * 1000,
                "fill_unhidden_ms": ms(s.get("ev_fwd"), s.get("ev_fill")),
                "fwd_running_at_fill_end": s.get("fwd_running_at_fill_end"),
                "sampler_host_ms": s.get("sampler_s", 0.0) * 1000,
                "fwd_end_to_mask_start_ms": ms(s.get("ev_fwd"), s.get("ev_mask0")),
                "mask_gpu_span_ms": ms(s.get("ev_mask0"), s.get("ev_mask1")),
                "advance_ms": s.get("advance_s", 0.0) * 1000,
            })

        def med(key):
            values = [r[key] for r in rows if r[key] is not None]
            return statistics.median(values) if values else None

        flags = [r["fwd_running_at_fill_end"] for r in rows
                 if r["fwd_running_at_fill_end"] is not None]
        out = {key: med(key) for key in rows[0] if key != "fwd_running_at_fill_end"}
        out["fill_hidden_frac"] = sum(flags) / len(flags) if flags else None
        out["decode_steps"] = len(rows)
        return out


def run(engine: LLMEngine, probe: Probe, args, batch: int, constrained: bool,
        trace_path: Path | None) -> dict:
    grammar = engine.grammars.get(SCHEMA_FORMAT) if constrained else None
    vocab = engine.config.vocab_size
    for i in range(batch):
        prompt = [(31 * i + 7 * j + 11) % vocab for j in range(args.prompt_tokens)]
        engine.add_request(f"r{i}", prompt, SamplingParams(max_tokens=args.max_tokens,
                                                           stop_token_ids=[]), grammar)
    probe.records = []
    profiler = None
    steps = 0
    while engine.has_unfinished_requests():
        if trace_path is not None and steps == args.trace_after:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if probe.cuda:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            profiler = torch.profiler.profile(activities=activities)
            profiler.__enter__()
        probe.run_step(batch)
        steps += 1
        if profiler is not None and steps == args.trace_after + args.trace_steps:
            profiler.__exit__(None, None, None)
            profiler.export_chrome_trace(str(trace_path))
            table = profiler.key_averages().table(
                sort_by="cuda_time_total" if probe.cuda else "cpu_time_total", row_limit=30)
            trace_path.with_suffix(".txt").write_text(table)
            profiler = None
    row = probe.summary()
    row.update(batch=batch, constrained=constrained)
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--backends", nargs="+", default=["default"])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[8, 32])
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--num-blocks", type=int, default=1024)
    p.add_argument("--cuda-graphs", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--trace-after", type=int, default=20)
    p.add_argument("--trace-steps", type=int, default=5)
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    imported = {"mini_vllm": mini_vllm.__file__, "structured": structured.__file__,
                "lookup_unpack": hasattr(structured, "_blocked_table")}
    print(json.dumps({"imported": imported}), flush=True)
    rows = []
    for backend in args.backends:
        engine = build_engine(args, backend)
        warm_up(engine, args)
        probe = Probe(engine)
        for batch in args.batch_sizes:
            for constrained in (False, True):
                name = f"{args.label}_{backend}_b{batch}_{'c' if constrained else 'u'}"
                trace = args.out / f"{name}.json" if args.trace else None
                row = run(engine, probe, args, batch, constrained, trace)
                row.update(backend=backend, label=args.label)
                rows.append(row)
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in row.items()}), flush=True)
    (args.out / f"{args.label or 'profile'}_structured.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()}, "imported": imported,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(args.device),
        "torch": torch.__version__, "results": rows,
    }, indent=1))


if __name__ == "__main__":
    main()
