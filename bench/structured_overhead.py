"""What structured output costs per decode step.

At each batch size, the same requests run three ways: unconstrained; under a JSON-schema
grammar with the UTF-8 guard (what the server does); and under the grammar alone, so the
guard's own cost is the difference. The order rotates per trial. The schema is an array of
digits with ``minItems`` above what ``--max-tokens`` can reach, so no constrained request
can finish early and both runs decode the same number of steps. Reported per run: the
median decode step (host and, on CUDA, GPU time), the median host time filling token
masks (the guard's AND included), and TPOT. Compile time is measured separately, cold
and from the cache, and so is building the guard's tables.

    python bench/structured_overhead.py --dtype float16 --cuda-graphs --out results/structured
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from mini_vllm.cuda_graphs import batch_bucket, context_bucket
from mini_vllm.engine import LLMEngine
from mini_vllm.request import SamplingParams

SCHEMA_FORMAT = {"type": "json_schema", "json_schema": {"name": "digits", "schema": {
    "type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 9},
    "minItems": 10_000,
}}}


def build_engine(args, backend: str) -> LLMEngine:
    return LLMEngine(
        args.model, device=args.device, dtype=args.dtype, num_blocks=args.num_blocks,
        max_num_seqs=max(args.batch_sizes), enable_prefix_cache=False,
        cuda_graphs=args.cuda_graphs, attention_backend=backend,
    )


def warm_up(engine: LLMEngine, args) -> None:
    run(engine, args, max(args.batch_sizes), constrained=True, max_tokens=4)
    graphs = engine.runner.graphs
    if graphs is not None:
        block = engine.scheduler.block_size
        hi = -(-(args.prompt_tokens + args.max_tokens) // block)
        blocks = sorted({context_bucket(b) for b in range(1, hi + 1)})
        batches = sorted({batch_bucket(n) for n in range(1, max(args.batch_sizes) + 1)})
        graphs.capture(batches, [b * block for b in blocks])


# (constrained, utf8_guard) per mode.
MODES = ((False, False), (True, True), (True, False))


def run(engine: LLMEngine, args, batch: int, *, constrained: bool, utf8_guard: bool = True,
        max_tokens=None) -> dict:
    max_tokens = max_tokens or args.max_tokens
    cuda = engine.runner.device.type == "cuda"
    grammar = engine.grammars.get(SCHEMA_FORMAT) if constrained else None
    vocab = engine.config.vocab_size
    for i in range(batch):
        prompt = [(31 * i + 7 * j + 11) % vocab for j in range(args.prompt_tokens)]
        params = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop_token_ids=[])
        engine.add_request(f"r{i}", prompt, params, grammar)
        if not utf8_guard:
            engine.scheduler.waiting[-1].utf8_state = None  # the grammar alone

    fills: list[float] = []
    engine.on_mask_fill = fills.append
    steps, first, last, counts = [], {}, {}, {}
    start = time.perf_counter()
    while engine.has_unfinished_requests():
        events = None
        if cuda:
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record()
        t0 = time.perf_counter()
        outputs = engine.step()
        host = time.perf_counter() - t0
        if events is not None:
            events[1].record()
        now = time.perf_counter() - start
        if len(outputs) == batch:  # a decode step over the whole batch
            steps.append((host, events))
        for out in outputs:
            first.setdefault(out.request_id, now)
            last[out.request_id] = now
            counts[out.request_id] = counts.get(out.request_id, 0) + len(out.new_token_ids)
            if out.finish_reason not in (None, "length"):
                raise RuntimeError(f"{out.request_id} ended with {out.finish_reason}")
    engine.on_mask_fill = None
    if cuda:
        torch.cuda.synchronize()
    host_ms = [h * 1000 for h, _ in steps]
    gpu_ms = [a.elapsed_time(b) for _, (a, b) in steps] if cuda else []
    tpot = [(last[r] - first[r]) / max(1, counts[r] - 1) * 1000 for r in first]
    return {
        "batch": batch, "constrained": constrained, "utf8_guard": constrained and utf8_guard,
        "decode_steps": len(steps),
        "step_host_ms_p50": statistics.median(host_ms) if host_ms else float("nan"),
        "step_gpu_ms_p50": statistics.median(gpu_ms) if gpu_ms else None,
        "mask_fill_ms_p50": statistics.median(fills) * 1000 if fills else 0.0,
        "tpot_ms_p50": statistics.median(tpot),
        "output_tokens": sum(counts.values()),
    }


def compile_times(engine: LLMEngine) -> dict:
    grammars = engine.grammars
    grammars.clear()
    t0 = time.perf_counter()
    grammars.get(SCHEMA_FORMAT)
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    grammars.get(SCHEMA_FORMAT)
    return {"compile_cold_ms": cold * 1000, "cache_hit_ms": (time.perf_counter() - t0) * 1000,
            "utf8_guard_build_ms": grammars.utf8_build_seconds * 1000}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--backends", nargs="+", default=["default"])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--num-blocks", type=int, default=1024)
    p.add_argument("--cuda-graphs", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = []
    for backend in args.backends:
        engine = build_engine(args, backend)
        warm_up(engine, args)
        compiled = compile_times(engine)
        print(f"{backend}: {json.dumps(compiled)}", flush=True)
        for trial in range(args.trials):
            for batch in args.batch_sizes:
                shift = (trial + batch) % len(MODES)
                for constrained, guard in MODES[shift:] + MODES[:shift]:
                    row = run(engine, args, batch, constrained=constrained, utf8_guard=guard)
                    row.update(backend=backend, trial=trial, **compiled)
                    results.append(row)
                    print(json.dumps(row), flush=True)
    (args.out / "structured_overhead.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()},
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(args.device),
        "torch": torch.__version__, "results": results,
    }, indent=1))


if __name__ == "__main__":
    main()
