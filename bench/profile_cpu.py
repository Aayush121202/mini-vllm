"""Where does the CPU spend a decode step?

The GPU profile (profile_decode.py) found the GPU idle for most of a small decode step.
This script looks at the other side: what the host thread is doing for those
milliseconds.

  python bench/profile_cpu.py --dtype float16
  python bench/profile_cpu.py --device cpu --configs 2x32  # smoke

Two measurements, each covering what the other cannot:

* Timers. Every Python piece of a step is wrapped in a ``perf_counter_ns`` timer and
  charged its *self* time (its own time minus that of the wrapped pieces it calls), so
  the parts add up to the step. The sampler's result is wrapped so that ``.tolist()``,
  where the host first needs a value from the device, is timed on its own: that part is
  the host waiting for the GPU, not CPU work. The wraps cost something, so the step is
  also timed without them; both are reported.
* torch.profiler, recording the CPU side and the CUDA runtime. It splits each part into
  Python in our code, ATen dispatch, and CUDA runtime calls such as kernel launches, and
  counts ops and launches. It inflates CPU time badly, so its milliseconds are only good
  for proportions; quote the timers' milliseconds.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from torch.profiler import schedule as profiler_schedule

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_decode import (
    CATEGORY,
    decode_step,
    describe,
    instrumented,
    make_engine,
    sync,
)

WAIT = "wait for GPU (tolist)"

# What each timer label covers, beyond the labels profile_decode.py already uses.
EXTRA = {
    "engine step": "engine.step outside everything below: batch and table assembly, "
                   "appending tokens, stop checks, outputs",
    "execute": "ModelRunner.execute outside metadata and the model: the input_ids tensor",
    "model": "the model's own forward around the decoder stack and lm_head",
    "decoder stack": "the loop over layers",
    "layer": "a decoder layer outside its attention, MLP and norms: the residual adds",
    "attention": "an attention block outside the labelled pieces: reshapes, transposes",
    "graph run": "with --cuda-graphs: packing the step's inputs, one copy to the GPU, "
                 "the replay call, and cloning the logits",
    WAIT: "sampled.tolist(): the host blocked until the GPU finishes the step",
}


# ----------------------------------------------------------------------------- timers


class Timers:
    """Self time per label, from nested wall-clock timers on the host thread."""

    def __init__(self) -> None:
        self.self_ns: dict[str, int] = defaultdict(int)
        self.calls: dict[str, int] = defaultdict(int)
        self._children: list[int] = []  # time spent in timed children, per open timer

    def reset(self) -> None:
        self.self_ns.clear()
        self.calls.clear()

    def wrap(self, label, fn):
        def timed(*args, **kwargs):
            self._children.append(0)
            t0 = time.perf_counter_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                spent = time.perf_counter_ns() - t0
                children = self._children.pop()
                self.self_ns[label] += spent - children
                self.calls[label] += 1
                if self._children:
                    self._children[-1] += spent

        return timed


class _TimedTolist:
    """Stands in for the sampler's output so that ``.tolist()`` can be timed."""

    def __init__(self, tensor, tolist):
        self._tensor = tensor
        self.tolist = tolist

    def __getattr__(self, name):
        return getattr(self._tensor, name)


def _structure(engine):
    """The methods that hold the timed pieces together, as (owner, attribute, label)."""
    model = engine.runner.model
    out = [
        (engine, "step", "engine step"),
        (engine.runner, "execute", "execute"),
        (model, "forward", "model"),
        (model.model, "forward", "decoder stack"),
    ]
    for layer in model.model.layers:
        out.append((layer, "forward", "layer"))
        out.append((layer.self_attn, "forward", "attention"))
    if engine.runner.graphs is not None:
        out.append((engine.runner.graphs, "run", "graph run"))
    return out


def timed_sampler(engine, wrap):
    """The sampler, returning an output whose ``.tolist()`` is timed as the GPU wait."""
    forward = engine.sampler.forward

    def sample(*args, **kwargs):
        out = forward(*args, **kwargs)
        return _TimedTolist(out, wrap(WAIT, out.tolist))

    return sample


# --------------------------------------------------------------------- profiler split


def _is_runtime(name: str) -> bool:
    return name.startswith(("cuda", "cu", "nccl"))


def _label_of(event) -> str:
    node = event.cpu_parent
    while node is not None:
        if node.name in CATEGORY:
            return node.name
        node = node.cpu_parent
    return "unlabelled"


def split_profile(events, steps: int) -> dict:
    """Self CPU time under the profiled steps, by label and by kind, per step."""
    kinds = ("python", "aten", "runtime")
    by_label = defaultdict(lambda: dict.fromkeys(kinds, 0.0))
    runtime_calls = defaultdict(lambda: [0, 0.0])
    aten_ops = defaultdict(lambda: [0, 0.0])
    step_us = 0.0
    launches = 0
    top_level_ops = 0
    for e in events:
        if e.name.startswith("ProfilerStep"):
            step_us += e.cpu_time_total
            by_label["unlabelled"]["python"] += e.self_cpu_time_total
            continue
        self_us = e.self_cpu_time_total
        if e.name in CATEGORY:  # a labelled range: its self time is our Python
            by_label[e.name]["python"] += self_us
            continue
        if e.cpu_parent is None:
            continue  # outside every profiled step
        label = _label_of(e)
        if _is_runtime(e.name):
            by_label[label]["runtime"] += self_us
            runtime_calls[e.name][0] += 1
            runtime_calls[e.name][1] += self_us
            launches += "LaunchKernel" in e.name
        else:
            by_label[label]["aten"] += self_us
            aten_ops[e.name][0] += 1
            aten_ops[e.name][1] += self_us
            parent = e.cpu_parent
            top_level_ops += parent is None or parent.name in CATEGORY or (
                parent.name.startswith("ProfilerStep")
            )

    def per_step(table):
        return {k: [n / steps, us / steps] for k, (n, us) in table.items()}

    accounted = sum(sum(v.values()) for v in by_label.values())
    return {
        "step_us": step_us / steps,
        "accounted_us": accounted / steps,
        "by_label_us": {k: {kk: vv / steps for kk, vv in v.items()} for k, v in by_label.items()},
        "runtime_calls": per_step(runtime_calls),
        "aten_ops": per_step(aten_ops),
        "launches": launches / steps,
        "top_level_ops": top_level_ops / steps,
    }


# ---------------------------------------------------------------------------- driver


def timed_steps(engine, batch, n, device) -> list[float]:
    wall = []
    for _ in range(n):
        sync(device)
        t0 = time.perf_counter()
        decode_step(engine, batch)
        sync(device)
        wall.append((time.perf_counter() - t0) * 1e6)
    return wall


def profile_config(args, batch: int, context: int, trace_dir: Path | None) -> dict:
    steps = args.warmup + 2 * args.steps + args.profile_steps + 1
    engine, prompt_len = make_engine(args, batch, context, steps)
    device = engine.runner.device
    for _ in range(args.warmup):
        decode_step(engine, batch)

    # Timed and untimed steps alternate, so drift hits both alike. The wraps go on and
    # come off around each timed step, outside its clock.
    plain, timed = [], []
    timers = Timers()
    per_step_self = []
    for _ in range(args.steps):
        with instrumented(engine, wrap=timers.wrap, extra=_structure(engine)):
            labelled_forward = engine.sampler.forward
            engine.sampler.forward = timed_sampler(engine, timers.wrap)
            try:
                timers.reset()
                timed += timed_steps(engine, batch, 1, device)
                per_step_self.append(dict(timers.self_ns))
            finally:
                engine.sampler.forward = labelled_forward  # instrumented() removes it
        plain += timed_steps(engine, batch, 1, device)
    calls = dict(timers.calls)  # the last timed step's; every decode step makes the same calls

    labels = sorted({k for s in per_step_self for k in s})
    timer_us = {k: statistics.median(s.get(k, 0) for s in per_step_self) / 1000 for k in labels}

    on_gpu = device.type == "cuda"
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if on_gpu else [])
    when = profiler_schedule(wait=0, warmup=1, active=args.profile_steps, repeat=1)
    with instrumented(engine), profile(activities=activities, schedule=when) as prof:
        for _ in range(args.profile_steps + 1):
            decode_step(engine, batch)
            sync(device)
            prof.step()
    split = split_profile(prof.events(), args.profile_steps)
    if trace_dir is not None:
        prof.export_chrome_trace(str(trace_dir / f"cpu_b{batch}_l{context}.json"))

    result = {
        "batch": batch,
        "context": context,
        "context_range": [prompt_len, prompt_len + steps],
        "device": describe(engine),
        "cuda_graphs": engine.runner.graphs is not None,
        "plain_step_us": statistics.median(plain),
        "plain_step_us_range": [min(plain), max(plain)],
        "timed_step_us": statistics.median(timed),
        # Per step, paired: each step's parts summed, and that step's wall time.
        "timed_steps_us": timed,
        "timer_sums_us": [sum(step.values()) / 1000 for step in per_step_self],
        "timer_self_us": timer_us,
        "timer_calls_per_step": calls,
        "profiler": split,
    }
    del engine
    if on_gpu:
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------- report


def report(results: list[dict], cpu_name: str) -> str:
    heads = [f"b{r['batch']} l{r['context']}" for r in results]
    mode = "CUDA-graph decode" if results[0].get("cuda_graphs") else "eager decode"
    lines = [
        f"{results[0]['device']}, {mode}; host CPU: {cpu_name}",
        "",
        "Host-side self time per decode step, from wall-clock timers (median over steps).",
        "'wait for GPU' is the host blocked in .tolist(); everything else is CPU work.",
        "",
        "| step | " + " | ".join(heads) + " |",
        "|---|" + "---:|" * len(results),
        "| untimed step (median, min-max) | " + " | ".join(
            f"{r['plain_step_us'] / 1000:.2f} ({r['plain_step_us_range'][0] / 1000:.2f}-"
            f"{r['plain_step_us_range'][1] / 1000:.2f})" for r in results) + " |",
        "| with timers | " + " | ".join(
            f"{r['timed_step_us'] / 1000:.2f}" for r in results) + " |",
        "| sum of timed parts (median over steps) | " + " | ".join(
            f"{statistics.median(r['timer_sums_us']) / 1000:.2f}" for r in results) + " |",
        "",
        "| part | calls/step | " + " | ".join(heads) + " |",
        "|---|---:|" + "---:|" * len(results),
    ]
    labels = sorted(
        {k for r in results for k in r["timer_self_us"]},
        key=lambda k: -max(r["timer_self_us"].get(k, 0) for r in results),
    )
    for label in labels:
        cells = []
        for r in results:
            us = r["timer_self_us"].get(label, 0.0)
            cells.append(f"{us / 1000:.2f} ({100 * us / r['timed_step_us']:.0f}%)")
        calls = results[0]["timer_calls_per_step"].get(label, 0)
        lines.append(f"| {label} | {calls:.0f} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "torch.profiler, CPU side (inflated by the profiler; use for proportions and counts):",
        "",
        "| | " + " | ".join(heads) + " |",
        "|---|" + "---:|" * len(results),
    ]

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(r["profiler"], r) for r in results) + " |")

    def share(p, kind):
        total = sum(v[kind] for v in p["by_label_us"].values())
        return f"{total / 1000:.2f} ({100 * total / p['step_us']:.0f}%)"

    row("profiled step, ms", lambda p, r: f"{p['step_us'] / 1000:.2f}")
    row("self time accounted, ms", lambda p, r: f"{p['accounted_us'] / 1000:.2f}")
    row("Python in our code, ms", lambda p, r: share(p, "python"))
    row("ATen dispatch and CPU op work, ms", lambda p, r: share(p, "aten"))
    row("CUDA runtime calls, ms", lambda p, r: share(p, "runtime"))
    row("ATen ops per step (top level)", lambda p, r: f"{p['top_level_ops']:.0f}")
    row("kernel launches per step", lambda p, r: f"{p['launches']:.0f}")
    row("untimed step per kernel launch, us", lambda p, r: (
        f"{r['plain_step_us'] / p['launches']:.1f}" if p["launches"] else "-"))

    for r in results:
        p = r["profiler"]
        lines += [
            "",
            f"b{r['batch']} l{r['context']}: profiler self time by part, ms per step",
            "",
            "| part | Python | ATen | runtime |",
            "|---|---:|---:|---:|",
        ]
        for label, v in sorted(p["by_label_us"].items(), key=lambda kv: -sum(kv[1].values())):
            lines.append(
                f"| {label} | {v['python'] / 1000:.2f} | {v['aten'] / 1000:.2f} | "
                f"{v['runtime'] / 1000:.2f} |"
            )
        calls = sorted(p["runtime_calls"].items(), key=lambda kv: -kv[1][1])[:6]
        ops = sorted(p["aten_ops"].items(), key=lambda kv: -kv[1][1])[:10]
        listed = ", ".join(f"{name} x{n:.0f} {us / 1000:.2f} ms" for name, (n, us) in calls)
        lines += ["", "CUDA runtime calls per step: " + (listed or "none")]
        lines += ["", "Top ATen ops by self CPU per step: " + ", ".join(
            f"{name} x{n:.0f} {us / 1000:.2f} ms" for name, (n, us) in ops)]
    lines += ["", "What the extra parts cover:", ""]
    lines += [f"- {k}: {v}" for k, v in EXTRA.items()]
    return "\n".join(lines)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform

    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--configs", default="1x128,32x2048", help="batch x context, ...")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30, help="timed steps, each way")
    parser.add_argument("--profile-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="directory for results.json and traces")
    parser.add_argument("--cuda-graphs", action="store_true", help="replay decodes as graphs")
    args = parser.parse_args()

    out = Path(args.out) if args.out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in args.configs.split(","):
        batch, context = (int(x) for x in spec.split("x"))
        r = profile_config(args, batch, context, out)
        results.append(r)
        print(
            f"b{batch} l{context}: untimed {r['plain_step_us'] / 1000:.2f} ms, "
            f"timed {r['timed_step_us'] / 1000:.2f} ms", flush=True,
        )
        if out is not None:
            (out / "cpu_results.json").write_text(json.dumps(results, indent=1))
    print()
    print(report(results, cpu_model()))


if __name__ == "__main__":
    main()
