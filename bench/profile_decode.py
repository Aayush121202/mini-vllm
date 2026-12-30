"""Where does a decode step's time go?

Sweeps batch size and context length and splits one decode step into the K/V gather, the
grouped-query expansion that follows it, attention, the MLP, sampling and everything else.

  python bench/profile_decode.py --dtype float16
  python bench/profile_decode.py --batch-sizes 1,8 --contexts 128 --device cpu  # smoke

Two measurements, deliberately kept apart:

* Step time is a synchronized wall clock around ``engine.step()`` with nothing attached,
  so instrumentation cannot inflate it.
* The breakdown comes from separate steps under ``torch.profiler``. Every GPU kernel is
  charged to the nearest labelled range that launched it; kernels outside every range
  are reported as unlabelled, never dropped. "GPU idle" is step time minus the summed
  kernel time: the GPU waiting on Python and kernel launches.

The labels are attached from outside, by wrapping the model's methods for the profiled
steps only, so the library carries no profiling code.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as torch_F
from torch.profiler import ProfilerActivity, profile, record_function
from torch.profiler import schedule as profiler_schedule

import mini_vllm.engine as engine_mod
import mini_vllm.model as model_mod
from mini_vllm import LLMEngine, SamplingParams

# label -> the category it is reported under
CATEGORY = {
    "kv_gather": "gather",
    "gqa_expand": "gqa expand",
    "sdpa": "attention",
    "mlp": "mlp",
    "sampling": "sampling",
    "qkv_proj": "other",
    "o_proj": "other",
    "rope": "other",
    "kv_write": "other",
    "norm": "other",
    "embed": "other",
    "lm_head": "other",
    "attn_metadata": "other",
    "scheduler": "other",
    "unlabelled": "other",
}
HEADLINE = ["gather", "gqa expand", "attention", "mlp", "sampling", "other"]
OTHER_PARTS = [k for k, v in CATEGORY.items() if v == "other"]


# ------------------------------------------------------------------ instrumentation


def _labelled(label, fn):
    def wrapper(*args, **kwargs):
        with record_function(label):
            return fn(*args, **kwargs)

    return wrapper


class _PatchedFunctional:
    """Stands in for ``torch.nn.functional`` inside model.py, wrapping only SDPA."""

    def __init__(self, sdpa):
        self.scaled_dot_product_attention = sdpa

    def __getattr__(self, name):
        return getattr(torch_F, name)


@contextlib.contextmanager
def instrumented(engine: LLMEngine, wrap=_labelled, extra=()):
    """Wrap the model's pieces with ``wrap(label, fn)``; undo it all on exit.

    By default each piece becomes a profiler range. ``extra`` names further
    ``(owner, attribute, label)`` methods to wrap the same way.
    """
    model = engine.runner.model
    cache = engine.runner.cache
    restore = []

    def wrap_forward(module, label):
        module.forward = wrap(label, module.forward)
        restore.append(lambda m=module: delattr(m, "forward"))

    def wrap_attr(owner, name, label):
        own = name in vars(owner)  # a module function, not a method found on the class
        original = getattr(owner, name)
        setattr(owner, name, wrap(label, original))
        restore.append(
            lambda: setattr(owner, name, original) if own else delattr(owner, name)
        )

    try:
        wrap_attr(cache, "gather", "kv_gather")
        wrap_attr(cache, "write", "kv_write")
        wrap_attr(model_mod, "repeat_kv", "gqa_expand")
        # The paged backend's decode attention, counted as attention like SDPA.
        wrap_attr(model_mod, "paged_attention_decode", "sdpa")
        wrap_attr(model_mod, "apply_rotary", "rope")
        wrap_attr(engine_mod, "build_attn_metadata", "attn_metadata")
        wrap_attr(engine.scheduler, "schedule", "scheduler")
        original_f = model_mod.F
        model_mod.F = _PatchedFunctional(wrap("sdpa", torch_F.scaled_dot_product_attention))
        restore.append(lambda: setattr(model_mod, "F", original_f))

        wrap_forward(engine.sampler, "sampling")
        wrap_forward(model.model.embed_tokens, "embed")
        wrap_forward(model.model.rotary, "rope")
        wrap_forward(model.model.norm, "norm")
        wrap_forward(model.lm_head, "lm_head")
        for layer in model.model.layers:
            attn = layer.self_attn
            for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
                wrap_forward(proj, "qkv_proj")
            wrap_forward(attn.o_proj, "o_proj")
            wrap_forward(layer.mlp, "mlp")
            wrap_forward(layer.input_layernorm, "norm")
            wrap_forward(layer.post_attention_layernorm, "norm")
        for owner, name, label in extra:
            if name == "forward":
                wrap_forward(owner, label)
            else:
                wrap_attr(owner, name, label)
        yield
    finally:
        for undo in reversed(restore):
            undo()


# ------------------------------------------------------------------------ attribution


def _label_of(event) -> str:
    """Nearest enclosing labelled range, walking up the CPU call stack."""
    node = event
    while node is not None:
        if node.name in CATEGORY:
            return node.name
        node = node.cpu_parent
    return "unlabelled"


def attribute(events, on_gpu: bool) -> tuple[dict[str, float], float]:
    """Per-label time in microseconds, and the total it should add up to.

    On a GPU this is kernel time, taken from each CPU op's launched kernels. On CPU,
    where there are no kernels, it is each op's self CPU time: good enough to check the
    plumbing locally, not a measurement anyone should quote.
    """
    per_label = {label: 0.0 for label in CATEGORY}
    total = 0.0
    for event in events:
        if on_gpu:
            spent = sum(k.duration for k in getattr(event, "kernels", []) or [])
        else:
            if event.name in CATEGORY:  # a range has no self time of its own
                continue
            spent = event.self_cpu_time_total
        if spent:
            per_label[_label_of(event)] += spent
            total += spent
    return per_label, total


def _self_device_us(averaged) -> float:
    for name in ("self_device_time_total", "self_cuda_time_total"):
        if hasattr(averaged, name):
            return getattr(averaged, name)
    return 0.0


# ---------------------------------------------------------------------------- driver


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def describe(engine: LLMEngine) -> str:
    """Device and dtype; not the KV pool, which is sized per config."""
    runner = engine.runner
    backend = "" if runner.attention_backend == "default" else (
        f", attention {runner.attention_backend}")
    return f"{engine_mod.describe_device(runner.device)}, {runner.dtype}{backend}"


def decode_step(engine: LLMEngine, batch: int) -> None:
    scheduled = {}
    schedule = engine.scheduler.schedule

    def spy():
        out = schedule()
        scheduled["out"] = out
        return out

    engine.scheduler.schedule = spy
    try:
        engine.step()
    finally:
        engine.scheduler.schedule = schedule  # whatever was there, profiler label included
    out = scheduled["out"]
    if out.is_prefill or len(out.requests) != batch:
        raise RuntimeError(
            f"expected a decode over {batch} requests, got "
            f"{'a prefill' if out.is_prefill else f'a decode over {len(out.requests)}'}"
        )


def make_engine(args, batch: int, context: int, steps: int) -> tuple[LLMEngine, int]:
    """An engine with ``batch`` requests prefilled, each one token into decoding.

    Room is left for ``steps`` more decode steps, centred on ``context`` tokens.
    Returns the engine and the prompt length.
    """
    # Centre the measured steps on the nominal context length.
    prompt_len = max(1, context - steps // 2)
    blocks_per_seq = math.ceil((prompt_len + steps + 1) / args.block_size)
    engine = LLMEngine(
        args.model, device=args.device, dtype=args.dtype,
        num_blocks=batch * blocks_per_seq + 8, block_size=args.block_size,
        max_num_seqs=batch, enable_prefix_cache=False,
        cuda_graphs=getattr(args, "cuda_graphs", False),
        attention_backend=getattr(args, "attention_backend", "default"),
    )
    rng = random.Random(args.seed)
    vocab = engine.config.vocab_size
    params = SamplingParams(temperature=0.0, max_tokens=steps + 8, stop_token_ids=[])
    for i in range(batch):
        prompt = [rng.randrange(vocab) for _ in range(prompt_len)]
        engine.add_request(f"p{i}", prompt, params)
    # Fill the cache with back-to-back whole prefills. Left at its defaults the scheduler
    # would decode between chunks, so early requests would spend their token budget, and
    # grow their context, before measurement starts.
    sched = engine.scheduler
    saved = sched.prefill_chunk_tokens, sched.max_consecutive_prefills
    sched.prefill_chunk_tokens, sched.max_consecutive_prefills = None, batch + 1
    while sched.waiting or sched._prefilling is not None:
        engine.step()
    sched.prefill_chunk_tokens, sched.max_consecutive_prefills = saved
    generated = [r.num_tokens - r.num_prompt_tokens for r in sched.running]
    if len(generated) != batch or any(g != 1 for g in generated):
        raise RuntimeError("cache fill did not leave every request with exactly one token")
    graphs = engine.runner.graphs
    if graphs is not None:
        # Capture every bucket the measured steps will touch now, so none lands in a
        # timed step. A decode at context c covers c + 1 tokens.
        graphs.capture([batch], range(prompt_len + 1, prompt_len + steps + 2))
    return engine, prompt_len


def profile_config(args, batch: int, context: int, trace_dir: Path | None) -> dict:
    # +1: the profiler's own warm-up step, which is recorded and thrown away.
    steps = args.warmup + args.steps + args.profile_steps + 1
    engine, prompt_len = make_engine(args, batch, context, steps)
    device = engine.runner.device
    for _ in range(args.warmup):
        decode_step(engine, batch)

    sync(device)
    if device.type == "cuda":
        baseline_mem = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    wall = []
    for _ in range(args.steps):
        sync(device)
        t0 = time.perf_counter()
        decode_step(engine, batch)
        sync(device)
        wall.append((time.perf_counter() - t0) * 1e6)
    peak_extra = (
        (torch.cuda.max_memory_allocated(device) - baseline_mem) / 2**20
        if device.type == "cuda" else float("nan")
    )

    on_gpu = device.type == "cuda"
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if on_gpu else [])
    # One discarded warm-up step: the first recorded step pays the profiler's start-up.
    when = profiler_schedule(wait=0, warmup=1, active=args.profile_steps, repeat=1)
    with instrumented(engine), profile(activities=activities, schedule=when) as prof:
        for _ in range(args.profile_steps + 1):
            decode_step(engine, batch)
            sync(device)
            prof.step()
    per_label, busy = attribute(prof.events(), on_gpu)
    graphs = engine.runner.graphs
    if on_gpu and busy == 0 and graphs is None:
        raise RuntimeError("profiler recorded no CUDA kernels; attribution would be empty")
    if trace_dir is not None:
        prof.export_chrome_trace(str(trace_dir / f"decode_b{batch}_l{context}.json"))
    top = sorted(
        ((e.key, _self_device_us(e) if on_gpu else e.self_cpu_time_total)
         for e in prof.key_averages()),
        key=lambda kv: -kv[1],
    )[:8]

    n = args.profile_steps
    step_us = statistics.median(wall)
    result = {
        "batch": batch,
        "context": context,
        "context_range": [prompt_len, prompt_len + steps],
        "device": describe(engine),
        "step_us": step_us,
        "step_us_min": min(wall),
        "step_us_max": max(wall),
        "busy_us": busy / n,
        "per_label_us": {k: v / n for k, v in per_label.items()},
        "peak_extra_mib": peak_extra,
        "top_ops": [[name, t / n] for name, t in top],
        "timing": "gpu kernels" if on_gpu else "cpu self time (plumbing check only)",
        "cuda_graphs": graphs is not None,
    }
    if graphs is not None:
        st = graphs.stats
        result["graphs"] = {
            "captures": st.captures,
            "capture_seconds": st.capture_seconds,
            "buckets": sorted(st.buckets),
            "padded_row_share": st.padded_rows / max(1, st.real_rows + st.padded_rows),
            "padded_block_share": st.padded_blocks / max(1, st.real_blocks + st.padded_blocks),
        }
    del engine
    if on_gpu:
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------- report


def categories(r: dict) -> dict[str, float]:
    out = dict.fromkeys(HEADLINE, 0.0)
    for label, us in r["per_label_us"].items():
        out[CATEGORY[label]] += us
    return out


def graph_report(results: list[dict]) -> str:
    """Graph replays run no Python, so the labelled ranges never fire: only totals."""
    lines = [
        f"{results[0]['device']}; CUDA-graph decode; timing: {results[0]['timing']}",
        "",
        "Milliseconds per decode step. Kernel busy is all kernels the profiler saw during",
        "replay (0 if it records none inside graphs); GPU idle is step minus busy.",
        "",
        (
            "| batch | context | step | tok/s | kernel busy | GPU idle "
            "| bucket (batch x blocks) | padded keys | peak extra |"
        ),
        "|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in results:
        step, busy, g = r["step_us"], r["busy_us"], r["graphs"]
        buckets = ", ".join(f"{b}x{c}" for b, c in g["buckets"])
        lines.append(
            f"| {r['batch']} | {r['context']} | {step / 1000:.2f} | "
            f"{r['batch'] / (step / 1e6):.0f} | {busy / 1000:.2f} ({100 * busy / step:.0f}%) | "
            f"{max(0.0, step - busy) / 1000:.2f} | {buckets} | "
            f"{100 * g['padded_block_share']:.0f}% | {r['peak_extra_mib']:.0f} MiB |"
        )
    lines += ["", "Spread (min-max ms) and captures:", ""]
    for r in results:
        g = r["graphs"]
        lines.append(
            f"- b{r['batch']} l{r['context']}: {r['step_us_min'] / 1000:.2f}-"
            f"{r['step_us_max'] / 1000:.2f} ms; {g['captures']} capture(s), "
            f"{g['capture_seconds']:.2f} s"
        )
    return "\n".join(lines)


def report(results: list[dict]) -> str:
    if results[0].get("cuda_graphs"):
        return graph_report(results)
    lines = [
        f"{results[0]['device']}; timing: {results[0]['timing']}",
        "",
        "Milliseconds per decode step, and each part's share of the step. Step time is the",
        "median synchronized wall clock; the parts are profiled kernel time.",
        "",
        (
            "| batch | context | step | tok/s | gather | gqa expand | attention | mlp "
            "| sampling | other | GPU idle | dense K/V copy | peak extra |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        step = r["step_us"]
        c = categories(r)
        idle = max(0.0, step - r["busy_us"])

        def cell(us, step=step):
            return f"{us / 1000:.2f} ({100 * us / step:.0f}%)"

        lines.append(
            f"| {r['batch']} | {r['context']} | {step / 1000:.2f} | "
            f"{r['batch'] / (step / 1e6):.0f} | "
            + " | ".join(cell(c[k]) for k in HEADLINE)
            + f" | {cell(idle)} | {cell(c['gather'] + c['gqa expand'])} | "
            f"{r['peak_extra_mib']:.0f} MiB |"
        )
    lines += [
        "",
        "'other', split up (ms per step):",
        "",
        "| batch | context | " + " | ".join(OTHER_PARTS) + " |",
        "|---:|---:|" + "---:|" * len(OTHER_PARTS),
    ]
    for r in results:
        lines.append(
            f"| {r['batch']} | {r['context']} | "
            + " | ".join(f"{r['per_label_us'][k] / 1000:.2f}" for k in OTHER_PARTS)
            + " |"
        )
    lines += ["", "Step-time spread (min-max ms) and top ops by self time:", ""]
    for r in results:
        ops = ", ".join(f"{name} {us / 1000:.2f}" for name, us in r["top_ops"][:5])
        lines.append(
            f"- b{r['batch']} l{r['context']} (context {r['context_range'][0]}-"
            f"{r['context_range'][1]}): {r['step_us_min'] / 1000:.2f}-"
            f"{r['step_us_max'] / 1000:.2f} ms; {ops}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--batch-sizes", default="1,8,16,32")
    parser.add_argument("--contexts", default="128,512,2048")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10, help="timed steps per config")
    parser.add_argument("--profile-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="directory for results.json and traces")
    parser.add_argument("--cuda-graphs", action="store_true", help="replay decodes as graphs")
    parser.add_argument("--attention-backend", choices=["default", "cudnn", "paged"], default="default")
    args = parser.parse_args()

    out = Path(args.out) if args.out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    results = []
    for batch in (int(b) for b in args.batch_sizes.split(",")):
        for context in (int(c) for c in args.contexts.split(",")):
            r = profile_config(args, batch, context, out)
            results.append(r)
            print(f"b{batch} l{context}: step {r['step_us'] / 1000:.2f} ms", flush=True)
            if out is not None:
                (out / "results.json").write_text(json.dumps(results, indent=1))
    print()
    print(report(results))


if __name__ == "__main__":
    main()
