"""Long-context serving: default, cuDNN and paged attention under Poisson arrivals.

Every request has a prompt of 1,500-3,000 tokens (exact token counts) and 64-256 output
tokens. One process holds one engine per backend, all with CUDA graphs and 512-token
chunked prefill. Each trial runs every rate, and at each rate the backends in a rotating
order, so drift over the run lands on all of them alike. Every backend sees the same
prompts, output lengths and arrival pattern.

Before timing, each engine is warmed up and records the CUDA graph for every
(batch, context) bucket the workload can reach. Each run records how many graphs were
recorded and how many requests were preempted while it was timed. Both should be zero.
TTFT counts from each request's scheduled arrival, so time spent waiting for a running
step to finish is included.

Per run it keeps every request's times and a log of every engine step, and writes one
JSON file per run as soon as it finishes:

    python bench/long_context_serving.py --dtype float16 --out results/long_context
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.benchmark import make_lengths, make_prompt, percentile
from mini_vllm import LLMEngine, SamplingParams
from mini_vllm.cuda_graphs import batch_bucket, context_bucket

BACKENDS = ("default", "cudnn", "paged")


# ------------------------------------------------------------------ workload


def make_prompt_ids(rng: random.Random, length: int, encode) -> list[int]:
    """Exactly ``length`` token ids of word-list text."""
    ids: list[int] = []
    while len(ids) < length:
        ids += encode(" " + make_prompt(rng, length - len(ids)))
    return ids[:length]


def make_workload(args, encode, seed: int) -> list[dict]:
    """Requests for one trial. Arrival gaps are for rate 1; ``run`` divides by the rate,
    so every rate sees the same prompts in the same relative pattern."""
    rng = random.Random(seed)
    outputs = make_lengths(rng, args.num_requests, args.max_tokens, uniform=False)
    workload, clock = [], 0.0
    for i in range(args.num_requests):
        clock += rng.expovariate(1.0)
        length = rng.randint(args.min_prompt_tokens, args.max_prompt_tokens)
        workload.append({
            "id": f"r{i}",
            "arrival_at_rate_1": clock,
            "prompt": make_prompt_ids(rng, length, encode),
            "max_tokens": outputs[i],
        })
    return workload


# ------------------------------------------------------------------- engines


def build_engine(args, backend: str) -> LLMEngine:
    return LLMEngine(
        args.model, device=args.device, dtype=args.dtype, num_blocks=args.num_blocks,
        block_size=args.block_size, max_num_seqs=args.max_num_seqs,
        enable_prefix_cache=False, prefill_chunk_tokens=args.prefill_chunk_tokens,
        cuda_graphs=args.cuda_graphs, attention_backend=backend,
    )


def drain(engine: LLMEngine) -> None:
    while engine.has_unfinished_requests():
        engine.step()


def warm_up(engine: LLMEngine, args, encode) -> dict:
    """Run a few long requests, then record every graph bucket the workload can reach."""
    rng = random.Random(10_000)
    params = SamplingParams(temperature=0.0, max_tokens=8, stop_token_ids=[])
    for i in range(4):
        length = rng.randint(args.min_prompt_tokens, args.max_prompt_tokens)
        engine.add_request(f"warm{i}", make_prompt_ids(rng, length, encode), params)
    drain(engine)

    graphs = engine.runner.graphs
    if graphs is None:
        return {"captures": 0, "capture_seconds": 0.0}
    block = args.block_size
    lo = -(-(args.min_prompt_tokens + 1) // block)
    hi = -(-(args.max_prompt_tokens + args.max_tokens) // block)
    blocks = sorted({context_bucket(b) for b in range(lo, hi + 1)})
    batches = sorted({batch_bucket(n) for n in range(1, args.max_num_seqs + 1)})
    graphs.capture(batches, [b * block for b in blocks])
    return {
        "captures": graphs.stats.captures,
        "capture_seconds": graphs.stats.capture_seconds,
        "batch_buckets": batches,
        "context_buckets_blocks": blocks,
    }


def watch_schedule(engine: LLMEngine) -> dict:
    """Keep the scheduler's last decision, so each step can be logged."""
    seen: dict = {}
    schedule = engine.scheduler.schedule

    def wrapped():
        seen["out"] = out = schedule()
        return out

    engine.scheduler.schedule = wrapped
    return seen


# ---------------------------------------------------------------------- runs


def run(engine: LLMEngine, seen: dict, workload: list[dict], rate: float) -> dict:
    """One timed pass of the workload at ``rate`` arrivals per second."""
    cuda = engine.runner.device.type == "cuda"
    graphs = engine.runner.graphs
    captures0 = graphs.stats.captures if graphs else 0
    preempt0 = engine.scheduler.num_preemptions

    pending = sorted(workload, key=lambda r: r["arrival_at_rate_1"])
    submitted, first, last, counts = {}, {}, {}, {}
    gaps: list[float] = []
    steps: list[dict] = []
    events: list[tuple] = []
    max_waiting = max_running = 0

    start = time.perf_counter()
    while pending or engine.has_unfinished_requests():
        now = time.perf_counter() - start
        while pending and pending[0]["arrival_at_rate_1"] / rate <= now:
            r = pending.pop(0)
            params = SamplingParams(temperature=0.0, max_tokens=r["max_tokens"], stop_token_ids=[])
            engine.add_request(r["id"], r["prompt"], params)
            # The scheduled arrival, not the admission time: a request that arrives
            # during a step waits for it, and that wait belongs in its TTFT.
            submitted[r["id"]] = r["arrival_at_rate_1"] / rate
        if not engine.has_unfinished_requests():
            time.sleep(0.0005)
            continue
        max_waiting = max(max_waiting, len(engine.scheduler.waiting))

        t0 = time.perf_counter()
        if cuda:
            ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            ev[0].record()
        outputs = engine.step()
        if cuda:
            ev[1].record()
        t1 = time.perf_counter()

        scheduled = seen.pop("out", None)
        if scheduled:
            reqs = scheduled.requests
            if not scheduled.is_prefill:
                max_running = max(max_running, len(reqs))
            steps.append({
                "t": t0 - start,
                "host_ms": (t1 - t0) * 1000,
                "kind": "prefill" if scheduled.is_prefill else "decode",
                "batch": len(reqs),
                "chunk": scheduled.num_prefill_tokens,
                "max_context": max(r.num_computed_tokens for r in reqs),
                "preempted": len(scheduled.preempted),
            })
            if cuda:
                events.append(ev)

        now = time.perf_counter() - start
        for out in outputs:
            rid = out.request_id
            first.setdefault(rid, now)
            if rid in last:
                gaps.append(now - last[rid])
            last[rid] = now
            counts[rid] = counts.get(rid, 0) + len(out.new_token_ids)
    elapsed = time.perf_counter() - start

    if cuda:
        torch.cuda.synchronize()
        for step, (a, b) in zip(steps, events):
            step["gpu_ms"] = a.elapsed_time(b)

    ids = [r["id"] for r in workload]
    ttft = [first[r] - submitted[r] for r in ids]
    third = len(ids) // 3
    by_arrival = [first[r] - submitted[r] for r in sorted(ids, key=submitted.get)]
    return {
        "rate": rate,
        "requests": [
            {
                "id": r["id"], "prompt_tokens": len(r["prompt"]), "output_tokens": counts[r["id"]],
                "submitted": submitted[r["id"]], "first": first[r["id"]], "last": last[r["id"]],
            }
            for r in workload
        ],
        "ttft": ttft,
        "tpot": [(last[r] - first[r]) / max(1, counts[r] - 1) for r in ids],
        "itl": gaps,
        "output_tokens": sum(counts.values()),
        "throughput": sum(counts.values()) / elapsed,
        "elapsed": elapsed,
        "last_arrival": max(submitted.values()),
        "max_waiting": max_waiting,
        "max_running": max_running,
        "ttft_p50_first_third": statistics.median(by_arrival[:third]) if third else float("nan"),
        "ttft_p50_last_third": statistics.median(by_arrival[-third:]) if third else float("nan"),
        "preemptions": engine.scheduler.num_preemptions - preempt0,
        "graph_captures": (graphs.stats.captures if graphs else 0) - captures0,
        "steps": steps,
    }


def summary_row(run_result: dict) -> dict:
    r = run_result
    return {
        "ttft_p50": percentile(r["ttft"], 50) * 1000,
        "ttft_p99": percentile(r["ttft"], 99) * 1000,
        "tpot_p50": percentile(r["tpot"], 50) * 1000,
        "tpot_p99": percentile(r["tpot"], 99) * 1000,
        "itl_p50": percentile(r["itl"], 50) * 1000,
        "itl_p99": percentile(r["itl"], 99) * 1000,
        "throughput": r["throughput"],
    }


METRICS = (
    ("ttft_p50", "TTFT p50 ms", ".0f"),
    ("ttft_p99", "TTFT p99* ms", ".0f"),
    ("tpot_p50", "TPOT p50 ms", ".2f"),
    ("tpot_p99", "TPOT p99* ms", ".2f"),
    ("itl_p50", "ITL p50 ms", ".2f"),
    ("itl_p99", "ITL p99 ms", ".2f"),
    ("throughput", "out tok/s", ".1f"),
)


def report(rows: dict, num_requests: int) -> str:
    """Median across trials, with the min-max range in brackets."""
    lines = [
        "| rate | backend | " + " | ".join(h for _, h, _ in METRICS) + " | preempt | graphs |",
        "|---:|---|" + "---:|" * (len(METRICS) + 2),
    ]
    for (rate, backend), results in sorted(rows.items(), key=lambda kv: (kv[0][0], BACKENDS.index(kv[0][1]))):
        summaries = [summary_row(r) for r in results]
        cells = []
        for key, _, fmt in METRICS:
            values = [s[key] for s in summaries]
            cells.append(
                f"{statistics.median(values):{fmt}} [{min(values):{fmt}}-{max(values):{fmt}}]"
            )
        preempt = sum(r["preemptions"] for r in results)
        captures = sum(r["graph_captures"] for r in results)
        lines.append(f"| {rate:g} | {backend} | " + " | ".join(cells) + f" | {preempt} | {captures} |")
    lines.append("")
    lines.append(
        f"* per-request p99 over {num_requests} requests is near the maximum (with this "
        f"percentile rule, it is the slowest request). ITL p99 is over every token gap."
    )
    return "\n".join(lines)


def saturation_report(rows: dict) -> str:
    lines = [
        (
            "| rate | backend | last arrival s | elapsed s | drain s | max waiting | "
            "max decode batch | TTFT p50 first third ms | last third ms |"
        ),
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (rate, backend), results in sorted(rows.items(), key=lambda kv: (kv[0][0], BACKENDS.index(kv[0][1]))):
        for r in results:
            lines.append(
                f"| {rate:g} | {backend} | {r['last_arrival']:.1f} | {r['elapsed']:.1f} | "
                f"{r['elapsed'] - r['last_arrival']:.1f} | {r['max_waiting']} | {r['max_running']} | "
                f"{r['ttft_p50_first_third'] * 1000:.0f} | {r['ttft_p50_last_third'] * 1000:.0f} |"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    p.add_argument("--rates", nargs="+", type=float, default=[1, 2, 4, 8])
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--num-requests", type=int, default=48)
    p.add_argument("--min-prompt-tokens", type=int, default=1500)
    p.add_argument("--max-prompt-tokens", type=int, default=3000)
    p.add_argument("--max-tokens", type=int, default=256, help="outputs are max/4 to max tokens")
    p.add_argument("--prefill-chunk-tokens", type=int, default=512)
    p.add_argument("--num-blocks", type=int, default=8192)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--no-cuda-graphs", dest="cuda_graphs", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--upload-cmd", default="",
                   help="run after each file is written, with {path} replaced by its path")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def save(name: str, data) -> None:
        path = args.out / name
        text = data if isinstance(data, str) else json.dumps(data)
        path.write_text(text)
        if args.upload_cmd:
            subprocess.run(shlex.split(args.upload_cmd.replace("{path}", str(path))), check=False)

    engines, seen, setup = {}, {}, {}
    for backend in args.backends:
        engines[backend] = build_engine(args, backend)
        seen[backend] = watch_schedule(engines[backend])
    encode = lambda text: engines[args.backends[0]].encode(text, chat=False)
    for backend, engine in engines.items():
        t0 = time.perf_counter()
        setup[backend] = warm_up(engine, args, encode)
        setup[backend]["warm_up_seconds"] = time.perf_counter() - t0
        print(f"{backend}: {setup[backend]}", flush=True)
    save("setup.json", {"args": {k: str(v) for k, v in vars(args).items()}, "setup": setup,
                        "torch": torch.__version__,
                        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})

    rows: dict = {}
    order = 0
    for trial in range(args.trials):
        workload = make_workload(args, encode, args.seed + trial)
        for rate in args.rates:
            k = order % len(args.backends)
            for backend in args.backends[k:] + args.backends[:k]:
                result = run(engines[backend], seen[backend], workload, rate)
                result.update(backend=backend, trial=trial)
                rows.setdefault((rate, backend), []).append(result)
                s = summary_row(result)
                print(
                    f"trial {trial} rate {rate:g} {backend}: "
                    + ", ".join(f"{key} {s[key]:.2f}" for key in s)
                    + f", preempt {result['preemptions']}, graphs {result['graph_captures']},"
                    f" elapsed {result['elapsed']:.1f}s",
                    flush=True,
                )
                save(f"run_t{trial}_r{rate:g}_{backend}.json", result)
            order += 1
        save("summary.md", report(rows, args.num_requests) + "\n\n" + saturation_report(rows) + "\n")

    print(report(rows, args.num_requests))
    print()
    print(saturation_report(rows))


if __name__ == "__main__":
    main()
