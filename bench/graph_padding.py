"""What does padding to CUDA-graph buckets cost, and what does the graph win back?

Each config is timed three ways, interleaved step by step on one engine so all three see
the same contexts and the same drift:

* eager:  the normal path, exact shapes;
* padded: the graph path's padded inputs, run eagerly (no capture);
* graph:  the same padded inputs, replayed as a CUDA graph.

padded - eager is the padding cost; padded - graph is what the graph saves; eager / graph
is the net speedup.

  python bench/graph_padding.py --dtype float16
  python bench/graph_padding.py --device cpu --configs 3x40 --steps 3  # smoke, no graph
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_decode import decode_step, describe, make_engine, sync

from mini_vllm.cuda_graphs import DecodeGraphs, batch_bucket, context_bucket

# Batch sizes on and off bucket edges, and contexts whose ranges sit inside a single
# context bucket: little padding (1990-2030 -> 128 blocks), some (2060-2100 -> 144
# blocks), and a lot in relative terms (120-160 -> 16 blocks).
DEFAULT_CONFIGS = ",".join(
    f"{b}x{c}" for c in (140, 2010, 2080) for b in (1, 3, 8, 12, 17, 32)
)


def profile_config(args, batch: int, context: int) -> dict:
    modes = ["eager", "padded"] + (["graph"] if args.graph else [])
    total = (args.warmup + args.steps) * len(modes)
    engine, prompt_len = make_engine(args, batch, context, total)
    runner = engine.runner
    device = runner.device
    graphed = runner.graphs
    padded = DecodeGraphs(runner.model, runner.cache, max_batch=batch,
                          max_context_tokens=prompt_len + total + 2, capture=False)
    paths = {"eager": None, "padded": padded, "graph": graphed}

    times = {m: [] for m in modes}
    shapes = []
    try:
        for i in range(args.warmup + args.steps):
            for mode in modes:
                runner.graphs = paths[mode]
                if mode == "eager":
                    # The blocks this step passes: those covering context + 1 tokens.
                    bs = engine.scheduler.block_size
                    blocks = [-(-(r.num_computed_tokens + 1) // bs)
                              for r in engine.scheduler.running]
                    shapes.append((batch, max(blocks)))
                sync(device)
                t0 = time.perf_counter()
                decode_step(engine, batch)
                sync(device)
                if i >= args.warmup:
                    times[mode].append((time.perf_counter() - t0) * 1e6)
    finally:
        runner.graphs = graphed

    blocks = [b for _, b in shapes]
    bucket_blocks = sorted({context_bucket(b) for b in blocks})
    result = {
        "batch": batch,
        "context": context,
        "context_range": [prompt_len, prompt_len + total],
        "device": describe(engine),
        "batch_bucket": batch_bucket(batch),
        "real_blocks": [min(blocks), max(blocks)],
        "bucket_blocks": bucket_blocks,
        "padded_key_share": 1 - statistics.mean(blocks) / statistics.mean(
            [context_bucket(b) for b in blocks]),
        "padded_row_share": 1 - batch / batch_bucket(batch),
        "median_us": {m: statistics.median(t) for m, t in times.items()},
        "range_us": {m: [min(t), max(t)] for m, t in times.items()},
    }
    if graphed is not None:
        result["captures"] = graphed.stats.captures
        result["capture_seconds"] = graphed.stats.capture_seconds
        result["replays"] = graphed.stats.replays
    del engine, runner, graphed, padded
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def report(results: list[dict]) -> str:
    graph = "graph" in results[0]["median_us"]
    lines = [
        f"{results[0]['device']}; median ms per decode step, modes interleaved",
        "",
        "| batch -> bucket | context | blocks -> bucket | padded keys | eager | padded "
        + ("| graph | padding cost | graph saves | eager / graph |" if graph
           else "| padding cost |"),
        "|---|---:|---|---:|---:|---:|" + ("---:|" * 4 if graph else "---:|"),
    ]
    for r in results:
        m = {k: v / 1000 for k, v in r["median_us"].items()}
        cost = m["padded"] - m["eager"]
        row = (
            f"| {r['batch']} -> {r['batch_bucket']} | {r['context']} | "
            f"{r['real_blocks'][0]}-{r['real_blocks'][1]} -> "
            f"{'/'.join(map(str, r['bucket_blocks']))} | {100 * r['padded_key_share']:.0f}% | "
            f"{m['eager']:.2f} | {m['padded']:.2f} | "
        )
        if graph:
            row += (
                f"{m['graph']:.2f} | {cost:+.2f} ({100 * cost / m['eager']:+.0f}%) | "
                f"{m['padded'] - m['graph']:.2f} | {m['eager'] / m['graph']:.2f}x |"
            )
        else:
            row += f"{cost:+.2f} ({100 * cost / m['eager']:+.0f}%) |"
        lines.append(row)
    if graph:
        lines += ["", "Spread (min-max ms) and captures:", ""]
        for r in results:
            spread = "; ".join(
                f"{k} {a / 1000:.2f}-{b / 1000:.2f}" for k, (a, b) in r["range_us"].items())
            lines.append(
                f"- b{r['batch']} l{r['context']}: {spread}; {r['captures']} capture(s) "
                f"in {r['capture_seconds']:.2f} s, {r['replays']} replays"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--configs", default=DEFAULT_CONFIGS, help="batch x context, ...")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10, help="timed steps per mode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="file for the results as JSON")
    parser.add_argument("--attention-backend", choices=["default", "cudnn", "paged"], default="default")
    args = parser.parse_args()
    args.graph = args.cuda_graphs = (
        torch.cuda.is_available() and args.device in ("auto", "cuda")
    )

    results = []
    for spec in args.configs.split(","):
        batch, context = (int(x) for x in spec.split("x"))
        r = profile_config(args, batch, context)
        results.append(r)
        print(f"b{batch} l{context}: " + ", ".join(
            f"{k} {v / 1000:.2f} ms" for k, v in r["median_us"].items()), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=1))
    print()
    print(report(results))


if __name__ == "__main__":
    main()
