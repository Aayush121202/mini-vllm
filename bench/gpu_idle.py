"""Step 4a: how long the GPU sits idle between engine steps, in-process.

The gate for overlap scheduling (see mini_vllm/idle.py for exactly what is counted):
build it only if the GPU is idle about 10% or more of the time while work is pending,
on unconstrained traffic. This script drives the engine directly: every request is
queued at once and the batch is capped at the concurrency, so a finished request's slot
is refilled from the waiting queue at the next step. Work is always pending, and the
gaps are the engine's own host overhead. The
HTTP server's extra overhead is measured by running the server with
``--measure-gpu-idle`` under bench/loadgen.py, which reports ``server_gpu_idle_frac``.

    python bench/gpu_idle.py --dtype float16 --cuda-graphs --out results/gpu_idle

Decision rule (fixed before the L4 results were seen): the gate is decided by the
paged backend, in this script, at concurrency 8 and at 32, on the L4 in float16 with
CUDA graphs. At each of the two, take the median idle fraction over the trials. Build
overlap scheduling only if both medians are at least 10% (GATE_IDLE_FRACTION). If one
passes and the other doesn't, the gate does not pass. Concurrency 1, the default
backend, and the server runs under loadgen (which shares the VM's CPUs with the server)
are supporting evidence only, reported but not deciding.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from mini_vllm.cuda_graphs import batch_bucket, context_bucket
from mini_vllm.engine import LLMEngine
from mini_vllm.idle import GATE_IDLE_FRACTION, GpuIdleMeter
from mini_vllm.request import SamplingParams


def build_engine(args, backend: str) -> LLMEngine:
    return LLMEngine(
        args.model, device=args.device, dtype=args.dtype, num_blocks=args.num_blocks,
        max_num_seqs=max(args.concurrency), cuda_graphs=args.cuda_graphs,
        attention_backend=backend,
    )


def warm_up(engine: LLMEngine, args) -> None:
    """Run every shape once and record every graph bucket, so timing records none."""
    vocab = engine.config.vocab_size
    for i in range(max(args.concurrency)):
        engine.add_request(f"w{i}", [(13 * i + j) % vocab for j in range(args.input_tokens[1])],
                           SamplingParams(max_tokens=4, stop_token_ids=[]))
    while engine.has_unfinished_requests():
        engine.step()
    graphs = engine.runner.graphs
    if graphs is not None:
        block = engine.scheduler.block_size
        hi = -(-(args.input_tokens[1] + args.output_tokens[1]) // block)
        blocks = sorted({context_bucket(b) for b in range(1, hi + 1)})
        batches = sorted({batch_bucket(n) for n in range(1, max(args.concurrency) + 1)})
        graphs.capture(batches, [b * block for b in blocks])
    engine.scheduler.prefix_cache.evict(engine.runner.cache.num_blocks)


def run(engine: LLMEngine, args, concurrency: int, seed: int) -> dict:
    rng = random.Random(seed)
    vocab = engine.config.vocab_size
    todo = []
    for i in range(args.num_requests):
        n_in = rng.randint(*args.input_tokens)
        prompt = [rng.randrange(vocab) for _ in range(n_in)]  # random: no prefix hits
        todo.append((f"s{seed}-{i}", prompt, rng.randint(*args.output_tokens)))
    graphs = engine.runner.graphs
    captures = graphs.stats.captures if graphs is not None else 0
    preemptions = engine.scheduler.num_preemptions
    engine.scheduler.max_num_seqs = concurrency
    for rid, prompt, n_out in reversed(todo):
        engine.add_request(rid, prompt, SamplingParams(max_tokens=n_out, stop_token_ids=[]))
    meter = GpuIdleMeter(engine.runner.device)
    engine.idle_meter = meter
    tokens, steps = 0, 0
    start = time.perf_counter()
    while engine.has_unfinished_requests():
        outputs = engine.step()
        steps += 1
        tokens += sum(len(out.new_token_ids) for out in outputs)
    totals = meter.totals(sync=True)
    elapsed = time.perf_counter() - start
    engine.idle_meter = None
    engine.scheduler.max_num_seqs = max(args.concurrency)
    return {
        "concurrency": concurrency, "seed": seed, "engine_steps": steps,
        "output_tokens": tokens, "elapsed_s": elapsed, "output_tok_per_s": tokens / elapsed,
        "preemptions": engine.scheduler.num_preemptions - preemptions,
        "graph_captures": (graphs.stats.captures if graphs is not None else 0) - captures,
        **totals.summary(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--backends", nargs="+", default=["default"])
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--num-requests", type=int, default=64)
    p.add_argument("--input-tokens", nargs=2, type=int, default=[128, 1024])
    p.add_argument("--output-tokens", nargs=2, type=int, default=[64, 256])
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--num-blocks", type=int, default=4096)
    p.add_argument("--cuda-graphs", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for backend in args.backends:
        engine = build_engine(args, backend)
        warm_up(engine, args)
        for trial in range(args.trials):
            for concurrency in args.concurrency:
                row = run(engine, args, concurrency, seed=trial)
                row.update(backend=backend, trial=trial)
                rows.append(row)
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in row.items()}), flush=True)
    (args.out / "gpu_idle.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()},
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(args.device),
        "torch": torch.__version__, "gate_threshold": GATE_IDLE_FRACTION, "results": rows,
    }, indent=1))


if __name__ == "__main__":
    main()
