"""One layer's decode attention, alone: paged kernel against gather + SDPA.

For each batch and context, builds a scattered paged cache in Qwen2.5-0.5B's attention
shape (14 query heads, 2 KV heads, head_dim 64), then times what each backend runs per
layer in a decode step:

- default: ``PagedKVCache.gather`` then SDPA with PyTorch's choice of kernel
- cudnn:   the same gather, then SDPA restricted to cuDNN
- paged:   ``paged_attention_decode`` on the cache in place

Each is captured in a CUDA graph of ``--calls`` back-to-back calls and replayed, so the
time is GPU time with launch overhead removed. Reports microseconds per call and the
effective bandwidth of reading each sequence's K/V once.

    python bench/paged_kernel.py --dtype float16
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mini_vllm.paged_attention import PARTITION_SIZE, paged_attention_decode

HEADS, KV_HEADS, HEAD_DIM, BLOCK = 14, 2, 64, 16


def build(batch: int, context: int, dtype: torch.dtype, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    per_seq = -(-context // BLOCK)
    num_blocks = batch * per_seq
    order = torch.randperm(num_blocks, generator=g)
    k = torch.randn(num_blocks, BLOCK, KV_HEADS, HEAD_DIM, generator=g).to("cuda", dtype)
    v = torch.randn(num_blocks, BLOCK, KV_HEADS, HEAD_DIM, generator=g).to("cuda", dtype)
    tables = order.view(batch, per_seq).to("cuda", torch.int32)
    lens = torch.full((batch,), context, dtype=torch.int32, device="cuda")
    q = torch.randn(batch, HEADS, HEAD_DIM, generator=g).to("cuda", dtype)
    keys = torch.arange(per_seq * BLOCK, device="cuda")
    mask = (keys.view(1, 1, 1, -1) <= (lens.long() - 1).view(-1, 1, 1, 1))
    return q, k, v, tables, lens, mask


def gather_sdpa(q, k, v, tables, mask, backends):
    kd = k[tables.long()].flatten(1, 2).transpose(1, 2)  # (B, Hkv, T, D)
    vd = v[tables.long()].flatten(1, 2).transpose(1, 2)
    with sdpa_kernel(backends) if backends else contextlib.nullcontext():
        return F.scaled_dot_product_attention(
            q.unsqueeze(2), kd, vd, attn_mask=mask, scale=HEAD_DIM**-0.5, enable_gqa=True)


def time_graph(fn, calls: int, replays: int) -> float:
    """Microseconds per call."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (replays * calls)


def measure(batch: int, context: int, dtype: torch.dtype, calls: int, replays: int):
    """Microseconds per call for each backend, at one batch and context."""
    q, k, v, tables, lens, mask = build(batch, context, dtype)
    return {
        "default": time_graph(lambda: gather_sdpa(q, k, v, tables, mask, None),
                              calls, replays),
        "cudnn": time_graph(lambda: gather_sdpa(q, k, v, tables, mask,
                                                [SDPBackend.CUDNN_ATTENTION]),
                            calls, replays),
        "paged": time_graph(lambda: paged_attention_decode(q, k, v, tables, lens,
                                                           HEAD_DIM**-0.5),
                            calls, replays),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--batch-sizes", default="1,8,16,32")
    p.add_argument("--contexts", default="128,512,2048,4096")
    p.add_argument("--calls", type=int, default=24, help="calls per graph (one per layer)")
    p.add_argument("--replays", type=int, default=20)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    dtype = getattr(torch, args.dtype)

    rows = []
    print(f"{torch.cuda.get_device_name()}, {args.dtype}, partition {PARTITION_SIZE} tokens")
    print("| batch | context | default | cuDNN | paged | paged GB/s | paged vs default | vs cuDNN |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    with torch.inference_mode():
        for batch in map(int, args.batch_sizes.split(",")):
            for context in map(int, args.contexts.split(",")):
                us = measure(batch, context, dtype, args.calls, args.replays)
                kv_bytes = 2 * batch * context * KV_HEADS * HEAD_DIM * dtype.itemsize
                gbs = kv_bytes / (us["paged"] * 1e-6) / 1e9
                rows.append({"batch": batch, "context": context, "us": us, "paged_gbs": gbs})
                print(f"| {batch} | {context} | {us['default']:.1f} | {us['cudnn']:.1f} | "
                      f"{us['paged']:.1f} | {gbs:.0f} | {us['default'] / us['paged']:.2f}x | "
                      f"{us['cudnn'] / us['paged']:.2f}x |", flush=True)
                torch.cuda.empty_cache()
    if args.out:
        args.out.write_text(json.dumps({"device": torch.cuda.get_device_name(),
                                        "dtype": args.dtype, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
