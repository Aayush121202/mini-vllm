"""CUDA-graph decode: record a decode forward once per shape bucket, then replay it.

A decode step at small batch is bound by the host issuing ~1,250 kernel launches, not by
the GPU. A graph replays all of them with one call. See docs/cuda-graphs.md.

Graphs need fixed shapes, so each step is padded up to a (batch, context) bucket:

* padded rows read and write only the cache's reserved pad block, and are dropped;
* padded context columns point at the pad block too, and the mask ``j <= p`` hides them.

With ``capture=False`` the same padded forward runs eagerly. That isolates the padding
cost in benchmarks and lets the padding logic be tested without a GPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from mini_vllm.cache import attn_metadata_from_tensors

SMALL_BATCHES = (1, 2, 4, 8)
BATCH_STEP = 8
SMALL_CONTEXT_BLOCKS = (1, 2, 4, 8, 16)
CONTEXT_STEP_BLOCKS = 16


def batch_bucket(n: int) -> int:
    for b in SMALL_BATCHES:
        if n <= b:
            return b
    return -(-n // BATCH_STEP) * BATCH_STEP


def context_bucket(blocks: int) -> int:
    for b in SMALL_CONTEXT_BLOCKS:
        if blocks <= b:
            return b
    return -(-blocks // CONTEXT_STEP_BLOCKS) * CONTEXT_STEP_BLOCKS


@dataclass
class GraphStats:
    captures: int = 0
    capture_seconds: float = 0.0
    replays: int = 0
    real_rows: int = 0
    padded_rows: int = 0
    real_blocks: int = 0  # summed over real rows
    padded_blocks: int = 0  # bucket blocks over all rows, real and padded, minus real
    buckets: set[tuple[int, int]] = field(default_factory=set)


class _Bucket:
    def __init__(self, batch: int, blocks: int, device: torch.device, pad_block: int):
        self.batch = batch
        self.blocks = blocks
        # One int64 row per sequence: [token id, start position, block table...]. A step
        # fills it with a single host-to-device copy.
        self.inputs = torch.empty((batch, 2 + blocks), dtype=torch.long, device=device)
        self.pad_row = [0, 0] + [pad_block] * blocks
        self.inputs.copy_(torch.tensor([self.pad_row] * batch))
        self.graph: torch.cuda.CUDAGraph | None = None
        self.output: torch.Tensor | None = None


class DecodeGraphs:
    def __init__(
        self,
        model: torch.nn.Module,
        cache,
        *,
        max_batch: int,
        max_context_tokens: int,
        capture: bool = True,
    ) -> None:
        self.model = model
        self.cache = cache
        self.block_size = cache.block_size
        self.max_batch = batch_bucket(max_batch)
        self.max_blocks = context_bucket(-(-max_context_tokens // self.block_size))
        self.capture_graphs = capture
        if capture and cache.device.type != "cuda":
            raise ValueError("CUDA graphs need a CUDA device")
        self.pool = torch.cuda.graph_pool_handle() if capture else None
        self.buckets: dict[tuple[int, int], _Bucket] = {}
        self.stats = GraphStats()

    def supports(self, batch: int, max_blocks: int) -> bool:
        return batch <= self.max_batch and context_bucket(max_blocks) <= self.max_blocks

    # -------------------------------------------------------------------- forward

    def _forward(self, bucket: _Bucket) -> torch.Tensor:
        inputs = bucket.inputs
        md = attn_metadata_from_tensors(inputs[:, 2:], inputs[:, 1:2], 1, self.block_size)
        logits = self.model(inputs[:, 0:1], self.cache, md, last_token_only=True)
        return logits[:, -1, :]

    @torch.inference_mode()
    def _bucket(self, batch: int, blocks: int) -> _Bucket:
        key = (batch_bucket(batch), context_bucket(blocks))
        bucket = self.buckets.get(key)
        if bucket is not None:
            return bucket
        bucket = _Bucket(*key, self.cache.device, self.cache.pad_block)
        if self.capture_graphs:
            t0 = time.perf_counter()
            # Warm up on a side stream, as capture requires; the inputs are all padding,
            # so these runs write only to the pad block.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward(bucket)
            torch.cuda.current_stream().wait_stream(stream)
            bucket.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bucket.graph, pool=self.pool):
                bucket.output = self._forward(bucket)
            torch.cuda.synchronize()
            self.stats.captures += 1
            self.stats.capture_seconds += time.perf_counter() - t0
        self.buckets[key] = bucket
        self.stats.buckets.add(key)
        return bucket

    def capture(self, batch_sizes, context_tokens) -> None:
        """Build the buckets covering every (batch, context) pair given, ahead of time."""
        for batch in batch_sizes:
            for tokens in context_tokens:
                self._bucket(batch, -(-tokens // self.block_size))

    @torch.inference_mode()
    def run(
        self, token_ids: list[list[int]], start_positions: list[int], block_tables: list[list[int]]
    ) -> torch.Tensor:
        """Decode logits (N, vocab) for one token per row, through a padded bucket."""
        n = len(token_ids)
        real_blocks = [len(t) for t in block_tables]
        bucket = self._bucket(n, max(real_blocks))
        pad = self.cache.pad_block
        rows = [
            [ids[0], start] + table + [pad] * (bucket.blocks - len(table))
            for ids, start, table in zip(token_ids, start_positions, block_tables)
        ]
        rows += [bucket.pad_row] * (bucket.batch - n)
        bucket.inputs.copy_(torch.tensor(rows, dtype=torch.long))

        if bucket.graph is not None:
            bucket.graph.replay()
            # Cloned at once: graphs share one memory pool, so a later replay of another
            # bucket may overwrite the memory this output sits in.
            logits = bucket.output[:n].clone()
            self.stats.replays += 1
        else:
            logits = self._forward(bucket)[:n]

        s = self.stats
        s.real_rows += n
        s.padded_rows += bucket.batch - n
        s.real_blocks += sum(real_blocks)
        s.padded_blocks += bucket.batch * bucket.blocks - sum(real_blocks)
        return logits
