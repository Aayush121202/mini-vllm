# Paged decode attention (CUDA)

## Why

A decode step today copies each sequence's K/V out of the block pool into a dense
tensor (`PagedKVCache.gather`), then runs SDPA over it with a mask. At batch 32 and
2,048 tokens on an L4 in float16, that gather was 4.93 ms and attention 9.52 ms of a
34.14 ms eager step. A kernel that reads K/V in place through the block table skips the
copy, and reads each K/V element once for all the query heads that share it.

## Interface

```python
paged_attention_decode(q, k_cache, v_cache, block_tables, context_lens, scale)
```

- `q`: `(batch, num_heads, head_dim)`, one query token per sequence. `head_dim` must be
  contiguous; rows may be strided.
- `k_cache`, `v_cache`: one layer of the pool exactly as `PagedKVCache` stores it,
  `(num_blocks, block_size, num_kv_heads, head_dim)`, contiguous.
- `block_tables`: `(batch, max_blocks)` int32. Entries past a sequence's last block
  are never read, so padding can point anywhere.
- `context_lens`: `(batch,)` int32, the number of cache positions each sequence attends
  over: `start + 1` in a decode step, since the new token's K/V is written first.

Query head `h` reads KV head `h // (num_heads // num_kv_heads)`, as `repeat_kv` did.
Supported: fp32, fp16, bf16; `head_dim` 64 or 128; up to 8 query heads per KV head;
any block size.

## Kernel

One thread block per (sequence, KV head), 4 warps.

- The block loads the queries of every head in the GQA group (7 for Qwen2.5-0.5B) into
  registers, so each K/V element read from memory is used by all of them.
- Warp `w` takes context tokens `w, w + 4, w + 8, ...`. For each token it finds the
  physical block through the table, and its 32 lanes each load `head_dim / 32` elements
  of K and V: 128 contiguous bytes per warp in fp16, a coalesced read.
- Each warp keeps an online softmax per query head in fp32: a running max, a running
  sum and a running weighted sum of V, rescaled when the max grows. The dot product is
  reduced across lanes with shuffles.
- At the end the 4 warps' states are merged through shared memory and normalised.

There's no host synchronisation and only the current stream is used, so the kernel can
be captured in a CUDA graph. It reads tables and lengths from device memory on every
replay.

## Build

`torch.utils.cpp_extension.load` compiles `mini_vllm/csrc/paged_attention.cu` on the
first call and caches it under PyTorch's extensions directory. Installing the package
stays pure Python, so CPU and MPS setups are unchanged. Building needs nvcc with the
same CUDA major version as torch, and ninja (`pip install -e ".[cuda]"`).

## Testing

`paged_attention_reference` is the same computation in plain PyTorch, fp32, one
sequence at a time. It is checked against SDPA on each sequence's own contiguous K/V,
and against today's gather-and-mask decode path. The kernel is then checked against
the reference.

Every test case scatters blocks across the pool in random order and fills everything
outside each context with NaN: the tail of a partly filled last block, unowned blocks
and the tables' padding. A kernel that reads one slot too many returns NaN.
Making the reference read one extra token fails 18 of its 20 tests.

Cases cover scattered tables, GQA ratios 1, 4, 7 and 8, partly filled last blocks
(15, 16 and 17 tokens), mixed lengths in one batch (1 to 2,048), 4,096 tokens, block
sizes 8, 16 and 32, strided queries, zero-length contexts, CUDA-graph replay with new
tables, and bad inputs.

## In the engine

`--attention-backend paged` (or `attention_backend="paged"`) sets `paged_decode` on
every attention layer. A decode step (one new token per row) still writes its K/V
with `kv_cache.write`, then calls the kernel on the pool in place instead of
`kv_cache.gather` and SDPA. Prefill, chunked or not, keeps the SDPA path. The int32
tables and context lengths (`position + 1`) are built once per step by
`AttnMetadata.decode_tables`, on first use, so the default backend never pays for
them and a CUDA-graph capture records them with the rest of the step. The extension
compiles when the backend is selected, so a missing toolchain fails at startup.

`tests/test_paged_backend.py` checks the wiring everywhere by standing the reference
in for the kernel: same logits as the default path, and no gather in decode steps.
On CUDA it compares the paged and default backends on random GQA models (14:2 and
7:1, eager and graphs), and on the real model compares greedy tokens up to a near
tie (the cuDNN backend's check), under preemption and prefix-cache hits too, plus a
teacher-forced logit error at most 1.2x the default backend's.

## Measured: correct, but latency-bound

Experimental, and off by default. On the L4 in float16 at `c6290f7`, the full suite
passed (263 tests), but with CUDA graphs the paged backend was slower than cuDNN in
every config and slower than the default in all but batch 32, context 2048: 19.95 ms
a step at batch 1, context 2048, against 8.08 default and 6.16 cuDNN. The kernel's GPU
time was 14.1 ms a step at batch 1 and 17.1 ms at batch 32 (context 2048): it hardly
grows with batch, because a single block per (sequence, KV head) walks the whole
context one token per warp at a time. [NOTES.md](../NOTES.md) has every config.

## Not yet

- **Context splitting.** At batch 1 the grid is only 2 blocks (one per KV head) on the
  L4's 58 SMs. Splitting long contexts across blocks and merging the partial softmax
  states (flash-decoding) is the expected first optimisation, to be decided by
  measurement.
- **Prefill** (`start > 0`, many query tokens).
