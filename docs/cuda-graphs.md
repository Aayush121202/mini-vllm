# CUDA-graph decode

## Why

On an L4, a decode step at batch 1 takes about 31 ms, and the GPU is idle for about 80%
of it (22.66 of 28.67 ms at context 128 once RoPE and RMSNorm were fixed, float16,
`bench/profile_decode.py` at `aa11060`). The host spends the rest issuing roughly 1,250 kernel launches, about 25 µs each
through Python, ATen and the CUDA runtime (`bench/profile_cpu.py`). A CUDA graph records
those launches once and replays them with a single call.

## What is captured

One decode forward, from the token ids to the last-token logits. That covers the
attention metadata (positions, slot mapping, mask), all 24 layers and `lm_head`.

These stay eager:

- **Prefill.** Its shapes vary too much to capture, and it is a single step per request.
- **Sampling.** It depends on per-request parameters and generators, and costs about
  0.1 ms.
- **Host-side scheduling.**

## Static shapes: buckets

A graph replays fixed shapes at fixed addresses, so each step is padded up to a bucket:

- **Batch:** 1, 2, 4, 8, then multiples of 8 up to `max_num_seqs`.
- **Context**, in blocks of 16 tokens: 1, 2, 4, 8, 16, then multiples of 16 blocks
  (256 tokens), up to `graph_max_context` (4096 tokens by default). Longer contexts run
  eager.

One graph per (batch, context) pair. Graphs are captured lazily, the first time a step
needs that bucket. `capture()` pre-captures a range, which benchmarks use so that no
capture lands inside a timed step.

## Padding

- **Padded rows** get token 0, start position 0, and a block table made entirely of a
  reserved *pad block*. The cache allocates one extra block that the allocator never
  hands out. A padded row's K/V write therefore lands only in the pad block, so no real
  sequence's cache is touched. The padded rows' logits are dropped.
- **Padded context columns** in real rows also point at the pad block. The existing mask
  rule `j <= p` already hides them.

Padding is not free. The attention path gathers a dense K/V copy, so padded rows and
columns still cost gather, GQA expand and attention work, and the batch padding also
widens the GEMMs. `bench/graph_padding.py` measures this directly: it times the same
steps eager, eager-but-padded, and graphed. The difference between the first two is the
padding cost; the difference between the last two is the graph's gain.

## Inputs and outputs

- **Inputs.** Each graph owns one static int64 buffer of shape `(batch, 2 + blocks)`.
  Each row holds the token, the start position and the block table. A step fills it with
  one host-to-device copy and replays.
- **Outputs.** The output is cloned straight after replay. All graphs share one memory
  pool (sequential replays never overlap), so a later-captured graph may reuse memory
  that an earlier graph's output sat in.
- **Memory.** The KV cache and weights live outside the pool at fixed addresses, which is
  what makes replay valid. The pool holds about one bucket's worth of activations.

## Correctness

Padding changes kernel shapes (GEMM M, SDPA key length), so logits can differ from eager
in the last bits. They are not bit-identical. The tests:

- **CPU, padded but not captured:** real rows' logits match the unpadded eager run in
  fp32, and no real cache block changes.
- **CUDA:**
  - graph logits match eager within a dtype tolerance;
  - greedy tokens are identical for a mixed batch as it shrinks across buckets;
  - replays are counted, so a silent fallback to eager cannot pass.

## Flag

`LLMEngine(cuda_graphs=True)`, `--cuda-graphs` on the server and benchmarks. It is off by
default. On a non-CUDA device it raises an error rather than silently running eager.
