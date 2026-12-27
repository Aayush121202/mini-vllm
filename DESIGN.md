# Design notes

Internals and the things that bit. See [README.md](README.md) for what the project is and
what it measures.

## The contract

```python
engine.add_request(request_id, prompt_token_ids, sampling_params)
engine.step() -> list[RequestOutput]   # ONE forward pass, advances every live request
engine.abort(request_id)
```

`step()` advancing all in-flight requests by exactly one iteration — rather than a
`generate()` that owns the loop — is what makes continuous batching possible. Nothing above
the engine owns a decode loop; the server's background task just calls `step()` forever.

## Attention is one code path

Write K/V into the pool first, then gather the whole context back:

```python
kv_cache.write(layer, k, v, md.slot_mapping)
k_all, v_all = kv_cache.gather(layer, md.block_tables)
```

Doing it in that order collapses prefill and decode into the same code. A prefill whose
prefix is already cached simply finds more context waiting for it, so the two differ only in
how many tokens they contribute.

The mask is a single inequality: **key `j` is visible to the query at absolute position `p`
iff `j <= p`**. Causality within a prefill, each row's context boundary in a mixed decode
batch, and the padding in short block tables all fall out of that one comparison. There is no
separate padding mask, and no row can ever be fully masked (position 0 is always visible), so
softmax can't produce NaN.

## Scheduling

Each step is either one prefill or a decode over everything running. Admission is bounded by
`max_num_seqs` and by block availability.

When the pool is exhausted, the **newest** running request is evicted and recomputed later.
Newest-first keeps older requests moving, so the requests that have already waited longest
don't wait longer. Recompute rather than swap-to-CPU: re-running a prefill is usually cheaper
than a PCIe round trip, and it is a great deal less code.

`num_computed_tokens` means *tokens whose KV is in the cache* — nothing else. In particular
`append_token` does not touch it: a sampled token has no KV until the next forward pass
writes it. Prefix cache hits advance it before any forward pass runs at all.

## Sampling

Per-row temperature, top-k and top-p, vectorised over the batch — one sort, per-row
thresholds. Seeded requests draw from their own `torch.Generator` one row at a time, so their
output cannot depend on which other requests happen to share the batch. That is what makes
`test_seeded_sampling_is_independent_of_batching` pass; a single `multinomial` over the batch
would fail it.

## Traps found along the way

- **`generate(do_sample=False)` is not greedy decoding.** Qwen2.5 ships
  `repetition_penalty: 1.1` in `generation_config.json`, and HF applies logits processors
  regardless of `do_sample`. A parity test against the bare default diverges within ~3 tokens
  and looks exactly like a KV cache bug. Pass an explicit `GenerationConfig`.

- **Prefill and incremental decode are never bit-identical**, even in fp32: GEMM over a whole
  sequence and GEMV per token accumulate in different orders. Measured 3.03e-4 max logit
  delta on Qwen2.5-0.5B — and HF shows *the same* delta between its own two paths. Compare
  like with like instead.

- **Masked padding changes the answer slightly.** Paged decode attends over a padded block
  table; the surplus columns contribute exactly zero weight but widen sdpa's softmax
  reduction. The delta tracks the padding — 1.81e-5 at 32 padded columns, 2.29e-5 at 128 —
  which is the signature of reduction order, not a bug. The behavioural oracle is the exact
  greedy token match.

- **Non-parameter buffers do not follow the weights.** Rope tables built with an explicit
  `device=` stay there while `nn.Parameter`s move, crashing on MPS in a way the CPU-only
  parity suite cannot see. Build them from ambient factory calls under `with torch.device()`,
  and keep an accelerator smoke test.

- **`apply_chat_template(tokenize=True)` returns a `BatchEncoding` in transformers 5.x**, not
  a list of ids. Render to text, then tokenize.

- **A fully cached prompt has nothing to run.** If prefix matching consumes every token there
  are no new tokens to forward, so no logits to sample from. Always leave at least one token
  to recompute.

- **An ablation can be a strawman without anyone noticing.** The `static_batching` switch
  originally blocked admission whenever anything was running. Because a prefill step also
  samples a token, the wave sealed after the first request and the "baseline" degenerated
  into running one request at a time — `tokens_per_step = 1.0`. It produced a headline 6.6×
  that meant nothing. The tell was in the output the whole time: a batching baseline whose
  batch size is 1. Real static batching fills a wave to the concurrency limit, seals it on
  first decode, and drains before admitting more.

- **An unwarmed benchmark invents results.** Throughput varied close to 2× between
  back-to-back runs, and TTFT p50 moved more than 10× between a cold and a warm run — enough
  to report a 23.7× improvement that was really 2×, and to make continuous batching look
  *worse* at p99 than static when warmed runs show it 22× better. Warm up, run several
  trials, take the median, and print the spread so a reader can see how much to trust it.

- **Averaging hides prefix caching.** The first request populates the cache and benefits from
  nothing, so it is *slower* with caching on. Mixed into a mean over 8 requests, a real 1.63×
  win reads as 1.00×. Report cold and warm separately.

- **A pipe hides a failing test.** `pytest ... | tail` exits with `tail`'s status, so a
  flaky test once went into a commit unnoticed. Use `set -o pipefail`, or write to a file
  and chain with `&&`.

- **One CUDA device-side assert fails every test after it.** A graph-replay test walked
  positions past its block table and indexed out of range. The assert poisoned the CUDA
  context for the rest of the process: 8 failures and 7 errors on the L4, nearly all in
  unrelated tests. The first CUDA failure in a run is the only one to trust.

- **The profiler can't see inside a graph replay.** `torch.profiler` records a replay
  as one launch with no kernels under it, so graph mode has no per-part breakdown. Profile
  eager to find where time goes, and time graph mode with a synchronized wall clock.

## Decode is launch-bound until the batch is large

On an NVIDIA L4 in float16, a batch-1 decode step at `de6119d` took 31.22 ms and issued
1,245 kernel launches, about 25 µs each through Python, ATen and the CUDA runtime
(`bench/profile_cpu.py --dtype float16`). The GPU was idle for most of it. Two fixes
cut the launch count without changing outputs: RoPE's cos/sin are computed once per
forward rather than once per layer, and RMSNorm uses `F.rms_norm` (still upcasting to
fp32). The large fix is CUDA-graph decode behind `--cuda-graphs`: one replay per step,
with batch and context padded up to buckets. [docs/cuda-graphs.md](docs/cuda-graphs.md)
has the design. On the L4 in float16 it took the batch-1 step from 28.67 to 5.93 ms
(`bench/profile_decode.py --dtype float16 [--cuda-graphs]` at `aa11060`).

Padding a step up to its bucket costs real work, so padding was measured on its own
(`bench/graph_padding.py --dtype float16`). Once `enable_gqa` landed it cost −3% to +6%
in 34 of 36 measurements, and graphs beat eager everywhere except batch 20 to 28 at 2,900
tokens (1.00x, 1.00x, 0.93x). A rule that sent some steps back to eager was tried and
dropped: fitted to the old costs, it sent batch-32 steps to an eager path slower than
the graph.

## GQA without copying K/V

Qwen2.5-0.5B has 14 query heads and 2 KV heads. The first version expanded K/V with
`repeat_kv` before SDPA, a 7x copy of the whole gathered context every layer. At batch
32, context 2048 that copy took 27.60 ms of a 68.31 ms eager step on the L4 in float16.
`F.scaled_dot_product_attention(..., enable_gqa=True)` groups the heads inside the
kernel instead. The step dropped to 34.14 ms eager and 26.92 ms in a graph, and the
logits were bit-identical on the default backend (`tests/test_gqa.py` checks this on
CPU, MPS and CUDA in fp16 and bf16). `repeat_kv` survives only as the tests' reference.

## Attention backends disagree at near ties

With a boolean mask, PyTorch's default CUDA SDPA backend is the memory-efficient
kernel. FlashAttention refuses masks; cuDNN accepts them and was 7x faster at batch 32,
context 2048 (1.30 against 9.52 ms of attention, L4, float16). It sits behind
`--attention-backend cudnn` and is not the default.

Its greedy tokens are not identical to the default backend's, and the reason is
rounding. `bench/compare_backends.py` compares default, cuDNN and math
against an fp32 teacher-forced reference. The only splits (fp16 at step 26, bf16 at step
36 of one request) came at near ties: fp32 separated the two candidates by 0.0012 and
0.009, while every backend's error on that difference was 0.027 to 0.043 in fp16 and 0.20
to 0.25 in bf16. The default backend was at an exact tie both times and won by argmax
order. PyTorch's own math backend split from it in the same place. [NOTES.md](NOTES.md)
has the numbers. An exact-match greedy test across backends therefore tests luck at ties.
A fair test allows a split only where both backends rank the two candidates within a
dtype's noise of each other, so that is what cuDNN's greedy test now checks, together
with a teacher-forced bound: cuDNN's largest logit error against fp32 may be at most 1.2x
the default backend's. On the L4 it was 1.18x in fp16 and 1.00x in bf16, so the fp16 bound
has little room. The default backend keeps its exact-match tests.

## dtype policy

fp32 on CPU and MPS by default, bf16 on Ampere+, fp16 on Turing (T4 has no hardware bf16).
All L4 performance numbers in this repo are float16, since bf16 isn't batch-invariant
here (README, Tests).
Parity thresholds are dtype-dependent and live in the tests; fp16 drifts enough over 24
layers that a tight logit bound is meaningless, so performance dtypes are validated
behaviourally instead.
