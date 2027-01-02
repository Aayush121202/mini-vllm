# Measurement notes

A dated log of the GPU runs behind the numbers in [README.md](README.md) and
[DESIGN.md](DESIGN.md): what ran, where, and what came out. Every run is one GCP
`g2-standard-4` with one **NVIDIA L4** (sm_89), torch 2.16.0+cu132, model
Qwen2.5-0.5B-Instruct, **float16** unless a line says otherwise. Each run shut its VM down
by itself and copied the raw output to the bucket.

Commands are run from the repo root. Commit hashes are the code that ran; later commits
changed the numbers, so check which commit a figure belongs to before comparing.

## 2026-12-25: CPU-side profile of decode (`de6119d`)

```bash
python bench/profile_cpu.py --dtype float16
```

At batch 1, context 128, a decode step took 31.22 ms and issued 1,245 kernel launches,
about 25 µs each. The GPU was busy for about 1 ms of it. This motivated computing
RoPE once per forward, the fused RMSNorm and CUDA-graph decode.

## 2026-12-25: RoPE once, fused RMSNorm, CUDA-graph decode (`aa11060`)

```bash
python bench/profile_decode.py --dtype float16 [--cuda-graphs]
python bench/benchmark.py offline --num-requests 64 --max-tokens 64 --max-num-seqs 16 \
    --dtype float16 [--cuda-graphs]
```

| batch | context | eager step | graph step |
|---:|---:|---:|---:|
| 1 | 128 | 28.67 ms | 5.93 ms |
| 8 | 2048 | 34.76 ms | 18.77 ms |
| 16 | 2048 | 36.26 ms | 36.13 ms |
| 32 | 2048 | 68.31 ms | 68.30 ms |

Offline throughput went from 381.8 tok/s eager to 843.1 tok/s with graphs. At batch 32,
context 2048, graphs saved nothing, because the GPU was really busy: `repeat_kv` copied
K/V 7x (27.60 ms) and attention took 27.50 ms.

## 2026-12-26: serving with and without graphs (`9671708`, `perf/graph-fallback`)

```bash
python bench/benchmark.py serving --num-requests 40 --long-every 6 --long-prompt-words 1500 \
    --dtype float16 --rate R [--cuda-graphs]
```

| arrivals | mode | TTFT p50 | TPOT p50 | ITL p99 | tokens/s |
|---|---|---:|---:|---:|---:|
| 2/s | eager | 28 ms | 28.1 ms | 57.8 ms | 36.0 |
| 2/s | CUDA graphs | 29 ms | 5.9 ms | 34.2 ms | 36.7 |
| 8/s | eager | 28 ms | 39.1 ms | 114.1 ms | 129.7 |
| 8/s | CUDA graphs | 29 ms | 11.6 ms | 65.3 ms | 140.8 |

Continuous batching, 512-token chunks, median of 3. That branch's fallback rule never
fired in these runs (0 fallbacks in 9,720 replays), so these are plain graph-mode numbers.
The branch was later deleted: its rule sent some batch-32 steps to a slower eager path,
and `enable_gqa` removed the reason for it.

The same run timed `enable_gqa` against `repeat_kv` followed by SDPA (24 attention calls
replayed as one graph, `bench/attention_gqa.py`, on that deleted branch). At batch 32,
context 2048: 58.45 ms with `repeat_kv`, 16.71 ms with `enable_gqa` on the default
backend, and 6.09 ms with cuDNN and `enable_gqa`. The logits were bit-identical for the
default backend. End to end, a graph step at batch 32, context 2010 went from 68.28 to
27.20 ms.

## 2026-12-26: `enable_gqa` adopted (`d9eea71`, merged as `b26f0d5`)

```bash
python -m pytest -q -rs                                   # 128 passed
python bench/graph_padding.py --dtype float16
python bench/profile_decode.py --dtype float16 [--cuda-graphs]
python bench/profile_cpu.py --dtype float16
python bench/benchmark.py offline --num-requests 64 --max-tokens 64 --max-num-seqs 16 \
    --dtype float16 --cuda-graphs
```

On the L4, `tests/test_gqa.py` passed in fp16 and bf16: same greedy tokens as expanding
K/V first, and logits within 0.05 (fp16) and 0.25 (bf16). It also passed on an Apple M5
(CPU and MPS) in fp16 and bf16, and on CPU in fp32.

| batch | context | eager step | graph step |
|---:|---:|---:|---:|
| 1 | 128 | 24.70 ms | 5.84 ms |
| 1 | 2048 | 31.15 ms | 8.16 ms |
| 8 | 2048 | 32.23 ms | 10.84 ms |
| 16 | 2048 | 32.76 ms | 15.83 ms |
| 32 | 512 | 35.56 ms | 10.96 ms |
| 32 | 2048 | 34.14 ms | 26.92 ms |

At batch 32, context 2048, eager: gather 4.93 ms, attention 9.52 ms, MLP 3.40 ms, the
rest 3.28 ms, GPU idle 12.95 ms. Offline throughput with graphs: 884.0 tok/s.

Padding to a graph bucket now costs about nothing. Across 33 batch and context configs
(36 measurements), padded eager steps were within −3% to +6% of unpadded ones, except
+12% at batch 28, 2,900 tokens. Graphs were faster everywhere except batch 20 to 28 at
2,900 tokens, where they were 1.00x, 1.00x and 0.93x of eager.

## 2026-12-26: cuDNN attention behind a flag (`32ca436`)

```bash
python bench/profile_decode.py --dtype float16 [--cuda-graphs] --attention-backend cudnn
python bench/benchmark.py offline --num-requests 64 --max-tokens 64 --max-num-seqs 16 \
    --dtype float16 --cuda-graphs --attention-backend cudnn
```

| batch | context | graph step, default | graph step, cuDNN |
|---:|---:|---:|---:|
| 1 | 2048 | 8.16 ms | 6.30 ms |
| 8 | 2048 | 10.84 ms | 8.08 ms |
| 16 | 2048 | 15.83 ms | 10.70 ms |
| 32 | 2048 | 26.92 ms | 16.69 ms |

Eager attention at batch 32, context 2048 took 1.30 ms with cuDNN against 9.52 ms with the
default. Offline throughput with graphs was 853.4 tok/s; its first trial ran at
226 tok/s because it included capture.

### Why cuDNN's greedy tokens differ: rounding at near ties

`test_real_model_cudnn_gives_the_same_greedy_tokens` failed in all four configurations
(graphs on and off, fp16 and bf16): request r3 parted from the default backend. To see
why, `bench/compare_backends.py` reran that workload under the default, cuDNN and math
backends, recorded every step's logits, and teacher-forced each backend's tokens through
the model in fp32 with the math backend as the reference.

```bash
python bench/compare_backends.py --dtype float16 --graphs both    # and --dtype bfloat16
```

r3 is "List three prime numbers:" with 40 tokens and no stop tokens, so it answers, emits
`<|im_end|>` and `<|endoftext|>`, then keeps generating made-up text. Both splits fall in
that text, at the first differing token between default and cuDNN:

| dtype | step | candidates | fp32 gap | default gap | cuDNN gap | math gap | gap error before the split |
|---|---:|---|---:|---:|---:|---:|---:|
| fp16 | 26 | `:` / ` beings` | 0.0012 for `:` | 0 (exact tie, `:`) | 0.031 for ` beings` | 0.016, ` beings` eager, `:` in graphs | 0.027 to 0.043 |
| bf16 | 36 | ` of` / ` in` | 0.009 for ` of` | 0 (exact tie, ` in`) | 0.125 for ` of` | split earlier, at step 26 | 0.20 to 0.25 |

The "gap error before the split" is each backend's largest error, against fp32, on the
difference between the two candidate logits over the steps up to the split. It is 25 to
200 times the fp32 gap, so any of the three backends could land on either side. The
default backend lands on an exact tie both times and wins by argmax order: right in fp16,
wrong in bf16, where cuDNN picks fp32's token. The math backend, PyTorch's reference
implementation, also parts from the default at step 26 in both dtypes. Over the whole
shared prefix, cuDNN's largest logit error against fp32 was 0.158 in fp16 (default
0.152, math 0.161 to 0.177) and 1.455 in bf16 (default 1.424, math 1.50 to 1.58).

So the difference is rounding at near ties, not a cuDNN bug. Graphs on and off gave the
same splits and the same gaps. A tie-aware version of the test passed in all four
configurations on the same run: where the tokens first differ, both picks must be in
each backend's top two, within 0.0625 (fp16) or 0.25 (bf16) of each other.

### The cuDNN test relaxed, and merged (`56e548c`, merged as `ebfd427`)

For cuDNN only, the exact greedy match was replaced by that tie-aware check, because
exact matching across backends tests which way a tie breaks (above). The default
backend's exact-match tests are unchanged. A teacher-forced check was added: every
backend is fed the fp32 math backend's greedy tokens, prefill then batched decode as
the engine runs them, and cuDNN's largest logit error against fp32 over all steps must
be at most 1.2x the default backend's.

```bash
python -m pytest -q -rs                                   # 144 passed, 0 failed, 0 skipped
python bench/compare_backends.py --dtype float16 --graphs both    # and --dtype bfloat16
```

| dtype | default | cuDNN | math | cuDNN / default |
|---|---:|---:|---:|---:|
| fp16 | 0.1760 | 0.2072 | 0.1836 | 1.18 |
| bf16 | 2.9518 | 2.9518 | 3.20 to 3.27 | 1.00 |

Teacher-forced max |logit − fp32| over all steps, the same with graphs on and off,
except math in bf16 (3.2016 off, 3.2721 on). The fp16 ratio is close to the 1.2 limit.
The Mac (Apple M5) full suite passed too, with the 16 CUDA-only tests skipped.

## 2026-12-29: paged decode backend benchmarked (`c6290f7`)

NVIDIA L4, float16, torch 2.16.0+cu132, cuDNN 92801, nvcc 13.2, driver 580.196.07.

```bash
python -m pytest -q -rs                                   # 263 passed, 0 failed, 0 skipped
python bench/profile_decode.py --dtype float16 [--cuda-graphs] --attention-backend B
python bench/benchmark.py offline --num-requests 64 --max-tokens 64 --max-num-seqs 16 \
    --dtype float16 --cuda-graphs --attention-backend B    # B = default, cudnn, paged
```

Step times are medians of 10 timed steps, in ms. "Kernel" is the paged kernel's GPU time
per eager step (24 layers) from the profiler's op table, which counts per step: the
default backend's attention kernel there was 9.30 ms against 9.51 ms from its own range.
"n/a" means the kernel was not among the 8 ops kept. Peak extra memory is per eager step,
in MiB, default / cuDNN / paged; with graphs it was identical for all three (1 to 28 MiB).

| batch | context | graph, default | graph, cuDNN | graph, paged | eager, default | eager, cuDNN | eager, paged | kernel | peak extra |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 5.84 | 5.74 | 6.33 | 25.44 | 28.15 | 21.67 | n/a | 8 / 8 / 8 |
| 1 | 512 | 6.35 | 6.13 | 9.28 | 31.55 | 34.64 | 26.80 | 3.63 | 8 / 8 / 8 |
| 1 | 2048 | 8.08 | 6.16 | 19.95 | 31.96 | 35.38 | 27.02 | 14.11 | 9 / 9 / 8 |
| 8 | 128 | 6.51 | 6.58 | 7.22 | 32.99 | 36.20 | 28.15 | 1.19 | 10 / 10 / 10 |
| 8 | 512 | 7.24 | 6.86 | 10.52 | 33.26 | 36.03 | 28.28 | 4.32 | 10 / 10 / 10 |
| 8 | 2048 | 10.79 | 8.01 | 23.37 | 33.04 | 36.33 | 28.16 | 16.87 | 16 / 16 / 10 |
| 16 | 128 | 6.83 | 6.88 | 7.38 | 33.45 | 36.43 | 28.36 | n/a | 14 / 14 / 14 |
| 16 | 512 | 8.18 | 7.48 | 10.67 | 33.45 | 36.48 | 28.52 | 4.33 | 14 / 14 / 14 |
| 16 | 2048 | 15.55 | 10.74 | 23.67 | 34.58 | 36.75 | 29.04 | 16.84 | 24 / 24 / 14 |
| 32 | 128 | 7.56 | 7.30 | 7.71 | 34.27 | 37.09 | 28.34 | 1.23 | 28 / 28 / 28 |
| 32 | 512 | 10.82 | 8.54 | 11.05 | 34.86 | 40.30 | 28.77 | 4.41 | 28 / 28 / 28 |
| 32 | 2048 | 26.61 | 16.51 | 24.81 | 35.79 | 37.98 | 30.45 | 17.14 | 41 / 41 / 28 |

With graphs, the paged backend is slower than cuDNN in every config and slower than the
default in every config but batch 32, context 2048. The default and cuDNN numbers are
within about 0.3 ms of the 2026-12-26 runs.

The kernel's time barely grows with batch (14.11 ms at batch 1, 17.14 ms at batch 32,
context 2048), so it is latency-bound, not bandwidth-bound: 1.8 GB/s at batch 1 and
47 GB/s at batch 32 against the rated 300 GB/s. Each thread block (one per sequence and
KV head, 4 warps) walks its whole context alone, and every token costs seven dependent
warp reductions, one per query head, plus an exponential. 2 to 64 blocks on 58 SMs leave
almost nothing to hide that latency with.

cuDNN's attention after the gather took about 1.5 ms at batch 32, context 2048, below
the 2.7 ms floor in the table below. Not verified: each layer's freshly gathered K/V is
34 MB, which fits the L4's 48 MB L2, so attention may read it from cache. If so, that
floor is too pessimistic for gather-then-attend.

Eager, paged is the fastest in every config, by 3.8 to 5.3 ms over the default: eager
is launch-bound, and the kernel replaces the gather, the mask and SDPA launches.

Offline with graphs, median of 3: default 867.7 tok/s, cuDNN 830.7 (its first trial,
with capture, 224), paged 864.1. These contexts stay under about 100 tokens, where
attention is a small part of a step. Peak `nvidia-smi` memory: 1690, 1694 and 1668 MiB.

## 2026-12-30: paged decode kernel v2, split context (`d079e96`)

NVIDIA L4, float16, torch 2.16.0+cu132, cuDNN 92801, nvcc 13.2, driver 580.196.07.
Version 2 splits each context into 256-token partitions, one thread block each, and
merges them; a warp scores 4 tokens at once (8 lanes of 16-byte loads per token), and
scores go to shared memory before the softmax, so no token waits on another.

The first attempt (`a3f9141`) did not compile: the dispatch macro also built float64,
where a head_dim-128 token would need 64 lanes, and the kernel's static_assert stopped
it. `d079e96` builds only float32, float16 and bfloat16 and refuses other dtypes. That
run took 11.3 minutes and ran no tests.

```bash
python -m pytest -q -rs                                   # 286 passed, 0 failed, 0 skipped
python bench/paged_kernel.py --dtype float16
python bench/profile_decode.py --dtype float16 --cuda-graphs --attention-backend B
python bench/benchmark.py offline --num-requests 64 --max-tokens 64 --max-num-seqs 16 \
    --dtype float16 --cuda-graphs --attention-backend B    # B = default, cudnn, paged
```

Decode step with graphs, median of 10 steps, ms. "v1" is the 2026-12-29 run of the
first kernel. Speedups above 1 mean paged is faster.

| batch | context | default | cuDNN | paged v2 | paged v1 | vs default | vs cuDNN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 5.90 | 5.80 | 5.85 | 6.33 | 1.01x | 0.99x |
| 1 | 512 | 6.39 | 6.42 | 6.61 | 9.28 | 0.97x | 0.97x |
| 1 | 2048 | 8.17 | 6.46 | 6.71 | 19.95 | 1.22x | 0.96x |
| 8 | 128 | 6.61 | 6.86 | 6.88 | 7.22 | 0.96x | 1.00x |
| 8 | 512 | 7.39 | 7.34 | 7.25 | 10.52 | 1.02x | 1.01x |
| 8 | 2048 | 10.78 | 8.47 | 7.84 | 23.37 | 1.38x | 1.08x |
| 16 | 128 | 6.92 | 7.25 | 6.99 | 7.38 | 0.99x | 1.04x |
| 16 | 512 | 8.25 | 7.80 | 7.56 | 10.67 | 1.09x | 1.03x |
| 16 | 2048 | 15.48 | 10.99 | 8.97 | 23.67 | 1.73x | 1.23x |
| 32 | 128 | 7.62 | 7.70 | 7.44 | 7.71 | 1.02x | 1.03x |
| 32 | 512 | 10.94 | 8.77 | 8.34 | 11.05 | 1.31x | 1.05x |
| 32 | 2048 | 26.57 | 16.89 | 11.52 | 24.81 | 2.31x | 1.47x |

The goal, beating the default at context 2048 at every batch size, is met: 1.22x,
1.38x, 1.73x and 2.31x at batch 1, 8, 16 and 32. The stretch goal, beating cuDNN, is
met at context 2048 for batch 8, 16 and 32 (1.08x, 1.23x, 1.47x) but not at batch 1
(6.71 ms against 6.46, 0.96x).

Where paged is slower:
- Against the default: batch 1, context 512 (by 0.22 ms), batch 8, context 128
  (0.28 ms) and batch 16, context 128 (0.07 ms). The default's own step times moved by
  at most 0.15 ms between this run and the last, so the first two are small but real
  losses, not noise.
- Against cuDNN: batch 1 at contexts 128, 512 and 2048 (by 0.05, 0.20 and 0.25 ms) and
  batch 8, context 128 (0.02 ms). cuDNN's step times moved by up to 0.48 ms between
  runs, so all four are within its run-to-run variation: at batch 1 the two are tied,
  not a clear loss or win.

The kernel's GPU time per eager step (24 layers, from the profiler's op table) was
3.47 ms at batch 32, context 2048, against 17.14 ms for v1: 232 GB/s of K/V, 77% of
the rated 300. At batch 16, context 2048 it was 1.78 ms (227 GB/s). Elsewhere it did
not make the 8 ops the profiler keeps.

One layer's attention alone (`bench/paged_kernel.py`, 24 back-to-back calls in a CUDA
graph, µs per call). It replays the same layer, so K/V that fits in the 48 MB L2 is
read from cache: the rates above 300 GB/s are that, and the step-level numbers above
are the ones to trust.

| batch | context | default | cuDNN | paged | paged GB/s | paged vs default | vs cuDNN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 18.0 | 11.9 | 14.8 | 4 | 1.21x | 0.80x |
| 1 | 512 | 36.2 | 14.4 | 27.8 | 9 | 1.30x | 0.52x |
| 1 | 2048 | 106.5 | 14.5 | 27.8 | 38 | 3.83x | 0.52x |
| 1 | 4096 | 199.5 | 17.3 | 28.2 | 74 | 7.07x | 0.61x |
| 8 | 128 | 20.9 | 12.8 | 15.0 | 35 | 1.39x | 0.85x |
| 8 | 512 | 42.5 | 15.9 | 27.6 | 76 | 1.54x | 0.57x |
| 8 | 2048 | 140.2 | 25.6 | 31.6 | 265 | 4.43x | 0.81x |
| 8 | 4096 | 271.2 | 37.7 | 36.2 | 463 | 7.48x | 1.04x |
| 16 | 128 | 26.4 | 13.2 | 15.0 | 70 | 1.75x | 0.88x |
| 16 | 512 | 60.7 | 18.5 | 29.8 | 141 | 2.04x | 0.62x |
| 16 | 2048 | 232.3 | 39.7 | 36.3 | 462 | 6.40x | 1.09x |
| 16 | 4096 | 659.3 | 264.4 | 74.5 | 450 | 8.85x | 3.55x |
| 32 | 128 | 41.1 | 15.6 | 16.4 | 128 | 2.51x | 0.95x |
| 32 | 512 | 116.4 | 24.1 | 31.5 | 266 | 3.69x | 0.76x |
| 32 | 2048 | 663.6 | 255.6 | 79.0 | 425 | 8.40x | 3.24x |
| 32 | 4096 | 1421.2 | 750.9 | 297.0 | 226 | 4.79x | 2.53x |

At batch 1 the kernel is flat at about 28 µs per call from 512 to 4,096 tokens, against
14 to 17 µs for cuDNN: a fixed cost of two launches (partition and merge) and a small
grid, not bandwidth.

Offline with graphs, median of 3: default 875.0 tok/s, cuDNN 824.3, paged 893.1. Peak
`nvidia-smi` memory: 1690, 1694 and 1668 MiB. Eager paged steps were 21.89 ms (batch 1,
context 128) to 31.27 ms (batch 32, context 2048), with peak extra memory 8 to 28 MiB.

## 2026-12-30: long-context serving, default vs cuDNN vs paged (`66a1086`)

NVIDIA L4, float16, torch 2.16.0+cu132, cuDNN 92801, nvcc 13.2. Before the benchmark the
VM ran `pytest -q -rs tests/test_paged_attention.py tests/test_paged_backend.py
tests/test_long_context_serving.py`: 146 passed.

```bash
python bench/long_context_serving.py --dtype float16 --out results/long_context
```

48 requests per run, prompts of 1,500 to 3,000 tokens (exact token counts), outputs of 64
to 256 tokens, Poisson arrivals, greedy, prefix cache off. One process holds three
engines, all with CUDA graphs, 512-token chunked prefill, `max_num_seqs` 32 and 8,192
blocks. Each trial runs rates 1, 2, 4 and 8, and at each rate the three backends in a
rotating order, on the same prompts and arrivals. Before timing, each engine ran four
long requests and recorded a graph for every batch bucket and every context bucket from
1,500 to 3,256 tokens (56 graphs). TTFT counts from the scheduled arrival, so a request
that arrives during a step includes its wait. Peak GPU memory (nvidia-smi) was 10.4 GB.

Median of 3 trials, with min-max in brackets:

| rate | backend | TTFT p50 ms | TTFT p99* ms | TPOT p50 ms | TPOT p99* ms | ITL p99 ms | out tok/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | default | 177 [175-179] | 406 [396-433] | 11.87 | 17.61 | 39.1 | 167 [161-181] |
| 1 | cuDNN | 29,982 [9,788-64,137] | 54,279 | 298.11 | 474.94 | 1,727.2 | 77 [49-99] |
| 1 | paged | 164 [142-164] | 349 [304-381] | 7.75 | 11.37 | 34.4 | 170 [163-186] |
| 2 | default | 227 [216-229] | 558 [557-651] | 21.26 | 34.10 | 70.8 | 310 [299-320] |
| 2 | cuDNN | 28,955 [22,237-43,152] | 45,247 | 189.55 | 393.51 | 1,750.9 | 110 [86-121] |
| 2 | paged | 197 [168-199] | 411 [400-541] | 10.14 | 18.40 | 36.9 | 325 [315-351] |
| 4 | default | 961 [471-1,063] | 2,982 [2,203-3,193] | 45.32 | 63.39 | 84.9 | 416 [409-423] |
| 4 | cuDNN | 25,012 [9,017-28,058] | 47,793 | 203.58 | 383.61 | 1,723.3 | 123 [113-129] |
| 4 | paged | 345 [315-352] | 958 [797-988] | 18.29 | 34.86 | 62.6 | 588 [559-599] |
| 8 | default | 2,488 [1,868-2,983] | 7,753 [7,132-8,166] | 52.07 | 60.74 | 84.5 | 439 [427-441] |
| 8 | cuDNN | 2,106 [1,367-2,480] | 5,844 [5,520-6,026] | 41.25 | 50.14 | 77.7 | 551 [540-557] |
| 8 | paged | 1,636 [888-1,896] | 3,828 [3,507-4,311] | 30.38 | 41.60 | 64.6 | 686 [665-698] |

\* Per-request p99s over 48 requests are near the maximum: with this percentile rule,
the p99 is the slowest request. ITL p99 is over every token gap, so it is not affected.

- **Paged is fastest at every rate.** Its median decode step on the GPU was 6.4-9.4 ms,
  against 9.3-24.7 ms for the default. At rate 4 its TPOT is 2.5x lower and it produces
  41% more tokens per second. The median prefill step is the same for both (about 26-27 ms),
  since prefill runs on SDPA in both.
- **Rate 8 saturates all three.** The waiting queue reached 16-27 requests, the decode
  batch hit the 32-request limit, the queue took 5-12 s to drain after the last
  arrival, and TTFT for the last third of requests was 3-6x that of the first third. The
  default backend was already queueing at rate 4 (up to 11 waiting, late-request TTFT
  1.4-2.0 s); paged at rate 4 drained within about 2.5 s.
- **No preemptions** in any run.
- **Three graphs were recorded during timing** (default and paged once each at rate 1,
  cuDNN once at rate 4), about 70-80 ms each for default and paged. The cause is the
  tiny-chunk caveat below: a 1-token prefill chunk at context 1 runs through the
  decode-graph path, and this benchmark recorded graphs only for contexts from 1,500
  tokens. The server's warm-up (on `deploy/observe`) records every context bucket from 1.

### Caveat: cuDNN builds a plan per prefill shape

cuDNN's numbers at rates 1-4 are prefill stalls, not decode. Its decode steps were normal
(11-15 ms median), but 56-177 prefill steps per run took about 830 ms each, nearly all of
them odd-sized chunks. At rate 8 there were none: rate 8 replays the same prompts as the
earlier rates of its trial, so every shape had been seen. That fits cuDNN building and
caching an execution plan for each new (query length, KV length) shape. Real traffic
rarely repeats shapes, so this would hit a cuDNN deployment all the time; warm-up cannot
cover every prompt length. cuDNN stays an experimental flag, off by default.

### Caveat: leftover prefill budget makes tiny chunks

The scheduler gives prefill 512 tokens between two decode steps. When one prompt's last
chunk uses part of that budget, the next prompt's first chunk gets the remainder, which
can be a single token. Chunks under 64 tokens were 4% of the default backend's prefill
steps here (113 of 2,930), about 3.1 s of GPU time over all its runs, each paying a
full 24-layer forward pass. They also make extra prefill shapes, which feeds the cuDNN
caveat. (The 113 counts every chunk under 64 tokens, prompts' last pieces included.)
Fixed by a minimum chunk size, measured below (`4ef908e`).

## 2026-12-30: the compose stack on the L4, capacity under an SLO (`821fb3a`)

NVIDIA L4 (driver 580.196.07), float16, torch 2.16.0+cu132 inside the
`nvidia/cuda:13.2.1-devel-ubuntu24.04` image built from the repo's `Dockerfile`, on a
`g2-standard-4` VM (4 vCPU, 16 GB). The CUDA 13.2 container ran on driver 580 without
`NVIDIA_DISABLE_REQUIRE`. Inside the built image the paged kernel compiled with nvcc
(sm_89) and `pytest tests/test_paged_attention.py tests/test_paged_backend.py
tests/test_metrics.py tests/test_loadgen.py` gave 161 passed.

The stack is `deploy/docker-compose.yml`: server (`--dtype float16 --cuda-graphs
--num-blocks 8192 --max-num-seqs 32`, prefix cache on), Prometheus scraping every 1 s,
Grafana and its renderer. Warm-up before `/ready` returned 200 recorded all 140 graph
buckets (batch 1-32 × context up to 4,096) in 12.9 s (default) and 10.7 s (paged); the
server was healthy about 35 s after start. One loadgen invocation per sweep, which waits
for the server to go idle between rates:

```bash
ATTENTION_BACKEND=default docker compose -f deploy/docker-compose.yml --profile screenshots up -d
ATTENTION_BACKEND=default docker compose -f deploy/docker-compose.yml --profile load run --rm --no-deps loadgen \
  --mode trace --trace conv --seed 0 --num-requests 200 --slo-ttft-ms 1000 --slo-itl-ms 100 \
  --label s1_default --rates 2 4 6 8 10 12 16   # default sweeps: --rates 1 2 4 ... 16
```

200 requests from the Azure 2023 conversation trace, time-scaled to each mean rate, the
same requests and arrival pattern for every run. Inputs p50 898, p90 1,316 tokens; 10
inputs over 3,072 tokens were clipped to 3,072 and 4 raised to the minimum; outputs p50
183, max 594, none clipped; `ignore_eos`, so every request produced exactly its trace
length (0 off target). SLO: TTFT p99 ≤ 1,000 ms and ITL p99 ≤ 100 ms. The four sweeps
ran in the order default, paged, paged, default, with screenshots rendered only between
sweeps. Default failed at 2/s in its first sweep, so 1/s was added to both default sweeps.

| rate | s1 default TTFT p99 / ITL p99 | s4 default | s2 paged | s3 paged |
|---:|---|---|---|---|
| 1 | 273 / 47.7 ms ✓ | 288 / 52.2 ms ✓ | not run | not run |
| 2 | 4,583 / 76.2 ms | 5,155 / 83.8 ms | 340 / 66.0 ms ✓ | 368 / 67.7 ms ✓ |
| 4 | 18,338 / 92.9 ms | 18,763 / 92.0 ms | 6,412 / 73.3 ms | 6,360 / 72.4 ms |
| 8 | 31,386 / 94.8 ms | 31,461 / 96.3 ms | 15,092 / 76.8 ms | 15,270 / 75.8 ms |
| 16 | 41,642 / 103.2 ms | 41,131 / 99.0 ms | 22,637 / 86.4 ms | 22,489 / 90.7 ms |

| rate | s1 / s4 default TPOT p50 | s2 / s3 paged TPOT p50 | s1 / s4 default out tok/s | s2 / s3 paged out tok/s |
|---:|---:|---:|---:|---:|
| 2 | 20.5 / 22.2 ms | 10.0 / 10.4 ms | 440 / 436 | 457 / 457 |
| 4 | 31.0 / 31.2 ms | 17.5 / 17.6 ms | 622 / 619 | 791 / 791 |
| 8 | 36.6 / 36.9 ms | 21.0 / 21.2 ms | 742 / 741 | 1,061 / 1,060 |
| 16 | 38.8 / 38.5 ms | 23.9 / 23.9 ms | 767 / 771 | 1,191 / 1,192 |

Rates 6, 10 and 12 are in `results/s*_summary.md`. TTFT p99 over 200 requests is the
third-slowest request.

- **Capacity at this SLO: default 1/s, paged 2/s**, the same in both repeats of each.
  Neither met it at the next tested rate. Between the two repeats of one backend, TTFT
  p99 moved by at most 12.5% (default, 2/s), TPOT p50 by at most 8% and throughput by
  at most 1%. Comparing default's better repeat with paged's worse one, default's TPOT
  p50 is 1.6-2.0x paged's and its TTFT p99 1.8-12x, and paged produces 5% (2/s) to 56%
  (16/s) more tokens per second, so the difference is measurable at every rate.
- **TTFT, not ITL, sets the limit.** ITL p99 stayed under 100 ms for paged at every rate
  (max 90.7 ms) and for default up to 10/s; at 12/s and 16/s default's first sweep
  went over (101.3 and 103.2 ms) and its second stayed just under (99.1 and 99.0 ms). TTFT p99 grows from queueing: the waiting queue peaked at
  127-128 requests (default) and 103 (paged), with all 32 running slots full. Default's
  output throughput levels off at about 765 tok/s by 10/s, paged's at about 1,190 tok/s.
- **No preemptions, no graph recordings after warm-up, no 429s or 400s** in any run.
- **Client against server TTFT:** the client's mean TTFT was 4-12 ms above the server's,
  largest at 16/s
  (HTTP, SSE and the loadgen container).
- **Every request hit the prefix cache for one 16-token block**: Qwen's chat template
  inserts the same default system prompt when none is given. 3,200 cached prompt tokens
  per 200 requests, under 2% of the prompt tokens.
- **The KV-use panel is not a pressure signal.** It reached 100% in every sweep, and read
  95% at the end of a sweep with nothing running: the gauge counts blocks the prefix
  cache keeps after a request finishes, which are evicted only when a new allocation
  needs them. No preemption happened. A separate gauge for evictable cached blocks would
  make this panel useful.
- **Shared CPUs.** Loadgen, Prometheus, Grafana and the renderer ran on the same 4 vCPUs
  as the server. Sampled every 15 s with `docker stats`: server mean 77% of one vCPU
  (p90 104%, max 115%); loadgen 13-22% mean; renderer 14% mean, peaks of 276% while
  rendering between sweeps; Grafana and Prometheus under 5% mean. `vmstat` over the whole
  run: 68% idle on average, 5% at the lowest. The server's step loop is one Python
  thread, so a vCPU near 100% for it is the expected ceiling, and the host was not
  saturated overall; contention between containers was not measured directly.

Raw results, Prometheus series for all 12 panels and the Grafana PNGs per sweep are in
`~/mini-vllm-results/l4-compose/` (not in the repo).

## 2026-12-30: minimum prefill chunk, main against the fix (`4ef908e`)

The fix: if the budget left before the next decode is under `min_prefill_chunk_tokens`
(64, `--min-prefill-chunk-tokens`), a decode runs first. If nothing can decode, the
budget resets and a full chunk runs, so a lone long prompt is never held up. A prompt's
last piece may still be shorter than 64. While anything can decode, the 512-token budget
per step is still a hard cap.

NVIDIA L4, float16, torch 2.16.0+cu132, nvcc 13.2. Main (`d3b8b51`) and the branch
(`4ef908e`) ran on the same VM from two checkouts. Before the benchmark, the branch ran
`pytest -q tests/test_min_prefill_chunk.py tests/test_chunked_prefill.py
tests/test_scheduler.py tests/test_batching.py tests/test_engine.py
tests/test_cuda_graphs.py tests/test_paged_backend.py tests/test_long_context_serving.py
tests/test_metrics.py`: 100 passed. Each run:

```bash
cd <checkout> && PYTHONPATH=<checkout> python bench/long_context_serving.py --dtype float16 \
  --backends default paged --trials 1 --seed S --out <dir>
```

That is the long-context workload above (48 requests, prompts of 1,500 to 3,000
tokens, rates 1, 2, 4 and 8, prefix cache off). Seeds 0, 1 and 2 ran in alternating
order: main then branch, branch then main, main then branch. Before each run a check
recorded which `scheduler.py` that checkout imported and its commit, saved with that
run's results.

A chunk counts as a prompt's last piece when the next prefill step starts a new prompt:
the scheduler finishes one prompt before admitting another, and no run had a preemption.

| | prefill steps | chunks < 64 tokens, not a last piece | their GPU time | graph recordings during timing |
|---|---:|---:|---:|---:|
| main, default | 2,929 | 42 | 1,159 ms | 1 |
| main, paged | 2,915 | 35 | 959 ms | 1 |
| branch, default | 2,893 | 0 | 0 | 0 |
| branch, paged | 2,884 | 0 | 0 | 0 |

The sums are over 3 seeds × 4 rates. Main's two graph recordings were both at seed 1,
rate 1: a 1-token first chunk at context 1 runs through the decode-graph path, and this
benchmark records graphs only for contexts from 1,500 tokens. Prompts' last pieces
under 64 tokens still occur on both versions (3 to 12 per run).

**There was no measurable latency or throughput difference.** For each backend and rate,
the medians over the three seeds of TTFT p50 and p99, TPOT p50, ITL p99 and throughput
differ between main and the branch by less than the spread across seeds (0 of 40
comparisons outside it). The branch's medians are lower in most rows, most visibly near
saturation, but within the spread:

| backend, rate | metric | main per seed | branch per seed | spread |
|---|---|---|---|---:|
| default, 8 | TTFT p50 | 2,543 / 2,938 / 1,847 ms | 2,284 / 2,863 / 1,796 ms | 1,091 ms |
| paged, 8 | TTFT p50 | 1,699 / 1,909 / 774 ms | 1,516 / 1,745 / 841 ms | 1,134 ms |
| paged, 4 | TTFT p99* | 943 / 866 / 903 ms | 818 / 743 / 899 ms | 156 ms |
| default, 4 | throughput | 427 / 421 / 413 tok/s | 431 / 424 / 413 tok/s | 18 tok/s |

\* Over 48 requests, near the maximum.

That fits the size of the saving: about 1 s of GPU time per backend, over 12 runs
that took 310 s in total (17-46 s each) on main's default backend.

## 2026-12-31: structured output and the overlap-scheduling gate (`0a5a54c`)

One VM: NVIDIA L4, float16, torch 2.16.0+cu132, nvcc 13.2, driver 580.196.07, 4 vCPUs.
The xgrammar version on the VM was not recorded: the package was installed as
`xgrammar>=0.2.9,<0.3` and the script's version print failed (xgrammar has no
`__version__`). The Mac runs 0.2.9.

Tests first: `pytest -m "not slow"` passed 440 of 440, none skipped (so every CUDA test
ran), and `pytest -m slow tests/test_structured_output_slow.py` passed 6 of 6.

### Structured output: cost per decode step

```bash
python bench/structured_overhead.py --dtype float16 --cuda-graphs --backends default paged \
  --batch-sizes 1 8 32 --trials 3
```

Every request in the batch is constrained, by an array-of-digits schema that cannot
finish within the 128 output tokens, so every run decodes the same steps. The table
gives the host step time, the median of 3 trials (the CUDA-event step time is within
0.05 ms of it everywhere). "Grammar only" turns the UTF-8 guard off, to isolate its cost.
The server always runs grammar + guard.

| backend | batch | unconstrained | grammar only | grammar + guard | guard's share | mask fill: grammar → + guard |
|---|---:|---:|---:|---:|---:|---:|
| default | 1 | 5.98 ms | 6.34 | 6.32 | −0.01 | 0.068 → 0.085 ms |
| default | 8 | 6.60 | 7.06 | 7.13 | +0.07 | 0.266 → 0.377 |
| default | 32 | 8.64 | 9.50 | 9.67 | +0.17 | 0.884 → 1.29 |
| paged | 1 | 6.03 | 6.34 | 6.40 | +0.06 | 0.068 → 0.085 |
| paged | 8 | 6.42 | 6.90 | 6.94 | +0.03 | 0.266 → 0.374 |
| paged | 32 | 7.13 | 8.07 | 8.28 | +0.22 | 0.889 → 1.29 |

- **At batch 32 with every request constrained, structured output costs +12% step time
  on default (8.64 → 9.67 ms) and +16% on paged (7.13 → 8.28 ms).** TPOT at batch 32:
  11.9 → 13.1 ms (default), 10.6 → 11.7 ms (paged).
- **The guard:** about 13 µs of mask fill per constrained row on the VM's CPU (2.3 µs
  for the AND alone on the Mac). Building its tables took 0.53 and 0.72 s at warm-up.
- **Compiling this schema:** 1.4 to 1.5 ms cold, 0.07 ms from the cache.
- **Open, not profiled:** the mask fill does not appear to be hidden behind the forward
  pass. The masks are filled after the forward is queued, so the fill was meant to
  overlap it. But the extra step time is about the host fill time at every batch size
  (+0.86 ms against 0.88 ms of fill, default at batch 32, grammar only), which would
  not happen if it overlapped.
  **Corrected 2027-01-02:** a profile showed the fill *is* hidden. The cost came from the
  sampler: a blocking index upload, then a heavy mask step on an idle GPU. See the
  2027-01-02 section.

### Step 4a: GPU idle time, and the gate

The rule, fixed before the results were seen (`a937581`): the gate is decided by the
paged backend in `bench/gpu_idle.py`, at concurrency 8 and at 32. At each, take the
median idle fraction over the trials. Overlap scheduling is built only if both medians
are at least 10%. Everything else is supporting evidence.

What is measured (`mini_vllm/idle.py`):
- Busy is a step's GPU stream time, from its first GPU work to the end of sampling.
- Idle is the gap from one step's end to the next step's launch, counted only if work
  was pending at every step boundary in it.
- Gaps with nothing to do are no-work time, not idle. Steps with a constrained request
  are excluded.
- Idle fraction = idle ÷ (busy + idle).

```bash
python bench/gpu_idle.py --dtype float16 --cuda-graphs --backends default paged \
  --concurrency 1 8 32 --num-requests 32 --input-tokens 128 1024 --output-tokens 64 192 --trials 3
```

| backend | concurrency | idle per trial | median | gap p50 | gap p99 | output tok/s |
|---|---:|---|---:|---:|---:|---:|
| **paged** | **8** | 2.05, 2.02, 2.07% | **2.05%** | 0.16 ms | 0.27-0.28 ms | 859-876 |
| **paged** | **32** | 3.02, 2.67, 2.77% | **2.77%** | 0.26-0.29 ms | 0.40-0.65 ms | 1,728-1,846 |
| paged | 1 | 1.41, 1.38, 1.40% | 1.40% | 0.09 ms | 0.13-0.15 ms | 153-155 |
| default | 1 | 1.37, 1.32, 1.36% | 1.36% | 0.09 ms | 0.15-0.17 ms | 143-144 |
| default | 8 | 1.67, 1.78, 1.76% | 1.76% | 0.16 ms | 0.27-0.30 ms | 704-731 |
| default | 32 | 1.86, 2.07, 2.03% | 2.03% | 0.28-0.36 ms | 0.48-0.59 ms | 1,149-1,203 |

Every run had 0 no-work gaps, 0 constrained steps, 0 preemptions and 0 graph recordings.
Sampling took about 13-17 µs of GPU time per step.

**The gate failed: 2.05% and 2.77%, against 10%. So overlap scheduling is not built.**

Supporting evidence, not deciding: the server with `--measure-gpu-idle` under
`bench/loadgen.py --mode poisson --rates 1 2 4 --num-requests 60 --input-tokens 128 1024
--output-tokens 32 256`, with loadgen on the same 4 vCPUs as the server.

| backend | 1 req/s | 2 req/s | 4 req/s |
|---|---:|---:|---:|
| default: idle | 7.1% | 7.9% | 8.5% |
| paged: idle | 7.7% | 8.6% | 9.4% |
| no-work time left out (default / paged) | 28.1 / 30.0 s | 5.8 / 7.0 s | 0.5 / 0.7 s |

- Idle rises with rate and stays under 10% at every rate. The difference from in-process
  (2-3%) is the server's own host work between steps (the asyncio handoff, HTTP), plus
  loadgen competing for the same CPUs.
- Every rate met the SLO (TTFT p99 at most 75 ms, ITL p99 at most 37.4 ms), with 0
  errors, 0 preemptions and 0 graph recordings.

**Limit: idle is a lower bound.** A step's busy window starts at its first GPU operation,
the input upload inside `runner.execute`. The host's remaining input preparation (the
attention metadata, staging into the graph buffers) runs after that point. It counts as
busy even while the GPU waits for it, so the true idle time, and what overlap could
hide, may be somewhat larger. To reach 10% at concurrency 32 would take about 0.7 ms
more per step. That part was not measured: it would need a mark just before the forward
launches.

## 2027-01-02: why a constrained step cost more, and the fix (`251d768`)

The 2026-12-31 note guessed that the mask fill was not hidden behind the forward pass.
A profile showed that was wrong: **the fill is hidden.** The cost came after the forward,
from two things in the sampler.

One VM: NVIDIA L4, float16, CUDA graphs, torch 2.16.0+cu132, nvcc 13.2, xgrammar 0.2.9
(read from the installed package's metadata on the VM), 4 vCPUs. Main (`d79249b`) and
the branch (`251d768`) ran from two checkouts. Each run recorded which `structured.py`
it imported. Before it was measured, the branch passed `pytest -m "not slow"
tests/test_structured_output.py tests/test_sampler.py tests/test_engine.py
tests/test_structured_overhead.py tests/test_cuda_graphs.py` on the GPU: 208 passed.

### The profile

```bash
python bench/profile_structured.py --dtype float16 --cuda-graphs --backends default paged \
  --batch-sizes 8 32 --trace
```

This splits each decode step with CUDA events and host timers, wrapping the engine's
pieces without changing them. It decodes 64 tokens, every request constrained, with
medians over the decode steps. Main, batch 32:

| | default | paged |
|---|---:|---:|
| host mask fill | 1.24 ms | 1.25 ms |
| steps where the forward was still running on the GPU when the fill ended | 100% | 100% |
| fill time not hidden behind the forward | 0.002 ms | 0.002 ms |
| host time in the sampler | 6.47 ms | 5.54 ms |
| GPU span of the mask step | 0.77 ms | 0.80 ms |
| accept + UTF-8 guard advance (host, after the ids come back) | 0.32 ms | 0.33 ms |

At batch 8, the fill was also hidden on every step (0.38 ms of fill, 0.002 ms not
hidden).

- **The sampler waited for the whole forward.** It uploaded the constrained row indices
  with `torch.tensor(rows, device=cuda)`, a copy from pageable memory that synchronises
  the stream. The host sat in the sampler for about 6 ms, the forward pass, before it
  could launch the mask.
- **The mask step then ran on an idle GPU and was heavy:** about 0.4 ms at batch 8 and
  0.8 ms at batch 32. It unpacked 32 × 151,936 bits through int32 intermediates about
  32× the bitmask's size, then gathered and scattered the fp32 logits.
- **The rest is serial host work after the sync:** xgrammar's accept plus the guard's
  advance, about 0.33 ms at batch 32.

### The fix

- The sampler uploads the row indices from pinned memory without blocking. When every
  row is constrained, in order, it passes no indices at all.
- `apply_token_mask` unpacks through a 256 × 8 lookup table, one gather per byte, and
  skips the gather and scatter when every row is constrained.
- The output is exactly that of the old code: tested on random masks, on CPU and on
  the L4.

With the fix, the sampler's host time is 0.40-0.45 ms and the mask step's GPU span
0.03 ms (batch 8) and 0.11 ms (batch 32).

### Re-measured on the same VM

```bash
python bench/structured_overhead.py --dtype float16 --cuda-graphs --backends default paged \
  --batch-sizes 8 32 --trials 2
```

This ran four times, in the order main, branch, branch, main. The table gives the median
of the 4 trials per version. Grammar + guard (what the server runs) against
unconstrained:

| backend | batch | unconstrained, main / branch | constrained, main | constrained, branch | cost, main → branch |
|---|---:|---|---:|---:|---|
| default | 8 | 6.61 / 6.59 ms | 7.13 | 6.79 | +8.0% → +3.0% |
| default | 32 | 8.60 / 8.60 | 9.66 | 9.03 | +12.3% → +5.0% |
| paged | 8 | 6.38 / 6.39 | 6.96 | 6.58 | +8.9% → +3.0% |
| paged | 32 | 7.03 / 7.03 | 8.19 | 7.52 | +16.5% → +6.9% |

- **The fix cuts the cost of structured output by about 60% at every point measured.**
  The versions' trial ranges do not overlap in any constrained row. For example,
  default at batch 32: main 9.57-9.83 ms against the branch's 9.03-9.07 ms.
- Unconstrained steps are unchanged: the medians are within 0.02 ms, inside the spread.
- **What is left at batch 32 (about 0.43-0.49 ms)** is mostly the serial accept and
  guard advance (0.33 ms), plus the smaller mask step (0.11 ms).

## What a custom paged-attention kernel could still save

From the 2026-12-26 profiles. The floor is reading K and V once at the L4's rated
300 GB/s: batch × context × 12,288 bytes per step (24 layers, 2 KV heads, head_dim 64,
fp16). "Could save" is the measured gather plus attention, minus that floor, so it is an
upper bound.

| batch | context | graph step, default | could save | graph step, cuDNN | could save vs cuDNN |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 5.84 ms | 0.45 ms (8%) | 5.71 ms | 0.31 ms (5%) |
| 1 | 2048 | 8.16 ms | 2.49 ms (31%) | 6.30 ms | 0.29 ms (5%) |
| 8 | 2048 | 10.84 ms | 3.24 ms (30%) | 8.08 ms | 0.69 ms (9%) |
| 16 | 512 | 8.29 ms | 1.57 ms (19%) | 7.42 ms | 0.46 ms (6%) |
| 16 | 2048 | 15.83 ms | 5.44 ms (34%) | 10.70 ms | 1.57 ms (15%) |
| 32 | 512 | 10.96 ms | 2.90 ms (26%) | 8.84 ms | 0.72 ms (8%) |
| 32 | 2048 | 26.92 ms | 11.77 ms (44%) | 16.69 ms | 3.72 ms (22%) |

At small batch most of a step is the MLP (about 2.8 ms) and the rest of the model (about
2.7 ms, of which `lm_head` is 1.1 ms). Those are bound by reading the weights, and no
attention kernel changes them.

FlashAttention-2 is not a drop-in: its paged KV cache needs a page size that is a
multiple of 256 (ours is 16), and its latest release (v2.8.3.post2) ships wheels only
for CUDA 12 with torch 2.4 to 2.8.

## 2026-12-29: paged decode kernel, correctness on the L4 (`3b89910`)

Three runs, each a self-deleting VM with a maximum run time. Only the third ran tests.

1. The image (`common-cu129-ubuntu-2404-nvidia-580`) has no g++: the kernel failed to
   build (`cannot execute 'cc1plus'`). torch 2.16 has no CUDA 12 wheel, so the run used
   torch 2.13.0+cu129, under which 6 existing GPU tests failed that pass on 2.16+cu132.
2. g++ installed, but adding NVIDIA's apt repo hit the dpkg lock held by the image's
   boot-time apt job, and the tiny test extension then failed on a missing `Python.h`.
   No tests ran.
3. Waiting for the lock and adding `python3-dev` fixed both. Installed g++ 13.3,
   `python3-dev` and CUDA 13.2's `cuda-nvcc` with the headers torch's CUDA headers
   include (cudart, cccl, cuBLAS, cuSPARSE, cuSOLVER, cuRAND, nvrtc, nvtx); no driver
   package. A tiny extension built and ran first.

Run 3: NVIDIA L4, torch 2.16.0+cu132, cuDNN 92801, nvcc 13.2 (V13.2.86), built with
`-O3 -lineinfo -gencode=arch=compute_89,code=sm_89`, no warnings.
`pytest -q -rs tests/test_paged_attention.py`: 92 passed. `pytest -q -rs`: 236 passed,
0 failed, 0 skipped. No tolerance was changed. The kernel is not yet timed.

## GCP spend

22 runs, 405.3 VM-minutes in total by the Compute audit log, about $5.99 at $0.887/h
(L4 $0.691/h, 4 vCPU, 16 GB RAM, 100 GB disk, asia-southeast1 list prices). The two
cuDNN diagnosis runs took 6.5 and 6.7 minutes and the final cuDNN suite run 9.7. The
three kernel correctness runs took 11.2, 7.0 and 12.9 (about $0.46), and the paged
benchmark run 21.0 ($0.31). Kernel v2: the run that did not compile took 11.3
($0.17), the full run 19.0 ($0.28). The long-context serving run took 34.9 ($0.52), and the compose stack run 60.0 ($0.89).
Minimum prefill chunk: the first attempt stopped itself at its import check after 13.6
minutes ($0.20), before any test or benchmark. The check ran `python -c` from the
branch's directory, which Python searches before `PYTHONPATH`, so both checkouts appeared
to import the branch. The check was fixed to launch the way the benchmark does,
reproduced on the Mac first, and the rerun took 39.7 ($0.59). Structured output and
the idle gate: 20.9 ($0.31). The mask-apply profile and fix: 23.5 ($0.35).
