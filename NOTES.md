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

14 runs, 182.4 VM-minutes in total by the Compute audit log, about $2.70 at $0.887/h
(L4 $0.691/h, 4 vCPU, 16 GB RAM, 100 GB disk, asia-southeast1 list prices). The two
cuDNN diagnosis runs took 6.5 and 6.7 minutes and the final cuDNN suite run 9.7. The
three kernel correctness runs took 11.2, 7.0 and 12.9 (about $0.46), and the paged
benchmark run 21.0 ($0.31).
