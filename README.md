# mini-vllm

A small LLM inference server written from scratch to understand how systems like vLLM work. It has a paged KV cache, continuous batching, prefix caching, and an OpenAI-compatible streaming API, in about 1,600 lines of Python. PyTorch handles the matmuls; the memory management, scheduling, batching and streaming are my own code.

Model: Qwen2.5-0.5B-Instruct. Tested on Apple M5 (MPS), NVIDIA T4 and NVIDIA L4 (CUDA).

## Overview

| File | Role |
|---|---|
| `config.py` | Parses a HuggingFace `config.json`, picks the dtype |
| `request.py` | A request: prompt, sampling params, generated tokens, status |
| `model.py` | Qwen2 decoder (RMSNorm, RoPE, GQA, SwiGLU) and weight loading |
| `cache.py` | Paged KV cache: block pool, allocator, prefix cache |
| `scheduler.py` | Continuous batching: who runs each step, who gets preempted |
| `engine.py` | The loop: schedule, batch, forward, sample |
| `sampler.py` | Batched sampling with per-request temperature, top-k, top-p |
| `detokenizer.py` | Incremental detokenization that doesn't split UTF-8 characters |
| `server.py` | FastAPI server, OpenAI-compatible, SSE streaming |

**Paged KV cache.** A sequence's KV lives in 16-token blocks scattered through a pool, and each request keeps a block table mapping logical positions to physical blocks. It is a page table applied to attention, so no request reserves a worst-case contiguous span.

**Continuous batching.** Scheduling is redone every iteration. A request that finishes frees its slot immediately, and a new arrival joins the next forward pass.

**Chunked prefill.** A long prompt is prefilled in chunks (512 tokens by default, `--prefill-chunk-tokens`) with decode steps in between, so it cannot stall the requests already generating. That is not free: each chunk is its own forward pass, so a long prompt's first token comes later. See [Chunked prefill](#chunked-prefill) for what it costs and when it helps.

**Prefix caching.** Each full block gets a chained hash, so requests sharing a prompt prefix reuse the same blocks. The allocator's refcounts make the sharing safe.

One design rule ties these together: attention never allocates cache memory. It receives the cache and metadata as arguments, which is why the cache could move from contiguous to paged without touching `model.py`.

## Results

16 concurrency slots, fp16, every figure a median of 3 warmed runs. Reproduce with `bench/benchmark.py`. Unless a section says otherwise, the L4 figures come from commit `e5ed6b0` on a GCP `g2-standard-4` (one L4); the M5 and T4 figures predate the latest scheduler changes. [NOTES.md](NOTES.md) logs every GPU run with its commit and command.

### Decode step

NVIDIA L4, float16, milliseconds per decode step (median), measured with:

```bash
python bench/profile_decode.py --dtype float16 [--cuda-graphs]
```

| batch | context | eager, `aa11060` | CUDA graphs, `aa11060` | eager, `b26f0d5` | CUDA graphs, `b26f0d5` |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 28.67 | 5.93 | 24.70 | 5.84 |
| 8 | 2048 | 34.76 | 18.77 | 32.23 | 10.84 |
| 16 | 2048 | 36.26 | 36.13 | 32.76 | 15.83 |
| 32 | 512 | 35.92 | 18.83 | 35.56 | 10.96 |
| 32 | 2048 | 68.31 | 68.30 | 34.14 | 26.92 |

At small batches a decode step was mostly host overhead: at batch 1, context 128, the GPU sat idle for 22.66 of 28.67 ms while Python issued 1,245 kernel launches at about 25 µs each (`bench/profile_cpu.py` at `de6119d`). CUDA-graph decode (`--cuda-graphs`, off by default) replays the whole forward with one launch; see [docs/cuda-graphs.md](docs/cuda-graphs.md). At large batch and long context the GPU itself was the limit, because K/V was copied 7x to expand 2 KV heads to 14 query heads before attention. `b26f0d5` lets SDPA group the heads (`enable_gqa=True`) instead, which more than halved the batch-32, 2048-token step.

Offline throughput with the command below went from 381.8 tok/s eager to 843.1 tok/s with graphs at `aa11060`, and 884.0 tok/s with graphs at `b26f0d5` (L4, float16):

```bash
python bench/benchmark.py offline --num-requests 64 --max-tokens 64 --max-num-seqs 16 \
    --dtype float16 [--cuda-graphs]
```

cuDNN attention is available behind `--attention-backend cudnn` (CUDA only, off by default). It makes the batch-32, 2048-token graph step 16.69 ms instead of 26.92, and offline throughput with graphs was 853.4 tok/s against 884.0 for the default (L4, float16, `bench/profile_decode.py --dtype float16 --cuda-graphs --attention-backend cudnn` at `32ca436`). Its greedy tokens can differ from the default backend's at near ties; see [Tests](#tests).

Our paged decode kernel is behind `--attention-backend paged`: **experimental, CUDA only, off by default**. It reads K/V through the block table without the copy, splits each context into 256-token partitions across thread blocks, and passes the full suite (286 tests on the L4). With graphs at context 2048 it beats the default at every batch size, 1.22x at batch 1 (6.71 against 8.17 ms) up to 2.31x at batch 32 (11.52 against 26.57 ms), and beats cuDNN at batch 8, 16 and 32 (1.08x, 1.23x, 1.47x; 11.52 against 16.89 ms at batch 32). It is not faster everywhere. At batch 1 it ties cuDNN (6.71 against 6.46 ms at context 2048, within cuDNN's run-to-run variation), and it is slightly slower than the default at batch 1, context 512 (by 0.22 ms) and batch 8, context 128 (by 0.28 ms), where attention is a small part of the step. At batch 32, context 2048 its 24 layers took 3.47 ms of GPU time, 232 GB/s of K/V. Offline throughput with graphs was 893.1 tok/s against 875.0 default and 824.3 cuDNN (L4, float16, `d079e96`, `bench/profile_decode.py --dtype float16 --cuda-graphs --attention-backend paged`; [NOTES.md](NOTES.md) has every config, and the first version's slower results).

With graphs, serving TPOT p50 fell from 28.1 to 5.9 ms at 2 arrivals/s and from 39.1 to 11.6 ms at 8/s; TTFT p50 stayed 28 to 29 ms (L4, float16, `9671708`, `bench/benchmark.py serving --num-requests 40 --long-every 6 --long-prompt-words 1500 --dtype float16 --rate R [--cuda-graphs]`).

### Latency under load

40 requests, Poisson arrivals at 8/s.

| scheduling | TTFT p50 | TTFT p99 | TPOT p50 | tokens/s |
|---|---:|---:|---:|---:|
| continuous (M5) | 25 ms | 49 ms | 28.0 ms | 208.9 |
| static (M5) | 491 ms | 1072 ms | 25.4 ms | 184.9 |
| continuous (T4) | 30 ms | 60 ms | 36.3 ms | 197.5 |
| static (T4) | 741 ms | 1273 ms | 34.0 ms | 165.6 |

Median time-to-first-token improves 19.8x on the M5 and 24.7x on the T4, because a new request joins the next forward pass instead of waiting for the running batch to drain. Per-token latency (TPOT) is slightly worse with continuous batching on both, since new prefills are interleaved with decoding. Chunked prefill has since been added to bound that stall; these figures predate it.

### Chunked prefill

L4, float16. 40 requests with Poisson arrivals, every 6th prompt about 1,580 tokens and the rest about 26, 32 concurrency slots, median of 3:

```bash
python bench/benchmark.py serving --rate R --num-requests 40 --long-every 6 \
    --long-prompt-words 1500 --prefill-chunk-tokens C --dtype float16
```

Each run measures chunked and unchunked prefill back to back on one engine, so each chunk size has its own unchunked row.

| arrivals | prefill | TTFT p50 | TTFT p99 | ITL p99 | ITL max |
|---|---|---:|---:|---:|---:|
| 1/s | chunks of 256 | 34 ms | 427 ms | 66.8 ms | 98.6 ms |
| 1/s | unchunked, same run | 34 ms | 42 ms | 69.4 ms | 107.0 ms |
| 1/s | chunks of 512 | 33 ms | 228 ms | 65.3 ms | 97.2 ms |
| 1/s | unchunked, same run | 33 ms | 42 ms | 65.3 ms | 97.4 ms |
| 2/s | chunks of 256 | 34 ms | 443 ms | 75.2 ms | 131.2 ms |
| 2/s | unchunked, same run | 33 ms | 65 ms | 74.5 ms | 108.6 ms |
| 2/s | chunks of 512 | 33 ms | 237 ms | 73.1 ms | 97.7 ms |
| 2/s | unchunked, same run | 33 ms | 42 ms | 74.5 ms | 111.0 ms |

On the L4, chunking showed no stall benefit at these loads. The worst gap between two tokens (ITL max) was 97 to 131 ms chunked and 97 to 111 ms unchunked: an unchunked 1,580-token prefill costs about as much as one decode step here, so there is no stall to break up. Chunking does delay long prompts' first token. TTFT p99 rose from 42 to 65 ms unchunked to 228 to 237 ms with 512-token chunks and 427 to 443 ms with 256, because each chunk is a separate forward pass with a decode step in between. Median TTFT and throughput did not change.

Chunking pays off where a long prefill is slow compared with a decode step. On the M5 in fp16, at 2 arrivals/s with 256-token chunks, five trials alternating chunked and unchunked on one engine gave an ITL max of 73 to 305 ms chunked against 300 to 476 ms unchunked, lower in every pair. M5 runs vary about 2x from run to run, and these predate a fix that stopped early chunks from attending over the whole prompt's blocks. The default is 512 tokens because it halves the first-token delay of 256 on the L4.

### Offline throughput

64 requests, output lengths 17 to 64 tokens (mean 39).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/results/throughput-dark.png">
  <img alt="Throughput against concurrency limit, continuous vs static batching"
       src="bench/results/throughput-light.png">
</picture>

| engine | M5 tokens/s | T4 tokens/s | L4 tokens/s |
|---|---:|---:|---:|
| mini-vllm, continuous | 400.2 | 354.9 | 312.0 |
| mini-vllm, static | 336.6 | 281.5 | 243.5 |
| HuggingFace `generate()`, batched | 381.8 | 349.4 | 307.9 |

Continuous batching is 1.19x faster than static on the M5, 1.26x on the T4 and 1.28x on the L4. A static batch runs until its longest member finishes, so it spends extra forward passes (310 vs 245) on slots that have already finished.

Against HuggingFace it is a tie (1.05x, 1.02x and 1.01x). On raw offline throughput this engine matches the existing library; paged memory and mid-flight admission come on top. HuggingFace is capped at the same batch size, since giving one side a bigger memory budget would not be a fair comparison.

Throughput on the T4 as the concurrency limit grows:

| max concurrent | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| continuous, tok/s | 36.3 | 68.4 | 124.7 | 207.6 | 330.7 | 452.7 | 594.0 |
| static, tok/s | 36.1 | 57.3 | 99.4 | 166.1 | 273.3 | 421.1 | 593.5 |

There is no gap at one slot (nothing to batch) or at 64 (every request fits in one wave). The gap exists in between, when requests outnumber slots, which is the normal situation for a server. The same shape appears on both devices.

### Prefix caching

8 requests sharing a 317-token system prompt.

| device | cache | cold TTFT (1st) | warm TTFT (rest) | tokens reused |
|---|---|---:|---:|---:|
| M5 | on | 103 ms | 27 ms | 2,128 |
| M5 | off | 59 ms | 45 ms | 0 |
| T4 | on | 408 ms | 30 ms | 2,128 |
| T4 | off | 35 ms | 29 ms | 0 |

On the M5, warm TTFT is 1.66x faster. On the T4 there is no latency gain (0.98x). My guess is that a 317-token prefill on a 0.5B model takes only a few milliseconds on a T4, so fixed per-step overhead dominates and skipping the prefix saves almost nothing. I have not verified this. The mechanism works on both devices (2,128 tokens reused, outputs identical to the uncached run). The 408 ms cold request on the T4 is likely one-time CUDA warmup; I haven't isolated it.

The L4 shows the same picture with the benchmark's defaults (16 requests sharing a 213-token prefix, float16): warm TTFT was 33 ms with the cache and 33 ms without (1.01x), with 3,120 tokens reused. The first request took 439 ms with the cache on and 34 ms with it off; the cache-on run goes first, so this again looks like CUDA warmup rather than the cache.

### Notes

Paged attention is not faster per step than a contiguous cache: gathering blocks in PyTorch copies K/V every step, where a fused kernel would read it in place. Paging buys more concurrent sequences per GB, not raw speed. On the L4 in float16 at `b26f0d5`, that gather took 4.93 ms of a 34.14 ms eager step at batch 32, context 2048, and 0.07 ms at batch 1, context 128 (`bench/profile_decode.py --dtype float16`).

An earlier version of this README reported 6.6x over "static batching", but that baseline never actually batched. It is fixed (static now fills a wave and drains it, as HuggingFace does), and the honest offline number is 1.19x. Benchmarks are also warmed up first, since cold runs varied by up to 10x.

## Quick start

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,serving]"
python -m mini_vllm.server --model Qwen/Qwen2.5-0.5B-Instruct --dtype float16
```

Open <http://127.0.0.1:8000> for the demo UI: streaming chat on the left, live scheduler state on the right (running and waiting requests, KV utilisation, preemptions, prefix-cache hits, throughput). The "fire 8 concurrent" button sends eight requests at once; they share forward passes and finish at about 4.5x the throughput of the same work run one at a time (109.6 vs 24.5 tok/s on the M5).

Any OpenAI client works:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    messages=[{"role": "user", "content": "Explain paging in one sentence."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

The engine can also be driven directly. `step()` runs one forward pass and advances every live request:

```python
from mini_vllm import LLMEngine, SamplingParams

engine = LLMEngine("Qwen/Qwen2.5-0.5B-Instruct")
engine.add_request("a", engine.encode("Name a colour."), SamplingParams(max_tokens=32))
engine.add_request("b", engine.encode("Name a fruit."), SamplingParams(max_tokens=32))

while engine.has_unfinished_requests():
    for out in engine.step():
        print(out.request_id, out.new_token_ids, out.finished)
```

`GET /stats` returns live scheduler state.

## Deployment

`deploy/` runs the server in a container with Prometheus and Grafana, and `bench/loadgen.py` replays a real traffic trace against it to find the highest rate that meets a latency SLO. On one L4 in float16 (Azure conversation trace, SLO TTFT p99 ≤ 1 s and ITL p99 ≤ 100 ms) that was 1 req/s with the default backend and 2 req/s with the experimental paged backend. Setup, metrics, the dashboard and known limitations: [docs/deployment.md](docs/deployment.md).

## Running on a GPU

[`bench/kaggle.ipynb`](bench/kaggle.ipynb) runs the full test suite and benchmarks on Kaggle (Accelerator: GPU T4 x2) or Colab, including logit parity against HuggingFace on CUDA. Both free tiers are Turing (sm_75), which is why attention is implemented directly rather than relying on FlashAttention-2 (Ampere or newer).

## Tests

```bash
pytest -m 'not slow'  # 237 fast tests: allocator, scheduler, sampler, model, graphs, kernel, server
pytest -m slow    # 53 more against real weights (~1GB download on first run)
```

The T4 results in this README predate the latest scheduler changes. The most important ones:

| Test | Protects |
|---|---|
| `test_greedy_output_is_independent_of_batching` | Batching never changes a request's output |
| `test_output_survives_preemption` | A preempted and recomputed request ends on identical tokens |
| `test_prefix_cache_does_not_change_output` | Reusing a cached prefix matches recomputing it |
| `test_prefill_logits_match_hf` | fp32 logits match HuggingFace |
| `test_greedy_decode_matches_hf` | 32 greedy tokens match HuggingFace exactly |
| `test_eviction_skips_blocks_a_request_still_holds` | Eviction never frees memory a live sequence uses |
| `test_stop_string_straddling_a_token_boundary` | Stop strings spanning two tokens are still caught |

bf16 isn't batch-invariant. On an L4, `test_accelerator_batch_invariance` fails in bf16, on the current code and on the version before chunked prefill alike. Batching moved logits by up to 0.94, and at one token a 0.125 lead, one bf16 step at that magnitude, became an exact tie, so greedy decoding picked the other token. The test passes in fp16 (logits moved by at most 0.07) and fp32 (at most 0.00004). The accelerator tests therefore run in fp16 on CUDA, where the test can still catch a real batching bug.

The cuDNN backend's greedy test is relaxed; the default backend's exact-match tests are not. cuDNN's tokens matched the default backend's except at one near tie per dtype, after the model had already ended its answer: fp32 separated the two candidates by 0.0012 (fp16) and 0.009 (bf16), while every backend's error on that difference, the default's included, reached 0.043 and 0.25 (L4, `bench/compare_backends.py`). The default backend sat on an exact tie both times, so exact matching tested which way a tie broke. The test now requires the tokens to match up to the first split, and at the split both picks to be in both backends' top two and within 0.0625 (fp16) or 0.25 (bf16) of each other. A second test feeds every backend the same tokens and requires cuDNN's largest logit error against fp32 to be at most 1.2x the default backend's: on the L4 it was 0.2072 against 0.1760 in fp16 (1.18x, close to the limit) and 2.9518 for both in bf16.

## Structured output

`response_format` (`json_object` or `json_schema`) constrains generation to JSON with xgrammar (`pip install 'mini-vllm[structured]'`). Each constrained request's matcher fills a token bitmask on the host. The sampler applies it to the raw logits, before temperature, top-k and top-p, and the request finishes when the grammar does. Unconstrained requests in the same batch are untouched. Schema keywords that xgrammar 0.2.9 compiles but does not enforce are refused with a 400, not silently ignored. A UTF-8 guard ANDed into each mask keeps the output strict RFC 3629 UTF-8 with no raw control characters, which xgrammar alone does not. On the L4 at batch 32 with every request constrained, it costs +5.0% step time on the default backend and +6.9% on paged (+12% and +16% before a profile-guided fix to the sampler's mask step). Details, the supported keywords and the limitations: [docs/structured-output.md](docs/structured-output.md).

## Limitations and roadmap

Not implemented yet:

- **Fused paged-attention kernel: decode only, experimental.** Behind `--attention-backend paged`. With graphs it beats the default at context 2048 at every batch size and cuDNN at batch 8 to 32; at batch 1 it ties cuDNN, where two launches per layer (partition and merge) set a floor of about 28 µs per call (see [Results](#results) and [docs/paged-attention.md](docs/paged-attention.md)). Not done: prefill through the kernel, and making it the default. FlashAttention-2 is not a drop-in: its paged cache needs pages of a multiple of 256 tokens (ours are 16), and its wheels stop at torch 2.8.
- **Overlap scheduling: measured, not built.** Preparing step N+1 on the host while the GPU runs step N only pays if the GPU sits idle between steps. On the L4 (float16, CUDA graphs, paged backend, `bench/gpu_idle.py`) it was idle 2.05% of the time at concurrency 8 and 2.77% at 32. The gate, fixed before the run, was 10%. Through the HTTP server under loadgen it was 7.1-9.4%. Both figures are lower bounds (see NOTES.md, 2026-12-31). `--measure-gpu-idle` exports the measurement.
- **Tensor parallelism.** Single-GPU only. Planned.
- **Batched prefill, swap-to-CPU, speculative decoding, quantisation.** Preempted requests are recomputed rather than swapped.

## Design notes

[DESIGN.md](DESIGN.md) covers the internals and the problems I ran into, including why `generate(do_sample=False)` isn't greedy decoding and why paged decode can't be bit-identical to a contiguous cache.
