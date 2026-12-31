# Deployment: container, metrics, dashboards and capacity

mini-vllm can run as a service: an OpenAI-compatible server in a container, scraped by
Prometheus, shown in Grafana, and driven by a load generator that finds the highest
request rate a GPU sustains within a latency SLO. This page covers how to run it, what
each signal means, and what one L4 measured.

## The stack

`deploy/docker-compose.yml` starts four services. All ports bind to 127.0.0.1, so on a
VM reach them through an SSH tunnel.

| service | image | port | role |
|---|---|---|---|
| `server` | `mini-vllm:gpu`, built from `Dockerfile` | 8000 | the engine and HTTP API |
| `prometheus` | `prom/prometheus:v3.17.0` | 9090 | scrapes `server:8000/metrics` every 1 s |
| `grafana` | `grafana/grafana:13.4.1` | 3000 | the provisioned `mini-vllm` dashboard, anonymous read-only |
| `renderer` | `grafana/grafana-image-renderer:v5.12.15` | none | PNG rendering, profile `screenshots` only |

`loadgen` is a fifth service under the profile `load`. It is not started by `up`, and it
waits until the server is healthy.

The server runs `--dtype float16 --cuda-graphs --num-blocks 8192 --max-num-seqs 32`
with the prefix cache on. `ATTENTION_BACKEND` (default `default`) selects the attention
backend, and `SERVER_EXTRA_ARGS` adds further flags. The 8,192 blocks are 32 sequences
× ⌈4,096 / 16⌉. Every request then fits at the longest length loadgen sends (3,072
prompt + 1,024 output tokens), so the KV pool can never be too small to hold the running
batch, and preemption cannot happen for that reason.

### The image

The GPU image is based on `nvidia/cuda:13.2.1-devel-ubuntu24.04` with torch 2.16.0
(cu132). It is the devel image because it carries nvcc and the CUDA headers. With g++
and `python3-dev` added, the experimental paged kernel (`--attention-backend paged`)
can compile inside the container on first use. Compiled kernels are cached in the
`torch-extensions` volume, and model weights in the `models` volume, so neither is baked
into the image. The image runs as a non-root user (UID 1000). Built on the L4 VM, it was
20.5 GB.

## Running it

On a machine with an NVIDIA GPU and the NVIDIA Container Toolkit:

```bash
docker compose -f deploy/docker-compose.yml up --build -d
curl -s 127.0.0.1:8000/ready          # 503 until warm-up ends, then 200 with a report
open http://127.0.0.1:3000            # Grafana, dashboard "mini-vllm"

docker compose -f deploy/docker-compose.yml --profile load run --rm loadgen \
  --mode trace --trace conv --seed 0 --num-requests 200 \
  --rates 1 2 4 8 --slo-ttft-ms 1000 --slo-itl-ms 100
```

Loadgen writes one JSON file per rate, plus a summary table, to `deploy/results/`.

On a Mac (no CUDA), add the CPU override:

```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.cpu.yml up --build -d
```

The override builds `mini-vllm:cpu` from `ubuntu:24.04` with CPU torch wheels (arm64
works). It runs float32 with 4 sequences and 160 blocks, and caps loadgen at 512 input
and 128 output tokens (160 = 4 × ⌈640 / 16⌉). It is for checking that the stack works,
not for measuring anything. On a Mac with little free memory the container VM swaps, and
decoding slows to seconds per token.

## Readiness and warm-up

`/health` answers as soon as the process is up. `/ready` returns 503 until warm-up has
finished, so a load balancer or orchestrator sends no traffic to a cold server. The
image's `HEALTHCHECK` probes `/ready`, and compose starts loadgen only once it passes.

Warm-up runs on the engine thread before serving:

1. One prefill at the longest allowed prompt, so every prefill chunk shape has run once.
2. A decode at every batch size bucket that fits the pool.
3. With `--cuda-graphs`, a graph recorded for every batch bucket × every context bucket
   up to the graph limit. On the L4 that was 140 graphs: batches 1, 2, 4, 8, 16, 24 and
   32, contexts up to 4,096 tokens. They took 12.9 s (default backend) or 10.7 s
   (paged), and warm-up as a whole took 16-19 s.
4. The prefix cache is emptied, so warm-up prompts cannot produce false hits later.

Because of step 3, a graph is never recorded while serving: recording one stalls every
running request for tens of milliseconds. `/ready` returns the warm-up report as JSON,
and the same numbers are exported as `mini_vllm_warm_up{what=...}`.

Warm-up uses the real engine, so **its activity shows in the gauges before `/ready`
turns 200**: `running`, `waiting`, `kv_utilization` and the step-time histograms all move
during warm-up. The counters (preemptions, cached prompt tokens, prefix-cache hits,
output tokens, graph recordings) are exported relative to the end of warm-up, so they
start at 0 when the server becomes ready. `mini_vllm_ready` is 0 during warm-up and 1
after it.

`--no-warm-up` skips all of this, and `/ready` is 200 at once. That is meant for tests.

## Backpressure

`--max-waiting N` (default: off) rejects new requests with **429** and `Retry-After: 1`
once N requests are waiting for admission. Without it, a server past its capacity queues
everything, and time to first token grows without limit. Rejections are counted in
`mini_vllm_requests_rejected_total{reason}`.

## API additions

- `stream_options: {"include_usage": true}` adds a final stream chunk with `choices: []`
  and `usage`, as in the OpenAI API.
- `usage.prompt_tokens` and `usage.completion_tokens` come from the engine's own counts
  (the prompt ids it scheduled and the tokens it generated), in streaming and
  non-streaming responses alike. Re-tokenizing the output text can give a different
  number.
- `ignore_eos: true` keeps generating to `max_tokens`. Loadgen uses it so every request
  produces exactly its trace length.
- `response_format` (`json_object` or `json_schema`) constrains the output to JSON, if
  the image has the `structured` extra, as this one does. A schema that cannot be
  enforced is a 400. See [structured-output.md](structured-output.md).

The server writes one JSON log line per finished request: id, prompt and output tokens,
TTFT, TPOT, end-to-end time, finish reason and preemptions.

## Metrics

`GET /metrics` serves Prometheus text format, from a registry of its own. All names start
with `mini_vllm_`.

| metric | type | meaning |
|---|---|---|
| `time_to_first_token_seconds` | histogram | request received to first token generated |
| `time_per_output_token_seconds` | histogram | per request: (last token − first token) / (tokens − 1) |
| `inter_token_latency_seconds` | histogram | gap between consecutive outputs of one request |
| `e2e_request_latency_seconds` | histogram | request received to finished |
| `request_prompt_tokens`, `request_output_tokens` | histogram | tokens per request |
| `engine_step_seconds{kind}` | histogram | host time of one engine step, `kind` = prefill or decode |
| `engine_step_gpu_seconds{kind}` | histogram | GPU stream time of one step, from CUDA events (CUDA only) |
| `requests_total{finish_reason}` | counter | finished requests |
| `requests_rejected_total{reason}` | counter | requests refused before admission |
| `preemptions_total` | counter | requests whose KV was freed for recompute |
| `cached_prompt_tokens_total`, `prefix_cache_hits_total` | counter | prefix-cache reuse |
| `total_output_tokens_total` | counter | tokens generated |
| `graph_captures_total` | counter | CUDA graphs recorded after warm-up (should stay 0) |
| `running`, `waiting` | gauge | requests in the batch, and waiting for admission |
| `kv_utilization`, `blocks_used`, `blocks_total` | gauge | KV pool use (see the limitations) |
| `ready`, `warm_up{what}` | gauge | readiness and the warm-up report |
| `grammar_cache_{hits,misses,evictions}_total`, `grammar_cache_entries` | counter, gauge | compiled `response_format` grammars |
| `grammar_compile_seconds` | histogram | compiling one grammar |
| `token_mask_fill_seconds` | histogram | host time filling token masks, per step with constrained requests |
| `gpu_{busy,idle,sampling,no_work}_seconds_total`, `gpu_idle_gaps_total`, `gpu_{unconstrained,constrained}_steps_total` | counter | only with `--measure-gpu-idle`: GPU stream time of unconstrained steps (sampling included), and the empty-stream gaps between them while work was pending. Gaps with no work pending are counted separately and are not idle. See `mini_vllm/idle.py`. |

The gauges and engine counters are read from `LLMEngine.stats()` only when Prometheus
scrapes, so they add nothing to the step loop. A prefill chunk that samples no token
returns to the host before its GPU work ends, so its host step time is short. Use
`engine_step_gpu_seconds` for its real cost.

Server-side TTFT starts when the request reaches the handler. It leaves out network time
and the client's SSE parsing. On the L4 run, loadgen's mean TTFT was 4-12 ms above the
server's.

## The dashboard

`deploy/grafana/dashboards/mini-vllm.json` has 12 panels, each a 15 s rate window:
requests/s and rejections, output tokens/s, TTFT, TPOT, ITL and end-to-end latency (p50
and p99), running and waiting, KV use, preemptions and graph recordings, the fraction of
prompt tokens served from the prefix cache, and engine step time on the host and on the
GPU, split by prefill and decode.

The p99s in Grafana are `histogram_quantile` estimates, interpolated within histogram
buckets. Loadgen's percentiles are exact over the requests of one run. Use loadgen's
numbers for SLO decisions and the dashboard for shape over time.

## The load generator

`bench/loadgen.py` is an async HTTP client against `/v1/chat/completions` with streaming
on. It measures TTFT and ITL from SSE chunk arrival times, and reads token counts from
the server's `usage`.

- **Traffic.** In trace mode (the default) it replays the Azure LLM inference trace
  (2023, `--trace conv` or `code`), time-scaled to each `--rates` mean while keeping the
  trace's burstiness. The trace is downloaded on first use and cached in
  `~/.cache/mini-vllm`. `--mode poisson` draws Poisson arrivals with lengths from
  `--input-tokens` and `--output-tokens` instead.
- **Exact lengths.** Prompts are built to the trace's input length after subtracting the
  chat template's overhead, which is measured once against the server. Qwen's template
  inserts a default system prompt when none is given, so that overhead differs with and
  without one.
- **Limits.** Inputs over `--max-input-tokens` (3,072) and outputs over
  `--max-output-tokens` (1,024) are clipped, and every run reports how many requests
  were clipped and by how many tokens, with the length distributions before and after.
  The server's own 400 for an over-long prompt is counted, not hidden.
- **Shared prefixes.** `--shared-prefix-frac F --num-prefixes K --prefix-tokens N` starts
  a fraction F of requests with one of K system prompts of N tokens. Requests too short
  to hold a prefix are skipped, so lengths stay unchanged. The run reports the server's
  prefix-cache hits and cached tokens, taken from `/metrics` before and after.
- **SLO and capacity.** With `--slo-ttft-ms` and `--slo-itl-ms`, each request meets the
  SLO or does not. Goodput is the rate of requests that met it, and a rate passes if
  both p99s are within the SLO. The summary names the highest tested rate that passed.

## Exporting a run

`deploy/export.py` saves a time window, using only the standard library: the Prometheus
`query_range` series behind every panel as JSON, and with `--screenshots` (needs the
`screenshots` profile) the whole dashboard and each panel as PNGs.

```bash
docker compose -f deploy/docker-compose.yml --profile screenshots up -d
python deploy/export.py --start <unix-s> --end <unix-s> --screenshots --out deploy/results/export
```

Rendering is CPU-heavy (it peaked near three vCPUs on the L4 VM). Run it between
measurements, not during one.

## Measured: capacity of one L4

NVIDIA L4, float16, the GPU image above, on a `g2-standard-4` VM (4 vCPU, 16 GB). Azure
conversation trace, seed 0, 200 requests per rate, inputs clipped at 3,072 tokens. SLO:
TTFT p99 ≤ 1,000 ms and ITL p99 ≤ 100 ms. Four sweeps, run in the order default, paged,
paged, default. The full tables are in [NOTES.md](../NOTES.md).

```bash
ATTENTION_BACKEND=<backend> docker compose -f deploy/docker-compose.yml --profile load run --rm --no-deps loadgen \
  --mode trace --trace conv --seed 0 --num-requests 200 --slo-ttft-ms 1000 --slo-itl-ms 100 \
  --label s1_default --rates 2 4 6 8 10 12 16   # default sweeps: --rates 1 2 4 ... 16
```

| backend | highest rate meeting the SLO (both repeats) | TTFT p99 at 2/s | output tok/s at 16/s |
|---|---|---|---|
| default | 1/s | 4,583 / 5,155 ms | 767 / 771 |
| paged (experimental) | 2/s | 340 / 368 ms | 1,191 / 1,192 |

TTFT sets the limit: past capacity the waiting queue grows (its peak was 103-128 requests
per sweep) while ITL p99 stays near or under 100 ms. There were no preemptions, no graph
recordings after warm-up, and no rejected requests. Loadgen, Prometheus, Grafana and the
renderer shared the VM's 4 vCPUs with the server. The server used about one vCPU (mean
77%, max 115%), and the VM as a whole was 68% idle on average.

## Known limitations

- **The KV-use gauge counts the prefix cache, so it is not a memory-pressure signal.**
  `kv_utilization` and `blocks_used` count every allocated block, including blocks the
  prefix cache keeps after their request finishes. Those blocks are evicted only when a
  new allocation needs them. On the L4 run the panel reached 100% in every sweep, and
  read 95% at the end of a sweep with nothing running, yet no request was ever
  preempted. Until a separate gauge reports evictable cached blocks, read pressure from
  `preemptions_total` and `waiting`, not from this panel.
- **One GPU, one process, one engine thread.** There is no replication, routing or
  autoscaling. The step loop is a single Python thread, so the server's ceiling is about
  one vCPU of host work.
- **No authentication or TLS.** The ports bind to localhost only for that reason. Grafana
  allows anonymous read-only access, and the renderer token defaults to a fixed string
  (override it with `RENDERER_TOKEN`). Put an authenticating proxy in front before
  exposing anything.
- **Panels with no data render blank** in exported PNGs, instead of showing "No data".
  Panels with data render correctly.
- **Grafana p99s are bucket estimates.** See [the dashboard](#the-dashboard).
- **The CPU override is for checking the stack, not for numbers.**
