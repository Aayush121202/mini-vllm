"""Prometheus metrics for the server: per-request latency, per-step time, engine state.

Request and step timings are observed as they happen, on the event loop. Engine state
(running, waiting, KV use, preemptions, prefix hits) is read from ``LLMEngine.stats()``
only when Prometheus scrapes, so the step loop pays nothing for it. Counters taken from
the engine are reported relative to a baseline set when warm-up ends, so ``/metrics``
describes traffic, not warm-up.

Needs ``prometheus_client`` (the ``serving`` extra).
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

# Latency buckets in seconds: dense where interactive SLOs live (10 ms - 2 s), sparse
# out to a minute for queueing under overload.
LATENCY_BUCKETS = (
    0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75,
    1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 20.0, 30.0, 60.0,
)
# Per-token gaps are shorter: a decode step on the L4 is a few to tens of milliseconds.
TOKEN_BUCKETS = (
    0.002, 0.004, 0.006, 0.008, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05,
    0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0,
)
STEP_BUCKETS = (
    0.001, 0.002, 0.004, 0.006, 0.008, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1,
    0.15, 0.2, 0.3, 0.5, 1.0,
)
TOKEN_COUNT_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192, 16384)

PREFIX = "mini_vllm"

# Engine counters exported relative to the end of warm-up.
ENGINE_COUNTERS = {
    "preemptions": "Requests preempted (KV freed, recomputed later)",
    "cached_prompt_tokens": "Prompt tokens served from the prefix cache",
    "prefix_cache_hits": "Requests that matched at least one cached block",
    "total_output_tokens": "Tokens generated",
}
ENGINE_GAUGES = {
    "running": "Requests in the running batch",
    "waiting": "Requests waiting for admission",
    "kv_utilization": "Fraction of KV blocks in use",
    "blocks_used": "KV blocks in use",
    "blocks_total": "KV blocks in the pool",
}


class _EngineCollector:
    def __init__(self, metrics: ServerMetrics) -> None:
        self.metrics = metrics

    def collect(self):
        m = self.metrics
        stats = m.engine.stats()
        for name, help_text in ENGINE_GAUGES.items():
            yield GaugeMetricFamily(f"{PREFIX}_{name}", help_text, value=stats[name])
        for name, help_text in ENGINE_COUNTERS.items():
            value = stats[name] - m.baseline.get(name, 0)
            yield CounterMetricFamily(f"{PREFIX}_{name}", help_text, value=value)
        graphs = m.engine.runner.graphs
        captures = graphs.stats.captures if graphs is not None else 0
        yield CounterMetricFamily(
            f"{PREFIX}_graph_captures",
            "CUDA graphs recorded after warm-up (each one stalls decoding while it records)",
            value=captures - m.baseline.get("graph_captures", 0),
        )
        cache = m.engine._grammars
        for name, help_text in (("hits", "response_format grammars found in the cache"),
                                ("misses", "response_format grammars compiled"),
                                ("evictions", "Compiled grammars dropped from the cache")):
            yield CounterMetricFamily(
                f"{PREFIX}_grammar_cache_{name}", help_text,
                value=getattr(cache, name) if cache is not None else 0,
            )
        yield GaugeMetricFamily(f"{PREFIX}_grammar_cache_entries", "Compiled grammars cached",
                                value=len(cache) if cache is not None else 0)
        meter = m.engine.idle_meter
        if meter is not None:
            t = meter.totals_so_far  # what poll() has resolved; never waits on the GPU
            for name, value, help_text in (
                ("gpu_busy_seconds", t.busy_s, ("GPU stream time of unconstrained steps, "
                                                 "sampling included")),
                ("gpu_sampling_seconds", t.sampling_s, "Part of gpu_busy after the forward"),
                ("gpu_idle_seconds", t.idle_s, ("GPU stream empty between two "
                                                 "unconstrained steps while work was pending")),
                ("gpu_idle_gaps", t.idle_gaps, "Gaps counted in gpu_idle_seconds"),
                ("gpu_no_work_seconds", t.no_work_s, "GPU empty with no work pending; not idle"),
                ("gpu_unconstrained_steps", t.steps, "Steps counted in gpu_busy_seconds"),
                ("gpu_constrained_steps", t.constrained_steps, ("Steps excluded: they ran "
                                                               "a response_format request")),
            ):
                yield CounterMetricFamily(f"{PREFIX}_{name}", help_text, value=value)
        yield GaugeMetricFamily(f"{PREFIX}_ready", "1 once warm-up has finished", value=m.ready)
        warm = GaugeMetricFamily(f"{PREFIX}_warm_up", "What warm-up did", labels=["what"])
        for key, value in m.warm_up.items():
            if isinstance(value, (int, float)):
                warm.add_metric([key], value)
        yield warm


class ServerMetrics:
    """One registry per app, so tests can build several apps without collisions."""

    def __init__(self, engine) -> None:
        self.engine = engine
        self.registry = CollectorRegistry()
        self.ready = 0
        self.baseline: dict[str, int] = {}
        self.warm_up: dict = {}
        r = self.registry
        self.ttft = Histogram(
            f"{PREFIX}_time_to_first_token_seconds",
            "Request received to first generated token",
            buckets=LATENCY_BUCKETS, registry=r,
        )
        self.tpot = Histogram(
            f"{PREFIX}_time_per_output_token_seconds",
            "Per request: (last token - first token) / (tokens - 1)",
            buckets=TOKEN_BUCKETS, registry=r,
        )
        self.itl = Histogram(
            f"{PREFIX}_inter_token_latency_seconds",
            "Gap between consecutive engine outputs of one request",
            buckets=TOKEN_BUCKETS, registry=r,
        )
        self.e2e = Histogram(
            f"{PREFIX}_e2e_request_latency_seconds", "Request received to finished",
            buckets=LATENCY_BUCKETS, registry=r,
        )
        self.prompt_tokens = Histogram(
            f"{PREFIX}_request_prompt_tokens", "Prompt tokens per request",
            buckets=TOKEN_COUNT_BUCKETS, registry=r,
        )
        self.output_tokens = Histogram(
            f"{PREFIX}_request_output_tokens", "Generated tokens per request",
            buckets=TOKEN_COUNT_BUCKETS, registry=r,
        )
        self.step = Histogram(
            f"{PREFIX}_engine_step_seconds",
            "Host time of one engine step. A prefill chunk that samples nothing returns "
            "before its GPU work ends; see engine_step_gpu_seconds",
            ["kind"], buckets=STEP_BUCKETS, registry=r,
        )
        self.step_gpu = Histogram(
            f"{PREFIX}_engine_step_gpu_seconds",
            "GPU stream time of one engine step, from CUDA events (CUDA only)",
            ["kind"], buckets=STEP_BUCKETS, registry=r,
        )
        self.grammar_compile = Histogram(
            f"{PREFIX}_grammar_compile_seconds", "Compiling one response_format grammar",
            buckets=STEP_BUCKETS + (2.0, 5.0, 10.0), registry=r,
        )
        self.mask_fill = Histogram(
            f"{PREFIX}_token_mask_fill_seconds",
            "Host time filling token masks for one step's constrained requests",
            buckets=STEP_BUCKETS, registry=r,
        )
        engine.on_grammar_compile = self.grammar_compile.observe
        engine.on_mask_fill = self.mask_fill.observe
        self.requests = Counter(
            f"{PREFIX}_requests", "Finished requests", ["finish_reason"], registry=r,
        )
        self.rejected = Counter(
            f"{PREFIX}_requests_rejected", "Requests refused before admission", ["reason"],
            registry=r,
        )
        r.register(_EngineCollector(self))

    def mark_ready(self, warm_up: dict) -> None:
        """Zero the engine-derived counters at the end of warm-up."""
        stats = self.engine.stats()
        self.baseline = {name: stats[name] for name in ENGINE_COUNTERS}
        graphs = self.engine.runner.graphs
        self.baseline["graph_captures"] = graphs.stats.captures if graphs is not None else 0
        self.warm_up = warm_up
        self.ready = 1

    def observe_request(self, record: dict) -> None:
        if record.get("ttft") is not None:
            self.ttft.observe(record["ttft"])
        if record.get("tpot") is not None:
            self.tpot.observe(record["tpot"])
        self.e2e.observe(record["e2e"])
        self.prompt_tokens.observe(record["prompt_tokens"])
        self.output_tokens.observe(record["completion_tokens"])
        self.requests.labels(record["finish_reason"] or "error").inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)
