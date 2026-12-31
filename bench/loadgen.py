"""Load generator for the mini-vllm HTTP server: trace replay or Poisson, with SLOs.

Sends streaming chat completions over real HTTP and measures, on the client:
TTFT (scheduled send to the first content chunk), the gaps between content chunks
(ITL), TPOT and end-to-end time. Token counts are the server's own: every request asks
for ``stream_options.include_usage`` and uses the ``usage`` it gets back.

Traffic:
  trace    the Azure LLM inference trace (2023, CC-BY 4.0; timestamps and token counts),
           a window of it time-scaled to a target mean rate. Downloaded on first use.
  poisson  exponential gaps at a fixed rate, lengths uniform in a range.

Requests longer than the limits are clipped, never dropped, and each run reports how
many were clipped and by how much. With ``--max-input-tokens`` + ``--max-output-tokens``
at most the server's graph context (4096 by default) and ``--num-blocks`` of
``max_num_seqs * ceil(limit / block_size)``, every running request fits at full length
and KV capacity cannot force a preemption (``blocks_for``).

Optional shared-prefix mix: a fraction of requests start with one of K system prompts.

    python bench/loadgen.py --url http://localhost:8000 --mode trace --rates 1 2 4 \\
        --slo-ttft-ms 1000 --slo-itl-ms 100 --out results/loadgen
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import itertools
import json
import math
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.benchmark import percentile
from bench.long_context_serving import make_prompt_ids

TRACE_URL = (
    "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/"
    "AzureLLMInferenceTrace_{name}.csv"
)


# --------------------------------------------------------------------- traffic


@dataclass
class Planned:
    """One request to send: when, and how long its prompt and output should be."""

    index: int
    at: float  # seconds after the run starts
    input_tokens: int
    output_tokens: int
    trace_input_tokens: int
    trace_output_tokens: int
    prefix: int | None = None  # which shared system prompt, if any


def blocks_for(max_num_seqs: int, max_input: int, max_output: int, block_size: int) -> int:
    """KV blocks so that every running request fits at its longest: no capacity
    preemptions. 32 seqs, 3072 + 1024 tokens, 16-token blocks -> 8192."""
    return max_num_seqs * math.ceil((max_input + max_output) / block_size)


def load_trace(path: Path) -> list[tuple[float, int, int]]:
    """(seconds since the first request, input tokens, output tokens), in time order."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            stamp = row["TIMESTAMP"].strip()
            # Seven fractional digits in the file; datetime takes six.
            if "." in stamp:
                head, frac = stamp.split(".")
                stamp = f"{head}.{frac[:6]}"
            t = datetime.fromisoformat(stamp).timestamp()
            rows.append((t, int(row["ContextTokens"]), int(row["GeneratedTokens"])))
    rows.sort()
    t0 = rows[0][0]
    return [(t - t0, i, o) for t, i, o in rows]


def fetch_trace(name: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"AzureLLMInferenceTrace_{name}.csv"
    if not path.exists():
        import httpx  # certifi's CA bundle; urllib has none on python.org macOS builds

        r = httpx.get(TRACE_URL.format(name=name), timeout=60, follow_redirects=True)
        r.raise_for_status()
        partial = path.with_suffix(".part")
        partial.write_bytes(r.content)
        partial.rename(path)  # a failed download leaves no truncated trace behind
    return path


def plan_trace(
    rows: list[tuple[float, int, int]], rate: float, num_requests: int, offset: int
) -> list[Planned]:
    """A window of the trace, its timeline scaled so the mean rate is ``rate``. The
    burstiness (relative gaps) is the trace's own."""
    window = rows[offset : offset + num_requests]
    if len(window) < 2:
        raise ValueError("trace window needs at least two requests")
    t0 = window[0][0]
    span = window[-1][0] - t0
    scale = ((len(window) - 1) / rate) / span if span > 0 else 0.0
    return [
        Planned(i, (t - t0) * scale, inp, out, inp, out)
        for i, (t, inp, out) in enumerate(window)
    ]


def plan_poisson(
    rng: random.Random, rate: float, num_requests: int,
    input_range: tuple[int, int], output_range: tuple[int, int],
) -> list[Planned]:
    planned, clock = [], 0.0
    for i in range(num_requests):
        inp, out = rng.randint(*input_range), rng.randint(*output_range)
        planned.append(Planned(i, clock, inp, out, inp, out))
        clock += rng.expovariate(rate)
    return planned


def clip(planned: list[Planned], max_input: int, max_output: int, min_input: int) -> dict:
    """Clip lengths in place to the limits; report what changed."""
    clipped_in = clipped_out = cut_in = cut_out = raised = 0
    for p in planned:
        if p.input_tokens > max_input:
            clipped_in += 1
            cut_in += p.input_tokens - max_input
            p.input_tokens = max_input
        if p.input_tokens < min_input:
            raised += 1
            p.input_tokens = min_input
        if p.output_tokens > max_output:
            clipped_out += 1
            cut_out += p.output_tokens - max_output
            p.output_tokens = max_output
        p.output_tokens = max(1, p.output_tokens)
    n = len(planned)

    def dist(values):
        return {"p50": percentile(values, 50), "p90": percentile(values, 90),
                "p99": percentile(values, 99), "max": max(values)}

    return {
        "requests": n,
        "inputs_clipped": clipped_in, "input_tokens_cut": cut_in,
        "outputs_clipped": clipped_out, "output_tokens_cut": cut_out,
        "inputs_raised_to_minimum": raised,
        "trace_input": dist([p.trace_input_tokens for p in planned]),
        "trace_output": dist([p.trace_output_tokens for p in planned]),
        "sent_input": dist([p.input_tokens for p in planned]),
        "sent_output": dist([p.output_tokens for p in planned]),
    }


def assign_prefixes(
    planned: list[Planned], rng: random.Random, frac: float, k: int, min_input: int = 0
) -> int:
    """Give a fraction of requests one of ``k`` shared system prompts. A request shorter
    than ``min_input`` (the prefix plus template) cannot hold one and keeps none, so
    every request's length is the same with the mix on or off. Returns how many drawn
    requests were skipped for that."""
    skipped = 0
    for p in planned:
        if frac > 0 and rng.random() < frac:
            choice = rng.randrange(k)
            if p.input_tokens < min_input:
                skipped += 1
                continue
            p.prefix = choice
    return skipped


# --------------------------------------------------------------------- prompts


class PromptBuilder:
    """Message lists whose rendered prompt has a target token count.

    ``encode``/``decode`` are the served model's tokenizer. ``overhead`` is what the chat
    template adds around a lone user message, ``system_overhead`` what it adds around a
    system + user pair; they differ because Qwen's template inserts a default system
    prompt when there is none. Both are measured against the server
    (``measure_overhead``). Text is built from token ids, re-encoded and trimmed or
    padded to the exact count.
    """

    def __init__(self, encode, decode, overhead: int = 0, system_overhead: int | None = None,
                 *, prefixes: int = 0, prefix_tokens: int = 0, seed: int = 0) -> None:
        self.encode, self.decode, self.overhead = encode, decode, overhead
        self.system_overhead = overhead if system_overhead is None else system_overhead
        rng = random.Random(seed + 7919)
        self.prefixes = [self.text(rng, prefix_tokens) for _ in range(prefixes)]
        self.prefix_tokens = prefix_tokens

    def text(self, rng: random.Random, tokens: int) -> str:
        if tokens <= 0:
            return ""
        ids = make_prompt_ids(rng, tokens, self.encode)
        text = self.decode(ids)
        # Re-encoding can merge or split at piece boundaries; trim or pad to the count.
        for _ in range(64):
            n = len(self.encode(text))
            if n == tokens:
                return text
            if n > tokens:
                cut = self.decode(self.encode(text)[:tokens])
                text = cut if len(self.encode(cut)) <= tokens and cut != text else text[:-1]
            else:
                text += self.decode(make_prompt_ids(rng, tokens - n, self.encode))
        raise ValueError(f"could not build a prompt of exactly {tokens} tokens")

    def messages(self, rng: random.Random, p: Planned) -> list[dict]:
        messages = []
        if p.prefix is not None:
            messages.append({"role": "system", "content": self.prefixes[p.prefix]})
            body = p.input_tokens - self.system_overhead - self.prefix_tokens
        else:
            body = p.input_tokens - self.overhead
        messages.append({"role": "user", "content": self.text(rng, max(1, body))})
        return messages


# ---------------------------------------------------------------------- client


@dataclass
class Result:
    index: int
    status: int = 0
    error: str | None = None
    sent: float = 0.0  # scheduled send, seconds after the run starts
    first: float | None = None
    chunk_times: list[float] = field(default_factory=list)
    end: float | None = None
    prompt_tokens: int | None = None  # server-reported
    completion_tokens: int | None = None  # server-reported
    target_input: int = 0
    target_output: int = 0
    prefix: int | None = None

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.error is None and self.completion_tokens is not None

    @property
    def ttft(self) -> float | None:
        return None if self.first is None else self.first - self.sent

    @property
    def gaps(self) -> list[float]:
        t = self.chunk_times
        return [b - a for a, b in itertools.pairwise(t)]

    @property
    def tpot(self) -> float | None:
        n = self.completion_tokens or 0
        if self.first is None or n < 2 or not self.chunk_times:
            return None
        return (self.chunk_times[-1] - self.first) / (n - 1)


async def send(client, url: str, model: str, messages: list[dict], p: Planned,
               start: float, result: Result) -> None:
    payload = {
        "model": model, "messages": messages, "max_tokens": p.output_tokens,
        "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as r:
            result.status = r.status_code
            if r.status_code != 200:
                await r.aread()
                result.error = r.text[:200]
                return
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                now = time.perf_counter() - start
                event = json.loads(line[6:])
                if "error" in event:
                    result.error = str(event["error"])
                    continue
                if event.get("usage"):
                    result.prompt_tokens = event["usage"]["prompt_tokens"]
                    result.completion_tokens = event["usage"]["completion_tokens"]
                for choice in event.get("choices", []):
                    if choice.get("delta", {}).get("content"):
                        if result.first is None:
                            result.first = now
                        result.chunk_times.append(now)
    except Exception as exc:  # noqa: BLE001 - every failure is a failed request
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        result.end = time.perf_counter() - start


async def scrape(client, url: str) -> dict:
    """Server metrics as {name: value} (unlabelled samples, plus name{k=v} for labelled)."""
    from prometheus_client.parser import text_string_to_metric_families

    text = (await client.get(f"{url}/metrics")).text
    out = {}
    for family in text_string_to_metric_families(text):
        for s in family.samples:
            labels = ",".join(f"{k}={v}" for k, v in sorted(s.labels.items()))
            out[f"{s.name}{{{labels}}}" if labels else s.name] = s.value
    return out


def httpx_errors():
    import httpx

    return httpx.TransportError  # connection refused, reset, timeout: not up yet


async def wait_ready(client, url: str, timeout: float = 900.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with contextlib.suppress(httpx_errors()):
            if (await client.get(f"{url}/ready")).status_code == 200:
                return
        await asyncio.sleep(0.5)
    raise TimeoutError(f"{url} not ready after {timeout:.0f}s")


async def wait_idle(client, url: str, timeout: float = 600.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        m = await scrape(client, url)
        if m.get("mini_vllm_running", 0) == 0 and m.get("mini_vllm_waiting", 0) == 0:
            return
        await asyncio.sleep(0.25)
    raise TimeoutError("server did not drain")


async def measure_overhead(client, url: str, model: str, encode) -> tuple[int, int]:
    """Tokens the chat template adds: around a lone user message, and around a system +
    user pair. From the server's own prompt_tokens."""

    async def prompt_tokens(messages) -> int:
        r = await client.post(f"{url}/v1/chat/completions", json={
            "model": model, "messages": messages, "max_tokens": 1,
        })
        r.raise_for_status()
        return r.json()["usage"]["prompt_tokens"]

    user, system = "hello there", "you are terse"
    alone = await prompt_tokens([{"role": "user", "content": user}])
    pair = await prompt_tokens([{"role": "system", "content": system},
                                {"role": "user", "content": user}])
    return alone - len(encode(user)), pair - len(encode(user)) - len(encode(system))


async def run_once(client, url: str, model: str, planned: list[Planned],
                   builder: PromptBuilder, seed: int) -> tuple[list[Result], float, dict]:
    rng = random.Random(seed)
    messages = [builder.messages(rng, p) for p in planned]  # built before timing
    before = await scrape(client, url)
    results = [Result(p.index, target_input=p.input_tokens, target_output=p.output_tokens,
                      prefix=p.prefix, sent=p.at) for p in planned]
    start = time.perf_counter()

    async def fire(p: Planned, m: list[dict], res: Result) -> None:
        delay = p.at - (time.perf_counter() - start)
        if delay > 0:
            await asyncio.sleep(delay)
        await send(client, url, model, m, p, start, res)

    await asyncio.gather(*(fire(p, m, r) for p, m, r in zip(planned, messages, results)))
    elapsed = time.perf_counter() - start
    after = await scrape(client, url)
    delta = {k: after[k] - before.get(k, 0) for k in after
             if k.endswith(("_total", "_sum", "_count")) or "_total{" in k}
    return results, elapsed, delta


# --------------------------------------------------------------------- summary


def summarise(results: list[Result], elapsed: float, server: dict,
              slo_ttft: float | None, slo_itl: float | None) -> dict:
    ok = [r for r in results if r.ok]
    ttft = [r.ttft for r in ok if r.ttft is not None]
    tpot = [r.tpot for r in ok if r.tpot is not None]
    gaps = [g for r in ok for g in r.gaps]
    e2e = [r.end - r.sent for r in ok]
    out_tokens = sum(r.completion_tokens for r in ok)

    def meets(r: Result) -> bool:
        if slo_ttft is not None and (r.ttft is None or r.ttft > slo_ttft):
            return False
        return not (slo_itl is not None and r.gaps and percentile(r.gaps, 99) > slo_itl)

    good = [r for r in ok if meets(r)]
    s_ttft_n = server.get("mini_vllm_time_to_first_token_seconds_count", 0)
    s_ttft_mean = server.get("mini_vllm_time_to_first_token_seconds_sum", 0) / s_ttft_n if s_ttft_n else None
    chunks = sum(len(r.chunk_times) for r in ok)
    summary = {
        "sent": len(results),
        "ok": len(ok),
        "rejected_429": sum(r.status == 429 for r in results),
        "rejected_400": sum(r.status == 400 for r in results),
        "errors": sum(1 for r in results if not r.ok and r.status not in (400, 429)),
        "elapsed_s": elapsed,
        "ttft_p50_ms": percentile(ttft, 50) * 1000,
        "ttft_p99_ms": percentile(ttft, 99) * 1000,
        "tpot_p50_ms": percentile(tpot, 50) * 1000,
        "tpot_p99_ms": percentile(tpot, 99) * 1000,
        "itl_p50_ms": percentile(gaps, 50) * 1000,
        "itl_p99_ms": percentile(gaps, 99) * 1000,
        "e2e_p50_s": percentile(e2e, 50),
        "e2e_p99_s": percentile(e2e, 99),
        "output_tokens": out_tokens,
        "output_tok_per_s": out_tokens / elapsed if elapsed else float("nan"),
        "tokens_per_chunk": out_tokens / chunks if chunks else float("nan"),
        "prompt_tokens_off_target": sum(r.prompt_tokens != r.target_input for r in ok),
        "output_tokens_off_target": sum(r.completion_tokens != r.target_output for r in ok),
        "goodput_req_per_s": len(good) / elapsed if elapsed else float("nan"),
        "slo_met_frac": len(good) / len(results) if results else float("nan"),
        "client_ttft_mean_ms": statistics.mean(ttft) * 1000 if ttft else float("nan"),
        "server_ttft_mean_ms": s_ttft_mean * 1000 if s_ttft_mean is not None else float("nan"),
        "server_preemptions": server.get("mini_vllm_preemptions_total", 0),
        "server_graph_captures": server.get("mini_vllm_graph_captures_total", 0),
        "server_prefix_hits": server.get("mini_vllm_prefix_cache_hits_total", 0),
        "server_cached_prompt_tokens": server.get("mini_vllm_cached_prompt_tokens_total", 0),
    }
    if "mini_vllm_gpu_busy_seconds_total" in server:  # server run with --measure-gpu-idle
        busy = server["mini_vllm_gpu_busy_seconds_total"]
        idle = server["mini_vllm_gpu_idle_seconds_total"]
        summary.update({
            "server_gpu_busy_s": busy, "server_gpu_idle_s": idle,
            "server_gpu_sampling_s": server["mini_vllm_gpu_sampling_seconds_total"],
            "server_gpu_no_work_s": server["mini_vllm_gpu_no_work_seconds_total"],
            "server_gpu_constrained_steps": server["mini_vllm_gpu_constrained_steps_total"],
            "server_gpu_idle_frac": idle / (busy + idle) if busy + idle else float("nan"),
        })
    if slo_ttft is not None or slo_itl is not None:
        summary["meets_slo_at_p99"] = (
            (slo_ttft is None or summary["ttft_p99_ms"] <= slo_ttft * 1000)
            and (slo_itl is None or summary["itl_p99_ms"] <= slo_itl * 1000)
            and summary["ok"] == summary["sent"]
        )
    return summary


COLUMNS = (
    ("rate", "rate", "g"), ("ok", "ok", "d"), ("rejected_429", "429", "d"),
    ("ttft_p50_ms", "TTFT p50 ms", ".0f"), ("ttft_p99_ms", "TTFT p99 ms", ".0f"),
    ("tpot_p50_ms", "TPOT p50 ms", ".1f"), ("itl_p99_ms", "ITL p99 ms", ".1f"),
    ("output_tok_per_s", "out tok/s", ".0f"), ("goodput_req_per_s", "goodput req/s", ".2f"),
    ("server_preemptions", "preempt", "g"), ("server_graph_captures", "graphs", "g"),
)


def table(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(h for _, h, _ in COLUMNS) + " |",
             "|" + "---:|" * len(COLUMNS)]
    for row in rows:
        lines.append("| " + " | ".join(format(row[k], f) for k, _, f in COLUMNS) + " |")
    return "\n".join(lines)


def capacity(rows: list[dict]) -> str:
    rates = sorted(rows, key=lambda r: r["rate"])
    passing = [r["rate"] for r in rates if r.get("meets_slo_at_p99")]
    failing = [r["rate"] for r in rates if not r.get("meets_slo_at_p99")]
    if not passing:
        return "no tested rate met the SLO"
    above = [f for f in failing if f > max(passing)]
    tail = f", first failing {min(above):g}/s" if above else ", every tested rate passed"
    return f"highest tested rate meeting the SLO at p99: {max(passing):g}/s{tail}"


# ------------------------------------------------------------------------ main


def make_tokenizer(model: str):
    from transformers import AutoTokenizer

    from mini_vllm.model import resolve_model_path

    tok = AutoTokenizer.from_pretrained(resolve_model_path(model))
    return (lambda text: tok(text, add_special_tokens=False).input_ids,
            lambda ids: tok.decode(ids))


def build_plan(args, rate: float) -> tuple[list[Planned], dict]:
    rng = random.Random(args.seed)
    if args.mode == "trace":
        path = args.trace_file or fetch_trace(args.trace, args.cache_dir)
        planned = plan_trace(load_trace(path), rate, args.num_requests, args.trace_offset)
    else:
        planned = plan_poisson(rng, rate, args.num_requests,
                               tuple(args.input_tokens), tuple(args.output_tokens))
    stats = clip(planned, args.max_input_tokens, args.max_output_tokens, args.min_input_tokens)
    stats["prefix_skipped_too_short"] = assign_prefixes(
        planned, rng, args.shared_prefix_frac, args.num_prefixes, args.min_prefixed_input
    )
    stats["with_shared_prefix"] = sum(p.prefix is not None for p in planned)
    return planned, stats


async def main_async(args) -> None:
    import httpx

    encode, decode = make_tokenizer(args.tokenizer or args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(args.request_timeout, connect=30.0)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        await wait_ready(client, args.url)
        overhead, system_overhead = await measure_overhead(client, args.url, args.model, encode)
        args.min_input_tokens = max(args.min_input_tokens, overhead + 1)
        args.min_prefixed_input = system_overhead + args.prefix_tokens + 1
        builder = PromptBuilder(encode, decode, overhead, system_overhead,
                                prefixes=args.num_prefixes, prefix_tokens=args.prefix_tokens,
                                seed=args.seed)
        print(f"chat template overhead: {overhead} tokens alone, {system_overhead} with a "
              "system prompt", flush=True)
        rows = []
        for rate in args.rates:
            planned, clip_stats = build_plan(args, rate)
            await wait_idle(client, args.url)
            results, elapsed, server = await run_once(
                client, args.url, args.model, planned, builder, args.seed
            )
            summary = summarise(results, elapsed, server, args.slo_ttft, args.slo_itl)
            summary["rate"] = rate
            rows.append(summary)
            name = f"{args.label + '_' if args.label else ''}rate{rate:g}"
            (args.out / f"{name}.json").write_text(json.dumps({
                "args": {k: str(v) for k, v in vars(args).items()},
                "chat_template_overhead": [overhead, system_overhead],
                "clipping": clip_stats,
                "summary": summary,
                "server_delta": server,
                "requests": [asdict(r) for r in results],
            }))
            print(f"rate {rate:g}: " + json.dumps(
                {k: round(v, 2) if isinstance(v, float) else v for k, v in summary.items()}),
                flush=True)
            print(f"  clipping: {json.dumps(clip_stats)}", flush=True)
        report = table(rows)
        if args.slo_ttft is not None or args.slo_itl is not None:
            report += "\n\n" + capacity(rows)
        print("\n" + report)
        (args.out / f"{args.label + '_' if args.label else ''}summary.md").write_text(report + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--tokenizer", default=None, help="defaults to --model")
    p.add_argument("--mode", choices=["trace", "poisson"], default="trace")
    p.add_argument("--trace", choices=["conv", "code"], default="conv")
    p.add_argument("--trace-file", type=Path, default=None)
    p.add_argument("--trace-offset", type=int, default=0)
    p.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "mini-vllm")
    p.add_argument("--rates", nargs="+", type=float, default=[1.0])
    p.add_argument("--num-requests", type=int, default=200)
    p.add_argument("--input-tokens", nargs=2, type=int, default=[128, 2048])
    p.add_argument("--output-tokens", nargs=2, type=int, default=[32, 512])
    p.add_argument("--max-input-tokens", type=int, default=3072)
    p.add_argument("--max-output-tokens", type=int, default=1024)
    p.add_argument("--min-input-tokens", type=int, default=1)
    p.add_argument("--shared-prefix-frac", type=float, default=0.0)
    p.add_argument("--num-prefixes", type=int, default=4)
    p.add_argument("--prefix-tokens", type=int, default=512)
    p.add_argument("--slo-ttft-ms", type=float, default=None)
    p.add_argument("--slo-itl-ms", type=float, default=None)
    p.add_argument("--request-timeout", type=float, default=600.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.slo_ttft = args.slo_ttft_ms / 1000 if args.slo_ttft_ms is not None else None
    args.slo_itl = args.slo_itl_ms / 1000 if args.slo_itl_ms is not None else None
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
