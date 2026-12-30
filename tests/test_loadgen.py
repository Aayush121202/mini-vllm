"""bench/loadgen.py: trace scaling, clipping, prompt lengths, SLO maths, and a real HTTP run."""

from __future__ import annotations

import asyncio
import importlib.util
import itertools
import random
import sys
import threading
import time
from pathlib import Path

import pytest
from test_server_fast import CharTokenizer, tiny_model  # noqa: F401 - fixture

from mini_vllm.engine import LLMEngine
from mini_vllm.server import build_app

SCRIPT = Path(__file__).resolve().parent.parent / "bench" / "loadgen.py"


@pytest.fixture(scope="module")
def lg():
    spec = importlib.util.spec_from_file_location("loadgen", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def char_encode(text):
    return [ord(c) % 64 for c in text]


def char_decode(ids):
    return "".join(chr(97 + i % 26) for i in ids)


class WordTokenizer:
    """Words to ids and back; a space-separated word is one token."""

    def __init__(self):
        self.vocab, self.words = {}, []

    def encode(self, text):
        out = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.words)
                self.words.append(w)
            out.append(self.vocab[w])
        return out

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)


# ---------------------------------------------------------------- pure parts


def test_blocks_for_fits_every_request_at_full_length(lg):
    assert lg.blocks_for(32, 3072, 1024, 16) == 8192
    assert lg.blocks_for(4, 512, 128, 16) == 160
    assert lg.blocks_for(1, 17, 0, 16) == 2


def test_trace_is_scaled_to_the_mean_rate_and_keeps_its_burstiness(lg, tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        "2023-11-16 18:15:46.0000000,100,10\n"
        "2023-11-16 18:15:47.0000000,200,20\n"
        "2023-11-16 18:15:47.5000000,300,30\n"
        "2023-11-16 18:15:50.0000000,400,40\n"
        "2023-11-16 18:15:52.1234567,500,50\n"
    )
    rows = lg.load_trace(csv)
    assert [r[1] for r in rows] == [100, 200, 300, 400, 500]
    assert rows[0][0] == 0 and rows[1][0] == pytest.approx(1.0)

    planned = lg.plan_trace(rows, rate=2.0, num_requests=4, offset=0)
    at = [p.at for p in planned]
    assert at[0] == 0 and (len(at) - 1) / at[-1] == pytest.approx(2.0)
    # Gaps keep their trace proportions: 1 : 0.5 : 2.5.
    gaps = [b - a for a, b in itertools.pairwise(at)]
    assert gaps[0] / gaps[1] == pytest.approx(2.0)
    assert gaps[2] / gaps[1] == pytest.approx(5.0)
    assert [p.input_tokens for p in planned] == [100, 200, 300, 400]
    assert lg.plan_trace(rows, 1.0, 2, offset=3)[0].input_tokens == 400


def test_clipping_is_reported_not_silent(lg):
    planned = [lg.Planned(i, 0.0, inp, out, inp, out)
               for i, (inp, out) in enumerate([(5000, 10), (100, 2000), (2, 0), (3072, 1024)])]
    stats = lg.clip(planned, max_input=3072, max_output=1024, min_input=8)
    assert [p.input_tokens for p in planned] == [3072, 100, 8, 3072]
    assert [p.output_tokens for p in planned] == [10, 1024, 1, 1024]
    assert stats["inputs_clipped"] == 1 and stats["input_tokens_cut"] == 5000 - 3072
    assert stats["outputs_clipped"] == 1 and stats["output_tokens_cut"] == 2000 - 1024
    assert stats["inputs_raised_to_minimum"] == 1
    assert stats["trace_input"]["max"] == 5000 and stats["sent_input"]["max"] == 3072
    # The originals are kept alongside.
    assert planned[0].trace_input_tokens == 5000


def test_shared_prefix_fraction(lg):
    planned = [lg.Planned(i, 0.0, 100, 10, 100, 10) for i in range(2000)]
    lg.assign_prefixes(planned, random.Random(0), frac=0.3, k=4)
    with_prefix = [p.prefix for p in planned if p.prefix is not None]
    assert 0.25 < len(with_prefix) / 2000 < 0.35
    assert set(with_prefix) == {0, 1, 2, 3}
    # Too short to hold the prefix: no prefix, length unchanged, and counted.
    short = [lg.Planned(i, 0.0, 10 + i % 2 * 100, 10, 0, 0) for i in range(200)]
    skipped = lg.assign_prefixes(short, random.Random(0), frac=1.0, k=2, min_input=50)
    assert skipped == 100
    assert all((p.prefix is None) == (p.input_tokens < 50) for p in short)
    assert [p.input_tokens for p in short] == [10 + i % 2 * 100 for i in range(200)]
    none = [lg.Planned(i, 0.0, 100, 10, 100, 10) for i in range(50)]
    lg.assign_prefixes(none, random.Random(0), frac=0.0, k=4)
    assert all(p.prefix is None for p in none)


@pytest.mark.parametrize("tok", ["word", "char"])
def test_prompt_builder_hits_exact_token_counts(lg, tok):
    if tok == "word":
        t = WordTokenizer()
        encode, decode = t.encode, t.decode
    else:
        encode, decode = char_encode, char_decode
    builder = lg.PromptBuilder(encode, decode, overhead=3, system_overhead=5,
                               prefixes=2, prefix_tokens=20)
    rng = random.Random(1)
    assert all(len(encode(p)) == 20 for p in builder.prefixes)
    for n in (1, 7, 100, 1500):
        assert len(encode(builder.text(rng, n))) == n
    plain = builder.messages(rng, lg.Planned(0, 0.0, 50, 4, 50, 4))
    assert len(plain) == 1 and len(encode(plain[0]["content"])) == 50 - 3
    shared = builder.messages(rng, lg.Planned(0, 0.0, 50, 4, 50, 4, prefix=1))
    assert shared[0] == {"role": "system", "content": builder.prefixes[1]}
    assert len(encode(shared[1]["content"])) == 50 - 5 - 20


def test_summary_slo_and_goodput_maths(lg):
    def result(i, ttft, gaps, status=200):
        r = lg.Result(i, status=status, sent=0.0, target_input=10, target_output=len(gaps) + 1)
        if status == 200:
            r.first = ttft
            r.chunk_times = [ttft]
            for g in gaps:
                r.chunk_times.append(r.chunk_times[-1] + g)
            r.end = r.chunk_times[-1]
            r.prompt_tokens, r.completion_tokens = 10, len(gaps) + 1
        return r

    results = [
        result(0, 0.1, [0.01] * 9),  # meets both
        result(1, 0.5, [0.01] * 9),  # TTFT too slow
        result(2, 0.1, [0.01] * 8 + [0.3]),  # one slow gap: its p99 gap breaks the ITL SLO
        result(3, 0.0, [], status=429),
    ]
    s = lg.summarise(results, elapsed=2.0, server={}, slo_ttft=0.2, slo_itl=0.05)
    assert s["sent"] == 4 and s["ok"] == 3 and s["rejected_429"] == 1
    assert s["goodput_req_per_s"] == pytest.approx(0.5)
    assert s["slo_met_frac"] == pytest.approx(0.25)
    assert s["output_tokens"] == 30 and s["output_tok_per_s"] == pytest.approx(15)
    assert s["tpot_p50_ms"] == pytest.approx(10.0)
    assert s["meets_slo_at_p99"] is False  # a 429 and a slow TTFT

    rows = [{"rate": 1, "meets_slo_at_p99": True}, {"rate": 2, "meets_slo_at_p99": True},
            {"rate": 4, "meets_slo_at_p99": False}]
    assert lg.capacity(rows) == (
        "highest tested rate meeting the SLO at p99: 2/s, first failing 4/s"
    )
    assert lg.capacity([{"rate": 1, "meets_slo_at_p99": False}]) == "no tested rate met the SLO"


# -------------------------------------------------------- over real HTTP


@pytest.fixture
def live_server(tiny_model):  # noqa: F811
    import uvicorn

    engine = LLMEngine(tiny_model, device="cpu", dtype="float32", num_blocks=64,
                       block_size=4, max_num_seqs=4)
    engine.tokenizer = CharTokenizer()
    config = uvicorn.Config(build_app(engine, "tiny"), host="127.0.0.1", port=0,
                            log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(400):
        if server.started:
            break
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}", engine
    server.should_exit = True
    thread.join(10)


def test_loadgen_over_http_counts_with_the_server(lg, live_server):
    import httpx

    url, _ = live_server

    async def go():
        async with httpx.AsyncClient(timeout=60) as client:
            await lg.wait_ready(client, url, timeout=30)
            overhead, system_overhead = await lg.measure_overhead(client, url, "tiny", char_encode)
            assert (overhead, system_overhead) == (0, 0)  # CharTokenizer just concatenates
            planned = lg.plan_poisson(random.Random(0), 50.0, 8, (20, 40), (2, 8))
            stats = lg.clip(planned, 36, 6, 18)
            lg.assign_prefixes(planned, random.Random(1), frac=0.5, k=1)
            builder = lg.PromptBuilder(char_encode, char_decode, overhead, system_overhead,
                                       prefixes=1, prefix_tokens=16)
            await lg.wait_idle(client, url)
            results, elapsed, server = await lg.run_once(client, url, "tiny", planned, builder, 0)
            return planned, stats, results, elapsed, server

    planned, stats, results, elapsed, server = asyncio.run(go())
    s = lg.summarise(results, elapsed, server, slo_ttft=None, slo_itl=None)

    assert s["ok"] == s["sent"] == 8 and s["errors"] == 0
    # Lengths as planned, by the server's own count.
    assert [r.prompt_tokens for r in results] == [p.input_tokens for p in planned]
    assert [r.completion_tokens for r in results] == [p.output_tokens for p in planned]
    assert s["prompt_tokens_off_target"] == 0 and s["output_tokens_off_target"] == 0
    assert stats["sent_input"]["max"] <= 36 and stats["sent_output"]["max"] <= 6
    # The server saw the same requests and tokens.
    assert server["mini_vllm_requests_total{finish_reason=length}"] == 8
    assert server["mini_vllm_request_output_tokens_sum"] == s["output_tokens"]
    assert server["mini_vllm_time_to_first_token_seconds_count"] == 8
    assert server["mini_vllm_preemptions_total"] == 0
    # Requests sharing the system prompt hit the prefix cache after the first.
    assert sum(p.prefix is not None for p in planned) >= 2
    assert s["server_prefix_hits"] >= 1 and s["server_cached_prompt_tokens"] >= 16
    assert all(r.ttft is not None and r.ttft > 0 for r in results)
