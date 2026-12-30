"""The paged decode kernel wired into the model: --attention-backend paged.

Decode steps read K/V through the block table with the CUDA kernel; prefill stays on
SDPA. The wiring tests run everywhere by standing the PyTorch reference in for the
kernel. The kernel comparisons need CUDA and skip elsewhere; the real-model ones are
also slow. Greedy comparisons use the same near-tie check as the cuDNN backend.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import mini_vllm.model as model_mod
from mini_vllm.cache import build_attn_metadata
from mini_vllm.config import ModelConfig
from mini_vllm.engine import ModelRunner
from mini_vllm.model import Attention, Qwen2ForCausalLM
from mini_vllm.paged_attention import paged_attention_reference

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the paged kernel needs CUDA")
TOL = {"float32": 1e-5, "float16": 2e-3, "bfloat16": 2e-2}

_spec = importlib.util.spec_from_file_location(
    "compare_backends", Path(__file__).resolve().parent.parent / "bench/compare_backends.py")
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)


def tiny_checkpoint(path: Path, num_heads: int, num_kv_heads: int) -> Path:
    """Random weights with head_dim 64. (14, 2) is Qwen2.5-0.5B's grouping."""
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 64 * num_heads,
        "num_hidden_layers": 2,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "intermediate_size": 512,
        "vocab_size": 128,
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
    }
    (path / "config.json").write_text(json.dumps(config))
    torch.manual_seed(0)
    save_file(Qwen2ForCausalLM(ModelConfig.from_json(path)).state_dict(),
              path / "model.safetensors")
    return path


@pytest.fixture(scope="module", params=[(14, 2), (7, 1)], ids=["gqa14x2", "gqa7x1"])
def tiny_model(request, tmp_path_factory):
    heads, kv = request.param
    return tiny_checkpoint(tmp_path_factory.mktemp(f"h{heads}k{kv}"), heads, kv)


# Two prompts of different lengths, each prefilled alone into a scattered block table,
# then batched decode steps: mixed contexts, both with a partly filled last block.
PROMPT_LENS = (37, 200)
TABLES = [[9, 2, 30, 4], [5, 11, 0, 7, 21, 3, 8, 14, 19, 1, 6, 12, 13, 15]]
DECODE_STEPS = 4


def run_workload(runner: ModelRunner) -> list[torch.Tensor]:
    """Each prompt's prefill logits, then each decode step's: float32 on the CPU."""
    g = torch.Generator().manual_seed(1)
    out = []
    for n, table in zip(PROMPT_LENS, TABLES):
        prompt = torch.randint(0, 128, (1, n), generator=g).tolist()
        cover = table[: -(-n // 16)]
        out.append(runner.execute(prompt, [0], [cover], last_token_only=False).float().cpu())
    for step in range(DECODE_STEPS):
        starts = [n + step for n in PROMPT_LENS]
        tables = [t[: -(-(s + 1) // 16)] for t, s in zip(TABLES, starts)]
        ids = [[3 + step], [70 + step]]
        out.append(runner.execute(ids, starts, tables).float().cpu())
    return out


def assert_same_logits_and_picks(got, want, dtype):
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=TOL[dtype], atol=TOL[dtype])
        # Where the picks differ, both must be a near tie in both runs.
        rows_g, rows_w = g.reshape(-1, g.shape[-1]), w.reshape(-1, w.shape[-1])
        for rg, rw in zip(rows_g, rows_w):
            a, b = int(rw.argmax()), int(rg.argmax())
            if a != b:
                tie = cb.TIE.get(dtype, 0.0)
                for row in (rg, rw):
                    assert {a, b} <= set(row.topk(2).indices.tolist())
                    assert abs(float(row[a] - row[b])) <= tie


# ------------------------------------------------------------------ everywhere


def test_decode_tables_are_int32_and_count_the_new_token():
    md = build_attn_metadata([[4, 1], [7]], [20, 3], 1, 16, torch.device("cpu"))
    tables, lens = md.decode_tables()
    assert tables.dtype == lens.dtype == torch.int32
    assert tables.tolist() == [[4, 1], [7, 0]]
    assert lens.tolist() == [21, 4]
    assert md.decode_tables()[0] is tables  # built once per step, shared by every layer
    prefill = build_attn_metadata([[4, 1]], [0], 20, 16, torch.device("cpu"))
    with pytest.raises(ValueError, match="decode steps"):
        prefill.decode_tables()


def test_paged_backend_refuses_non_cuda(tiny_model):
    with pytest.raises(ValueError, match="needs CUDA"):
        ModelRunner(ModelConfig.from_json(tiny_model), device="cpu", dtype="float32",
                    num_blocks=32, block_size=16, attention_backend="paged")


def test_paged_wiring_matches_default_and_skips_the_gather(tiny_model, monkeypatch):
    """The model's paged path, with the reference standing in for the kernel, gives the
    default path's logits, and decode steps no longer gather K/V. Prefill still does."""
    config = ModelConfig.from_json(tiny_model)
    want = run_workload(ModelRunner(config, device="cpu", dtype="float32",
                                    num_blocks=32, block_size=16))

    runner = ModelRunner(config, device="cpu", dtype="float32", num_blocks=32, block_size=16)
    monkeypatch.setattr(model_mod, "paged_attention_decode", paged_attention_reference)
    for m in runner.model.modules():
        if isinstance(m, Attention):
            m.paged_decode = True
    gathers = []
    real_gather = runner.cache.gather
    monkeypatch.setattr(runner.cache, "gather",
                        lambda layer, tables: gathers.append(tables.shape) or
                        real_gather(layer, tables))
    got = run_workload(runner)

    layers = config.num_hidden_layers
    assert len(gathers) == len(PROMPT_LENS) * layers  # prefills only
    assert_same_logits_and_picks(got, want, "float32")


# ---------------------------------------------------------------------- CUDA


@cuda
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("graphs", [False, True])
def test_paged_backend_matches_default_backend(tiny_model, dtype, graphs):
    config = ModelConfig.from_json(tiny_model)
    out = {}
    for backend in ("default", "paged"):
        runner = ModelRunner(config, device="cuda", dtype=dtype, num_blocks=32, block_size=16,
                             attention_backend=backend, cuda_graphs=graphs, max_batch=8)
        out[backend] = run_workload(runner)
        if graphs:
            assert runner.graphs.stats.replays == DECODE_STEPS
    assert_same_logits_and_picks(out["paged"], out["default"], dtype)


@cuda
def test_paged_backend_selects_the_kernel_only_for_decode(tiny_model, monkeypatch):
    config = ModelConfig.from_json(tiny_model)
    runner = ModelRunner(config, device="cuda", dtype="float16", num_blocks=32, block_size=16,
                         attention_backend="paged")
    calls = []
    real = model_mod.paged_attention_decode
    monkeypatch.setattr(model_mod, "paged_attention_decode",
                        lambda *a: calls.append(a[0].shape) or real(*a))
    run_workload(runner)
    assert len(calls) == DECODE_STEPS * config.num_hidden_layers
    assert all(s == (2, config.num_attention_heads, 64) for s in calls)


# ------------------------------------------------------------ CUDA, real model

MAX_ERROR_RATIO = 1.2

# test_batching's prompts, unchatted, so 4 blocks of 16 cannot hold them all at once.
SHORT_PROMPTS = ["The capital of France is", "Water boils at",
                 "The three primary colours are", "In one word, the opposite of hot is"]
SHARED_PREFIX = (
    "You are a helpful assistant. Answer every question in exactly one short sentence, "
    "using plain language, with no preamble, no lists, and no restatement of the "
    "question itself. Question: "
)


def paged_vs_default(model_path, dtype, graphs, **kwargs):
    runs, stats = {}, {}
    for backend in ("default", "paged"):
        stats[backend] = {}
        _, tok, log = cb.run_greedy(str(model_path), dtype, graphs, backend,
                                    stats=stats[backend], **kwargs)
        runs[backend] = (tok, log)
    (tok_d, log_d), (tok_p, log_p) = runs["default"], runs["paged"]
    cb.assert_same_up_to_near_tie(tok_d, log_d, tok_p, log_p, cb.TIE[dtype],
                                  ("default", "paged"))
    return stats


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("graphs", [False, True])
def test_real_model_paged_matches_default_up_to_a_near_tie(model_path, dtype, graphs):
    paged_vs_default(model_path, dtype, graphs)


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("graphs", [False, True])
def test_real_model_paged_survives_preemption(model_path, graphs):
    """A pool too small for every request: preempted requests are recomputed by prefill
    (SDPA) and resume decoding through the kernel."""
    stats = paged_vs_default(
        model_path, "float16", graphs, prompts=SHORT_PROMPTS, max_tokens=[20] * 4,
        chat=False, engine_kwargs={"num_blocks": 4, "block_size": 16})
    assert stats["paged"]["preemptions"] > 0, "test did not exercise preemption"
    assert stats["default"]["preemptions"] > 0


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("graphs", [False, True])
def test_real_model_paged_with_prefix_cache_hits(model_path, graphs):
    """The second request's prefix blocks are shared with the first's; the kernel reads
    them through its own table like any other block."""
    prompts = [SHARED_PREFIX + q for q in ("Name a colour.", "Name a fruit.")]
    stats = paged_vs_default(
        model_path, "float16", graphs, prompts=prompts, max_tokens=[16, 16], chat=False,
        engine_kwargs={"num_blocks": 128})
    assert stats["paged"]["cached_tokens"] > 0, "test did not exercise the prefix cache"


@pytest.fixture(scope="module")
def fp32_teacher(model_path):
    """The fp32 math backend's greedy tokens, and its logits along them."""
    prompts, tokens, _ = cb.run_greedy(str(model_path), "float32", False, "math")
    return prompts, tokens, cb.fp32_reference(str(model_path), prompts, tokens)


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("graphs", [False, True])
def test_real_model_paged_logit_error_is_no_worse_than_default(model_path, fp32_teacher,
                                                               dtype, graphs):
    """Fed the same tokens at every step, the paged backend's largest logit error against
    fp32 is at most MAX_ERROR_RATIO times the default backend's, as for cuDNN."""
    prompts, tokens, ref = fp32_teacher
    err = {b: cb.max_logit_error(cb.teacher_forced(str(model_path), dtype, graphs, b,
                                                   prompts, tokens), ref)
           for b in ("default", "paged")}
    assert err["default"] > 0
    assert err["paged"] <= MAX_ERROR_RATIO * err["default"], err


_kspec = importlib.util.spec_from_file_location(
    "paged_kernel", Path(__file__).resolve().parent.parent / "bench/paged_kernel.py")
pk = importlib.util.module_from_spec(_kspec)
_kspec.loader.exec_module(pk)


@cuda
@pytest.mark.parametrize("context", [100, 700])
def test_kernel_benchmark_compares_like_with_like(context):
    """bench/paged_kernel.py's three workloads give the same attention output, and its
    timer returns a positive time."""
    with torch.inference_mode():
        q, k, v, tables, lens, mask = pk.build(3, context, torch.float16)
        dense = pk.gather_sdpa(q, k, v, tables, mask, None).squeeze(2)
        paged = model_mod.paged_attention_decode(q, k, v, tables, lens, 64**-0.5)
        torch.testing.assert_close(paged, dense, rtol=TOL["float16"], atol=TOL["float16"])
        assert pk.time_graph(lambda: pk.gather_sdpa(q, k, v, tables, mask, None), 2, 2) > 0
