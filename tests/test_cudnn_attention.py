"""The experimental cuDNN attention backend: opt-in, strict, and the same outputs.

The comparisons need CUDA and skip elsewhere.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from mini_vllm.config import ModelConfig
from mini_vllm.engine import ModelRunner
from mini_vllm.model import Attention, Qwen2ForCausalLM, set_attention_backend

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuDNN attention needs CUDA")
TOL = {"float16": 2e-3, "bfloat16": 2e-2}


@pytest.fixture(scope="module")
def head64_model(tmp_path_factory):
    """Random weights in Qwen2.5-0.5B's attention shape: head_dim 64, 7 query heads per
    KV head, so the kernels see the shapes they will see in the real model."""
    path = tmp_path_factory.mktemp("head64")
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 448,
        "num_hidden_layers": 2,
        "num_attention_heads": 7,
        "num_key_value_heads": 1,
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


def test_default_backend_leaves_the_choice_to_pytorch(head64_model):
    runner = ModelRunner(ModelConfig.from_json(head64_model), device="cpu", dtype="float32",
                         num_blocks=8, block_size=16)
    layers = [m for m in runner.model.modules() if isinstance(m, Attention)]
    assert layers and all(m.sdpa_backends is None for m in layers)
    with pytest.raises(ValueError, match="one of"):
        set_attention_backend(runner.model, "flash")


def test_cudnn_backend_refuses_non_cuda(head64_model):
    with pytest.raises(ValueError, match="needs CUDA"):
        ModelRunner(ModelConfig.from_json(head64_model), device="cpu", dtype="float32",
                    num_blocks=8, block_size=16, attention_backend="cudnn")


def forward_both(path, dtype, **kwargs):
    """Prefill two rows, then a mixed-length decode step: logits per backend."""
    out = {}
    for backend in ("default", "cudnn"):
        runner = ModelRunner(ModelConfig.from_json(path), device="cuda", dtype=dtype,
                             num_blocks=64, block_size=16, attention_backend=backend,
                             **kwargs)
        g = torch.Generator().manual_seed(1)
        prompts = torch.randint(0, 128, (2, 37), generator=g).tolist()
        tables = [[0, 1, 2, 3], [8, 9, 10, 11]]
        prefill = runner.execute(prompts, [0, 0], tables, last_token_only=False)
        decodes = []
        for step in range(3):  # mixed context lengths: 37+step and 20+step
            decodes.append(runner.execute([[5 + step], [6 + step]], [37 + step, 20 + step],
                                          tables))
        out[backend] = [prefill.float().cpu()] + [d.float().cpu() for d in decodes]
        if kwargs.get("cuda_graphs"):
            assert runner.graphs.stats.replays == 3
    return out


@cuda
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("graphs", [False, True])
def test_cudnn_matches_default_backend(head64_model, dtype, graphs):
    out = forward_both(head64_model, dtype, cuda_graphs=graphs, max_batch=8)
    for got, want in zip(out["cudnn"], out["default"], strict=True):
        torch.testing.assert_close(got, want, rtol=TOL[dtype], atol=TOL[dtype])
        assert torch.equal(got.argmax(-1), want.argmax(-1))


# The real-model checks share bench/compare_backends.py's workload and helpers.
_spec = importlib.util.spec_from_file_location(
    "compare_backends", Path(__file__).resolve().parent.parent / "bench/compare_backends.py")
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)

# Relaxed from exact greedy equality, which cuDNN failed only at near ties: fp32 put the
# two candidates 0.0012 and 0.009 apart while every backend's error on that gap, the
# default's included, reached 0.043 (fp16) and 0.25 (bf16) on the L4. See NOTES.md.
# The default backend keeps its exact-match tests.
TIE = {"float16": 0.0625, "bfloat16": 0.25}
MAX_ERROR_RATIO = 1.2


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("graphs", [False, True])
def test_real_model_cudnn_matches_default_up_to_a_near_tie(model_path, dtype, graphs):
    """Same greedy tokens as the default backend, except that at the first token where
    they differ both backends must rank the two picks as a near tie: each pick in each
    backend's top two, within TIE of each other. Later tokens follow different prefixes
    and are not compared."""
    _, tok_d, log_d = cb.run_greedy(str(model_path), dtype, graphs, "default")
    _, tok_c, log_c = cb.run_greedy(str(model_path), dtype, graphs, "cudnn")
    assert tok_d.keys() == tok_c.keys()
    for rid in tok_d:
        t = cb.first_difference(tok_d[rid], tok_c[rid])
        if t is None:
            continue
        assert t < min(len(tok_d[rid]), len(tok_c[rid])), f"{rid}: lengths differ"
        a, b = tok_d[rid][t], tok_c[rid][t]
        for name, row in (("default", log_d[rid][t]), ("cudnn", log_c[rid][t])):
            top = set(row.topk(2).indices.tolist())
            assert {a, b} <= top, f"{rid} step {t}: {name}'s top two {top} miss {a}/{b}"
            gap = abs(float(row[a] - row[b]))
            assert gap <= TIE[dtype], f"{rid} step {t}: {name} gap {gap} > {TIE[dtype]}"


@pytest.fixture(scope="module")
def fp32_teacher(model_path):
    """The fp32 math backend's greedy tokens, and its logits along them."""
    prompts, tokens, _ = cb.run_greedy(str(model_path), "float32", False, "math")
    return prompts, tokens, cb.fp32_reference(str(model_path), prompts, tokens)


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("graphs", [False, True])
def test_real_model_cudnn_logit_error_is_no_worse_than_default(model_path, fp32_teacher,
                                                               dtype, graphs):
    """Fed the same tokens at every step, cuDNN's largest logit error against fp32 is at
    most MAX_ERROR_RATIO times the default backend's."""
    prompts, tokens, ref = fp32_teacher
    err = {b: cb.max_logit_error(cb.teacher_forced(str(model_path), dtype, graphs, b,
                                                   prompts, tokens), ref)
           for b in ("default", "cudnn")}
    assert err["default"] > 0
    assert err["cudnn"] <= MAX_ERROR_RATIO * err["default"], err
