"""The experimental cuDNN attention backend: opt-in, strict, and the same outputs.

The comparisons need CUDA and skip elsewhere.
"""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from mini_vllm.config import ModelConfig
from mini_vllm.engine import LLMEngine, ModelRunner
from mini_vllm.model import Attention, Qwen2ForCausalLM, set_attention_backend
from mini_vllm.request import SamplingParams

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


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("graphs", [False, True])
def test_real_model_cudnn_gives_the_same_greedy_tokens(model_path, dtype, graphs):
    prompts = ["The capital of France is", "Explain paged attention briefly.",
               "def fibonacci(n):", "List three prime numbers:"]
    outputs = {}
    for backend in ("default", "cudnn"):
        engine = LLMEngine(model_path, device="cuda", dtype=dtype, num_blocks=256,
                           cuda_graphs=graphs, attention_backend=backend)
        for i, p in enumerate(prompts):
            engine.add_request(f"r{i}", engine.encode(p),
                               SamplingParams(temperature=0.0, max_tokens=16 + 8 * i))
        got = {}
        while engine.has_unfinished_requests():
            for o in engine.step():
                got.setdefault(o.request_id, []).extend(o.new_token_ids)
        outputs[backend] = got
    assert outputs["cudnn"] == outputs["default"]
