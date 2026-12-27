"""The paged decode-attention kernel and its PyTorch reference.

Every case scatters each sequence's blocks across the pool in random order and fills
every slot outside a sequence's context with NaN: the unused tail of a partly filled
last block, blocks no sequence owns, and the table's padding entries. Reading any of
them turns the output to NaN, so "finite and equal to the reference" also means "read
nothing it should not".

The reference tests run everywhere; the kernel tests need CUDA and skip elsewhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from mini_vllm.cache import PagedKVCache, build_attn_metadata
from mini_vllm.paged_attention import paged_attention_decode, paged_attention_reference

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel needs CUDA")

# The kernel accumulates in fp32 like the reference, so the difference is mostly the
# rounding of inputs to the output dtype and of exp/accumulation order.
TOL = {torch.float32: 2e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}


@dataclass
class Case:
    q: torch.Tensor  # (B, Hq, D)
    k_cache: torch.Tensor  # (num_blocks, block_size, Hkv, D)
    v_cache: torch.Tensor
    block_tables: torch.Tensor  # (B, max_blocks) int32
    context_lens: torch.Tensor  # (B,) int32
    k_dense: list[torch.Tensor]  # per sequence (n, Hkv, D), before scattering
    v_dense: list[torch.Tensor]
    scale: float


def make_case(lens, num_heads=14, num_kv_heads=2, head_dim=64, block_size=16,
              dtype=torch.float32, device="cpu", poison=float("nan"), spare_blocks=5,
              pad_extra=2, seed=0) -> Case:
    g = torch.Generator().manual_seed(seed)
    needed = [math.ceil(n / block_size) for n in lens]
    num_blocks = sum(needed) + spare_blocks + 1  # the last block is the padding block
    pad_block = num_blocks - 1
    order = torch.randperm(num_blocks - 1, generator=g).tolist()  # scattered placement
    shape = (num_blocks, block_size, num_kv_heads, head_dim)
    k_cache = torch.full(shape, poison, dtype=torch.float32)
    v_cache = torch.full(shape, poison, dtype=torch.float32)
    max_blocks = max(needed) + pad_extra
    tables, k_dense, v_dense = [], [], []
    for n, nb in zip(lens, needed):
        blocks, order = order[:nb], order[nb:]
        k = torch.randn(n, num_kv_heads, head_dim, generator=g)
        v = torch.randn(n, num_kv_heads, head_dim, generator=g)
        for t in range(n):
            k_cache[blocks[t // block_size], t % block_size] = k[t]
            v_cache[blocks[t // block_size], t % block_size] = v[t]
        tables.append(blocks + [pad_block] * (max_blocks - nb))
        k_dense.append(k.to(dtype))
        v_dense.append(v.to(dtype))
    q = torch.randn(len(lens), num_heads, head_dim, generator=g)
    to = {"device": device}
    return Case(
        q=q.to(dtype=dtype, **to),
        k_cache=k_cache.to(dtype=dtype, **to),
        v_cache=v_cache.to(dtype=dtype, **to),
        block_tables=torch.tensor(tables, dtype=torch.int32, **to),
        context_lens=torch.tensor(lens, dtype=torch.int32, **to),
        k_dense=[k.to(**to) for k in k_dense],
        v_dense=[v.to(**to) for v in v_dense],
        scale=head_dim**-0.5,
    )


def run(fn, c: Case) -> torch.Tensor:
    return fn(c.q, c.k_cache, c.v_cache, c.block_tables, c.context_lens, c.scale)


# Scattered tables, partial last blocks, mixed lengths in one batch.
LENGTHS = {
    "one_token": [1],
    "block_edges": [15, 16, 17],
    "mixed": [1, 7, 16, 33, 100, 511, 2048],
    "long": [4096, 3],
}
# (num_heads, num_kv_heads, head_dim): Qwen2.5-0.5B's 7:1, no grouping, 4:1, 8:1, and 128.
SHAPES = [(14, 2, 64), (8, 8, 64), (8, 2, 64), (8, 1, 64), (16, 2, 128)]


# --------------------------------------------------------------------------- reference

@pytest.mark.parametrize("lens", ["one_token", "block_edges", "mixed"])
@pytest.mark.parametrize("shape", SHAPES)
def test_reference_matches_dense_attention(lens, shape):
    """Against SDPA on each sequence's own contiguous K/V, before it was scattered."""
    h, hkv, d = shape
    c = make_case(LENGTHS[lens], num_heads=h, num_kv_heads=hkv, head_dim=d)
    got = run(paged_attention_reference, c)
    assert torch.isfinite(got).all()
    for b in range(len(c.k_dense)):
        want = F.scaled_dot_product_attention(
            c.q[b].unsqueeze(1),  # (Hq, 1, D)
            c.k_dense[b].transpose(0, 1),  # (Hkv, n, D)
            c.v_dense[b].transpose(0, 1),
            scale=c.scale, enable_gqa=True,
        ).squeeze(1)
        torch.testing.assert_close(got[b], want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("block_size", [16, 8])
def test_reference_matches_the_models_gather_and_mask(block_size):
    """The same answer as today's decode path: gather the table, mask j <= start, SDPA.

    Poisoned with zeros, not NaN: the masked path multiplies masked-out values by zero
    weights, and 0 * NaN is NaN.
    """
    lens = [1, 7, 16, 33, 100]
    c = make_case(lens, block_size=block_size, poison=0.0)
    cache = PagedKVCache(num_layers=1, num_blocks=c.k_cache.shape[0] - 1,
                         block_size=block_size, num_kv_heads=2, head_dim=64,
                         dtype=torch.float32, device=torch.device("cpu"))
    cache.k_cache[0].copy_(c.k_cache)
    cache.v_cache[0].copy_(c.v_cache)
    tables = [t[: math.ceil(n / block_size)] for t, n in zip(c.block_tables.tolist(), lens)]
    md = build_attn_metadata(tables, [n - 1 for n in lens], 1, block_size,
                             torch.device("cpu"))
    k_all, v_all = cache.gather(0, md.block_tables)
    want = F.scaled_dot_product_attention(
        c.q.unsqueeze(2), k_all.transpose(1, 2), v_all.transpose(1, 2),
        attn_mask=md.attn_mask, scale=c.scale, enable_gqa=True,
    ).squeeze(2)
    torch.testing.assert_close(run(paged_attention_reference, c), want, rtol=1e-5, atol=1e-5)


def test_reference_reads_only_the_context():
    """NaN everywhere outside the context changes nothing."""
    lens = LENGTHS["mixed"]
    clean = run(paged_attention_reference, make_case(lens, poison=0.0))
    poisoned = run(paged_attention_reference, make_case(lens))
    torch.testing.assert_close(poisoned, clean, rtol=0, atol=0)


def test_zero_context_gives_zeros():
    c = make_case([5, 3])
    c.context_lens[1] = 0
    out = run(paged_attention_reference, c)
    assert torch.equal(out[1], torch.zeros_like(out[1]))


def test_kernel_refuses_non_cuda_tensors():
    with pytest.raises(ValueError, match="needs CUDA"):
        run(paged_attention_decode, make_case([3]))


# --------------------------------------------------------------------------- kernel

@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("lens", list(LENGTHS))
@pytest.mark.parametrize("shape", SHAPES)
def test_kernel_matches_reference(dtype, lens, shape):
    h, hkv, d = shape
    c = make_case(LENGTHS[lens], num_heads=h, num_kv_heads=hkv, head_dim=d, dtype=dtype,
                  device="cuda")
    got = run(paged_attention_decode, c)
    assert got.dtype == dtype and got.shape == c.q.shape
    assert torch.isfinite(got).all(), "read a slot outside the context"
    want = run(paged_attention_reference, c)
    torch.testing.assert_close(got.float(), want.float(), rtol=TOL[dtype], atol=TOL[dtype])


@cuda
@pytest.mark.parametrize("block_size", [8, 16, 32])
def test_kernel_handles_other_block_sizes(block_size):
    c = make_case([1, block_size - 1, block_size, block_size + 1, 300],
                  block_size=block_size, dtype=torch.float16, device="cuda")
    got = run(paged_attention_decode, c)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, run(paged_attention_reference, c),
                               rtol=TOL[torch.float16], atol=TOL[torch.float16])


@cuda
def test_kernel_full_decode_batch():
    """Batch 32 with random lengths up to 2048, as a large decode step looks."""
    g = torch.Generator().manual_seed(1)
    lens = torch.randint(1, 2049, (32,), generator=g).tolist()
    c = make_case(lens, dtype=torch.float16, device="cuda", seed=1)
    got = run(paged_attention_decode, c)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, run(paged_attention_reference, c),
                               rtol=TOL[torch.float16], atol=TOL[torch.float16])


@cuda
def test_kernel_zero_context_gives_zeros():
    c = make_case([5, 3], dtype=torch.float16, device="cuda")
    c.context_lens[1] = 0
    out = run(paged_attention_decode, c)
    assert torch.equal(out[1], torch.zeros_like(out[1]))
    torch.testing.assert_close(out[0], run(paged_attention_reference, c)[0],
                               rtol=TOL[torch.float16], atol=TOL[torch.float16])


@cuda
def test_kernel_accepts_a_strided_query():
    """q as a view whose rows are strided, with head_dim still contiguous."""
    c = make_case([20, 40], dtype=torch.float16, device="cuda")
    wide = torch.randn(2, 14, 128, dtype=torch.float16, device="cuda")
    wide[..., :64] = c.q
    q = wide[..., :64]
    assert not q.is_contiguous()
    got = paged_attention_decode(q, c.k_cache, c.v_cache, c.block_tables, c.context_lens,
                                 c.scale)
    torch.testing.assert_close(got, run(paged_attention_reference, c),
                               rtol=TOL[torch.float16], atol=TOL[torch.float16])


@cuda
def test_kernel_replays_in_a_cuda_graph():
    """Captured once, then replayed after new queries, tables and lengths are written
    into the same tensors, as graph-mode decode does every step."""
    c = make_case([200, 120], dtype=torch.float16, device="cuda", seed=2)
    run(paged_attention_decode, c)  # compile and warm up outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(paged_attention_decode, c)
    graph.replay()
    torch.testing.assert_close(out, run(paged_attention_reference, c),
                               rtol=TOL[torch.float16], atol=TOL[torch.float16])

    c.q.copy_(torch.randn_like(c.q))
    c.block_tables.copy_(c.block_tables.flip(0))  # the sequences swap tables
    c.context_lens.copy_(torch.tensor([7, 150], dtype=torch.int32))  # within each table
    graph.replay()
    torch.testing.assert_close(out, run(paged_attention_reference, c),
                               rtol=TOL[torch.float16], atol=TOL[torch.float16])


@cuda
@pytest.mark.parametrize("bad, match", [
    ("group", "query heads per KV head"),
    ("head_dim", "head_dim must be 64 or 128"),
    ("dtype", "share a dtype"),
    ("table_dtype", "int32"),
    ("rows", "one row per sequence"),
])
def test_kernel_rejects_bad_inputs(bad, match):
    c = make_case([5, 9], dtype=torch.float16, device="cuda")
    q, k, v, bt, cl = c.q, c.k_cache, c.v_cache, c.block_tables, c.context_lens
    if bad == "group":
        q = torch.randn(2, 18, 64, dtype=torch.float16, device="cuda")  # 9 per KV head
    elif bad == "head_dim":
        q, k, v = q[..., :32].contiguous(), k[..., :32].contiguous(), v[..., :32].contiguous()
    elif bad == "dtype":
        q = q.float()
    elif bad == "table_dtype":
        bt = bt.long()
    elif bad == "rows":
        cl = cl[:1].contiguous()
    with pytest.raises(RuntimeError, match=match):
        paged_attention_decode(q, k, v, bt, cl, c.scale)
