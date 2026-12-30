"""Decode attention that reads K/V through the block table, without gathering it.

``paged_attention_decode`` runs the CUDA kernel in ``csrc/paged_attention.cu``, which is
compiled on first use with ``torch.utils.cpp_extension`` (it needs nvcc and ninja, the
``cuda`` extra) and cached by PyTorch after that. ``paged_attention_reference`` is the
same computation in plain PyTorch: the definition the kernel is tested against.

Both take one layer of the cache pool as ``PagedKVCache`` stores it,
``(num_blocks, block_size, num_kv_heads, head_dim)``, and one query token per sequence.
Sequence ``b`` attends over its first ``context_lens[b]`` cache positions: in a decode
step that is ``start + 1``, its context including the token just written. Query head
``h`` uses KV head ``h // (num_heads // num_kv_heads)``, as ``repeat_kv`` did.
"""

from __future__ import annotations

from pathlib import Path

import torch

# Context tokens per thread block in the kernel; must match kPartition in the .cu file
# (a CUDA test checks). Tables wider than this split each context into partitions whose
# results a second kernel merges.
PARTITION_SIZE = 256

_EXTENSION = None
_SOURCE = Path(__file__).resolve().parent / "csrc" / "paged_attention.cu"


def load_extension(verbose: bool = False):
    """Compile (first call only) and import the CUDA extension."""
    global _EXTENSION
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load

        _EXTENSION = load(
            name="mini_vllm_paged_attention",
            sources=[str(_SOURCE)],
            extra_cuda_cflags=["-O3", "-lineinfo"],
            verbose=verbose,
        )
    return _EXTENSION


def paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """q: (batch, num_heads, head_dim). Returns (batch, num_heads, head_dim) in q's dtype.

    block_tables: (batch, max_blocks) and context_lens: (batch,), int32 on q's device.
    Entries of a table past a sequence's last block are never read. A context length of
    0 gives zeros.
    """
    if q.device.type != "cuda":
        raise ValueError("paged_attention_decode needs CUDA tensors; use "
                         "paged_attention_reference elsewhere")
    return load_extension().paged_attention_decode(
        q, k_cache, v_cache, block_tables, context_lens, float(scale))


def paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """The kernel's definition, in fp32: per sequence, gather exactly its context
    through its table and attend over it. Slow; for tests."""
    batch, num_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    group = num_heads // num_kv_heads
    out = torch.zeros(batch, num_heads, head_dim, dtype=torch.float32, device=q.device)
    for b, n in enumerate(context_lens.tolist()):
        if n == 0:
            continue
        blocks = block_tables[b, : -(-n // block_size)].long()
        k = k_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:n].float()
        v = v_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:n].float()
        k = k.repeat_interleave(group, dim=1)  # (n, num_heads, head_dim)
        v = v.repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,nhd->hn", q[b].float(), k) * scale
        out[b] = torch.einsum("hn,nhd->hd", scores.softmax(dim=-1), v)
    return out.to(q.dtype)
