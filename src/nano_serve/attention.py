"""Attention module for transformer."""

import math

import torch
import torch.nn.functional as F

from nano_serve.kv_cache import KVCache
from nano_serve.norm import rms_norm
from nano_serve.ops import linear
from nano_serve.rope import RoPE


def causal_mask(q_len: int, kv_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Create a causal attention mask.

    Allows position i to attend to positions j where j <= i.
    Supports KV-cache scenarios where kv_len >= q_len.

    Args:
        q_len: Query sequence length.
        kv_len: Key/Value sequence length (includes cached tokens).
        dtype: Output dtype (should be float32).
        device: Target device.

    Returns:
        Mask tensor of shape (q_len, kv_len). Allowed positions are 0.0,
        forbidden positions are -inf.
    """
    # Lower-triangular with diagonal offset (kv_len - q_len)
    # Query position i can attend to key positions <= i + (kv_len - q_len)
    mask = torch.tril(torch.ones(q_len, kv_len, device=device), diagonal=kv_len - q_len)
    mask = torch.where(
        mask.bool(), torch.tensor(0.0, device=device), torch.tensor(-float("inf"), device=device)
    )
    return mask.to(dtype)


def scaled_dot_product_attention_grouped(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    scale: float | None = None,
    use_fa_kernel: bool = False,
) -> torch.Tensor:
    """Grouped Query Attention (GQA) scaled dot-product attention.

    Args:
        q: Query tensor of shape (batch_size, num_q_heads, q_len, head_dim).
        k: Key tensor of shape (batch_size, num_kv_heads, kv_len, head_dim).
        v: Value tensor of shape (batch_size, num_kv_heads, kv_len, head_dim).
        mask: Optional mask of shape (q_len, kv_len) or broadcastable to
            (batch_size, num_q_heads, q_len, kv_len).
        scale: Optional scale factor. Defaults to 1/sqrt(head_dim).
        use_fa_kernel: Use PyTorch SDPA kernel instead of manual implementation.

    Returns:
        Attention output of shape (batch_size, num_q_heads, q_len, head_dim).
    """
    bs, num_q_heads, q_len, head_dim = q.shape
    _, num_kv_heads, kv_len, _ = k.shape

    # Determine scale factor
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # GQA: expand KV heads to match Q heads
    assert num_q_heads % num_kv_heads == 0, (
        f"num_q_heads {num_q_heads} must be divisible by num_kv_heads {num_kv_heads}"
    )
    n_rep = num_q_heads // num_kv_heads

    # Expand K and V by repeating heads
    # (bs, num_kv_heads, kv_len, head_dim) -> (bs, num_q_heads, kv_len, head_dim)
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)

    # Upcast Q, K, V to float32 for the entire attention computation.
    # bfloat16 matmul accumulates rounding errors that compound across 28 layers;
    # the MLX reference does the same upcast before attention.
    orig_dtype = q.dtype
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    v = v.to(torch.float32)

    # Use optimized SDPA kernel if requested
    if use_fa_kernel:
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=False, scale=scale
        )
        return output.to(orig_dtype)

    # Manual attention implementation (default, for educational value)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale

    if mask is not None:
        scores = scores + mask

    attn_weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, v)

    return output.to(orig_dtype)


def attention(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    o_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope: RoPE,
    kv_cache: KVCache,
    offset: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float = 1e-6,
    use_fa_kernel: bool = False,
) -> torch.Tensor:
    """Grouped Query Attention forward pass with Q/K RMSNorm (Qwen3-style).

    Full attention pipeline:
    1. Q/K/V projection (ops.linear)
    2. Reshape -> (batch_size, seq_len, num_heads/num_kv_heads, head_dim)
    3. Q/K RMSNorm (norm.rms_norm) -- Qwen3 specific
    4. RoPE (rope.__call__)
    5. Transpose -> (batch_size, num_heads, seq_len, head_dim)
    6. KV cache update (kv_cache.update)
    7. GQA: expand KV -> scores -> causal mask -> softmax -> attn @ V
    8. Reshape + O projection

    Args:
        x: Input tensor of shape (batch_size, seq_len, hidden_size).
        q_weight: Query projection weight of shape (num_heads * head_dim, hidden_size).
        k_weight: Key projection weight of shape (num_kv_heads * head_dim, hidden_size).
        v_weight: Value projection weight of shape (num_kv_heads * head_dim, hidden_size).
        o_weight: Output projection weight of shape (hidden_size, num_heads * head_dim).
        q_norm_weight: Query RMSNorm weight of shape (head_dim,).
        k_norm_weight: Key RMSNorm weight of shape (head_dim,).
        rope: RoPE instance for position encoding.
        kv_cache: KVCache instance for key-value caching.
        offset: Position offset for RoPE.
        num_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads (GQA).
        head_dim: Dimension per attention head.
        rms_norm_eps: Epsilon for RMSNorm.
        use_fa_kernel: Use PyTorch SDPA kernel for attention instead of manual implementation.

    Returns:
        Output tensor of shape (batch_size, seq_len, hidden_size).
    """
    bs, seq_len, _ = x.shape

    # 1. Q/K/V projection
    q = linear(x, q_weight)  # (bs, seq_len, num_heads * head_dim)
    k = linear(x, k_weight)  # (bs, seq_len, num_kv_heads * head_dim)
    v = linear(x, v_weight)  # (bs, seq_len, num_kv_heads * head_dim)

    # 2. Reshape to (bs, seq_len, num_heads, head_dim)
    q = q.reshape(bs, seq_len, num_heads, head_dim)
    k = k.reshape(bs, seq_len, num_kv_heads, head_dim)
    v = v.reshape(bs, seq_len, num_kv_heads, head_dim)

    # 3. Q/K RMSNorm (Qwen3-specific)
    q = rms_norm(q, q_norm_weight, eps=rms_norm_eps)
    k = rms_norm(k, k_norm_weight, eps=rms_norm_eps)

    # 4. Apply RoPE
    q = rope(q, offset=offset)
    k = rope(k, offset=offset)

    # 5. Transpose to (bs, num_heads, seq_len, head_dim)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # 6. KV cache update
    k_cached, v_cached = kv_cache.update(k, v)
    kv_len = k_cached.shape[2]  # Total cached sequence length

    # 7. Compute attention with causal mask
    mask = causal_mask(seq_len, kv_len, torch.float32, x.device)
    mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, kv_len)

    attn_output = scaled_dot_product_attention_grouped(
        q, k_cached, v_cached, mask=mask, use_fa_kernel=use_fa_kernel
    )

    # 8. Reshape and apply output projection
    # (bs, num_heads, seq_len, head_dim) -> (bs, seq_len, num_heads * head_dim)
    attn_output = attn_output.transpose(1, 2).reshape(bs, seq_len, num_heads * head_dim)

    output = linear(attn_output, o_weight)

    return output
