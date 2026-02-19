"""Qwen3 model assembly."""

from dataclasses import dataclass

import torch

from nano_serve.attention import attention
from nano_serve.embedding import embed_tokens
from nano_serve.kv_cache import KVCache
from nano_serve.mlp import mlp
from nano_serve.norm import rms_norm
from nano_serve.ops import linear
from nano_serve.rope import RoPE


@dataclass
class Qwen3Config:
    """Qwen3 model configuration."""

    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    intermediate_size: int
    vocab_size: int
    rope_theta: float
    rms_norm_eps: float
    head_dim: int
    tie_word_embeddings: bool
    max_position_embeddings: int


@dataclass
class TransformerBlockWeights:
    """Weights for a single transformer block."""

    q_proj: torch.Tensor  # (num_heads * head_dim, hidden_size)
    k_proj: torch.Tensor  # (num_kv_heads * head_dim, hidden_size)
    v_proj: torch.Tensor  # (num_kv_heads * head_dim, hidden_size)
    o_proj: torch.Tensor  # (hidden_size, num_heads * head_dim)
    q_norm: torch.Tensor  # (head_dim,) float32
    k_norm: torch.Tensor  # (head_dim,) float32
    gate_proj: torch.Tensor  # (intermediate_size, hidden_size)
    up_proj: torch.Tensor  # (intermediate_size, hidden_size)
    down_proj: torch.Tensor  # (hidden_size, intermediate_size)
    input_layernorm: torch.Tensor  # (hidden_size,) float32
    post_attention_layernorm: torch.Tensor  # (hidden_size,) float32


@dataclass
class Qwen3Weights:
    """Complete Qwen3 model weights."""

    embedding: torch.Tensor  # (vocab_size, hidden_size) bfloat16
    layers: list[TransformerBlockWeights]
    final_norm: torch.Tensor  # (hidden_size,) float32
    lm_head: torch.Tensor | None  # None if tied embeddings


def transformer_block(
    x: torch.Tensor,
    weights: TransformerBlockWeights,
    rope: RoPE,
    kv_cache: KVCache,
    offset: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float,
    use_fa_kernel: bool = False,
) -> torch.Tensor:
    """Single transformer block forward pass (pre-norm architecture).

    Args:
        x: Input tensor of shape (batch_size, seq_len, hidden_size).
        weights: Transformer block weights.
        rope: RoPE instance for position encoding.
        kv_cache: KV cache for this layer.
        offset: Position offset for RoPE and KV cache.
        num_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads.
        head_dim: Dimension per attention head.
        rms_norm_eps: Epsilon for RMSNorm.
        use_fa_kernel: Use PyTorch SDPA kernel for attention.

    Returns:
        Output tensor of shape (batch_size, seq_len, hidden_size).
    """
    # Pre-norm -> attention -> residual
    h = rms_norm(x, weights.input_layernorm, eps=rms_norm_eps)
    attn_out = attention(
        h,
        weights.q_proj,
        weights.k_proj,
        weights.v_proj,
        weights.o_proj,
        weights.q_norm,
        weights.k_norm,
        rope,
        kv_cache,
        offset,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=rms_norm_eps,
        use_fa_kernel=use_fa_kernel,
    )
    h = x + attn_out

    # Pre-norm -> MLP -> residual
    mlp_out = mlp(
        rms_norm(h, weights.post_attention_layernorm, eps=rms_norm_eps),
        weights.gate_proj,
        weights.up_proj,
        weights.down_proj,
    )
    out = h + mlp_out

    return out


def forward(
    token_ids: torch.Tensor,
    weights: Qwen3Weights,
    config: Qwen3Config,
    kv_caches: list[KVCache],
    offset: int,
    rope: RoPE,
    use_fa_kernel: bool = False,
) -> torch.Tensor:
    """Qwen3 model forward pass.

    Args:
        token_ids: Input token IDs of shape (batch_size, seq_len).
        weights: Model weights.
        config: Model configuration.
        kv_caches: List of KV caches (one per layer).
        offset: Position offset for RoPE.
        rope: RoPE instance for position encoding.
        use_fa_kernel: Use PyTorch SDPA kernel for attention.

    Returns:
        Logits tensor of shape (batch_size, seq_len, vocab_size).
    """
    # Token embedding
    h = embed_tokens(token_ids, weights.embedding)

    # Transformer blocks
    for i in range(config.num_hidden_layers):
        h = transformer_block(
            h,
            weights.layers[i],
            rope,
            kv_caches[i],
            offset,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            use_fa_kernel=use_fa_kernel,
        )

    # Final layer norm
    h = rms_norm(h, weights.final_norm, eps=config.rms_norm_eps)

    # LM head (tied or separate)
    if weights.lm_head is not None:
        logits = linear(h, weights.lm_head)
    else:
        # Tied embeddings: reuse embedding weight as LM head
        logits = linear(h, weights.embedding)

    return logits
