"""Layer 0 -- Token Embedding."""

import torch


def embed_tokens(token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Token embedding lookup via weight indexing.

    Args:
        token_ids: Token ID tensor of shape (batch_size, seq_len), dtype int64 or int32.
        weight: Embedding weight of shape (vocab_size, hidden_size), dtype bfloat16.

    Returns:
        Embedded tensor of shape (batch_size, seq_len, hidden_size), dtype bfloat16.
    """
    return weight[token_ids]
