"""Layer 0 -- Static pre-allocated KV Cache.

torch.cat is strictly forbidden for cache updates (causes memory fragmentation
and known memory leaks on the MPS backend).
"""

import torch


class KVCache:
    """Static pre-allocated KV cache with in-place slice assignment updates."""

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        """Pre-allocate two zero tensors for key and value caching.

        Args:
            batch_size: Batch size.
            num_kv_heads: Number of key/value heads.
            max_seq_len: Maximum sequence length.
            head_dim: Dimension per attention head.
            dtype: Data type (typically bfloat16).
            device: Target device (typically MPS).
        """
        self.cache_k = torch.zeros(
            (batch_size, num_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device,
        )
        self.cache_v = torch.zeros(
            (batch_size, num_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device,
        )
        self.seq_len = 0  # Cursor: number of filled positions
        self.max_seq_len = max_seq_len

    @property
    def offset(self) -> int:
        """Current cached sequence length, used as RoPE offset."""
        return self.seq_len

    def update(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new key/value entries in-place and return the valid slice.

        Args:
            key: New key tensor of shape (batch_size, num_kv_heads, new_seq_len, head_dim).
            value: New value tensor of shape (batch_size, num_kv_heads, new_seq_len, head_dim).

        Returns:
            Tuple of (cached_keys, cached_values), each of shape
            (batch_size, num_kv_heads, total_seq_len, head_dim).
        """
        new_len = key.shape[2]

        # In-place write, no new memory allocation
        self.cache_k[:, :, self.seq_len : self.seq_len + new_len, :] = key
        self.cache_v[:, :, self.seq_len : self.seq_len + new_len, :] = value

        self.seq_len += new_len

        # Return slices (views, no copy)
        return (
            self.cache_k[:, :, : self.seq_len, :],
            self.cache_v[:, :, : self.seq_len, :],
        )

    def reset(self) -> None:
        """Reset the cursor position without releasing memory."""
        self.seq_len = 0
