"""Layer 0 -- Rotary Position Embedding (RoPE)."""

import torch


class RoPE:
    """Rotary Position Embedding (Qwen3-style non-interleaved rotation)."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 1000000.0,
        device: torch.device | None = None,
    ):
        """Pre-compute cos/sin frequency table in float32.

        Args:
            head_dim: Dimension per attention head, must be even.
            max_seq_len: Maximum sequence length to pre-compute.
            theta: RoPE base frequency.
            device: Target device (e.g., MPS).
        """
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        half_dim = head_dim // 2
        # inv_freq: theta^(-i / (D/2)), i in [0, D/2)
        inv_freq = 1.0 / (theta ** (torch.arange(0, half_dim, device=device).float() / half_dim))

        # positions: (max_seq_len,)
        positions = torch.arange(max_seq_len, device=device).float()

        # freqs: (max_seq_len, half_dim)
        freqs = positions.unsqueeze(1) * inv_freq.unsqueeze(0)

        self.cos_freqs = torch.cos(freqs)  # (max_seq_len, half_dim)
        self.sin_freqs = torch.sin(freqs)  # (max_seq_len, half_dim)
        self.device = device

    def __call__(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Apply rotary position embedding.

        Qwen3-style non-interleaved rotation: split first/second half -> rotate -> concat.

        Args:
            x: Input tensor of shape (batch_size, seq_len, num_heads, head_dim).
            offset: Position offset for KV-cache decode phase.

        Returns:
            Rotated tensor of shape (batch_size, seq_len, num_heads, head_dim).
        """
        seq_len = x.shape[1]

        # Retrieve cos/sin for the corresponding positions (float32)
        cos = self.cos_freqs[offset : offset + seq_len, :]  # (seq_len, half_dim)
        sin = self.sin_freqs[offset : offset + seq_len, :]  # (seq_len, half_dim)

        # Cast x to float32 for computation
        orig_dtype = x.dtype
        x_f32 = x.to(torch.float32)

        # Split into first and second halves: (..., half_dim) each
        x1, x2 = x_f32.chunk(2, dim=-1)

        # Apply rotation: x_rotated = [x1*cos - x2*sin, x2*cos + x1*sin]
        # Broadcast cos/sin: (seq_len, half_dim) -> (1, seq_len, 1, half_dim)
        x1_rot = x1 * cos.unsqueeze(1) - x2 * sin.unsqueeze(
            1
        )  # (batch_size, seq_len, num_heads, half_dim)
        x2_rot = x2 * cos.unsqueeze(1) + x1 * sin.unsqueeze(1)

        x_rotated = torch.cat([x1_rot, x2_rot], dim=-1)

        return x_rotated.to(orig_dtype)
