"""Layer 0 -- RMSNorm."""

import torch


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply Root Mean Square Layer Normalization.

    RMSNorm(x) = weight * x * rsqrt(mean(x^2, dim=-1, keepdim=True) + eps).

    Internal computation is performed in float32 for numerical stability,
    then the result is cast back to the original dtype.

    Args:
        x: Input tensor of shape (..., hidden_size).
        weight: Learnable scale of shape (hidden_size,), stored in float32.
        eps: Small constant to prevent division by zero.

    Returns:
        Normalized tensor of shape (..., hidden_size), same dtype as x.
    """
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    x_norm = x_f32 * torch.rsqrt(variance + eps)
    return (weight * x_norm).to(orig_dtype)
