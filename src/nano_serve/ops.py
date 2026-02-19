"""Layer 0 -- Shared primitives.

Single source of truth for all linear projections and activation functions
used across the project.
"""

import torch


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Bias-free linear projection: x @ weight.T.

    Args:
        x: Input tensor of shape (..., in_features).
        weight: Weight matrix of shape (out_features, in_features).

    Returns:
        Output tensor of shape (..., out_features).
    """
    return x @ weight.T


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU activation: x * sigmoid(x).

    Computed in float32 to avoid sigmoid saturation in float16.
    """
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    return (x_f32 * torch.sigmoid(x_f32)).to(orig_dtype)
