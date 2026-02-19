"""MLP module for transformer."""

import torch

from nano_serve.ops import linear, silu


def mlp(
    x: torch.Tensor,
    gate_proj_weight: torch.Tensor,
    up_proj_weight: torch.Tensor,
    down_proj_weight: torch.Tensor,
) -> torch.Tensor:
    """SiLU-gated MLP forward pass.

    Formula: down_proj(silu(gate_proj(x)) * up_proj(x))

    Args:
        x: Input tensor of shape (batch_size, seq_len, hidden_size).
        gate_proj_weight: Gate projection weight of shape
            (intermediate_size, hidden_size).
        up_proj_weight: Up projection weight of shape
            (intermediate_size, hidden_size).
        down_proj_weight: Down projection weight of shape
            (hidden_size, intermediate_size).

    Returns:
        Output tensor of shape (batch_size, seq_len, hidden_size).
    """
    # Gate projection with SiLU activation
    gate = linear(x, gate_proj_weight)
    gate_activated = silu(gate)

    # Up projection
    up = linear(x, up_proj_weight)

    # Element-wise multiply (gating)
    hidden = gate_activated * up

    # Down projection back to hidden_size
    output = linear(hidden, down_proj_weight)

    return output
