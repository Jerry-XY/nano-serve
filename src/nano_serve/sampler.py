"""Layer 0 -- Sampling strategies."""

from collections.abc import Callable

import torch


def make_sampler(
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Create a sampling function with the specified strategy.

    Args:
        temperature: Temperature parameter. 0 means greedy (argmax).
        top_k: Keep only the top-k highest probability tokens.
        top_p: Nucleus sampling threshold.

    Returns:
        A callable: logits (batch_size, vocab_size) -> token_ids (batch_size,).
    """

    def sampler(logits: torch.Tensor) -> torch.Tensor:
        """Sample token IDs from logits."""
        # temperature=0: greedy decoding (no precision concerns, just argmax)
        if temperature == 0.0:
            return torch.argmax(logits, dim=-1)

        # Upcast to float32 for sampling: softmax over 151k vocab in bfloat16
        # loses mantissa precision in the cumulative sum, distorting the
        # probability distribution at non-zero temperatures.
        logits_f32 = logits.to(torch.float32) / temperature

        # Convert to probabilities
        probs = torch.softmax(logits_f32, dim=-1)

        # Top-k filtering
        if top_k is not None and top_k > 0:
            # Get the top-k threshold
            k = min(top_k, probs.shape[-1])
            topk_vals, _ = torch.topk(probs, k)
            min_topk = topk_vals[..., -1].unsqueeze(-1)
            probs = torch.where(probs < min_topk, torch.zeros_like(probs), probs)
            # Re-normalize
            probs = probs / probs.sum(dim=-1, keepdim=True)

        # Top-p (nucleus) filtering
        if top_p is not None and top_p < 1.0:
            # Sort probabilities in descending order
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            # Compute cumulative probabilities
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            # Find positions where cumulative probability exceeds top_p
            mask = cumsum_probs > top_p
            # Keep the first token that exceeds top_p (ensure at least one)
            mask = torch.roll(mask, shifts=1, dims=-1)
            mask[..., 0] = False
            # Zero out probabilities outside the nucleus
            sorted_probs = torch.where(mask, torch.zeros_like(sorted_probs), sorted_probs)
            # Re-normalize
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            # Scatter back to original index order
            probs = torch.zeros_like(probs).scatter_(-1, sorted_indices, sorted_probs)

        # Numerical stability: clamp negative values and handle NaN
        probs = torch.clamp(probs, min=0.0)
        probs = torch.nan_to_num(probs, nan=0.0)
        # Re-normalize after clamping
        prob_sum = probs.sum(dim=-1, keepdim=True)
        probs = torch.where(prob_sum > 0, probs / prob_sum, probs)

        # Multinomial sampling
        # torch.multinomial requires CPU or CUDA; MPS needs special handling
        if probs.device.type == "mps":
            probs_cpu = probs.cpu()
            samples = torch.multinomial(probs_cpu, num_samples=1).squeeze(-1)
            return samples.to(probs.device)
        else:
            return torch.multinomial(probs, num_samples=1).squeeze(-1)

    return sampler
