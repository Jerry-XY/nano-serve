"""Layer 3 -- Generation loop."""

from collections.abc import Callable

import torch

from nano_serve.kv_cache import KVCache
from nano_serve.model import Qwen3Config, Qwen3Weights, forward
from nano_serve.rope import RoPE


def generate(
    prompt: str,
    weights: Qwen3Weights,
    config: Qwen3Config,
    tokenizer,
    sampler: Callable[[torch.Tensor], torch.Tensor],
    max_tokens: int = 256,
    on_token: Callable[[int, str], None] | None = None,
    use_fa_kernel: bool = False,
) -> str:
    """Two-phase text generation (prefill + decode).

    Phase 1 (Prefill): Full prompt forward pass -> fill KV cache -> sample first token.
    Phase 2 (Decode):  Single-token forward (seq_len=1) -> cache update -> sample -> stream.

    Args:
        prompt: Input prompt text.
        weights: Model weights.
        config: Model configuration.
        tokenizer: Tokenizer instance (must have encode/decode/eos_token_id attributes).
        sampler: Sampling function, logits (batch_size, vocab_size) -> token_ids (batch_size,).
        max_tokens: Maximum number of tokens to generate.
        on_token: Optional callback receiving (token_id, token_text) for streaming output.
        use_fa_kernel: Use PyTorch SDPA kernel for attention instead of manual implementation.

    Returns:
        Generated text (the portion after the prompt).
    """
    device = weights.embedding.device

    # Encode prompt
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    prompt_len = len(token_ids)

    # Create KV caches (one per layer)
    kv_caches = [
        KVCache(
            batch_size=1,
            num_kv_heads=config.num_key_value_heads,
            max_seq_len=config.max_position_embeddings,
            head_dim=config.head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        for _ in range(config.num_hidden_layers)
    ]

    # Create shared RoPE instance
    rope = RoPE(
        head_dim=config.head_dim,
        max_seq_len=config.max_position_embeddings,
        theta=config.rope_theta,
        device=device,
    )

    # Store generated tokens
    generated_tokens = []

    # ===== Phase 1: Prefill =====
    with torch.no_grad():
        logits = forward(
            token_ids=input_ids,
            weights=weights,
            config=config,
            kv_caches=kv_caches,
            offset=0,
            rope=rope,
            use_fa_kernel=use_fa_kernel,
        )
    # Synchronize MPS for accurate timing and memory consistency
    if device.type == "mps":
        torch.mps.synchronize()

    # Sample next token (take logits at the last position)
    next_token_logits = logits[:, -1, :]  # (1, vocab_size)
    next_token = sampler(next_token_logits)  # (1,)
    next_token_id = next_token.item()

    # Check for EOS
    if next_token_id == tokenizer.eos_token_id:
        return ""

    generated_tokens.append(next_token_id)

    # Stream the first token
    if on_token is not None:
        token_text = tokenizer.decode([next_token_id], skip_special_tokens=True)
        on_token(next_token_id, token_text)

    # ===== Phase 2: Decode =====
    offset = prompt_len

    for _ in range(max_tokens - 1):
        # Single-token forward pass
        input_ids = torch.tensor([[next_token_id]], dtype=torch.long, device=device)

        with torch.no_grad():
            logits = forward(
                token_ids=input_ids,
                weights=weights,
                config=config,
                kv_caches=kv_caches,
                offset=offset,
                rope=rope,
                use_fa_kernel=use_fa_kernel,
            )

        # Sample next token
        next_token_logits = logits[:, -1, :]
        next_token = sampler(next_token_logits)
        next_token_id = next_token.item()

        offset += 1

        # Check for EOS
        if next_token_id == tokenizer.eos_token_id:
            break

        generated_tokens.append(next_token_id)

        # Stream output
        if on_token is not None:
            token_text = tokenizer.decode([next_token_id], skip_special_tokens=True)
            on_token(next_token_id, token_text)

    # Final MPS synchronization to ensure all ops complete
    if device.type == "mps":
        torch.mps.synchronize()

    # Decode the full generated text
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return generated_text
