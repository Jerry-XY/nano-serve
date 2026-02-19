"""Benchmark example - measuring inference performance.

This example demonstrates how to benchmark the model's performance
and understand the trade-offs between different configurations.
"""

import time

import torch

from nano_serve.generate import generate
from nano_serve.loader import load_config, load_tokenizer, load_weights
from nano_serve.sampler import make_sampler


def benchmark_generation(
    weights,
    config,
    tokenizer,
    device,
    prompt: str,
    max_tokens: int = 100,
) -> dict:
    """Benchmark text generation performance.

    Args:
        weights: Model weights.
        config: Model configuration.
        tokenizer: Tokenizer.
        device: Device to run on.
        prompt: Input prompt.
        max_tokens: Maximum tokens to generate.

    Returns:
        Dictionary with benchmark results.
    """
    # Count input tokens
    input_tokens = len(tokenizer.encode(prompt))

    # Warm up
    _ = generate(
        prompt=prompt,
        weights=weights,
        config=config,
        tokenizer=tokenizer,
        sampler=make_sampler(temperature=0.0),
        max_tokens=10,
    )

    # Synchronize for accurate timing
    if device.type == "mps":
        torch.mps.synchronize()

    # Actual benchmark
    start_time = time.time()

    output = generate(
        prompt=prompt,
        weights=weights,
        config=config,
        tokenizer=tokenizer,
        sampler=make_sampler(temperature=0.0),
        max_tokens=max_tokens,
    )

    if device.type == "mps":
        torch.mps.synchronize()

    end_time = time.time()

    # Count generated tokens (generate() returns only the new text, not the prompt)
    generated_tokens = len(tokenizer.encode(output))

    elapsed = end_time - start_time
    tokens_per_sec = generated_tokens / elapsed if elapsed > 0 else 0

    return {
        "prompt": prompt,
        "input_tokens": input_tokens,
        "generated_tokens": generated_tokens,
        "elapsed_seconds": elapsed,
        "tokens_per_second": tokens_per_sec,
        "output": output[:200] + "..." if len(output) > 200 else output,
    }


def main():
    """Run benchmarks."""
    model_path = "models/Qwen3-0.6B-fp16"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("=" * 60)
    print("nano-serve Performance Benchmark")
    print("=" * 60)
    print(f"Device: {device}")
    print()

    print("Loading model...")
    config = load_config(model_path)
    weights = load_weights(model_path, config, device)
    tokenizer = load_tokenizer(model_path)

    print("Model: Qwen3-0.6B")
    print(f"  Layers: {config.num_hidden_layers}")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Attention heads: {config.num_attention_heads}")
    print(f"  KV heads: {config.num_key_value_heads}")
    print()

    # Test prompts of different lengths
    test_cases = [
        ("Short prompt (5 tokens)", "Hello world"),
        (
            "Medium prompt (20 tokens)",
            "Explain the concept of machine learning and how it differs from "
            "traditional programming.",
        ),
        (
            "Long prompt (100+ tokens)",
            "The history of artificial intelligence began in the 1950s when researchers "
            "first started exploring whether machines could simulate human intelligence. "
            "Early work focused on symbolic reasoning and expert systems. In the 1980s, "
            "machine learning emerged as a new approach where computers could learn from "
            "data. The 2010s saw the rise of deep learning, which uses neural networks "
            "with many layers. Today, large language models like GPT and Claude represent "
            "the cutting edge of AI research.",
        ),
    ]

    print("Running benchmarks...")
    print("=" * 60)

    for name, prompt in test_cases:
        print(f"\n{name}")
        print("-" * 60)

        results = benchmark_generation(weights, config, tokenizer, device, prompt, max_tokens=50)

        print(f"Input tokens: {results['input_tokens']}")
        print(f"Generated tokens: {results['generated_tokens']}")
        print(f"Time: {results['elapsed_seconds']:.2f}s")
        print(f"Speed: {results['tokens_per_second']:.2f} tok/s")
        print()

    # Memory usage estimate
    print("=" * 60)
    print("Memory Usage Estimate")
    print("-" * 60)

    # Model weights (float16)
    vocab_size = config.vocab_size
    hidden_size = config.hidden_size
    num_layers = config.num_hidden_layers
    intermediate_size = config.intermediate_size
    head_dim = config.head_dim
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads

    # Embedding: vocab_size * hidden_size * 2 bytes
    embedding_mem = vocab_size * hidden_size * 2 / 1024 / 1024

    # Per layer (all in float16 = 2 bytes)
    attn_mem = (num_heads + 2 * num_kv_heads) * head_dim * hidden_size * 2  # Q/K/V proj
    attn_mem += num_heads * head_dim * hidden_size * 2  # O proj
    mlp_mem = (intermediate_size * hidden_size * 2) * 3  # gate, up, down
    layer_mem = (attn_mem + mlp_mem) / 1024 / 1024

    # Total
    total_mem = embedding_mem + layer_mem * num_layers

    # KV cache (for max_seq_len=2048)
    kv_cache_mem = 2 * num_layers * num_kv_heads * 2048 * head_dim * 2 / 1024 / 1024

    print(f"Model weights: ~{total_mem:.1f} MB")
    print(f"KV cache (max): ~{kv_cache_mem:.1f} MB")
    print(f"Total (approx): ~{total_mem + kv_cache_mem:.1f} MB")
    print()


if __name__ == "__main__":
    main()
