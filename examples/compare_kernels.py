"""Kernel comparison example - manual attention vs SDPA.

This example demonstrates the difference between the manual attention
implementation and PyTorch's optimized SDPA (Scaled Dot-Product Attention)
kernel in terms of performance and output quality.
"""

import time

import torch

from nano_serve.generate import generate
from nano_serve.loader import load_config, load_tokenizer, load_weights
from nano_serve.sampler import make_sampler


def compare_kernels(weights, config, tokenizer, device, prompt: str, max_tokens: int = 50):
    """Compare manual attention vs SDPA kernel.

    Args:
        weights: Model weights.
        config: Model configuration.
        tokenizer: Tokenizer.
        device: Device to run on.
        prompt: Input prompt.
        max_tokens: Maximum tokens to generate.

    Returns:
        Dictionary with comparison results.
    """
    results = {}

    for use_fa, name in [(False, "Manual Attention"), (True, "SDPA Kernel")]:
        print(f"Running with {name}...")

        # Warm up
        _ = generate(
            prompt=prompt,
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=make_sampler(temperature=0.0),
            max_tokens=5,
            use_fa_kernel=use_fa,
        )

        if device.type == "mps":
            torch.mps.synchronize()

        # Benchmark
        start_time = time.time()

        output = generate(
            prompt=prompt,
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=make_sampler(temperature=0.0),
            max_tokens=max_tokens,
            use_fa_kernel=use_fa,
        )

        if device.type == "mps":
            torch.mps.synchronize()

        elapsed = time.time() - start_time

        results[name] = {
            "output": output,
            "time": elapsed,
            "tokens_per_sec": max_tokens / elapsed,
        }

    return results


def main():
    """Run kernel comparison."""
    model_path = "models/Qwen3-0.6B-fp16"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("=" * 60)
    print("Attention Kernel Comparison")
    print("=" * 60)
    print(f"Device: {device}")
    print()

    print("Loading model...")
    config = load_config(model_path)
    weights = load_weights(model_path, config, device)
    tokenizer = load_tokenizer(model_path)
    print("Model loaded!\n")

    prompt = "The key differences between Python and JavaScript are"

    results = compare_kernels(weights, config, tokenizer, device, prompt, max_tokens=50)

    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)

    for name, data in results.items():
        print(f"\n{name}:")
        print(f"  Time: {data['time']:.2f}s")
        print(f"  Speed: {data['tokens_per_sec']:.2f} tok/s")
        print(f"  Output: {data['output'][:150]}...")

    # Check output similarity (they should be very close)
    manual_output = results["Manual Attention"]["output"]
    sdpa_output = results["SDPA Kernel"]["output"]

    print("\n" + "=" * 60)
    print("Output Comparison")
    print("-" * 60)
    print(f"Outputs match: {manual_output == sdpa_output}")

    if manual_output != sdpa_output:
        print("Note: Small differences are expected due to floating point precision.")
        print("Manual and SDPA use different computation orders which can lead to")
        print("slightly different numerical results.")

    print()


if __name__ == "__main__":
    main()
