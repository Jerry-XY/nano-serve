"""Custom sampler example - implementing different sampling strategies.

This example shows how to create custom sampling functions and compare
different sampling strategies (greedy, top-k, top-p, temperature).
"""

import torch

from nano_serve.generate import generate
from nano_serve.loader import load_config, load_tokenizer, load_weights
from nano_serve.sampler import make_sampler


def temperature_sampler(temperature: float = 1.0):
    """Create a temperature sampling function.

    Lower temperature = more focused, deterministic output.
    Higher temperature = more random, creative output.

    Args:
        temperature: Sampling temperature (0.0 to inf, default 1.0).

    Returns:
        Sampling function for generate().
    """

    def sampler(logits: torch.Tensor) -> torch.Tensor:
        """Sample with temperature scaling."""
        # Upcast to float32 -- softmax on float16 over a large vocabulary (151k tokens)
        # causes small probabilities to underflow to zero, destroying the distribution.
        logits_f32 = logits.to(torch.float32)
        scaled_logits = logits_f32 / temperature
        probs = torch.softmax(scaled_logits, dim=-1)
        # torch.multinomial requires CPU on MPS
        if probs.device.type == "mps":
            probs = probs.cpu()
        samples = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return samples.to(logits.device)

    return sampler


def compare_sampling_strategies(prompt: str, weights, config, tokenizer):
    """Generate text with different sampling strategies for comparison."""
    strategies = [
        ("Greedy", make_sampler(temperature=0.0)),
        ("Temperature 0.5", temperature_sampler(0.5)),
        ("Temperature 1.0", temperature_sampler(1.0)),
        ("Top-K (k=40)", make_sampler(top_k=40, temperature=1.0)),
        ("Top-P (p=0.9)", make_sampler(top_p=0.9, temperature=1.0)),
    ]

    print(f"Prompt: {prompt}")
    print("=" * 60)

    for name, sampler in strategies:
        print(f"\n{name}:")
        print("-" * 40)

        output = generate(
            prompt=prompt,
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=sampler,
            max_tokens=50,
        )

        print(output)


def main():
    """Run custom sampling examples."""
    model_path = "models/Qwen3-0.6B-fp16"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("Loading model...")
    config = load_config(model_path)
    weights = load_weights(model_path, config, device)
    tokenizer = load_tokenizer(model_path)
    print("Model loaded!\n")

    # Compare different sampling strategies
    prompt = "Once upon a time, in a distant galaxy,"
    compare_sampling_strategies(prompt, weights, config, tokenizer)

    print("\n" + "=" * 60)
    print("\nCustom temperature sampling example:")
    print("-" * 40)

    # Show how temperature affects creativity
    for temp in [0.3, 0.7, 1.2]:
        print(f"\nTemperature = {temp}:")
        output = generate(
            prompt="The meaning of life is",
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=temperature_sampler(temperature=temp),
            max_tokens=40,
        )
        print(f"  {output}")


if __name__ == "__main__":
    main()
