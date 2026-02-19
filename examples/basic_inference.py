"""Basic inference example - simplest way to generate text.

This example demonstrates the minimal code needed to run inference
with the nano-serve engine.
"""

import torch

from nano_serve.generate import generate
from nano_serve.loader import load_config, load_tokenizer, load_weights
from nano_serve.sampler import make_sampler


def main():
    """Run basic text generation."""
    # Configuration (use fp16 converted model — MPS does not support bfloat16)
    model_path = "models/Qwen3-0.6B-fp16"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print(f"Loading model on {device}...")

    # Load model configuration and weights
    config = load_config(model_path)
    weights = load_weights(model_path, config, device)

    # Load tokenizer
    tokenizer = load_tokenizer(model_path)

    print(f"Model loaded: {config.num_hidden_layers} layers, {config.hidden_size} hidden dim")
    print("-" * 50)

    # Generate text
    prompt = "The future of artificial intelligence is"
    print(f"Prompt: {prompt}")
    print("-" * 50)

    output = generate(
        prompt=prompt,
        weights=weights,
        config=config,
        tokenizer=tokenizer,
        sampler=make_sampler(temperature=0.0),
        max_tokens=100,
    )

    print(f"Generated: {output}")


if __name__ == "__main__":
    main()
