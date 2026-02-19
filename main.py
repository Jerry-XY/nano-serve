#!/usr/bin/env python3
"""CLI entry point for nano-serve inference."""

import argparse
import time

import torch

from nano_serve.generate import generate
from nano_serve.loader import find_model_path, load_config, load_tokenizer, load_weights
from nano_serve.sampler import make_sampler


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="nano-serve: Minimal LLM inference on PyTorch MPS",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Hello, how are you?",
        help="Input prompt text",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="HuggingFace model name or local path",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 = greedy)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling (None = disabled)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Top-p (nucleus) sampling (None = disabled)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="mps",
        choices=["mps", "cpu"],
        help="Device to run on",
    )
    parser.add_argument(
        "--use-fa-kernel",
        action="store_true",
        help="Use PyTorch SDPA kernel instead of manual attention implementation",
    )

    args = parser.parse_args()

    # Check MPS availability
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            print("Warning: MPS not available, falling back to CPU")
            args.device = "cpu"
        else:
            print("✓ MPS backend is available")

    device = torch.device(args.device)

    # Find and load model
    print(f"\nLoading model: {args.model}")
    start_time = time.time()

    model_path = find_model_path(args.model)
    print(f"  Model path: {model_path}")

    # Load config
    config = load_config(model_path)
    print(f"  Config loaded: {config.num_hidden_layers} layers, "
          f"{config.hidden_size} hidden size")

    # Load weights
    weights = load_weights(model_path, config, device)
    print(f"  Weights loaded: {weights.embedding.shape[0]} vocab, "
          f"{len(weights.layers)} layers")

    # Load tokenizer
    tokenizer = load_tokenizer(model_path)
    print(f"  Tokenizer loaded: {tokenizer.__class__.__name__}")

    load_time = time.time() - start_time
    print(f"\n✓ Load completed in {load_time:.2f}s")

    # Create sampler
    sampler = make_sampler(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    print(f"Sampler: temperature={args.temperature}, top_k={args.top_k}, top_p={args.top_p}")

    # Prepare prompt with chat template if available
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "user", "content": args.prompt},
        ]
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            # Fall back to raw prompt if chat template fails
            prompt = args.prompt
    else:
        prompt = args.prompt

    print(f"\nPrompt: {args.prompt}")
    print("=" * 50)

    # Track tokens and timing
    token_count = [0]
    generate_start = time.time()

    def on_token(token_id: int, text: str):
        """Callback for streaming output."""
        token_count[0] += 1
        print(text, end="", flush=True)

    # Generate
    try:
        result = generate(
            prompt=prompt,
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=sampler,
            max_tokens=args.max_tokens,
            on_token=on_token,
            use_fa_kernel=args.use_fa_kernel,
        )
    except KeyboardInterrupt:
        print("\n\n[Interrupted by user]")
        return

    generate_time = time.time() - generate_start

    print("\n" + "=" * 50)
    print(f"\nGeneration stats:")
    print(f"  Tokens generated: {token_count[0]}")
    print(f"  Time: {generate_time:.2f}s")
    if generate_time > 0:
        print(f"  Speed: {token_count[0] / generate_time:.2f} tok/s")


if __name__ == "__main__":
    main()
