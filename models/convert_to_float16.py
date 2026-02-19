"""Convert Qwen3 bfloat16 weights to float16 for MPS."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def convert_weights(input_path: str, output_path: str):
    """Convert bfloat16 safetensors to float16.

    Args:
        input_path: Path to input model directory with bfloat16 weights.
        output_path: Path to output model directory for float16 weights.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Copy non-tensor files
    for file in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "generation_config.json",
        "LICENSE",
        "README.md",
        ".gitattributes",
    ]:
        src = input_path / file
        if src.exists():
            import shutil

            shutil.copy(src, output_path / file)

    # Update config to reflect float16 dtype
    config_path = output_path / "config.json"
    with open(config_path, "r") as f:
        config = json.load(f)
    config["torch_dtype"] = "float16"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # Convert safetensors
    safetensor_files = sorted(input_path.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No safetensors files found in {input_path}")

    for file in safetensor_files:
        print(f"Converting {file.name}...")
        state_dict = load_file(file)

        # Convert to float16 (norm weights stay as float32 for numerical stability)
        converted = {}
        for name, tensor in state_dict.items():
            if "norm" in name:
                # Keep norm weights as float32
                converted[name] = tensor.to(torch.float32)
            else:
                # Convert everything else to float16
                converted[name] = tensor.to(torch.float16)

        output_file = output_path / file.name
        save_file(converted, output_file)
        print(f"  Saved {output_file}")

    print(f"\nConversion complete. Float16 model saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert bfloat16 weights to float16")
    parser.add_argument(
        "--input", "-i", default="models/Qwen3-0.6B", help="Input model path (bfloat16)"
    )
    parser.add_argument(
        "--output", "-o", default="models/Qwen3-0.6B-fp16", help="Output model path (float16)"
    )
    args = parser.parse_args()

    convert_weights(args.input, args.output)


if __name__ == "__main__":
    main()
