"""Weight loading from HuggingFace safetensors."""

import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from nano_serve.model import Qwen3Config, Qwen3Weights, TransformerBlockWeights


def load_config(model_path: str) -> Qwen3Config:
    """Load Qwen3 config from config.json.

    Args:
        model_path: Path to model directory containing config.json.

    Returns:
        Qwen3Config instance.
    """
    config_path = Path(model_path) / "config.json"
    with open(config_path, "r") as f:
        data = json.load(f)

    return Qwen3Config(
        hidden_size=data["hidden_size"],
        num_attention_heads=data["num_attention_heads"],
        num_key_value_heads=data["num_key_value_heads"],
        num_hidden_layers=data["num_hidden_layers"],
        intermediate_size=data["intermediate_size"],
        vocab_size=data["vocab_size"],
        rope_theta=data["rope_theta"],
        rms_norm_eps=data["rms_norm_eps"],
        head_dim=data.get("head_dim", data["hidden_size"] // data["num_attention_heads"]),
        tie_word_embeddings=data.get("tie_word_embeddings", True),
        max_position_embeddings=data.get("max_position_embeddings", 32768),
    )


def find_model_path(model_name: str) -> str:
    """Find or download model path via huggingface_hub.

    Args:
        model_name: HuggingFace model name (e.g., "Qwen/Qwen3-0.6B")
            or local path.

    Returns:
        Path to model directory.
    """
    # If it's a local path, return as-is
    if os.path.isdir(model_name):
        return model_name

    # Otherwise, download from HuggingFace
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id=model_name)
    except ImportError:
        raise ImportError(
            "huggingface_hub is required to download models. "
            "Install with: pip install huggingface_hub"
        )


def load_tokenizer(model_path: str):
    """Load tokenizer from model path.

    Args:
        model_path: Path to model directory.

    Returns:
        Tokenizer instance.
    """
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except ImportError:
        raise ImportError(
            "transformers is required to load tokenizers. Install with: pip install transformers"
        )


def load_weights(model_path: str, config: Qwen3Config, device: torch.device) -> Qwen3Weights:
    """Load Qwen3 weights from safetensors files.

    Args:
        model_path: Path to model directory containing *.safetensors files.
        config: Model configuration.
        device: Target device (e.g., torch.device("mps")).

    Returns:
        Qwen3Weights instance with all tensors on the specified device.
    """
    model_path = Path(model_path)

    # Find all safetensors files
    safetensor_files = sorted(model_path.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No safetensors files found in {model_path}")

    # Load all tensors into a single dict (on CPU first)
    state_dict = {}
    for file in safetensor_files:
        state_dict.update(load_file(file))

    # Build layer weights
    layers = []
    for i in range(config.num_hidden_layers):
        layer_prefix = f"model.layers.{i}."

        # Linear projection weights: HF stores as (out, in), we use same format
        q_proj = state_dict[f"{layer_prefix}self_attn.q_proj.weight"]
        k_proj = state_dict[f"{layer_prefix}self_attn.k_proj.weight"]
        v_proj = state_dict[f"{layer_prefix}self_attn.v_proj.weight"]
        o_proj = state_dict[f"{layer_prefix}self_attn.o_proj.weight"]

        # Norm weights: stored as float32
        q_norm = state_dict[f"{layer_prefix}self_attn.q_norm.weight"]
        k_norm = state_dict[f"{layer_prefix}self_attn.k_norm.weight"]

        # MLP weights
        gate_proj = state_dict[f"{layer_prefix}mlp.gate_proj.weight"]
        up_proj = state_dict[f"{layer_prefix}mlp.up_proj.weight"]
        down_proj = state_dict[f"{layer_prefix}mlp.down_proj.weight"]

        # Layer norms
        input_layernorm = state_dict[f"{layer_prefix}input_layernorm.weight"]
        post_attention_layernorm = state_dict[f"{layer_prefix}post_attention_layernorm.weight"]

        # Move to device with appropriate dtypes
        layer = TransformerBlockWeights(
            q_proj=q_proj.to(device, dtype=torch.bfloat16),
            k_proj=k_proj.to(device, dtype=torch.bfloat16),
            v_proj=v_proj.to(device, dtype=torch.bfloat16),
            o_proj=o_proj.to(device, dtype=torch.bfloat16),
            q_norm=q_norm.to(device, dtype=torch.float32),
            k_norm=k_norm.to(device, dtype=torch.float32),
            gate_proj=gate_proj.to(device, dtype=torch.bfloat16),
            up_proj=up_proj.to(device, dtype=torch.bfloat16),
            down_proj=down_proj.to(device, dtype=torch.bfloat16),
            input_layernorm=input_layernorm.to(device, dtype=torch.float32),
            post_attention_layernorm=post_attention_layernorm.to(device, dtype=torch.float32),
        )
        layers.append(layer)

    # Embedding weight (bfloat16)
    embedding = state_dict["model.embed_tokens.weight"].to(device, dtype=torch.bfloat16)

    # Final norm (float32)
    final_norm = state_dict["model.norm.weight"].to(device, dtype=torch.float32)

    # LM head (if not tied)
    lm_head = None
    if not config.tie_word_embeddings:
        lm_head_weight = state_dict.get("lm_head.weight")
        if lm_head_weight is not None:
            lm_head = lm_head_weight.to(device, dtype=torch.bfloat16)

    return Qwen3Weights(
        embedding=embedding,
        layers=layers,
        final_norm=final_norm,
        lm_head=lm_head,
    )
