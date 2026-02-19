"""Tests for loader module."""

import json
import os
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from nano_serve.loader import load_config, load_weights, find_model_path
from nano_serve.model import Qwen3Config, Qwen3Weights, TransformerBlockWeights


class TestLoadConfig:
    """Tests for load_config function."""

    def test_load_config(self):
        """Test loading config from JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_data = {
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_hidden_layers": 28,
                "intermediate_size": 3072,
                "vocab_size": 151936,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6,
                "head_dim": 128,
                "tie_word_embeddings": True,
                "max_position_embeddings": 32768,
            }
            config_path = Path(tmpdir) / "config.json"
            with open(config_path, "w") as f:
                json.dump(config_data, f)

            config = load_config(tmpdir)

            assert isinstance(config, Qwen3Config)
            assert config.hidden_size == 1024
            assert config.num_attention_heads == 16
            assert config.num_key_value_heads == 8
            assert config.num_hidden_layers == 28
            assert config.intermediate_size == 3072
            assert config.vocab_size == 151936
            assert config.rope_theta == 1000000.0
            assert config.rms_norm_eps == 1e-6
            assert config.head_dim == 128
            assert config.tie_word_embeddings is True
            assert config.max_position_embeddings == 32768

    def test_load_config_default_values(self):
        """Test loading config with default values for optional fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_data = {
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_hidden_layers": 28,
                "intermediate_size": 3072,
                "vocab_size": 151936,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6,
                # head_dim, tie_word_embeddings, max_position_embeddings omitted
            }
            config_path = Path(tmpdir) / "config.json"
            with open(config_path, "w") as f:
                json.dump(config_data, f)

            config = load_config(tmpdir)

            assert config.head_dim == 64  # 1024 // 16
            assert config.tie_word_embeddings is True  # default
            assert config.max_position_embeddings == 32768  # default

    def test_load_config_missing_file(self):
        """Test error when config.json is missing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError):
                load_config(tmpdir)


class TestFindModelPath:
    """Tests for find_model_path function."""

    def test_local_path(self):
        """Test returning local path if it exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = find_model_path(tmpdir)
            assert result == tmpdir


class TestLoadWeights:
    """Tests for load_weights function."""

    def _create_test_config(self) -> Qwen3Config:
        """Create a small test config for unit testing.

        Returns:
            Qwen3Config with reduced dimensions for fast testing.
        """
        return Qwen3Config(
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            intermediate_size=256,
            vocab_size=1000,
            rope_theta=1000000.0,
            rms_norm_eps=1e-6,
            head_dim=32,
            tie_word_embeddings=True,
            max_position_embeddings=2048,
        )

    def _create_test_safetensors(self, model_path: str, config: Qwen3Config) -> None:
        """Create test safetensors files with dummy weights.

        Args:
            model_path: Path to model directory.
            config: Model configuration.
        """
        state_dict = {}

        # Embedding
        state_dict["model.embed_tokens.weight"] = torch.randn(
            config.vocab_size, config.hidden_size, dtype=torch.bfloat16
        )

        for i in range(config.num_hidden_layers):
            # Attention weights
            state_dict[f"model.layers.{i}.self_attn.q_proj.weight"] = torch.randn(
                config.num_attention_heads * config.head_dim,
                config.hidden_size,
                dtype=torch.bfloat16,
            )
            state_dict[f"model.layers.{i}.self_attn.k_proj.weight"] = torch.randn(
                config.num_key_value_heads * config.head_dim,
                config.hidden_size,
                dtype=torch.bfloat16,
            )
            state_dict[f"model.layers.{i}.self_attn.v_proj.weight"] = torch.randn(
                config.num_key_value_heads * config.head_dim,
                config.hidden_size,
                dtype=torch.bfloat16,
            )
            state_dict[f"model.layers.{i}.self_attn.o_proj.weight"] = torch.randn(
                config.hidden_size,
                config.num_attention_heads * config.head_dim,
                dtype=torch.bfloat16,
            )

            # Q/K norms (float32)
            state_dict[f"model.layers.{i}.self_attn.q_norm.weight"] = torch.randn(
                config.head_dim, dtype=torch.float32
            )
            state_dict[f"model.layers.{i}.self_attn.k_norm.weight"] = torch.randn(
                config.head_dim, dtype=torch.float32
            )

            # MLP weights
            state_dict[f"model.layers.{i}.mlp.gate_proj.weight"] = torch.randn(
                config.intermediate_size, config.hidden_size, dtype=torch.bfloat16
            )
            state_dict[f"model.layers.{i}.mlp.up_proj.weight"] = torch.randn(
                config.intermediate_size, config.hidden_size, dtype=torch.bfloat16
            )
            state_dict[f"model.layers.{i}.mlp.down_proj.weight"] = torch.randn(
                config.hidden_size, config.intermediate_size, dtype=torch.bfloat16
            )

            # Layer norms (float32)
            state_dict[f"model.layers.{i}.input_layernorm.weight"] = torch.randn(
                config.hidden_size, dtype=torch.float32
            )
            state_dict[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.randn(
                config.hidden_size, dtype=torch.float32
            )

        # Final norm (float32)
        state_dict["model.norm.weight"] = torch.randn(config.hidden_size, dtype=torch.float32)

        save_file(state_dict, Path(model_path) / "model.safetensors")

    def test_load_weights_shape(self):
        """Test loaded weights have correct shapes."""
        device = torch.device("cpu")
        config = self._create_test_config()

        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_test_safetensors(tmpdir, config)

            weights = load_weights(tmpdir, config, device)

            assert isinstance(weights, Qwen3Weights)
            assert weights.embedding.shape == (config.vocab_size, config.hidden_size)
            assert len(weights.layers) == config.num_hidden_layers

            for i, layer in enumerate(weights.layers):
                assert isinstance(layer, TransformerBlockWeights)
                assert layer.q_proj.shape == (
                    config.num_attention_heads * config.head_dim,
                    config.hidden_size,
                )
                assert layer.k_proj.shape == (
                    config.num_key_value_heads * config.head_dim,
                    config.hidden_size,
                )
                assert layer.v_proj.shape == (
                    config.num_key_value_heads * config.head_dim,
                    config.hidden_size,
                )
                assert layer.o_proj.shape == (
                    config.hidden_size,
                    config.num_attention_heads * config.head_dim,
                )
                assert layer.q_norm.shape == (config.head_dim,)
                assert layer.k_norm.shape == (config.head_dim,)
                assert layer.gate_proj.shape == (
                    config.intermediate_size,
                    config.hidden_size,
                )
                assert layer.up_proj.shape == (
                    config.intermediate_size,
                    config.hidden_size,
                )
                assert layer.down_proj.shape == (
                    config.hidden_size,
                    config.intermediate_size,
                )
                assert layer.input_layernorm.shape == (config.hidden_size,)
                assert layer.post_attention_layernorm.shape == (config.hidden_size,)

            assert weights.final_norm.shape == (config.hidden_size,)
            assert weights.lm_head is None  # tied embeddings

    def test_load_weights_dtype(self):
        """Test loaded weights have correct dtypes."""
        device = torch.device("cpu")
        config = self._create_test_config()

        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_test_safetensors(tmpdir, config)

            weights = load_weights(tmpdir, config, device)

            # Linear weights should be bfloat16
            assert weights.embedding.dtype == torch.bfloat16
            for layer in weights.layers:
                assert layer.q_proj.dtype == torch.bfloat16
                assert layer.k_proj.dtype == torch.bfloat16
                assert layer.v_proj.dtype == torch.bfloat16
                assert layer.o_proj.dtype == torch.bfloat16
                assert layer.gate_proj.dtype == torch.bfloat16
                assert layer.up_proj.dtype == torch.bfloat16
                assert layer.down_proj.dtype == torch.bfloat16

                # Norm weights should be float32
                assert layer.q_norm.dtype == torch.float32
                assert layer.k_norm.dtype == torch.float32
                assert layer.input_layernorm.dtype == torch.float32
                assert layer.post_attention_layernorm.dtype == torch.float32

            assert weights.final_norm.dtype == torch.float32

    def test_load_weights_device(self):
        """Test loaded weights are on correct device."""
        device = torch.device("cpu")
        config = self._create_test_config()

        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_test_safetensors(tmpdir, config)

            weights = load_weights(tmpdir, config, device)

            assert weights.embedding.device == device
            for layer in weights.layers:
                assert layer.q_proj.device == device

    def test_load_weights_lm_head_not_tied(self):
        """Test loading with separate lm_head (not tied embeddings)."""
        device = torch.device("cpu")
        config = self._create_test_config()
        config.tie_word_embeddings = False

        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_test_safetensors(tmpdir, config)

            # Add lm_head weight
            state_dict = {}
            state_dict["lm_head.weight"] = torch.randn(
                config.vocab_size, config.hidden_size, dtype=torch.bfloat16
            )
            # Append to existing file by loading and re-saving
            existing = {}
            existing_path = Path(tmpdir) / "model.safetensors"
            from safetensors.torch import load_file

            existing = load_file(existing_path)
            existing["lm_head.weight"] = state_dict["lm_head.weight"]
            save_file(existing, existing_path)

            weights = load_weights(tmpdir, config, device)

            assert weights.lm_head is not None
            assert weights.lm_head.shape == (config.vocab_size, config.hidden_size)
            assert weights.lm_head.dtype == torch.bfloat16

    def test_load_weights_missing_file(self):
        """Test error when safetensors file is missing."""
        device = torch.device("cpu")
        config = self._create_test_config()

        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError):
                load_weights(tmpdir, config, device)
