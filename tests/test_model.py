"""Tests for model module."""

import pytest
import torch

from nano_serve.model import (
    Qwen3Config,
    Qwen3Weights,
    TransformerBlockWeights,
    forward,
    transformer_block,
)
from nano_serve.rope import RoPE
from nano_serve.kv_cache import KVCache


class TestQwen3Config:
    """Tests for Qwen3Config dataclass."""

    def test_creation(self):
        """Test config can be created."""
        config = Qwen3Config(
            hidden_size=1024,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_hidden_layers=28,
            intermediate_size=3072,
            vocab_size=151936,
            rope_theta=1000000.0,
            rms_norm_eps=1e-6,
            head_dim=128,
            tie_word_embeddings=True,
            max_position_embeddings=32768,
        )
        assert config.hidden_size == 1024
        assert config.num_hidden_layers == 28


class TestTransformerBlockWeights:
    """Tests for TransformerBlockWeights dataclass."""

    def test_creation(self):
        """Test weights can be created."""
        device = torch.device("cpu")
        w = TransformerBlockWeights(
            q_proj=torch.randn(2048, 1024, device=device, dtype=torch.bfloat16),
            k_proj=torch.randn(1024, 1024, device=device, dtype=torch.bfloat16),
            v_proj=torch.randn(1024, 1024, device=device, dtype=torch.bfloat16),
            o_proj=torch.randn(1024, 2048, device=device, dtype=torch.bfloat16),
            q_norm=torch.randn(128, device=device, dtype=torch.float32),
            k_norm=torch.randn(128, device=device, dtype=torch.float32),
            gate_proj=torch.randn(3072, 1024, device=device, dtype=torch.bfloat16),
            up_proj=torch.randn(3072, 1024, device=device, dtype=torch.bfloat16),
            down_proj=torch.randn(1024, 3072, device=device, dtype=torch.bfloat16),
            input_layernorm=torch.randn(1024, device=device, dtype=torch.float32),
            post_attention_layernorm=torch.randn(1024, device=device, dtype=torch.float32),
        )
        assert w.q_proj.shape == (2048, 1024)


class TestTransformerBlock:
    """Tests for transformer_block function."""

    def test_shape(self):
        """Test output shape matches input."""
        device = torch.device("cpu")
        batch, seq_len = 2, 10
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 128
        intermediate_size = 3072

        x = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
        weights = TransformerBlockWeights(
            q_proj=torch.randn(
                num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            k_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            v_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            o_proj=torch.randn(
                hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
            ),
            q_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            k_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            gate_proj=torch.randn(
                intermediate_size, hidden_size, device=device, dtype=torch.bfloat16
            ),
            up_proj=torch.randn(
                intermediate_size, hidden_size, device=device, dtype=torch.bfloat16
            ),
            down_proj=torch.randn(
                hidden_size, intermediate_size, device=device, dtype=torch.bfloat16
            ),
            input_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
            post_attention_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
        )
        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=1000000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        out = transformer_block(
            x,
            weights,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=1e-6,
        )

        assert out.shape == (batch, seq_len, hidden_size)

    def test_dtype_preserved(self):
        """Test output dtype matches input."""
        device = torch.device("cpu")
        batch, seq_len = 2, 5
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 128
        intermediate_size = 3072

        x = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
        weights = TransformerBlockWeights(
            q_proj=torch.randn(
                num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            k_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            v_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            o_proj=torch.randn(
                hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
            ),
            q_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            k_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            gate_proj=torch.randn(
                intermediate_size, hidden_size, device=device, dtype=torch.bfloat16
            ),
            up_proj=torch.randn(
                intermediate_size, hidden_size, device=device, dtype=torch.bfloat16
            ),
            down_proj=torch.randn(
                hidden_size, intermediate_size, device=device, dtype=torch.bfloat16
            ),
            input_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
            post_attention_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
        )
        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=1000000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        out = transformer_block(
            x,
            weights,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=1e-6,
        )

        assert out.dtype == torch.bfloat16

    def test_values_change(self):
        """Test that block actually transforms values."""
        device = torch.device("cpu")
        batch, seq_len = 2, 5
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 128
        intermediate_size = 3072

        x = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.float32)
        weights = TransformerBlockWeights(
            q_proj=torch.randn(
                num_heads * head_dim, hidden_size, device=device, dtype=torch.float32
            ),
            k_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.float32
            ),
            v_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.float32
            ),
            o_proj=torch.randn(
                hidden_size, num_heads * head_dim, device=device, dtype=torch.float32
            ),
            q_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            k_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            gate_proj=torch.randn(
                intermediate_size, hidden_size, device=device, dtype=torch.float32
            ),
            up_proj=torch.randn(intermediate_size, hidden_size, device=device, dtype=torch.float32),
            down_proj=torch.randn(
                hidden_size, intermediate_size, device=device, dtype=torch.float32
            ),
            input_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
            post_attention_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
        )
        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=1000000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.float32,
            device=device,
        )

        out = transformer_block(
            x,
            weights,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=1e-6,
        )

        # Output should be different from input
        assert not torch.allclose(out, x, atol=1e-4)

    def test_single_token(self):
        """Test with single token (decode step)."""
        device = torch.device("cpu")
        batch = 1
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 128
        intermediate_size = 3072

        x = torch.randn(batch, 1, hidden_size, device=device, dtype=torch.bfloat16)
        weights = TransformerBlockWeights(
            q_proj=torch.randn(
                num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            k_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            v_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            o_proj=torch.randn(
                hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
            ),
            q_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            k_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            gate_proj=torch.randn(
                intermediate_size, hidden_size, device=device, dtype=torch.bfloat16
            ),
            up_proj=torch.randn(
                intermediate_size, hidden_size, device=device, dtype=torch.bfloat16
            ),
            down_proj=torch.randn(
                hidden_size, intermediate_size, device=device, dtype=torch.bfloat16
            ),
            input_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
            post_attention_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
        )
        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=1000000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        out = transformer_block(
            x,
            weights,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=1e-6,
        )

        assert out.shape == (batch, 1, hidden_size)

    def test_prefill_and_decode(self):
        """Test prefill followed by decode with KV cache."""
        device = torch.device("cpu")
        batch = 1
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 128
        intermediate_size = 3072

        weights = TransformerBlockWeights(
            q_proj=torch.randn(
                num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            k_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            v_proj=torch.randn(
                num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
            ),
            o_proj=torch.randn(
                hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
            ),
            q_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            k_norm=torch.randn(head_dim, device=device, dtype=torch.float32),
            gate_proj=torch.randn(
                intermediate_size, hidden_size, device=device, dtype=torch.bfloat16
            ),
            up_proj=torch.randn(
                intermediate_size, hidden_size, device=device, dtype=torch.bfloat16
            ),
            down_proj=torch.randn(
                hidden_size, intermediate_size, device=device, dtype=torch.bfloat16
            ),
            input_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
            post_attention_layernorm=torch.randn(hidden_size, device=device, dtype=torch.float32),
        )
        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=1000000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        # Prefill: 5 tokens
        x_prefill = torch.randn(batch, 5, hidden_size, device=device, dtype=torch.bfloat16)
        out_prefill = transformer_block(
            x_prefill,
            weights,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=1e-6,
        )
        assert out_prefill.shape == (batch, 5, hidden_size)
        assert kv_cache.seq_len == 5

        # Decode: 1 token at a time
        for i in range(3):
            x_decode = torch.randn(batch, 1, hidden_size, device=device, dtype=torch.bfloat16)
            out_decode = transformer_block(
                x_decode,
                weights,
                rope,
                kv_cache,
                offset=5 + i,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rms_norm_eps=1e-6,
            )
            assert out_decode.shape == (batch, 1, hidden_size)
            assert kv_cache.seq_len == 5 + i + 1


class TestForward:
    """Tests for forward function."""

    def _create_test_weights(self, config: Qwen3Config, device: torch.device) -> Qwen3Weights:
        """Create test weights for model testing.

        Args:
            config: Model configuration.
            device: Target device for tensors.

        Returns:
            Qwen3Weights with initialized tensors.
        """
        layers = []
        for _ in range(config.num_hidden_layers):
            layer = TransformerBlockWeights(
                q_proj=torch.randn(
                    config.num_attention_heads * config.head_dim,
                    config.hidden_size,
                    device=device,
                    dtype=torch.bfloat16,
                ),
                k_proj=torch.randn(
                    config.num_key_value_heads * config.head_dim,
                    config.hidden_size,
                    device=device,
                    dtype=torch.bfloat16,
                ),
                v_proj=torch.randn(
                    config.num_key_value_heads * config.head_dim,
                    config.hidden_size,
                    device=device,
                    dtype=torch.bfloat16,
                ),
                o_proj=torch.randn(
                    config.hidden_size,
                    config.num_attention_heads * config.head_dim,
                    device=device,
                    dtype=torch.bfloat16,
                ),
                q_norm=torch.randn(config.head_dim, device=device, dtype=torch.float32),
                k_norm=torch.randn(config.head_dim, device=device, dtype=torch.float32),
                gate_proj=torch.randn(
                    config.intermediate_size,
                    config.hidden_size,
                    device=device,
                    dtype=torch.bfloat16,
                ),
                up_proj=torch.randn(
                    config.intermediate_size,
                    config.hidden_size,
                    device=device,
                    dtype=torch.bfloat16,
                ),
                down_proj=torch.randn(
                    config.hidden_size,
                    config.intermediate_size,
                    device=device,
                    dtype=torch.bfloat16,
                ),
                input_layernorm=torch.randn(config.hidden_size, device=device, dtype=torch.float32),
                post_attention_layernorm=torch.randn(
                    config.hidden_size, device=device, dtype=torch.float32
                ),
            )
            layers.append(layer)

        return Qwen3Weights(
            embedding=torch.randn(
                config.vocab_size, config.hidden_size, device=device, dtype=torch.bfloat16
            ),
            layers=layers,
            final_norm=torch.randn(config.hidden_size, device=device, dtype=torch.float32),
            lm_head=None,  # Tied embeddings
        )

    def _create_kv_caches(
        self, config: Qwen3Config, batch: int, device: torch.device
    ) -> list[KVCache]:
        """Create KV caches for model testing.

        Args:
            config: Model configuration.
            batch: Batch size.
            device: Target device for tensors.

        Returns:
            List of KVCache instances (one per layer).
        """
        return [
            KVCache(
                batch_size=batch,
                num_kv_heads=config.num_key_value_heads,
                max_seq_len=2048,
                head_dim=config.head_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            for _ in range(config.num_hidden_layers)
        ]

    def test_shape(self):
        """Test output shape (batch, seq_len, vocab_size)."""
        device = torch.device("cpu")
        batch, seq_len = 2, 10

        config = Qwen3Config(
            hidden_size=1024,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_hidden_layers=4,  # Use fewer layers for testing
            intermediate_size=3072,
            vocab_size=151936,
            rope_theta=1000000.0,
            rms_norm_eps=1e-6,
            head_dim=128,
            tie_word_embeddings=True,
            max_position_embeddings=32768,
        )

        token_ids = torch.randint(0, config.vocab_size, (batch, seq_len), device=device)
        weights = self._create_test_weights(config, device)
        kv_caches = self._create_kv_caches(config, batch, device)
        rope = RoPE(
            head_dim=config.head_dim, max_seq_len=2048, theta=config.rope_theta, device=device
        )

        logits = forward(token_ids, weights, config, kv_caches, offset=0, rope=rope)

        assert logits.shape == (batch, seq_len, config.vocab_size)

    def test_dtype_preserved(self):
        """Test output dtype is bfloat16."""
        device = torch.device("cpu")
        batch, seq_len = 2, 5

        config = Qwen3Config(
            hidden_size=1024,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_hidden_layers=2,
            intermediate_size=3072,
            vocab_size=151936,
            rope_theta=1000000.0,
            rms_norm_eps=1e-6,
            head_dim=128,
            tie_word_embeddings=True,
            max_position_embeddings=32768,
        )

        token_ids = torch.randint(0, config.vocab_size, (batch, seq_len), device=device)
        weights = self._create_test_weights(config, device)
        kv_caches = self._create_kv_caches(config, batch, device)
        rope = RoPE(
            head_dim=config.head_dim, max_seq_len=2048, theta=config.rope_theta, device=device
        )

        logits = forward(token_ids, weights, config, kv_caches, offset=0, rope=rope)

        assert logits.dtype == torch.bfloat16

    def test_lm_head_not_none(self):
        """Test with separate lm_head (not tied)."""
        device = torch.device("cpu")
        batch, seq_len = 2, 5

        config = Qwen3Config(
            hidden_size=1024,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_hidden_layers=2,
            intermediate_size=3072,
            vocab_size=1000,  # Smaller for test
            rope_theta=1000000.0,
            rms_norm_eps=1e-6,
            head_dim=128,
            tie_word_embeddings=False,
            max_position_embeddings=32768,
        )

        token_ids = torch.randint(0, config.vocab_size, (batch, seq_len), device=device)
        weights = self._create_test_weights(config, device)
        # Add separate lm_head
        weights.lm_head = torch.randn(
            config.vocab_size, config.hidden_size, device=device, dtype=torch.bfloat16
        )
        kv_caches = self._create_kv_caches(config, batch, device)
        rope = RoPE(
            head_dim=config.head_dim, max_seq_len=2048, theta=config.rope_theta, device=device
        )

        logits = forward(token_ids, weights, config, kv_caches, offset=0, rope=rope)

        assert logits.shape == (batch, seq_len, config.vocab_size)
        assert logits.dtype == torch.bfloat16

    def test_prefill_and_decode(self):
        """Test prefill and decode phases."""
        device = torch.device("cpu")
        batch = 1

        config = Qwen3Config(
            hidden_size=1024,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_hidden_layers=2,
            intermediate_size=3072,
            vocab_size=1000,
            rope_theta=1000000.0,
            rms_norm_eps=1e-6,
            head_dim=128,
            tie_word_embeddings=True,
            max_position_embeddings=32768,
        )

        weights = self._create_test_weights(config, device)
        kv_caches = self._create_kv_caches(config, batch, device)
        rope = RoPE(
            head_dim=config.head_dim, max_seq_len=2048, theta=config.rope_theta, device=device
        )

        # Prefill: 5 tokens
        token_ids = torch.randint(0, config.vocab_size, (batch, 5), device=device)
        logits = forward(token_ids, weights, config, kv_caches, offset=0, rope=rope)
        assert logits.shape == (batch, 5, config.vocab_size)
        assert kv_caches[0].seq_len == 5

        # Decode: 3 tokens one at a time
        for i in range(3):
            token_ids = torch.randint(0, config.vocab_size, (batch, 1), device=device)
            logits = forward(token_ids, weights, config, kv_caches, offset=5 + i, rope=rope)
            assert logits.shape == (batch, 1, config.vocab_size)
            assert kv_caches[0].seq_len == 5 + i + 1

    def test_values_not_nan(self):
        """Test output doesn't contain NaN."""
        device = torch.device("cpu")
        batch, seq_len = 2, 5

        config = Qwen3Config(
            hidden_size=1024,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_hidden_layers=2,
            intermediate_size=3072,
            vocab_size=1000,
            rope_theta=1000000.0,
            rms_norm_eps=1e-6,
            head_dim=128,
            tie_word_embeddings=True,
            max_position_embeddings=32768,
        )

        token_ids = torch.randint(0, config.vocab_size, (batch, seq_len), device=device)
        # Use scaled weights to prevent overflow in multi-layer forward
        torch.manual_seed(42)
        weights = self._create_test_weights(config, device)
        # Scale down projection weights to prevent numerical overflow
        for layer in weights.layers:
            layer.q_proj *= 0.01
            layer.k_proj *= 0.01
            layer.v_proj *= 0.01
            layer.o_proj *= 0.01
            layer.gate_proj *= 0.01
            layer.up_proj *= 0.01
            layer.down_proj *= 0.01
        weights.embedding *= 0.01

        kv_caches = self._create_kv_caches(config, batch, device)
        rope = RoPE(
            head_dim=config.head_dim, max_seq_len=2048, theta=config.rope_theta, device=device
        )

        logits = forward(token_ids, weights, config, kv_caches, offset=0, rope=rope)

        assert not torch.isnan(logits).any()
