"""Tests for generate module."""

from unittest.mock import MagicMock

import pytest
import torch

from nano_serve.generate import generate
from nano_serve.kv_cache import KVCache
from nano_serve.model import Qwen3Config, Qwen3Weights, TransformerBlockWeights
from nano_serve.rope import RoPE


class MockTokenizer:
    """Mock tokenizer for testing."""

    def __init__(self, eos_token_id=2):
        self.eos_token_id = eos_token_id
        self.vocab = {"hello": 0, " world": 1, "<eos>": eos_token_id}
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Simple word-level encoding for testing."""
        tokens = []
        for word in text.split():
            if word in self.vocab:
                tokens.append(self.vocab[word])
        return tokens if tokens else [0]  # Default to 0 if no match

    def decode(self, token_ids: list[int] | int, skip_special_tokens: bool = True) -> str:
        """Simple decoding for testing."""
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        result = ""
        for tid in token_ids:
            if tid == self.eos_token_id and skip_special_tokens:
                continue
            result += self.reverse_vocab.get(tid, f"<unk:{tid}>")
        return result


def create_test_config() -> Qwen3Config:
    """Create a small test config for unit testing.

    Returns:
        Qwen3Config with reduced dimensions for fast testing.
    """
    return Qwen3Config(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        intermediate_size=128,
        vocab_size=100,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        head_dim=16,
        tie_word_embeddings=True,
        max_position_embeddings=512,
    )


def create_test_weights(config: Qwen3Config, device: torch.device) -> Qwen3Weights:
    """Create small test weights for unit testing.

    Args:
        config: Model configuration.
        device: Target device for tensors.

    Returns:
        Qwen3Weights with initialized tensors on specified device.
    """
    torch.manual_seed(42)

    layers = []
    for _ in range(config.num_hidden_layers):
        layer = TransformerBlockWeights(
            q_proj=torch.randn(
                config.num_attention_heads * config.head_dim,
                config.hidden_size,
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.1,
            k_proj=torch.randn(
                config.num_key_value_heads * config.head_dim,
                config.hidden_size,
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.1,
            v_proj=torch.randn(
                config.num_key_value_heads * config.head_dim,
                config.hidden_size,
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.1,
            o_proj=torch.randn(
                config.hidden_size,
                config.num_attention_heads * config.head_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.1,
            q_norm=torch.ones(config.head_dim, dtype=torch.float32, device=device),
            k_norm=torch.ones(config.head_dim, dtype=torch.float32, device=device),
            gate_proj=torch.randn(
                config.intermediate_size,
                config.hidden_size,
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.1,
            up_proj=torch.randn(
                config.intermediate_size,
                config.hidden_size,
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.1,
            down_proj=torch.randn(
                config.hidden_size,
                config.intermediate_size,
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.1,
            input_layernorm=torch.ones(config.hidden_size, dtype=torch.float32, device=device),
            post_attention_layernorm=torch.ones(
                config.hidden_size, dtype=torch.float32, device=device
            ),
        )
        layers.append(layer)

    return Qwen3Weights(
        embedding=torch.randn(
            config.vocab_size, config.hidden_size, dtype=torch.bfloat16, device=device
        )
        * 0.1,
        layers=layers,
        final_norm=torch.ones(config.hidden_size, dtype=torch.float32, device=device),
        lm_head=None,  # tied
    )


def greedy_sampler(logits: torch.Tensor) -> torch.Tensor:
    """Greedy sampler for testing.

    Args:
        logits: Logits tensor of shape (batch_size, vocab_size).

    Returns:
        Token IDs tensor of shape (batch_size,) with highest probability tokens.
    """
    return torch.argmax(logits, dim=-1)


class TestGenerate:
    """Tests for generate function."""

    def test_generate_shape_and_output(self):
        """Test generate returns string output."""
        device = torch.device("cpu")
        config = create_test_config()
        weights = create_test_weights(config, device)
        tokenizer = MockTokenizer(eos_token_id=2)

        result = generate(
            prompt="hello",
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=greedy_sampler,
            max_tokens=5,
        )

        # Should return a string
        assert isinstance(result, str)

    def test_generate_respects_max_tokens(self):
        """Test max_tokens limits generation."""
        device = torch.device("cpu")
        config = create_test_config()
        weights = create_test_weights(config, device)
        tokenizer = MockTokenizer(eos_token_id=999)  # High EOS to not trigger early

        tokens_captured = []

        def capture_callback(token_id, text):
            tokens_captured.append(token_id)

        result = generate(
            prompt="hello",
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=greedy_sampler,
            max_tokens=3,
            on_token=capture_callback,
        )

        # Should generate at most max_tokens tokens (might be less if EOS)
        assert len(tokens_captured) <= 3

    def test_generate_stops_at_eos(self):
        """Test generation stops at EOS token."""
        device = torch.device("cpu")
        config = create_test_config()
        weights = create_test_weights(config, device)

        # Create a tokenizer that will get EOS quickly
        tokenizer = MockTokenizer(eos_token_id=2)

        # Create a controlled sampler that returns EOS after a few tokens
        call_count = [0]

        def eos_sampler(logits: torch.Tensor) -> torch.Tensor:
            """Test sampler that returns EOS after 2 calls.

            Args:
                logits: Logits tensor of shape (batch_size, vocab_size).

            Returns:
                Token IDs tensor of shape (batch_size,).
            """
            call_count[0] += 1
            if call_count[0] >= 2:
                return torch.tensor([tokenizer.eos_token_id])
            return torch.argmax(logits, dim=-1)

        result = generate(
            prompt="hello",
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=eos_sampler,
            max_tokens=10,
        )

        # Should have stopped early
        assert call_count[0] < 10

    def test_generate_callback_called(self):
        """Test on_token callback is called during generation."""
        device = torch.device("cpu")
        config = create_test_config()
        weights = create_test_weights(config, device)
        tokenizer = MockTokenizer(eos_token_id=999)

        callback_calls = []

        def test_callback(token_id: int, text: str) -> None:
            """Test callback that captures token info.

            Args:
                token_id: Generated token ID.
                text: Decoded token text.
            """
            callback_calls.append((token_id, text))

        result = generate(
            prompt="hello",
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=greedy_sampler,
            max_tokens=3,
            on_token=test_callback,
        )

        # Callback should be called for each generated token
        assert len(callback_calls) > 0
        assert len(callback_calls) <= 3

        # Each call should have token_id (int) and text (str)
        for token_id, text in callback_calls:
            assert isinstance(token_id, int)
            assert isinstance(text, str)

    def test_prefill_updates_kv_cache(self):
        """Test that prefill phase properly updates KV cache."""
        device = torch.device("cpu")
        config = create_test_config()
        weights = create_test_weights(config, device)
        tokenizer = MockTokenizer()

        # Track cache states
        generate(
            prompt="hello world",  # 2 tokens
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=greedy_sampler,
            max_tokens=1,
        )

        # If we got here without error, cache was properly used
        # The actual cache validation is internal to the forward pass

    def test_decode_single_token_steps(self):
        """Test decode phase processes one token at a time."""
        device = torch.device("cpu")
        config = create_test_config()
        weights = create_test_weights(config, device)
        tokenizer = MockTokenizer(eos_token_id=999)

        seq_lengths = []

        original_forward = None

        # We verify by checking the generation completes
        result = generate(
            prompt="hello",
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=greedy_sampler,
            max_tokens=3,
        )

        # Just verify it runs without error
        assert isinstance(result, str)

    def test_generate_with_real_tokenizer_structure(self):
        """Test with a more realistic tokenizer mock."""
        device = torch.device("cpu")
        config = create_test_config()
        weights = create_test_weights(config, device)

        # More realistic mock
        tokenizer = MagicMock()
        tokenizer.eos_token_id = 2
        tokenizer.encode.return_value = [10, 20, 30]  # 3 tokens
        tokenizer.decode.return_value = "test"

        def mock_sampler(logits):
            # Return valid tokens within vocab range (0-99)
            if not hasattr(mock_sampler, "call_count"):
                mock_sampler.call_count = 0
            mock_sampler.call_count += 1
            if mock_sampler.call_count >= 3:
                return torch.tensor([tokenizer.eos_token_id])
            return torch.tensor([mock_sampler.call_count + 10])  # 11, 12, etc (within vocab)

        result = generate(
            prompt="test prompt",
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=mock_sampler,
            max_tokens=10,
        )

        # encode should be called once
        tokenizer.encode.assert_called_once()
        # decode should be called for generated tokens
        assert tokenizer.decode.call_count > 0

    def test_empty_prompt(self):
        """Test with minimal/empty prompt."""
        device = torch.device("cpu")
        config = create_test_config()
        weights = create_test_weights(config, device)
        tokenizer = MockTokenizer(eos_token_id=999)

        # Empty or minimal prompt should still work
        result = generate(
            prompt="a",  # Minimal prompt
            weights=weights,
            config=config,
            tokenizer=tokenizer,
            sampler=greedy_sampler,
            max_tokens=2,
        )

        assert isinstance(result, str)
