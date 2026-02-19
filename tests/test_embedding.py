"""Tests for embedding module."""

import pytest
import torch

from nano_serve.embedding import embed_tokens


class TestEmbedTokens:
    """Tests for embed_tokens function."""

    def test_shape(self):
        """Test output shape is (batch, seq_len, hidden_size)."""
        device = torch.device("cpu")
        token_ids = torch.tensor([[1, 2, 3, 4, 5]], device=device)
        weight = torch.randn(100, 1024, device=device, dtype=torch.bfloat16)

        out = embed_tokens(token_ids, weight)

        assert out.shape == (1, 5, 1024)

    def test_dtype(self):
        """Test output dtype matches weight dtype."""
        device = torch.device("cpu")
        token_ids = torch.tensor([[1, 2, 3]], device=device)
        weight = torch.randn(100, 1024, device=device, dtype=torch.bfloat16)

        out = embed_tokens(token_ids, weight)

        assert out.dtype == weight.dtype

    def test_against_direct_indexing(self):
        """Test embed_tokens matches weight[token_ids] directly."""
        device = torch.device("cpu")
        token_ids = torch.tensor([[0, 50, 99], [1, 2, 3]], device=device)
        weight = torch.randn(100, 1024, device=device, dtype=torch.float32)

        out = embed_tokens(token_ids, weight)
        expected = weight[token_ids]

        assert torch.allclose(out, expected)

    def test_batch_size_greater_than_one(self):
        """Test with batch size > 1."""
        device = torch.device("cpu")
        token_ids = torch.tensor(
            [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            device=device,
        )
        weight = torch.randn(100, 1024, device=device, dtype=torch.bfloat16)

        out = embed_tokens(token_ids, weight)

        assert out.shape == (3, 3, 1024)

    def test_single_token(self):
        """Test with single token (decode step)."""
        device = torch.device("cpu")
        token_ids = torch.tensor([[42]], device=device)
        weight = torch.randn(100, 1024, device=device, dtype=torch.bfloat16)

        out = embed_tokens(token_ids, weight)

        assert out.shape == (1, 1, 1024)

    def test_vocab_boundary(self):
        """Test with boundary token ids."""
        device = torch.device("cpu")
        # First and last tokens
        token_ids = torch.tensor([[0, 999, 1000]], device=device)
        weight = torch.randn(1001, 1024, device=device, dtype=torch.bfloat16)

        out = embed_tokens(token_ids, weight)

        assert out.shape == (1, 3, 1024)

    def test_different_seq_lengths(self):
        """Test with different sequence lengths."""
        device = torch.device("cpu")
        weight = torch.randn(100, 1024, device=device, dtype=torch.bfloat16)

        for seq_len in [1, 10, 100, 1000]:
            token_ids = torch.randint(0, 100, (2, seq_len), device=device)
            out = embed_tokens(token_ids, weight)
            assert out.shape == (2, seq_len, 1024)
