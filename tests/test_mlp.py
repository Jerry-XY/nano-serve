"""Tests for MLP module."""

import pytest
import torch

from nano_serve.mlp import mlp


class TestMLP:
    """Tests for mlp function."""

    def test_shape(self):
        """Test output shape matches input."""
        device = torch.device("cpu")
        batch, seq_len, hidden_size = 2, 10, 1024
        intermediate_size = 3072

        x = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
        gate_proj = torch.randn(intermediate_size, hidden_size, device=device, dtype=torch.bfloat16)
        up_proj = torch.randn(intermediate_size, hidden_size, device=device, dtype=torch.bfloat16)
        down_proj = torch.randn(hidden_size, intermediate_size, device=device, dtype=torch.bfloat16)

        out = mlp(x, gate_proj, up_proj, down_proj)

        assert out.shape == (batch, seq_len, hidden_size)

    def test_dtype_preserved(self):
        """Test output dtype matches input."""
        device = torch.device("cpu")
        x = torch.randn(2, 5, 1024, device=device, dtype=torch.bfloat16)
        gate_proj = torch.randn(3072, 1024, device=device, dtype=torch.bfloat16)
        up_proj = torch.randn(3072, 1024, device=device, dtype=torch.bfloat16)
        down_proj = torch.randn(1024, 3072, device=device, dtype=torch.bfloat16)

        out = mlp(x, gate_proj, up_proj, down_proj)

        assert out.dtype == torch.bfloat16

    def test_single_token(self):
        """Test with single token (decode step)."""
        device = torch.device("cpu")
        x = torch.randn(1, 1, 1024, device=device, dtype=torch.bfloat16)
        gate_proj = torch.randn(3072, 1024, device=device, dtype=torch.bfloat16)
        up_proj = torch.randn(3072, 1024, device=device, dtype=torch.bfloat16)
        down_proj = torch.randn(1024, 3072, device=device, dtype=torch.bfloat16)

        out = mlp(x, gate_proj, up_proj, down_proj)

        assert out.shape == (1, 1, 1024)

    def test_batch_size_variations(self):
        """Test with different batch sizes."""
        device = torch.device("cpu")
        for batch in [1, 2, 4, 8]:
            x = torch.randn(batch, 5, 1024, device=device, dtype=torch.bfloat16)
            gate_proj = torch.randn(3072, 1024, device=device, dtype=torch.bfloat16)
            up_proj = torch.randn(3072, 1024, device=device, dtype=torch.bfloat16)
            down_proj = torch.randn(1024, 3072, device=device, dtype=torch.bfloat16)

            out = mlp(x, gate_proj, up_proj, down_proj)

            assert out.shape == (batch, 5, 1024)

    def test_seq_len_variations(self):
        """Test with different sequence lengths."""
        device = torch.device("cpu")
        for seq_len in [1, 10, 100, 1000]:
            x = torch.randn(2, seq_len, 1024, device=device, dtype=torch.bfloat16)
            gate_proj = torch.randn(3072, 1024, device=device, dtype=torch.bfloat16)
            up_proj = torch.randn(3072, 1024, device=device, dtype=torch.bfloat16)
            down_proj = torch.randn(1024, 3072, device=device, dtype=torch.bfloat16)

            out = mlp(x, gate_proj, up_proj, down_proj)

            assert out.shape == (2, seq_len, 1024)

    def test_values_change(self):
        """Test that MLP actually transforms values (not identity)."""
        device = torch.device("cpu")
        x = torch.randn(2, 5, 1024, device=device, dtype=torch.float32)
        gate_proj = torch.randn(3072, 1024, device=device, dtype=torch.float32)
        up_proj = torch.randn(3072, 1024, device=device, dtype=torch.float32)
        down_proj = torch.randn(1024, 3072, device=device, dtype=torch.float32)

        out = mlp(x, gate_proj, up_proj, down_proj)

        # Output should be different from input
        assert not torch.allclose(out, x, atol=1e-4)

    def test_against_manual_computation(self):
        """Test MLP against manual gate/up/down computation."""
        device = torch.device("cpu")
        batch, seq_len, hidden_size = 2, 5, 1024
        intermediate_size = 3072

        x = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.float32)
        gate_proj = torch.randn(intermediate_size, hidden_size, device=device, dtype=torch.float32)
        up_proj = torch.randn(intermediate_size, hidden_size, device=device, dtype=torch.float32)
        down_proj = torch.randn(hidden_size, intermediate_size, device=device, dtype=torch.float32)

        # Using our mlp function
        out = mlp(x, gate_proj, up_proj, down_proj)

        # Manual computation
        gate = x @ gate_proj.T
        gate_activated = gate * torch.sigmoid(gate)
        up = x @ up_proj.T
        hidden = gate_activated * up
        expected = hidden @ down_proj.T

        assert torch.allclose(out, expected, atol=1e-5)
