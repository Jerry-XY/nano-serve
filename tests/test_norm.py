"""Tests for norm module."""

import pytest
import torch

from nano_serve.norm import rms_norm


class TestRMSNorm:
    """Tests for rms_norm function."""

    def test_shape_preserved(self):
        """Test output shape matches input."""
        device = torch.device("cpu")
        x = torch.randn(2, 10, 1024, device=device, dtype=torch.bfloat16)
        weight = torch.ones(1024, device=device, dtype=torch.float32)
        out = rms_norm(x, weight)
        assert out.shape == x.shape

    def test_dtype_preserved(self):
        """Test output dtype matches input dtype."""
        device = torch.device("cpu")
        x = torch.randn(2, 10, 1024, device=device, dtype=torch.bfloat16)
        weight = torch.ones(1024, device=device, dtype=torch.float32)
        out = rms_norm(x, weight)
        assert out.dtype == x.dtype

    def test_all_ones_input(self):
        """Test all-ones input outputs weight."""
        device = torch.device("cpu")
        x = torch.ones(2, 10, 1024, device=device, dtype=torch.bfloat16)
        weight = torch.randn(1024, device=device, dtype=torch.float32)
        out = rms_norm(x, weight)
        # RMSNorm(ones) should equal weight (broadcasted)
        expected = weight.view(1, 1, -1).expand_as(out).to(torch.bfloat16)
        assert torch.allclose(out, expected, atol=1e-3)

    def test_against_torch_rmsnorm(self):
        """Test against torch.nn.RMSNorm if available (PyTorch 2.1+)."""
        device = torch.device("cpu")
        x = torch.randn(2, 10, 1024, device=device, dtype=torch.float32)
        weight = torch.ones(1024, device=device, dtype=torch.float32)

        out = rms_norm(x, weight, eps=1e-6)

        if hasattr(torch.nn, "RMSNorm"):
            torch_rmsnorm = torch.nn.RMSNorm(1024, eps=1e-6, device=device)
            torch_rmsnorm.weight.data = weight
            expected = torch_rmsnorm(x)
            assert torch.allclose(out, expected, atol=1e-5)

    def test_eps_effect(self):
        """Test eps parameter affects numerical stability."""
        device = torch.device("cpu")
        # Very small values can cause numerical issues
        x = torch.tensor([[1e-6, 1e-6], [1e-6, 1e-6]], device=device, dtype=torch.float32)
        weight = torch.ones(2, device=device, dtype=torch.float32)
        out = rms_norm(x, weight, eps=1e-6)
        # Should not produce inf/nan
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_4d_input(self):
        """Test Q/K norm shape (batch, seq, heads, head_dim)."""
        device = torch.device("cpu")
        x = torch.randn(2, 10, 16, 128, device=device, dtype=torch.bfloat16)
        weight = torch.ones(128, device=device, dtype=torch.float32)
        out = rms_norm(x, weight)
        assert out.shape == x.shape
