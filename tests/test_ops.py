"""Tests for ops module."""

import pytest
import torch
import torch.nn.functional as F

from nano_serve.ops import linear, silu


class TestLinear:
    """Tests for linear function."""

    def test_shape_2d(self):
        """Test 2D input shape."""
        device = torch.device("cpu")
        x = torch.randn(4, 1024, device=device)
        weight = torch.randn(512, 1024, device=device)
        out = linear(x, weight)
        assert out.shape == (4, 512)

    def test_shape_3d(self):
        """Test 3D input shape (batch, seq, hidden)."""
        device = torch.device("cpu")
        x = torch.randn(2, 10, 1024, device=device)
        weight = torch.randn(512, 1024, device=device)
        out = linear(x, weight)
        assert out.shape == (2, 10, 512)

    def test_no_bias(self):
        """Verify no bias is applied."""
        device = torch.device("cpu")
        x = torch.zeros(2, 1024, device=device)
        weight = torch.randn(512, 1024, device=device)
        out = linear(x, weight)
        assert torch.allclose(out, torch.zeros_like(out))


class TestSilu:
    """Tests for silu function."""

    def test_shape_preserved(self):
        """Test output shape matches input."""
        device = torch.device("cpu")
        x = torch.randn(2, 4, 1024, device=device)
        out = silu(x)
        assert out.shape == x.shape

    def test_numerical_match(self):
        """Test silu matches torch.nn.functional.silu."""
        device = torch.device("cpu")
        x = torch.randn(100, device=device)
        out = silu(x)
        expected = F.silu(x)
        assert torch.allclose(out, expected, atol=1e-6)

    def test_silu_formula(self):
        """Test silu(x) = x * sigmoid(x)."""
        device = torch.device("cpu")
        x = torch.randn(10, device=device)
        out = silu(x)
        expected = x * torch.sigmoid(x)
        assert torch.allclose(out, expected)

    def test_zero_input(self):
        """Test silu(0) = 0."""
        device = torch.device("cpu")
        x = torch.zeros(5, device=device)
        out = silu(x)
        assert torch.allclose(out, torch.zeros_like(out))
