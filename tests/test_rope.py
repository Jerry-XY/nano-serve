"""Tests for rope module."""

import pytest
import torch

from nano_serve.rope import RoPE


class TestRoPE:
    """Tests for RoPE class."""

    def test_init(self):
        """Test RoPE initialization."""
        device = torch.device("cpu")
        rope = RoPE(head_dim=128, max_seq_len=2048, theta=1000000.0, device=device)
        assert rope.head_dim == 128
        assert rope.max_seq_len == 2048
        assert rope.theta == 1000000.0
        assert rope.cos_freqs.shape == (2048, 64)
        assert rope.sin_freqs.shape == (2048, 64)

    def test_shape_preserved(self):
        """Test output shape matches input."""
        device = torch.device("cpu")
        rope = RoPE(head_dim=128, max_seq_len=2048, device=device)
        x = torch.randn(2, 10, 16, 128, device=device, dtype=torch.bfloat16)
        out = rope(x, offset=0)
        assert out.shape == x.shape

    def test_dtype_preserved(self):
        """Test output dtype matches input."""
        device = torch.device("cpu")
        rope = RoPE(head_dim=128, max_seq_len=2048, device=device)
        x = torch.randn(2, 10, 16, 128, device=device, dtype=torch.bfloat16)
        out = rope(x, offset=0)
        assert out.dtype == x.dtype

    def test_offset_consistency(self):
        """Test offset consistency: full sequence vs chunked."""
        device = torch.device("cpu")
        rope = RoPE(head_dim=128, max_seq_len=2048, device=device)

        # Full sequence
        x_full = torch.randn(1, 10, 8, 128, device=device, dtype=torch.float32)
        out_full = rope(x_full, offset=0)

        # Chunked: first 5, then next 5 with offset
        x_first = x_full[:, :5, :, :]
        x_second = x_full[:, 5:, :, :]

        out_first = rope(x_first, offset=0)
        out_second = rope(x_second, offset=5)

        # Should match
        assert torch.allclose(out_first, out_full[:, :5, :, :], atol=1e-5)
        assert torch.allclose(out_second, out_full[:, 5:, :, :], atol=1e-5)

    def test_offset_step_by_step(self):
        """Test token-by-token generation with offset."""
        device = torch.device("cpu")
        rope = RoPE(head_dim=128, max_seq_len=2048, device=device)

        # Simulate prefill of 5 tokens
        x_prefill = torch.randn(1, 5, 8, 128, device=device, dtype=torch.float32)
        out_prefill = rope(x_prefill, offset=0)

        # Simulate decode of 3 more tokens
        x_decode1 = torch.randn(1, 1, 8, 128, device=device, dtype=torch.float32)
        out_decode1 = rope(x_decode1, offset=5)

        x_decode2 = torch.randn(1, 1, 8, 128, device=device, dtype=torch.float32)
        out_decode2 = rope(x_decode2, offset=6)

        x_decode3 = torch.randn(1, 1, 8, 128, device=device, dtype=torch.float32)
        out_decode3 = rope(x_decode3, offset=7)

        # Compare with full sequence
        x_full = torch.cat([x_prefill, x_decode1, x_decode2, x_decode3], dim=1)
        out_full = rope(x_full, offset=0)

        assert torch.allclose(out_prefill, out_full[:, :5, :, :], atol=1e-5)
        assert torch.allclose(out_decode1, out_full[:, 5:6, :, :], atol=1e-5)
        assert torch.allclose(out_decode2, out_full[:, 6:7, :, :], atol=1e-5)
        assert torch.allclose(out_decode3, out_full[:, 7:8, :, :], atol=1e-5)

    def test_rotation_effect(self):
        """Test that rotation actually changes values (not identity) at non-zero positions."""
        device = torch.device("cpu")
        rope = RoPE(head_dim=128, max_seq_len=2048, device=device)

        # Use offset > 0 to ensure non-zero rotation angles
        # (at position 0, cos=1, sin=0, so rotation has no effect)
        x = torch.randn(1, 1, 1, 128, device=device, dtype=torch.float32)
        out = rope(x, offset=10)

        # Output should be different from input (rotation applied)
        assert not torch.allclose(out, x, atol=1e-6)

    def test_periodicity(self):
        """Test RoPE has some periodic behavior with positions."""
        device = torch.device("cpu")
        rope = RoPE(head_dim=128, max_seq_len=2048, device=device)

        # Same input at different positions should give different outputs
        x = torch.randn(1, 1, 8, 128, device=device, dtype=torch.float32)

        out_pos0 = rope(x, offset=0)
        out_pos10 = rope(x, offset=10)

        assert not torch.allclose(out_pos0, out_pos10, atol=1e-6)
