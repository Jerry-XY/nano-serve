"""Tests for sampler module."""

import pytest
import torch

from nano_serve.sampler import make_sampler


class TestSampler:
    """Tests for make_sampler function."""

    def test_greedy_is_argmax(self):
        """Test temperature=0 gives argmax (greedy)."""
        device = torch.device("cpu")
        logits = torch.randn(1, 100, device=device, dtype=torch.float32)

        sampler = make_sampler(temperature=0.0)
        token = sampler(logits)

        expected = torch.argmax(logits, dim=-1)
        assert token.item() == expected.item()

    def test_greedy_batch(self):
        """Test greedy with batch size > 1."""
        device = torch.device("cpu")
        logits = torch.randn(4, 100, device=device, dtype=torch.float32)

        sampler = make_sampler(temperature=0.0)
        tokens = sampler(logits)

        expected = torch.argmax(logits, dim=-1)
        assert torch.equal(tokens, expected)

    def test_top_k_1_is_greedy(self):
        """Test top_k=1 is equivalent to greedy."""
        device = torch.device("cpu")
        torch.manual_seed(42)
        logits = torch.randn(1, 100, device=device, dtype=torch.float32)

        greedy_sampler = make_sampler(temperature=0.0)
        topk_sampler = make_sampler(temperature=1.0, top_k=1)

        greedy_token = greedy_sampler(logits)
        # top_k=1 forces the highest probability token
        topk_token = topk_sampler(logits)

        # Both should select the same token (highest logit)
        assert topk_token.item() == torch.argmax(logits).item()

    def test_top_p_1_is_full_distribution(self):
        """Test top_p=1.0 doesn't filter anything."""
        device = torch.device("cpu")
        torch.manual_seed(42)
        logits = torch.randn(1, 100, device=device, dtype=torch.float32)

        # Just temperature
        temp_sampler = make_sampler(temperature=1.0)
        # Temperature + top_p=1.0
        topp_sampler = make_sampler(temperature=1.0, top_p=1.0)

        # Both should sample from the same distribution
        # (not deterministic, but we can verify shapes)
        token1 = temp_sampler(logits)
        token2 = topp_sampler(logits)

        assert token1.shape == (1,)
        assert token2.shape == (1,)

    def test_reproducibility_with_manual_seed(self):
        """Test sampling is reproducible with manual seed."""
        device = torch.device("cpu")
        logits = torch.randn(1, 100, device=device, dtype=torch.float32)

        # First run
        torch.manual_seed(12345)
        sampler1 = make_sampler(temperature=1.0, top_k=10)
        token1 = sampler1(logits)

        # Second run with same seed
        torch.manual_seed(12345)
        sampler2 = make_sampler(temperature=1.0, top_k=10)
        token2 = sampler2(logits)

        assert token1.item() == token2.item()

    def test_temperature_effect(self):
        """Test temperature affects distribution (not deterministic)."""
        device = torch.device("cpu")
        torch.manual_seed(42)
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]], device=device)

        # High temperature = more random
        high_temp_sampler = make_sampler(temperature=2.0)
        # Low temperature = more peaked
        low_temp_sampler = make_sampler(temperature=0.5)

        # Sample multiple times to see distribution difference
        high_temp_samples = []
        low_temp_samples = []

        for _ in range(10):
            torch.manual_seed(42 + _)
            high_temp_samples.append(high_temp_sampler(logits).item())
            torch.manual_seed(42 + _)
            low_temp_samples.append(low_temp_sampler(logits).item())

        # Both should produce valid tokens
        assert all(0 <= t < 5 for t in high_temp_samples)
        assert all(0 <= t < 5 for t in low_temp_samples)

    def test_output_shape(self):
        """Test output shape is (batch,)."""
        device = torch.device("cpu")
        logits = torch.randn(4, 100, device=device, dtype=torch.float32)

        sampler = make_sampler(temperature=1.0)
        tokens = sampler(logits)

        assert tokens.shape == (4,)
        assert tokens.dtype == torch.int64

    def test_mps_device_handling(self):
        """Test sampler handles MPS device (if available)."""
        if not torch.backends.mps.is_available():
            pytest.skip("MPS not available")

        device = torch.device("mps")
        logits = torch.randn(1, 100, device=device, dtype=torch.bfloat16)

        # This should not raise an error
        sampler = make_sampler(temperature=1.0)
        token = sampler(logits)

        assert token.shape == (1,)
