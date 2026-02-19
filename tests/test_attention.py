"""Tests for attention module."""

import math

import pytest
import torch

from nano_serve.attention import (
    attention,
    causal_mask,
    scaled_dot_product_attention_grouped,
)
from nano_serve.kv_cache import KVCache
from nano_serve.rope import RoPE


class TestCausalMask:
    """Tests for causal_mask function."""

    def test_shape(self):
        """Test mask has correct shape."""
        device = torch.device("cpu")
        mask = causal_mask(5, 5, torch.float32, device)
        assert mask.shape == (5, 5)

    def test_square_mask(self):
        """Test square causal mask (no KV cache)."""
        device = torch.device("cpu")
        mask = causal_mask(3, 3, torch.float32, device)

        # Lower triangular should be 0, upper should be -inf
        expected = torch.tensor(
            [
                [0.0, -float("inf"), -float("inf")],
                [0.0, 0.0, -float("inf")],
                [0.0, 0.0, 0.0],
            ],
            device=device,
        )

        assert torch.equal(mask, expected)

    def test_kv_cache_mask(self):
        """Test mask with KV cache (S > L)."""
        device = torch.device("cpu")
        # Query length 2, KV length 5 (e.g., 3 cached + 2 new tokens, offset=3)
        # Query positions 3,4; KV positions 0,1,2,3,4
        mask = causal_mask(2, 5, torch.float32, device)

        assert mask.shape == (2, 5)
        # Query[0] at position 3 can attend to KV positions 0,1,2,3 but not 4
        assert mask[0, 0] == 0.0
        assert mask[0, 1] == 0.0
        assert mask[0, 2] == 0.0
        assert mask[0, 3] == 0.0
        assert mask[0, 4] == float("-inf")
        # Query[1] at position 4 can attend to all KV positions 0,1,2,3,4
        assert torch.all(mask[1, :] == 0.0)

    def test_dtype(self):
        """Test mask has correct dtype."""
        device = torch.device("cpu")
        mask = causal_mask(3, 3, torch.float32, device)
        assert mask.dtype == torch.float32


class TestScaledDotProductAttentionGrouped:
    """Tests for scaled_dot_product_attention_grouped function."""

    def test_shape(self):
        """Test output shape with same number of heads."""
        device = torch.device("cpu")
        # (batch_size, num_heads, q_len, kv_len, head_dim)
        batch_size, num_heads, q_len, kv_len, head_dim = 2, 4, 10, 10, 64

        q = torch.randn(batch_size, num_heads, q_len, head_dim, device=device, dtype=torch.float32)
        k = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=torch.float32)
        v = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=torch.float32)

        out = scaled_dot_product_attention_grouped(q, k, v)

        assert out.shape == (batch_size, num_heads, q_len, head_dim)

    def test_gqa_shape(self):
        """Test GQA with fewer KV heads."""
        device = torch.device("cpu")
        # (batch_size, num_q_heads, num_kv_heads, q_len, kv_len, head_dim)
        batch_size, num_q_heads, num_kv_heads, q_len, kv_len, head_dim = 2, 8, 2, 10, 10, 64

        q = torch.randn(
            batch_size, num_q_heads, q_len, head_dim, device=device, dtype=torch.float32
        )
        k = torch.randn(
            batch_size, num_kv_heads, kv_len, head_dim, device=device, dtype=torch.float32
        )
        v = torch.randn(
            batch_size, num_kv_heads, kv_len, head_dim, device=device, dtype=torch.float32
        )

        out = scaled_dot_product_attention_grouped(q, k, v)

        assert out.shape == (batch_size, num_q_heads, q_len, head_dim)

    def test_with_mask(self):
        """Test with causal mask."""
        device = torch.device("cpu")
        # (batch_size, num_heads, q_len, kv_len, head_dim)
        batch_size, num_heads, q_len, kv_len, head_dim = 2, 4, 5, 5, 64

        # (batch_size, num_heads, q_len, head_dim)
        q = torch.randn(batch_size, num_heads, q_len, head_dim, device=device, dtype=torch.float32)
        # (batch_size, num_heads, kv_len, head_dim)
        k = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=torch.float32)
        # (batch_size, num_heads, kv_len, head_dim)
        v = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=torch.float32)

        # (1, 1, q_len, kv_len)
        mask = causal_mask(q_len, kv_len, torch.float32, device).unsqueeze(0).unsqueeze(0)
        out = scaled_dot_product_attention_grouped(q, k, v, mask=mask)

        assert out.shape == (batch_size, num_heads, q_len, head_dim)

    def test_scale_factor(self):
        """Test custom scale factor affects attention distribution."""
        device = torch.device("cpu")
        # (batch_size, num_heads, q_len, kv_len, head_dim)
        batch_size, num_heads, q_len, kv_len, head_dim = 1, 2, 4, 4, 64

        # Use random values to see scale effect
        torch.manual_seed(42)
        # (batch_size, num_heads, q_len, head_dim)
        q = torch.randn(batch_size, num_heads, q_len, head_dim, device=device, dtype=torch.float32)
        # (batch_size, num_heads, kv_len, head_dim)
        k = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=torch.float32)
        # (batch_size, num_heads, kv_len, head_dim)
        v = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=torch.float32)

        # With different scales, outputs should differ
        out_scale_1 = scaled_dot_product_attention_grouped(q, k, v, scale=1.0)
        out_default = scaled_dot_product_attention_grouped(q, k, v)  # 1/sqrt(D)
        out_scale_small = scaled_dot_product_attention_grouped(q, k, v, scale=0.01)

        # Different scales should produce different outputs
        assert not torch.allclose(out_scale_1, out_default, atol=1e-4)
        assert not torch.allclose(out_scale_1, out_scale_small, atol=1e-4)
        assert not torch.allclose(out_default, out_scale_small, atol=1e-4)

    def test_values_not_nan(self):
        """Test output doesn't contain NaN."""
        device = torch.device("cpu")
        # (batch_size, num_heads, q_len, kv_len, head_dim)
        batch_size, num_heads, q_len, kv_len, head_dim = 2, 4, 10, 10, 64

        # (batch_size, num_heads, q_len, head_dim)
        q = torch.randn(batch_size, num_heads, q_len, head_dim, device=device, dtype=torch.float32)
        # (batch_size, num_heads, kv_len, head_dim)
        k = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=torch.float32)
        # (batch_size, num_heads, kv_len, head_dim)
        v = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=torch.float32)

        out = scaled_dot_product_attention_grouped(q, k, v)

        assert not torch.isnan(out).any()

    def test_dtype_preservation(self):
        """Test output dtype matches input dtype."""
        device = torch.device("cpu")
        # (batch_size, num_heads, q_len, kv_len, head_dim)
        batch_size, num_heads, q_len, kv_len, head_dim = 1, 2, 4, 4, 64

        for dtype in [torch.float32, torch.bfloat16]:
            # (batch_size, num_heads, q_len, head_dim)
            q = torch.randn(batch_size, num_heads, q_len, head_dim, device=device, dtype=dtype)
            # (batch_size, num_heads, kv_len, head_dim)
            k = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=dtype)
            # (batch_size, num_heads, kv_len, head_dim)
            v = torch.randn(batch_size, num_heads, kv_len, head_dim, device=device, dtype=dtype)

            out = scaled_dot_product_attention_grouped(q, k, v)

            assert out.dtype == dtype


class TestAttention:
    """Tests for attention function."""

    def test_shape(self):
        """Test output shape matches input."""
        device = torch.device("cpu")
        batch, seq_len = 2, 10
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 64  # Smaller for testing

        x = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
        q_weight = torch.randn(
            num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        k_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        v_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        o_weight = torch.randn(
            hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
        )
        q_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)
        k_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)

        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=10000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        out = attention(
            x,
            q_weight,
            k_weight,
            v_weight,
            o_weight,
            q_norm_weight,
            k_norm_weight,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )

        assert out.shape == (batch, seq_len, hidden_size)

    def test_dtype_preserved(self):
        """Test output dtype matches input."""
        device = torch.device("cpu")
        batch, seq_len = 2, 5
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 64

        x = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
        q_weight = torch.randn(
            num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        k_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        v_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        o_weight = torch.randn(
            hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
        )
        q_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)
        k_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)

        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=10000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        out = attention(
            x,
            q_weight,
            k_weight,
            v_weight,
            o_weight,
            q_norm_weight,
            k_norm_weight,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )

        assert out.dtype == torch.bfloat16

    def test_prefill_and_decode(self):
        """Test prefill followed by decode steps with KV cache."""
        device = torch.device("cpu")
        batch = 1
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 64

        # Create shared components
        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=10000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        q_weight = torch.randn(
            num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        k_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        v_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        o_weight = torch.randn(
            hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
        )
        q_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)
        k_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)

        # Prefill: process 5 tokens
        x_prefill = torch.randn(batch, 5, hidden_size, device=device, dtype=torch.bfloat16)
        out_prefill = attention(
            x_prefill,
            q_weight,
            k_weight,
            v_weight,
            o_weight,
            q_norm_weight,
            k_norm_weight,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        assert out_prefill.shape == (batch, 5, hidden_size)
        assert kv_cache.seq_len == 5

        # Decode: process 1 token at a time
        for i in range(3):
            x_decode = torch.randn(batch, 1, hidden_size, device=device, dtype=torch.bfloat16)
            out_decode = attention(
                x_decode,
                q_weight,
                k_weight,
                v_weight,
                o_weight,
                q_norm_weight,
                k_norm_weight,
                rope,
                kv_cache,
                offset=5 + i,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
            assert out_decode.shape == (batch, 1, hidden_size)
            assert kv_cache.seq_len == 5 + i + 1

    def test_single_token(self):
        """Test with single token (decode step only)."""
        device = torch.device("cpu")
        batch = 1
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 64

        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=10000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        x = torch.randn(batch, 1, hidden_size, device=device, dtype=torch.bfloat16)
        q_weight = torch.randn(
            num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        k_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        v_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        o_weight = torch.randn(
            hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
        )
        q_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)
        k_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)

        out = attention(
            x,
            q_weight,
            k_weight,
            v_weight,
            o_weight,
            q_norm_weight,
            k_norm_weight,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )

        assert out.shape == (batch, 1, hidden_size)

    def test_values_not_nan(self):
        """Test output doesn't contain NaN."""
        device = torch.device("cpu")
        batch, seq_len = 2, 5
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 64

        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=10000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        x = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
        q_weight = torch.randn(
            num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        k_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        v_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        o_weight = torch.randn(
            hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
        )
        q_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)
        k_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)

        out = attention(
            x,
            q_weight,
            k_weight,
            v_weight,
            o_weight,
            q_norm_weight,
            k_norm_weight,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )

        assert not torch.isnan(out).any()

    def test_qwen3_head_dim(self):
        """Test with Qwen3-0.6B actual head_dim (128)."""
        device = torch.device("cpu")
        batch, seq_len = 1, 5
        hidden_size = 1024
        num_heads = 16
        num_kv_heads = 8
        head_dim = 128  # Qwen3 actual value

        rope = RoPE(head_dim=head_dim, max_seq_len=2048, theta=1000000.0, device=device)
        kv_cache = KVCache(
            batch_size=batch,
            num_kv_heads=num_kv_heads,
            max_seq_len=2048,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        x = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
        q_weight = torch.randn(
            num_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        k_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        v_weight = torch.randn(
            num_kv_heads * head_dim, hidden_size, device=device, dtype=torch.bfloat16
        )
        o_weight = torch.randn(
            hidden_size, num_heads * head_dim, device=device, dtype=torch.bfloat16
        )
        q_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)
        k_norm_weight = torch.randn(head_dim, device=device, dtype=torch.float32)

        out = attention(
            x,
            q_weight,
            k_weight,
            v_weight,
            o_weight,
            q_norm_weight,
            k_norm_weight,
            rope,
            kv_cache,
            offset=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )

        assert out.shape == (batch, seq_len, hidden_size)
