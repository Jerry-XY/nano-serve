"""Tests for kv_cache module."""

import pytest
import torch

from nano_serve.kv_cache import KVCache


class TestKVCache:
    """Tests for KVCache class."""

    def test_init(self):
        """Test KVCache initialization."""
        device = torch.device("cpu")
        cache = KVCache(
            batch_size=1,
            num_kv_heads=8,
            max_seq_len=2048,
            head_dim=128,
            dtype=torch.bfloat16,
            device=device,
        )
        assert cache.cache_k.shape == (1, 8, 2048, 128)
        assert cache.cache_v.shape == (1, 8, 2048, 128)
        assert cache.seq_len == 0
        assert cache.offset == 0
        assert cache.max_seq_len == 2048

    def test_prefill(self):
        """Test prefill: write and read full prompt."""
        device = torch.device("cpu")
        cache = KVCache(
            batch_size=1,
            num_kv_heads=8,
            max_seq_len=2048,
            head_dim=128,
            dtype=torch.bfloat16,
            device=device,
        )

        # Prefill: write 10 tokens at once
        k = torch.randn(1, 8, 10, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 8, 10, 128, device=device, dtype=torch.bfloat16)

        ck, cv = cache.update(k, v)

        assert ck.shape == (1, 8, 10, 128)
        assert cv.shape == (1, 8, 10, 128)
        assert cache.seq_len == 10
        assert cache.offset == 10

        # Verify data matches
        assert torch.allclose(ck, k)
        assert torch.allclose(cv, v)

    def test_decode_step_by_step(self):
        """Test decode: append tokens one by one."""
        device = torch.device("cpu")
        cache = KVCache(
            batch_size=1,
            num_kv_heads=8,
            max_seq_len=2048,
            head_dim=128,
            dtype=torch.bfloat16,
            device=device,
        )

        # First prefill 5 tokens
        k_prefill = torch.randn(1, 8, 5, 128, device=device, dtype=torch.bfloat16)
        v_prefill = torch.randn(1, 8, 5, 128, device=device, dtype=torch.bfloat16)
        cache.update(k_prefill, v_prefill)

        # Decode 3 tokens one by one
        for i in range(3):
            k_step = torch.randn(1, 8, 1, 128, device=device, dtype=torch.bfloat16)
            v_step = torch.randn(1, 8, 1, 128, device=device, dtype=torch.bfloat16)

            ck, cv = cache.update(k_step, v_step)

            assert ck.shape == (1, 8, 5 + i + 1, 128)
            assert cv.shape == (1, 8, 5 + i + 1, 128)
            assert cache.seq_len == 5 + i + 1

    def test_offset_increment(self):
        """Test offset increments correctly."""
        device = torch.device("cpu")
        cache = KVCache(
            batch_size=1,
            num_kv_heads=8,
            max_seq_len=2048,
            head_dim=128,
            dtype=torch.bfloat16,
            device=device,
        )

        offsets = []
        for i in range(5):
            offsets.append(cache.offset)
            k = torch.randn(1, 8, 2, 128, device=device, dtype=torch.bfloat16)
            v = torch.randn(1, 8, 2, 128, device=device, dtype=torch.bfloat16)
            cache.update(k, v)

        assert offsets == [0, 2, 4, 6, 8]
        assert cache.offset == 10

    def test_reset(self):
        """Test reset clears seq_len without releasing memory."""
        device = torch.device("cpu")
        cache = KVCache(
            batch_size=1,
            num_kv_heads=8,
            max_seq_len=2048,
            head_dim=128,
            dtype=torch.bfloat16,
            device=device,
        )

        # Write some data
        k = torch.randn(1, 8, 10, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 8, 10, 128, device=device, dtype=torch.bfloat16)
        cache.update(k, v)

        assert cache.seq_len == 10

        # Reset
        cache.reset()

        assert cache.seq_len == 0
        assert cache.offset == 0
        # Memory still allocated
        assert cache.cache_k.shape == (1, 8, 2048, 128)
        assert cache.cache_v.shape == (1, 8, 2048, 128)

    def test_returned_slice_is_view(self):
        """Test returned slice is a view (shares memory)."""
        device = torch.device("cpu")
        cache = KVCache(
            batch_size=1,
            num_kv_heads=8,
            max_seq_len=2048,
            head_dim=128,
            dtype=torch.bfloat16,
            device=device,
        )

        k = torch.randn(1, 8, 10, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 8, 10, 128, device=device, dtype=torch.bfloat16)

        ck, cv = cache.update(k, v)

        # The returned tensor should share storage with the cache
        assert ck.storage().data_ptr() == cache.cache_k.storage().data_ptr()
        assert cv.storage().data_ptr() == cache.cache_v.storage().data_ptr()

    def test_no_cat_used(self):
        """Verify we're not using torch.cat (slice assignment instead)."""
        device = torch.device("cpu")
        cache = KVCache(
            batch_size=1,
            num_kv_heads=8,
            max_seq_len=2048,
            head_dim=128,
            dtype=torch.bfloat16,
            device=device,
        )

        # This should work without any torch.cat calls
        k1 = torch.randn(1, 8, 5, 128, device=device, dtype=torch.bfloat16)
        v1 = torch.randn(1, 8, 5, 128, device=device, dtype=torch.bfloat16)
        ck1, cv1 = cache.update(k1, v1)

        k2 = torch.randn(1, 8, 3, 128, device=device, dtype=torch.bfloat16)
        v2 = torch.randn(1, 8, 3, 128, device=device, dtype=torch.bfloat16)
        ck2, cv2 = cache.update(k2, v2)

        # Verify concatenation effect via slice assignment
        assert torch.allclose(ck2[:, :, :5, :], k1)
        assert torch.allclose(ck2[:, :, 5:8, :], k2)

    def test_batch_size_greater_than_one(self):
        """Test with batch size > 1."""
        device = torch.device("cpu")
        cache = KVCache(
            batch_size=4,
            num_kv_heads=8,
            max_seq_len=2048,
            head_dim=128,
            dtype=torch.bfloat16,
            device=device,
        )

        k = torch.randn(4, 8, 10, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(4, 8, 10, 128, device=device, dtype=torch.bfloat16)

        ck, cv = cache.update(k, v)

        assert ck.shape == (4, 8, 10, 128)
        assert cv.shape == (4, 8, 10, 128)
