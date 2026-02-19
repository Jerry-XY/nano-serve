"""Tests verifying MPS dtype support (PyTorch 2.10+, Apple Silicon).

Empirical findings on PyTorch 2.10.0 / macOS / Apple Silicon:

| Dtype          | Storage | Matmul | Softmax | Notes                          |
|----------------|---------|--------|---------|--------------------------------|
| float32        | Yes     | Yes    | Yes     | Full support                   |
| float16        | Yes     | Yes    | Yes     | Full support                   |
| bfloat16       | Yes     | Yes    | Yes     | Added in recent PyTorch        |
| float8_e4m3fn  | Yes     | NO     | NO      | Storage only, no compute       |
| float8_e5m2    | Yes     | NO     | NO      | Storage only, no compute       |
| int8           | Yes     | Yes    | N/A     | Matmul works, integer dtype    |
"""

import pytest
import torch

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS device not available",
)


@requires_mps
class TestFloat32:
    """float32: full MPS support."""

    def test_create(self):
        t = torch.randn(4, 4, dtype=torch.float32, device="mps")
        assert t.dtype == torch.float32

    def test_matmul(self):
        a = torch.randn(8, 16, dtype=torch.float32, device="mps")
        b = torch.randn(16, 8, dtype=torch.float32, device="mps")
        c = a @ b
        assert c.shape == (8, 8)
        assert c.dtype == torch.float32

    def test_softmax(self):
        x = torch.randn(2, 100, dtype=torch.float32, device="mps")
        probs = torch.softmax(x, dim=-1)
        sums = probs.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


@requires_mps
class TestFloat16:
    """float16: full MPS support."""

    def test_create(self):
        t = torch.randn(4, 4, dtype=torch.float16, device="mps")
        assert t.dtype == torch.float16

    def test_matmul(self):
        a = torch.randn(8, 16, dtype=torch.float16, device="mps")
        b = torch.randn(16, 8, dtype=torch.float16, device="mps")
        c = a @ b
        assert c.shape == (8, 8)
        assert c.dtype == torch.float16

    def test_softmax(self):
        x = torch.randn(2, 100, dtype=torch.float16, device="mps")
        probs = torch.softmax(x, dim=-1)
        sums = probs.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-3)


@requires_mps
class TestBfloat16:
    """bfloat16: full MPS support as of PyTorch 2.10.

    Weights are loaded in their native bfloat16 dtype without conversion.
    """

    def test_create(self):
        t = torch.randn(4, 4, dtype=torch.bfloat16, device="mps")
        assert t.dtype == torch.bfloat16

    def test_move_to_mps(self):
        t = torch.randn(4, 4, dtype=torch.bfloat16)
        t_mps = t.to("mps")
        assert t_mps.device.type == "mps"
        assert t_mps.dtype == torch.bfloat16

    def test_matmul(self):
        a = torch.randn(8, 16, dtype=torch.bfloat16, device="mps")
        b = torch.randn(16, 8, dtype=torch.bfloat16, device="mps")
        c = a @ b
        assert c.shape == (8, 8)
        assert c.dtype == torch.bfloat16

    def test_softmax(self):
        x = torch.randn(2, 100, dtype=torch.bfloat16, device="mps")
        probs = torch.softmax(x, dim=-1)
        sums = probs.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-2)

    def test_fp16_more_precise_than_bf16(self):
        """fp16 (10 mantissa bits) has lower matmul error than bf16 (7 bits)."""
        torch.manual_seed(42)
        a = torch.randn(32, 64)
        b = torch.randn(64, 32)
        ref = a @ b

        c_fp16 = (a.half().to("mps") @ b.half().to("mps")).cpu().float()
        c_bf16 = (a.bfloat16().to("mps") @ b.bfloat16().to("mps")).cpu().float()

        fp16_err = (c_fp16 - ref).abs().max().item()
        bf16_err = (c_bf16 - ref).abs().max().item()
        assert fp16_err < bf16_err


@requires_mps
class TestFloat8:
    """float8 (e4m3fn, e5m2): storage on MPS works, compute does NOT."""

    fp8_dtypes = [
        pytest.param(
            torch.float8_e4m3fn,
            id="e4m3fn",
            marks=pytest.mark.skipif(
                not hasattr(torch, "float8_e4m3fn"),
                reason="float8_e4m3fn not in this PyTorch",
            ),
        ),
        pytest.param(
            torch.float8_e5m2,
            id="e5m2",
            marks=pytest.mark.skipif(
                not hasattr(torch, "float8_e5m2"),
                reason="float8_e5m2 not in this PyTorch",
            ),
        ),
    ]

    @pytest.mark.parametrize("dtype", fp8_dtypes)
    def test_can_store_on_mps(self, dtype):
        t = torch.zeros(4, 4, dtype=dtype, device="mps")
        assert t.device.type == "mps"
        assert t.dtype == dtype

    @pytest.mark.parametrize("dtype", fp8_dtypes)
    def test_can_move_to_mps(self, dtype):
        t = torch.zeros(4, 4, dtype=dtype)
        t_mps = t.to("mps")
        assert t_mps.device.type == "mps"

    @pytest.mark.parametrize("dtype", fp8_dtypes)
    def test_matmul_fails(self, dtype):
        a = torch.zeros(4, 8, dtype=dtype, device="mps")
        b = torch.zeros(8, 4, dtype=dtype, device="mps")
        with pytest.raises(TypeError):
            a @ b

    def test_e4m3fn_softmax_fails(self):
        x = torch.zeros(2, 4, dtype=torch.float8_e4m3fn, device="mps")
        with pytest.raises(TypeError, match="does not have support for that dtype"):
            torch.softmax(x, dim=-1)


@requires_mps
class TestInt8:
    """int8: storage and matmul work on MPS."""

    def test_create(self):
        t = torch.randint(-128, 127, (4, 4), dtype=torch.int8, device="mps")
        assert t.dtype == torch.int8

    def test_matmul(self):
        a = torch.tensor([[1, 2], [3, 4]], dtype=torch.int8, device="mps")
        b = torch.tensor([[5, 6], [7, 8]], dtype=torch.int8, device="mps")
        c = a @ b
        assert c.tolist() == [[19, 22], [43, 50]]

    def test_dequantize_to_fp16_matmul(self):
        """Simulated W8A16 quantization: int8 weights, fp16 compute."""
        w_int8 = torch.randint(-128, 127, (16, 32), dtype=torch.int8, device="mps")
        scale = torch.randn(16, 1, dtype=torch.float16, device="mps").abs() * 0.01
        x = torch.randn(2, 32, dtype=torch.float16, device="mps")

        w_fp16 = w_int8.to(torch.float16) * scale
        out = x @ w_fp16.T
        assert out.shape == (2, 16)
        assert out.dtype == torch.float16
