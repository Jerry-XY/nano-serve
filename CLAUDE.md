# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

nano-serve is a minimal LLM inference engine built on PyTorch's MPS (Metal Performance Shaders) backend, targeting Apple Silicon Macs. It implements Qwen3-0.6B inference from scratch using only PyTorch tensor/matrix APIs with no dependencies on `transformers`, `mlx`, or `mlx_lm` for inference.

**Educational Purpose**: Designed for learning how LLM inference works under the hood with clean, readable implementations.

## Development Commands

### Setup
```bash
# Using uv (recommended)
uv sync
source .venv/bin/activate

# Alternative with pip
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Model Setup (Required Before Inference)
```bash
# Download model (~1.5GB disk space)
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B

# Convert from bfloat16 to float16 (required for MPS)
python models/convert_to_float16.py --input models/Qwen3-0.6B --output models/Qwen3-0.6B-fp16
```

### Running Inference
```bash
# Basic generation
python main.py --model models/Qwen3-0.6B-fp16 --prompt "What is machine learning?" --max-tokens 256

# Use SDPA kernel (alternative attention backend)
python main.py --model models/Qwen3-0.6B-fp16 --prompt "Explain quantum computing" --use-fa-kernel

# Custom sampling parameters
python main.py --model models/Qwen3-0.6B-fp16 --prompt "Write a haiku" --temperature 0.8 --top-p 0.95
```

### Testing and Linting
```bash
# Run all tests
pytest tests/ -v

# Run specific test module
pytest tests/test_attention.py -v

# Format and lint
ruff format . && ruff check .
```

### Benchmarking
```bash
python examples/bench_perf.py --model models/Qwen3-0.6B-fp16
```

## Architecture

### Design Principles

1. **Plain Tensors, Not Modules**: Weights stored in dataclasses as `torch.Tensor`. Forward passes are pure functions, not methods on classes.
2. **MPS-First**: All model weights and computation reside on MPS device.
3. **Static KV Cache**: Pre-allocated cache prevents memory fragmentation (no `torch.cat` during generation).

### Model Specifications (Qwen3-0.6B)

| Parameter | Value |
|-----------|-------|
| Hidden Size | 1024 |
| Attention Heads | 16 (Query), 8 (Key/Value) - GQA 2:1 ratio |
| Layers | 28 |
| Intermediate Size | 3072 |
| Vocabulary Size | 151,936 |
| Context Length | 40,960 |
| Head Dimension | 128 |

### Component Hierarchy

```
Input Tokens → Embedding Lookup → Transformer ×28 → RMS Norm + LM Head → Output Logits
                    ↓
Transformer Block (per layer):
- Input → RMSNorm → Attention (GQA + RoPE) → Residual
- → RMSNorm → MLP (SiLU-gated) → Residual
```

### Key Components

| File | Purpose |
|------|---------|
| `src/nano_serve/ops.py` | Basic operations (linear, SiLU) |
| `src/nano_serve/norm.py` | RMSNorm implementation |
| `src/nano_serve/rope.py` | Rotary Position Embedding |
| `src/nano_serve/kv_cache.py` | Static pre-allocated KV cache |
| `src/nano_serve/attention.py` | Grouped Query Attention (GQA) with manual and SDPA kernel options |
| `src/nano_serve/mlp.py` | SiLU-gated MLP (SwiGLU) |
| `src/nano_serve/model.py` | Model assembly (`Qwen3Config`, `Qwen3Weights`, `forward()`) |
| `src/nano_serve/loader.py` | Weight loading from HuggingFace safetensors |
| `src/nano_serve/generate.py` | Two-phase generation (prefill + decode) |
| `src/nano_serve/sampler.py` | Sampling strategies (greedy, top-k, top-p) |

### Two-Phase Generation

1. **Prefill**: Process prompt tokens in parallel, fill KV cache, sample first token
2. **Decode**: Generate tokens one-by-one with KV cache updates

### Weight Structure

Weights are stored in dataclasses (not `nn.Module`):
- `Qwen3Weights`: Complete model weights with `embedding`, `layers` (list of `TransformerBlockWeights`), `final_norm`, `lm_head`
- `TransformerBlockWeights`: Per-layer weights for attention, MLP, and normalization

### Attention Implementation

Two implementations available via `use_fa_kernel` parameter (both upcast Q/K/V to float32 for precision):
- **Manual** (default): Educational implementation with explicit score computation, masking, softmax
- **SDPA Kernel**: `F.scaled_dot_product_attention` — similar speed since both use float32 attention

### Key Implementation Details

- **RoPE**: Rotary Position Embedding with base frequency (theta) of 1,000,000
- **GQA**: Query heads are 2:1 to KV heads (16:8), KV heads repeated to match query heads during attention
- **Q/K Norm**: Qwen3-specific RMSNorm applied to Q and K projections after reshape but before RoPE
- **Tied Embeddings**: LM head shares weights with embedding (saves ~300MB), `lm_head` is `None` when tied
- **Causal Mask**: Created dynamically in `attention.py` based on query and KV sequence lengths
- **MPS Synchronization**: `torch.mps.synchronize()` called after prefill and at end of generation for timing accuracy

## Reference Materials

- `LEARNING.md`: Structured learning guide with code reading path and exercises
- `docs/qwen3.md`: Detailed Qwen3-0.6B architecture documentation
- `docs/torch_mps_api.md`: PyTorch MPS backend API reference
- [`tiny-llm/`](https://github.com/skyzh/tiny-llm): Reference MLX implementation for comparison (optional, clone separately)
