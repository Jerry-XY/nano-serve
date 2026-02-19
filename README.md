# nano-serve

A minimal LLM inference engine built on PyTorch's MPS (Metal Performance Shaders) backend, targeting Apple Silicon Macs. This project implements Qwen3-0.6B inference from scratch using only PyTorch tensor/matrix APIs.

> **Educational Purpose**: This project is designed for learning how LLM inference works under the hood. Every component is implemented from scratch with clarity and pedagogical value in mind.

## Features

- 🚀 **MPS Optimized**: Designed specifically for Apple Silicon (M1/M2/M3/M4)
- 📚 **Educational**: Clean, readable implementations of all LLM components
- 🔧 **From Scratch**: No dependencies on `transformers`, `mlx`, or `mlx_lm` for inference
- ⚡ **Memory Efficient**: Static KV cache prevents memory fragmentation
- 🧪 **Well Tested**: Comprehensive test suite with 103 tests
- 🎯 **Complete Pipeline**: From weight loading to text generation

## Architecture

```
Input Tokens
     │
     ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Embedding  │────▶│ Transformer │────▶│  RMS Norm   │
│   Lookup    │     │   ×28 Layers│     │   + LM Head │
└─────────────┘     └─────────────┘     └─────────────┘
                            │
                            ▼
                    ┌─────────────┐
                    │  Output     │
                    │  Logits     │
                    └─────────────┘

Transformer Layer:
┌─────────────────────────────────────────────────────┐
│  Input                                              │
│    │                                                │
│    ├──▶ RMSNorm ──▶ Attention ──▶ + Residual ──┐   │
│    │                   (GQA + RoPE)              │   │
│    └────────────────────────────────────────────┘   │
│                         │                           │
│    ┌────────────────────┘                           │
│    │                                                │
│    ├──▶ RMSNorm ──▶ MLP ──▶ + Residual ─────────┐   │
│    │              (SiLU-gated)                    │   │
│    └─────────────────────────────────────────────┘   │
│                                                      │
└─────────────────────────────────────────────────────┘
```

## Project Structure

```
nano-serve/
├── src/nano_serve/          # Core implementation
│   ├── ops.py               # Basic operations (linear, silu)
│   ├── norm.py              # RMSNorm implementation
│   ├── rope.py              # Rotary Position Embedding (RoPE)
│   ├── kv_cache.py          # Static pre-allocated KV cache
│   ├── embedding.py         # Token embedding lookup
│   ├── sampler.py           # Sampling strategies
│   ├── attention.py         # Grouped Query Attention (GQA)
│   ├── mlp.py               # SiLU-gated MLP
│   ├── model.py             # Qwen3 model assembly
│   ├── loader.py            # Weight loading from HuggingFace
│   └── generate.py          # Two-phase generation (prefill + decode)
├── tests/                   # Comprehensive test suite (103 tests)
├── examples/                # Usage examples
│   ├── basic_inference.py   # Simple text generation
│   ├── custom_sampler.py    # Sampling strategies comparison
│   ├── compare_kernels.py   # Manual vs SDPA attention
│   ├── benchmark.py         # Performance measurement
│   └── bench_perf.py        # Detailed multi-round benchmark
├── docs/                    # Technical documentation
└── main.py                  # CLI entry point
```

## Installation

### Prerequisites

- macOS 12.3+ on Apple Silicon (M1/M2/M3/M4)
- Python 3.10–3.12

### Using uv

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repository
git clone https://github.com/puyuan1996/nano-serve.git  # TODO: replace with your repo URL
cd nano-serve

# Create virtual environment and install dependencies (uses uv.lock for reproducibility)
uv sync
source .venv/bin/activate

# (Optional) Clone tiny-llm reference implementation for comparison and learning
# See: https://github.com/skyzh/tiny-llm
git clone https://github.com/skyzh/tiny-llm.git
```

> **Note**: `uv sync` installs exact versions from `uv.lock`. To update dependencies, run `uv lock --upgrade` first.

**Alternative (without lock file)**: If you prefer pip-compatible installation:
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Download and Convert Model Weights

Before running inference, download the Qwen3-0.6B model and convert it to float16 (MPS does not support bfloat16):

```bash
# Download model (requires ~1.5GB disk space)
# The `hf` CLI is available after `uv sync` (installed with huggingface-hub)
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B

# Convert from bfloat16 to float16 (required for MPS)
python models/convert_to_float16.py \
    --input models/Qwen3-0.6B \
    --output models/Qwen3-0.6B-fp16
```

## Quick Start

### Command Line

```bash
# Basic generation (after converting model to fp16)
python main.py --model models/Qwen3-0.6B-fp16 --prompt "What is machine learning?" --max-tokens 256

# Use SDPA kernel (alternative attention backend)
python main.py --model models/Qwen3-0.6B-fp16 --prompt "Explain quantum computing" --use-fa-kernel

# Adjust sampling parameters
python main.py --model models/Qwen3-0.6B-fp16 --prompt "Write a haiku" --temperature 0.8 --top-p 0.95
```

### Python API

```python
import torch
from nano_serve.loader import load_config, load_weights, load_tokenizer
from nano_serve.generate import generate
from nano_serve.sampler import make_sampler

# Configuration (use fp16 converted model)
model_path = "models/Qwen3-0.6B-fp16"
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Load model and tokenizer
config = load_config(model_path)
weights = load_weights(model_path, config, device)
tokenizer = load_tokenizer(model_path)

# Generate text
output = generate(
    prompt="What is the capital of France?",
    weights=weights,
    config=config,
    tokenizer=tokenizer,
    sampler=make_sampler(top_p=0.9, temperature=0.8),
    max_tokens=100,
)

print(output)
```

## Learning Path

New to LLM implementation? Follow this path:

1. **Start with Core Concepts** (see [LEARNING.md](LEARNING.md)):
   - RMSNorm vs LayerNorm
   - Rotary Position Embedding (RoPE)
   - Grouped Query Attention (GQA)
   - KV Cache management

2. **Read the Code in Order**:
   - `src/nano_serve/ops.py` - Basic tensor operations
   - `src/nano_serve/norm.py` - RMSNorm implementation
   - `src/nano_serve/rope.py` - Position encoding
   - `src/nano_serve/attention.py` - Attention mechanism
   - `src/nano_serve/model.py` - Full model assembly

3. **Run Examples**:
   - `examples/basic_inference.py` - Simple generation
   - `examples/custom_sampler.py` - Custom sampling
   - `examples/compare_kernels.py` - Performance comparison

## Design Principles

1. **Plain Tensors, Not Modules**: Weights are stored in dataclasses as `torch.Tensor`. Forward passes are pure functions.

2. **MPS-First**: All model weights and computation reside on MPS device.

3. **Static KV Cache**: Pre-allocated cache prevents memory fragmentation (no `torch.cat` during generation).

## Performance

Benchmarks on Apple M2 MacBook Air (4P+4E cores, 10 GPU cores, 24GB RAM, macOS 15.7.3, PyTorch 2.10.0).
Multi-prompt average over 2 rounds, 200 tokens per run, 10s cooldown between runs:

| Metric | Manual Attention | SDPA Kernel |
|--------|-----------------|-------------|
| Decode (avg) | ~10.1 tok/s | ~9.9 tok/s |
| Speed range | 9.4–10.7 tok/s | 9.3–10.6 tok/s |
| Model Weight Memory | 1.11 GB | 1.11 GB |
| MPS Allocated (peak) | 1.11 GB | 1.11 GB |
| MPS Driver (peak) | 5.96 GB | 5.96 GB |

> **Note**: Attention computation is performed in float32 for numerical precision
> (matching the MLX reference implementation), so SDPA does not provide a significant
> speedup over the manual implementation. Performance varies based on:
> - Host system workload (background apps, thermal state)
> - Prompt length and complexity
> - Specific Apple Silicon chip (M1/M2/M3/M4 variants)
>
> Run `python examples/bench_perf.py --model models/Qwen3-0.6B-fp16` on your system for accurate measurements.

## Testing

```bash
# Install dev dependencies (pytest, ruff) if not already installed
uv sync --extra dev

# Run all tests
pytest tests/ -v

# Run specific module tests
pytest tests/test_attention.py -v

# Format and lint
ruff format . && ruff check .
```

## Model Specifications

**Qwen3-0.6B** (`Qwen/Qwen3-0.6B`):

| Parameter | Value |
|-----------|-------|
| Hidden Size | 1024 |
| Attention Heads | 16 (Query), 8 (Key/Value) |
| Layers | 28 |
| Intermediate Size | 3072 |
| Vocabulary Size | 151,936 |
| Context Length | 40,960 |
| Head Dimension | 128 |

## Acknowledgments

- **Qwen Team**: For the excellent Qwen3 model series
- **[tiny-llm](https://github.com/skyzh/tiny-llm)**: Reference MLX implementation by skyzh for comparison and learning
- **PyTorch Team**: For the MPS backend and torch APIs

## License

MIT License - See [LICENSE](LICENSE) for details.

## Further Reading

- [LEARNING.md](LEARNING.md) - Guided tour through the codebase
- [docs/qwen3.md](docs/qwen3.md) - Qwen3 architecture details
- [docs/torch_mps_api.md](docs/torch_mps_api.md) - PyTorch MPS API reference
