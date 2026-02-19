# Learning Guide: Understanding nano-serve

This guide provides a structured path for understanding how LLM inference works by studying the nano-serve codebase.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Key Concepts](#key-concepts)
3. [Code Reading Path](#code-reading-path)
4. [Exercises](#exercises)
5. [Further Reading](#further-reading)

## Prerequisites

Before diving into the code, you should understand:

- **Basic PyTorch**: Tensors, operations, device placement
- **Transformer Architecture**: High-level understanding of attention, feed-forward networks
- **Python Type Hints**: The codebase uses type annotations throughout

### Recommended Resources

- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Visual guide to transformers
- [PyTorch Basics](https://pytorch.org/tutorials/beginner/basics/intro.html) - Official PyTorch tutorial

## Key Concepts

### 1. RMSNorm (Root Mean Square Layer Normalization)

**What it is**: A normalization technique that divides inputs by their RMS (root mean square) instead of using mean and variance like LayerNorm.

**Why it matters**: RMSNorm is simpler and often works better in transformers. It doesn't center the data (subtract mean), only scales it.

**Formula**:
```
RMSNorm(x) = x / sqrt(mean(x²) + eps) * weight
```

**See**: `src/nano_serve/norm.py`

### 2. RoPE (Rotary Position Embedding)

**What it is**: A way to encode position information into the attention mechanism by rotating query and key vectors in complex space.

**Why it matters**: Unlike absolute position embeddings (which are learned or fixed vectors added to inputs), RoPE:
- Encodes relative positions naturally
- Generalizes to sequences longer than training
- Works well with extrapolation

**Key insight**: By rotating vectors by an angle proportional to their position, the dot product between vectors naturally encodes their relative distance.

**See**: `src/nano_serve/rope.py`

### 3. Grouped Query Attention (GQA)

**What it is**: A middle ground between Multi-Head Attention (MHA) and Multi-Query Attention (MQA):
- MHA: Every query head has its own key/value heads (expensive)
- MQA: All query heads share the same key/value heads (fast but quality loss)
- GQA: Query heads are divided into groups, each group shares key/value heads

**Why it matters**: Reduces memory bandwidth during decoding (fewer KV cache reads) while maintaining quality closer to MHA.

**Qwen3-0.6B**: 16 query heads, 8 key/value heads (2:1 ratio)

**See**: `src/nano_serve/attention.py`

### 4. Static KV Cache

**What it is**: Pre-allocated memory for storing key/value tensors during generation. Instead of concatenating new keys/values each step (which causes memory fragmentation), we write to fixed positions.

**Why it matters**:
- Prevents memory fragmentation from `torch.cat`
- Predictable memory usage
- Faster decoding (no allocation during generation)

**Trade-off**: Uses more memory upfront (allocated for max_seq_len regardless of actual sequence length).

**See**: `src/nano_serve/kv_cache.py`

### 5. SiLU-Gated MLP

**What it is**: A feed-forward network where one projection is passed through SiLU activation and multiplied element-wise with another projection (SwiGLU architecture).

**Formula**:
```
MLP(x) = down_proj(SiLU(gate_proj(x)) * up_proj(x))
```

**See**: `src/nano_serve/mlp.py`

### 6. Float16 Precision on MPS

**What it is**: MPS does not support bfloat16, so model weights are stored in float16. However, several operations must be performed in float32 to avoid precision loss.

**Why it matters**: Float16 has only 10 bits of mantissa (3.3 decimal digits of precision). Operations that accumulate many small values -- like softmax over a 151,936-token vocabulary, or a matmul summing 128 elements per dot product -- can produce significantly wrong results in float16.

**Key rules in this codebase**:
- **Attention (Q@K, softmax, attn@V)**: Upcast to float32 before computation (matching the MLX reference)
- **RMSNorm**: Compute variance and normalization in float32
- **RoPE**: Compute rotations in float32
- **SiLU**: Compute `x * sigmoid(x)` in float32 (sigmoid saturates at extreme values in float16)
- **Sampler**: Always compute softmax on logits in float32

**See**: `src/nano_serve/attention.py`, `src/nano_serve/ops.py`, `src/nano_serve/sampler.py`

## Code Reading Path

Follow this order for optimal understanding:

### Level 0: Foundation (Start Here)

**File**: `src/nano_serve/ops.py`
- Basic operations: linear transformation, SiLU activation
- Understanding: How matrix multiplication works in PyTorch, why SiLU needs float32
- Time: 5 minutes

**File**: `src/nano_serve/norm.py`
- RMSNorm implementation
- Understanding: Normalization without centering
- Time: 10 minutes

### Level 1: Building Blocks

**File**: `src/nano_serve/rope.py`
- Rotary position embedding
- Understanding: How positions are encoded through rotation
- Key functions: `compute_rope_frequencies()`, `apply_rope()`
- Time: 20 minutes

**File**: `src/nano_serve/kv_cache.py`
- Static KV cache management
- Understanding: Pre-allocation strategy, cache updates
- Time: 15 minutes

**File**: `src/nano_serve/sampler.py`
- Sampling strategies: greedy, top-k, top-p
- Understanding: How logits become tokens
- Time: 15 minutes

### Level 2: Core Components

**File**: `src/nano_serve/attention.py`
- Grouped Query Attention implementation
- Understanding: GQA mechanics, causal masking, float32 upcast for precision
- Key functions: `scaled_dot_product_attention_grouped()`, `attention()`
- Time: 30 minutes

**File**: `src/nano_serve/mlp.py`
- Feed-forward network
- Understanding: SwiGLU architecture
- Time: 10 minutes

### Level 3: Assembly

**File**: `src/nano_serve/model.py`
- Full transformer model assembly
- Understanding: How components fit together
- Key functions: `transformer_block()`, `forward()`
- Time: 20 minutes

**File**: `src/nano_serve/loader.py`
- Weight loading from HuggingFace format
- Understanding: Converting safetensors to our format
- Time: 15 minutes

**File**: `src/nano_serve/generate.py`
- Text generation loop
- Understanding: Prefill vs decode phases
- Time: 15 minutes

## Exercises

Try these exercises to deepen your understanding:

### Exercise 1: Modify RoPE

**Task**: Change the RoPE implementation to use a different base frequency (theta).

**Questions**:
- How does increasing theta affect position encoding?
- What happens to generation quality with very large or small theta?

**Hint**: Look at `rope_theta` in the config and how it's used in `rope.py`.

### Exercise 2: Implement Temperature Sampling

**Task**: Add temperature sampling to `src/nano_serve/sampler.py`.

**Naive implementation** (has a precision bug -- can you spot it?):
```python
def temperature_sampler_buggy(temperature: float = 1.0):
    def sampler(logits: torch.Tensor) -> torch.Tensor:
        scaled = logits / temperature
        probs = torch.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
    return sampler
```

**Bug**: The model returns float16 logits. Computing `softmax` on float16 over a 151,936-token vocabulary causes most probabilities to underflow to zero, producing gibberish at temperature >= 0.7. The fix is to upcast to float32 first:

**Correct implementation**:
```python
def temperature_sampler(temperature: float = 1.0):
    def sampler(logits: torch.Tensor) -> torch.Tensor:
        logits_f32 = logits.to(torch.float32)
        scaled = logits_f32 / temperature
        probs = torch.softmax(scaled, dim=-1)
        if probs.device.type == "mps":
            probs = probs.cpu()
        samples = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return samples.to(logits.device)
    return sampler
```

**Questions**:
- What happens when temperature approaches 0?
- What happens when temperature is very large?
- Try running the buggy version at temperature 1.0 -- what do you observe?

### Exercise 3: Compare Attention Outputs

**Task**: Compare the output of manual attention vs SDPA kernel for the same input.

**Steps**:
1. Create a small random input tensor
2. Run through attention with `use_fa_kernel=False`
3. Run through attention with `use_fa_kernel=True`
4. Compare outputs with `torch.allclose()`

**Questions**:
- Are the outputs exactly the same? Why or why not?
- Both paths upcast to float32 before attention -- does this make them closer?
- What happens if you remove the float32 upcast and compare again?

### Exercise 4: Visualize KV Cache

**Task**: Add logging to print the KV cache shape and occupancy during generation.

**Implementation**: Modify `src/nano_serve/generate.py` to print cache state.

**Questions**:
- How does the cache grow during prefill vs decode?
- What's the memory usage pattern?

### Exercise 5: Custom Model Configuration

**Task**: Create a tiny model configuration (smaller than Qwen3-0.6B) for faster experimentation.

**Implementation**: Create a config with:
- hidden_size=256
- num_layers=4
- num_heads=4

**Questions**:
- How much faster is inference?
- How does quality degrade?

## Comparing with Reference ([tiny-llm](https://github.com/skyzh/tiny-llm))

The `tiny-llm/` directory (cloned separately from [github.com/skyzh/tiny-llm](https://github.com/skyzh/tiny-llm)) contains the same model implemented in MLX (Apple's machine learning framework). Compare the implementations:

| Aspect | PyTorch (this repo) | MLX (reference) |
|--------|--------------------|-----------------|
| Device API | `torch.mps` | `mx.metal` |
| Weight dtype | float16 (MPS lacks bfloat16) | bfloat16 |
| Attention precision | Upcast Q/K/V to float32 | Upcast Q/K/V to float32 |
| Matmul | `a @ b` | `mx.matmul(a, b)` |
| Softmax | `torch.softmax(x, dim=-1)` | `mx.softmax(x, axis=-1)` |
| Type casting | `x.to(torch.float16)` | `x.astype(mx.bfloat16)` |
| Synchronization | `torch.mps.synchronize()` | `mx.eval(x)` |
| RNG (sampling) | Move to CPU for `multinomial` | `mx.random.categorical` on GPU |

**Exercise**: Find a function in `tiny-llm/src/tiny_llm_ref/` and compare with the equivalent in `src/nano_serve/`. What are the key differences?

## Further Reading

### Papers

1. **RMSNorm**: [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
2. **RoPE**: [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
3. **GQA**: [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
4. **Qwen3**: [Qwen3 Technical Report](https://qwenlm.github.io/blog/qwen3/)

### Code References

- [MLX Examples](https://github.com/ml-explore/mlx-examples) - Reference LLM implementations
- [llama.cpp](https://github.com/ggerganov/llama.cpp) - Efficient CPU/GPU inference
- [vLLM](https://github.com/vllm-project/vllm) - Production inference engine

## Tips for Learning

1. **Read the tests**: Each module has corresponding tests in `tests/`. They show expected behavior.

2. **Add print statements**: When confused about tensor shapes, add print statements to trace data flow.

3. **Use small configs**: Test with reduced dimensions (smaller hidden_size, fewer layers) for faster iteration.

4. **Compare outputs**: When modifying code, compare outputs before/after to ensure correctness.

5. **Profile memory**: Use `torch.mps.current_allocated_memory()` to understand memory usage patterns.

6. **Check precision**: When output quality seems off, check the dtype of intermediate tensors. Softmax, normalization, and attention score computation should always be in float32 on MPS.

## Questions?

If you get stuck or have questions:
1. Check the test files for usage examples
2. Review the docs/ directory for technical details
3. Look at the reference implementation in [tiny-llm](https://github.com/skyzh/tiny-llm)

Happy learning!
