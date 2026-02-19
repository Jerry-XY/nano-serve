# Qwen3-0.6B Model Architecture Technical Documentation

> Source: [HuggingFace Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

## 1. Model Overview

Qwen3-0.6B is a small-scale dense decoder-only Transformer model from the Alibaba Qwen series, optimized for edge-device deployment.

| Property | Value |
|----------|-------|
| Architecture | Dense Decoder-only Transformer |
| Total Parameters | ~637M |
| Training dtype | bfloat16 |
| Inference dtype | bfloat16 |
| Vocabulary Size | 151,936 |
| Max Context Length | 40,960 (extendable to 128K+) |

## 2. Core Architecture Parameters

### 2.1 Transformer Structure

```json
{
  "hidden_size": 1024,
  "num_hidden_layers": 28,
  "num_attention_heads": 16,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "intermediate_size": 3072
}
```

| Parameter | Value | Description |
|-----------|-------|-------------|
| `hidden_size` | 1024 | Hidden dimension of the model |
| `num_hidden_layers` | 28 | Number of Transformer blocks |
| `num_attention_heads` | 16 | Number of query attention heads |
| `num_key_value_heads` | 8 | Number of key/value heads (GQA) |
| `head_dim` | 128 | Per-head dimension (explicitly set to 128 in config) |
| `intermediate_size` | 3072 | FFN intermediate dimension (~3x hidden_size) |

### 2.2 GQA (Grouped Query Attention) Configuration

- **Q heads**: 16
- **KV heads**: 8
- **Group ratio**: 2:1 (every 2 query heads share 1 KV group)
- **Memory savings**: ~50% reduction in KV cache memory

GQA implementation approaches:
```python
# KV heads must be expanded to match the number of Q heads
# Approach 1: repeat_interleave (copies data)
k = k.repeat_interleave(num_q_heads // num_kv_heads, dim=2)
v = v.repeat_interleave(num_q_heads // num_kv_heads, dim=2)

# Approach 2: expand + reshape (broadcast, no actual copy)
k = k.unsqueeze(3).expand(-1, -1, -1, 2, -1).reshape(batch, seq, 16, head_dim)
```

## 3. Positional Encoding and Attention

### 3.1 RoPE Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `rope_theta` | 1,000,000.0 (1e6) | RoPE base frequency |
| `max_position_embeddings` | 40960 | Maximum position encoding length |
| `rope_scaling` | null | No scaling (base version) |

**Long-context extension**: Although the base configuration is 40960, Qwen3 supports extension to 128K+ via YaRN/NTK methods.

### 3.2 Other Attention Configuration

```json
{
  "attention_bias": false,
  "attention_dropout": 0.0,
  "sliding_window": null,
  "use_sliding_window": false,
  "max_window_layers": 28
}
```

- **No attention bias**: Q/K/V projections do not use bias terms
- **No dropout**: Dropout is 0 during inference
- **Global attention**: No sliding window (all 28 layers use global attention)

## 4. Normalization Configuration

### 4.1 RMSNorm

```json
{
  "rms_norm_eps": 1e-06
}
```

**Application points**:
1. Input LayerNorm (before each Transformer block)
2. Post-Attention LayerNorm (after attention)
3. Q/K Norm (inside attention, Qwen3-specific)
4. Final LayerNorm (before model output)

**RMSNorm formula**:
```python
rms_norm(x) = x * weight * rsqrt(mean(x^2, dim=-1, keepdim=True) + eps)
```

**Numerical stability notes**:
- eps = 1e-6 may not be sufficiently stable under bfloat16
- Recommended: compute variance in float32, then cast back to bfloat16

### 4.2 Q/K Norm (Qwen3-specific)

Qwen3 applies additional RMSNorm after Q/K projection, before RoPE:

```
Q = q_proj(hidden)
Q = q_norm(Q)  # <- additional normalization
Q = apply_rope(Q)

K = k_proj(hidden)
K = k_norm(K)  # <- additional normalization
K = apply_rope(K)
```

Purpose: stabilizes training for large models; also benefits the 0.6B variant.

## 5. FFN (MLP) Configuration

### 5.1 SwiGLU Structure

```json
{
  "hidden_act": "silu"
}
```

**FFN computation**:
```python
# Three projection matrices
gate_proj: (hidden_size, intermediate_size)  # Gate projection
up_proj:   (hidden_size, intermediate_size)  # Up projection
down_proj: (intermediate_size, hidden_size)  # Down projection

# Forward pass
ffn_output = down_proj( silu(gate_proj(x)) * up_proj(x) )
```

**Shape details**:
- gate_proj / up_proj: [1024, 3072]
- down_proj: [3072, 1024]

### 5.2 Activation Function

- **SiLU** (Swish): `silu(x) = x * sigmoid(x)`
- **Gating mechanism**: Element-wise product of gate and up projections implements gating

## 6. Embeddings and Output Head

### 6.1 Token Embedding

```json
{
  "vocab_size": 151936,
  "tie_word_embeddings": true
}
```

| Property | Value | Description |
|----------|-------|-------------|
| Vocabulary size | 151,936 | Qwen3Tokenizer multilingual vocabulary |
| BOS token | 151643 | Beginning-of-sequence token |
| EOS token | 151645 | End-of-sequence token |

### 6.2 Tied Embeddings

`tie_word_embeddings: true` means:
- `embed_tokens.weight` and `lm_head.weight` **share the same parameters**
- Parameter savings: ~151936 * 1024 * 2 bytes ~ 300MB
- Implementation:
```python
# Embedding layer
embedding = embed_tokens(input_ids)  # [batch, seq] -> [batch, seq, 1024]

# lm_head (via transposed embedding weight)
logits = embedding @ embed_tokens.weight.T  # [batch, seq, 1024] @ [1024, 151936]
```

## 7. Weight Loading Mapping

Mapping from HuggingFace safetensors weight names to internal implementation:

| HuggingFace Name | Internal Module | Shape |
|------------------|-----------------|-------|
| `model.embed_tokens.weight` | embedding | [151936, 1024] |
| `model.layers.{i}.input_layernorm.weight` | input_norm | [1024] |
| `model.layers.{i}.post_attention_layernorm.weight` | post_attention_norm | [1024] |
| `model.layers.{i}.self_attn.q_proj.weight` | attention.q_proj | [1024, 2048] (16*128) |
| `model.layers.{i}.self_attn.k_proj.weight` | attention.k_proj | [1024, 1024] (8*128) |
| `model.layers.{i}.self_attn.v_proj.weight` | attention.v_proj | [1024, 1024] (8*128) |
| `model.layers.{i}.self_attn.o_proj.weight` | attention.o_proj | [2048, 1024] (16*128, 1024) |
| `model.layers.{i}.self_attn.q_norm.weight` | attention.q_norm | [128] or [1024] |
| `model.layers.{i}.self_attn.k_norm.weight` | attention.k_norm | [128] or [1024] |
| `model.layers.{i}.mlp.gate_proj.weight` | mlp.gate_proj | [1024, 3072] |
| `model.layers.{i}.mlp.up_proj.weight` | mlp.up_proj | [1024, 3072] |
| `model.layers.{i}.mlp.down_proj.weight` | mlp.down_proj | [3072, 1024] |
| `model.norm.weight` | final_norm | [1024] |

**Note on K/V projection shapes**:
- Q: [hidden_size, num_q_heads * head_dim] = [1024, 16*128] = [1024, 2048]
- K/V: [hidden_size, num_kv_heads * head_dim] = [1024, 8*128] = [1024, 1024]

## 8. Memory Footprint Estimation

Calculated for bfloat16 inference:

| Component | Formula | Memory (approx.) |
|-----------|---------|-------------------|
| Model weights | ~637M params * 2 bytes | ~1.2 GB |
| KV Cache (batch=1, seq=4096) | 2 * 28 * 4096 * 8 * 128 * 2 bytes | ~3.5 MB |
| Activations (peak) | batch * seq * hidden * layers | Variable |
| **Total** | - | **~1.3 GB** |

## 9. Key Implementation Notes

### 9.1 MPS Backend Considerations

1. **Native bfloat16**: MPS fully supports bfloat16; weights are loaded in their native dtype
2. **Q/K Norm precision**: Recommended to compute in float32 to avoid numerical instability under bfloat16
3. **GQA broadcast**: Use `expand` instead of `repeat_interleave` to save memory

### 9.2 Numerical Stability

```python
# Recommended RMSNorm implementation
def rms_norm(x, weight, eps=1e-6):
    # x: [..., hidden_size]
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x_norm = x * torch.rsqrt(variance + eps)
    return (weight * x_norm).to(x.dtype)
```

## References

- [Qwen3 Technical Report](https://qwenlm.github.io/blog/qwen3/)
- [HuggingFace Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Qwen3 GitHub](https://github.com/QwenLM/Qwen3)
