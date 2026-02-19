# PyTorch MPS (Metal Performance Shaders) Backend API Reference

## Overview

MPS (Metal Performance Shaders) is PyTorch's GPU acceleration backend for Apple Silicon (M1/M2/M3/M4). This document summarizes the commonly used MPS APIs for single-machine deployment scenarios.

**System Requirements:**
- macOS 12.3 or later
- Apple Silicon Mac (M1/M2/M3/M4) or Mac with AMD GPU
- PyTorch 1.12+ (2.0+ recommended)

---

## 1. Backend Availability Check (`torch.backends.mps`)

```python
import torch

# Check if PyTorch was compiled with MPS support
torch.backends.mps.is_built()      # Returns bool

# Check if MPS is available on the current system
# Requires: Apple Silicon + macOS 12.3+ + PyTorch MPS build support
torch.backends.mps.is_available()  # Returns bool
```

**Usage pattern:**
```python
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
```

---

## 2. Core Device Operations (`torch.mps`)

### 2.1 Device Management

| Function | Description |
|----------|-------------|
| `torch.mps.device_count()` | Returns the number of available MPS devices (typically 0 or 1) |
| `torch.mps.current_device()` | Returns the index of the current default MPS device (typically 0) |
| `torch.mps.set_device(device)` | Sets the current MPS device (rarely needed — MPS has only one device) |

```python
# Get device count
count = torch.mps.device_count()  # Usually 1 on Apple Silicon

# Get current device
current = torch.mps.current_device()  # Usually 0

# Set device (rarely needed)
torch.mps.set_device(0)
```

### 2.2 Memory Management

| Function | Description |
|----------|-------------|
| `torch.mps.empty_cache()` | Releases MPS cached memory back to the system |

```python
# Release cache after deleting large tensors
import torch

device = torch.device("mps")
x = torch.randn(10000, 10000, device=device)
del x
torch.mps.empty_cache()  # Force release GPU memory
```

### 2.3 Synchronization

| Function | Description |
|----------|-------------|
| `torch.mps.synchronize()` | Waits for all kernels in all MPS streams to complete |

```python
# For precise timing
import time

x = torch.randn(1000, 1000, device="mps")
torch.mps.synchronize()  # Ensure previous operations are complete
start = time.time()
result = x @ x.T
torch.mps.synchronize()  # Wait for matrix multiplication to finish
elapsed = time.time() - start
```

---

## 3. Random Number Generation Control

| Function | Description |
|----------|-------------|
| `torch.mps.manual_seed(seed)` | Sets the seed for MPS random number generator |
| `torch.mps.seed()` | Sets the seed to a random value |
| `torch.mps.get_rng_state()` | Returns the current RNG state (as a Tensor) |
| `torch.mps.set_rng_state(state)` | Restores a previously saved RNG state |

```python
# Set seed for reproducibility
torch.mps.manual_seed(42)

# Save and restore RNG state
rng_state = torch.mps.get_rng_state()
# ... perform some random operations ...
torch.mps.set_rng_state(rng_state)  # Restore to previous state
```

---

## 4. Tensor and Model Operations

### 4.1 Creating MPS Tensors

```python
device = torch.device("mps")

# Create directly on MPS
x = torch.ones(5, device=device)
y = torch.randn(3, 3, device="mps")
z = torch.zeros_like(x)

# Move from CPU tensor
cpu_tensor = torch.randn(5, 5)
mps_tensor = cpu_tensor.to("mps")
mps_tensor = cpu_tensor.to(device)
```

### 4.2 Model Migration

```python
model = MyNeuralNetwork()
model.to("mps")  # Move model parameters and buffers to MPS

# Or
device = torch.device("mps")
model = model.to(device)

# Inference example
input_tensor = torch.randn(1, 3, 224, 224, device="mps")
output = model(input_tensor)
```

---

## 5. Common Code Templates

### 5.1 Universal Device Selection Pattern

```python
import torch

# Automatically select the best available device
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

device = get_device()
print(f"Using device: {device}")
```

### 5.2 Training Loop Template

```python
import torch
import torch.nn as nn

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = MyModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Set random seed
torch.mps.manual_seed(42)

for epoch in range(num_epochs):
    for batch_idx, (data, target) in enumerate(dataloader):
        # Move data to MPS
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

    # Optionally clear cache after each epoch
    torch.mps.empty_cache()
```

### 5.3 Memory Monitoring Pattern

```python
import torch

def mps_memory_stats():
    """Print MPS memory usage information (if available)."""
    if torch.backends.mps.is_available():
        # Force synchronization to ensure accurate statistics
        torch.mps.synchronize()
        # Note: MPS does not have detailed memory statistics APIs like CUDA
        # Use system-level tools for monitoring
        print("MPS device in use")

# Usage example
mps_memory_stats()
# ... perform operations ...
torch.mps.empty_cache()
mps_memory_stats()
```

---

## 6. Known Limitations (2025)

| Feature | MPS Support Status | Notes |
|---------|-------------------|-------|
| `torch.compile` | Early stage | Limited Inductor support; most users rely on eager mode |
| Float64 (double precision) | Not supported | Raises runtime error or silently falls back to CPU |
| FlashAttention | No native support | Uses Apple's SDPA implementation; lacks FA2/FA3 optimizations |
| FP8/FP4 | Emulated only | No native hardware support; FP8 is upcast to BF16 |
| Distributed training | Limited | No NCCL equivalent; multi-GPU Mac setups are constrained |

---

## 7. Troubleshooting

### 7.1 Diagnostics

```python
# Detailed diagnostics
print(f"PyTorch built with MPS: {torch.backends.mps.is_built()}")
print(f"MPS available: {torch.backends.mps.is_available()}")

if torch.backends.mps.is_available():
    print(f"MPS device count: {torch.mps.device_count()}")
    print(f"Current MPS device: {torch.mps.current_device()}")
```

### 7.2 Common Errors

**Error: `RuntimeError: MPS backend out of memory`**
```python
# Solution: reduce batch size or clear cache
torch.mps.empty_cache()
```

**Error: `TypeError: float64 not supported on MPS`**
```python
# Solution: convert to float32
x = x.float()  # Or specify dtype=torch.float32 at creation time
```

---

## 8. References

- [PyTorch MPS Official Documentation](https://pytorch.org/docs/stable/mps.html)
- [PyTorch Backends Documentation](https://pytorch.org/docs/stable/backends.html)
- [Apple Metal PyTorch Guide](https://developer.apple.com/metal/pytorch/)
- [MPS Backend Notes](https://pytorch.org/docs/stable/notes/mps.html)
- [GitHub Issues - module: mps](https://github.com/pytorch/pytorch/issues?q=is%3Aissue+is%3Aopen+module%3A+mps)

---

## 9. API Quick Reference

```python
# Availability check
torch.backends.mps.is_built()
torch.backends.mps.is_available()

# Device management
torch.mps.device_count()
torch.mps.current_device()
torch.mps.set_device(device)

# Memory management
torch.mps.empty_cache()

# Synchronization
torch.mps.synchronize()

# Random number control
torch.mps.manual_seed(seed)
torch.mps.seed()
torch.mps.get_rng_state()
torch.mps.set_rng_state(state)

# Device creation
torch.device("mps")  # or "mps:0"
```

---

*Last updated: 2025*
*Applicable PyTorch version: 2.0+*
