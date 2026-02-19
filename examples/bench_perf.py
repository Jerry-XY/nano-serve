#!/usr/bin/env python3
"""Performance benchmark: manual attention vs SDPA (fa-kernel).

Loads the model once, then runs multiple rounds of generation with both
backends, separated by cooldown intervals. Results are written to
logs/nano_serve_perf.log.

Usage:
    python bench_perf.py --model models/Qwen3-0.6B
    python bench_perf.py --model models/Qwen3-0.6B --rounds 5 --cooldown 30
"""

import argparse
import gc
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch

from nano_serve.generate import generate
from nano_serve.loader import find_model_path, load_config, load_tokenizer, load_weights
from nano_serve.sampler import make_sampler

# ---------------------------------------------------------------------------
# Benchmark prompts (varying lengths to stress both prefill and decode)
# ---------------------------------------------------------------------------
PROMPTS = [
    "What is machine learning?",
    "Explain the difference between a compiler and an interpreter.",
    "Write a short poem about the ocean.",
]


@dataclass
class HardwareInfo:
    """Collected hardware and platform information."""

    chip: str
    gpu_cores: int
    total_ram_gb: float
    perf_cores: int
    efficiency_cores: int
    metal_support: str
    os_version: str
    python_version: str
    torch_version: str


def _sysctl(key: str) -> str:
    """Read a sysctl value (macOS only). Returns empty string on failure."""
    try:
        result = subprocess.run(
            ["sysctl", "-n", key],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except Exception:
        return ""


def _system_profiler_gpu() -> dict[str, str]:
    """Parse GPU info from system_profiler (macOS only)."""
    info: dict[str, str] = {}
    try:
        result = subprocess.run(
            ["system_profiler", "SPDisplaysDataType"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in result.stdout.splitlines():
            line = line.strip()
            if line.startswith("Total Number of Cores:"):
                info["gpu_cores"] = line.split(":", 1)[1].strip()
            elif line.startswith("Metal Support:"):
                info["metal"] = line.split(":", 1)[1].strip()
    except Exception:
        pass
    return info


def collect_hardware_info() -> HardwareInfo:
    """Collect platform hardware information (macOS / Apple Silicon)."""
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or "Unknown"

    ram_bytes = _sysctl("hw.memsize")
    total_ram_gb = int(ram_bytes) / (1024**3) if ram_bytes.isdigit() else 0.0

    perf_cores_str = _sysctl("hw.perflevel0.physicalcpu")
    eff_cores_str = _sysctl("hw.perflevel1.physicalcpu")
    perf_cores = int(perf_cores_str) if perf_cores_str.isdigit() else 0
    eff_cores = int(eff_cores_str) if eff_cores_str.isdigit() else 0

    gpu_info = _system_profiler_gpu()
    gpu_cores_str = gpu_info.get("gpu_cores", "0")
    gpu_cores = int(gpu_cores_str) if gpu_cores_str.isdigit() else 0
    metal_support = gpu_info.get("metal", "Unknown")

    return HardwareInfo(
        chip=chip,
        gpu_cores=gpu_cores,
        total_ram_gb=total_ram_gb,
        perf_cores=perf_cores,
        efficiency_cores=eff_cores,
        metal_support=metal_support,
        os_version=platform.platform(),
        python_version=sys.version.split()[0],
        torch_version=torch.__version__,
    )


def format_bytes(n_bytes: int) -> str:
    """Format byte count to a human-readable string (MB or GB)."""
    if n_bytes >= 1024**3:
        return f"{n_bytes / 1024**3:.2f} GB"
    return f"{n_bytes / 1024**2:.2f} MB"


def compute_model_weight_memory(weights) -> int:
    """Compute total memory of model weight tensors in bytes."""
    total = 0

    def _accumulate(obj: object) -> None:
        nonlocal total
        if isinstance(obj, torch.Tensor):
            total += obj.nelement() * obj.element_size()
        elif hasattr(obj, "__dataclass_fields__"):
            for field_name in obj.__dataclass_fields__:
                _accumulate(getattr(obj, field_name))
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _accumulate(item)

    _accumulate(weights)
    return total


@dataclass
class MemorySnapshot:
    """MPS memory snapshot at a point in time."""

    allocated: int  # torch.mps.current_allocated_memory()
    driver: int  # torch.mps.driver_allocated_memory()


def take_memory_snapshot(device: torch.device) -> MemorySnapshot:
    """Take a snapshot of current MPS memory usage."""
    if device.type == "mps":
        torch.mps.synchronize()
        return MemorySnapshot(
            allocated=torch.mps.current_allocated_memory(),
            driver=torch.mps.driver_allocated_memory(),
        )
    return MemorySnapshot(allocated=0, driver=0)


def get_device() -> torch.device:
    """Select the best available device."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Synchronize the device to ensure all ops have completed."""
    if device.type == "mps":
        torch.mps.synchronize()


def clear_cache(device: torch.device) -> None:
    """Reclaim GPU memory and run garbage collection."""
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def run_single(
    prompt: str,
    weights,
    config,
    tokenizer,
    sampler,
    max_tokens: int,
    use_fa_kernel: bool,
) -> dict:
    """Run one generation and return timing + memory metrics."""
    device = weights.embedding.device

    # Prepare prompt with chat template
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            formatted = prompt
    else:
        formatted = prompt

    prompt_tokens = len(tokenizer.encode(formatted, add_special_tokens=False))
    token_count = [0]

    def on_token(token_id: int, text: str) -> None:
        token_count[0] += 1

    # Memory before generation
    clear_cache(device)
    mem_before = take_memory_snapshot(device)

    sync_device(device)
    t_start = time.perf_counter()

    generate(
        prompt=formatted,
        weights=weights,
        config=config,
        tokenizer=tokenizer,
        sampler=sampler,
        max_tokens=max_tokens,
        on_token=on_token,
        use_fa_kernel=use_fa_kernel,
    )

    sync_device(device)
    t_end = time.perf_counter()

    # Memory after generation (peak proxy -- driver allocated includes all)
    mem_after = take_memory_snapshot(device)

    elapsed = t_end - t_start
    gen_tokens = token_count[0]
    tok_per_sec = gen_tokens / elapsed if elapsed > 0 else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "elapsed_s": elapsed,
        "tok_per_sec": tok_per_sec,
        "mem_allocated_before": mem_before.allocated,
        "mem_allocated_after": mem_after.allocated,
        "mem_driver_before": mem_before.driver,
        "mem_driver_after": mem_after.driver,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark manual attention vs SDPA (fa-kernel)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", type=str, default="models/Qwen3-0.6B")
    parser.add_argument("--max-tokens", type=int, default=200, help="Tokens per run")
    parser.add_argument("--rounds", type=int, default=3, help="Rounds per config")
    parser.add_argument("--cooldown", type=int, default=20, help="Seconds between runs")
    parser.add_argument("--log", type=str, default="logs/nano_serve_perf.log")
    args = parser.parse_args()

    # Ensure log directory exists
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    device = get_device()

    # ---- Collect hardware info --------------------------------------------
    print("Collecting hardware info ...")
    hw = collect_hardware_info()

    # ---- Load model (once) ------------------------------------------------
    print(f"Loading model: {args.model} -> {device}")
    model_path = find_model_path(args.model)
    config = load_config(model_path)
    weights = load_weights(model_path, config, device)
    tokenizer = load_tokenizer(model_path)
    sampler = make_sampler(temperature=0.0)

    # Compute model weight memory
    weight_mem = compute_model_weight_memory(weights)
    mem_after_load = take_memory_snapshot(device)
    mps_recommended = torch.mps.recommended_max_memory() if device.type == "mps" else 0
    print("Model loaded.\n")

    # ---- Header info ------------------------------------------------------
    header_lines = [
        "=" * 72,
        "  nano-serve Performance Benchmark",
        "=" * 72,
        "",
        "  [Platform]",
        f"    Chip            : {hw.chip}",
        f"    CPU Cores       : {hw.perf_cores}P + {hw.efficiency_cores}E",
        f"    GPU Cores       : {hw.gpu_cores}",
        f"    Metal           : {hw.metal_support}",
        f"    Total RAM       : {hw.total_ram_gb:.1f} GB",
        f"    OS              : {hw.os_version}",
        f"    Python          : {hw.python_version}",
        f"    PyTorch         : {hw.torch_version}",
        "",
        "  [Model]",
        f"    Path            : {args.model}",
        f"    Layers          : {config.num_hidden_layers}",
        f"    Hidden Size     : {config.hidden_size}",
        f"    Heads (Q/KV)    : {config.num_attention_heads}/{config.num_key_value_heads}",
        f"    Weight Memory   : {format_bytes(weight_mem)}",
        "",
        "  [Memory]",
        f"    MPS Allocated   : {format_bytes(mem_after_load.allocated)}  (after model load)",
        f"    MPS Driver      : {format_bytes(mem_after_load.driver)}  (after model load)",
        f"    MPS Recommended : {format_bytes(mps_recommended)}  (max budget)",
        "",
        "  [Benchmark Config]",
        f"    Date            : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"    Device          : {device}",
        f"    Rounds          : {args.rounds}",
        f"    Max Tokens      : {args.max_tokens}",
        f"    Cooldown        : {args.cooldown}s between runs",
        f"    Prompts         : {len(PROMPTS)}",
        "",
        "=" * 72,
        "",
    ]

    for line in header_lines:
        print(line)

    # ---- Run benchmarks ---------------------------------------------------
    results: dict[str, list[dict]] = {"manual": [], "sdpa": []}

    configs = [
        ("manual", False),
        ("sdpa", True),
    ]

    run_lines: list[str] = []
    total_runs = args.rounds * len(PROMPTS) * len(configs)
    current_run = 0

    for round_idx in range(1, args.rounds + 1):
        for prompt_idx, prompt in enumerate(PROMPTS):
            for label, use_fa in configs:
                current_run += 1
                tag = f"[{current_run}/{total_runs}]"
                short_prompt = prompt[:40] + ("..." if len(prompt) > 40 else "")
                print(f'{tag} Round {round_idx} | {label:6s} | "{short_prompt}"', end="  ")

                clear_cache(device)
                metrics = run_single(
                    prompt,
                    weights,
                    config,
                    tokenizer,
                    sampler,
                    args.max_tokens,
                    use_fa,
                )
                results[label].append(metrics)

                alloc_str = format_bytes(metrics["mem_allocated_after"])
                line = (
                    f"Round {round_idx:>2} | {label:6s} "
                    f"| ptok={metrics['prompt_tokens']:>4} "
                    f"| gen={metrics['generated_tokens']:>4} "
                    f"| time={metrics['elapsed_s']:>7.2f}s "
                    f"| speed={metrics['tok_per_sec']:>7.2f} tok/s "
                    f"| alloc={alloc_str:>10s} "
                    f'| "{short_prompt}"'
                )
                run_lines.append(line)
                print(
                    f"-> {metrics['tok_per_sec']:.2f} tok/s  "
                    f"({metrics['elapsed_s']:.2f}s, "
                    f"alloc={format_bytes(metrics['mem_allocated_after'])})"
                )

                # Cooldown (skip after last run)
                if current_run < total_runs:
                    print(f"     Cooling down {args.cooldown}s ...")
                    time.sleep(args.cooldown)

    # ---- Compute summary --------------------------------------------------
    summary_lines: list[str] = []
    summary_lines.append("")
    summary_lines.append("-" * 72)
    summary_lines.append("  DETAILED RESULTS")
    summary_lines.append("-" * 72)
    for line in run_lines:
        summary_lines.append(f"  {line}")

    summary_lines.append("")
    summary_lines.append("-" * 72)
    summary_lines.append("  SUMMARY")
    summary_lines.append("-" * 72)

    for label in ["manual", "sdpa"]:
        data = results[label]
        if not data:
            continue
        speeds = [d["tok_per_sec"] for d in data]
        times = [d["elapsed_s"] for d in data]
        tokens = [d["generated_tokens"] for d in data]
        mem_allocs = [d["mem_allocated_after"] for d in data]
        mem_drivers = [d["mem_driver_after"] for d in data]
        avg_speed = sum(speeds) / len(speeds)
        min_speed = min(speeds)
        max_speed = max(speeds)
        avg_time = sum(times) / len(times)
        total_tok = sum(tokens)
        peak_alloc = max(mem_allocs)
        peak_driver = max(mem_drivers)

        summary_lines.append(
            f"  {label:6s}:  avg={avg_speed:>7.2f} tok/s  "
            f"min={min_speed:>7.2f}  max={max_speed:>7.2f}  "
            f"avg_time={avg_time:>6.2f}s  total_tokens={total_tok}"
        )
        summary_lines.append(
            f"           peak_alloc={format_bytes(peak_alloc):>10s}  "
            f"peak_driver={format_bytes(peak_driver):>10s}"
        )

    # Speedup
    avg_manual = sum(d["tok_per_sec"] for d in results["manual"]) / len(results["manual"])
    avg_sdpa = sum(d["tok_per_sec"] for d in results["sdpa"]) / len(results["sdpa"])
    speedup = (avg_sdpa - avg_manual) / avg_manual * 100

    summary_lines.append("")
    summary_lines.append(f"  Speedup (SDPA vs Manual): {speedup:+.1f}%")
    summary_lines.append(f"  Manual avg: {avg_manual:.2f} tok/s  |  SDPA avg: {avg_sdpa:.2f} tok/s")

    # Final memory state
    clear_cache(device)
    mem_final = take_memory_snapshot(device)
    summary_lines.append("")
    summary_lines.append("-" * 72)
    summary_lines.append("  MEMORY SUMMARY")
    summary_lines.append("-" * 72)
    summary_lines.append(f"  Model weight tensors : {format_bytes(weight_mem)}")
    summary_lines.append(f"  MPS allocated (load) : {format_bytes(mem_after_load.allocated)}")
    summary_lines.append(f"  MPS driver    (load) : {format_bytes(mem_after_load.driver)}")
    summary_lines.append(f"  MPS allocated (final): {format_bytes(mem_final.allocated)}")
    summary_lines.append(f"  MPS driver    (final): {format_bytes(mem_final.driver)}")
    summary_lines.append(f"  MPS recommended max  : {format_bytes(mps_recommended)}")

    summary_lines.append("")
    summary_lines.append("=" * 72)

    # Print to stdout
    for line in summary_lines:
        print(line)

    # Write full log
    with open(log_path, "w") as f:
        for line in header_lines:
            f.write(line + "\n")
        for line in summary_lines:
            f.write(line + "\n")

    print(f"\nLog saved to: {log_path}")


if __name__ == "__main__":
    main()
