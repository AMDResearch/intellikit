# Metrix

**GPU Profiling. Decoded.**

Clean, human-readable metrics for AMD GPUs. No more cryptic hardware counters.

## Why Metrix?

Existing GPU profilers have challenges:
- Cryptic hardware counters everywhere
- No clear interpretation
- Inconsistent software quality
- Limited testing

**Metrix** takes a different approach:
- **Clean Python API** with modern design
- **Human-readable metrics** instead of raw counters
- **Unit tested** and reliable
- **23 metrics** across memory, cache, compute, and GPU utilization (availability varies by GPU architecture)
- **Multi-Run Profiling**: Automatic aggregation with min/max/avg statistics
- **Kernel Filtering**: Efficient regex filtering at rocprofv3 level
- **Multiple Output Formats**: Text, JSON, CSV

## Installation

```bash
pip install -e .
```

## Quick Start

```bash
# Profile with all metrics (architecture auto-detected)
metrix ./my_app

# Time only (fast)
metrix --time-only -n 10 ./my_app

# Filter kernels by name
metrix --kernel matmul ./my_app

# Custom metrics
metrix --metrics memory.l2_hit_rate,memory.coalescing_efficiency ./my_app

# Save to JSON
metrix -o results.json ./my_app
```

## Python API

```python
from metrix import Metrix

# Architecture is auto-detected
profiler = Metrix()
results = profiler.profile("./my_app", num_replays=5)

for kernel in results.kernels:
    print(f"{kernel.name}: {kernel.avg_time_us:.2f} μs/dispatch")
    for metric, stats in kernel.metrics.items():
        print(f"  {metric}: {stats.avg:.2f}")
```

`profile(profile=...)` collects the preset's metrics that the detected GPU
supports and warns about the rest. It raises `ValueError` if the preset names
no metric available on that architecture — `compute` on RDNA2 or RDNA3, for
instance.

On gfx1103 (Phoenix / Radeon 780M) *no* counter-based metric is available:
ROCm 7.2.4 ships no hardware-counter definitions for that architecture. Only
the bare `metrix profile <command>` form degrades there, reporting kernel
durations alone; naming a preset or `--metrics` still fails, since nothing
they ask for can be collected.

## Available Metrics

### Compute
- `compute.gpu_utilization` - GPU utilization (%). *RDNA only (gfx1030/gfx1100/gfx1150/gfx1151/gfx1201).*
- `compute.total_flops` - Total floating-point operations performed
- `compute.hbm_gflops` - Compute throughput (GFLOP/s)
- `compute.hbm_arithmetic_intensity` - Ratio of FLOPs to HBM bytes (FLOPs/Byte)
- `compute.l2_arithmetic_intensity` - Ratio of FLOPs to L2 bytes (FLOPs/Byte)
- `compute.l1_arithmetic_intensity` - Ratio of FLOPs to L1 bytes (FLOPs/Byte)
- `compute.wmma_utilization` - Matrix (WMMA) pipeline utilization (%). *gfx1201 only; requires ROCm/rocm-systems#18351 counters.*
- `compute.wmma_insts` - Total wave32 WMMA instructions issued. *gfx1201 only; requires ROCm/rocm-systems#18351 counters.*

### Memory Bandwidth
- `memory.hbm_read_bandwidth` - HBM read bandwidth (GB/s)
- `memory.hbm_write_bandwidth` - HBM write bandwidth (GB/s)
- `memory.hbm_bandwidth_utilization` - % of peak HBM bandwidth
- `memory.bytes_transferred_hbm` - Total bytes through HBM
- `memory.bytes_transferred_l2` - Total bytes through L2 cache
- `memory.bytes_transferred_l1` - Total bytes through L1 cache

> **gfx1201 qualification:** reads and writes use hardware-validated 32-, 64-, 128-,
> and 256-byte request buckets at the L2-to-memory interface (write-size buckets added
> in ROCm/rocm-systems#18351; residual writes are attributed to 32 bytes). Combined
> utilization and total-byte metrics require eight L2 counters, collected in two passes
> within the four-counter hardware limit (with all four write counters co-located in
> one pass). The target must repeat the same workload; mismatched dispatch populations
> are rejected before combining passes. Cache effects, compression, atomics, and
> cache-resident traffic can still make L2-to-memory bytes differ from off-chip traffic.

### Cache Performance
- `memory.l1_hit_rate` - L1 cache hit rate (%)
- `memory.l2_hit_rate` - L2 cache hit rate (%)
- `memory.l2_bandwidth` - L2 cache bandwidth (GB/s)

### Memory Access Patterns
- `memory.coalescing_efficiency` - Memory coalescing efficiency (%)
- `memory.global_load_efficiency` - Global load efficiency (%)
- `memory.global_store_efficiency` - Global store efficiency (%)

### Local Data Share
- `memory.lds_bank_conflicts` - LDS bank conflicts per access
- `memory.lds_bank_conflict_percent` - Active shared-memory access cycles with bank conflicts (%). *gfx1100 and gfx1201 only.*
- `memory.lds_bandwidth` - Achieved shared-memory (LDS) bandwidth (GB/s). *gfx1201 only; requires ROCm/rocm-systems#18351 counters.*

The percentage uses the number of cycles with active shared-memory accesses as its
denominator. Samples with no active shared-memory access cycles are omitted.

### Atomic Operations
- `memory.atomic_latency` - Atomic operation latency (cycles)

## gfx1100

On gfx1100 Metrix offers only the metrics validated on a Radeon Pro W7900:
`compute.gpu_utilization`, `GPUBusy`, `Wavefronts`, `VALUInsts`, `SALUInsts`,
`OccupancyPercent`, `memory.lds_bank_conflicts`, `memory.lds_bank_conflict_percent` and
the VRAM metrics (`memory.hbm_*` and `memory.bytes_transferred_hbm`), which count
L2-to-fabric traffic that the Infinity Cache can serve. Every other metric is
unsupported, with the reason in `counter_defs.yaml`; for the `memory.*` metrics,
`metrix info metric <name>` shows it.
The `memory_cache` profile has none of its metrics here, so Metrix warns and runs it
time-only.

The counters read correctly only at the `profile_standard` perf level (`STABLE_STD` in
amd-smi). Set it before profiling, by amd-smi GPU ID or BDF, and restore `AUTO` after:

```bash
sudo amd-smi set -g <GPU> -l STABLE_STD
# or: echo profile_standard | sudo tee /sys/class/drm/card<N>/device/power_dpm_force_performance_level
```

## CLI Options

Profiling uses the `profile` subcommand (or omit `profile` when the first argument is your app or a flag — Metrix inserts `profile` for you).

```
metrix [--version] <command> ...

metrix profile [options] <target>

  --profile, -p      Metric profile: quick | memory | memory_bandwidth |
                     memory_cache | compute (default: all metrics if omitted)
                     A profile collects the metrics it declares that the
                     detected GPU supports; anything unavailable on that
                     architecture is skipped with a warning. If none of a
                     profile's metrics are available, the run fails and names
                     the architecture.
  --metrics, -m      Comma-separated list of metrics (mutually exclusive with -p / --time-only)
  --time-only        Only collect timing, no hardware counters
  --kernel, -k       Filter kernels by name (regular expression, passed to rocprofv3)
  --num-replays, -n  Replay the application N times and aggregate (default: 10)
  --aggregate        Aggregate metrics by kernel name across replays (default: per-dispatch across runs)
                     A kernel launched several times per replay is reported as
                     one average dispatch: counters and duration are both
                     divided by the launch count, so rates stay per-dispatch.
  --top K            Show only top K slowest kernels
  --output, -o       Output file (.json, .csv, .txt)
  --timeout SECONDS  Profiling timeout in seconds (default: 60)
  --log, -l          Logging level: debug | info | warning | error (default: warning)
  --quiet, -q        Quiet mode
  --no-counters      Omit raw counter values from output

metrix list <metrics|profiles|devices> [--category CAT]

metrix info <metric|profile> <name>
```

Note: GPU architecture is auto-detected using `rocminfo`. If detection fails, Metrix stops with an error instead of guessing: make sure `rocminfo` runs and lists the GPU, or pass the architecture with `Metrix(arch=...)`, or with `--arch` for `metrix list` and `metrix info` (`metrix profile` has no `--arch`).

## Testing

```bash
python3 -m pytest tests/ -v
```

## Requirements

- Python 3.9+
- ROCm 6.x with rocprofv3
- pandas>=1.5.0

## Example

See the [examples directory](examples/) for complete working examples.

```bash
$ metrix ./examples/01_vector_add/vector_add

================================================================================
Metrix: all metrics (12 total)
Target: ./examples/01_vector_add/vector_add
================================================================================

────────────────────────────────────────────────────────────────────────────────
Dispatch #1: vector_add(float*, float const*, float const*, int)
────────────────────────────────────────────────────────────────────────────────
Duration: 7.29 - 7.29 μs (avg=7.29)

MEMORY BANDWIDTH:
  Total HBM Bytes Transferred                   8400896.00 bytes
  HBM Bandwidth Utilization                           1.34 Percent
  HBM Read Bandwidth                                35.47 GB/s
  HBM Write Bandwidth                               35.36 GB/s

MEMORY_PATTERN:
  Memory Coalescing Efficiency                      100.00 Percent
  Global Load Efficiency                             50.00 Percent
  Global Store Efficiency                            25.00 Percent

CACHE PERFORMANCE:
  L1 Cache Hit Rate                                  66.67 Percent
  L2 Cache Bandwidth Utilization                    144.95 Percent
  L2 Cache Hit Rate                                  26.72 Percent

LOCAL DATA SHARE (LDS):
  LDS Bank Conflicts                                  0.00 Conflicts per Access

================================================================================
Profiled 1 dispatch(es)/kernel(s)
================================================================================
```

## License

MIT
