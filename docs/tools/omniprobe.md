---
myst:
    html_meta:
        "description": "Omniprobe detects uncoalesced global memory accesses and LDS bank conflicts at source level in AMD GPU kernels, and reports which basic blocks execute with ROCm."
        "keywords": "Omniprobe, AMD GPU, ROCm, memory coalescing, bank conflicts, basic block, ISA timing, cache lines, HIP"
---

# Omniprobe

Omniprobe finds the memory accesses that waste bandwidth, at source level, and counts exactly how often each basic block of a kernel executes.

It answers a question raw counters cannot: *which source line* caused the wasted traffic. Where a bandwidth metric tells you a kernel moved more bytes than it needed to, Omniprobe attributes the excess to a `file:line:column` and tells you how many extra cache lines that access cost.

## Requirements

Omniprobe is a **separate tool** that this package drives — it is not a pip dependency, and installing the package does not install it.

- Python >= 3.10
- ROCm 7.0+ and a supported AMD GPU
- `<prefix>/omniprobe/bin` of an Omniprobe install on `PATH`. The package finds the instrumentation plugins and Omniprobe's Python API from the `omniprobe` executable there; `PYTHONPATH` is not needed. To build and install Omniprobe, see [Install Omniprobe](../getting-started/installing-omniprobe.md).
- `rocminfo` on `PATH` (or `$ROCM_PATH/bin`), to detect the GPU architecture

`omniprobe-ik check` reports whether all of this is in place, and whether Omniprobe and the `hipcc` on `PATH` use the same ROCm.

The package wraps the existing installation through a subprocess. It does not bundle or build Omniprobe's C++ components.

## Installation

```bash
# From the IntelliKit monorepo root (editable install)
pip install -e omniprobe/

# Or from Git
pip install "git+https://github.com/AMDResearch/intellikit.git#subdirectory=omniprobe"
```

The Python package is named `omniprobe-ik` and imports as `omniprobe_ik`, to avoid colliding with upstream Omniprobe's own `omniprobe` namespace. The CLI is `omniprobe-ik` for the same reason — `omniprobe` remains the upstream command.

## Quick start

Omniprobe analyzes only kernels that were compiled with its instrumentation plugin, so the first step is always a build with the right flags (see [Compiling for Omniprobe](#compiling-for-omniprobe)):

```bash
hipcc -g -O2 $(omniprobe-ik flags memory) my_gpu_app.hip -o my_gpu_app
```

The following example then analyses the application and prints the accesses that cost the most excess cache lines.

```python
from omniprobe_ik import Omniprobe

probe = Omniprobe()
result = probe.analyze_memory("./my_gpu_app")

for kernel in result.kernels:
    worst = sorted(kernel.accesses, key=lambda a: a.excess_cache_lines, reverse=True)
    for access in worst[:5]:
        print(f"{access.source_file}:{access.line}:{access.column}")
        print(f"  {access.excess_cache_lines} excess cache lines, "
              f"{access.bank_conflicts} bank conflicts")
```

## What you get

Omniprobe exposes two analyses.

| Analysis | Method | Detects |
|----------|--------|---------|
| **Memory** | `analyze_memory` | Uncoalesced global accesses, LDS bank conflicts, excess cache lines |
| **Basic blocks** | `analyze_basic_blocks` | Exact per-block execution counts (`wave_visits`, `active_lanes`) with source lines; no timing |

Memory analysis reports these fields per access site:

| Field | Description |
|-------|-------------|
| `excess_cache_lines` | Cache lines fetched beyond what the access needed |
| `bank_conflicts` | LDS bank conflicts observed at this access |
| `memory_space` | Which memory space the access targets |
| `access_type` | Read or write |
| `execution_count` | Number of times the access executed |

**Basic-block analysis counts; it does not time.** Each block reports `wave_visits` (wave entries) and `active_lanes` (lanes summed over those entries; `active_lanes / wave_visits` is the mean occupancy, so a low value means divergence), with its source line. The counts are exact (checked against hand-computed values in `test_basic_blocks.py`). For where time goes use Metrix kernel timing or Linex per-line cycles.

## Reading the results

These definitions are pinned by `omniprobe/tests/integration/test_calibration.py`, which checks
them against closed-form expectations on real hardware. Every number is a **total over the
dispatch**, keyed by source location, memory space and access type (a load and a store on the same
line are separate entries; Omniprobe may also split one location into several entries, so sum
them).

| Field | Meaning |
|-------|---------|
| `execution_count` | Wave executions of the instrumented instruction (one per wave each time it runs) |
| `excess_cache_lines` | Global only. Cache lines touched beyond the minimum the active lanes needed: per wave execution, `ceil(active_lanes × access_bytes / line)` lines are needed and the distinct lines actually touched are counted |
| `bank_conflicts` | LDS only. Extra serialized cycles from bank conflicts: 32 banks of 4 bytes, a 64-lane wave checked as two halves of 32 lanes (8-byte accesses: four groups of 16; 16-byte: eight of 8); each group costs `ways − 1`, where `ways` is the largest number of distinct dwords mapped to one bank. Lanes reading the same dword (broadcast) cost nothing |

Worked values on gfx90a (128-byte lines), 4-byte accesses, 64 active lanes, **per wave execution**:

| Lane stride (floats) | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| global `excess_cache_lines` | 0 | 2 | 6 | 14 | 30 | 62 | 62 |
| LDS `bank_conflicts` | 0 | 2 | 6 | 14 | 30 | 62 | 62 |

An LDS stride of 33 (a padded tile) gives 0 conflicts.

To rank findings, divide by `execution_count`. `excess_cache_lines / execution_count` is the
wasted lines per wave execution: 0 is perfectly coalesced and 62 is the worst case (every lane on
its own line). The raw total ranks sites by how much bandwidth they waste overall, so use it to
choose what to fix first.

### Excess lines versus DRAM traffic

Excess cache lines are fetched into L2; they become DRAM (HBM) traffic only when L2 cannot keep
them until they are reused. In an HBM-bound kernel whose wasted lines stay in L2, making the access
contiguous may change little. Judge a fix by HBM bytes and kernel time before and after (Metrix
`memory.bytes_transferred_hbm`, `memory.hbm_read_bandwidth`, kernel duration), not by excess lines
alone. Loads of index arrays are memory traffic too.

### Kernels that ran without instrumentation

If some dispatched kernels have no instrumented clone (their file was built without the plugin, or
one of the cases below), Omniprobe still runs them, uninstrumented, and they are simply absent from
the results. The wrapper reads Omniprobe's log and lists them in `result.uninstrumented_kernels`;
`summarize_memory`, the MCP tools and the CLI turn that into a warning. `None` means the log could
not be read, not that nothing was missed. The HIP runtime's own helper kernels (`__amd_rocclr_*`)
are never instrumented and are not listed.

### What Omniprobe cannot see

- **Scratch (private) and constant accesses.** Memory analysis covers global and LDS accesses.
- **Generic (flat) accesses whose wave spans address spaces.** Every access at `-O0`, and every
  access through a pointer loaded from memory (for example `float* p = table[k]; p[i]`), is a
  generic (flat) access. Omniprobe e807927 and later classify these per wave at run time and analyze
  them as global or LDS; measured on gfx90a with 22c4d95, a `-O0` build reports the same strided
  access (30 excess lines per wave execution) as `-O2`, and a load through a table pointer is
  analyzed as global. A wave whose lanes point into different address spaces is counted per kernel
  in `unanalyzed_flat_accesses` and not analyzed; `summarize_memory` warns with the counts. A binary
  instrumented by an older Omniprobe counts all its flat accesses there.
- **Code built without `-g`.** Memory analysis matches each access to its instruction through
  the source line; without debug information no access can be matched and all are dropped.
  Omniprobe counts them per kernel (`unattributed_accesses`, Omniprobe 821ba07 and later), and
  `summarize_memory` warns with the counts. Build with `-g`. A kernel built with `-g` can still
  have a few (measured with 22c4d95: one per wave in a kernel loading two pointers from a table);
  the warning then says that `-g` is not missing.
- **Kernels excluded by the kernel filter** run uninstrumented. A filter that matches none of the
  dispatched kernels raises `KernelFilterMatchedNothingError`, listing the kernels that ran.
- **Architectures without a cache-line size in Omniprobe's table** (gfx906/908: 64 bytes;
  gfx90a/940/941/942/950: 128 bytes). On any other architecture, global cache-line analysis is
  skipped and only LDS analysis remains. The LDS bank model is measured on gfx90a (CDNA1–3 model)
  and gfx950 (CDNA4 model); gfx908 and gfx942 use the gfx90a model unmeasured, with the access
  class taken from the IR access size, and so does any other architecture (Omniprobe fb26461).

## Compiling for Omniprobe

Omniprobe instruments kernels at compile time. An LLVM pass plugin clones every kernel and injects data-collection calls into the clone; at run time Omniprobe swaps the clone in. A kernel compiled without the plugin has no clone, so Omniprobe has nothing to observe: it exits successfully and reports no kernels. `analyze_memory` and `analyze_basic_blocks` turn that case into a `NoInstrumentedKernelsError` that explains the fix, rather than returning an empty result.

Each analysis needs its own plugin, so memory and basic-block analysis need separate builds:

| Analysis | Plugin passed with `-fpass-plugin=` |
|----------|-------------------------------------|
| Memory | `libAMDGCNSubmitAddressMessages-rocm.so` |
| Basic blocks | `libAMDGCNSubmitBBStart-rocm.so` |

The plugins live in `lib/plugins/` of the Omniprobe build or install tree. `instrumentation_flags` locates them next to the `omniprobe` executable on `PATH` (or in `OMNIPROBE_PLUGIN_DIR`) and returns the flag set: `-fpass-plugin=<plugin>` and `--offload-arch=<gfx arch>`, detected with `rocminfo` unless given.

```python
from omniprobe_ik import instrumentation_flags

instrumentation_flags("memory")
# ['-fpass-plugin=/opt/omniprobe/lib/plugins/libAMDGCNSubmitAddressMessages-rocm.so',
#  '--offload-arch=gfx90a']
```

From a shell, `omniprobe-ik flags memory` or `omniprobe-ik flags basic-blocks` prints the same flags.

### Relocatable device code (`-fgpu-rdc`)

Instrumentation does **not** need `-fgpu-rdc`.
Add the flags to the application's existing device-compile flags and keep its build mode. Measured
on gfx90a with Omniprobe `13ca707`:

| Build mode | Result |
|------------|--------|
| Without `-fgpu-rdc` (one-step or separate compile and link) | Every kernel is matched, including `static` and anonymous-namespace kernels and kernels in other translation units |
| With `-fgpu-rdc`, one translation unit | Works; internal-linkage kernels are named `<name> [clone .intern] [clone .<hash>]` and are instrumented and attributed (Omniprobe 75ef62b) |
| With `-fgpu-rdc`, two or more translation units | Every kernel is matched, as without RDC (Omniprobe 3003058 and later; older versions fail to link with `duplicate symbol: __hip_cuid_...`) |

If an application must build with RDC, use `instrumentation_flags(..., rdc=True)` or
`omniprobe-ik flags --rdc` and pass `-fgpu-rdc` to the link step as well.

### Adding `-g`

Both analyses attribute their findings to source locations, and memory analysis needs debug
information to match accesses at all. Measured with Omniprobe `13ca707`:

| Build | Memory analysis | `source_file` / `line` / `column` |
|-------|-----------------|-----------------------------------|
| **With `-g`** | Correct | Real file path, line, and column |
| **Without `-g`** | **No accesses**: every global access is dropped and counted in `unattributed_accesses`; `summarize_memory` warns | — |

Always compile with `-g`.

## Other analyzers and bespoke handlers

`run_analyzer(analyzer, command, ...)` (CLI `omniprobe-ik run`, MCP `run_analyzer`) runs any Omniprobe
analyzer — `Heatmap`, `AddressLogger`, `BasicBlockLogger`, `MemoryAnalysis`, `BasicBlockAnalysis` —
or a message handler you wrote (a `.so` plugin or a `.py` module), and returns everything it
produced: `output` for JSON formats, `stdout` for what the application and handlers printed, and
`stderr` for Omniprobe's own messages (`log` joins the two). `analyze_heatmap`, `log_addresses` and
`log_basic_blocks` parse the first three into typed results.

A **bespoke handler** is a C++ class derived from `dh_comms::message_handler_base` with
`handle(message)` (return `true` if it consumed the message) and `report()` (called once per
dispatch), exported through `extern "C" getMessageHandlers(kernel, dispatch_id, handlers)`. Address
messages (`user_type == address`) carry one 64-bit address per active lane; `user_data` packs the
access kind (bits 0–1), address space (bits 2–5) and size in bytes (bits 6 and up). Build it with
`hipcc` against Omniprobe's `include/dh_comms` headers: `handler_build_flags()` /
`omniprobe-ik handler-flags` give the command. `omniprobe/examples/04_custom_handler/` is a
complete handler with a test against hand-computed counts; test any handler that way before using
it on a real application. `omniprobe/examples/05_cmake_app/` shows instrumenting a CMake project.

A **Python handler** (Omniprobe 13ca707 and later; per-wave calls b9492cd and later) is the quicker
path. Pass the module's path as the analyzer (`omniprobe-ik run ./h.py ./app`,
`run_analyzer("h.py", "./app")`, or `python_handler=`); it runs through Omniprobe's `PythonHandler`
on a memory build. One interpreter serves the whole process, so module state persists across
dispatches; calls never overlap. The module defines at least one of the message functions:

| Function | Called | `msg` keys (all also have `kernel`, `dispatch_id`, `kernel_dispatch`) |
|---|---|---|
| `handleAddressWave(msg)` | once per wave-level memory instruction | `addresses` (one int per active lane), `lanes`, `exec`, `access_type` (`"read"`, `"write"`, `"readwrite"`), `memory_space` (`"global"`, `"shared"`, `"constant"`, `"scratch"`, `"flat"`, `"gds"`), `access_size` (bytes), `source_file`, `line`, `column`, `block_idx`, `wave_num`, `cu_id`, `se_id`, `xcc_id`, `timestamp` (`s_memtime` ticks) |
| `handleAddressMessage(msg)` | once per active lane | `address` |
| `handleTimeMessage(msg)` | per time-interval message | the wave keys, `start`, `stop`, `elapsed_time`, `block_id` |
| `handleReport(msg)` | once per dispatch, optional | — |

| | Python handler | C++ handler |
|---|---|---|
| Per-message data | the fields above | the same, from the wave header and the lane addresses |
| Kernel-argument loads | `memory_space == "constant"` | filter on address space |
| Cost | ~10 µs per call (per wave with `handleAddressWave`, per lane with `handleAddressMessage`): narrow with `-k`/`-d` | native |

Print with `flush=True`; unflushed output is lost when the run ends. A module that cannot be
imported, or defines none of the message functions, stops the run with `omniprobe: ERROR: ...` and
exit status 1 (Omniprobe 5b34ae3 and later; 13ca707 fell back to its default handler, which
`run_analyzer` also reports as an error). Untested: a Python handler inside an application that is
itself a Python process (e.g. Triton), where the GIL may deadlock.
`omniprobe/examples/06_python_handler/` is a per-line, per-wave handler with a test against
hand-computed counts.

## API

The Omniprobe API exposes the analysis class and the result dataclasses for each analysis.

### `Omniprobe` class

```python
probe = Omniprobe(
    omniprobe_path=None,   # Explicit path to the omniprobe executable;
                           # None locates it via PATH
)
```

**Methods:**

- `analyze_memory(command, kernel_filter=None, dispatches="all")`: run memory analysis, returns `MemoryAnalysisResult`
- `analyze_basic_blocks(command, kernel_filter=None, dispatches="all")`: run basic-block analysis, returns `BasicBlockResult`

**Arguments shared by both methods:**

- `command`: application command line to instrument
- `kernel_filter`: optional ECMAScript regex limiting which kernels are analysed, searched anywhere in the **demangled** kernel name (for example `'gstride<16>'`; a mangled name such as `_Z7gstride...` matches nothing). A template kernel's demangled name starts with its return type (`void gstride<16>(float const*, float*)`), so `'^gstride'` does not match it. If the filter matches none of the dispatched kernels, both methods raise `KernelFilterMatchedNothingError` (a `NoInstrumentedKernelsError`) listing the kernels that ran (Omniprobe b71927b and later print that list).
- `dispatches`: which dispatches of each kernel to instrument, numbered per kernel from 1 (Omniprobe dbb53ed and later): `"all"` (default), `"N"`, `"A-B"` (inclusive), `"A-"` (the A-th and every later one), comma lists, and a `:count[:stride]` repeat (`"1,3,4:3"`, `"1::100"` = every 100th). With a `kernel_filter`, the numbering is per matching kernel. Omniprobe validates the spec; a malformed one raises `ValueError` (Omniprobe's `DispatchSpecError`) before the application runs. `"random"` was removed in Omniprobe dbb53ed. Results carry Omniprobe's own `omniprobe: WARNING:`/`ERROR:` messages in `omniprobe_messages`, and errors quote them.

Constructing `Omniprobe` raises `ImportError` if Omniprobe's Python API is not importable, and `FileNotFoundError` if the executable cannot be found. Both methods raise `NoInstrumentedKernelsError` (a `RuntimeError`) when Omniprobe reports no kernel — almost always a binary built without the plugin; the message names the flags to rebuild with.

### `instrumentation_flags`

```python
instrumentation_flags(
    analysis="memory",     # "memory" or "basic_blocks"
    offload_arch=None,     # e.g. "gfx90a"; detected with rocminfo if None
    omniprobe_path=None,   # used to locate lib/plugins; None uses PATH
)
```

Returns the list of `hipcc` flags described in [Compiling for Omniprobe](#compiling-for-omniprobe). Raises `FileNotFoundError` if the plugins cannot be located and `RuntimeError` if no architecture is given and none can be detected.

### `MemoryAccess`

A single observed memory access.

```python
access.source_file          # Source file path (empty without -g)
access.line                 # Line number (0 without -g)
access.column               # Column number (0 without -g)
access.excess_cache_lines   # Cache lines fetched beyond what was needed
access.bank_conflicts       # LDS bank conflicts at this access
access.memory_space         # Memory space targeted
access.access_type          # Read or write
access.execution_count      # How many times it executed
```

`MemoryAnalysisResult.kernels` is a list of `KernelMemoryResult`, each with `kernel_name`, `dispatch_id` (counts all kernels together), `kernel_dispatch` (this kernel's own dispatch number, the one `dispatches` selects; 0 before Omniprobe dbb53ed), and `accesses`.

### `BasicBlock`

Exact execution counts for a single basic block.

```python
bb.bb_id                    # Block number (stable for a given binary)
bb.source_file, bb.line, bb.column
bb.wave_visits              # Times a wave entered the block
bb.active_lanes             # Active lanes summed over those entries
```

`BasicBlockResult.kernels` is a list of `KernelBBResult`, each with `kernel_name`, `dispatch_id`, `kernel_dispatch`, and `basic_blocks`.

## CLI

```bash
# Print the hipcc flags for an analysis (build with these first)
omniprobe-ik flags memory
omniprobe-ik flags basic-blocks --offload-arch gfx942

# Memory analysis
omniprobe-ik memory ./my_gpu_app

# Basic-block analysis
omniprobe-ik basic-blocks ./my_gpu_app

# Filter to specific kernels (ECMAScript regex)
omniprobe-ik memory --kernel "matmul.*" ./my_gpu_app

# Application arguments follow the target (or come after --)
omniprobe-ik memory --kernel "matmul.*" ./my_gpu_app input.dat
omniprobe-ik memory -- ./my_gpu_app --size 1024

# Capture only some dispatches of each kernel (numbered per kernel from 1)
omniprobe-ik memory --dispatches 1 ./my_gpu_app
omniprobe-ik memory --dispatches 2,5 ./my_gpu_app

# Write the results as JSON (the structure the MCP tool analyze_memory returns)
omniprobe-ik memory --output results.json ./my_gpu_app
```

## MCP server

```bash
# stdio transport (default)
omniprobe-mcp --transport stdio

# HTTP transport
omniprobe-mcp --transport http --port 8000
```

The server exposes five tools:

| Tool | Purpose |
|------|---------|
| `get_instrumentation_flags` | Returns the `hipcc` flags that instrument kernels for an analysis |
| `analyze_memory` | Runs memory analysis; returns a ranked `summary` (worst sites first, per-wave-execution values, `how_to_read`) and the raw per-kernel findings |
| `analyze_basic_blocks` | Runs basic-block analysis; returns exact per-block execution counts |
| `run_analyzer` | Runs any analyzer, a C++ handler plugin (`.so`) or a Python handler (`.py`); returns `output`, `stdout`, `stderr` |
| `list_analyzers` | Reports the available analysis types, which tool and plugin each needs, and Omniprobe's known blind spots |

The server needs `<prefix>/omniprobe/bin` of an Omniprobe install, and ROCm's `bin` (for `rocminfo`
and `hipcc`), on `PATH`. MCP clients usually start servers with a minimal environment, so set `PATH`,
and the GPU selection, in the server's configuration:

```json
"omniprobe": {
  "command": "omniprobe-mcp",
  "env": {
    "PATH": "/opt/omniprobe-install/omniprobe/bin:/opt/rocm/bin:/usr/bin:/bin",
    "ROCR_VISIBLE_DEVICES": "0"
  }
}
```

The Python API is found next to the `omniprobe` executable (install prefix, or the source tree a
build tree's symlink points to); a `PYTHONPATH` holding Omniprobe's install prefix is also honored.
Omniprobe 22c4d95 and later pick their ROCm by themselves. Omniprobe builds older than 149cf2c need `ROCM_PATH`
set to the ROCm they were built against: without it they run `llvm-objdump` from `/opt/rocm`, and
where it is missing they report no results even for an instrumented binary; `analyze_memory` then
raises an error that names `ROCM_PATH` rather than asking for a rebuild. The `python3` found through
this `PATH` runs Omniprobe's launcher and needs `pyfiglet` (see [Install Omniprobe](../getting-started/installing-omniprobe.md)).

`summarize_memory(result, top=10)` produces the same ranked summary from the Python API.

## Examples

The following patterns build on the result objects described above.

```python
# Accesses that waste the most bandwidth, across all kernels
wasteful = [
    a
    for kernel in result.kernels
    for a in kernel.accesses
    if a.excess_cache_lines > 0
]
wasteful.sort(key=lambda a: a.excess_cache_lines, reverse=True)

# LDS bank conflicts only
conflicts = [
    a
    for kernel in result.kernels
    for a in kernel.accesses
    if a.bank_conflicts > 0
]

# Most-executed basic blocks, and how divergent each is (counts, not time)
bb_result = probe.analyze_basic_blocks("./my_gpu_app_bb")
for bb in sorted(
    (bb for kernel in bb_result.kernels for bb in kernel.basic_blocks),
    key=lambda bb: bb.wave_visits,
    reverse=True,
)[:10]:
    print(bb.source_file, bb.line, bb.wave_visits, bb.active_lanes / max(bb.wave_visits, 1))
```

Runnable versions of both analyses live in [`omniprobe/examples/`](https://github.com/AMDResearch/intellikit/tree/main/omniprobe/examples). Each writes a HIP kernel to a temporary directory, compiles it, and analyses it, so they run without a prepared workload.
