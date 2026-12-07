# AGENTS.md

This file provides guidance to AI agents when working with code in this repository.

## Project Overview

IntelliKit is a monorepo of LLM-ready GPU profiling and analysis tools for AMD ROCm. It provides clean Python abstractions over complex GPU internals with MCP (Model Context Protocol) server support for LLM integration.

**Requirements:** The repo-level `install/tools/install.sh` script enforces Python >= 3.10, but individual packages have lower minimums: `accordo`, `linex`, and `nexus` require Python >= 3.8; `metrix` requires Python >= 3.9; `kerncap`, `omniprobe`, `rocm_mcp`, and `uprof_mcp` require Python >= 3.10. ROCm >= 6.0 is the general baseline; kerncap, linex, and omniprobe target ROCm 7.0+ workflows. `omniprobe` additionally requires the separate [Omniprobe](https://github.com/AMDResearch/omniprobe) tool on `PATH` with its Python API importable — the package drives an existing installation and neither bundles nor builds it. Omniprobe instruments HIP kernels on AMD CDNA GPUs; the package has been tested on gfx90a (MI210) and gfx950 (MI350 series), not yet on gfx942 (MI300). Triton kernels need Omniprobe's own Triton setup, and this package is not tested with Triton. MI300+ GPUs are needed for the full profiling stack, while metrix additionally supports RDNA: gfx1030/1031/1032 (RDNA2), gfx1100-1103 (RDNA3), gfx1150/1151 (RDNA 3.5), and gfx1201 (RDNA4). Metric coverage varies by architecture — built-in profiles collect the subset the detected GPU supports. Only the eight architectures listed in `counter_defs.yaml` have counter-based metrics; the other accepted arch strings (gfx1031, gfx1032, gfx1101, gfx1102, gfx1103) resolve to device specs and kernel durations only. For gfx1103 (Phoenix / Radeon 780M) that is permanent — ROCm 7.2.4 ships no hardware-counter definitions for it at all — while the rest are simply unvalidated gaps.

## Tool Descriptions

| Tool | Purpose | Key Use Case |
| ------ | --------- | -------------- |
| **accordo** | Kernel validation | Verify optimized GPU kernels match reference implementations (CLI + MCP) |
| **kerncap** | Kernel extraction | Isolate and capture GPU kernel dispatches for standalone reproducers (HIP, Triton) |
| **linex** | Source-line profiling | Map cycle-level timing and stall analysis to source code lines (MCP-only) |
| **metrix** | Hardware counter metrics | Profile GPU kernels with human-readable performance insights (CLI + MCP) |
| **nexus** | HSA packet interception | Capture GPU kernel launches and memory operations (MCP-only) |
| **omniprobe** | Source-level memory coalescing and LDS bank conflicts | Attribute wasted bandwidth to `file:line:column`; basic-block execution counts (CLI + MCP) |
| **rocm_mcp** | ROCm MCP servers | LLM-accessible HIP compilation, docs, system info, and GPU management (amd-smi) |
| **uprof_mcp** | uProf MCP server | LLM-accessible AMD uProf CPU profiling |

## Build Commands

```bash
# Install all tools from Git (supported path for users and CI-style setups)
# Default pip command is pip3; script requires Python 3.10+ (checks before installing).
curl -sSL https://raw.githubusercontent.com/AMDResearch/intellikit/main/install/tools/install.sh | bash
# Subset only: ... | bash -s -- --tools metrix,linex
# From a clone:
#   ./install/tools/install.sh [--tools ...] [--pip-cmd ...] [--repo-url ...] [--ref ...] [--dry-run]

# Editable installs for development (any subset; from repo root)
pip install -e accordo/ -e kerncap/ -e linex/ -e metrix/ -e nexus/ -e omniprobe/ -e rocm_mcp/ -e uprof_mcp/

# Install individual tools
pip install -e metrix/
pip install -e linex/

# Build nexus C++ component (scikit-build-core handles CMake automatically)
pip install -e nexus/
# Or build manually if needed:
# cd nexus && mkdir -p build && cd build && cmake .. && make

# Build kerncap (scikit-build-core builds libkerncap.so + kerncap-replay)
pip install -e kerncap/
```

## Testing

Most tools have pytest-based test suites under `tests/`:

- **accordo**: `tests/` directory
- **kerncap**: `tests/unit/` and `tests/integration/` with pytest markers (`docker`, `gpu`)
- **linex**: `tests/` directory
- **metrix**: `tests/unit/` and `tests/integration/` with pytest markers (`unit`, `integration`, `e2e`, `slow`)
- **nexus**: `tests/` directory
- **omniprobe**: `tests/` directory (unit tests mock the Omniprobe subprocess, so they need no GPU) and `tests/integration/`
- **rocm_mcp**: `tests/` directory
- **uprof_mcp**: no `tests/` directory yet; rely on examples/manual validation

All tools also have `examples/` directories for usage demonstrations.

```bash
# Run tests for individual tools
cd metrix && pytest
cd accordo && pytest
cd nexus && pytest
cd linex && pytest
cd omniprobe && pytest

# Run specific test file
pytest metrix/tests/unit/test_api.py
pytest accordo/tests/test_mcp_server.py
pytest kerncap/tests/unit/test_mcp_server.py

# Run metrix tests by marker (defined in metrix/pytest.ini)
pytest -m unit      # Fast unit tests
pytest -m integration  # Requires GPU/rocprof
pytest -m e2e      # End-to-end tests (require GPU and benchmarks)
pytest -m slow     # Slow tests (> 5s)

# Run kerncap unit tests (no GPU required)
cd kerncap && pytest tests/unit/

# Run MCP entrypoint tests (no GPU required; CLI transport parsing only)
pytest accordo/tests/test_mcp_server.py
pytest kerncap/tests/unit/test_mcp_server.py

# Run rocm_mcp tests
cd rocm_mcp && pytest tests/

# uprof_mcp currently has examples but no pytest suite
```

## Linting

```bash
# Lint entire repo (shared config: ruff.toml; packages may extend and override)
ruff check .
ruff format .

# Lint specific tool
ruff check metrix/
```

## Architecture

### Monorepo Structure

Each tool is a standalone Python package with its own `pyproject.toml`:

| Tool | Build System | Description |
| ------ | -------------- | ------------- |
| **accordo** | scikit-build-core (CMake), setuptools-scm | GPU kernel validation, C++ compiled at runtime, CLI tool |
| **kerncap** | scikit-build-core (CMake), setuptools-scm | Kernel extraction and isolation, C++ HSA interception, CLI tool |
| **linex** | setuptools, setuptools-scm | Source-level SQTT profiling (`src/` layout), MCP-only |
| **metrix** | setuptools, setuptools-scm | Hardware counter profiling (`src/` layout), CLI + MCP, RDNA support |
| **nexus** | scikit-build-core (CMake), setuptools-scm | HSA packet interception, C++ shared library, MCP-only |
| **omniprobe** | setuptools, setuptools-scm | Source-level memory coalescing and LDS bank conflicts (`src/` layout), CLI + MCP, wraps the external Omniprobe tool |
| **rocm_mcp** | setuptools | MCP servers for ROCm tools (`src/` layout) |
| **uprof_mcp** | setuptools | MCP server for AMD uProf CPU profiling (`src/` layout) |

### Metrix Backend System

Metrix uses a decorator-based architecture for GPU hardware counter metrics:

- `backends/base.py`: Abstract `CounterBackend` with profiling orchestration
- `backends/decorator.py`: `@metric` decorator auto-discovers counter requirements from function parameter names
- `backends/gfx942.py`, `gfx90a.py`, etc.: Architecture-specific implementations

Counter names appear exactly once as function parameters - no mapping tables:

```python
@metric("memory.l2_hit_rate")
def _l2_hit_rate(self, TCC_HIT_sum, TCC_MISS_sum):
    """
    L2 cache hit rate as percentage

    Formula: (hits / (hits + misses)) * 100
    """
    total = TCC_HIT_sum + TCC_MISS_sum
    return (TCC_HIT_sum / total) * 100 if total > 0 else 0.0
```

### MCP Server Pattern

All current MCP server implementations use `FastMCP`, and all tool packages now declare `fastmcp>=2.0.0` directly.
- Entry points defined in `pyproject.toml` `[project.scripts]`
- Server implementations in `<tool>/mcp/server.py` or `<tool>_mcp.py`
- MCP servers: `accordo-mcp`, `kerncap-mcp`, `linex-mcp`, `metrix-mcp`, `nexus-mcp`, `omniprobe-mcp`, `hip-compiler-mcp`, `hip-docs-mcp`, `amd-smi-mcp`, `rocminfo-mcp`, `uprof-profiler-mcp`
- `accordo` and `kerncap` both include lightweight pytest MCP entrypoint tests that stub `FastMCP` and verify CLI transport mapping (`stdio` vs `streamable-http`) without needing GPU or ROCm runtime access

### Nexus C++ Integration

- C++ source in `nexus/csrc/src/` (`.cpp` files)
- Headers in `nexus/csrc/include/nexus/` (`.hpp` files: `nexus.hpp`, `log.hpp`)
- Python bindings via shared library built with CMake
- Requires LLVM from ROCm (`LLVM_INSTALL_DIR=/opt/rocm/llvm`)

### Kerncap C++ Integration

- C++ source in `kerncap/src/` (`.hip`, `.cpp` files)
- Headers in `kerncap/src/` (`.hpp` files: `kerncap.hpp`, `kerncap_log.hpp`)
- `libkerncap.so`: HSA tool library loaded via `LD_PRELOAD` (rocprofiler-sdk registration) for kernel capture
- Built with scikit-build-core (CMake + HIP language support)
- CLI commands: `kerncap profile`, `kerncap extract`, `kerncap replay`, `kerncap validate`
- Supports both HIP and Triton kernel extraction
- VA-faithful reproducers with complete device memory snapshots

### Accordo Runtime Compilation

- C++ validation code in `accordo/src/` compiled at runtime (`.hip` and `.hpp` files)
- Uses HSA for GPU memory interception
- Python package in `accordo/accordo/` with validator implementation
- Internal utilities in `accordo/accordo/_internal/` (inside main package) for IPC and other internals
- Dependencies include external `kerneldb` library for kernel extraction (pinned to specific commit in pyproject.toml)
- CLI command: `accordo` for standalone kernel validation
- Improved IPC failure handling with robustness tests (see commit 3699f5c)

## Package Layout Variations

Not all tools follow the same directory structure:

| Tool | Layout | Package Location | C++ Source | Tests | Skills | CLI |
|------|--------|------------------|------------|-------|--------|-----|
| **metrix** | `src/` layout | `metrix/src/metrix/` | N/A | `metrix/tests/` | `metrix/skills/metrix-profiling/` | Yes |
| **linex** | `src/` layout | `linex/src/linex/` | N/A | `linex/tests/` | `linex/skills/linex-profiling/` | No |
| **omniprobe** | `src/` layout | `omniprobe/src/omniprobe_ik/` | N/A | `omniprobe/tests/` | `omniprobe/skills/omniprobe-memory-access/` | Yes |
| **rocm_mcp** | `src/` layout | `rocm_mcp/src/rocm_mcp/` | N/A | `rocm_mcp/tests/` | N/A | No |
| **uprof_mcp** | `src/` layout | `uprof_mcp/src/uprof_mcp/` | N/A | none yet | N/A | No |
| **accordo** | flat layout | `accordo/accordo/` | `accordo/src/` (runtime compiled) | `accordo/tests/` | `accordo/skills/accordo-validation/` | Yes |
| **kerncap** | flat layout | `kerncap/kerncap/` | `kerncap/src/` (CMake built) | `kerncap/tests/` | `kerncap/skills/kerncap-isolate/` | Yes |
| **nexus** | flat layout | `nexus/nexus/` | `nexus/csrc/` (CMake built) | `nexus/tests/` | `nexus/skills/nexus-trace/` | No |

This affects import paths and where to find source code. Note that `omniprobe` is the only tool that imports under a different name than its directory: the directory is `omniprobe/` and the module imports as `omniprobe_ik` (the distribution is `omniprobe-ik`; `rocm_mcp` and `uprof_mcp` likewise hyphenate their distribution names, but import under their directory names). The suffix exists so the package does not collide with upstream Omniprobe's own `omniprobe` namespace, which must be importable at the same time. Tools with CLI support (`accordo`, `kerncap`, `metrix`, `omniprobe`) can be used standalone or via MCP. MCP-only tools (`linex`, `nexus`, `rocm_mcp`, `uprof_mcp`) are designed for LLM integration. Each main tool except rocm_mcp and uprof_mcp has a `skills/<skill-name>/` directory containing its agent skill.

## Dependency Management

- **install.sh**: Installs packages from Git via `pip` (`install/tools/install.sh`); default is all tools, optional `--tools` for a subset (see commit 73033fc for major installer improvements)
- **No root metapackage**: Install individual tools directly (root metapackage removed in commit 73033fc)
- **pip**: Editable installs per tool from a clone (`pip install -e <tool>/`)
- **External dependencies**: Some tools depend on external repos (e.g., `accordo` requires `kerneldb` from GitHub)
- **C++ dependencies**: `nexus` requires LLVM from ROCm (`LLVM_INSTALL_DIR=/opt/rocm/llvm`); `kerncap` requires `hipcc`, `cmake`, and HSA headers (standard ROCm)
- **Python version**: Global requirement is Python >= 3.10, but individual tools may support older versions (e.g., metrix supports >= 3.9, accordo and nexus support >= 3.8)

## CI/CD and Development Environment

### GitHub Actions CI

- **Runners**: Self-hosted with MI300+ GPUs
- **Container**: Uses Apptainer for containerized testing
- **Selective testing**: CI only runs for packages that changed (see commit 4d73c5f)
- **Installation testing** (`intellikit-ci-test.yml`): Tests three installation methods for each tool:
  - Editable install: `pip install -e <tool>/`
  - Non-editable install: `pip install ./<tool>/`
  - GitHub install: `pip install 'git+https://github.com/AMDResearch/intellikit.git@<sha>#subdirectory=<tool>'`
- **Pytest testing** (`intellikit-pytest.yml`): Currently runs `pytest` for `accordo`, `kerncap`, `linex`, `metrix`, `nexus`, and `omniprobe`
- **Lint** (`lint.yml`): Runs `ruff check` and `ruff format` on changed files

### Linting Enforcement

- **Auto-fix enabled**: CI runs `ruff check --fix` and `ruff format`
- **Strict enforcement**: PRs fail if formatting changes are needed
- **Pre-commit**: Run `ruff check --fix && ruff format` before committing

### Container Scripts

- `.github/scripts/container_build.sh`: Builds Apptainer container
- `.github/scripts/container_exec.sh`: Executes commands inside container

### Install Scripts

The repository includes install scripts for both tools and agent skills:

- `install/tools/install.sh`: Installs all IntelliKit tools from GitHub (supports editable/non-editable, custom pip commands, specific branches/tags)
- `install/skills/install.sh`: Installs agent skills (SKILL.md files) for AI agents (supports multiple targets: agents, codex, cursor, claude, github; global or local installation)

## MCP Server Development

### Server Entry Points

All MCP servers are defined in each tool's `pyproject.toml` under `[project.scripts]`:

```toml
[project.scripts]
accordo-mcp = "accordo.mcp.server:main"
kerncap-mcp = "kerncap.mcp.server:main"
linex-mcp = "linex.mcp.server:main"
metrix-mcp = "metrix.mcp.server:main"
nexus-mcp = "nexus.mcp.server:main"
omniprobe-ik = "omniprobe_ik.cli.main:main"
omniprobe-mcp = "omniprobe_ik.mcp.server:main"
hip-compiler-mcp = "rocm_mcp.compile.hip_compiler_mcp:main"
hip-docs-mcp = "rocm_mcp.doc.hip_docs_mcp:main"
amd-smi-mcp = "rocm_mcp.sysinfo.amd_smi_mcp:main"
rocminfo-mcp = "rocm_mcp.sysinfo.rocminfo_mcp:main"
uprof-profiler-mcp = "uprof_mcp.uprof_profiler_mcp:main"
```

### MCP Transport Options

All MCP servers expose transport selection via repo-local CLI arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--transport` | `stdio` | Transport type: `stdio` or `http` |
| `--host` | `127.0.0.1` | HTTP server host (only for http transport) |
| `--port` | `8000` | HTTP server port (only for http transport) |
| `--path` | (varies) | HTTP endpoint path (only for http transport) |

Repo-local default HTTP paths:

| Server | Default Path |
|--------|--------------|
| `accordo-mcp` | `/accordo` |
| `kerncap-mcp` | `/kerncap` |
| `linex-mcp` | `/linex` |
| `metrix-mcp` | `/metrix` |
| `nexus-mcp` | `/nexus` |
| `omniprobe-mcp` | `/omniprobe` |
| `uprof-profiler-mcp` | `/uprof_mcp` |
| `hip-compiler-mcp` | `/rocm_mcp/hip_compiler` |
| `hip-docs-mcp` | `/rocm_mcp/hip_docs` |
| `amd-smi-mcp` | `/rocm_mcp/amd_smi` |
| `rocminfo-mcp` | `/rocm_mcp/rocminfo` |

### Testing MCP Servers Locally

```bash
# Install the tool first
pip install -e metrix/

# Run MCP server with stdio transport (default)
metrix-mcp

# Run MCP server with http transport (streamable)
metrix-mcp --transport http --port 8001

# Other servers with repo-local transport wrappers
accordo-mcp --transport http --port 8002
kerncap-mcp --transport http --port 8003
linex-mcp --transport http --port 8004
hip-compiler-mcp --transport http --port 8005
amd-smi-mcp --transport http --port 8006
uprof-profiler-mcp --transport http --port 8007
omniprobe-mcp --transport http --port 8008

# Or from the package directory with uv
cd metrix && uv run metrix-mcp
cd metrix && uv run metrix-mcp --transport http --port 8001
```

### MCP Configuration Example

Add to your Claude Desktop or other MCP client config:

```json
{
  "mcpServers": {
    "metrix-mcp": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/intellikit/metrix", "metrix-mcp"]
    },
    "kerncap-mcp": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/intellikit/kerncap", "kerncap-mcp"]
    },
    "hip-compiler-mcp": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/intellikit/rocm_mcp", "hip-compiler-mcp"]
    },
    "amd-smi-mcp": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/intellikit/rocm_mcp", "amd-smi-mcp"]
    },
    "uprof-profiler-mcp": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/intellikit/uprof_mcp", "uprof-profiler-mcp"]
    }
  }
}
```

### MCP Server Implementation Pattern

Current implementation pattern:

- Import `FastMCP` via `from fastmcp import FastMCP`
- Use `@mcp.tool()` decorators for tool definitions
- `main()` parses `--transport`, `--host`, `--port`, and `--path` and maps HTTP mode to `streamable-http`
- Server code in `<tool>/mcp/server.py` or `<tool>/<tool>_mcp.py`
- Follow async patterns for I/O operations

## Common Development Workflows

### Adding a New Metric to Metrix

1. Identify the hardware counter(s) needed
2. Add a method to the appropriate backend (e.g., `metrix/src/metrix/backends/gfx942.py` for MI300, `gfx1030.py`, `gfx1100.py`, `gfx1150.py`, `gfx1151.py` or `gfx1201.py` for RDNA)
3. Use `@metric("category.metric_name")` decorator
4. Counter names as function parameters (auto-discovery)
5. Add tests in `metrix/tests/unit/`

Gate each definition in `counter_defs.yaml` on the architectures whose
`rocprofv3 --list-avail` output actually contains the counters it references.
A counter the hardware does not expose makes rocprofv3 exit 0 without writing
any output; metrix detects this and names the missing counters. gfx1030 is
validated against an RX 6800 XT; gfx1151 is validated against Strix Halo
(AMD Ryzen AI MAX+ 395); gfx1150 is validated against Strix Point
(AMD Ryzen AI 9 HX 370 / Radeon 890M); gfx1103 is validated against Phoenix
(AMD Ryzen 9 7940HS / Radeon 780M), where ROCm 7.2.4 exposes no counters at all
— it is intentionally in no `architectures:` list, so a bare `metrix profile`
run reports durations only and any preset or `--metrics` request fails;
gfx1100 has not been checked on hardware.

Example:

```python
@metric("memory.l2_hit_rate")
def _l2_hit_rate(self, TCC_HIT_sum, TCC_MISS_sum):
    """
    L2 cache hit rate as percentage

    Formula: (hits / (hits + misses)) * 100
    """
    total = TCC_HIT_sum + TCC_MISS_sum
    return (TCC_HIT_sum / total) * 100 if total > 0 else 0.0
```

### Working with Kerncap

Kerncap supports both HIP and Triton kernel extraction:

```bash
# Profile application to rank kernels
kerncap profile -- ./my_app --args

# Extract HIP kernel with preprocessor defines
kerncap extract mul_mat_q \
  --cmd "./llama-bench -m model.gguf -p test" \
  --source-dir ./ggml/src \
  -D GGML_USE_HIP -D GGML_CUDA_FA_ALL_QUANTS

# Extract Triton kernel
kerncap extract flash_attn_fwd \
  --cmd "./my_app --args" \
  --source-dir ./src \
  --language triton \
  --dispatch 0

# Validate captured kernel
kerncap validate ./isolated/mul_mat_q
kerncap validate ./isolated/mul_mat_q --hsaco optimized.hsaco
```

### Working with C++ Components

**Nexus:**

```bash
cd nexus
mkdir -p build && cd build
cmake ..
make
cd ../..
pip install -e nexus/
```

**Kerncap:**

```bash
# scikit-build-core builds libkerncap.so + kerncap-replay automatically
pip install -e kerncap/
```

**Accordo:**

```bash
# Accordo compiles at runtime, just install
pip install -e accordo/
```

### Running Integration Tests

Integration tests require GPU and ROCm:

```bash
cd metrix
pytest -m integration  # Requires GPU/rocprof
pytest -m unit         # No GPU required

# Run all tests for a specific tool
cd accordo && pytest -v
cd linex && pytest -v
cd nexus && pytest -v

# omniprobe: unit tests mock the subprocess and need no GPU; the integration
# tests skip themselves unless the omniprobe binary is on PATH
cd omniprobe && pytest -v
```

### Working with Agent Skills

Each main tool (except rocm_mcp and uprof_mcp) has a `skills/<skill-name>/` directory with a `SKILL.md`, `skill-card.md`, and `evals/` for AI agent integration:

```bash
# Skills are located at:
accordo/skills/accordo-validation/SKILL.md
kerncap/skills/kerncap-isolate/SKILL.md
linex/skills/linex-profiling/SKILL.md
metrix/skills/metrix-profiling/SKILL.md
nexus/skills/nexus-trace/SKILL.md
omniprobe/skills/omniprobe-memory-access/SKILL.md

# Install skills for AI agents using the install script
./install/skills/install.sh                    # local: ./.agents/skills/
./install/skills/install.sh --target cursor     # local: ./.cursor/skills/
./install/skills/install.sh --target claude --global  # global: ~/.claude/skills/
./install/skills/install.sh --target github     # local: ./.github/agents/skills/ (added in commit 7f8f7ad)
```

## Key Design Principles for AI Agents

### LLM-First Design

This project is built for LLM consumption:

- Clean, human-readable APIs (not raw hardware counters)
- MCP servers for all tools
- Examples in every tool's `examples/` directory
- Agent skills in `skills/<skill-name>/SKILL.md` files for AI agent discovery
- Comprehensive docstrings and type hints

### No Mapping Tables

The decorator pattern in Metrix eliminates mapping tables:

- Counter names appear exactly once (as function parameters)
- The `@metric` decorator auto-discovers requirements
- No separate configuration files for metrics

### Modular Monorepo

Each tool can be installed independently:

- Separate `pyproject.toml` for each tool
- Individual testing and development
- Shared root-level `ruff.toml` (packages extend via `pyproject.toml`)
