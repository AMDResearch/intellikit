# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Install the omniprobe package, and Omniprobe itself, for the `omniprobe-memory-access` cases.

Prompts and expectations live in ``evals.json``; this file holds only the
environment plumbing the dataset format cannot express. The runner calls
``setup_session`` once before the cases run.

The IntelliKit package drives an existing Omniprobe installation and does not
bundle one. If ``omniprobe`` is already on ``PATH`` it is used; otherwise
Omniprobe is built from source at ``OMNIPROBE_COMMIT`` into the cache directory
(needs git, CMake, network access and ROCm with hipcc). Its ``bin`` is put on
``PATH``, which the agent inherits.

Inside the IntelliKit repo the checked-out package is always installed into a
throwaway venv, so a pull request is graded against its own code. In a vendored
copy (the amd/skills catalog) a working installation already on the runner is
reused; otherwise IntelliKit ``main`` is installed into the venv.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

PACKAGE = "omniprobe"
GIT_SOURCE = "git+https://github.com/AMDResearch/intellikit.git#subdirectory=omniprobe"
PROBE = "import omniprobe_ik"

OMNIPROBE_REPO = "https://github.com/AMDResearch/omniprobe.git"
# The commit docs/getting-started/installing-omniprobe.md names.
OMNIPROBE_COMMIT = "fb26461"
# What Omniprobe's launcher imports (its requirements.txt), for an omniprobe reused from PATH.
LAUNCHER_REQUIREMENTS = ["pyfiglet"]

# Building Omniprobe compiles LLVM pass plugins and device bitcode for one
# architecture; 30 minutes leaves room for a slow runner or mirror.
INSTALL_TIMEOUT_S = 30 * 60


def _local_source() -> Path | None:
    """The tool's directory when this file sits in an IntelliKit checkout."""
    # <tool>/skills/<skill>/evals/hooks.py -> <tool>
    tool_dir = Path(__file__).resolve().parents[3]
    if tool_dir.name == PACKAGE and (tool_dir / "pyproject.toml").is_file():
        return tool_dir
    return None


def _rocm_path() -> Path:
    """The ROCm installation hipcc belongs to."""
    if os.environ.get("ROCM_PATH"):
        return Path(os.environ["ROCM_PATH"])
    hipcc = shutil.which("hipcc")
    if hipcc is not None:
        return Path(hipcc).resolve().parents[1]
    return Path("/opt/rocm")


def _gpu_arch(rocm: Path) -> str:
    """The first GPU architecture rocm_agent_enumerator reports, other than the CPU."""
    out = subprocess.run(
        [str(rocm / "bin" / "rocm_agent_enumerator")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    archs = [a for a in out.split() if a != "gfx000"]
    if not archs:
        msg = "rocm_agent_enumerator reports no GPU; Omniprobe needs one."
        raise RuntimeError(msg)
    return archs[0]


def _build_omniprobe(cache_dir: str) -> Path:
    """Build and install Omniprobe at OMNIPROBE_COMMIT; return its bin directory."""
    root = Path(cache_dir) / f"omniprobe-{OMNIPROBE_COMMIT}"
    bin_dir = root / "install" / "omniprobe" / "bin"
    if (bin_dir / "omniprobe").is_file():
        return bin_dir
    src = root / "src"
    if not src.is_dir():
        subprocess.run(["git", "clone", "--quiet", OMNIPROBE_REPO, str(src)], check=True)
    subprocess.run(["git", "-C", str(src), "checkout", "--quiet", OMNIPROBE_COMMIT], check=True)
    subprocess.run(
        ["git", "-C", str(src), "submodule", "update", "--quiet", "--init", "--recursive"],
        check=True,
    )
    rocm = _rocm_path()
    build = root / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(src),
            "-B",
            str(build),
            f"-DROCM_PATH={rocm}",
            f"-DCMAKE_HIP_ARCHITECTURES={_gpu_arch(rocm)}",
            f"-DCMAKE_INSTALL_PREFIX={root / 'install'}",
        ],
        check=True,
        timeout=INSTALL_TIMEOUT_S,
        # Omniprobe's CMake takes ROCm from the environment; -DROCM_PATH alone is ignored.
        env={**os.environ, "ROCM_PATH": str(rocm)},
    )
    jobs = str(min(os.cpu_count() or 1, 8))
    subprocess.run(
        ["cmake", "--build", str(build), "-j", jobs], check=True, timeout=INSTALL_TIMEOUT_S
    )
    subprocess.run(["cmake", "--install", str(build)], check=True, timeout=INSTALL_TIMEOUT_S)
    return bin_dir


def setup_session(cache_dir: str) -> dict[str, str]:
    """Make Omniprobe and the omniprobe package runnable for the agent."""
    python = shutil.which("python3")
    if python is None:
        msg = "python3 is not on PATH; the runner needs Python 3.10 or later."
        raise RuntimeError(msg)

    # Omniprobe's launcher runs under the agent's python3, so its Python
    # requirements go into the venv below, whether built here or reused.
    requirements = None
    if shutil.which("omniprobe") is None:
        bin_dir = _build_omniprobe(cache_dir)
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
        requirements = bin_dir.parents[2] / "src" / "omniprobe" / "requirements.txt"

    local = _local_source()
    if local is None and requirements is None:
        # Vendored copy: reuse a working installation if the runner has one.
        # Probe outside any checkout, where a bare tool directory would import
        # as a namespace package and look installed.
        probe = subprocess.run(
            [python, "-c", PROBE],
            check=False,
            capture_output=True,
            cwd=cache_dir,
        )
        if probe.returncode == 0:
            return {}

    venv_dir = Path(cache_dir) / "venv"
    subprocess.run([python, "-m", "venv", str(venv_dir)], check=True)
    pip = str(venv_dir / "bin" / "pip")
    source = local or GIT_SOURCE
    subprocess.run([pip, "install", "--quiet", str(source)], check=True, timeout=INSTALL_TIMEOUT_S)
    if requirements is not None:
        subprocess.run(
            [pip, "install", "--quiet", "-r", str(requirements)],
            check=True,
            timeout=INSTALL_TIMEOUT_S,
        )
    else:
        subprocess.run(
            [pip, "install", "--quiet", *LAUNCHER_REQUIREMENTS],
            check=True,
            timeout=INSTALL_TIMEOUT_S,
        )
    os.environ["VIRTUAL_ENV"] = str(venv_dir)
    os.environ["PATH"] = f"{venv_dir / 'bin'}{os.pathsep}{os.environ['PATH']}"
    return {}
