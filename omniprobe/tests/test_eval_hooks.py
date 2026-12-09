# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the skill eval hook's environment setup (no installs are run)."""

import importlib.util
import os
from pathlib import Path

import pytest

HOOKS = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "omniprobe-memory-access"
    / "evals"
    / "hooks.py"
)


def _load_hooks():
    spec = importlib.util.spec_from_file_location("omniprobe_eval_hooks", HOOKS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reused_omniprobe_gets_its_launcher_requirements(monkeypatch, tmp_path):
    """An omniprobe already on PATH runs under the venv's python3 once the venv is
    prepended, so the venv needs the launcher's pyfiglet too."""
    hooks = _load_hooks()
    calls = []
    monkeypatch.setattr(hooks.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(
        hooks.shutil, "which", lambda name: {"python3": "/usr/bin/python3"}.get(name, f"/x/{name}")
    )
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    hooks.setup_session(str(tmp_path))

    pip_installs = [c for c in calls if c[0].endswith("/pip") and c[1] == "install"]
    assert any("pyfiglet" in c for c in pip_installs), pip_installs


def _build_calls(monkeypatch, tmp_path, on_path, missing_header=None, rocm_path="/opt/rocm"):
    """Run setup_session with omniprobe missing and only `on_path` tools found;
    return the commands it ran and the environment each got (nothing is executed).

    The native headers the hook checks for are all present unless
    `missing_header` names one of them."""
    hooks = _load_hooks()
    calls = []
    envs = []

    class Done:
        stdout = "gfx000\ngfx90a\n"
        returncode = 0

    def run(cmd, **kw):
        calls.append(cmd)
        envs.append(kw.get("env"))
        return Done()

    monkeypatch.setattr(hooks.subprocess, "run", run)
    tools = {"python3": "/usr/bin/python3", **{t: f"/sys/{t}" for t in on_path}}
    monkeypatch.setattr(hooks.shutil, "which", tools.get)
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("ROCM_PATH", rocm_path)
    for name in ("VIRTUAL_ENV", "CMAKE_INCLUDE_PATH", "CPATH", "LIBRARY_PATH", "LD_LIBRARY_PATH"):
        monkeypatch.delenv(name, raising=False)

    include = tmp_path / "system" / "include"
    include.mkdir(parents=True)
    for header in hooks.NATIVE_HEADERS:
        if header != missing_header:
            (include / header).touch()
    monkeypatch.setattr(hooks, "NATIVE_HEADERS", {h: (str(include),) for h in hooks.NATIVE_HEADERS})
    # What unpacking the debs would leave behind; dpkg itself is mocked.
    sysroot = tmp_path / "native" / "sysroot"
    (sysroot / "usr" / "include" / "libdwarf-0").mkdir(parents=True)
    (sysroot / "usr" / "lib" / "x86_64-linux-gnu").mkdir(parents=True)
    (sysroot / "usr" / "lib" / "x86_64-linux-gnu" / "libdwarf.so").touch()

    hooks.setup_session(str(tmp_path))
    return calls, envs, tmp_path / "venv" / "bin"


def _cmake_calls(calls):
    return [c for c in calls if Path(c[0]).name == "cmake"]


def test_build_uses_cmake_from_path(monkeypatch, tmp_path):
    calls, _, venv_bin = _build_calls(monkeypatch, tmp_path, ["cmake", "make"])
    cmake_calls = _cmake_calls(calls)
    assert len(cmake_calls) == 3, calls
    assert all(c[0] == "/sys/cmake" for c in cmake_calls), cmake_calls
    assert not any("-G" in c for c in cmake_calls), cmake_calls
    assert not any(c[0] == str(venv_bin / "pip") and "cmake" in c for c in calls), calls


def test_build_pins_omniprobe_hsa_lookup_to_rocm_path(monkeypatch, tmp_path):
    """Omniprobe's env.cmake finds hsa.h and libhsakmt.a by default search and
    takes ROCM_ROOT_DIR from the latter, so on a runner whose /opt/rocm is a
    different ROCm than the compiler's (the amd/skills MI300X runner) it mixed
    one ROCm's HIP headers with the other's compiler. The hook names them in
    ROCM_PATH."""
    rocm = "/opt/rocm-7.0.2/core-7.14"
    calls, _, _ = _build_calls(monkeypatch, tmp_path, ["cmake", "make"], rocm_path=rocm)
    configure = _cmake_calls(calls)[0]
    assert f"-DHSA_RUNTIME_INC={rocm}/include/hsa/hsa.h" in configure, configure
    assert f"-DHSA_RUNTIME_LIB={rocm}/lib/libhsa-runtime64.so" in configure, configure
    assert f"-DHSA_KMT_LIB={rocm}/lib/libhsakmt.a" in configure, configure


def test_build_installs_cmake_into_venv_when_missing(monkeypatch, tmp_path):
    """The MI350X runners have no cmake; the hook gets it from PyPI, as
    scikit-build-core does for kerncap and nexus."""
    calls, _, venv_bin = _build_calls(monkeypatch, tmp_path, ["make"])
    pip_cmake = [str(venv_bin / "pip"), "install", "--quiet", "cmake"]
    assert pip_cmake in calls, calls
    cmake_calls = _cmake_calls(calls)
    assert len(cmake_calls) == 3, calls
    assert all(c[0] == str(venv_bin / "cmake") for c in cmake_calls), cmake_calls
    assert calls.index(pip_cmake) < calls.index(cmake_calls[0])


def test_build_uses_ninja_when_make_is_missing(monkeypatch, tmp_path):
    calls, _, venv_bin = _build_calls(monkeypatch, tmp_path, [])
    assert [str(venv_bin / "pip"), "install", "--quiet", "cmake", "ninja"] in calls, calls
    configure = _cmake_calls(calls)[0]
    assert configure[configure.index("-G") + 1] == "Ninja", configure
    assert f"-DCMAKE_MAKE_PROGRAM={venv_bin / 'ninja'}" in configure, configure


APT_TOOLS = ["apt-get", "apt-cache", "dpkg"]


def _apt_downloads(calls):
    return [c for c in calls if Path(c[0]).name == "apt-get" and "download" in c]


def test_build_skips_unpack_when_headers_are_present(monkeypatch, tmp_path):
    calls, _, _ = _build_calls(monkeypatch, tmp_path, ["cmake", "make", *APT_TOOLS])
    assert not any(Path(c[0]).name in APT_TOOLS for c in calls), calls
    assert len(_cmake_calls(calls)) == 3, calls


@pytest.mark.parametrize("header", ["libdwarf.h", "libelf.h", "zstd.h"])
def test_build_unpacks_native_deps_when_a_header_is_missing(monkeypatch, tmp_path, header):
    """The MI350X runners lack libdwarf-dev; the hook unpacks the Ubuntu
    packages into the cache, as the Accordo and Nexus hooks do, and the
    Omniprobe configure sees them."""
    calls, envs, _ = _build_calls(
        monkeypatch, tmp_path, ["cmake", "make", *APT_TOOLS], missing_header=header
    )
    downloads = _apt_downloads(calls)
    assert len(downloads) == 1, calls
    assert {"libdwarf-dev", "libelf-dev", "libzstd-dev"} <= set(downloads[0]), downloads
    configure = _cmake_calls(calls)[0]
    assert calls.index(downloads[0]) < calls.index(configure)

    sysroot = tmp_path / "native" / "sysroot" / "usr"
    env = envs[calls.index(configure)]
    assert str(sysroot / "include" / "libdwarf-0") in env["CMAKE_INCLUDE_PATH"].split(":")
    assert str(sysroot / "include") in env["CPATH"].split(":")
    libdir = str(sysroot / "lib" / "x86_64-linux-gnu")
    assert libdir in env["LIBRARY_PATH"].split(":")
    # The agent's later Omniprobe runs load libdwarf from the same place.
    assert libdir in os.environ["LD_LIBRARY_PATH"].split(":")


def test_build_without_apt_names_the_missing_packages(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="libdwarf-dev libelf-dev libzstd-dev"):
        _build_calls(monkeypatch, tmp_path, ["cmake", "make"], missing_header="libdwarf.h")
