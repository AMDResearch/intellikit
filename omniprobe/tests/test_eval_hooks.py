# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the skill eval hook's environment setup (no installs are run)."""

import importlib.util
from pathlib import Path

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


def _build_calls(monkeypatch, tmp_path, on_path):
    """Run setup_session with omniprobe missing and only `on_path` tools found;
    return the commands it ran (nothing is executed)."""
    hooks = _load_hooks()
    calls = []

    class Done:
        stdout = "gfx000\ngfx90a\n"
        returncode = 0

    def run(cmd, **kw):
        calls.append(cmd)
        return Done()

    monkeypatch.setattr(hooks.subprocess, "run", run)
    tools = {"python3": "/usr/bin/python3", **{t: f"/sys/{t}" for t in on_path}}
    monkeypatch.setattr(hooks.shutil, "which", tools.get)
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    hooks.setup_session(str(tmp_path))
    return calls, tmp_path / "venv" / "bin"


def _cmake_calls(calls):
    return [c for c in calls if Path(c[0]).name == "cmake"]


def test_build_uses_cmake_from_path(monkeypatch, tmp_path):
    calls, venv_bin = _build_calls(monkeypatch, tmp_path, ["cmake", "make"])
    cmake_calls = _cmake_calls(calls)
    assert len(cmake_calls) == 3, calls
    assert all(c[0] == "/sys/cmake" for c in cmake_calls), cmake_calls
    assert not any("-G" in c for c in cmake_calls), cmake_calls
    assert not any(c[0] == str(venv_bin / "pip") and "cmake" in c for c in calls), calls


def test_build_installs_cmake_into_venv_when_missing(monkeypatch, tmp_path):
    """The MI350X runners have no cmake; the hook gets it from PyPI, as
    scikit-build-core does for kerncap and nexus."""
    calls, venv_bin = _build_calls(monkeypatch, tmp_path, ["make"])
    pip_cmake = [str(venv_bin / "pip"), "install", "--quiet", "cmake"]
    assert pip_cmake in calls, calls
    cmake_calls = _cmake_calls(calls)
    assert len(cmake_calls) == 3, calls
    assert all(c[0] == str(venv_bin / "cmake") for c in cmake_calls), cmake_calls
    assert calls.index(pip_cmake) < calls.index(cmake_calls[0])


def test_build_uses_ninja_when_make_is_missing(monkeypatch, tmp_path):
    calls, venv_bin = _build_calls(monkeypatch, tmp_path, [])
    assert [str(venv_bin / "pip"), "install", "--quiet", "cmake", "ninja"] in calls, calls
    configure = _cmake_calls(calls)[0]
    assert configure[configure.index("-G") + 1] == "Ninja", configure
    assert f"-DCMAKE_MAKE_PROGRAM={venv_bin / 'ninja'}" in configure, configure
