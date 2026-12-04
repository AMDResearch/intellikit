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
