# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Diagnoses from Omniprobe's structured run status (Omniprobe 9975ca8+), no GPU.

With a run status whose ``channel`` is set, no Omniprobe log text may be matched:
every pattern in log_patterns is replaced by one that fails when used. The one
exception is OMNIPROBE_MESSAGE, the verbatim pass-through of Omniprobe's own
WARNING/ERROR lines, which the status does not carry. Without a channel the old
log-based behaviour applies (covered by test_uninstrumented.py, test_api.py and
test_raw.py, which run with no status).
"""

import subprocess
from dataclasses import dataclass, field
from typing import Optional
from unittest.mock import MagicMock

import pytest

from omniprobe_ik import KernelFilterMatchedNothingError, NoInstrumentedKernelsError, Omniprobe
from omniprobe_ik import api, raw


# Stand-ins with the fields of Omniprobe's omniprobe.api.results types.
@dataclass
class LauncherError:
    kind: str
    message: str


@dataclass
class KernelDBFailure:
    code_object: str
    error: str
    objdump: str
    objdump_exists: bool


@dataclass
class RunStatus:
    channel: bool = True
    interceptor_loaded: bool = True
    interceptor_finished: bool = True
    launcher_errors: list = field(default_factory=list)
    handler_errors: list = field(default_factory=list)
    kerneldb_failures: list = field(default_factory=list)
    uninstrumented_kernels: dict = field(default_factory=dict)
    kernel_filter: Optional[str] = None
    kernel_filter_matched: int = 0
    kernel_filter_excluded: dict = field(default_factory=dict)
    dispatch_spec_error: Optional[str] = None
    records: list = field(default_factory=list)


class OmniprobeRunError(RuntimeError):
    def __init__(self, message, returncode, status):
        super().__init__(message)
        self.returncode = returncode
        self.status = status


# A log that every old pattern would misread: it names other kernels, another filter
# and another missing tool than the status does.
MISLEADING_LOG = """\
No instrumented alternative found for from_log(int*) [clone .kd]
sh: /opt/rocm/llvm/bin/llvm-objdump: No such file or directory
omniprobe: WARNING: something Omniprobe wants the caller to see
"""


def test_poison_catches_log_matching(no_log_matching):
    """The fixture works: the log path trips it."""
    with pytest.raises((AssertionError, TypeError)):
        api.environment_problem(MISLEADING_LOG)
    with pytest.raises((AssertionError, TypeError)):
        api.parse_uninstrumented_kernels(MISLEADING_LOG)


def _probe(monkeypatch, upstream_result=None, error=None, log=MISLEADING_LOG):
    probe = Omniprobe.__new__(Omniprobe)
    probe._upstream = MagicMock()
    if error is not None:
        probe._upstream.analyze_memory.side_effect = error
    else:
        probe._upstream.analyze_memory.return_value = upstream_result
    monkeypatch.setattr(api, "_call_capturing_log", lambda func, **kwargs: (func(**kwargs), log))
    return probe


def _kernel():
    access = MagicMock(
        source_file="a.hip",
        line=3,
        column=1,
        excess_cache_lines=0,
        bank_conflicts=0,
        memory_space="global",
        access_type="read",
        execution_count=1,
    )
    return MagicMock(kernel_name="k", dispatch_id=1, accesses=[access])


def test_uninstrumented_kernels_come_from_the_status(monkeypatch, no_log_matching):
    status = RunStatus(uninstrumented_kernels={"other(float*) [clone .kd]": 2, "__amd_rocclr_x": 1})
    upstream = MagicMock(kernels=[_kernel()], uninstrumented_kernels={"stale": 1}, status=status)
    result = _probe(monkeypatch, upstream).analyze_memory("./app")
    assert result.uninstrumented_kernels == ["other(float*) [clone .kd]"]
    # Omniprobe's own messages are still passed through from the log.
    assert result.omniprobe_messages == [
        "omniprobe: WARNING: something Omniprobe wants the caller to see"
    ]


def test_missing_objdump_is_an_environment_problem(monkeypatch, no_log_matching):
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm-x")
    failure = KernelDBFailure("app", "objdump failed", "/opt/rocm-x/llvm/bin/llvm-objdump", False)
    status = RunStatus(kerneldb_failures=[failure])
    upstream = MagicMock(kernels=[], uninstrumented_kernels={}, status=status)
    with pytest.raises(NoInstrumentedKernelsError) as err:
        _probe(monkeypatch, upstream).analyze_memory("./app")
    message = str(err.value)
    assert "could not run /opt/rocm-x/llvm/bin/llvm-objdump" in message
    assert "do not rebuild" in message and "Rebuild the application" not in message


def test_interceptor_not_loaded_is_an_environment_problem(monkeypatch, no_log_matching):
    status = RunStatus(interceptor_loaded=False, interceptor_finished=False)
    upstream = MagicMock(kernels=[], uninstrumented_kernels={}, status=status)
    with pytest.raises(NoInstrumentedKernelsError, match="interceptor did not load"):
        _probe(monkeypatch, upstream).analyze_memory("./app")


def test_loaded_interceptor_with_no_kernels_means_rebuild(monkeypatch, no_log_matching):
    status = RunStatus(uninstrumented_kernels={"plain(int*) [clone .kd]": 1})
    upstream = MagicMock(kernels=[], uninstrumented_kernels={}, status=status)
    with pytest.raises(NoInstrumentedKernelsError) as err:
        _probe(monkeypatch, upstream).analyze_memory("./app")
    assert "Rebuild the application" in str(err.value)
    assert "plain(int*) [clone .kd]" in str(err.value) and "from_log" not in str(err.value)


def test_kernel_filter_miss_comes_from_the_status(monkeypatch, no_log_matching):
    status = RunStatus(
        kernel_filter="^nomatch", kernel_filter_excluded={"void a<4>(double*)": 3, "b(int*)": 1}
    )
    upstream = MagicMock(kernels=[], uninstrumented_kernels={}, status=status)
    with pytest.raises(KernelFilterMatchedNothingError) as err:
        _probe(monkeypatch, upstream).analyze_memory("./app", kernel_filter="^nomatch")
    assert err.value.dispatched == ["void a<4>(double*)", "b(int*)"]


def test_kernel_filter_that_matched_is_not_a_miss(no_log_matching):
    status = RunStatus(kernel_filter="a", kernel_filter_matched=1, kernel_filter_excluded={"b": 1})
    assert api.kernel_filter_missed(MISLEADING_LOG, status) is None


def test_no_rocm_launcher_error_says_set_rocm_path(monkeypatch, no_log_matching):
    status = RunStatus(
        interceptor_loaded=False,
        launcher_errors=[LauncherError("no_rocm", "no ROCm installation with llvm-objdump")],
    )
    error = OmniprobeRunError("omniprobe exited with code 1: ...", 1, status)
    with pytest.raises(OmniprobeRunError) as err:
        _probe(monkeypatch, error=error).analyze_memory("./app")
    assert err.value.returncode == 1 and err.value.status is status
    message = str(err.value)
    assert "omniprobe: ERROR: no ROCm installation with llvm-objdump" in message
    assert "Set ROCM_PATH" in message


def test_bad_dispatch_spec_is_a_value_error(monkeypatch, no_log_matching):
    status = RunStatus(
        interceptor_loaded=False,
        launcher_errors=[LauncherError("dispatch_spec", "bad dispatch spec 'x'")],
    )
    error = OmniprobeRunError("omniprobe exited with code 2", 2, status)
    with pytest.raises(ValueError, match="bad dispatch spec 'x'"):
        _probe(monkeypatch, error=error).analyze_memory("./app", dispatches="x")


def test_run_error_without_channel_is_raised_unchanged(monkeypatch):
    error = OmniprobeRunError("omniprobe exited with code 1: x", 1, RunStatus(channel=False))
    with pytest.raises(OmniprobeRunError) as err:
        _probe(monkeypatch, error=error).analyze_memory("./app")
    assert err.value is error


def test_status_without_channel_falls_back_to_the_log(monkeypatch):
    """channel False means 'unknown': the log is read as before."""
    status = RunStatus(channel=False, uninstrumented_kernels={"from_status": 1})
    upstream = MagicMock(kernels=[_kernel()], uninstrumented_kernels={}, status=status)
    result = _probe(monkeypatch, upstream).analyze_memory("./app")
    assert result.uninstrumented_kernels == ["from_log(int*) [clone .kd]"]


# -- run_analyzer (raw.py): the status file written by omniprobe ----------------


def _raw_run(monkeypatch, tmp_path, status, returncode=0, stderr=MISLEADING_LOG):
    """run_analyzer against a fake omniprobe, with *status* as the parsed status file."""
    seen = {}

    def fake_run(args, **kwargs):
        seen["status_file"] = kwargs["env"]["OMNIPROBE_STATUS_FILE"]
        return subprocess.CompletedProcess(args, returncode, "app output\n", stderr)

    class FakeRunStatus:
        @staticmethod
        def from_file(path):
            seen["read"] = str(path)
            return status

    monkeypatch.setattr(raw.subprocess, "run", fake_run)
    monkeypatch.setattr(raw, "run_status_type", lambda omniprobe_path=None: FakeRunStatus)
    exe = tmp_path / "omniprobe"
    exe.write_text("")
    return seen, str(exe)


def test_raw_reads_the_status_file_it_set(monkeypatch, tmp_path, no_log_matching):
    status = RunStatus(uninstrumented_kernels={"other(float*) [clone .kd]": 1})
    seen, exe = _raw_run(monkeypatch, tmp_path, status)
    run = raw.run_analyzer("Heatmap", "./app", omniprobe_path=exe)
    assert seen["read"] == seen["status_file"]
    assert run.status is status
    assert run.uninstrumented_kernels == ["other(float*) [clone .kd]"]


def test_raw_python_handler_error_from_the_status(monkeypatch, tmp_path, no_log_matching):
    status = RunStatus(handler_errors=["PythonHandler: module 'h' has no handler functions"])
    _, exe = _raw_run(monkeypatch, tmp_path, status, returncode=1)
    handler = tmp_path / "h.py"
    handler.write_text("")
    with pytest.raises(RuntimeError, match="Python handler not used: PythonHandler: module 'h'"):
        raw.run_analyzer(str(handler), "./app", omniprobe_path=exe)


def test_raw_bad_dispatch_spec_from_the_status(monkeypatch, tmp_path, no_log_matching):
    status = RunStatus(
        interceptor_loaded=False,
        launcher_errors=[LauncherError("dispatch_spec", "bad dispatch spec '0'")],
    )
    _, exe = _raw_run(monkeypatch, tmp_path, status, returncode=2)
    with pytest.raises(ValueError, match="bad dispatch spec '0'"):
        raw.run_analyzer("Heatmap", "./app", omniprobe_path=exe, dispatches="0")


def test_raw_launcher_error_leads_the_message(monkeypatch, tmp_path, no_log_matching):
    status = RunStatus(
        interceptor_loaded=False, launcher_errors=[LauncherError("analyzer", "no analyzer Nope")]
    )
    _, exe = _raw_run(monkeypatch, tmp_path, status, returncode=1)
    with pytest.raises(RuntimeError, match="code 1: omniprobe: ERROR: no analyzer Nope"):
        raw.run_analyzer("Heatmap", "./app", omniprobe_path=exe)


def test_raw_kernel_filter_miss_from_the_status(monkeypatch, tmp_path, no_log_matching):
    status = RunStatus(kernel_filter="^x", kernel_filter_excluded={"y(int*)": 2})
    _, exe = _raw_run(monkeypatch, tmp_path, status)
    with pytest.raises(KernelFilterMatchedNothingError) as err:
        raw.run_analyzer("Heatmap", "./app", omniprobe_path=exe, kernel_filter="^x")
    assert err.value.dispatched == ["y(int*)"]


def test_raw_without_channel_uses_the_log(monkeypatch, tmp_path):
    _, exe = _raw_run(monkeypatch, tmp_path, RunStatus(channel=False))
    run = raw.run_analyzer("Heatmap", "./app", omniprobe_path=exe)
    assert run.status is None
    assert run.uninstrumented_kernels == ["from_log(int*) [clone .kd]"]


@pytest.mark.parametrize(
    "kind, message, shown",
    [
        ("usage", "unrecognized arguments: --bogus", "omniprobe: error: unrecognized arguments"),
        ("config", "cannot read analyzer config x.json", "omniprobe: ERROR: cannot read analyzer"),
    ],
)
def test_usage_and_config_errors_are_reported_not_diagnosed_as_environment(
    monkeypatch, tmp_path, no_log_matching, kind, message, shown
):
    """Omniprobe 9975ca8's ``usage`` and ``config`` kinds lead the message; no ROCm advice."""
    status = RunStatus(interceptor_loaded=False, launcher_errors=[LauncherError(kind, message)])
    assert api.environment_problem(None, status) is not None  # interceptor never loaded...
    error = OmniprobeRunError("omniprobe exited with code 2", 2, status)
    with pytest.raises(OmniprobeRunError) as err:
        _probe(monkeypatch, error=error).analyze_memory("./app")
    text = str(err.value)
    assert shown in text and "ROCM_PATH" not in text and "interceptor" not in text  # ...not said

    _, exe = _raw_run(monkeypatch, tmp_path, status, returncode=2)
    with pytest.raises(RuntimeError) as err:
        raw.run_analyzer("Heatmap", "./app", omniprobe_path=exe)
    text = str(err.value)
    assert shown in text and "ROCM_PATH" not in text and not isinstance(err.value, ValueError)
