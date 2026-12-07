# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Diagnoses from Omniprobe's run status on real runs (Omniprobe a341f3e+).

Each test runs with every Omniprobe log pattern disabled (``no_log_matching``) except
the WARNING/ERROR pass-through, so a pass shows the diagnosis came from the status.
With an Omniprobe that predates the run status these tests skip; the rest of the
suite then exercises the log fallback.
"""

import pytest

from .conftest import (
    skip_no_gpu,
    skip_no_hipcc,
    skip_no_omniprobe,
    skip_no_upstream_api,
)

pytestmark = [skip_no_omniprobe, skip_no_upstream_api, skip_no_gpu, skip_no_hipcc]


@pytest.fixture
def needs_status(strided_binary):
    """Skip unless the Omniprobe under test writes a run status."""
    from omniprobe_ik import run_analyzer

    run = run_analyzer("MemoryAnalysis", str(strided_binary))
    if run.status is None:
        pytest.skip("this Omniprobe does not write a run status (Omniprobe a341f3e+)")
    return run


def test_a_clean_run_has_a_complete_status(needs_status):
    status = needs_status.status
    assert status.interceptor_loaded and status.interceptor_finished
    assert not status.launcher_errors and not status.kerneldb_failures
    assert needs_status.uninstrumented_kernels == []


def test_instrumented_run_reports_without_log_matching(
    needs_status, probe, strided_binary, no_log_matching
):
    result = probe.analyze_memory(command=str(strided_binary))
    assert result.kernels and result.uninstrumented_kernels == []


def test_uninstrumented_build_is_diagnosed_from_the_status(
    needs_status, probe, uninstrumented_binary, no_log_matching
):
    from omniprobe_ik import NoInstrumentedKernelsError

    with pytest.raises(NoInstrumentedKernelsError) as err:
        probe.analyze_memory(command=str(uninstrumented_binary))
    message = str(err.value)
    assert "Rebuild the application" in message
    assert "strided_copy" in message and "coalesced_copy" in message


def test_kernel_filter_miss_is_diagnosed_from_the_status(
    needs_status, probe, strided_binary, no_log_matching
):
    from omniprobe_ik import KernelFilterMatchedNothingError

    with pytest.raises(KernelFilterMatchedNothingError) as err:
        probe.analyze_memory(command=str(strided_binary), kernel_filter="^no_such_kernel")
    assert any("strided_copy" in k for k in err.value.dispatched), err.value.dispatched


def test_bad_dispatch_spec_is_diagnosed_from_the_status(
    needs_status, strided_binary, no_log_matching
):
    from omniprobe_ik import run_analyzer

    with pytest.raises(ValueError):
        run_analyzer("MemoryAnalysis", str(strided_binary), dispatches="0")
