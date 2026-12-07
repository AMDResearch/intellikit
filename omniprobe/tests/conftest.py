# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Fixtures shared by the unit and integration tests."""

import pytest

from omniprobe_ik import log_patterns


class _Poison:
    """A log pattern that must not be used."""

    def __init__(self, name):
        self.name = name

    def __getattr__(self, attr):
        raise AssertionError(f"log_patterns.{self.name} used on the structured path")

    def __str__(self):
        raise AssertionError(f"log_patterns.{self.name} used on the structured path")


# The WARNING/ERROR pass-through, used with or without a run status (the status does
# not carry warnings), and the CLI's filter on it.
PASS_THROUGH = {"OMNIPROBE_MESSAGE", "UNINSTRUMENTED_SUMMARY"}


@pytest.fixture
def no_log_matching(monkeypatch):
    """Make every Omniprobe log pattern fail when used, except the WARNING/ERROR pass-through.

    For tests that a diagnosis came from Omniprobe's run status, not its log.
    """
    names = [n for n in vars(log_patterns) if n.isupper() and n not in PASS_THROUGH]
    assert len(names) == 14, names  # every pattern but the pass-through
    for name in names:
        monkeypatch.setattr(log_patterns, name, _Poison(name))
    return names
