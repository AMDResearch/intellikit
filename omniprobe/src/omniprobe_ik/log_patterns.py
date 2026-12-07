# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Every piece of Omniprobe's log text this package recognizes, in one place.

Omniprobe 9975ca8 and later report why a run produced what it did (an
uninstrumented kernel, a kernel filter that matched nothing, a missing ROCm tool,
an interceptor that never loaded) as a structured run status, and this package
reads it from there (see "Run status" in api.py). For older Omniprobe it falls
back to the text Omniprobe prints to stdout/stderr, using the patterns below.
That text is not a stable interface, so all of it lives here: when Omniprobe
changes a message, this is the file to update, and the tests that feed these
messages in (``tests/test_uninstrumented.py``, ``tests/test_raw.py``) are the
ones that notice. Only OMNIPROBE_MESSAGE (and the CLI's UNINSTRUMENTED_SUMMARY
filter on it) is used with a run status too: Omniprobe's own WARNING/ERROR lines
are passed through verbatim, and the status does not carry warnings.

The Omniprobe commit after which each message appears is noted where it matters.
"""

from __future__ import annotations

import re

# --- Per-dispatch interceptor lines -------------------------------------------

# A dispatched kernel without an instrumented clone (api.parse_uninstrumented_kernels).
NO_ALTERNATIVE = re.compile(r"No instrumented alternative found for (.+?)\s*$", re.MULTILINE)

# Omniprobe found an instrumented clone: the application is instrumented
# (api._no_data_message).
FOUND_ALTERNATIVE = "Found instrumented alternative"

# Either of the two lines above: the interceptor saw a dispatch (api.environment_problem).
ANY_ALTERNATIVE = "instrumented alternative"

# The interceptor loaded (api.environment_problem).
INTERCEPT_REGISTERED = "HSA intercept registered"

# --- Environment problems (api.environment_problem) ---------------------------

# Omniprobe 149cf2c+: it picks a ROCm with llvm-objdump itself and says when it cannot.
NO_ROCM_WITH_OBJDUMP = "no ROCm installation with llvm/bin/llvm-objdump found"
KERNELDB_UNREADABLE = "kernelDB could not read"

# Older Omniprobe (measured with 13ca707): the shell's error for a missing helper
# tool, and the interceptor's report that the helper command failed.
MISSING_TOOL = re.compile(
    r"^sh: (?:line \d+: )?(\S+): (?:No such file or directory|command not found)", re.M
)
HELPER_COMMAND_FAILED = "[hsaInterceptor] Command failed"

# --- Kernel filter (api.kernel_filter_missed) ---------------------------------

# Omniprobe b71927b+ prints this at exit when instrumented kernels ran but -k
# excluded all of them; the indented lines after it name the dispatched kernels.
FILTER_MISSED = re.compile(
    r"no dispatched kernel matched the kernel filter -k '(?P<filter>.*?)', so none ran "
    r"instrumented\..*?dispatched were:\n(?P<names>(?:  .*\n?)*)",
    re.S,
)
FILTER_CANDIDATE = re.compile(r"^  (.+?)(?: \(\d+ dispatch(?:es)?\))?$")

# --- Omniprobe's own messages -------------------------------------------------

# "omniprobe: WARNING: ..." / "omniprobe: ERROR: ..." with indented continuation
# lines, passed through verbatim (api.omniprobe_messages).
OMNIPROBE_MESSAGE = re.compile(r"omniprobe: (?:WARNING|ERROR): .*(?:\n  .*)*")

# The pass-through message that is Omniprobe's exit summary of uninstrumented kernels
# (interceptor.cc, fb26461); the CLI leaves it out, as uninstrumented_warning says it.
UNINSTRUMENTED_SUMMARY = "ran uninstrumented because no instrumented clone was found"

# Omniprobe 149cf2c+ ends configuration errors with this and exit status 1 (raw.run).
OMNIPROBE_ERROR = "omniprobe: ERROR:"

# --- raw.run ------------------------------------------------------------------

# The Python handler module was unusable (13ca707 fell back to the default
# handler with exit 0; 5b34ae3+ exit 1).
NO_PYTHON_HANDLER = "no Python handler installed"

# Omniprobe dbb53ed+ rejects a malformed -d with exit 2 and an argparse error
# line; the message follows ARGPARSE_ERROR.
INVALID_DISPATCH_SPEC = "invalid dispatch spec"
ARGPARSE_ERROR = "error: "
