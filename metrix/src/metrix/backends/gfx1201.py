"""
GFX1201 (RDNA4) Backend

Metrics are loaded from counter_defs.yaml.
This file provides architecture-specific infrastructure only.
Device specs are queried from hipGetDeviceProperties at runtime.
Counter grouping and the rocprofv3 invocation are shared with the other RDNA
backends through RDNABackend.
"""

from typing import Dict, List

from .device_info import query_device_specs
from .rdna_common import RDNABackend


class GFX1201Backend(RDNABackend):
    """AMD RDNA4 (gfx1201) backend."""

    def _get_device_specs(self):
        return query_device_specs("gfx1201")

    def _get_counter_block(self, counter_name: str) -> str:
        """Map gfx1201 counter names to their physical hardware perf-counter block.

        In rocprofiler-sdk config.yaml (including ROCm/rocm-systems#18351):
          - Both ``SQ_*`` and ``SQC_*`` counters belong to ``block: SQ``.
          - ``GC_EA_SE_*`` counters belong to ``block: GCEA_SE``.
        """
        if counter_name.startswith("GC_EA_SE_"):
            return "GCEA_SE"
        if counter_name.startswith(("SQ_", "SQC_")):
            return "SQ"
        return super()._get_counter_block(counter_name)

    def _get_mutually_exclusive_counters(self) -> List[tuple[str, ...]]:
        """Return counter pairs sharing a raw selector that abort if co-collected."""
        # Both counters bind raw GL2C event 122 in rocprofiler-sdk config.yaml;
        # requesting both in one pass aborts rocprofv3 with std::runtime_error.
        return [("GL2C_EA_WRREQ_STALL", "GL2C_MC_WRREQ_STALL")]

    def _get_counter_block_limits(self) -> Dict[str, int]:
        """
        Return per-hardware-block counter limits for GFX12 (RDNA4).

        These limits define how many performance counters can be simultaneously
        collected from each hardware block in a single profiling pass.

        Source: ROCm/rocm-systems aqlprofile gfxip/gfx12/gfx12_block_info.h
        and Radeon AI PRO R9700 (gfx1201) silicon slot validation (SQ+SQC <= 8,
        GCEA_SE <= 2).
        """
        return {
            "SQ": 8,  # Shared SQ block for SQ_* and SQC_* counters (9 aborts with hwip=37)
            "SQG": 8,  # Shader (Graphics) - instruction counters
            "SQC": 8,  # Alias kept aligned with physical SQ slot cap
            "GCEA_SE": 2,  # Global Cache External Arbiter per-SE (3 aborts with error 38)
            "SPI": 6,  # Shader Processor Input
            "TA": 2,  # Texture Addresser
            "TD": 2,  # Texture Data
            "TCP": 4,  # L0 Vector Cache (Texture Cache per Pipe)
            "GL1A": 4,  # Global L1 Arbiter
            "GL1C": 4,  # Global L1 Cache
            "GL2A": 4,  # Global L2 Arbiter
            "GL2C": 4,  # Global L2 Cache
            "CPC": 2,  # Command Processor - Compute
            "CPF": 2,  # Command Processor - Fetch
            "CPG": 2,  # Command Processor - Graphics
            "GRBM": 2,  # Graphics Register Bus Manager
            "GRBMH": 2,  # GRBM (per-SE)
            "GCR": 2,  # Global Cache Router
            "RPB": 4,  # Read Path Buffer
            "SDMA": 2,  # System DMA
            "RLC": 2,  # Run List Controller
            "CHA": 4,  # Coherency Hub Agent
            "CHC": 4,  # Coherency Hub Client
            "UTCL1": 4,  # Unified Translation Cache L1
        }
