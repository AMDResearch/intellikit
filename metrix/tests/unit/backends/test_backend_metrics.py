"""
Unit tests for backend metric computations (gfx942, gfx950, gfx90a, gfx1201,
gfx1030, gfx1100, gfx1103, gfx1150, and gfx1151)

Tests use MOCK counter data (no hardware counters in test code!)
Tests are parametrized to run on MI300X (gfx942), MI350X (gfx950), MI200 (gfx90a),
RDNA4 (gfx1201), RDNA2 (gfx1030), RDNA3 (gfx1100, gfx1103) and RDNA 3.5 (gfx1150, gfx1151).
All metrics are loaded from counter_defs.yaml.
"""

import pytest
from dataclasses import replace
from unittest.mock import patch
from metrix.backends import get_backend
from metrix.backends.base import DeviceSpecs, ProfileResult, Statistics

_TEST_SPECS = {
    "gfx942": DeviceSpecs(
        arch="gfx942",
        name="AMD Instinct MI300X",
        num_cu=304,
        max_waves_per_cu=32,
        wavefront_size=64,
        base_clock_mhz=2100.0,
        hbm_bandwidth_gbs=5300.0,
        l2_size_mb=256.0,
        lds_size_per_cu_kb=64.0,
    ),
    "gfx950": DeviceSpecs(
        arch="gfx950",
        name="AMD Instinct MI350X",
        num_cu=256,
        max_waves_per_cu=32,
        wavefront_size=64,
        base_clock_mhz=2200.0,
        hbm_bandwidth_gbs=6000.0,
        l2_size_mb=256.0,
        lds_size_per_cu_kb=64.0,
    ),
    "gfx90a": DeviceSpecs(
        arch="gfx90a",
        name="AMD Instinct MI210",
        num_cu=104,
        max_waves_per_cu=32,
        wavefront_size=64,
        base_clock_mhz=1700.0,
        hbm_bandwidth_gbs=1600.0,
        l2_size_mb=8.0,
        lds_size_per_cu_kb=64.0,
    ),
    "gfx1201": DeviceSpecs(
        arch="gfx1201",
        name="AMD Radeon RX 9070 XT",
        num_cu=32,
        max_waves_per_cu=32,
        wavefront_size=32,
        base_clock_mhz=2950.0,
        hbm_bandwidth_gbs=608.0,
        l2_size_mb=6.0,
        lds_size_per_cu_kb=128.0,
    ),
    "gfx1030": DeviceSpecs(
        arch="gfx1030",
        name="AMD Radeon RX 6800 XT",
        num_cu=72,
        max_waves_per_cu=32,
        wavefront_size=32,
        base_clock_mhz=2575.0,
        hbm_bandwidth_gbs=512.0,
        l2_size_mb=4.0,
        lds_size_per_cu_kb=128.0,
    ),
    "gfx1103": DeviceSpecs(
        arch="gfx1103",
        name="AMD Radeon 780M",
        num_cu=6,
        max_waves_per_cu=64,
        wavefront_size=32,
        base_clock_mhz=2799.0,
        hbm_bandwidth_gbs=89.6,
        l2_size_mb=2.0,
        lds_size_per_cu_kb=64.0,
    ),
    "gfx1150": DeviceSpecs(
        arch="gfx1150",
        name="AMD Strix Point",
        num_cu=8,
        max_waves_per_cu=32,
        wavefront_size=32,
        base_clock_mhz=2900.0,
        hbm_bandwidth_gbs=120.0,
        l2_size_mb=2.0,
        lds_size_per_cu_kb=64.0,
    ),
    "gfx1151": DeviceSpecs(
        arch="gfx1151",
        name="AMD Strix Halo",
        num_cu=40,
        max_waves_per_cu=32,
        wavefront_size=32,
        base_clock_mhz=2900.0,
        hbm_bandwidth_gbs=256.0,
        l2_size_mb=8.0,
        lds_size_per_cu_kb=128.0,
    ),
    # gpu_query on the W7900 Dual Slot the gfx1100 safe set was validated on.
    "gfx1100": DeviceSpecs(
        arch="gfx1100",
        name="AMD Radeon Pro W7900 Dual Slot",
        num_cu=48,
        max_waves_per_cu=64,
        wavefront_size=32,
        base_clock_mhz=1760.0,
        hbm_bandwidth_gbs=863.232,
        l2_size_mb=6.0,
        lds_size_per_cu_kb=64.0,
    ),
}


@pytest.fixture(params=["gfx942", "gfx950", "gfx90a"])
def backend(request):
    """Parametrized fixture that provides gfx942, gfx950, and gfx90a backends"""
    arch = request.param
    patch_target = f"metrix.backends.{arch}.query_device_specs"
    with patch(patch_target, return_value=_TEST_SPECS[arch]):
        return get_backend(arch)


def compute(backend, metric_name):
    """Invoke the YAML-loaded metric compute function"""
    return backend._metrics[metric_name]["compute"]()


def get_arch_counter_names(backend, base_names):
    """
    Map counter names based on backend architecture.

    gfx942/gfx950 (MI300X/MI350X) use TCC_EA0_* naming, gfx90a (MI200) uses TCC_EA_*
    """
    arch = backend.device_specs.arch

    if arch in ("gfx942", "gfx950"):
        mapping = {
            "TCC_EA_RDREQ_sum": "TCC_EA0_RDREQ_sum",
            "TCC_EA_RDREQ_32B_sum": "TCC_EA0_RDREQ_32B_sum",
            "TCC_EA_WRREQ_sum": "TCC_EA0_WRREQ_sum",
            "TCC_EA_WRREQ_64B_sum": "TCC_EA0_WRREQ_64B_sum",
            "TCC_EA_ATOMIC_sum": "TCC_EA0_ATOMIC_sum",
            "TCC_EA_ATOMIC_LEVEL_sum": "TCC_EA0_ATOMIC_LEVEL_sum",
        }
    else:
        mapping = {}

    result = {}
    for base_name, value in base_names.items():
        result[mapping.get(base_name, base_name)] = value

    return result


class TestL2HitRate:
    """Test L2 cache hit rate computation"""

    def test_perfect_hit_rate(self, backend):
        """100% hit rate"""
        backend._raw_data = {"TCC_HIT_sum": 1000, "TCC_MISS_sum": 0}

        result = compute(backend, "memory.l2_hit_rate")
        assert result == 100.0

    def test_zero_hit_rate(self, backend):
        """0% hit rate (all misses)"""
        backend._raw_data = {"TCC_HIT_sum": 0, "TCC_MISS_sum": 1000}

        result = compute(backend, "memory.l2_hit_rate")
        assert result == 0.0

    def test_fifty_percent_hit_rate(self, backend):
        """50% hit rate"""
        backend._raw_data = {"TCC_HIT_sum": 500, "TCC_MISS_sum": 500}

        result = compute(backend, "memory.l2_hit_rate")
        assert result == 50.0

    def test_no_accesses(self, backend):
        """Handle zero total accesses"""
        backend._raw_data = {"TCC_HIT_sum": 0, "TCC_MISS_sum": 0}

        result = compute(backend, "memory.l2_hit_rate")
        assert result == 0.0


class TestCoalescingEfficiency:
    """Test memory coalescing efficiency computation"""

    def test_perfect_coalescing(self, backend):
        """100% coalescing (stride-1 access)"""
        backend._raw_data = {
            "SQ_INSTS_VMEM_RD": 100,
            "SQ_INSTS_VMEM_WR": 0,
            "TCP_TOTAL_ACCESSES_sum": 1600,
        }

        result = compute(backend, "memory.coalescing_efficiency")
        assert result == 100.0

    def test_poor_coalescing(self, backend):
        """25% coalescing (completely uncoalesced float access)"""
        backend._raw_data = {
            "SQ_INSTS_VMEM_RD": 100,
            "SQ_INSTS_VMEM_WR": 0,
            "TCP_TOTAL_ACCESSES_sum": 6400,
        }

        result = compute(backend, "memory.coalescing_efficiency")
        assert result == 25.0

    def test_mixed_read_write(self, backend):
        """Coalescing with both reads and writes"""
        backend._raw_data = {
            "SQ_INSTS_VMEM_RD": 50,
            "SQ_INSTS_VMEM_WR": 50,
            "TCP_TOTAL_ACCESSES_sum": 1600,
        }

        result = compute(backend, "memory.coalescing_efficiency")
        assert result == 100.0

    def test_no_memory_instructions(self, backend):
        """Handle zero memory instructions"""
        backend._raw_data = {
            "SQ_INSTS_VMEM_RD": 0,
            "SQ_INSTS_VMEM_WR": 0,
            "TCP_TOTAL_ACCESSES_sum": 1000,
        }

        result = compute(backend, "memory.coalescing_efficiency")
        assert result == 0.0


class TestLDSBankConflicts:
    """Test LDS bank conflict computation"""

    def test_no_conflicts(self, backend):
        """Perfect LDS access pattern"""
        backend._raw_data = {"SQ_LDS_BANK_CONFLICT": 0, "SQ_INSTS_LDS": 1000}

        result = compute(backend, "memory.lds_bank_conflicts")
        assert result == 0.0

    def test_high_conflicts(self, backend):
        """2 conflicts per instruction"""
        backend._raw_data = {"SQ_LDS_BANK_CONFLICT": 2000, "SQ_INSTS_LDS": 1000}

        result = compute(backend, "memory.lds_bank_conflicts")
        assert result == 2.0

    def test_no_lds_instructions(self, backend):
        """Handle zero LDS instructions"""
        backend._raw_data = {"SQ_LDS_BANK_CONFLICT": 100, "SQ_INSTS_LDS": 0}

        result = compute(backend, "memory.lds_bank_conflicts")
        assert result == 0.0


class TestBandwidthMetrics:
    """Test HBM bandwidth computations with 32B/64B/128B request granularity"""

    def test_hbm_read_bandwidth_64b_only(self, backend):
        """Test read bandwidth with only 64B requests"""
        arch = backend.device_specs.arch
        # Use clock_mhz * 1000 as active cycles → active_time = 0.001s for any arch
        active_cycles = int(backend.device_specs.base_clock_mhz * 1000)

        if arch in ("gfx942", "gfx950"):
            counters = {
                "TCC_EA_RDREQ_sum": 1000,
                "TCC_EA_RDREQ_32B_sum": 0,
                "TCC_BUBBLE_sum": 0,
                "GRBM_GUI_ACTIVE": active_cycles,
            }
        else:
            counters = {
                "TCC_EA_RDREQ_sum": 1000,
                "TCC_EA_RDREQ_32B_sum": 0,
                "GRBM_GUI_ACTIVE": active_cycles,
            }

        backend._raw_data = get_arch_counter_names(backend, counters)
        result = compute(backend, "memory.hbm_read_bandwidth")
        assert 0.06 < result < 0.07

    def test_hbm_read_bandwidth_mixed_sizes(self, backend):
        """Test read bandwidth with mixed request sizes"""
        arch = backend.device_specs.arch
        active_cycles = int(backend.device_specs.base_clock_mhz * 1000)

        if arch in ("gfx942", "gfx950"):
            counters = {
                "TCC_EA_RDREQ_sum": 1000,
                "TCC_EA_RDREQ_32B_sum": 200,
                "TCC_BUBBLE_sum": 300,
                "GRBM_GUI_ACTIVE": active_cycles,
            }
            expected_min, expected_max = 0.07, 0.08
        else:
            counters = {
                "TCC_EA_RDREQ_sum": 1000,
                "TCC_EA_RDREQ_32B_sum": 400,
                "GRBM_GUI_ACTIVE": active_cycles,
            }
            expected_min, expected_max = 0.05, 0.06

        backend._raw_data = get_arch_counter_names(backend, counters)
        result = compute(backend, "memory.hbm_read_bandwidth")
        assert expected_min < result < expected_max

    def test_hbm_write_bandwidth_64b_only(self, backend):
        """Test write bandwidth with only 64B requests"""
        active_cycles = int(backend.device_specs.base_clock_mhz * 1000)

        counters = {
            "TCC_EA_WRREQ_sum": 1000,
            "TCC_EA_WRREQ_64B_sum": 1000,
            "GRBM_GUI_ACTIVE": active_cycles,
        }

        backend._raw_data = get_arch_counter_names(backend, counters)
        result = compute(backend, "memory.hbm_write_bandwidth")
        assert 0.06 < result < 0.07

    def test_hbm_write_bandwidth_mixed_sizes(self, backend):
        """Test write bandwidth with mixed 32B and 64B requests"""
        active_cycles = int(backend.device_specs.base_clock_mhz * 1000)

        counters = {
            "TCC_EA_WRREQ_sum": 1000,
            "TCC_EA_WRREQ_64B_sum": 600,
            "GRBM_GUI_ACTIVE": active_cycles,
        }

        backend._raw_data = get_arch_counter_names(backend, counters)
        result = compute(backend, "memory.hbm_write_bandwidth")
        assert 0.05 < result < 0.06

    def test_zero_active_cycles(self, backend):
        """Handle zero active cycles"""
        counters = {"TCC_EA_RDREQ_sum": 1000, "TCC_EA_RDREQ_32B_sum": 0, "GRBM_GUI_ACTIVE": 0}

        if backend.device_specs.arch in ("gfx942", "gfx950"):
            counters["TCC_BUBBLE_sum"] = 0

        backend._raw_data = get_arch_counter_names(backend, counters)
        result = compute(backend, "memory.hbm_read_bandwidth")
        assert result == 0.0


class TestAtomicLatency:
    """Test L2 cache atomic operation latency computation"""

    @pytest.fixture(params=["gfx942", "gfx950"])
    def atomic_backend(self, request):
        """gfx942 and gfx950 support atomic_latency (broken on gfx90a)"""
        arch = request.param
        with patch(
            f"metrix.backends.{arch}.query_device_specs",
            return_value=_TEST_SPECS[arch],
        ):
            return get_backend(arch)

    def test_low_latency(self, atomic_backend):
        """10 cycles per atomic operation"""
        counters = {"TCC_EA_ATOMIC_sum": 1000, "TCC_EA_ATOMIC_LEVEL_sum": 10000}

        atomic_backend._raw_data = get_arch_counter_names(atomic_backend, counters)
        result = compute(atomic_backend, "memory.atomic_latency")
        assert result == 10.0

    def test_high_latency(self, atomic_backend):
        """1000 cycles per atomic (contention)"""
        counters = {"TCC_EA_ATOMIC_sum": 100, "TCC_EA_ATOMIC_LEVEL_sum": 100000}

        atomic_backend._raw_data = get_arch_counter_names(atomic_backend, counters)
        result = compute(atomic_backend, "memory.atomic_latency")
        assert result == 1000.0

    def test_no_atomics(self, atomic_backend):
        """Handle zero atomic instructions"""
        counters = {"TCC_EA_ATOMIC_sum": 0, "TCC_EA_ATOMIC_LEVEL_sum": 5000}

        atomic_backend._raw_data = get_arch_counter_names(atomic_backend, counters)
        result = compute(atomic_backend, "memory.atomic_latency")
        assert result == 0.0


class TestMetricDiscovery:
    """Test backend auto-discovers metrics"""

    def test_discovers_core_metrics(self, backend):
        """Backend should discover core YAML-defined metrics for CDNA"""
        metrics = backend.get_available_metrics()

        # These are available on all CDNA architectures
        assert "memory.l2_hit_rate" in metrics
        assert "memory.coalescing_efficiency" in metrics
        assert "memory.lds_bank_conflicts" in metrics
        assert "memory.hbm_read_bandwidth" in metrics

        if backend.device_specs.arch == "gfx90a":
            assert "memory.atomic_latency" not in metrics
            assert "memory.atomic_latency" in backend._unsupported_metrics
        else:
            assert "memory.atomic_latency" in metrics

    def test_get_required_counters(self, backend):
        """Backend should correctly report required counters for a metric"""
        counters = backend.get_required_counters(["memory.l2_hit_rate"])

        # CDNA backends use TCC counters for L2
        assert "TCC_HIT_sum" in counters
        assert "TCC_MISS_sum" in counters
        assert len(counters) == 2

    def test_discovers_compute_metrics(self, backend):
        """CDNA backend should discover all compute metrics"""
        metrics = backend.get_available_metrics()

        assert "compute.total_flops" in metrics
        assert "compute.hbm_gflops" in metrics
        assert "compute.hbm_arithmetic_intensity" in metrics
        assert "compute.l2_arithmetic_intensity" in metrics
        assert "compute.l1_arithmetic_intensity" in metrics

    def test_yaml_units_loaded(self, backend):
        """YAML unit strings are loaded into backend._metrics"""
        # Only check metrics that are actually available on this backend
        expected_units = {
            "memory.l2_hit_rate": "Percent",
            "memory.l2_bandwidth": "GB/s",
            "memory.hbm_read_bandwidth": "GB/s",
            "memory.hbm_write_bandwidth": "GB/s",
            "memory.hbm_bandwidth_utilization": "Percent",
            "memory.bytes_transferred_l2": "Bytes",
            "memory.bytes_transferred_hbm": "Bytes",
            "memory.lds_bank_conflicts": "Conflicts per Access",
        }
        for metric_name, expected_unit in expected_units.items():
            if metric_name not in backend._metrics:
                continue  # Skip metrics not available on this arch
            actual_unit = backend._metrics[metric_name].get("unit", "")
            assert actual_unit == expected_unit, (
                f"{metric_name}: expected unit '{expected_unit}', got '{actual_unit}'"
            )

    def test_compute_metric_stats_returns_unit(self, backend):
        """compute_metric_stats() returns Statistics with correct unit"""
        dispatch_key = "test_kernel"
        backend._aggregated = {
            dispatch_key: {
                "TCC_HIT_sum": Statistics(min=800, max=800, avg=800, count=1),
                "TCC_MISS_sum": Statistics(min=200, max=200, avg=200, count=1),
            }
        }

        stats = backend.compute_metric_stats(dispatch_key, "memory.l2_hit_rate")
        assert stats.unit == "Percent"
        assert stats.avg == 80.0


class TestComputeMetrics:
    """Test compute metric computations (FLOPS, arithmetic intensity)"""

    def _get_zero_flops_counters(self):
        """Helper: return counter dict with all FLOPS counters set to 0"""
        return {
            "SQ_INSTS_VALU_ADD_F16": 0,
            "SQ_INSTS_VALU_MUL_F16": 0,
            "SQ_INSTS_VALU_TRANS_F16": 0,
            "SQ_INSTS_VALU_FMA_F16": 0,
            "SQ_INSTS_VALU_ADD_F32": 0,
            "SQ_INSTS_VALU_MUL_F32": 0,
            "SQ_INSTS_VALU_TRANS_F32": 0,
            "SQ_INSTS_VALU_FMA_F32": 0,
            "SQ_INSTS_VALU_ADD_F64": 0,
            "SQ_INSTS_VALU_MUL_F64": 0,
            "SQ_INSTS_VALU_TRANS_F64": 0,
            "SQ_INSTS_VALU_FMA_F64": 0,
            "SQ_INSTS_VALU_MFMA_MOPS_F16": 0,
            "SQ_INSTS_VALU_MFMA_MOPS_BF16": 0,
            "SQ_INSTS_VALU_MFMA_MOPS_F32": 0,
            "SQ_INSTS_VALU_MFMA_MOPS_F64": 0,
        }

    def test_total_flops_fp32_add(self, backend):
        """Test FLOPS calculation with FP32 add instructions"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 100

        result = compute(backend, "compute.total_flops")
        assert result == 6400

    def test_total_flops_fma_counts_double(self, backend):
        """Test that FMA instructions count as 2 operations"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_FMA_F32"] = 100

        result = compute(backend, "compute.total_flops")
        assert result == 12800

    def test_total_flops_mfma_high_throughput(self, backend):
        """Test MFMA instructions produce 512 operations each"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_MFMA_MOPS_F32"] = 10

        result = compute(backend, "compute.total_flops")
        assert result == 5120

    def test_total_flops_mixed_precision(self, backend):
        """Test FLOPS with mixed precision operations"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F16"] = 100
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 50
        backend._raw_data["SQ_INSTS_VALU_ADD_F64"] = 25

        result = compute(backend, "compute.total_flops")
        assert result == 6400 + 3200 + 1600

    def test_total_flops_zero(self, backend):
        """Handle zero FLOPS gracefully"""
        backend._raw_data = self._get_zero_flops_counters()

        result = compute(backend, "compute.total_flops")
        assert result == 0

    def test_hbm_gflops_zero_time(self, backend):
        """Handle zero duration"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 1000
        backend._current_duration_us = 0.0

        result = compute(backend, "compute.hbm_gflops")
        assert result == 0.0

    def test_hbm_arithmetic_intensity(self, backend):
        """Test HBM arithmetic intensity calculation"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 1000

        counters = {
            "TCC_EA_RDREQ_sum": 1000,
            "TCC_EA_RDREQ_32B_sum": 0,
            "TCC_EA_WRREQ_sum": 0,
            "TCC_EA_WRREQ_64B_sum": 0,
        }

        if backend.device_specs.arch in ("gfx942", "gfx950"):
            counters["TCC_BUBBLE_sum"] = 0

        backend._raw_data.update(get_arch_counter_names(backend, counters))

        result = compute(backend, "compute.hbm_arithmetic_intensity")
        assert result == 1.0

    def test_hbm_arithmetic_intensity_zero_bytes(self, backend):
        """Handle zero HBM bytes transferred"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 1000

        counters = {
            "TCC_EA_RDREQ_sum": 0,
            "TCC_EA_RDREQ_32B_sum": 0,
            "TCC_EA_WRREQ_sum": 0,
            "TCC_EA_WRREQ_64B_sum": 0,
        }

        if backend.device_specs.arch in ("gfx942", "gfx950"):
            counters["TCC_BUBBLE_sum"] = 0

        backend._raw_data.update(get_arch_counter_names(backend, counters))

        result = compute(backend, "compute.hbm_arithmetic_intensity")
        assert result == 0.0

    def test_l2_arithmetic_intensity(self, backend):
        """Test L2 arithmetic intensity calculation"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 1000
        backend._raw_data["TCC_REQ_sum"] = 500

        result = compute(backend, "compute.l2_arithmetic_intensity")
        assert result == 1.0

    def test_l2_arithmetic_intensity_zero_bytes(self, backend):
        """Handle zero L2 bytes"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 1000
        backend._raw_data["TCC_REQ_sum"] = 0

        result = compute(backend, "compute.l2_arithmetic_intensity")
        assert result == 0.0

    def test_l1_arithmetic_intensity(self, backend):
        """Test L1 arithmetic intensity calculation"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 1000

        if backend.device_specs.arch in ("gfx942", "gfx950"):
            # 128B L1 cache line: 1000 FP32 FLOPS / (500 * 128B) = 1.0
            backend._raw_data["TCP_TOTAL_CACHE_ACCESSES_sum"] = 500
        else:
            # gfx90a: 64B L1 cache line: 1000 FP32 FLOPS / (1000 * 64B) = 1.0
            backend._raw_data["TCP_TOTAL_CACHE_ACCESSES_sum"] = 1000

        result = compute(backend, "compute.l1_arithmetic_intensity")
        assert result == 1.0

    def test_l1_arithmetic_intensity_zero_bytes(self, backend):
        """Handle zero L1 bytes"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 1000
        backend._raw_data["TCP_TOTAL_CACHE_ACCESSES_sum"] = 0

        result = compute(backend, "compute.l1_arithmetic_intensity")
        assert result == 0.0

    def test_high_arithmetic_intensity_compute_bound(self, backend):
        """Test high AI indicates compute-bound kernel"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_MFMA_MOPS_F32"] = 1000

        counters = {
            "TCC_EA_RDREQ_sum": 100,
            "TCC_EA_RDREQ_32B_sum": 0,
            "TCC_EA_WRREQ_sum": 0,
            "TCC_EA_WRREQ_64B_sum": 0,
        }

        if backend.device_specs.arch in ("gfx942", "gfx950"):
            counters["TCC_BUBBLE_sum"] = 0

        backend._raw_data.update(get_arch_counter_names(backend, counters))

        result = compute(backend, "compute.hbm_arithmetic_intensity")
        assert result == 80.0

    def test_low_arithmetic_intensity_memory_bound(self, backend):
        """Test low AI indicates memory-bound kernel"""
        backend._raw_data = self._get_zero_flops_counters()
        backend._raw_data["SQ_INSTS_VALU_ADD_F32"] = 100

        counters = {
            "TCC_EA_RDREQ_sum": 10000,
            "TCC_EA_RDREQ_32B_sum": 0,
            "TCC_EA_WRREQ_sum": 0,
            "TCC_EA_WRREQ_64B_sum": 0,
        }

        if backend.device_specs.arch in ("gfx942", "gfx950"):
            counters["TCC_BUBBLE_sum"] = 0

        backend._raw_data.update(get_arch_counter_names(backend, counters))

        result = compute(backend, "compute.hbm_arithmetic_intensity")
        assert result == 0.01


# ═══════════════════════════════════════════════════════════════════
# RDNA4 (gfx1201) tests
# ═══════════════════════════════════════════════════════════════════


@pytest.fixture
def rdna_backend():
    """Fixture for gfx1201 (RDNA4) backend"""
    with patch(
        "metrix.backends.gfx1201.query_device_specs",
        return_value=_TEST_SPECS["gfx1201"],
    ):
        return get_backend("gfx1201")


class TestRDNA4MetricDiscovery:
    """Test gfx1201 discovers VRAM, WMMA, and LDS metrics from YAML"""

    def test_discovers_vram_bandwidth_metrics(self, rdna_backend):
        metrics = rdna_backend.get_available_metrics()
        assert "memory.hbm_read_bandwidth" in metrics
        assert "memory.hbm_write_bandwidth" in metrics
        assert "memory.hbm_bandwidth_utilization" in metrics
        assert "memory.bytes_transferred_hbm" in metrics

    def test_discovers_l2_metrics(self, rdna_backend):
        metrics = rdna_backend.get_available_metrics()
        assert "memory.l2_hit_rate" in metrics
        assert "memory.l2_bandwidth" in metrics
        assert "memory.bytes_transferred_l2" in metrics

    def test_discovers_wmma_and_lds_bandwidth_metrics(self, rdna_backend):
        metrics = rdna_backend.get_available_metrics()
        assert "compute.wmma_utilization" in metrics
        assert "compute.wmma_insts" in metrics
        assert "memory.lds_bandwidth" in metrics

    def test_required_counters_use_gl2c(self, rdna_backend):
        """RDNA4 must request GL2C_EA_* counters, not TCC_EA0_*"""
        counters = rdna_backend.get_required_counters(["memory.hbm_bandwidth_utilization"])
        gl2c_counters = [c for c in counters if c.startswith("GL2C_")]
        assert len(gl2c_counters) > 0
        tcc_counters = [c for c in counters if c.startswith("TCC_")]
        assert len(tcc_counters) == 0

    @pytest.mark.parametrize(
        "metric", ["memory.hbm_bandwidth_utilization", "memory.bytes_transferred_hbm"]
    )
    def test_combined_vram_traffic_uses_compatible_passes(self, rdna_backend, metric):
        """All 4 read buckets and 4 write counters split cleanly into 2 passes (4 GL2C/pass)."""
        counters = rdna_backend.get_required_counters([metric])
        write_counters = {
            "GL2C_EA_WRREQ_sum",
            "GL2C_EA_WRREQ_64B_sum",
            "GL2C_EA_WRREQ_128B_sum",
            "GL2C_EA_WRREQ_256B_sum",
        }
        assert {c for c in counters if c.startswith("GL2C_")} == {
            "GL2C_EA_RDREQ_32B_sum",
            "GL2C_EA_RDREQ_64B_sum",
            "GL2C_EA_RDREQ_128B_sum",
            "GL2C_EA_RDREQ_256B_sum",
            *write_counters,
        }
        passes = rdna_backend._split_counters_into_passes(counters)
        assert len(passes) == 2
        assert sorted(c for group in passes for c in group) == sorted(counters)
        assert all(sum(c.startswith("GL2C_") for c in group) <= 4 for group in passes)
        # All 4 write counters must stay co-located in one pass so residual 32B subtraction
        # compares counters from the same replay.
        assert any(write_counters <= set(group) for group in passes)

    def test_yaml_units_loaded(self, rdna_backend):
        expected_units = {
            "memory.hbm_read_bandwidth": "GB/s",
            "memory.hbm_write_bandwidth": "GB/s",
            "memory.hbm_bandwidth_utilization": "Percent",
            "memory.bytes_transferred_hbm": "Bytes",
            "memory.l2_hit_rate": "Percent",
            "memory.lds_bandwidth": "GB/s",
            "compute.wmma_utilization": "Percent",
            "compute.wmma_insts": "Count",
        }
        for metric_name, expected_unit in expected_units.items():
            actual_unit = rdna_backend._metrics[metric_name].get("unit", "")
            assert actual_unit == expected_unit, (
                f"{metric_name}: expected unit '{expected_unit}', got '{actual_unit}'"
            )

    @pytest.mark.parametrize("metric", ["ALUStalledByLDS", "LdsLatency"])
    def test_unavailable_sdk_metrics_are_explicitly_unsupported(self, rdna_backend, metric):
        assert metric not in rdna_backend.get_available_metrics()
        assert metric in rdna_backend.get_unsupported_metrics()
        reason = rdna_backend.get_unsupported_metrics()[metric].lower()
        assert "gfx1201" in reason
        assert "rocprofiler-sdk" in reason


class TestRDNA4LDSBankConflictPercent:
    metric = "memory.lds_bank_conflict_percent"

    def test_metric_contract(self, rdna_backend):
        available = rdna_backend.get_available_metrics()
        assert "memory.lds_bank_conflicts" in available
        assert self.metric in available
        assert set(rdna_backend.get_required_counters([self.metric])) == {
            "SQC_LDS_BANK_CONFLICT",
            "SQC_LDS_IDX_ACTIVE",
        }
        assert rdna_backend._metrics[self.metric]["unit"] == "Percent"
        assert "SQC_LDS_BANK_CONFLICT" not in available
        assert "SQC_LDS_IDX_ACTIVE" not in available

    def test_default_profile_collects_sqc_dependencies_once(self, rdna_backend):
        metrics = rdna_backend.get_available_metrics()
        assert len(metrics) > 6
        sqc_collections = 0

        def fake_run(_command, counters, *_args, **_kwargs):
            nonlocal sqc_collections
            values = {counter: 1 for counter in counters}
            if "SQC_LDS_IDX_ACTIVE" in counters:
                sqc_collections += 1
                values["SQC_LDS_BANK_CONFLICT"] = 40 if sqc_collections == 1 else 900
                values["SQC_LDS_IDX_ACTIVE"] = 100 if sqc_collections == 1 else 1000
            return [
                ProfileResult(
                    dispatch_id=1,
                    kernel_name="lds_kernel",
                    gpu_id=0,
                    duration_ns=1_000,
                    grid_size=(1, 1, 1),
                    workgroup_size=(1, 1, 1),
                    counters=values,
                )
            ]

        with patch.object(rdna_backend, "_run_rocprof", side_effect=fake_run):
            rdna_backend.profile("./app", metrics=metrics, num_replays=1)

        stats = rdna_backend.compute_metric_stats("dispatch_1:lds_kernel", self.metric)
        assert sqc_collections == 1
        assert stats.avg == 40


class TestRDNA4WMMAMetrics:
    """Test RDNA4 WMMA utilization and instruction count metrics (ROCm #18351)."""

    def test_required_counters(self, rdna_backend):
        assert set(rdna_backend.get_required_counters(["compute.wmma_utilization"])) == {
            "SQ_INST_CYCLES_VALU_WMMA_sum",
            "GRBM_GUI_ACTIVE",
        }
        assert set(rdna_backend.get_required_counters(["compute.wmma_insts"])) == {
            "SQ_INSTS_VEC32_VALU_WMMA_sum",
        }

    def test_wmma_utilization_normalizes_by_four_simds_per_wgp(self, rdna_backend):
        """DeviceSpecs.num_cu is WGP count (32 on R9700/RX 9070 XT) -> 128 total SIMDs."""
        # Silicon capture from R9700 wmma_probe<512>: 67,108,864 cycles / 128 SIMDs / 620,162
        rdna_backend._raw_data = {
            "SQ_INST_CYCLES_VALU_WMMA_sum": 67_108_864,
            "GRBM_GUI_ACTIVE": 620_162,
        }
        result = compute(rdna_backend, "compute.wmma_utilization")
        expected = 100.0 * 67_108_864 / (32 * 4) / 620_162
        assert result == pytest.approx(expected, rel=1e-6)
        assert 80.0 < result < 90.0

    def test_wmma_utilization_zero_cycles(self, rdna_backend):
        rdna_backend._raw_data = {
            "SQ_INST_CYCLES_VALU_WMMA_sum": 1000,
            "GRBM_GUI_ACTIVE": 0,
        }
        assert compute(rdna_backend, "compute.wmma_utilization") == 0.0

    def test_wmma_insts_matches_bf16_gemm_capture(self, rdna_backend):
        """4096^3 BF16 GEMM issues 2*4096^3 / 8192 = 16,777,216 wave32 WMMA instructions."""
        rdna_backend._raw_data = {"SQ_INSTS_VEC32_VALU_WMMA_sum": 16_777_216}
        assert compute(rdna_backend, "compute.wmma_insts") == 16_777_216

    def test_wmma_utilization_uses_correlated_aggregation(self, rdna_backend):
        assert rdna_backend._metrics["compute.wmma_utilization"]["aggregation"] == "correlated"


class TestRDNA4LDSBandwidth:
    """Test RDNA4 LDS bandwidth metric from load/store/atomic dword counters (ROCm #18351)."""

    def test_required_counters(self, rdna_backend):
        assert set(rdna_backend.get_required_counters(["memory.lds_bandwidth"])) == {
            "SQC_LDS_LOAD_DWORDS_sum",
            "SQC_LDS_STORE_DWORDS_sum",
            "SQC_LDS_ATOMIC_DWORDS_sum",
            "GRBM_COUNT",
            "GRBM_GUI_ACTIVE",
        }

    def test_lds_bandwidth_sums_load_store_and_atomic_dwords(self, rdna_backend):
        active_cycles = int(rdna_backend.device_specs.base_clock_mhz * 1000)
        rdna_backend._raw_data = {
            "SQC_LDS_LOAD_DWORDS_sum": 2_097_152,
            "SQC_LDS_STORE_DWORDS_sum": 1_048_576,
            "SQC_LDS_ATOMIC_DWORDS_sum": 262_144,
            "GRBM_COUNT": active_cycles,
            "GRBM_GUI_ACTIVE": active_cycles,
        }
        rdna_backend._current_duration_us = 10.0  # 10 us
        total_bytes = (2_097_152 + 1_048_576 + 262_144) * 4
        expected_gbs = (total_bytes / 1e9) / 10e-6
        assert compute(rdna_backend, "memory.lds_bandwidth") == pytest.approx(
            expected_gbs, rel=1e-6
        )

    def test_lds_bandwidth_zero_cycles(self, rdna_backend):
        rdna_backend._raw_data = {
            "SQC_LDS_LOAD_DWORDS_sum": 1000,
            "SQC_LDS_STORE_DWORDS_sum": 1000,
            "SQC_LDS_ATOMIC_DWORDS_sum": 0,
            "GRBM_COUNT": 0,
            "GRBM_GUI_ACTIVE": 0,
        }
        rdna_backend._current_duration_us = 10.0
        assert compute(rdna_backend, "memory.lds_bandwidth") == 0.0

    def test_lds_bandwidth_uses_correlated_aggregation(self, rdna_backend):
        assert rdna_backend._metrics["memory.lds_bandwidth"]["aggregation"] == "correlated"


class TestRDNA4VRAMReadBandwidth:
    """Test VRAM read bandwidth on gfx1201 using explicit request-size buckets."""

    def test_required_counters_include_read_size_buckets(self, rdna_backend):
        counters = set(rdna_backend.get_required_counters(["memory.hbm_read_bandwidth"]))
        assert counters == {
            "GL2C_EA_RDREQ_32B_sum",
            "GL2C_EA_RDREQ_64B_sum",
            "GL2C_EA_RDREQ_128B_sum",
            "GL2C_EA_RDREQ_256B_sum",
            "GRBM_COUNT",
            "GRBM_GUI_ACTIVE",
        }

    def test_read_bandwidth(self, rdna_backend):
        """Use every locally advertised gfx1201 read-size bucket."""
        active_cycles = int(rdna_backend.device_specs.base_clock_mhz * 1000)
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 100,
            "GL2C_EA_RDREQ_64B_sum": 200,
            "GL2C_EA_RDREQ_128B_sum": 300,
            "GL2C_EA_RDREQ_256B_sum": 400,
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna_backend._current_duration_us = 1000.0

        result = compute(rdna_backend, "memory.hbm_read_bandwidth")
        read_bytes = 100 * 32 + 200 * 64 + 300 * 128 + 400 * 256
        expected = (read_bytes / 1e9) / 0.001
        assert abs(result - expected) < 0.001

    def test_read_bandwidth_zero_cycles(self, rdna_backend):
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 100,
            "GL2C_EA_RDREQ_64B_sum": 200,
            "GL2C_EA_RDREQ_128B_sum": 300,
            "GL2C_EA_RDREQ_256B_sum": 400,
            "GRBM_GUI_ACTIVE": 0,
            "GRBM_COUNT": 0,
        }

        result = compute(rdna_backend, "memory.hbm_read_bandwidth")
        assert result == 0.0

    def test_streaming_read_256b_bucket_matches_512_mib(self, rdna_backend):
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 0,
            "GL2C_EA_RDREQ_64B_sum": 0,
            "GL2C_EA_RDREQ_128B_sum": 0,
            "GL2C_EA_RDREQ_256B_sum": 2_097_154,
            "GL2C_EA_WRREQ_sum": 0,
            "GL2C_EA_WRREQ_64B_sum": 0,
            "GL2C_EA_WRREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_256B_sum": 0,
        }

        result = compute(rdna_backend, "memory.bytes_transferred_hbm")
        assert result == pytest.approx(512 * 1024**2, rel=0.001)

    def test_hipblaslt_128b_capture_matches_bucket_read_bytes(self, rdna_backend):
        """Correct the aggregate 256B assumption for an observed 128B-heavy workload."""
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 0,
            "GL2C_EA_RDREQ_64B_sum": 0,
            "GL2C_EA_RDREQ_128B_sum": 4_721_720,
            "GL2C_EA_RDREQ_256B_sum": 98,
            "GL2C_EA_WRREQ_sum": 0,
            "GL2C_EA_WRREQ_64B_sum": 0,
            "GL2C_EA_WRREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_256B_sum": 0,
        }

        total_bytes = compute(rdna_backend, "memory.bytes_transferred_hbm")
        old_uniform_256b_bytes = 4_721_818 * 256
        assert total_bytes / 3 == pytest.approx(201_468_416)
        assert old_uniform_256b_bytes / total_bytes == pytest.approx(2.0, rel=0.001)


class TestRDNA4VRAMWriteBandwidth:
    """Test VRAM write bandwidth on gfx1201 using 4-bucket write sizes (ROCm #18351)."""

    def test_required_counters_include_write_size_buckets(self, rdna_backend):
        counters = set(rdna_backend.get_required_counters(["memory.hbm_write_bandwidth"]))
        assert counters == {
            "GL2C_EA_WRREQ_sum",
            "GL2C_EA_WRREQ_64B_sum",
            "GL2C_EA_WRREQ_128B_sum",
            "GL2C_EA_WRREQ_256B_sum",
            "GRBM_COUNT",
            "GRBM_GUI_ACTIVE",
        }
        # All 4 GL2C write counters fit in a single profiling pass.
        passes = rdna_backend._split_counters_into_passes(sorted(counters))
        assert len(passes) == 1

    def test_write_bandwidth_mixed_buckets_and_residual_32b(self, rdna_backend):
        active_cycles = int(rdna_backend.device_specs.base_clock_mhz * 1000)
        rdna_backend._raw_data = {
            "GL2C_EA_WRREQ_sum": 1000,
            "GL2C_EA_WRREQ_64B_sum": 200,
            "GL2C_EA_WRREQ_128B_sum": 300,
            "GL2C_EA_WRREQ_256B_sum": 400,
            # residual 32B = 1000 - 200 - 300 - 400 = 100
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna_backend._current_duration_us = 1000.0

        result = compute(rdna_backend, "memory.hbm_write_bandwidth")
        write_bytes = 100 * 32 + 200 * 64 + 300 * 128 + 400 * 256
        expected = (write_bytes / 1e9) / 0.001
        assert abs(result - expected) < 0.001

    def test_write_bandwidth_clamps_negative_residual_to_zero(self, rdna_backend):
        """Guard against minor counter skew where bucket sum slightly exceeds aggregate."""
        active_cycles = int(rdna_backend.device_specs.base_clock_mhz * 1000)
        rdna_backend._raw_data = {
            "GL2C_EA_WRREQ_sum": 99,
            "GL2C_EA_WRREQ_64B_sum": 0,
            "GL2C_EA_WRREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_256B_sum": 100,
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna_backend._current_duration_us = 1000.0
        expected = (100 * 256 / 1e9) / 0.001
        assert compute(rdna_backend, "memory.hbm_write_bandwidth") == pytest.approx(expected)

    def test_write_bandwidth_zero_cycles(self, rdna_backend):
        rdna_backend._raw_data = {
            "GL2C_EA_WRREQ_sum": 1000,
            "GL2C_EA_WRREQ_64B_sum": 0,
            "GL2C_EA_WRREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_256B_sum": 1000,
            "GRBM_GUI_ACTIVE": 0,
            "GRBM_COUNT": 0,
        }

        result = compute(rdna_backend, "memory.hbm_write_bandwidth")
        assert result == 0.0

    def test_streaming_write_capture_matches_output_size(self, rdna_backend):
        """A 256 MiB contiguous store populates the 256B write bucket."""
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 0,
            "GL2C_EA_RDREQ_64B_sum": 0,
            "GL2C_EA_RDREQ_128B_sum": 0,
            "GL2C_EA_RDREQ_256B_sum": 0,
            "GL2C_EA_WRREQ_sum": 1_039_965,
            "GL2C_EA_WRREQ_64B_sum": 0,
            "GL2C_EA_WRREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_256B_sum": 1_039_965,
        }

        result = compute(rdna_backend, "memory.bytes_transferred_hbm")
        assert result == pytest.approx(256 * 1024**2, rel=0.02)

    def test_strided_64b_write_capture_eliminates_4x_overcount(self, rdna_backend):
        """Silicon R9700 64B-strided write capture (~62.5 MiB) no longer overcounts 4x."""
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 0,
            "GL2C_EA_RDREQ_64B_sum": 0,
            "GL2C_EA_RDREQ_128B_sum": 0,
            "GL2C_EA_RDREQ_256B_sum": 0,
            "GL2C_EA_WRREQ_sum": 1_024_000,
            "GL2C_EA_WRREQ_64B_sum": 1_024_000,
            "GL2C_EA_WRREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_256B_sum": 0,
        }
        total_bytes = compute(rdna_backend, "memory.bytes_transferred_hbm")
        old_uniform_256b_bytes = 1_024_000 * 256
        assert total_bytes == 1_024_000 * 64
        assert old_uniform_256b_bytes / total_bytes == pytest.approx(4.0)


class TestRDNA4BandwidthUtilization:
    """Test VRAM bandwidth utilization % on gfx1201"""

    def test_utilization_percentage(self, rdna_backend):
        """Known traffic / known peak -> predictable %"""
        active_cycles = int(rdna_backend.device_specs.base_clock_mhz * 1000)
        peak_bw = rdna_backend.device_specs.hbm_bandwidth_gbs

        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 0,
            "GL2C_EA_RDREQ_64B_sum": 0,
            "GL2C_EA_RDREQ_128B_sum": 300,
            "GL2C_EA_RDREQ_256B_sum": 700,
            "GL2C_EA_WRREQ_sum": 500,
            "GL2C_EA_WRREQ_64B_sum": 100,
            "GL2C_EA_WRREQ_128B_sum": 150,
            "GL2C_EA_WRREQ_256B_sum": 200,
            # residual 32B writes = 50
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna_backend._current_duration_us = 1000.0  # 1 ms

        result = compute(rdna_backend, "memory.hbm_bandwidth_utilization")
        read_bytes = 300 * 128 + 700 * 256
        write_bytes = 50 * 32 + 100 * 64 + 150 * 128 + 200 * 256
        expected_bw = ((read_bytes + write_bytes) / 1e9) / 0.001
        expected_pct = expected_bw / peak_bw * 100
        assert abs(result - expected_pct) < 0.01

    def test_utilization_zero_traffic(self, rdna_backend):
        active_cycles = int(rdna_backend.device_specs.base_clock_mhz * 1000)
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 0,
            "GL2C_EA_RDREQ_64B_sum": 0,
            "GL2C_EA_RDREQ_128B_sum": 0,
            "GL2C_EA_RDREQ_256B_sum": 0,
            "GL2C_EA_WRREQ_sum": 0,
            "GL2C_EA_WRREQ_64B_sum": 0,
            "GL2C_EA_WRREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_256B_sum": 0,
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna_backend._current_duration_us = 1000.0

        result = compute(rdna_backend, "memory.hbm_bandwidth_utilization")
        assert result == 0.0

    def test_utilization_zero_cycles(self, rdna_backend):
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 0,
            "GL2C_EA_RDREQ_64B_sum": 0,
            "GL2C_EA_RDREQ_128B_sum": 30,
            "GL2C_EA_RDREQ_256B_sum": 70,
            "GL2C_EA_WRREQ_sum": 100,
            "GL2C_EA_WRREQ_64B_sum": 0,
            "GL2C_EA_WRREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_256B_sum": 100,
            "GRBM_GUI_ACTIVE": 0,
        }

        result = compute(rdna_backend, "memory.hbm_bandwidth_utilization")
        assert result == 0.0


class TestRDNA4BytesTransferred:
    """Test total VRAM bytes transferred on gfx1201"""

    @pytest.mark.parametrize("read_size", [32, 64, 128, 256])
    @pytest.mark.parametrize("write_size", [32, 64, 128, 256])
    def test_each_read_and_write_size_in_combined_metrics(
        self, rdna_backend, read_size, write_size
    ):
        rdna_backend._raw_data = {
            f"GL2C_EA_RDREQ_{size}B_sum": 100 if size == read_size else 0
            for size in [32, 64, 128, 256]
        }
        rdna_backend._raw_data.update(
            {
                "GL2C_EA_WRREQ_sum": 7,
                "GL2C_EA_WRREQ_64B_sum": 7 if write_size == 64 else 0,
                "GL2C_EA_WRREQ_128B_sum": 7 if write_size == 128 else 0,
                "GL2C_EA_WRREQ_256B_sum": 7 if write_size == 256 else 0,
                "GRBM_COUNT": 2000,
                "GRBM_GUI_ACTIVE": 1000,
            }
        )
        rdna_backend._current_duration_us = 10.0
        expected_bytes = 100 * read_size + 7 * write_size
        assert compute(rdna_backend, "memory.bytes_transferred_hbm") == expected_bytes
        expected_utilization = (
            expected_bytes * 2 / 10.0 / 1e3 / rdna_backend.device_specs.hbm_bandwidth_gbs * 100
        )
        assert compute(rdna_backend, "memory.hbm_bandwidth_utilization") == pytest.approx(
            expected_utilization
        )

    @pytest.mark.parametrize("change_population", [False, True])
    @pytest.mark.parametrize("aggregate_by_kernel", [False, True])
    def test_combined_metrics_profile_across_passes(
        self, rdna_backend, change_population, aggregate_by_kernel
    ):
        """Exercise pass splitting, dispatch correlation, and both public results."""
        metrics = ["memory.bytes_transferred_hbm", "memory.hbm_bandwidth_utilization"]
        values = {
            "GL2C_EA_RDREQ_32B_sum": 100,
            "GL2C_EA_RDREQ_64B_sum": 200,
            "GL2C_EA_RDREQ_128B_sum": 300,
            "GL2C_EA_RDREQ_256B_sum": 400,
            "GL2C_EA_WRREQ_sum": 500,
            "GL2C_EA_WRREQ_64B_sum": 100,
            "GL2C_EA_WRREQ_128B_sum": 150,
            "GL2C_EA_WRREQ_256B_sum": 200,
            "GRBM_COUNT": 2000,
            "GRBM_GUI_ACTIVE": 1000,
        }
        calls = []

        def run_pass(command, counters, kernel_filter, **kwargs):
            calls.append(counters)
            assert sum(c.startswith("GL2C_") for c in counters) <= 4
            return [
                ProfileResult(
                    dispatch_id=1 if change_population and len(calls) == 2 else 0,
                    kernel_name="mixed_traffic",
                    gpu_id=0,
                    duration_ns=10_000,
                    grid_size=(256, 1, 1),
                    workgroup_size=(256, 1, 1),
                    counters={c: values[c] for c in counters},
                )
            ]

        with patch.object(rdna_backend, "_run_rocprof", side_effect=run_pass):
            if change_population:
                with pytest.raises(RuntimeError, match="launched different kernels than run 1"):
                    rdna_backend.profile(
                        "./target", metrics, num_replays=1, aggregate_by_kernel=aggregate_by_kernel
                    )
                return
            rdna_backend.profile(
                "./target", metrics, num_replays=1, aggregate_by_kernel=aggregate_by_kernel
            )

        assert len(calls) == 2
        key = "mixed_traffic" if aggregate_by_kernel else "dispatch_0:mixed_traffic"
        stats = rdna_backend._metric_aggregated[key]
        read_bytes = 100 * 32 + 200 * 64 + 300 * 128 + 400 * 256
        write_bytes = 50 * 32 + 100 * 64 + 150 * 128 + 200 * 256
        expected_bytes = read_bytes + write_bytes
        assert stats[metrics[0]].avg == expected_bytes
        assert stats[metrics[1]].avg == pytest.approx(
            expected_bytes * 2 / 10.0 / 1e3 / rdna_backend.device_specs.hbm_bandwidth_gbs * 100
        )

    def test_bytes_read_and_write(self, rdna_backend):
        """Count explicit read and write buckets with residual 32B writes."""
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 100,
            "GL2C_EA_RDREQ_64B_sum": 200,
            "GL2C_EA_RDREQ_128B_sum": 300,
            "GL2C_EA_RDREQ_256B_sum": 700,
            "GL2C_EA_WRREQ_sum": 500,
            "GL2C_EA_WRREQ_64B_sum": 100,
            "GL2C_EA_WRREQ_128B_sum": 150,
            "GL2C_EA_WRREQ_256B_sum": 200,
        }

        result = compute(rdna_backend, "memory.bytes_transferred_hbm")
        read_bytes = 100 * 32 + 200 * 64 + 300 * 128 + 700 * 256
        write_bytes = 50 * 32 + 100 * 64 + 150 * 128 + 200 * 256
        assert result == read_bytes + write_bytes

    def test_bytes_zero_traffic(self, rdna_backend):
        rdna_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 0,
            "GL2C_EA_RDREQ_64B_sum": 0,
            "GL2C_EA_RDREQ_128B_sum": 0,
            "GL2C_EA_RDREQ_256B_sum": 0,
            "GL2C_EA_WRREQ_sum": 0,
            "GL2C_EA_WRREQ_64B_sum": 0,
            "GL2C_EA_WRREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_256B_sum": 0,
        }

        result = compute(rdna_backend, "memory.bytes_transferred_hbm")
        assert result == 0


# ═══════════════════════════════════════════════════════════════════
# RDNA2 (gfx1030) tests
# ═══════════════════════════════════════════════════════════════════


@pytest.fixture
def rdna2_backend():
    """Fixture for gfx1030 (RDNA2) backend"""
    with patch(
        "metrix.backends.gfx1030.query_device_specs",
        return_value=_TEST_SPECS["gfx1030"],
    ):
        return get_backend("gfx1030")


# Read traffic decomposed across the 4 size buckets exposed on RDNA2:
#   100×32B + 200×64B + 50×96B + 25×128B = 3200 + 12800 + 4800 + 3200 = 24000 B
_RDNA2_READ_BYTES = 100 * 32 + 200 * 64 + 50 * 96 + 25 * 128
# Write traffic with 32B residual: 64B_sum=100 (100×64=6400 B),
#   MC_WRREQ_sum=250 → residual 150 attributed to 32B (150×32=4800 B), total 11200 B.
_RDNA2_WRITE_64B_SUM = 100
_RDNA2_WRITE_MC_SUM = 250
_RDNA2_WRITE_BYTES = _RDNA2_WRITE_64B_SUM * 64 + (_RDNA2_WRITE_MC_SUM - _RDNA2_WRITE_64B_SUM) * 32


def _rdna2_read_counters():
    return {
        "GL2C_EA_RDREQ_32B_sum": 100,
        "GL2C_EA_RDREQ_64B_sum": 200,
        "GL2C_EA_RDREQ_96B_sum": 50,
        "GL2C_EA_RDREQ_128B_sum": 25,
    }


def _rdna2_write_counters():
    return {
        "GL2C_EA_WRREQ_64B_sum": _RDNA2_WRITE_64B_SUM,
        "GL2C_MC_WRREQ_sum": _RDNA2_WRITE_MC_SUM,
    }


class TestRDNA2MetricDiscovery:
    """Test gfx1030 discovers VRAM bandwidth metrics from YAML"""

    def test_discovers_vram_bandwidth_metrics(self, rdna2_backend):
        metrics = rdna2_backend.get_available_metrics()
        assert "memory.hbm_read_bandwidth" in metrics
        assert "memory.hbm_write_bandwidth" in metrics
        assert "memory.hbm_bandwidth_utilization" in metrics
        assert "memory.bytes_transferred_hbm" in metrics

    def test_required_counters_use_per_size_buckets(self, rdna2_backend):
        """RDNA2 must request per-size GL2C_EA_RDREQ_*B_sum, not the gfx1201 aggregate"""
        counters = set(rdna2_backend.get_required_counters(["memory.hbm_read_bandwidth"]))
        for size in ("32B", "64B", "96B", "128B"):
            assert f"GL2C_EA_RDREQ_{size}_sum" in counters
        assert "GL2C_EA_RDREQ_sum" not in counters

    def test_texture_addresser_counters_are_flat_not_buffer(self, rdna2_backend):
        """gfx1030 exposes TA_FLAT_* wavefront counters; TA_BUFFER_* do not exist.

        Verified against `rocprofv3 --list-avail` on an RX 6800 XT.
        """
        metrics = set(rdna2_backend.get_available_metrics())
        assert "TA_FLAT_LOAD_WAVEFRONTS_sum" in metrics
        assert "TA_FLAT_STORE_WAVEFRONTS_sum" in metrics
        assert "TA_BUFFER_LOAD_WAVEFRONTS_sum" not in metrics
        assert "TA_BUFFER_STORE_WAVEFRONTS_sum" not in metrics

    def test_occupancy_metric_is_per_cu_not_per_active_cu(self, rdna2_backend):
        """gfx1030 has MeanOccupancyPerCU only; MeanOccupancyPerActiveCU is absent."""
        metrics = set(rdna2_backend.get_available_metrics())
        assert "MeanOccupancyPerCU" in metrics
        assert "MeanOccupancyPerActiveCU" not in metrics


class TestRDNA2VRAMReadBandwidth:
    """gfx1030 sums per-size GL2C_EA_RDREQ buckets (no aggregate _sum exists)"""

    def test_read_bandwidth_per_size_buckets(self, rdna2_backend):
        active_cycles = int(rdna2_backend.device_specs.base_clock_mhz * 1000)
        rdna2_backend._raw_data = {
            **_rdna2_read_counters(),
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna2_backend._current_duration_us = 1000.0  # 1 ms

        result = compute(rdna2_backend, "memory.hbm_read_bandwidth")
        expected = (_RDNA2_READ_BYTES / 1e9) / 0.001
        assert abs(result - expected) < 1e-6

    def test_read_bandwidth_zero_cycles(self, rdna2_backend):
        rdna2_backend._raw_data = {
            **_rdna2_read_counters(),
            "GRBM_GUI_ACTIVE": 0,
            "GRBM_COUNT": 0,
        }
        rdna2_backend._current_duration_us = 0.0
        assert compute(rdna2_backend, "memory.hbm_read_bandwidth") == 0.0


class TestRDNA2VRAMWriteBandwidth:
    """gfx1030 only exposes the 64B write bucket; residual := MC_WRREQ_sum - 64B_sum @ 32B"""

    def test_write_bandwidth_with_32B_residual(self, rdna2_backend):
        active_cycles = int(rdna2_backend.device_specs.base_clock_mhz * 1000)
        rdna2_backend._raw_data = {
            **_rdna2_write_counters(),
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna2_backend._current_duration_us = 1000.0

        result = compute(rdna2_backend, "memory.hbm_write_bandwidth")
        expected = (_RDNA2_WRITE_BYTES / 1e9) / 0.001
        assert abs(result - expected) < 1e-6

    def test_write_bandwidth_zero_cycles(self, rdna2_backend):
        rdna2_backend._raw_data = {
            **_rdna2_write_counters(),
            "GRBM_GUI_ACTIVE": 0,
            "GRBM_COUNT": 0,
        }
        rdna2_backend._current_duration_us = 0.0
        assert compute(rdna2_backend, "memory.hbm_write_bandwidth") == 0.0


class TestRDNA2BandwidthUtilization:
    """Combined read+write traffic / peak BW * 100"""

    def test_utilization_percentage(self, rdna2_backend):
        active_cycles = int(rdna2_backend.device_specs.base_clock_mhz * 1000)
        peak_bw = rdna2_backend.device_specs.hbm_bandwidth_gbs

        rdna2_backend._raw_data = {
            **_rdna2_read_counters(),
            **_rdna2_write_counters(),
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna2_backend._current_duration_us = 1000.0

        result = compute(rdna2_backend, "memory.hbm_bandwidth_utilization")
        expected_bw = ((_RDNA2_READ_BYTES + _RDNA2_WRITE_BYTES) / 1e9) / 0.001
        expected_pct = expected_bw / peak_bw * 100
        assert abs(result - expected_pct) < 1e-6


class TestRDNA2BytesTransferred:
    """Total bytes through L2 -> Fabric (no time term, PERF_LEVEL-independent)"""

    def test_bytes_read_and_write(self, rdna2_backend):
        rdna2_backend._raw_data = {
            **_rdna2_read_counters(),
            **_rdna2_write_counters(),
        }
        result = compute(rdna2_backend, "memory.bytes_transferred_hbm")
        assert result == _RDNA2_READ_BYTES + _RDNA2_WRITE_BYTES


# ═══════════════════════════════════════════════════════════════════
# RDNA 3.5 (gfx1150, gfx1151) tests
#
# gfx1150 is the Strix Point APU and gfx1151 the Strix Halo APU. Like gfx1030
# they expose per-size GL2C_EA_RDREQ_{32,64,96,128}B_sum buckets and only the
# 64B GL2C_EA_WRREQ bucket. The aggregate GL2C_EA_RDREQ_sum / GL2C_EA_WRREQ_sum
# counters that gfx1201 has built-in are NOT available on either, so the YAML
# routes both through the same expressions as gfx1030.
# ═══════════════════════════════════════════════════════════════════


@pytest.fixture(params=["gfx1150", "gfx1151"])
def rdna35_backend(request):
    """Fixture for the RDNA 3.5 APU backends (Strix Point / Strix Halo)"""
    arch = request.param
    with patch(
        f"metrix.backends.{arch}.query_device_specs",
        return_value=_TEST_SPECS[arch],
    ):
        return get_backend(arch)


# Reuse the same synthetic counter values as the RDNA2 tests; RDNA 3.5 uses
# the identical YAML expression so the expected outputs match exactly.
_RDNA35_READ_BYTES = _RDNA2_READ_BYTES
_RDNA35_WRITE_BYTES = _RDNA2_WRITE_BYTES
_rdna35_read_counters = _rdna2_read_counters
_rdna35_write_counters = _rdna2_write_counters


class TestRDNA35MetricDiscovery:
    """RDNA 3.5 must surface the same RDNA bandwidth metrics as gfx1030"""

    def test_discovers_vram_bandwidth_metrics(self, rdna35_backend):
        metrics = rdna35_backend.get_available_metrics()
        assert "memory.hbm_read_bandwidth" in metrics
        assert "memory.hbm_write_bandwidth" in metrics
        assert "memory.hbm_bandwidth_utilization" in metrics
        assert "memory.bytes_transferred_hbm" in metrics

    def test_discovers_l2_metrics(self, rdna35_backend):
        metrics = rdna35_backend.get_available_metrics()
        assert "memory.l2_hit_rate" in metrics
        assert "memory.l2_bandwidth" in metrics
        assert "memory.bytes_transferred_l2" in metrics

    def test_required_counters_use_per_size_buckets(self, rdna35_backend):
        """RDNA 3.5 must request per-size GL2C_EA_RDREQ_*B_sum, not the gfx1201 aggregate"""
        counters = set(rdna35_backend.get_required_counters(["memory.hbm_read_bandwidth"]))
        for size in ("32B", "64B", "96B", "128B"):
            assert f"GL2C_EA_RDREQ_{size}_sum" in counters
        assert "GL2C_EA_RDREQ_sum" not in counters

    def test_required_counters_use_mc_wrreq_for_writes(self, rdna35_backend):
        """RDNA 3.5 must derive total writes from GL2C_MC_WRREQ_sum + 64B bucket"""
        counters = set(rdna35_backend.get_required_counters(["memory.hbm_write_bandwidth"]))
        assert "GL2C_EA_WRREQ_64B_sum" in counters
        assert "GL2C_MC_WRREQ_sum" in counters
        assert "GL2C_EA_WRREQ_sum" not in counters


class TestRDNA35VRAMReadBandwidth:
    """RDNA 3.5 sums per-size GL2C_EA_RDREQ buckets (mirrors gfx1030)"""

    def test_read_bandwidth_per_size_buckets(self, rdna35_backend):
        active_cycles = int(rdna35_backend.device_specs.base_clock_mhz * 1000)
        rdna35_backend._raw_data = {
            **_rdna35_read_counters(),
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna35_backend._current_duration_us = 1000.0  # 1 ms

        result = compute(rdna35_backend, "memory.hbm_read_bandwidth")
        expected = (_RDNA35_READ_BYTES / 1e9) / 0.001
        assert abs(result - expected) < 1e-6

    def test_read_bandwidth_zero_cycles(self, rdna35_backend):
        rdna35_backend._raw_data = {
            **_rdna35_read_counters(),
            "GRBM_GUI_ACTIVE": 0,
            "GRBM_COUNT": 0,
        }
        rdna35_backend._current_duration_us = 0.0
        assert compute(rdna35_backend, "memory.hbm_read_bandwidth") == 0.0


class TestRDNA35VRAMWriteBandwidth:
    """RDNA 3.5 only exposes the 64B write bucket; residual := MC_WRREQ_sum - 64B_sum @ 32B"""

    def test_write_bandwidth_with_32B_residual(self, rdna35_backend):
        active_cycles = int(rdna35_backend.device_specs.base_clock_mhz * 1000)
        rdna35_backend._raw_data = {
            **_rdna35_write_counters(),
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna35_backend._current_duration_us = 1000.0

        result = compute(rdna35_backend, "memory.hbm_write_bandwidth")
        expected = (_RDNA35_WRITE_BYTES / 1e9) / 0.001
        assert abs(result - expected) < 1e-6

    def test_write_bandwidth_zero_cycles(self, rdna35_backend):
        rdna35_backend._raw_data = {
            **_rdna35_write_counters(),
            "GRBM_GUI_ACTIVE": 0,
            "GRBM_COUNT": 0,
        }
        rdna35_backend._current_duration_us = 0.0
        assert compute(rdna35_backend, "memory.hbm_write_bandwidth") == 0.0


class TestRDNA35BandwidthUtilization:
    """Combined read+write traffic / peak BW * 100"""

    def test_utilization_percentage(self, rdna35_backend):
        active_cycles = int(rdna35_backend.device_specs.base_clock_mhz * 1000)
        peak_bw = rdna35_backend.device_specs.hbm_bandwidth_gbs

        rdna35_backend._raw_data = {
            **_rdna35_read_counters(),
            **_rdna35_write_counters(),
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna35_backend._current_duration_us = 1000.0

        result = compute(rdna35_backend, "memory.hbm_bandwidth_utilization")
        expected_bw = ((_RDNA35_READ_BYTES + _RDNA35_WRITE_BYTES) / 1e9) / 0.001
        expected_pct = expected_bw / peak_bw * 100
        assert abs(result - expected_pct) < 1e-6

    def test_utilization_zero_traffic(self, rdna35_backend):
        active_cycles = int(rdna35_backend.device_specs.base_clock_mhz * 1000)
        rdna35_backend._raw_data = {
            "GL2C_EA_RDREQ_32B_sum": 0,
            "GL2C_EA_RDREQ_64B_sum": 0,
            "GL2C_EA_RDREQ_96B_sum": 0,
            "GL2C_EA_RDREQ_128B_sum": 0,
            "GL2C_EA_WRREQ_64B_sum": 0,
            "GL2C_MC_WRREQ_sum": 0,
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna35_backend._current_duration_us = 1000.0
        assert compute(rdna35_backend, "memory.hbm_bandwidth_utilization") == 0.0


class TestRDNA35BytesTransferred:
    """Total bytes through L2 -> Fabric (no time term, PERF_LEVEL-independent)"""

    def test_bytes_read_and_write(self, rdna35_backend):
        rdna35_backend._raw_data = {
            **_rdna35_read_counters(),
            **_rdna35_write_counters(),
        }
        result = compute(rdna35_backend, "memory.bytes_transferred_hbm")
        assert result == _RDNA35_READ_BYTES + _RDNA35_WRITE_BYTES


class TestRDNA35L2Metrics:
    """RDNA 3.5 reuses gfx1030's GL2C_HIT/GL2C_MISS L2 expressions"""

    def test_l2_hit_rate(self, rdna35_backend):
        rdna35_backend._raw_data = {"GL2C_HIT_sum": 800, "GL2C_MISS_sum": 200}
        result = compute(rdna35_backend, "memory.l2_hit_rate")
        assert abs(result - 80.0) < 1e-9

    def test_bytes_transferred_l2(self, rdna35_backend):
        rdna35_backend._raw_data = {"GL2C_HIT_sum": 100, "GL2C_MISS_sum": 50}
        result = compute(rdna35_backend, "memory.bytes_transferred_l2")
        assert result == (100 + 50) * 128


class TestRDNA35LdsMetricAvailability:
    """gfx1150 lacks two LDS-related derived counters that gfx1151 has.

    `rocprofv3 --list-avail` on Strix Point (ROCm 7.2.4) reports neither
    ALUStalledByLDS nor LdsLatency, so the YAML must not offer them there.
    """

    _LDS_ONLY_ON_HALO = ("ALUStalledByLDS", "LdsLatency")

    def test_strix_point_omits_lds_counters(self):
        with patch(
            "metrix.backends.gfx1150.query_device_specs",
            return_value=_TEST_SPECS["gfx1150"],
        ):
            metrics = get_backend("gfx1150").get_available_metrics()
        for name in self._LDS_ONLY_ON_HALO:
            assert name not in metrics

    def test_strix_halo_keeps_lds_counters(self):
        with patch(
            "metrix.backends.gfx1151.query_device_specs",
            return_value=_TEST_SPECS["gfx1151"],
        ):
            metrics = get_backend("gfx1151").get_available_metrics()
        for name in self._LDS_ONLY_ON_HALO:
            assert name in metrics


# ═══════════════════════════════════════════════════════════════════
# RDNA3 APU (gfx1103) tests
# ═══════════════════════════════════════════════════════════════════


class TestPhoenixHasNoCounterMetrics:
    """gfx1103 has no hardware counters, so it is in no `architectures:` list."""

    def test_gfx1103_exposes_no_metrics(self):
        with patch(
            "metrix.backends.gfx1103.query_device_specs",
            return_value=_TEST_SPECS["gfx1103"],
        ):
            backend = get_backend("gfx1103")
        assert backend.get_available_metrics() == []

    def test_gating_is_on_arch_not_backend_class(self):
        """The very same GFX1103Backend yields metrics when its specs say gfx1100.

        Proves the empty set above comes from the YAML architecture lists rather
        than from anything in the class, and doubles as a positive control: if
        counter_defs.yaml failed to load, this assertion would fail too.
        """
        as_gfx1100 = replace(_TEST_SPECS["gfx1103"], arch="gfx1100")
        with patch(
            "metrix.backends.gfx1103.query_device_specs",
            return_value=as_gfx1100,
        ):
            metrics = get_backend("gfx1103").get_available_metrics()
        assert "compute.gpu_utilization" in metrics


# ═══════════════════════════════════════════════════════════════════
# RDNA3 (gfx1100) tests
# ═══════════════════════════════════════════════════════════════════

# The metrics validated on a Radeon Pro W7900 at profile_standard.
_GFX1100_SAFE_METRICS = {
    "compute.gpu_utilization",
    "GPUBusy",
    "Wavefronts",
    "VALUInsts",
    "SALUInsts",
    "OccupancyPercent",
    "memory.hbm_read_bandwidth",
    "memory.hbm_write_bandwidth",
    "memory.hbm_bandwidth_utilization",
    "memory.bytes_transferred_hbm",
    "memory.lds_bank_conflicts",
    "memory.lds_bank_conflict_percent",
}

# Every metric main offered on gfx1100; each is now either safe or unsupported.
_MAIN_GFX1100_METRICS = {
    "compute.gpu_utilization",
    "OccupancyPercent",
    "MemUnitBusy",
    "WriteUnitStalled",
    "VALUInsts",
    "SALUInsts",
    "Wavefronts",
    "WAVE_DEP_WAIT",
    "WAVE_ISSUE_WAIT",
    "L2CacheHit",
    "GPUBusy",
    "ALUStalledByLDS",
    "LdsLatency",
    "MeanOccupancyPerActiveCU",
    "TA_BUSY_avr",
    "TA_BUFFER_LOAD_WAVEFRONTS_sum",
    "TA_BUFFER_STORE_WAVEFRONTS_sum",
    "memory.l2_hit_rate",
    "memory.l2_bandwidth",
    "memory.bytes_transferred_l2",
    "memory.lds_bank_conflicts",
    "memory.hbm_read_bandwidth",
    "memory.hbm_write_bandwidth",
    "memory.hbm_bandwidth_utilization",
    "memory.bytes_transferred_hbm",
}

_VRAM_METRICS = (
    "memory.hbm_read_bandwidth",
    "memory.hbm_write_bandwidth",
    "memory.hbm_bandwidth_utilization",
    "memory.bytes_transferred_hbm",
)

# Mixed request sizes: 10x32B + 20x64B + 30x96B + 40x128B read, and 100 64-byte
# writes out of 150 write requests (the other 50 at 32 bytes).
_RDNA3_READS = {
    "GL2C_EA_RDREQ_32B_sum": 10,
    "GL2C_EA_RDREQ_64B_sum": 20,
    "GL2C_EA_RDREQ_96B_sum": 30,
    "GL2C_EA_RDREQ_128B_sum": 40,
}
_RDNA3_READ_BYTES = 10 * 32 + 20 * 64 + 30 * 96 + 40 * 128
_RDNA3_WRITES = {"GL2C_EA_WRREQ_64B_sum": 100, "GL2C_MC_WRREQ_sum": 150}
_RDNA3_WRITE_BYTES = 100 * 64 + 50 * 32

# One dispatch of a 1 GiB stream copy: 128-byte reads, and 64-byte writes with no
# 32-byte residual.
_STREAM_COPY = {
    "GL2C_EA_RDREQ_32B_sum": 0,
    "GL2C_EA_RDREQ_64B_sum": 0,
    "GL2C_EA_RDREQ_96B_sum": 0,
    "GL2C_EA_RDREQ_128B_sum": 2**30 // 128,
    "GL2C_EA_WRREQ_64B_sum": 2**30 // 64,
    "GL2C_MC_WRREQ_sum": 2**30 // 64,
}


@pytest.fixture
def rdna3_backend():
    """gfx1100 backend with the W7900 Dual Slot's device specs"""
    with patch(
        "metrix.backends.gfx1100.query_device_specs",
        return_value=_TEST_SPECS["gfx1100"],
    ):
        return get_backend("gfx1100")


class TestRDNA3MetricDiscovery:
    """The gfx1100 metric set is the probe-validated safe set and nothing else"""

    def test_available_metrics_are_the_safe_set(self, rdna3_backend):
        assert set(rdna3_backend.get_available_metrics()) == _GFX1100_SAFE_METRICS

    def test_every_other_main_metric_is_unsupported_with_a_reason(self, rdna3_backend):
        unsupported = rdna3_backend.get_unsupported_metrics()
        assert set(unsupported) == _MAIN_GFX1100_METRICS - _GFX1100_SAFE_METRICS
        for metric, reason in unsupported.items():
            assert "gfx1100" in reason, metric
            assert reason.endswith(".") and ". " not in reason, f"{metric}: one sentence"

    def test_safe_set_adds_only_the_lds_conflict_percent(self):
        added = _GFX1100_SAFE_METRICS - _MAIN_GFX1100_METRICS
        assert added == {"memory.lds_bank_conflict_percent"}

    @pytest.mark.parametrize(
        "metric", ["TA_BUFFER_LOAD_WAVEFRONTS_sum", "TA_BUFFER_STORE_WAVEFRONTS_sum"]
    )
    def test_ta_buffer_wavefront_counts_are_not_validated(self, rdna3_backend, metric):
        assert rdna3_backend.get_unsupported_metrics()[metric] == "Not validated on gfx1100."


class TestRDNA3VRAMReadBandwidth:
    """gfx1100 reads: 32-, 64-, 96- and 128-byte GL2C_EA_RDREQ buckets"""

    def test_read_bandwidth_uses_each_request_size(self, rdna3_backend):
        active_cycles = int(rdna3_backend.device_specs.base_clock_mhz * 1000)
        rdna3_backend._raw_data = {
            **_RDNA3_READS,
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna3_backend._current_duration_us = 1000.0
        result = compute(rdna3_backend, "memory.hbm_read_bandwidth")
        assert abs(result - (_RDNA3_READ_BYTES / 1e9) / 0.001) < 1e-9

    def test_read_bandwidth_zero_cycles(self, rdna3_backend):
        rdna3_backend._raw_data = {**_RDNA3_READS, "GRBM_GUI_ACTIVE": 0, "GRBM_COUNT": 0}
        rdna3_backend._current_duration_us = 0.0
        assert compute(rdna3_backend, "memory.hbm_read_bandwidth") == 0.0


class TestRDNA3VRAMWriteBandwidth:
    """gfx1100 writes: 64-byte requests, the rest of GL2C_MC_WRREQ at 32 bytes"""

    def test_write_bandwidth_with_32B_residual(self, rdna3_backend):
        active_cycles = int(rdna3_backend.device_specs.base_clock_mhz * 1000)
        rdna3_backend._raw_data = {
            **_RDNA3_WRITES,
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna3_backend._current_duration_us = 1000.0
        result = compute(rdna3_backend, "memory.hbm_write_bandwidth")
        assert abs(result - (_RDNA3_WRITE_BYTES / 1e9) / 0.001) < 1e-9


class TestRDNA3BandwidthUtilization:
    def test_percent_of_the_board_peak(self, rdna3_backend):
        active_cycles = int(rdna3_backend.device_specs.base_clock_mhz * 1000)
        rdna3_backend._raw_data = {
            **_RDNA3_READS,
            **_RDNA3_WRITES,
            "GRBM_GUI_ACTIVE": active_cycles,
            "GRBM_COUNT": active_cycles,
        }
        rdna3_backend._current_duration_us = 1000.0
        result = compute(rdna3_backend, "memory.hbm_bandwidth_utilization")
        gbs = ((_RDNA3_READ_BYTES + _RDNA3_WRITE_BYTES) / 1e9) / 0.001
        assert abs(result - gbs / 863.232 * 100) < 1e-9


class TestRDNA3BytesTransferred:
    def test_stream_copy_counters_give_one_gib_each_way(self, rdna3_backend):
        rdna3_backend._raw_data = dict(_STREAM_COPY)
        result = compute(rdna3_backend, "memory.bytes_transferred_hbm")
        assert result == 2 * 2**30

    @pytest.mark.parametrize("metric", _VRAM_METRICS)
    def test_vram_metrics_are_correlated(self, rdna3_backend, metric):
        assert rdna3_backend._metrics[metric].get("aggregation") == "correlated"

    def test_by_kernel_the_bytes_sum_a_runs_dispatches(self, rdna3_backend):
        """As on gfx1201: two dispatches of a kernel in one run report both dispatches' bytes."""
        results = []
        for dispatch_id in (1, 2):
            result = ProfileResult(
                dispatch_id, "copy", 0, 4_000_000, (1, 1, 1), (1, 1, 1), dict(_STREAM_COPY)
            )
            result.run_id = 0
            results.append(result)
        metric = "memory.bytes_transferred_hbm"
        per_dispatch = 2 * 2**30
        by_kernel = rdna3_backend._aggregate_correlated_metric_stats(results, [metric], True)
        assert by_kernel["copy"][metric].avg == 2 * per_dispatch
        by_dispatch = rdna3_backend._aggregate_correlated_metric_stats(results, [metric], False)
        assert {stats[metric].avg for stats in by_dispatch.values()} == {per_dispatch}


class TestRDNA3L2Metrics:
    """GL2C_HIT/GL2C_MISS miscount on gfx1100, so no L2 metric is offered"""

    @pytest.mark.parametrize(
        "metric",
        ["memory.l2_hit_rate", "L2CacheHit", "memory.bytes_transferred_l2", "memory.l2_bandwidth"],
    )
    def test_l2_metrics_are_unsupported(self, rdna3_backend, metric):
        assert metric not in rdna3_backend.get_available_metrics()
        assert "GL2C_HIT" in rdna3_backend.get_unsupported_metrics()[metric]


class TestRDNA3LDSBankConflicts:
    """Both LDS metrics come from SQC_LDS_BANK_CONFLICT, not the SDK's LDSBankConflict"""

    def test_conflict_percent(self, rdna3_backend):
        metric = "memory.lds_bank_conflict_percent"
        assert set(rdna3_backend.get_required_counters([metric])) == {
            "SQC_LDS_BANK_CONFLICT",
            "SQC_LDS_IDX_ACTIVE",
        }
        assert rdna3_backend._metrics[metric]["aggregation"] == "samples"
        assert rdna3_backend._metrics[metric]["weight_counter"] == "SQC_LDS_IDX_ACTIVE"
        # A 4-way conflict: 4 active cycles per access, 3 of them stalled.
        rdna3_backend._raw_data = {
            "SQC_LDS_BANK_CONFLICT": 3 * 4096,
            "SQC_LDS_IDX_ACTIVE": 4 * 4096,
        }
        assert compute(rdna3_backend, metric) == 75.0

    def test_conflicts_per_lds_instruction(self, rdna3_backend):
        metric = "memory.lds_bank_conflicts"
        assert set(rdna3_backend.get_required_counters([metric])) == {
            "SQC_LDS_BANK_CONFLICT",
            "SQ_INSTS_LDS",
        }
        # 4096 loop reads with 3 stalled cycles each, 16 conflict-free initial stores.
        rdna3_backend._raw_data = {"SQC_LDS_BANK_CONFLICT": 3 * 4096, "SQ_INSTS_LDS": 4096 + 16}
        assert abs(compute(rdna3_backend, metric) - 3 * 4096 / 4112) < 1e-12
