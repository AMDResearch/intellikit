"""
Clean backend architecture - no exposed mappings!

Backends provide metric computation methods decorated with @metric.
Counter names appear EXACTLY ONCE - as function parameter names.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from dataclasses import dataclass
from collections import Counter, defaultdict


@dataclass(frozen=True)
class DeviceSpecs:
    """Device-specific hardware specifications"""

    arch: str
    name: str

    # Compute specs
    num_cu: int = 0
    max_waves_per_cu: int = 0
    wavefront_size: int = 32
    base_clock_mhz: float = 0.0

    # Memory specs
    hbm_bandwidth_gbs: float = 0.0
    l2_size_mb: float = 0.0
    lds_size_per_cu_kb: float = 0.0


@dataclass
class Statistics:
    """Min/max/avg statistics for a value"""

    min: float
    max: float
    avg: float
    count: int
    unit: str = ""


@dataclass
class ProfileResult:
    """Single kernel dispatch profiling result"""

    dispatch_id: int
    kernel_name: str
    gpu_id: int
    duration_ns: int
    grid_size: tuple
    workgroup_size: tuple
    counters: Dict[str, float]

    # Kernel resources
    lds_per_workgroup: int = 0
    arch_vgpr: int = 0
    accum_vgpr: int = 0
    sgpr: int = 0


class CounterBackend(ABC):
    """
    Base class for architecture-specific profiling backends

    Design principles:
    1. Backends define metrics using @metric decorator
    2. Counter names appear EXACTLY ONCE (as function parameters)
    3. No exposed mappings or translation layers
    4. Base class orchestrates, derived class implements
    """

    def __init__(self):
        """Initialize backend and discover metrics"""
        self.device_specs = self._get_device_specs()
        self._metrics = {}
        self._unsupported_metrics = {}
        self._discover_metrics()
        self._load_yaml_metrics_if_available()  # Load YAML metrics if available (takes precedence)
        self._raw_data = {}  # Current raw counter values (for metric computation)
        self._aggregated = {}  # Aggregated results: {dispatch_key: {counter: Statistics}}
        self._metric_aggregated = {}  # Metrics evaluated from correlated valid raw samples
        self._population_signature = None  # Dispatches the last profile() ran, for batch checks

    @abstractmethod
    def _get_device_specs(self) -> DeviceSpecs:
        """Return architecture specifications"""
        pass

    def _discover_metrics(self) -> None:
        """
        Auto-discover all @metric decorated methods and identify unsupported ones

        Populates both self._metrics (supported) and self._unsupported_metrics (unsupported)
        """
        for attr_name in dir(self):
            method = getattr(self, attr_name)
            if hasattr(method, "_metric_name"):
                name = method._metric_name
                if hasattr(method, "_unsupported_reason") and method._unsupported_reason:
                    # Mark as unsupported
                    self._unsupported_metrics[name] = method._unsupported_reason
                else:
                    # Register as available
                    self._metrics[name] = {
                        "counters": method._metric_counters,
                        "compute": method,
                        "unit": getattr(method, "_metric_unit", ""),
                    }

    def get_available_metrics(self) -> List[str]:
        """Get list of all metrics supported by this backend"""
        return list(self._metrics.keys())

    def get_unsupported_metrics(self) -> Dict[str, str]:
        """Metrics this architecture defines but cannot collect, mapped to why.

        Distinct from "not available": these have a definition gated on this
        architecture with an explicit ``unsupported_reason``, e.g. a counter
        known to be broken on the part. Callers report the reason rather than
        a bare "not available", so keep them distinguishable.
        """
        return dict(self._unsupported_metrics)

    def get_metric_metadata(self, metric: str) -> Dict[str, object]:
        """Return public metadata selected for this backend architecture."""
        if metric not in self._metrics:
            available = ", ".join(self.get_available_metrics())
            raise ValueError(f"Unknown metric '{metric}'. Available metrics: {available}")
        return {key: value for key, value in self._metrics[metric].items() if key != "compute"}

    def _load_yaml_metrics_if_available(self):
        """
        Load metrics from counter_defs.yaml if it exists.
        If YAML exists, it takes precedence over @metric decorators.
        """
        import yaml
        import re
        from pathlib import Path

        arch = self.device_specs.arch
        yaml_path = Path(__file__).parent / "counter_defs.yaml"

        from ..logger import logger

        if not yaml_path.exists():
            return

        logger.debug(f"Loading YAML-based metrics from {yaml_path.name}")

        try:
            with open(yaml_path, "r") as f:
                yaml_data = yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Failed to load YAML metrics: {e}")
            return

        if not yaml_data or "rocprofiler-sdk" not in yaml_data:
            return

        # Parse YAML and collect metrics matching this architecture first
        yaml_metrics = {}
        yaml_unsupported = {}
        counters_section = yaml_data["rocprofiler-sdk"].get("counters", [])

        for counter_def in counters_section:
            counter_name = counter_def.get("name")
            definitions = counter_def.get("definitions", [])
            metadata_keys = (
                "aggregation",
                "weight_counter",
                "description",
            )
            metadata = {key: counter_def[key] for key in metadata_keys if key in counter_def}

            if not definitions:
                continue

            # Find the first definition that matches this architecture
            definition = None
            for defn in definitions:
                archs = defn.get("architectures", [])
                if not archs or arch in archs:
                    definition = defn
                    break

            if definition is None:
                continue

            metadata.update({key: definition[key] for key in metadata_keys if key in definition})

            # Check if this metric is marked unsupported for this architecture
            unsupported_reason = definition.get("unsupported_reason")
            if unsupported_reason:
                yaml_unsupported[counter_name] = unsupported_reason
                continue

            # Register counters: derived, reduce(), and built-in
            if "expression" in definition:
                expression = definition["expression"]

                reduce_match = re.match(
                    r"^reduce\([A-Z_0-9]+,\s*(?:sum|max|min)\)$", expression.strip()
                )

                unit = counter_def.get("unit", "")
                if reduce_match:
                    yaml_metrics[counter_name] = {
                        "counters": [counter_name],
                        "compute": lambda cn=counter_name: self._raw_data.get(cn, 0.0),
                        "unit": unit,
                        **metadata,
                    }
                else:
                    required_counters = self._extract_counters_from_expression(expression)
                    compute_fn = self._create_yaml_compute_function(expression, counter_name)
                    yaml_metrics[counter_name] = {
                        "counters": required_counters,
                        "compute": compute_fn,
                        "unit": unit,
                        **metadata,
                    }
            else:
                unit = counter_def.get("unit", "")
                yaml_metrics[counter_name] = {
                    "counters": [counter_name],
                    "compute": lambda cn=counter_name: self._raw_data.get(cn, 0.0),
                    "unit": unit,
                    **metadata,
                }

        if not yaml_metrics and not yaml_unsupported:
            return

        # YAML metrics found for this arch -- replace @metric-based metrics
        self._metrics.clear()
        self._unsupported_metrics.clear()
        self._metrics.update(yaml_metrics)
        self._unsupported_metrics.update(yaml_unsupported)
        logger.info(f"Loaded {len(self._metrics)} YAML-based metrics for {arch}")

    @property
    def _builtin_expression_vars(self) -> set:
        """Variables injected into YAML expression namespace (not hardware counters).

        Derived from DeviceSpecs fields + DURATION_US so it stays in sync
        automatically when new spec fields are added.
        """
        import dataclasses

        names = {f.name.upper() for f in dataclasses.fields(self.device_specs)}
        names.discard("ARCH")
        names.discard("NAME")
        names.add("DURATION_US")
        return names

    def _extract_counters_from_expression(self, expression: str) -> List[str]:
        """Extract counter names from YAML expression"""
        import re

        counters = set()

        # Extract from reduce() calls
        for match in re.finditer(r"reduce\(([A-Z_0-9]+),\s*(?:sum|max|min)\)", expression):
            counters.add(match.group(1))

        # Extract standalone counter names (ALL_CAPS raw counters and PascalCase SDK derived counters)
        for match in re.finditer(r"\b([A-Z][A-Za-z_0-9]*(?:_sum)?)\b", expression):
            counter_name = match.group(1)
            if counter_name not in self._builtin_expression_vars:
                counters.add(counter_name)

        return sorted(list(counters))

    def _create_yaml_compute_function(self, expression: str, metric_name: str):
        """Create a callable that evaluates YAML expression"""
        import re

        def compute():
            import dataclasses

            namespace = dict(self._raw_data)

            # Inject all DeviceSpecs fields as UPPER_CASE variables
            for f in dataclasses.fields(self.device_specs):
                if f.name not in ("arch", "name"):
                    namespace[f.name.upper()] = getattr(self.device_specs, f.name)
            namespace["DURATION_US"] = getattr(self, "_current_duration_us", 0.0)

            # Replace reduce(X, op) with X_op
            processed_expr = re.sub(
                r"reduce\(([A-Z_0-9]+),\s*(sum|max|min)\)", r"\1_\2", expression
            )

            # Add safe math functions
            import math

            namespace.update(
                {
                    "min": min,
                    "max": max,
                    "abs": abs,
                    "sqrt": math.sqrt,
                    "log": math.log,
                    "exp": math.exp,
                }
            )

            try:
                result = eval(processed_expr, {"__builtins__": {}}, namespace)
                return float(result) if result is not None else 0.0
            except (ZeroDivisionError, KeyError, NameError, TypeError):
                return 0.0

        compute._yaml_expression = expression
        compute._metric_name = metric_name
        return compute

    def get_metric_counters(self, metric: str) -> List[str]:
        """
        Get the actual hardware counter names required for a specific metric.

        This returns the architecture-specific counter names as defined in this
        backend's @metric decorated methods.

        Args:
            metric: Metric name (e.g., "memory.l2_hit_rate")

        Returns:
            List of hardware counter names required for this metric
        """
        if metric not in self._metrics:
            available = ", ".join(self.get_available_metrics())
            raise ValueError(f"Unknown metric '{metric}'. Available metrics: {available}")
        return list(self._metrics[metric]["counters"])

    def get_required_counters(self, metrics: List[str]) -> List[str]:
        """
        Get all hardware counters needed for requested metrics

        Args:
            metrics: List of metric names

        Returns:
            List of unique hardware counter names
        """
        counters = set()
        # duration_us comes from profiler timestamps, not rocprof - do not request it
        skip = {"duration_us"}
        for metric in metrics:
            if metric not in self._metrics:
                available = ", ".join(self.get_available_metrics())
                raise ValueError(f"Unknown metric '{metric}'. Available metrics: {available}")
            counters.update(c for c in self._metrics[metric]["counters"] if c not in skip)
        return sorted(counters)

    def _get_counter_block(self, counter_name: str) -> str:
        """
        Extract hardware block name from counter name based on prefix.

        AMD counter names follow the pattern: BLOCK_COUNTER_NAME
        Examples: SQ_INSTS_LDS -> SQ, TCC_HIT_sum -> TCC

        Args:
            counter_name: Counter name (e.g., "SQ_INSTS_LDS", "TCC_HIT_sum")

        Returns:
            Hardware block name (e.g., "SQ", "TCC")
        """
        # Extract prefix before first underscore
        if "_" in counter_name:
            return counter_name.split("_")[0]
        return "UNKNOWN"

    def _get_counter_block_limits(self) -> Dict[str, int]:
        """
        Return per-hardware-block counter limits for this architecture.

        Override this method in derived classes to specify how many counters
        from each hardware block can be collected simultaneously.

        Returns:
            Dict mapping block_name -> max_counters_per_pass
        """
        # Default: no block limits defined. Backends that care about block-aware
        # packing should override this in their gfxXXXX.py implementation.
        return {}

    def _get_mutually_exclusive_counters(self) -> List[tuple[str, ...]]:
        """
        Return counter groups that cannot be collected in the same pass.

        Override in architecture backends when rocprofiler-sdk defines multiple
        raw counter names targeting the same hardware block/event selector.
        """
        return []

    def _get_counter_groups(self, counters: List[str]) -> List[List[str]]:
        """
        Architecture-specific hook to group counters into passes.

        Default implementation uses a simple max-per-pass chunking strategy
        without any knowledge of hardware blocks. Architectures that need
        more control should override this in their gfxXXXX backend.
        """
        from ..logger import logger

        if not counters:
            return [[]]

        max_per_pass = 6
        if len(counters) <= max_per_pass:
            return [counters]

        passes: List[List[str]] = []
        for i in range(0, len(counters), max_per_pass):
            passes.append(counters[i : i + max_per_pass])

        logger.info(f"Splitting {len(counters)} counters into {len(passes)} simple passes")
        return passes

    def _compute_derived_metrics(self, kernel_results: dict) -> dict:
        """
        Compute derived metrics for all kernels after aggregation.

        This is needed when using category-based batching, where derived metrics
        (like occupancy, bandwidth utilization, hit rates) depend on counters
        from multiple categories collected in separate passes.
        """
        from ..logger import logger

        for kernel_name, kernel_data in kernel_results.items():
            # Get all available metrics for this backend
            available_metrics = self.get_available_metrics()

            # Try to compute each derived metric
            for metric_name in available_metrics:
                # Skip if already computed or if it's a raw counter
                if metric_name in kernel_data:
                    continue

                # Skip unsupported metrics
                if metric_name in self._unsupported_metrics:
                    continue

                # Get the metric function
                metric_info = self._metrics.get(metric_name)
                if not metric_info:
                    continue

                # Extract counters and function from metric_info dict
                if isinstance(metric_info, dict):
                    required_params = metric_info.get("counters", [])
                    metric_func = metric_info.get("compute")
                    if not metric_func or not required_params:
                        continue
                else:
                    # Old-style: metric_info is the function directly
                    metric_func = metric_info
                    if hasattr(metric_func, "_metric_counters"):
                        required_params = metric_func._metric_counters
                    elif hasattr(metric_func, "_original_func"):
                        import inspect

                        sig = inspect.signature(metric_func._original_func)
                        required_params = [p for p in sig.parameters.keys() if p != "self"]
                    else:
                        continue

                # Check if all required counters are available
                missing_counters = [p for p in required_params if p not in kernel_data]
                if missing_counters:
                    continue  # Can't compute this metric

                try:
                    # Extract counter values (use avg across replays)
                    counter_values = {param: kernel_data[param].avg for param in required_params}

                    # Call the metric function
                    # If it has _original_func, call that directly with counter_values
                    # Otherwise, call the function itself (it will read from self._raw_data)
                    if hasattr(metric_func, "_original_func"):
                        derived_value = metric_func._original_func(self, **counter_values)
                    else:
                        # For dict-style metrics, the function needs self._raw_data set
                        # Save original _raw_data
                        old_raw_data = getattr(self, "_raw_data", None)
                        try:
                            # Temporarily set _raw_data to our counter values
                            self._raw_data = counter_values
                            derived_value = metric_func()
                        finally:
                            # Restore original _raw_data
                            if old_raw_data is not None:
                                self._raw_data = old_raw_data
                            elif hasattr(self, "_raw_data"):
                                delattr(self, "_raw_data")

                    # Get unit from metric definition
                    metric_unit = (
                        metric_info.get("unit", "") if isinstance(metric_info, dict) else ""
                    )

                    # Add to kernel_data as a MetricStats object
                    # (use the same value for min/max/avg since it's derived from averages)
                    kernel_data[metric_name] = Statistics(
                        min=derived_value,
                        max=derived_value,
                        avg=derived_value,
                        count=kernel_data[required_params[0]].count,  # Use count from first counter
                        unit=metric_unit,
                    )

                except Exception as e:
                    # If computation fails, just skip this metric
                    logger.debug(f"Could not compute {metric_name} for {kernel_name}: {e}")
                    continue

        return kernel_results

    def _split_counters_into_passes(self, counters: List[str]) -> List[List[str]]:
        """
        Split counters into multiple profiling passes.

        This method is called by the base `profile` implementation before
        invoking rocprofv3. The actual grouping strategy is delegated to
        the per-backend `_get_counter_groups` hook so that any hardware-
        specific logic lives in the gfxXXXX backends (optionally using
        helpers from `common.py`).
        """
        return self._get_counter_groups(counters)

    def profile(
        self,
        command: str,
        metrics: List[str],
        num_replays: int = 5,
        aggregate_by_kernel: bool = False,
        kernel_filter: Optional[str] = None,
        cwd: Optional[str] = None,
        timeout_seconds: Optional[int] = 0,
        use_kernel_iteration_range: bool = False,  # Disabled: rocprofv3 hangs with multiple counter blocks
    ):
        """
        Profile command with two-level aggregation and multi-pass support

        Level 1 (within-replay): Optionally merge same kernel dispatches
        Level 2 (across-replays): Aggregate same dispatch across replays

        Args:
            command: Command to profile
            metrics: List of metric names to compute
            num_replays: Number of times to replay/run the command
            aggregate_by_kernel: If True, merge dispatches with same kernel name
            kernel_filter: Regular expression to filter kernels by name.
                Only kernels whose names match the pattern will be included
                in profiling results.
            cwd: Working directory for command execution
            timeout_seconds: Timeout in seconds for profiling (default: 0, None for no timeout)

        Returns:
            self (for chaining)
        """
        from ..logger import logger

        # Get counters needed
        counters = self.get_required_counters(metrics)

        # Split metrics into category-based batches to avoid rocprofv3 hangs
        # Group by category (memory.*, proprietary.*, etc.) for better organization
        MAX_METRICS_PER_BATCH = 6
        if len(metrics) > MAX_METRICS_PER_BATCH:
            logger.info(f"Grouping {len(metrics)} metrics by category for efficient profiling")

            # Group metrics by category (prefix before the dot)
            from collections import defaultdict

            category_groups = defaultdict(list)
            sample_metrics = []
            for metric in metrics:
                if self._metrics.get(metric, {}).get("aggregation") == "samples":
                    sample_metrics.append(metric)
                    continue
                category = metric.split(".")[0] if "." in metric else "other"
                category_groups[category].append(metric)

            # Sample metrics must be evaluated from the same raw-counter collection.
            batches = [("sample metrics", sample_metrics)] if sample_metrics else []
            for category, category_metrics in sorted(category_groups.items()):
                if len(category_metrics) <= MAX_METRICS_PER_BATCH:
                    batches.append((category, category_metrics))
                else:
                    # Split large category into chunks
                    for i in range(0, len(category_metrics), MAX_METRICS_PER_BATCH):
                        chunk = category_metrics[i : i + MAX_METRICS_PER_BATCH]
                        batch_label = f"{category} [{i // MAX_METRICS_PER_BATCH + 1}]"
                        batches.append((batch_label, chunk))

            all_kernel_results = {}
            all_metric_results = {}
            total_batches = len(batches)
            expected_batch_population = None

            # Process each batch
            for batch_num, (batch_label, batch_metrics) in enumerate(batches, 1):
                logger.info(
                    f"Profiling {batch_label} ({batch_num}/{total_batches}): {len(batch_metrics)} metrics"
                )

                # Recursively call profile with batch (won't recurse since len <= MAX_METRICS_PER_BATCH)
                batch_result = self.profile(
                    command=command,
                    metrics=batch_metrics,
                    num_replays=num_replays,
                    aggregate_by_kernel=aggregate_by_kernel,
                    kernel_filter=kernel_filter,
                    cwd=cwd,
                    timeout_seconds=timeout_seconds,
                    use_kernel_iteration_range=use_kernel_iteration_range,
                )

                # Each batch reruns the target, so its results may only be merged with the others'
                # when every batch ran the same dispatches.
                batch_population = batch_result._population_signature
                if expected_batch_population is None:
                    expected_batch_population = batch_population
                    first_batch_run = f"the run for {batch_label}"
                elif batch_population != expected_batch_population:
                    batch_run = f"the run for {batch_label}"
                    raise RuntimeError(
                        "Metrix could not combine the results for the requested metrics. It "
                        f"profiles at most {MAX_METRICS_PER_BATCH} metrics per run of your program, "
                        f"so it split the {len(metrics)} requested metrics into {total_batches} "
                        "groups and ran your program for each group, and "
                        f"{batch_run} launched different kernels than {first_batch_run}. "
                        + self._describe_population_change(
                            expected_batch_population,
                            batch_population,
                            first_batch_run,
                            batch_run,
                            1 if use_kernel_iteration_range else num_replays,
                        )
                        + f" Request at most {MAX_METRICS_PER_BATCH} metrics at once."
                    )

                # Merge batch results
                for kernel_name, kernel_data in batch_result._aggregated.items():
                    if kernel_name not in all_kernel_results:
                        all_kernel_results[kernel_name] = {}
                    all_kernel_results[kernel_name].update(kernel_data)
                for kernel_name, metric_data in batch_result._metric_aggregated.items():
                    all_metric_results.setdefault(kernel_name, {}).update(metric_data)

                # Log results for this batch (grouped by kernel)
                for kernel_name, kernel_data in batch_result._aggregated.items():
                    for metric_name, metric_stats in sorted(kernel_data.items()):
                        if hasattr(metric_stats, "avg"):
                            logger.debug(
                                f"  {batch_label} [{kernel_name}] {metric_name}: {metric_stats.avg:.2f}"
                            )

            logger.info(f"Collected all {len(metrics)} metrics across {total_batches} batches")

            # Compute derived metrics now that all counters are aggregated
            logger.info("Computing derived metrics...")
            all_kernel_results = self._compute_derived_metrics(all_kernel_results)
            logger.info("Derived metrics computed")

            # Return merged results - set our aggregated counters and replay-correlated metrics.
            self._aggregated = all_kernel_results
            self._metric_aggregated = all_metric_results
            self._population_signature = expected_batch_population
            return self

        # If metrics <= MAX_METRICS_PER_BATCH, continue with normal flow

        # Split counters into passes based on hardware compatibility
        counter_passes = self._split_counters_into_passes(counters)

        if len(counter_passes) > 1:
            logger.info(
                f"Splitting {len(counters)} counters into {len(counter_passes)} compatibility-based passes"
            )

        # Collect all replays across all passes
        all_results_by_kernel = {}
        expected_pass_signature = None

        for pass_num, pass_counters in enumerate(counter_passes, 1):
            if True:  # Always show per-pass results
                logger.info(
                    f"Pass {pass_num}/{len(counter_passes)}: collecting {len(pass_counters)} counters"
                )

            pass_results = []

            # Use kernel_iteration_range for faster profiling
            if use_kernel_iteration_range:
                iteration_range = f"[1,{num_replays}]"
                logger.info(
                    f"  Using kernel_iteration_range={iteration_range} (rocprofv3 internal iterations)"
                )
                results = self._run_rocprof(
                    command,
                    pass_counters,
                    kernel_filter,
                    cwd=cwd,
                    timeout_seconds=timeout_seconds,
                    kernel_iteration_range=iteration_range,
                )
                # Tag all results with replay_id 0 since rocprofv3 handles iterations
                for r in results:
                    r.run_id = 0
                pass_results.extend(results)
            else:
                # Legacy mode: run application multiple times
                for replay_id in range(num_replays):
                    # Show progress every 10 replays or at key milestones
                    if num_replays >= 20 and (
                        replay_id == 0 or (replay_id + 1) % 10 == 0 or replay_id == num_replays - 1
                    ):
                        logger.info(f"  Replay {replay_id + 1}/{num_replays}...")

                    results = self._run_rocprof(
                        command,
                        pass_counters,
                        kernel_filter,
                        cwd=cwd,
                        timeout_seconds=timeout_seconds,
                    )
                    # Tag with replay_id for debugging
                    for r in results:
                        r.run_id = replay_id
                    pass_results.extend(results)

            # Each pass is a separate execution, so its counters may only be merged with the others'
            # when every pass ran the same dispatches.
            expected_pass_signature = self._validate_counter_pass_population(
                expected_pass_signature,
                pass_results,
                pass_num,
                total_passes=len(counter_passes),
                metrics=metrics,
                num_replays=1 if use_kernel_iteration_range else num_replays,
            )

            # Report per-pass statistics for agent visibility
            if True:  # Always show per-pass results
                # Compute statistics for this pass only
                pass_stats = self._aggregate_by_kernel_then_runs(pass_results, num_replays)
                logger.info(f"\n  Pass {pass_num}/{len(counter_passes)} Results:")
                for kernel_name, counter_stats in pass_stats.items():
                    logger.info(f"    {kernel_name}:")
                    for counter_name, stats in counter_stats.items():
                        if counter_name.startswith("_"):
                            continue
                        if counter_name == "duration_us":
                            logger.info(
                                f"      {counter_name}: {stats.avg:.2f} us (min={stats.min:.2f}, max={stats.max:.2f})"
                            )
                        else:
                            logger.info(
                                f"      {counter_name}: {stats.avg:,.0f} (min={stats.min:,.0f}, max={stats.max:,.0f})"
                            )

            # Merge counter data from this pass with previous passes
            for result in pass_results:
                # Use (kernel_name, dispatch_id, replay_id) as key
                key = (result.kernel_name, result.dispatch_id, getattr(result, "run_id", 0))

                if key not in all_results_by_kernel:
                    all_results_by_kernel[key] = result
                else:
                    # Merge counter data from this pass
                    all_results_by_kernel[key].counters.update(result.counters)

        # Convert back to list
        all_results = list(all_results_by_kernel.values())

        # Aggregate based on strategy
        if aggregate_by_kernel:
            self._aggregated = self._aggregate_by_kernel_then_runs(all_results, num_replays)
        else:
            self._aggregated = self._aggregate_by_dispatch_across_runs(all_results)
        self._metric_aggregated = self._aggregate_metric_stats(
            all_results, metrics, aggregate_by_kernel
        )
        self._population_signature = expected_pass_signature

        return self

    @staticmethod
    def _dispatch_population(results) -> Counter:
        """The dispatches a run executed: replay, dispatch, kernel and launch shape."""
        return Counter(
            (
                getattr(result, "run_id", 0),
                result.dispatch_id,
                result.kernel_name,
                tuple(result.grid_size),
                tuple(result.workgroup_size),
            )
            for result in results
        )

    @staticmethod
    def _describe_population_change(
        expected: Counter, current: Counter, first_run: str, run: str, num_replays: int = 1
    ) -> str:
        """How many kernel launches differ between two runs, and where they first diverge."""
        changed = sorted(
            (key for key in expected.keys() | current.keys() if expected[key] != current[key]),
            key=lambda key: (key[0], key[1], str(key[2:])),
        )
        first = changed[0]
        replay, dispatch_id, kernel, grid, workgroup = first
        if len(kernel) > 120:
            kernel = kernel[:117] + "..."
        where = f"dispatch {dispatch_id} ({kernel}, grid {grid}, workgroup {workgroup})"
        if num_replays > 1:
            where += f" on replay {replay + 1} of {num_replays}"

        def times(count):
            return {0: "never", 1: "once"}.get(count, f"{count} times")

        def launches(count):
            return f"{count:,} kernel launch" + ("" if count == 1 else "es")

        return (
            f"{first_run[0].upper()}{first_run[1:]} profiled {launches(sum(expected.values()))} "
            f"and {run} profiled {sum(current.values()):,}; {launches(len(changed))} "
            f"differ{'s' if len(changed) == 1 else ''}, "
            f"starting with {where}, launched {times(expected[first])} in {first_run} and "
            f"{times(current[first])} in {run}."
        )

    def _counter_split_advice(self, metrics) -> str:
        """What to change when counters split across runs could not be combined."""
        unsplittable = [
            metric
            for metric in metrics
            if metric in self._metrics
            and len(self._split_counters_into_passes(self.get_required_counters([metric]))) > 1
        ]
        if unsplittable:
            return (
                "These metrics need more than one run even on their own, so they can only be "
                "measured on a program that launches the same kernels every time it runs: "
                + ", ".join(unsplittable)
                + "."
            )
        return "Request fewer metrics at once so that they fit in one run."

    def _validate_counter_pass_population(
        self, expected, results, pass_num, total_passes=None, metrics=(), num_replays=1
    ):
        """Reject multipass results that did not execute the same filtered workload."""
        current = self._dispatch_population(results)
        if expected is None:
            return current
        if current != expected:
            run = f"run {pass_num}"
            raise RuntimeError(
                "Metrix could not combine the counters for the requested metrics. They need more "
                "hardware counters than one run of your program can count, so Metrix split them "
                f"across {total_passes or pass_num} runs, and {run} launched different kernels "
                "than run 1. "
                + self._describe_population_change(expected, current, "run 1", run, num_replays)
                + " "
                + self._counter_split_advice(metrics)
            )
        return expected

    def get_dispatch_keys(self) -> List[str]:
        """Get list of all dispatch/kernel keys in aggregated results"""
        return list(self._aggregated.keys())

    def _aggregate_metric_stats(
        self, results: List[ProfileResult], metrics: List[str], aggregate_by_kernel: bool
    ) -> Dict[str, Dict[str, Statistics]]:
        """Combine correlated replay metrics with weighted sample metrics."""
        aggregated = self._aggregate_correlated_metric_stats(results, metrics, aggregate_by_kernel)
        for key, metric_data in self._aggregate_sample_metric_stats(
            results, metrics, aggregate_by_kernel
        ).items():
            aggregated.setdefault(key, {}).update(metric_data)
        return aggregated

    def _aggregate_correlated_metric_stats(
        self, results: List[ProfileResult], metrics: List[str], aggregate_by_kernel: bool
    ) -> Dict[str, Dict[str, Statistics]]:
        """Compute non-sample metrics from correlated replay values."""
        groups = defaultdict(list)
        if aggregate_by_kernel:
            replays = defaultdict(lambda: defaultdict(list))
            for result in results:
                replay_id = getattr(result, "run_id", 0)
                replays[replay_id][result.kernel_name].append(result)
            for kernels in replays.values():
                for kernel_name, dispatches in kernels.items():
                    groups[kernel_name].append(self._merge_dispatches(dispatches, total=True))
        else:
            for result in results:
                key = f"dispatch_{result.dispatch_id}:{result.kernel_name}"
                groups[key].append(result)

        return {
            key: self._compute_metric_stats_from_dispatches(dispatches, metrics)
            for key, dispatches in groups.items()
        }

    def _compute_metric_stats_from_dispatches(
        self, dispatches: List[ProfileResult], metrics: List[str]
    ) -> Dict[str, Statistics]:
        """Evaluate each metric per replay before calculating its extrema."""
        aggregated = {}
        for metric in metrics:
            metric_info = self._metrics.get(metric)
            if not metric_info or metric_info.get("aggregation") != "correlated":
                continue
            required_counters = metric_info.get("counters", [])
            values = []
            for dispatch in dispatches:
                if any(counter not in dispatch.counters for counter in required_counters):
                    continue
                self._raw_data = {
                    counter: dispatch.counters[counter] for counter in required_counters
                }
                self._current_duration_us = dispatch.duration_ns / 1000.0
                values.append(float(metric_info["compute"]()))
            if values:
                aggregated[metric] = Statistics(
                    min=min(values),
                    max=max(values),
                    avg=sum(values) / len(values),
                    count=len(values),
                    unit=metric_info.get("unit", ""),
                )
        return aggregated

    def _aggregate_sample_metric_stats(
        self, results: List[ProfileResult], metrics: List[str], aggregate_by_kernel: bool
    ) -> Dict[str, Dict[str, Statistics]]:
        """Aggregate sample metrics, excluding invalid or zero-weight samples."""
        sample_metrics = [
            metric
            for metric in metrics
            if self._metrics.get(metric, {}).get("aggregation") == "samples"
        ]
        samples = defaultdict(lambda: defaultdict(list))

        for result in results:
            key = (
                result.kernel_name
                if aggregate_by_kernel
                else f"dispatch_{result.dispatch_id}:{result.kernel_name}"
            )
            for metric in sample_metrics:
                metric_info = self._metrics[metric]
                counters = metric_info["counters"]
                if any(counter not in result.counters for counter in counters):
                    continue
                weight_counter = metric_info.get("weight_counter")
                weight = result.counters.get(weight_counter, 1.0) if weight_counter else 1.0
                if weight <= 0:
                    continue
                self._raw_data = {counter: result.counters[counter] for counter in counters}
                self._current_duration_us = result.duration_ns / 1000.0
                samples[key][metric].append((float(metric_info["compute"]()), float(weight)))

        return {
            key: {
                metric: Statistics(
                    min=min(value for value, _ in values),
                    max=max(value for value, _ in values),
                    avg=sum(value * weight for value, weight in values)
                    / sum(weight for _, weight in values),
                    count=len(values),
                    unit=self._metrics[metric].get("unit", ""),
                )
                for metric, values in metric_values.items()
            }
            for key, metric_values in samples.items()
        }

    def compute_metric_stats(self, dispatch_key: str, metric: str) -> Statistics:
        """
        Compute metric statistics from aggregated counter stats

        Args:
            dispatch_key: Dispatch/kernel identifier
            metric: Metric name

        Returns:
            Statistics(min, max, avg, count)
        """
        if dispatch_key not in self._aggregated:
            raise KeyError(f"Unknown dispatch key: {dispatch_key}")

        if metric not in self._metrics:
            raise ValueError(f"Unknown metric: {metric}")

        aggregated_stats = self._metric_aggregated.get(dispatch_key, {}).get(metric)
        if aggregated_stats is not None:
            return aggregated_stats
        if self._metrics[metric].get("aggregation") == "samples":
            weight_counter = self._metrics[metric].get("weight_counter", "weight counter")
            raise ValueError(f"No valid samples for {metric}: {weight_counter} must be positive")

        counter_stats = self._aggregated[dispatch_key]

        # Compute metric using min/max/avg of each counter
        metric_min = self._compute_with_stat_type(metric, counter_stats, "min")
        metric_max = self._compute_with_stat_type(metric, counter_stats, "max")
        metric_avg = self._compute_with_stat_type(metric, counter_stats, "avg")

        # Get count from any counter (all should have same count)
        first_counter = list(counter_stats.keys())[0]
        count = counter_stats[first_counter].count

        # Get unit from metric definition
        unit = (
            self._metrics[metric].get("unit", "") if isinstance(self._metrics[metric], dict) else ""
        )

        return Statistics(min=metric_min, max=metric_max, avg=metric_avg, count=count, unit=unit)

    def _compute_with_stat_type(
        self, metric: str, counter_stats: Dict[str, Statistics], stat_type: str
    ) -> float:
        """
        Extract one stat type (min/max/avg) from counter stats and compute metric

        Args:
            metric: Metric name
            counter_stats: Dict of counter_name -> Statistics
            stat_type: 'min', 'max', or 'avg'

        Returns:
            Computed metric value
        """
        # Extract the requested statistic for each counter
        self._raw_data = {
            counter: getattr(counter_stats[counter], stat_type)
            for counter in self._metrics[metric]["counters"]
            if counter in counter_stats
        }
        # Pass profiler duration for rate metrics (not a hardware counter)
        if "duration_us" in counter_stats:
            self._current_duration_us = getattr(counter_stats["duration_us"], stat_type)
        else:
            self._current_duration_us = 0.0

        # Call the metric's compute function (decorated method)
        return self._metrics[metric]["compute"]()

    @abstractmethod
    def _run_rocprof(
        self,
        command: str,
        counters: List[str],
        kernel_filter: Optional[str] = None,
        cwd: Optional[str] = None,
        timeout_seconds: Optional[int] = 0,
        kernel_iteration_range: Optional[str] = None,
    ) -> List[ProfileResult]:
        """
        Run rocprofv3 and return results

        Args:
            command: Command to profile
            counters: List of hardware counter names to collect
            kernel_filter: Optional regular expression to filter kernels by name
            cwd: Optional working directory for command execution
            timeout_seconds: Timeout in seconds for profiling (default: 0, zero or None for no timeout)

        Returns:
            List of ProfileResult objects
        """
        pass

    def _aggregate_by_dispatch_across_runs(
        self, results: List[ProfileResult]
    ) -> Dict[str, Dict[str, Statistics]]:
        """
        Aggregate by (dispatch_id, kernel_name) across runs

        Returns: {dispatch_key: {counter_name: Statistics}}
        """
        # Group by dispatch_id:kernel_name
        groups = defaultdict(list)
        for result in results:
            key = f"dispatch_{result.dispatch_id}:{result.kernel_name}"
            groups[key].append(result)

        # Compute stats for each group
        aggregated = {}
        for key, dispatches in groups.items():
            aggregated[key] = self._compute_counter_stats(dispatches)

        return aggregated

    def _aggregate_by_kernel_then_runs(
        self, results: List[ProfileResult], num_replays: int
    ) -> Dict[str, Dict[str, Statistics]]:
        """
        Merge same kernels within each replay, then aggregate across replays

        Returns: {kernel_name: {counter_name: Statistics}}
        """
        # Group by replay, then by kernel
        replays = defaultdict(lambda: defaultdict(list))
        for result in results:
            replay_id = getattr(result, "run_id", 0)  # Keep field name for compatibility
            replays[replay_id][result.kernel_name].append(result)

        # Merge within each replay on the public per-dispatch basis. Metrics
        # that require total-work correlation perform their own total=True
        # merge in _aggregate_correlated_metric_stats.
        merged_replays = []
        for replay_id, kernels in replays.items():
            for kernel_name, dispatches in kernels.items():
                merged = self._merge_dispatches(dispatches)
                merged_replays.append(merged)

        # Now aggregate merged results across replays
        groups = defaultdict(list)
        for merged in merged_replays:
            groups[merged.kernel_name].append(merged)

        aggregated = {}
        for kernel_name, dispatches in groups.items():
            aggregated[kernel_name] = self._compute_counter_stats(dispatches)

        return aggregated

    def _compute_counter_stats(self, dispatches: List[ProfileResult]) -> Dict[str, Statistics]:
        """
        Compute min/max/avg statistics for each counter across dispatches

        When the inputs come from :meth:`_merge_dispatches`, each entry is one
        run's average dispatch, so both the counter and ``duration_us``
        statistics are per-dispatch quantities and the min/max/avg run across
        runs. ``_num_dispatches`` carries the launch count, which is what
        recovers the per-run totals.

        Args:
            dispatches: List of ProfileResult objects

        Returns:
            Dict mapping counter_name -> Statistics
        """
        counter_values = defaultdict(list)
        duration_values = []

        for dispatch in dispatches:
            for counter, value in dispatch.counters.items():
                counter_values[counter].append(value)
            duration_values.append(dispatch.duration_ns / 1000.0)  # Convert to microseconds

        stats = {}

        # Counter statistics
        for counter, values in counter_values.items():
            stats[counter] = Statistics(
                min=min(values), max=max(values), avg=sum(values) / len(values), count=len(values)
            )

        # Duration statistics
        if duration_values:
            stats["duration_us"] = Statistics(
                min=min(duration_values),
                max=max(duration_values),
                avg=sum(duration_values) / len(duration_values),
                count=len(duration_values),
            )

        # Propagate per-run dispatch count (set by _merge_dispatches)
        num_dispatches_vals = [getattr(d, "_num_dispatches", 1) for d in dispatches]
        if num_dispatches_vals:
            stats["_num_dispatches"] = round(sum(num_dispatches_vals) / len(num_dispatches_vals))

        return stats

    def _merge_dispatches(
        self, dispatches: List[ProfileResult], *, total: bool = False
    ) -> ProfileResult:
        """
        Merge multiple dispatches on an average- or total-work basis.

        The default returns one average dispatch, preserving upstream behavior and
        the scale of counters absent from some collection passes. Correlated metrics
        use ``total=True`` so rates divide total work by total execution time.
        Ratio-style counters are averaged in either mode.

        Args:
            dispatches: List of ProfileResult objects for same kernel

        Returns:
            Single ProfileResult on the requested aggregation basis.
        """
        if not dispatches:
            raise ValueError("Cannot merge empty dispatch list")

        first = dispatches[0]
        merged_counters = defaultdict(float)
        counter_counts = defaultdict(int)
        total_duration = 0

        _AVG_PATTERNS = ("Percent", "Hit", "Util", "Busy", "Occupancy", "Mean", "Rate", "Ratio")

        def _should_average(name: str) -> bool:
            return any(pattern in name for pattern in _AVG_PATTERNS)

        non_summable_counts = defaultdict(int)

        for dispatch in dispatches:
            for counter, value in dispatch.counters.items():
                merged_counters[counter] += value
                counter_counts[counter] += 1
                if _should_average(counter):
                    non_summable_counts[counter] += 1
            total_duration += dispatch.duration_ns

        for counter, count in non_summable_counts.items():
            if count > 0:
                merged_counters[counter] /= count
        if not total:
            for counter, count in counter_counts.items():
                if counter not in non_summable_counts:
                    merged_counters[counter] /= count

        merged = ProfileResult(
            dispatch_id=first.dispatch_id,
            kernel_name=first.kernel_name,
            gpu_id=first.gpu_id,
            duration_ns=total_duration if total else round(total_duration / len(dispatches)),
            grid_size=first.grid_size,
            workgroup_size=first.workgroup_size,
            counters=dict(merged_counters),
            lds_per_workgroup=first.lds_per_workgroup,
            arch_vgpr=first.arch_vgpr,
            accum_vgpr=first.accum_vgpr,
            sgpr=first.sgpr,
        )
        merged._num_dispatches = len(dispatches)
        return merged
