import time, json, os
from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import contextmanager

try:
    import torch
    HAS_TORCH = True
except:
    HAS_TORCH = False

try:
    import psutil, os as _os
    PROC = psutil.Process(os.getpid())
    HAS_PSUTIL = True
except:
    HAS_PSUTIL = False

try:
    import pynvml as nvml
    nvml.nvmlInit()
    HAS_NVML = True
except Exception:
    HAS_NVML = False

class DeviceMemory:
    """GPU memory in use, in MB, whoever allocated it (PyTorch, TensorRT, ONNX Runtime, ...).
    Discrete GPU: NVML, for the whole device. Jetson (CPU and GPU share memory, NVML has no
    memory query): this process's GPU allocations, i.e. its anonymous resident memory minus
    the anonymous pages mapped into its CPU address space."""

    def __init__(self, device):
        idx = torch.device(device).index or 0
        self.integrated = torch.cuda.get_device_properties(idx).is_integrated
        if not self.integrated:
            uuid = str(torch.cuda.get_device_properties(idx).uuid)
            self.handle = nvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")

    def used_mb(self):
        if not self.integrated:
            return nvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20
        with open("/proc/self/status") as f:
            rss_anon = next(int(l.split()[1]) for l in f if l.startswith("RssAnon:"))
        with open("/proc/self/smaps_rollup") as f:
            cpu_anon = next(int(l.split()[1]) for l in f if l.startswith("Anonymous:"))
        return (rss_anon - cpu_anon) / 1024


class MLLogger(ABC):
    """Common interface for experiment trackers (MLflow, W&B, ...)."""

    def __init__(self, run_name=None, run_id=None):
        self.run_name = run_name
        self.run_id = run_id

    @abstractmethod
    def start_run(self):
        """Starts a new run, or continues self.run_id if set, and stores the active run's id."""

    @abstractmethod
    def end_run(self, failed=False):
        """Ends the active run with a finished or failed status."""

    @abstractmethod
    def log_params(self, params: dict):
        """Logs fixed run settings."""

    @abstractmethod
    def log_metrics(self, metrics: dict, step=None):
        """Logs numeric values at a step."""

    def __enter__(self):
        self.start_run()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.end_run(failed=exc_type is not None)

class MLFLOWLogger(MLLogger):
    """MLLogger backed by MLflow."""

    def __init__(self, experiment_name, run_name=None, run_id=None, tracking_uri="./mlruns"):
        super().__init__(run_name, run_id)
        import mlflow
        self._mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    def start_run(self):
        run = self._mlflow.start_run(run_id=self.run_id, run_name=self.run_name)
        self.run_id = run.info.run_id

    def end_run(self, failed=False):
        self._mlflow.end_run(status="FAILED" if failed else "FINISHED")

    def log_params(self, params: dict):
        self._mlflow.log_params(params)

    def log_metrics(self, metrics: dict, step=None):
        self._mlflow.log_metrics(metrics, step=step)

class Logger:
    def __init__(self, device, run_name="run", save_dir="./logs"):
        self.device=device
        self.run_name = run_name
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.records = []
        self.scalars = defaultdict(list)
        self.vlm_samples = []

        # Cache NVML handle for VLM per-sample GPU reads (same as unified_inference)
        self._nvml_handle = None
        if HAS_NVML:
            try:
                gpu_index = device.index if isinstance(device, torch.device) else int(str(device).split(":")[1])
                self._nvml_handle = nvml.nvmlDeviceGetHandleByIndex(gpu_index)
            except Exception:
                self._nvml_handle = None

        # Device-level GPU memory, measured from here: create the Logger before the model.
        # gpu_alloc_peak only sees PyTorch's allocator, which misses TensorRT / ONNX Runtime.
        self._device_memory, self._device_memory_base = None, None
        if HAS_TORCH and torch.cuda.is_available() and "cuda" in str(device):
            try:
                torch.zeros(1, device=device)          # CUDA context first, so it is in the baseline
                torch.cuda.synchronize(device)
                self._device_memory = DeviceMemory(device)
                self._device_memory_base = self._device_memory.used_mb()
            except Exception:
                self._device_memory = None

    def log_scalar(self, key, value, step=None, section=None):
        self.scalars[key].append({"step": step, "value": float(value), "section": section})

    def log_dict(self, dct: dict, step=None, section=None):
        for k, v in dct.items():
            if isinstance(v, (int, float)):
                self.log_scalar(k, v, step=step, section=section)

    def log_vlm_sample(self, prompt_tokens, gen_tokens):
        self.vlm_samples.append({
            "prompt_tokens": prompt_tokens,
            "gen_tokens": gen_tokens,
        })

    @contextmanager
    def measure(self, section, device=None, cuda_sync=True):
        rec = {"section": section}

        # CPU memory
        rss_before = PROC.memory_info().rss if HAS_PSUTIL else None

        # GPU energy — read before
        energy_before_mJ = None
        if self._nvml_handle is not None:
            try:
                energy_before_mJ = nvml.nvmlDeviceGetTotalEnergyConsumption(self._nvml_handle)
            except nvml.NVMLError:
                pass

        # GPU memory and time
        if HAS_TORCH and torch.cuda.is_available() and device is not None and "cuda" in str(device):
            if cuda_sync: torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            alloc_before = torch.cuda.memory_allocated(device)
            reserv_before = torch.cuda.memory_reserved(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            alloc_before = reserv_before = None
            start_event = end_event = None

        # time
        t0 = time.perf_counter()
        try:
            yield rec
        finally:
            # Sync before stopping the clock, so async CUDA work has actually finished.
            if HAS_TORCH and torch.cuda.is_available() and device is not None and "cuda" in str(device):
                end_event.record()
                if cuda_sync:
                    torch.cuda.synchronize()

            t1 = time.perf_counter()
            rec["wall_time_sec"] = t1 - t0

            # GPU measures
            if HAS_TORCH and torch.cuda.is_available() and device is not None and "cuda" in str(device):
                rec["gpu_time_ms"] = start_event.elapsed_time(end_event)
                rec["gpu_alloc_before"] = alloc_before
                rec["gpu_alloc_peak"] = torch.cuda.max_memory_allocated(device)
                rec["gpu_reserved_before"] = reserv_before
                rec["gpu_reserved_peak"] = torch.cuda.max_memory_reserved(device)
                if self._device_memory is not None:
                    # GPU memory this run uses since the Logger was created: the device reading,
                    # minus memory PyTorch keeps cached beyond this section's peak (left over
                    # from earlier, e.g. weights a runtime replaced). Read after the clock stopped.
                    unused_cache_mb = (torch.cuda.memory_reserved(device)
                                       - torch.cuda.max_memory_allocated(device)) / 2**20
                    rec["gpu_mem_used_mb"] = (self._device_memory.used_mb()
                                              - self._device_memory_base - unused_cache_mb)

            if self._nvml_handle is not None:
                try:
                    rec["gpu_util_pct"] = nvml.nvmlDeviceGetUtilizationRates(self._nvml_handle).gpu
                    energy_after_mJ = nvml.nvmlDeviceGetTotalEnergyConsumption(self._nvml_handle)
                    if energy_before_mJ is not None and energy_after_mJ >= energy_before_mJ:
                        rec["gpu_energy_mJ"] = int(energy_after_mJ - energy_before_mJ)
                    else:
                        rec["gpu_energy_mJ"] = None
                except nvml.NVMLError:
                    rec["gpu_energy_mJ"] = None

            # CPU RSS delta
            if HAS_PSUTIL:
                rss_after = PROC.memory_info().rss
                rec["cpu_rss_before"] = rss_before
                rec["cpu_rss_after"] = rss_after
                rec["cpu_rss_delta"] = (rss_after - rss_before)

            self.records.append(rec)

    def save(self):
        out = {
            "run_name": self.run_name,
            "records": self.records,
            "scalars": dict(self.scalars),
        }
        path = os.path.join(self.save_dir, f"{self.run_name}.json")

        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    old = json.load(f)
            except Exception:
                old = {}

            # merge records (append new ones)
            if "records" in old:
                out["records"] = old["records"] + out["records"]

            # merge scalars (append to each list)
            if "scalars" in old:
                merged = old["scalars"]
                for k, v in out["scalars"].items():
                    merged[k] = merged.get(k, []) + v
                out["scalars"] = merged

        with open(path, "w") as f:
            json.dump(out, f, indent=2)

        return path


    def summary(self):
        s = {}
        grouped = defaultdict(list)

        # group records by section
        for r in self.records:
            grouped[r['section']].append(r)

        # compute averages for each section
        for section, records in grouped.items():
            s[section] = {}
            n = len(records)
            if any("wall_time_sec" in r for r in records):
                wall = sum(r.get('wall_time_sec', 0) for r in records) / n
                line = f"[{section}] wall={wall:.3f}s"
                s[section].update({"wall time":wall*1000})

            if any("gpu_time_ms" in r for r in records):
                gpu = sum(r.get("gpu_time_ms", 0) for r in records) / n
                line += f", gpu={gpu:.2f}ms"
                s[section].update({"gpu time":gpu})

            if any("gpu_alloc_peak" in r for r in records):
                gpu_peak = sum(r.get("gpu_alloc_peak", 0)-r.get("gpu_alloc_before", 0) for r in records) / n
                line += f", gpu_peak={gpu_peak/1e6:.1f}MB"
                s[section].update({"gpu peak":gpu_peak/1e6})

            if any("gpu_mem_used_mb" in r for r in records):
                used = [r["gpu_mem_used_mb"] for r in records if "gpu_mem_used_mb" in r]
                s[section].update({"gpu memory": sum(used) / len(used)})

            if any("gpu_energy_mJ" in r and r["gpu_energy_mJ"] is not None for r in records):
                gpu_energy = sum((r.get("gpu_energy_mJ") or 0) for r in records) / n
                line += f", gpu_energy={gpu_energy/1000:.3f}J"
                s[section].update({"gpu energy":gpu_energy/1000})

            if any("gpu_util_pct" in r for r in records):
                avg_util = sum(r.get("gpu_util_pct", 0) for r in records) / n
                s[section].update({"avg gpu util pct": avg_util})

            if any("cpu_rss_delta" in r for r in records):
                cpu = sum(r.get("cpu_rss_delta", 0) for r in records) / n
                line += f", cpu_dRSS={cpu/1e6:.1f}MB"
                s[section].update({"cpu dRSS":cpu/1e6})

        if self.vlm_samples:
            s["vlm"] = {
                "num_samples": len(self.vlm_samples),
                "total_prompt_tokens": sum(r["prompt_tokens"] for r in self.vlm_samples),
                "total_gen_tokens": sum(r["gen_tokens"] for r in self.vlm_samples),
            }

        return s
