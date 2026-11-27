"""Environment capture, GPU telemetry and interference checks for one timing process."""

import hashlib
import os
import platform
import subprocess
import time
from pathlib import Path

GPU_FIELDS = (
    "timestamp", "index", "uuid", "clocks.sm", "clocks.mem", "power.draw", "power.limit",
    "temperature.gpu", "utilization.gpu", "memory.used",
    "clocks_event_reasons.active", "clocks_event_reasons.sw_thermal_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown", "clocks_event_reasons.sw_power_cap",
)


def _run(command) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return f"unavailable: {error}"


def physical_gpu() -> str | None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible.split(",")[0] if visible else None


def gpu_static(index: str) -> dict:
    query = "uuid,name,memory.total,power.limit,driver_version,pci.bus_id,clocks.max.sm"
    fields = _run(["nvidia-smi", f"--id={index}", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    keys = ("uuid", "name", "memory_total_mib", "power_limit_w", "driver", "pci_bus_id", "max_sm_clock_mhz")
    return dict(zip(keys, (field.strip() for field in fields.split(",")))) if "," in fields else {"error": fields}


def gpu_processes(uuid: str) -> list[dict]:
    rows = _run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"])
    processes = []
    for row in rows.splitlines():
        parts = [part.strip() for part in row.split(",")]
        if len(parts) == 3 and parts[0] == uuid:
            processes.append({"pid": int(parts[1]), "used_mib": parts[2]})
    return processes


def host_load() -> dict:
    load = os.getloadavg()
    pressure = {}
    for kind in ("cpu", "memory", "io"):
        path = Path(f"/proc/pressure/{kind}")
        pressure[kind] = path.read_text().strip() if path.exists() else None
    return {"time": time.time(), "loadavg": load, "psi": pressure}


def _cuda_distributions() -> dict:
    from importlib.metadata import distributions

    return {
        dist.metadata["Name"]: dist.version for dist in distributions()
        if (dist.metadata["Name"] or "").startswith(("nvidia-", "jax-cuda"))
    }


def environment(extra: dict | None = None) -> dict:
    import jax
    import jaxlib
    import numpy
    import scipy

    repository = Path(__file__).resolve().parents[2]
    upstream = repository / "data" / "upstream"
    revisions = {}
    for path in upstream.glob("*/source-revisions.json"):
        revisions[path.parent.name] = path.read_text()
    index = physical_gpu()
    info = {
        "git_revision": _run(["git", "-C", str(repository), "rev-parse", "HEAD"]),
        "git_dirty": bool(_run(["git", "-C", str(repository), "status", "--porcelain", "--untracked-files=no"])),
        "upstream_revisions": revisions,
        "hostname": platform.node(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "cuda_libraries": _cuda_distributions(),
        "env": {key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE",
            "XLA_PYTHON_CLIENT_MEM_FRACTION", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "PYTHONPATH",
        )},
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "gpu_index": index,
        "gpu": gpu_static(index) if index is not None else None,
    }
    info.update(extra or {})
    return info


class Telemetry:
    """Samples nvidia-smi for one GPU every `period_ms` into a CSV file while active."""

    def __init__(self, index: str, path: Path, period_ms: int = 200):
        self.index, self.path, self.period_ms = index, path, period_ms
        self.process = None

    def __enter__(self):
        self.stream = self.path.open("w")
        self.process = subprocess.Popen(
            ["nvidia-smi", f"--id={self.index}", f"--query-gpu={','.join(GPU_FIELDS)}",
             "--format=csv,nounits", f"-lms={self.period_ms}"],
            stdout=self.stream, stderr=subprocess.STDOUT,
        )
        return self

    def __exit__(self, *exc):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.stream.close()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
