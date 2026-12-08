"""Phase 17.7 Cross-Platform Host Resource Probe (Peak RAM / Peak GPU VRAM / Disk Telemetry)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List
import torch
import yaml

from evanthea.workbench.schemas.execution_state import ResourceSnapshot

DEFAULT_LIMITS_PATH = Path("configs/workbench/RESOURCE_LIMITS.yaml")
DEFAULT_PROFILES_PATH = Path("configs/workbench/EXECUTION_PROFILES.yaml")


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def probe_system_ram_gb() -> tuple[float, float]:
    """Returns (total_ram_gb, available_ram_gb) without requiring psutil."""
    if sys.platform.startswith("win"):
        try:
            m = _WinMemoryStatusEx()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return float(m.ullTotalPhys / 1e9), float(m.ullAvailPhys / 1e9)
        except Exception:
            return 16.0, 4.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: Dict[str, float] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                vals[parts[0].rstrip(":")] = float(parts[1]) * 1024.0 / 1e9
        tot = vals.get("MemTotal", 16.0)
        avail = vals.get("MemAvailable", vals.get("MemFree", 4.0))
        return tot, avail
    return 16.0, 4.0


def compute_directory_size_mb(directory: Path) -> float:
    """Computes total bytes written inside an experiment output directory in MB."""
    if not directory.exists():
        return 0.0
    total = 0
    for p in directory.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return float(total / 1e6)


class ResourceMonitor:
    """Monitors peak RAM, peak GPU VRAM, disk usage, and CPU cores against configured resource limits."""

    def __init__(
        self,
        active_profile: str = "gpu_full",
        limits_path: Path = DEFAULT_LIMITS_PATH,
        profiles_path: Path = DEFAULT_PROFILES_PATH,
    ) -> None:
        self.active_profile = active_profile
        self.degraded_mode = False
        self.peak_ram_used_gb: float = 0.0
        self.min_ram_avail_gb: float = 9999.0
        self.peak_gpu_vram_mb: float = 0.0
        self.limits: Dict[str, Any] = {}
        self.profiles: Dict[str, Any] = {}
        if Path(limits_path).is_file():
            self.limits = yaml.safe_load(Path(limits_path).read_text(encoding="utf-8")) or {}
        if Path(profiles_path).is_file():
            raw_p = yaml.safe_load(Path(profiles_path).read_text(encoding="utf-8")) or {}
            self.profiles = raw_p.get("profiles", {})

        if self.active_profile == "gpu_full" and not torch.cuda.is_available():
            self.active_profile = "cpu_fallback"
            self.degraded_mode = True

    def snapshot(self, workdir: Path = Path(".")) -> ResourceSnapshot:
        tot_ram, avail_ram = probe_system_ram_gb()
        used_ram = max(0.0, tot_ram - avail_ram)
        self.peak_ram_used_gb = max(self.peak_ram_used_gb, used_ram)
        self.min_ram_avail_gb = min(self.min_ram_avail_gb, avail_ram)

        du = shutil.disk_usage(workdir if workdir.exists() else Path("."))
        disk_free = float(du.free / 1e9)
        gpu_ok = bool(torch.cuda.is_available())
        gpu_mb = float(torch.cuda.memory_allocated() / 1e6) if gpu_ok else 0.0
        gpu_peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if gpu_ok else 0.0
        self.peak_gpu_vram_mb = max(self.peak_gpu_vram_mb, gpu_mb, gpu_peak_mb)

        hw = self.limits.get("hardware_limits", {})
        warn_ram = float(hw.get("ram_soft_warn_free_gb", 2.0))
        min_disk = float(hw.get("disk_min_free_gb", 5.0))
        warnings: List[str] = []
        if avail_ram < warn_ram:
            warnings.append(f"low_free_ram_gb={avail_ram:.2f}<{warn_ram:.2f}")
        if disk_free < min_disk:
            warnings.append(f"low_free_disk_gb={disk_free:.2f}<{min_disk:.2f}")

        return ResourceSnapshot(
            cpu_logical_cores=int(os.cpu_count() or 1),
            ram_total_gb=round(tot_ram, 3),
            ram_avail_gb=round(avail_ram, 3),
            ram_used_gb=round(used_ram, 3),
            disk_free_gb=round(disk_free, 3),
            gpu_available=gpu_ok,
            gpu_allocated_mb=round(gpu_mb, 3),
            gpu_peak_allocated_mb=round(self.peak_gpu_vram_mb, 3),
            active_profile=self.active_profile,
            degraded_mode=self.degraded_mode,
            warnings=warnings,
        )
