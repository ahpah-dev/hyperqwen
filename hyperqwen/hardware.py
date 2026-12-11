"""Windows & NVIDIA GPU hardware telemetry and process optimization layer."""

from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# Win32 constants
HIGH_PRIORITY_CLASS = 0x00000080
ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
PROCESS_SET_INFORMATION = 0x0200


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


@dataclass
class GPUInfo:
    index: int
    name: str
    compute_cap: str
    vram_total_mib: int
    vram_used_mib: int
    vram_free_mib: int
    pcie_gen: int
    pcie_width: int
    temp_c: int
    util_gpu_pct: int
    util_mem_pct: int
    power_w: float
    power_limit_w: float

    @property
    def is_blackwell(self) -> bool:
        try:
            major = int(self.compute_cap.split(".")[0])
            return major >= 10
        except Exception:
            return "50" in self.name


@dataclass
class HostMemoryInfo:
    total_mib: int
    avail_mib: int
    load_pct: int
    pagefile_total_mib: int
    pagefile_avail_mib: int


@dataclass
class HardwareSnapshot:
    gpu: GPUInfo
    ram: HostMemoryInfo
    cpu_cores: int
    cpu_threads: int
    conflicting_servers: List[Dict[str, object]]


def query_host_memory() -> HostMemoryInfo:
    """Query exact physical RAM availability via Win32 GlobalMemoryStatusEx."""
    if os.name == "nt":
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            mib = 1024 * 1024
            return HostMemoryInfo(
                total_mib=int(stat.ullTotalPhys // mib),
                avail_mib=int(stat.ullAvailPhys // mib),
                load_pct=int(stat.dwMemoryLoad),
                pagefile_total_mib=int(stat.ullTotalPageFile // mib),
                pagefile_avail_mib=int(stat.ullAvailPageFile // mib),
            )
    return HostMemoryInfo(16384, 8192, 50, 32768, 16384)


def query_gpu(index: int = 0) -> GPUInfo:
    """Query live NVIDIA GPU telemetry via nvidia-smi."""
    fields = [
        "index",
        "name",
        "compute_cap",
        "memory.total",
        "memory.used",
        "memory.free",
        "pcie.link.gen.current",
        "pcie.link.width.current",
        "temperature.gpu",
        "utilization.gpu",
        "utilization.memory",
        "power.draw",
        "power.limit",
    ]
    out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={index}",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=5,
    ).strip()
    parts = [p.strip() for p in out.splitlines()[0].split(",")]

    def _int(s: str, default: int = 0) -> int:
        try:
            return int(float(s))
        except Exception:
            return default

    def _flt(s: str, default: float = 0.0) -> float:
        try:
            return float(s)
        except Exception:
            return default

    return GPUInfo(
        index=_int(parts[0], index),
        name=parts[1],
        compute_cap=parts[2],
        vram_total_mib=_int(parts[3]),
        vram_used_mib=_int(parts[4]),
        vram_free_mib=_int(parts[5]),
        pcie_gen=_int(parts[6], 3),
        pcie_width=_int(parts[7], 16),
        temp_c=_int(parts[8]),
        util_gpu_pct=_int(parts[9]),
        util_mem_pct=_int(parts[10]),
        power_w=_flt(parts[11]),
        power_limit_w=_flt(parts[12], 250.0),
    )


def detect_conflicting_llm_processes() -> List[Dict[str, object]]:
    """Detect existing llama-server / ollama GPU compute processes holding VRAM."""
    results: List[Dict[str, object]] = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        for line in out.splitlines():
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    used = int(float(parts[2]))
                except Exception:
                    used = 0
                if used >= 256:
                    results.append(
                        {"pid": int(parts[0]), "name": parts[1], "vram_mib": used}
                    )
    except Exception:
        pass
    return results


def query_cpu_topology() -> tuple[int, int]:
    """Return (physical_cores, logical_threads) instantaneously."""
    logical = os.cpu_count() or 12
    # On modern x86_64 SMT CPUs (e.g. Ryzen 9 3900X: 12C/24T), physical = logical // 2
    physical = max(1, logical // 2) if logical >= 8 else logical
    return physical, logical


def snapshot_hardware(gpu_index: int = 0) -> HardwareSnapshot:
    gpu = query_gpu(gpu_index)
    ram = query_host_memory()
    cores, threads = query_cpu_topology()
    conflicts = detect_conflicting_llm_processes()
    return HardwareSnapshot(
        gpu=gpu,
        ram=ram,
        cpu_cores=cores,
        cpu_threads=threads,
        conflicting_servers=conflicts,
    )


def boost_process_priority(pid: int, high: bool = True) -> bool:
    """Elevate worker process priority on Windows to reduce scheduling jitter."""
    if os.name != "nt":
        return False
    try:
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(PROCESS_SET_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            cls = HIGH_PRIORITY_CLASS if high else ABOVE_NORMAL_PRIORITY_CLASS
            return bool(k32.SetPriorityClass(handle, cls))
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return False


def locate_runtime_paths() -> Dict[str, Optional[str]]:
    """Locate Unsloth's Blackwell-compiled llama.cpp DLLs/binaries and CUDA 13 runtime."""
    home = Path.home()
    llama_dir = home / ".unsloth" / "llama.cpp" / "build" / "bin" / "Release"
    torch_lib = (
        home
        / ".unsloth"
        / "studio"
        / "unsloth_studio"
        / "Lib"
        / "site-packages"
        / "torch"
        / "lib"
    )
    server_exe = llama_dir / "llama-server.exe"
    llama_dll = llama_dir / "llama.dll"
    ggml_cuda_dll = llama_dir / "ggml-cuda.dll"

    return {
        "llama_dir": str(llama_dir) if llama_dir.is_dir() else None,
        "torch_lib": str(torch_lib) if torch_lib.is_dir() else None,
        "llama_server": str(server_exe) if server_exe.is_file() else None,
        "llama_dll": str(llama_dll) if llama_dll.is_file() else None,
        "ggml_cuda_dll": str(ggml_cuda_dll) if ggml_cuda_dll.is_file() else None,
    }
