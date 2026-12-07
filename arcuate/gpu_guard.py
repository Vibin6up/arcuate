"""GPU-1 isolation guard and host/GPU resource telemetry."""

from __future__ import annotations

import logging
import os
import resource
import subprocess
import sys
from typing import Any

logger = logging.getLogger(__name__)

_REQUIRED_ENV: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "1",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def enforce_gpu1(mem_fraction: float = 0.88) -> None:
    """Pin the process strictly to physical GPU 1 and cap its VRAM fraction.

    Must be invoked before ``torch`` is imported anywhere in the process so
    that CUDA initializes with ``CUDA_VISIBLE_DEVICES="1"`` and
    ``CUDA_DEVICE_ORDER="PCI_BUS_ID"``, mapping logical ``cuda:0`` exclusively
    to physical GPU 1.
    """
    if not (0.0 < mem_fraction <= 1.0):
        raise ValueError(f"mem_fraction must be in (0.0, 1.0], got {mem_fraction}")

    torch_already_imported = "torch" in sys.modules
    for key, value in _REQUIRED_ENV.items():
        os.environ[key] = value

    if torch_already_imported:
        logger.warning(
            "torch was already imported before enforce_gpu1(); "
            "verifying existing CUDA visibility."
        )

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available after setting CUDA_VISIBLE_DEVICES=1.")

    device_count = torch.cuda.device_count()
    if device_count != 1:
        raise RuntimeError(
            f"Expected exactly 1 visible CUDA device (physical GPU 1), found {device_count}."
        )

    torch.cuda.set_per_process_memory_fraction(mem_fraction, 0)

    try:
        soft_rt, hard_rt = resource.getrlimit(resource.RLIMIT_RTTIME)
        logger.info(
            "GPU-1 guard active (device=%s, mem_fraction=%.2f, RLIMIT_RTTIME soft=%s hard=%s)",
            torch.cuda.get_device_name(0),
            mem_fraction,
            soft_rt,
            hard_rt,
        )
    except (AttributeError, OSError, ValueError) as exc:
        logger.info(
            "GPU-1 guard active (device=%s, mem_fraction=%.2f); RLIMIT_RTTIME unavailable: %s",
            torch.cuda.get_device_name(0),
            mem_fraction,
            exc,
        )


def _read_host_mem_available_mib() -> float:
    """Parse ``MemAvailable`` from ``/proc/meminfo`` and return MiB."""
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = int(parts[1])
                    return round(kb / 1024.0, 2)
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def snapshot_resources() -> dict[str, Any]:
    """Query ``nvidia-smi`` and ``/proc/meminfo`` for live GPU and host memory."""
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )

    gpu_used: dict[int, int] = {}
    for raw_line in proc.stdout.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = [part.strip() for part in line.split(",")]
        if len(fields) < 3:
            continue
        idx = int(fields[0])
        used_mib = int(fields[1])
        gpu_used[idx] = used_mib

    if 0 not in gpu_used or 1 not in gpu_used:
        raise RuntimeError(f"Expected GPU 0 and GPU 1 in nvidia-smi output, got: {gpu_used}")

    return {
        "gpu0_used_mib": gpu_used[0],
        "gpu1_used_mib": gpu_used[1],
        "host_mem_avail_mib": _read_host_mem_available_mib(),
    }
