"""
board/memory_profile.py — process & system memory telemetry for KV260 / Linux.

Writes human-readable lines and optional JSON for benchmark logs under logs/.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_proc_kb(key: str) -> Optional[int]:
    """Read a kB value from /proc/meminfo or /proc/self/status."""
    if key == "VmRSS":
        path = Path("/proc/self/status")
        if not path.is_file():
            return None
        for line in path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
        return None

    path = Path("/proc/meminfo")
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1])
    return None


@dataclass
class MemorySnapshot:
    label: str
    timestamp: str
    process_rss_mb: float
    system_total_mb: float
    system_used_mb: float
    system_available_mb: float
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def system_used_pct(self) -> float:
        if self.system_total_mb <= 0:
            return 0.0
        return 100.0 * self.system_used_mb / self.system_total_mb


class MemoryProfiler:
    """Track RSS peaks across benchmark phases."""

    def __init__(self) -> None:
        self._snapshots: List[MemorySnapshot] = []
        self._peak_rss_mb: float = 0.0

    def snapshot(self, label: str, **extra: Any) -> MemorySnapshot:
        rss_kb = _read_proc_kb("VmRSS") or 0
        total_kb = _read_proc_kb("MemTotal") or 0
        avail_kb = _read_proc_kb("MemAvailable") or 0
        used_kb = max(0, total_kb - avail_kb)

        snap = MemorySnapshot(
            label=label,
            timestamp=datetime.now(timezone.utc).isoformat(),
            process_rss_mb=round(rss_kb / 1024.0, 1),
            system_total_mb=round(total_kb / 1024.0, 1),
            system_used_mb=round(used_kb / 1024.0, 1),
            system_available_mb=round(avail_kb / 1024.0, 1),
            extra=dict(extra),
        )
        self._snapshots.append(snap)
        self._peak_rss_mb = max(self._peak_rss_mb, snap.process_rss_mb)
        return snap

    @property
    def peak_rss_mb(self) -> float:
        return self._peak_rss_mb

    @property
    def snapshots(self) -> List[MemorySnapshot]:
        return list(self._snapshots)

    def summary_dict(self) -> dict:
        peak_sys = max((s.system_used_mb for s in self._snapshots), default=0.0)
        return {
            "peak_process_rss_mb": self._peak_rss_mb,
            "peak_system_used_mb": peak_sys,
            "snapshots": [asdict(s) for s in self._snapshots],
        }

    def write_log(self, log_dir: Path, prefix: str = "memory") -> Path:
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        json_path = log_dir / f"{prefix}_{ts}.json"
        txt_path = log_dir / f"{prefix}_{ts}.txt"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.summary_dict(), f, indent=2)

        lines = [
            f"# Memory profile {ts}",
            f"peak_process_rss_mb: {self._peak_rss_mb:.1f}",
            "",
        ]
        for s in self._snapshots:
            lines.append(
                f"{s.label:24s}  RSS={s.process_rss_mb:7.1f} MB  "
                f"sys={s.system_used_mb:.0f}/{s.system_total_mb:.0f} MB "
                f"({s.system_used_pct:.1f}%)"
            )
        txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return json_path


def default_log_dir(project_root: Optional[Path] = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[2]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return root / "logs" / f"benchmark_{ts}"
