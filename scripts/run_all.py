"""Run every stage in its own process; after a crash (for example out of memory) wait for free memory and
start the stage again. Finished battery months are cached, so no work is lost.

    python scripts/run_all.py [stage ...]
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEED_MB = 1200


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "free", "pt", "pf", "vt", "vf", "ve")]


def free_mb() -> float:
    if sys.platform != "win32":
        return float("inf")
    s = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.free / 2**20


def run(stage: str, attempts: int = 30) -> None:
    for attempt in range(1, attempts + 1):
        while free_mb() < NEED_MB:
            print(f"waiting for memory ({free_mb():.0f} MB free)", flush=True)
            time.sleep(60)
        print(f"[{time.strftime('%H:%M:%S')}] {stage}, attempt {attempt}, {free_mb():.0f} MB free", flush=True)
        proc = subprocess.run([sys.executable, "-u", "-m", "nordbess.run", stage], cwd=ROOT / "src",
                              capture_output=True, text=True, errors="replace")
        print(proc.stdout, end="", flush=True)
        if proc.returncode == 0:
            return
        tail = proc.stderr[-2000:]
        print(tail, flush=True)
        memory = any(k in tail for k in ("MemoryError", "ArrayMemoryError", "bad_alloc", "paging file")) \
            or proc.returncode in (3221225495, 3221226505, -9, 137)
        if not memory:
            raise SystemExit(f"stage {stage} failed for a reason other than memory")
        time.sleep(120)
    raise SystemExit(f"stage {stage} failed {attempts} times")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["markets", "forecast", "imbalance", "bess", "report"]:
        run(name)
    print("ALL DONE", flush=True)
