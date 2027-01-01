"""Build the three clients and compare median times across all run orders."""

import math
import os
import shutil
import subprocess
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


def build(out):
    toolkit = os.getenv("CUDA_HOME")
    nvcc = shutil.which("nvcc")
    if not toolkit and not nvcc:
        raise SystemExit("Set CUDA_HOME or add nvcc to PATH.")
    cuda = Path(toolkit) if toolkit else Path(nvcc).resolve().parents[1]
    for key in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        os.environ[key] = os.pathsep.join(filter(None, [str(cuda / "lib64"), os.getenv(key)]))
    subprocess.run(["blood", "build", "bench.main", "--opt", "3", "-o", out / "blood"], check=True)
    subprocess.run([
        "cargo", "build", "--release", "--locked", "--manifest-path", "bench/Cargo.toml",
        "--target-dir", out,
    ], check=True)
    subprocess.run([
        "g++", "-std=c++17", "-O3", "-I", cuda / "include", "bench/cuda.cpp",
        "-L", cuda / "lib64", "-lcufft", "-lcublas", "-lcudart", "-o", out / "cpp",
    ], check=True)
    return {"Blood": out / "blood", "cudarc": out / "release/rust", "C++": out / "cpp"}


def measurement(line, n, trial):
    side, index, count, elapsed = line.split()
    batch = 4096 if n == 64 else 1024
    steps = batch if trial < 16 else 1
    if (int(side), int(index), int(count)) != (n, trial, steps):
        raise ValueError(f"Unexpected sample: {line}")
    us = float(elapsed) / steps / 1000
    if not math.isfinite(us) or us <= 0:
        raise ValueError(f"Invalid time: {elapsed}")
    window = "Batch" if steps > 1 else "Request"
    mode = "Graph" if trial % 2 else "Direct"
    return (window, n, mode), us


def sample(executable):
    lines = subprocess.check_output([executable], text=True).splitlines()
    expected = [(n, trial) for n in (64, 256) for trial in range(80)]
    times = defaultdict(list)
    for line, (n, trial) in zip(lines, expected, strict=True):
        case, us = measurement(line, n, trial)
        if 8 <= trial < 16 or trial >= 20:
            times[case].append(us)
    return {key: median(values) for key, values in times.items()}


def summary(values):
    return f"{median(values):.2f} ({min(values):.2f}–{max(values):.2f})"


def compare(clients):
    results = defaultdict(lambda: defaultdict(list))
    for order in list(permutations(clients)) * 2:
        for name in order:
            for case, us in sample(clients[name]).items():
                results[case][name].append(us)
    print("Microseconds per step. Median (range) of 12 process medians.")
    print("Window | N | Mode | Blood | cudarc | C++")
    for case, runs in sorted(results.items()):
        print(*case, *(summary(runs[name]) for name in clients), sep=" | ")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    with TemporaryDirectory() as directory:
        compare(build(Path(directory)))
