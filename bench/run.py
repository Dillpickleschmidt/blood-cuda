"""Build and compare the three CUDA clients, with optional CSV output."""

import argparse
import csv
import math
import os
import shutil
import subprocess
from collections import defaultdict
from itertools import permutations, product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import NamedTuple

CLIENTS = {"Blood": "blood", "cudarc": "release/rust", "C++": "cpp"}
ORDERS = list(permutations(CLIENTS)) * 2
CSV_HEADER = ["work", "shape", "mode", "client", *(f"run_{i + 1}" for i in range(len(ORDERS)))]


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
    return {name: out / path for name, path in CLIENTS.items()}


class Trial(NamedTuple):
    work: str
    size: int
    group: int
    index: int
    steps: int

    def label(self):
        work = "request" if self.steps == 1 else self.work
        return case_label(work, self.size, self.group, self.index % 2 == 1)

    def measured(self):
        return 8 <= self.index < 16 or self.index >= 20


def case_label(work, size, group, replay):
    mode = "Graph" if replay else "Direct"
    if work == "fft":
        return "16 FFTs", f"{size} stream{'s' if size == 2 else ''}, {group} per call", mode
    shape = f"{size} × {size}"
    if work == "request":
        return "Request", shape, mode
    return "Chain", shape, f"Graph × {group}" if replay else mode


def schedule():
    for (side, steps), depth in product([(64, 4096), (256, 1024)], [1, 8, 32]):
        for trial in range(80 if depth == 1 else 16):
            yield Trial("chain", side, depth, trial, steps if trial < 16 else 1)
    for streams, batch, trial in product([1, 2], [1, 8], range(16)):
        yield Trial("fft", streams, batch, trial, 512)


def measurement(line, expected):
    *fields, elapsed = line.split()
    if fields != list(map(str, expected)):
        raise ValueError(f"Expected {expected}, got {line}")
    us = float(elapsed) / expected.steps / 1000
    if not math.isfinite(us) or us <= 0:
        raise ValueError(f"Invalid time: {elapsed}")
    return us


def sample(executable):
    lines = subprocess.check_output([executable], text=True).splitlines()
    times = defaultdict(list)
    for line, case in zip(lines, schedule(), strict=True):
        us = measurement(line, case)
        if case.measured():
            times[case.label()].append(us)
    return {key: median(values) for key, values in times.items()}


def summary(values):
    return f"{median(values):.2f} ({min(values):.2f}–{max(values):.2f})"


def compare(clients):
    results = defaultdict(lambda: defaultdict(list))
    for order in ORDERS:
        for name in order:
            for case, us in sample(clients[name]).items():
                results[case][name].append(us)
    return results


def save(path, results):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(CSV_HEADER)
        for case, runs in results.items():
            for client in CLIENTS:
                writer.writerow([*case, client, *runs[client]])


def show(results):
    print(f"Microseconds per step, request, or 16 FFTs. Median (range) of {len(ORDERS)} process medians.")
    print("Work | Shape | Mode | Blood | cudarc | C++")
    print("--- | --- | --- | ---: | ---: | ---:")
    for case, runs in results.items():
        print(*case, *(summary(runs[name]) for name in CLIENTS), sep=" | ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, metavar="FILE", help="Save process medians to a CSV file.")
    args = parser.parse_args()
    output = args.save.absolute() if args.save else None
    os.chdir(Path(__file__).resolve().parents[1])
    with TemporaryDirectory() as directory:
        results = compare(build(Path(directory)))
    show(results)
    if output:
        save(output, results)
