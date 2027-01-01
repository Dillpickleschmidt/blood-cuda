"""Check every complex output from a direct launch and two graph replays."""

import subprocess
import sys
from pathlib import Path

import numpy as np

CASES = {
    "default": (1024, np.complex64),
    "tuned": (1024, np.complex64),
    "roundtrip": (1024, np.complex64),
    "partial": (1024, np.complex64),
    "inverse": (1024, np.complex128),
    "small": (16, np.complex64),
    "large": (16384, np.complex64),
    "prime": (1019, np.complex64),
}


def inputs(size, dtype):
    rng = np.random.default_rng(size)
    for index in range(3):
        raw = rng.standard_normal((3, size)) + 1j * rng.standard_normal((3, size))
        values = (raw / 16).astype(dtype)
        values.tofile(f"{size}-{dtype().itemsize}-{index}.bin")


def reference(name, data, size):
    if name == "roundtrip":
        return data * size
    if name == "inverse":
        return np.fft.ifft(data) * size
    return np.fft.fft(data)


def check(name, size, dtype):
    worst = 0.0
    peak = 0.0
    for index in range(3):
        raw = np.fromfile(f"{size}-{dtype().itemsize}-{index}.bin", dtype).reshape(3, size)
        data = raw.astype(np.complex128)
        expected = reference(name, data, size)
        actual = np.fromfile(f"{name}-{index}.out", dtype).reshape(expected.shape)
        error = np.abs(actual - expected)
        relative = np.linalg.norm(error) / np.linalg.norm(expected)
        largest = np.max(error)
        limit = 1e-12 if dtype == np.complex128 else 1e-5
        if not (relative <= limit and largest <= limit * np.max(np.abs(expected))):
            raise ValueError(f"{name} run {index} relative L2 {relative}, max abs {largest}")
        worst = max(worst, relative)
        peak = max(peak, largest)
    print(f"{name:8} relative L2 {worst:.3g}  max abs {peak:.3g}")


def main():
    for size, dtype in set(CASES.values()):
        inputs(size, dtype)
    subprocess.run(sys.argv[1:], check=True)
    for name, (size, dtype) in CASES.items():
        if name == "prime" and Path("prime.unsupported").exists():
            continue
        check(name, size, dtype)


if __name__ == "__main__":
    main()
