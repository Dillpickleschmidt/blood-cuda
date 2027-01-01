"""Build the FFT benchmark, verify each output, and report process medians."""

import argparse
import csv
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
ROUTES = ("default", "tuned", "template", "plan", "callback")
BATCHES = (16, 256)
GROUPS = 32
SIZE = 1024


def cuda_root():
    if os.getenv("CUDA_HOME"):
        return Path(os.environ["CUDA_HOME"]).resolve()
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise SystemExit("Set CUDA_HOME or add nvcc to PATH.")
    return Path(nvcc).resolve().parents[1]


def prepend_path(key, directory):
    paths = [str(directory), os.getenv(key)]
    os.environ[key] = os.pathsep.join(filter(None, paths))


def toolkit():
    cuda = cuda_root()
    if not os.getenv("MATHDX_ROOT"):
        raise SystemExit("Set MATHDX_ROOT to the CUDA C++ MathDx directory.")
    prepend_path("LIBRARY_PATH", cuda / "lib64")
    prepend_path("LD_LIBRARY_PATH", cuda / "lib64")
    if os.getenv("MATHDX_LIB_ROOT"):
        prepend_path("LD_LIBRARY_PATH", Path(os.environ["MATHDX_LIB_ROOT"]).resolve() / "lib")
    return cuda / "bin" / "nvcc"


def build(out):
    nvcc = toolkit()
    mathdx = Path(os.environ["MATHDX_ROOT"]).resolve()
    subprocess.run(["blood", "build", "fft_bench.main", "--release", "-o", out / "client"],
                   cwd=HERE.parents[1], check=True)
    device = subprocess.run([out / "client"], env=dict(os.environ, ROUTE="device"),
                            text=True, stderr=subprocess.PIPE)
    if device.returncode:
        raise SystemExit(f"Device or libmathdx query failed\n{device.stderr}")
    print(device.stderr.strip())
    sm = dict(line.split() for line in device.stderr.splitlines())["sm"]
    common = [nvcc, "-std=c++17", f"-arch=sm_{sm}"]
    jobs = {
        "template.cubin": ["--cubin", f"-DTARGET_SM={sm}0", "-I", mathdx / "include",
                           "-I", mathdx / "external/cutlass/include", HERE / "transform.cu"],
        "magnitude.cubin": ["--cubin", HERE / "magnitude.cu"],
        "store.fatbin": ["--fatbin", "-dc", "-dlto", "-DSTORE_CALLBACK", HERE / "magnitude.cu"],
    }
    for name, options in jobs.items():
        start = perf_counter_ns()
        subprocess.run([*common, *options, "-o", out / name], check=True)
        print(f"{name} nvcc {(perf_counter_ns() - start) / 1e6:.2f} ms")
    for name in ("transform.cu", "power.cuh"):
        shutil.copyfile(HERE / name, out / name)


def reference(out, batch):
    rng = np.random.default_rng(119)
    data = rng.standard_normal((GROUPS, batch, SIZE, 2), dtype=np.float32) / 16
    data.tofile(out / "input.bin")
    values = data.view(np.complex64).reshape(GROUPS, batch, SIZE)
    return np.abs(np.fft.fft(values.astype(np.complex128)) / SIZE) ** 2


def check_output(out, route, mode, expected):
    file = out / f"{mode}.bin"
    actual = np.fromfile(file, np.float32)
    file.unlink()
    ref = expected[0] if mode == "request" else expected
    if route == "callback" and mode != "request":
        actual = actual.reshape(GROUPS, 2, -1)[:, 0]
    diff = actual.reshape(ref.shape) - ref
    error = np.max(np.abs(diff))
    relative = np.linalg.norm(diff) / np.linalg.norm(ref)
    if not (relative <= 1e-5 and error <= 5e-8):
        raise ValueError(f"{route} {mode} relative L2 {relative}, max abs {error}")
    return relative, error


def check(out, route, expected):
    errors = [check_output(out, route, mode, expected) for mode in ("direct", "graph", "request")]
    relative, absolute = zip(*errors)
    return {"relative_l2": max(relative), "max_abs": max(absolute)}


def trial(out, route, batch, expected):
    with TemporaryDirectory(dir=out) as cache:
        env = dict(os.environ, ROUTE=route, BATCH=str(batch), CUDA_CACHE_PATH=cache)
        result = subprocess.run([out / "client"], cwd=out, env=env, text=True, stderr=subprocess.PIPE)
    if result.returncode:
        raise SystemExit(f"{route} failed\n{result.stderr}")
    errors = check(out, route, expected)
    return {**errors, **process_medians(route, result.stderr)}


def process_medians(route, report):
    samples = defaultdict(list)
    for line in report.splitlines():
        name, value = line.split()
        samples[name].append(float(value))
    for key in ("direct_ns", "graph_ns", "upload_ns", "download_ns", "request_ns"):
        if len(samples[key]) != 10:
            raise ValueError(f"Missing {key} measurements for {route}")
    return {key: median(values) for key, values in samples.items()}


def measure(out, runs):
    build(out)
    for batch in BATCHES:
        expected = reference(out, batch)
        for i in range(runs):
            offset = i % len(ROUTES)
            for route in ROUTES[offset:] + ROUTES[:offset]:
                metrics = trial(out, route, batch, expected)
                yield {"batch": batch, "route": route, "run": i + 1, **metrics}
            print(f"Verified all paths for batch {batch}, round {i + 1}/{runs}", flush=True)


def interval(subset, metric):
    values = [r[f"{metric}_ns"] / 1000 for r in subset]
    return f"{metric} {median(values):.3f} [{min(values):.3f}, {max(values):.3f}]"


def summarize(rows):
    print("Microseconds per batch, median [minimum, maximum] of process medians")
    groups = defaultdict(list)
    for row in rows:
        groups[row["batch"], row["route"]].append(row)
    for (batch, route), subset in groups.items():
        metrics = ("direct", "graph", "upload", "download", "request")
        print(f"{batch:3} {route:8}", *(interval(subset, key) for key in metrics))


def write_csv(path, rows):
    with path.open("w", newline="") as dest:
        columns = ["batch", "route", "run"]
        metrics = sorted(set().union(*rows).difference(columns))
        writer = csv.DictWriter(dest, [*columns, *metrics], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=5, type=int)
    parser.add_argument("--csv", type=Path)
    options = parser.parse_args()
    if options.runs < 1:
        parser.error("--runs must be positive")
    with TemporaryDirectory() as temp:
        rows = list(measure(Path(temp), options.runs))
    summarize(rows)
    if options.csv:
        write_csv(options.csv, rows)


if __name__ == "__main__":
    main()
