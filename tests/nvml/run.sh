#!/bin/sh
# Check NVML calls and cleanup with a test driver or a live GPU.
set -eu
cd "$(dirname "$0")/../.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

blood build test_nvml.main --release -o "$dir/client"
if ldd "$dir/client" | grep -E 'libnvidia-ml|libcuda|libmathdx|libcufft|libnvJitLink|libnvrtc'; then
    echo "The NVML client must start without linked NVIDIA shared libraries" >&2
    exit 1
fi

lib="$dir/libnvidia-ml.so.1"
driver() {
    "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -fPIC -shared "$@" tests/nvml/nvml_driver.c -o "$lib"
}

run_fake() {
    mode=$1
    LD_LIBRARY_PATH="$dir" NVML_TEST_MODE="$mode" "$dir/client" || {
        echo "NVML fake check failed in mode $mode" >&2
        exit 1
    }
}

# An empty file shadows any system libnvidia-ml.so.1 installation.
: > "$lib"
run_fake unavailable

driver -DnvmlInit_v2=missing_init
run_fake missing-init

driver -DnvmlShutdown=missing_shutdown
run_fake missing-shutdown

driver -DnvmlDeviceGetCount_v2=missing_count
run_fake missing-count

driver -DnvmlDeviceGetPowerUsage=missing_power
run_fake missing-power

driver -DOMIT_MEM_V2 -DOMIT_MEM_V1
run_fake missing-memory

driver -DOMIT_TEMP_V -DOMIT_TEMP_V1
run_fake missing-temp

driver -DOMIT_MEM_V2 -DOMIT_TEMP_V -DnvmlDeviceGetHandleByUUIDV=missing_uuid_v
run_fake legacy-compat

driver
for mode in \
    full-fake zero-devices no-gpu gpu-not-found init-version-mismatch init-unknown \
    shutdown-fail body-fail body-and-shutdown-fail no-permission \
    unsupported-power unsupported-memory unsupported-temperature \
    unsupported-utilization unavailable-utilization \
    version-mismatch-metrics gpu-lost bad-utilization bad-unterminated bad-null-handle
do
    run_fake "$mode"
done

echo "NVML ABI and cleanup checks passed"

if [ "${1:-}" = "--live" ]; then
    blood build telemetry.main --release -o "$dir/telemetry"
    "$dir/telemetry" 0 > "$dir/live.out"
    uuid=$(awk 'NR==1 {print $1}' "$dir/live.out")
    nvidia-smi --id="$uuid" --query-gpu=uuid --format=csv,noheader | grep -Fxq "$uuid"
    echo "The CUDA UUID matched the NVML device"
fi
