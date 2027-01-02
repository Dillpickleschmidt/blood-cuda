/** Instantiate CUB reductions, prefix scans, and flagged selection for float and uint32_t. */
#include <cstddef>
#include <cstdint>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

static_assert(sizeof(size_t) == 8 && sizeof(void *) == 8);

enum ElementKind : uint32_t { FLOAT32, UINT32 };
enum SumOp : uint32_t { REDUCE, INCLUSIVE_SCAN, EXCLUSIVE_SCAN };
enum ExtremumOp : uint32_t { EXTREMUM_MIN, EXTREMUM_MAX };

template <class Operation>
static int32_t dispatch(uint32_t kind, uint64_t input, uint64_t output, Operation run) {
    switch (kind) {
    case FLOAT32:
        return run(reinterpret_cast<const float *>(input), reinterpret_cast<float *>(output));
    case UINT32:
        return run(reinterpret_cast<const uint32_t *>(input), reinterpret_cast<uint32_t *>(output));
    default:
        return cudaErrorInvalidValue;
    }
}

extern "C" int32_t blood_cub_sum(uint32_t op, uint32_t kind, uint64_t scratch, size_t *bytes,
                                uint64_t input, uint64_t output, int32_t count, uint64_t stream) {
    auto temp = reinterpret_cast<void *>(scratch);
    auto queue = reinterpret_cast<cudaStream_t>(stream);
    return dispatch(kind, input, output, [&](auto src, auto dst) {
        switch (op) {
        case REDUCE:
            return cub::DeviceReduce::Sum(temp, *bytes, src, dst, count, queue);
        case INCLUSIVE_SCAN:
            return cub::DeviceScan::InclusiveSum(temp, *bytes, src, dst, count, queue);
        case EXCLUSIVE_SCAN:
            return cub::DeviceScan::ExclusiveSum(temp, *bytes, src, dst, count, queue);
        default:
            return cudaErrorInvalidValue;
        }
    });
}

extern "C" int32_t blood_cub_extremum(uint32_t op, uint32_t kind, uint64_t scratch, size_t *bytes,
                                      uint64_t input, uint64_t output, int32_t count,
                                      uint64_t stream) {
    auto temp = reinterpret_cast<void *>(scratch);
    auto queue = reinterpret_cast<cudaStream_t>(stream);
    return dispatch(kind, input, output, [&](auto src, auto dst) {
        switch (op) {
        case EXTREMUM_MIN:
            return cub::DeviceReduce::Min(temp, *bytes, src, dst, count, queue);
        case EXTREMUM_MAX:
            return cub::DeviceReduce::Max(temp, *bytes, src, dst, count, queue);
        default:
            return cudaErrorInvalidValue;
        }
    });
}

extern "C" int32_t blood_cub_arg_extremum(uint32_t op, uint32_t kind, uint64_t scratch,
                                          size_t *bytes, uint64_t input, uint64_t value,
                                          uint64_t index, int64_t count, uint64_t stream) {
    auto temp = reinterpret_cast<void *>(scratch);
    auto pos = reinterpret_cast<uint64_t *>(index);
    auto queue = reinterpret_cast<cudaStream_t>(stream);
    return dispatch(kind, input, value, [&](auto src, auto dst) {
        switch (op) {
        case EXTREMUM_MIN:
            return cub::DeviceReduce::ArgMin(temp, *bytes, src, dst, pos, count, queue);
        case EXTREMUM_MAX:
            return cub::DeviceReduce::ArgMax(temp, *bytes, src, dst, pos, count, queue);
        default:
            return cudaErrorInvalidValue;
        }
    });
}

extern "C" int32_t blood_cub_select_flagged(uint32_t kind, uint64_t scratch, size_t *bytes,
                                           uint64_t input, uint64_t flags, uint64_t output,
                                           uint64_t selected, int64_t count, uint64_t stream) {
    auto temp = reinterpret_cast<void *>(scratch);
    auto mask = reinterpret_cast<const uint8_t *>(flags);
    auto result = reinterpret_cast<uint64_t *>(selected);
    auto queue = reinterpret_cast<cudaStream_t>(stream);
    return dispatch(kind, input, output, [&](auto src, auto dst) {
        return cub::DeviceSelect::Flagged(temp, *bytes, src, mask, dst, result, count, queue);
    });
}
