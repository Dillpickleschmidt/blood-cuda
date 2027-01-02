/** Check NVML calls, result layouts, and session cleanup without a GPU. */
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int nvmlReturn_t;
typedef void *nvmlDevice_t;

typedef struct {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
} NvmlMemoryV1;

typedef struct {
  unsigned int version;
  unsigned long long total;
  unsigned long long reserved;
  unsigned long long free;
  unsigned long long used;
} NvmlMemoryV2;

typedef struct {
  unsigned int version;
  int sensorType;
  int temperature;
} NvmlTemperature;

typedef struct {
  unsigned int gpu;
  unsigned int memory;
} NvmlUtilization;

_Static_assert(sizeof(NvmlMemoryV1) == 24, "nvmlMemory_t size");
_Static_assert(offsetof(NvmlMemoryV1, free) == 8, "nvmlMemory_t free");
_Static_assert(offsetof(NvmlMemoryV1, used) == 16, "nvmlMemory_t used");
_Static_assert(sizeof(NvmlMemoryV2) == 40, "nvmlMemory_v2_t size");
_Static_assert(offsetof(NvmlMemoryV2, total) == 8, "nvmlMemory_v2_t total");
_Static_assert(offsetof(NvmlMemoryV2, reserved) == 16,
               "nvmlMemory_v2_t reserved");
_Static_assert(offsetof(NvmlMemoryV2, free) == 24, "nvmlMemory_v2_t free");
_Static_assert(offsetof(NvmlMemoryV2, used) == 32, "nvmlMemory_v2_t used");
_Static_assert(sizeof(NvmlTemperature) == 12, "nvmlTemperature_t size");
_Static_assert(offsetof(NvmlTemperature, sensorType) == 4,
               "nvmlTemperature_t sensorType");
_Static_assert(offsetof(NvmlTemperature, temperature) == 8,
               "nvmlTemperature_t temperature");
_Static_assert(sizeof(NvmlUtilization) == 8, "nvmlUtilization_t size");
_Static_assert(offsetof(NvmlUtilization, memory) == 4,
               "nvmlUtilization_t memory");

enum {
  NVML_SUCCESS = 0,
  NVML_ERROR_INVALID_ARGUMENT = 2,
  NVML_ERROR_NOT_SUPPORTED = 3,
  NVML_ERROR_NO_PERMISSION = 4,
  NVML_ERROR_NOT_FOUND = 6,
  NVML_ERROR_DRIVER_NOT_LOADED = 9,
  NVML_ERROR_GPU_IS_LOST = 15,
  NVML_ERROR_LIB_RM_VERSION_MISMATCH = 18,
  NVML_ERROR_ARGUMENT_VERSION_MISMATCH = 25,
  NVML_ERROR_GPU_NOT_FOUND = 28,
  NVML_ERROR_UNKNOWN = 999
};

static nvmlDevice_t const DEV0 = (nvmlDevice_t)(uintptr_t)0x1001U;
static nvmlDevice_t const DEV1 = (nvmlDevice_t)(uintptr_t)0x1002U;
static const char UUID0[] = "GPU-11111111-2222-3333-4444-555555555555";
static const char UUID1[] = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
static const char NAME0[] = "Fake RTX Alpha";
static const char NAME1[] = "Fake RTX Beta";

static int live = 0;

static int mode_is(const char *expected) {
  const char *mode = getenv("NVML_TEST_MODE");
  return mode != NULL && strcmp(mode, expected) == 0;
}

__attribute__((destructor)) static void verify_shutdown_balanced(void) {
  assert(live == 0);
}

static void write_cstr(char *dst, unsigned int len, const char *src) {
  size_t n = strlen(src) + 1;
  assert(dst != NULL && len >= n);
  memcpy(dst, src, n);
}

nvmlReturn_t nvmlInit_v2(void) {
  assert(live == 0);
  assert(!mode_is("missing-shutdown"));
  if (mode_is("no-gpu"))
    return NVML_ERROR_DRIVER_NOT_LOADED;
  if (mode_is("gpu-not-found"))
    return NVML_ERROR_GPU_NOT_FOUND;
  if (mode_is("init-version-mismatch"))
    return NVML_ERROR_LIB_RM_VERSION_MISMATCH;
  if (mode_is("init-unknown"))
    return NVML_ERROR_UNKNOWN;
  live = 1;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlShutdown(void) {
  assert(live == 1);
  live = 0;
  if (mode_is("shutdown-fail") || mode_is("body-and-shutdown-fail"))
    return NVML_ERROR_UNKNOWN;
  return NVML_SUCCESS;
}

const char *nvmlErrorString(nvmlReturn_t result) {
  return result == NVML_ERROR_UNKNOWN ? "Unknown Error" : "NVML Failure";
}

nvmlReturn_t nvmlSystemGetNVMLVersion(char *version, unsigned int length) {
  assert(live == 1 && length >= 80U);
  if (mode_is("bad-unterminated")) {
    memset(version, '9', length);
    return NVML_SUCCESS;
  }
  write_cstr(version, length, "13.620.85.02");
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetDriverVersion(char *version, unsigned int length) {
  assert(live == 1 && length >= 80U);
  write_cstr(version, length, "620.85.02");
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *deviceCount) {
  assert(live == 1 && deviceCount != NULL);
  if (mode_is("zero-devices")) {
    *deviceCount = 0;
    return NVML_SUCCESS;
  }
  *deviceCount = 2;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index,
                                           nvmlDevice_t *device) {
  assert(live == 1 && device != NULL);
  if (mode_is("bad-null-handle")) {
    *device = NULL;
    return NVML_SUCCESS;
  }
  if (mode_is("no-permission") && index == 1U)
    return NVML_ERROR_NO_PERMISSION;
  assert(index < 2);
  *device = index == 0 ? DEV0 : DEV1;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByUUID(const char *uuid, nvmlDevice_t *device) {
  assert(live == 1 && uuid != NULL && device != NULL);
  if (mode_is("zero-devices"))
    return NVML_ERROR_NOT_FOUND;
  if (mode_is("bad-null-handle")) {
    *device = NULL;
    return NVML_SUCCESS;
  }
  if (strcmp(uuid, UUID0) == 0) {
    *device = DEV0;
    return NVML_SUCCESS;
  }
  if (strcmp(uuid, UUID1) == 0) {
    *device = DEV1;
    return NVML_SUCCESS;
  }
  return NVML_ERROR_NOT_FOUND;
}

typedef struct {
  unsigned version, type;
  union {
    unsigned char bytes[16];
    char str[41];
  } value;
} BinaryUuid;

nvmlReturn_t nvmlDeviceGetHandleByUUIDV(const BinaryUuid *uuid,
                                        nvmlDevice_t *device) {
  const unsigned char bytes[16] = {0xaa, 0xaa, 0xaa, 0xaa, 0xbb, 0xbb,
                                   0xcc, 0xcc, 0xdd, 0xdd, 0xee, 0xee,
                                   0xee, 0xee, 0xee, 0xee};
  assert(live && uuid->version == ((1U << 24) | sizeof(*uuid)) &&
         uuid->type == 2);
  if (memcmp(uuid->value.bytes, bytes, sizeof(bytes)) != 0)
    return NVML_ERROR_NOT_FOUND;
  *device = DEV1;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid,
                               unsigned int length) {
  assert(live && (device == DEV0 || device == DEV1));
  write_cstr(uuid, length, device == DEV0 ? UUID0 : UUID1);
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char *name,
                               unsigned int length) {
  assert(live && (device == DEV0 || device == DEV1));
  write_cstr(name, length, device == DEV0 ? NAME0 : NAME1);
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t device, unsigned int *power) {
  assert(live && (device == DEV0 || device == DEV1));
  if (mode_is("unsupported-power"))
    return NVML_ERROR_NOT_SUPPORTED;
  if (mode_is("gpu-lost"))
    return NVML_ERROR_GPU_IS_LOST;
  *power = device == DEV0 ? 24500U : 152000U;
  return NVML_SUCCESS;
}

#ifndef OMIT_MEM_V2
nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device,
                                        NvmlMemoryV2 *memory) {
  assert(live && device == DEV0);
  assert(memory->version == ((2U << 24) | sizeof(*memory)));
  if (mode_is("unsupported-memory"))
    return NVML_ERROR_NOT_SUPPORTED;
  if (mode_is("version-mismatch-metrics"))
    return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  memory->total = 17179869184ULL;
  memory->reserved = 419430400ULL;
  memory->free = 16000000000ULL;
  memory->used = 760438784ULL;
  return NVML_SUCCESS;
}
#endif

#ifndef OMIT_MEM_V1
nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device,
                                     NvmlMemoryV1 *memory) {
  assert(live && device == DEV0);
  *memory = (NvmlMemoryV1){17179869184ULL, 16000000000ULL, 1179869184ULL};
  return NVML_SUCCESS;
}
#endif

#ifndef OMIT_TEMP_V
nvmlReturn_t nvmlDeviceGetTemperatureV(nvmlDevice_t device,
                                       NvmlTemperature *temperature) {
  assert(live && (device == DEV0 || device == DEV1));
  assert(temperature->version == ((1U << 24) | sizeof(*temperature)));
  assert(temperature->sensorType == 0);
  if (mode_is("unsupported-temperature"))
    return NVML_ERROR_NOT_SUPPORTED;
  if (mode_is("version-mismatch-metrics"))
    return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  temperature->temperature = device == DEV0 ? 41 : 63;
  return NVML_SUCCESS;
}
#endif

#ifndef OMIT_TEMP_V1
nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, int sensorType,
                                      unsigned int *temp) {
  assert(live && device == DEV0 && sensorType == 0);
  *temp = 39U;
  return NVML_SUCCESS;
}
#endif

nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device,
                                           NvmlUtilization *utilization) {
  assert(live && (device == DEV0 || device == DEV1));
  if (mode_is("unsupported-utilization"))
    return NVML_ERROR_NOT_SUPPORTED;
  utilization->gpu = device == DEV0 ? 12U : 87U;
  utilization->memory = device == DEV0 ? 4U : 52U;
  if (mode_is("bad-utilization"))
    utilization->gpu = 101U;
  if (mode_is("unavailable-utilization"))
    utilization->gpu = UINT32_MAX;
  return NVML_SUCCESS;
}
