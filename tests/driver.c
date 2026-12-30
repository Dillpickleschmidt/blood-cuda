/** CPU-only ABI double for the parity example. No CUDA headers required. */
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int active;
static float data[4];
static uint64_t params[7];
static int allocated;
static int launches;

int cuInit(unsigned flags) {
  assert(flags == 0);
  return 0;
}

int cuDeviceGet(int *device, int ordinal) {
  *device = ordinal;
  return 0;
}

int cuCtxCreate_v2(void **ctx, unsigned flags, int device) {
  assert(!active && flags == 0 && device == 0);
  active = 1;
  *ctx = &active;
  return 0;
}

int cuCtxGetCurrent(void **ctx) {
  *ctx = active ? &active : NULL;
  return 0;
}

int cuCtxDestroy_v2(void *ctx) {
  assert(ctx == &active && active);
  assert(!allocated || getenv("FAIL_SYNC"));
  active = 0;
  return 0;
}

__attribute__((destructor)) static void verify_cleanup(void) {
  assert(!active);
}

int cuMemAlloc_v2(uint64_t *ptr, size_t bytes) {
  assert(bytes == sizeof(data) && !allocated);
  allocated = 1;
  *ptr = (uintptr_t)data;
  return 0;
}

int cuMemFree_v2(uint64_t ptr) {
  assert(ptr == (uintptr_t)data && allocated);
  allocated = 0;
  return 0;
}

int cuMemcpyHtoD_v2(uint64_t dst, const void *src, size_t bytes) {
  assert(allocated);
  assert((dst == (uintptr_t)data && bytes == sizeof(data)) ||
         (dst == (uintptr_t)params && bytes == sizeof(params)));
  memcpy((void *)dst, src, bytes);
  return 0;
}

int cuMemcpyDtoH_v2(void *dst, uint64_t src, size_t bytes) {
  assert(allocated && src == (uintptr_t)data && bytes == sizeof(data));
  memcpy(dst, data, bytes);
  return 0;
}

int cuModuleLoadData(void **module, const char *code) {
  assert(strstr(code, ".entry double_values") && strstr(code, ".entry negate"));
  *module = params;
  return 0;
}

int cuModuleGetFunction(void **kernel, void *module, const char *name) {
  assert(module == params);
  *kernel = strcmp(name, "double_values") == 0 ? (void *)data : (void *)params;
  return 0;
}

int cuModuleGetGlobal_v2(uint64_t *ptr, size_t *bytes, void *module,
                         const char *name) {
  assert(module == params && strcmp(name, "params") == 0);
  *ptr = (uintptr_t)params;
  *bytes = sizeof(params);
  return 0;
}

static void double_values(void *kernel, void **extra) {
  assert(kernel == data);
  assert((uintptr_t)extra[0] == 1 && (uintptr_t)extra[2] == 2);
  assert(*(size_t *)extra[3] == 8);
  assert(*(uint64_t *)extra[1] == (uintptr_t)data);
  assert(!extra[4]);
  for (int i = 0; i < 4; ++i)
    data[i] *= 2;
}

static void negate(void *kernel, void **extra) {
  assert(kernel == params && !extra[0] && params[0] == (uintptr_t)data);
  for (int i = 0; i < 4; ++i)
    data[i] = -data[i];
}

int cuLaunchKernel(void *kernel, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned shared,
                   void *stream, void **args, void **extra) {
  assert(gx == 1 && gy == 1 && gz == 1);
  assert(bx == 4 && by == 1 && bz == 1);
  assert(!shared && !stream && !args);
  assert(allocated);
  if (launches++ == 0) {
    double_values(kernel, extra);
  } else {
    negate(kernel, extra);
  }
  return 0;
}

int cuCtxSynchronize(void) {
  assert(launches == 2);
  return getenv("FAIL_SYNC") ? 700 : 0;
}
