/** Simulate libmathdx errors and check descriptor cleanup without CUDA. */
#include <assert.h>
#include <stdlib.h>
#include <string.h>

typedef long long Descriptor;
typedef enum { SM = 4 } Operator;
typedef enum {
  VALUE_TYPE,
  INPUT_TYPE,
  OUTPUT_TYPE,
  IMPLICIT_BATCH,
  ELEMENTS,
  STORAGE,
  STRIDE,
  BLOCK,
  SHARED_BYTES,
  FFTS,
  SYMBOL,
  INPUT_SIZE,
  OUTPUT_SIZE,
  INPUT_ELEMENTS,
  OUTPUT_ELEMENTS
} Trait;

static int live;
static const char message[] = "device compilation failed";

static int fails(const char *stage) {
  return strcmp(getenv("FAIL_MATHDX"), stage) == 0;
}

static int compilation_fails(void) {
  return fails("compile") || fails("compile-and-destroy");
}

int mathdxGetVersionEx(int *major, int *minor, int *patch) {
  *major = 0;
  *minor = fails("version") ? 4 : 5;
  *patch = 0;
  return 0;
}

int cufftdxCreateDescriptor(Descriptor *handle) {
  assert(!live && !fails("version"));
  *handle = 42;
  live = 1;
  return 0;
}

int cufftdxDestroyDescriptor(Descriptor handle) {
  assert(handle == 42 && live);
  live = 0;
  return fails("destroy") || fails("compile-and-destroy");
}

__attribute__((destructor)) static void check_cleanup(void) { assert(!live); }

int cufftdxSetOperatorInt64(Descriptor handle, Operator key, long long value) {
  assert(live && handle == 42);
  if (key == SM)
    assert(value == 1200);
  return 0;
}

int cufftdxIsSupported(Descriptor handle, int *supported) {
  assert(live && handle == 42);
  *supported = 1;
  return 0;
}

int cufftdxGetTraitCommondxDataType(Descriptor handle, Trait key, int *value) {
  assert(live && handle == 42 && key <= OUTPUT_TYPE);
  *value = 13;
  return 0;
}

int cufftdxGetTraitInt64(Descriptor handle, Trait key, long long *value) {
  static const long long traits[] = {
      [IMPLICIT_BATCH] = 1,  [ELEMENTS] = 8,        [STORAGE] = 8,
      [STRIDE] = 128,        [SHARED_BYTES] = 8192, [FFTS] = 1,
      [INPUT_SIZE] = 1024,   [OUTPUT_SIZE] = 1024,  [INPUT_ELEMENTS] = 8,
      [OUTPUT_ELEMENTS] = 8,
  };
  assert(live && handle == 42 && key >= IMPLICIT_BATCH &&
         key <= OUTPUT_ELEMENTS && traits[key]);
  *value = key == STRIDE && fails("stride") ? 127 : traits[key];
  return 0;
}

int cufftdxGetTraitInt64s(Descriptor handle, Trait key, size_t count,
                          long long *out) {
  assert(live && handle == 42 && key == BLOCK && count == 3);
  out[0] = 128;
  out[1] = 1;
  out[2] = 1;
  return 0;
}

static const char symbol[] = "cufftdx_execute_1234";

int cufftdxGetTraitStrSize(Descriptor handle, Trait key, size_t *size) {
  assert(live && handle == 42 && key == SYMBOL);
  *size = sizeof(symbol);
  return 0;
}

int cufftdxGetTraitStr(Descriptor handle, Trait key, size_t size, char *out) {
  assert(live && handle == 42 && key == SYMBOL && size == sizeof(symbol));
  memcpy(out, symbol, size);
  if (fails("symbol"))
    out[size - 2] = ';';
  if (fails("unterminated"))
    out[size - 1] = 'x';
  return 0;
}

int cufftdxGetLTOIRSize(Descriptor handle, size_t *size) {
  assert(live && handle == 42);
  *size = fails("empty") ? 0 : 16;
  return 0;
}

int cufftdxGetLTOIR(Descriptor handle, size_t size, void *out) {
  assert(live && handle == 42 && size == 16 && out);
  memset(out, 1, size);
  return compilation_fails() ? 3 : 0;
}

int commondxGetLastErrorStrSize(size_t *size) {
  assert(live && compilation_fails());
  *size = sizeof(message);
  return 0;
}

int commondxGetLastErrorStr(int *status, size_t size, char *out) {
  assert(live && size == sizeof(message));
  *status = 3;
  memcpy(out, message, size);
  return 0;
}

const char *commondxStatusToStr(int status) {
  assert(status == 1);
  return "invalid value";
}
