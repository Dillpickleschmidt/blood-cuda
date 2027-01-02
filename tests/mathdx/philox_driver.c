/** Check cuRANDDx calls and cleanup of descriptors and generated code. */
#include <assert.h>
#include <stdlib.h>
#include <string.h>

typedef long long Handle;

enum {
  OP_SM = 2,
  TRAIT_GEN = 0,
  TRAIT_INIT = 1,
  TRAIT_DESTROY = 2,
  TRAIT_SIZE = 6,
  TRAIT_ALIGN = 7
};

static int live_desc = 0;
static int live_code = 0;
static const char compile_msg[] = "philox compilation failed";

static int stage_is(const char *name) {
  const char *v = getenv("PHILOX_MOCK_STAGE");
  return v != NULL && strcmp(v, name) == 0;
}

static int compile_fails(void) {
  return stage_is("compile") || stage_is("compile-and-destroy");
}

__attribute__((destructor)) static void verify_cleanup(void) {
  assert(live_desc == 0);
  assert(live_code == 0);
}

int mathdxGetVersionEx(int *major, int *minor, int *patch) {
  *major = 0;
  *minor = stage_is("version") ? 4 : 5;
  *patch = 0;
  return 0;
}

int curanddxCreateDescriptor(Handle *handle) {
  assert(live_desc == 0 && !stage_is("version"));
  *handle = 101;
  live_desc = 1;
  return 0;
}

int curanddxDestroyDescriptor(Handle handle) {
  assert(handle == 101 && live_desc == 1);
  live_desc = 0;
  return (stage_is("destroy-descriptor") || stage_is("compile-and-destroy"))
             ? 1
             : 0;
}

int curanddxSetOperatorInt64(Handle handle, int key, long long value) {
  assert(live_desc == 1 && handle == 101);
  if (key == OP_SM) {
    assert(value == 1200);
    if (stage_is("unsupported-sm"))
      return 1;
  }
  return 0;
}

int curanddxGetTraitInt64(Handle handle, int key, long long *value) {
  assert(live_desc == 1 && handle == 101);
  if (key == TRAIT_SIZE) {
    *value = stage_is("zero-size") ? 0 : 32;
    return 0;
  }
  if (key == TRAIT_ALIGN) {
    *value = stage_is("bad-align") ? 12 : 16;
    return 0;
  }
  return 1;
}

static const char *trait_symbol(int key) {
  if (key == TRAIT_INIT)
    return "curanddx_init_mock";
  if (key == TRAIT_GEN)
    return stage_is("duplicate-symbol") ? "curanddx_init_mock"
                                        : "curanddx_gen_mock";
  if (key == TRAIT_DESTROY)
    return "curanddx_destroy_mock";
  return NULL;
}

int curanddxGetTraitStrSize(Handle handle, int key, size_t *size) {
  const char *sym = trait_symbol(key);
  assert(live_desc == 1 && handle == 101 && sym != NULL);
  *size = strlen(sym) + 1;
  return 0;
}

int curanddxGetTraitStr(Handle handle, int key, size_t size, char *out) {
  const char *sym = trait_symbol(key);
  assert(live_desc == 1 && handle == 101 && sym != NULL &&
         size == strlen(sym) + 1);
  memcpy(out, sym, size);
  if (key == TRAIT_GEN && stage_is("bad-symbol"))
    out[size - 2] = ';';
  if (key == TRAIT_GEN && stage_is("unterminated"))
    out[size - 1] = 'x';
  return 0;
}

int commondxCreateCode(Handle *code) {
  assert(live_desc == 1 && live_code == 0);
  *code = 202;
  live_code = 1;
  return 0;
}

int commondxDestroyCode(Handle code) {
  assert(code == 202 && live_code == 1);
  live_code = 0;
  return (stage_is("destroy-code") || stage_is("compile-and-destroy")) ? 1 : 0;
}

int commondxSetCodeOptionInt64(Handle code, int key, long long value) {
  assert(live_code == 1 && code == 202 && key == 1 && value == 1200);
  return 0;
}

int curanddxFinalizeCode(Handle code, Handle desc) {
  assert(live_code == 1 && code == 202 && live_desc == 1 && desc == 101);
  return compile_fails() ? 3 : 0;
}

int commondxGetCodeLTOIRSize(Handle code, size_t *size) {
  assert(live_code == 1 && code == 202);
  *size = stage_is("empty-ir") ? 0 : 16;
  return 0;
}

int commondxGetCodeLTOIR(Handle code, size_t size, void *out) {
  assert(live_code == 1 && code == 202 && size == 16 && out != NULL);
  memset(out, 1, size);
  return 0;
}

int commondxGetLastErrorStrSize(size_t *size) {
  assert(live_desc == 1 && compile_fails());
  *size = sizeof(compile_msg);
  return 0;
}

int commondxGetLastErrorStr(int *status, size_t size, char *out) {
  assert(live_desc == 1 && size == sizeof(compile_msg));
  *status = 3;
  memcpy(out, compile_msg, size);
  return 0;
}

const char *commondxStatusToStr(int status) {
  assert(status == 1);
  return "invalid value";
}
