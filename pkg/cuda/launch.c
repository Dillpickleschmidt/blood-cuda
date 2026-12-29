/** Pass packed arguments to cuLaunchKernel through a local extra list. */
#include <stddef.h>
#include <stdint.h>

typedef struct CUfunc_st *Kernel;
typedef struct CUstream_st *Stream;
typedef unsigned (*Launch)(Kernel, unsigned, unsigned, unsigned, unsigned,
                           unsigned, unsigned, unsigned, Stream, void **,
                           void **);

int blood_cuda_launch(uintptr_t fn, uintptr_t kernel, unsigned gx, unsigned gy,
                      unsigned gz, unsigned bx, unsigned by, unsigned bz,
                      unsigned shared, uintptr_t stream, const uint8_t *args,
                      size_t bytes) {
  void *extra[] = {bytes ? (void *)1 : NULL, (void *)args, (void *)2, &bytes,
                   NULL};
  return ((Launch)fn)((Kernel)kernel, gx, gy, gz, bx, by, bz, shared,
                      (Stream)stream, NULL, extra);
}
