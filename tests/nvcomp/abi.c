/** Check the raw LZ4 options and status codes against nvCOMP 6.1. */
#include <nvcomp.h>
#include <stddef.h>
#include <string.h>

_Static_assert(NVCOMP_VER_MAJOR == 6 && NVCOMP_VER_MINOR == 1, "nvCOMP 6.1");
_Static_assert(sizeof(size_t) == 8 && sizeof(void *) == 8, "64-bit host");
_Static_assert(sizeof(nvcompProperties_t) == 8 &&
                   offsetof(nvcompProperties_t, cudart_version) == 4,
               "library versions");
_Static_assert(sizeof(nvcompAlignmentRequirements_t) == 24 &&
                   offsetof(nvcompAlignmentRequirements_t, output) == 8 &&
                   offsetof(nvcompAlignmentRequirements_t, temp) == 16,
               "alignment query");

_Static_assert(sizeof(nvcompBatchedLZ4CompressOpts_t) == 64 &&
                   offsetof(nvcompBatchedLZ4CompressOpts_t, reserved) == 8,
               "compression options");
_Static_assert(sizeof(nvcompBatchedLZ4DecompressOpts_t) == 64 &&
                   offsetof(nvcompBatchedLZ4DecompressOpts_t, backend) == 0 &&
                   offsetof(nvcompBatchedLZ4DecompressOpts_t, reserved) == 16,
               "decompression options");
_Static_assert(NVCOMP_TYPE_CHAR == 0 && NVCOMP_BITSHUFFLE_NONE == 0 &&
                   NVCOMP_DECOMPRESS_BACKEND_CUDA == 2,
               "raw bytes on CUDA");

_Static_assert(sizeof(nvcompStatus_t) == 4 && nvcompSuccess == 0 &&
                   nvcompErrorCannotDecompress == 12 &&
                   nvcompErrorOutputBufferTooSmall == 15 &&
                   nvcompErrorAlignment == 17 &&
                   nvcompErrorChunkSizeTooLarge == 18 &&
                   nvcompErrorCannotCompress == 19,
               "chunk status codes");

int main(void) {
  const nvcompBatchedLZ4CompressOpts_t encode = {0};
  const nvcompBatchedLZ4DecompressOpts_t decode = {
      .backend = NVCOMP_DECOMPRESS_BACKEND_CUDA};
  nvcompBatchedLZ4DecompressOpts_t expected =
      nvcompBatchedLZ4DecompressDefaultOpts;
  expected.backend = NVCOMP_DECOMPRESS_BACKEND_CUDA;
  return nvcompLZ4CompressionMaxAllowedChunkSize != 16777216 ||
         memcmp(&encode, &nvcompBatchedLZ4CompressDefaultOpts, sizeof encode) !=
             0 ||
         memcmp(&decode, &expected, sizeof decode) != 0;
}
