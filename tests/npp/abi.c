/** Check the NPP declarations used by the Blood bindings against the installed
 * Toolkit. */
#include <npp.h>
#include <stddef.h>
#include <stdint.h>

#define CHECK_FIELD(field, off, type)                                          \
  _Static_assert(offsetof(NppStreamContext, field) == (off),                   \
                 #field " offset");                                            \
  _Static_assert(sizeof(((NppStreamContext *)0)->field) == sizeof(type),       \
                 #field " size")

_Static_assert(sizeof(NppStreamContext) == 48, "NppStreamContext size");
_Static_assert(_Alignof(NppStreamContext) == 8, "NppStreamContext alignment");
CHECK_FIELD(hStream, 0, uint64_t);
CHECK_FIELD(nCudaDeviceId, 8, int32_t);
CHECK_FIELD(nMultiProcessorCount, 12, int32_t);
CHECK_FIELD(nMaxThreadsPerMultiProcessor, 16, int32_t);
CHECK_FIELD(nMaxThreadsPerBlock, 20, int32_t);
CHECK_FIELD(nSharedMemPerBlock, 24, uint64_t);
CHECK_FIELD(nCudaDevAttrComputeCapabilityMajor, 32, int32_t);
CHECK_FIELD(nCudaDevAttrComputeCapabilityMinor, 36, int32_t);
CHECK_FIELD(nStreamFlags, 40, uint32_t);
CHECK_FIELD(nReserved0, 44, uint32_t);
#undef CHECK_FIELD
_Static_assert(NPP_VER_MAJOR == 13, "NPP major version");
_Static_assert(sizeof(NppLibraryVersion) == 12, "NppLibraryVersion size");
_Static_assert(sizeof(NppiSize) == 8 && sizeof(NppiRect) == 16,
               "NPP image geometry");
_Static_assert(NPPI_INTER_NN == 1 && NPPI_INTER_LINEAR == 2,
               "NPP resize modes");
_Static_assert(sizeof(NppCmpOp) == 4 && NPP_CMP_LESS == 0 &&
                   NPP_CMP_LESS_EQ == 1 && NPP_CMP_EQ == 2 &&
                   NPP_CMP_GREATER_EQ == 3 && NPP_CMP_GREATER == 4,
               "NPP comparison operators");
_Static_assert(sizeof(NppiNorm) == 4 && nppiNormInf == 0 && nppiNormL1 == 1,
               "NPP connectivity");
