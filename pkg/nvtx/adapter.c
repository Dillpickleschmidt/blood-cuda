/** Expose the inline NVTX3 annotations to Blood. */
#include <nvtx3/nvToolsExt.h>

void blood_nvtx_mark(const char *label) { nvtxMarkA(label); }

void blood_nvtx_range_push(const char *label) { (void)nvtxRangePushA(label); }

void blood_nvtx_range_pop(void) { (void)nvtxRangePop(); }
