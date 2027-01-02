/** Supply version and error results without a CUDA installation. */
#include <stdint.h>

typedef struct {
  uint32_t version;
  uint32_t cudart_version;
} Properties;

int32_t nvcompGetProperties(Properties *props) {
  props->version = VERSION;
  props->cudart_version = 13040;
  return RESULT;
}

const char *nvcompGetStatusString(int32_t code) {
  return code == 11 ? "unsupported" : 0;
}
