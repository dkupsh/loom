#include <errno.h>
#include <stddef.h>
#include <stdlib.h>

extern void *__libc_malloc(size_t);

static size_t refused_size;

__attribute__((constructor)) static void read_refused_size(void) {
  const char *value = getenv("LOOM_TEST_CALIBRATION_ALLOC_BYTES");
  if (value)
    refused_size = strtoull(value, NULL, 10);
}

void *malloc(size_t size) {
  if (refused_size && size == refused_size) {
    errno = ENOMEM;
    return NULL;
  }
  return __libc_malloc(size);
}
