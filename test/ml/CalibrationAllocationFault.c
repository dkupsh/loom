#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stddef.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <unistd.h>

extern void *__libc_malloc(size_t);

static _Atomic size_t refused_allocation;
static _Atomic ino_t refused_inode;
static dev_t refused_device;

void loom_test_refuse_allocation(size_t size) {
  atomic_store(&refused_allocation, size);
}

int loom_test_refuse_artifact_read(const char *path) {
  struct stat status;
  if (stat(path, &status) != 0)
    return -1;
  refused_device = status.st_dev;
  atomic_store(&refused_inode, status.st_ino);
  return 0;
}

void *malloc(size_t size) {
  size_t expected = size;
  if (size &&
      atomic_compare_exchange_strong(&refused_allocation, &expected, 0)) {
    errno = ENOMEM;
    return NULL;
  }
  return __libc_malloc(size);
}

ssize_t pread(int fd, void *buffer, size_t count, off_t offset) {
  ino_t inode = atomic_load(&refused_inode);
  struct stat status;
  if (inode && fstat(fd, &status) == 0 && status.st_dev == refused_device &&
      status.st_ino == inode &&
      atomic_compare_exchange_strong(&refused_inode, &inode, 0)) {
    errno = ENOMEM;
    return -1;
  }
  ssize_t (*read_at)(int, void *, size_t, off_t) = dlsym(RTLD_NEXT, "pread");
  return read_at(fd, buffer, count, offset);
}
