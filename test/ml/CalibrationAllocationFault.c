#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <sys/stat.h>
#include <unistd.h>

extern void *__libc_malloc(size_t);

static _Atomic size_t refused_allocation;
static _Atomic int refused_io;
static ino_t refused_inode;
static dev_t refused_device;
static bool refuse_open;

void loom_test_refuse_allocation(size_t size) {
  atomic_store(&refused_allocation, size);
}

int loom_test_refuse_artifact_io(const char *path, int error, bool opening) {
  struct stat status;
  if (stat(path, &status) != 0)
    return -1;
  refused_inode = status.st_ino;
  refused_device = status.st_dev;
  refuse_open = opening;
  atomic_store(&refused_io, error);
  return 0;
}

static bool refuse_io(const struct stat *status, int error) {
  if (status->st_dev != refused_device || status->st_ino != refused_inode ||
      !atomic_compare_exchange_strong(&refused_io, &error, 0))
    return false;
  errno = error;
  return true;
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
  int error = atomic_load(&refused_io);
  struct stat status;
  if (error && !refuse_open && fstat(fd, &status) == 0 &&
      refuse_io(&status, error))
    return -1;
  ssize_t (*read_at)(int, void *, size_t, off_t) = dlsym(RTLD_NEXT, "pread");
  return read_at(fd, buffer, count, offset);
}

int openat(int directory, const char *path, int flags, ...) {
  int error = atomic_load(&refused_io);
  struct stat status;
  if (error && refuse_open && (flags & O_PATH) &&
      fstatat(directory, path, &status, AT_SYMLINK_NOFOLLOW) == 0 &&
      refuse_io(&status, error))
    return -1;

  int (*open_at)(int, const char *, int, ...) = dlsym(RTLD_NEXT, "openat");
  if ((flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE) {
    va_list extra;
    va_start(extra, flags);
    mode_t mode = va_arg(extra, mode_t);
    va_end(extra);
    return open_at(directory, path, flags, mode);
  }
  return open_at(directory, path, flags);
}
