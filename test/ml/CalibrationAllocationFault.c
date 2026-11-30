#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

extern void *__libc_malloc(size_t);

static _Atomic size_t refused_allocation;
static _Atomic int refused_io;
static ino_t refused_inode;
static dev_t refused_device;
static bool refuse_open;
static char refused_name[NAME_MAX + 1];

enum { PrematureEOF = -1 };

void loom_test_refuse_allocation(size_t size) {
  atomic_store(&refused_allocation, size);
}

int loom_test_refuse_artifact_io(const char *path, int error, bool opening) {
  struct stat status;
  if (opening) {
    const char *name = strrchr(path, '/');
    if (!name || name == path || strlen(name + 1) >= sizeof(refused_name))
      return -1;
    size_t length = name - path;
    char directory[length + 1];
    memcpy(directory, path, length);
    directory[length] = '\0';
    if (stat(directory, &status) != 0)
      return -1;
    strcpy(refused_name, name + 1);
  } else if (stat(path, &status) != 0) {
    return -1;
  }
  refused_inode = status.st_ino;
  refused_device = status.st_dev;
  refuse_open = opening;
  atomic_store(&refused_io, error);
  return 0;
}

int loom_test_end_artifact_read(const char *path) {
  return loom_test_refuse_artifact_io(path, PrematureEOF, false);
}

static bool refuse_io(const struct stat *status, int error) {
  return status->st_dev == refused_device && status->st_ino == refused_inode &&
         atomic_compare_exchange_strong(&refused_io, &error, 0);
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
      refuse_io(&status, error)) {
    if (error == PrematureEOF)
      return 0;
    errno = error;
    return -1;
  }
  ssize_t (*read_at)(int, void *, size_t, off_t) = dlsym(RTLD_NEXT, "pread");
  return read_at(fd, buffer, count, offset);
}

int openat(int directory, const char *path, int flags, ...) {
  int error = atomic_load(&refused_io);
  struct stat status;
  if (error && refuse_open && (flags & O_PATH) &&
      strcmp(path, refused_name) == 0 && fstat(directory, &status) == 0 &&
      refuse_io(&status, error)) {
    errno = error;
    return -1;
  }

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
