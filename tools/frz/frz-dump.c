// frz-dump <pid> <image> [command]
//
// Freezes a running single-threaded process into <image> without ending
// it: stops it with ptrace at a point where it is executing its own code,
// writes its registers, memory and open-file table, runs [command] (for
// copying the files the process writes, which must be captured in the same
// instant) and lets the process go on. frz-thaw <image> continues from that
// instant in a new process. See README.md.
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

#include "frz.h"

static pid_t pid;
static int attached;

static void die(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fprintf(stderr, "frz-dump: ");
  vfprintf(stderr, fmt, ap);
  fprintf(stderr, "\n");
  va_end(ap);
  // the process is left running, as if nothing had happened
  if (attached) ptrace(PTRACE_DETACH, pid, 0, 0);
  exit(1);
}

static double now(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec * 1e-6;
}

static FILE* proc_open(const char* name) {
  char path[64];
  snprintf(path, sizeof(path), "/proc/%d/%s", pid, name);
  FILE* f = fopen(path, "r");
  if (!f) die("cannot open %s: %s", path, strerror(errno));
  return f;
}

// Stops the process and returns once it is stopped in user code.
static void stop(void) {
  int status;
  if (ptrace(PTRACE_INTERRUPT, pid, 0, 0) != 0) {
    die("PTRACE_INTERRUPT: %s", strerror(errno));
  }
  for (;;) {
    if (waitpid(pid, &status, 0) != pid) die("waitpid: %s", strerror(errno));
    if (!WIFSTOPPED(status)) die("the process ended");
    if (status >> 16 == PTRACE_EVENT_STOP) return;
    // a signal on its way to the process: deliver it and keep waiting
    ptrace(PTRACE_CONT, pid, 0, WSTOPSIG(status));
  }
}

// A vdso reads kernel pages that the thawed process will not have, so its
// time functions are replaced by the plain system calls.
static void patch_vdso(unsigned char* image, size_t size) {
  static const struct { const char* name; unsigned nr; } calls[] = {
    {"clock_gettime", 228}, {"gettimeofday", 96}, {"time", 201},
    {"clock_getres", 229}, {"getcpu", 309},
  };
  Elf64_Ehdr* eh = (Elf64_Ehdr*)image;
  if (size < sizeof(*eh) || memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0) {
    die("the vdso is not an ELF image");
  }
  Elf64_Phdr* ph = (Elf64_Phdr*)(image + eh->e_phoff);
  Elf64_Dyn* dyn = NULL;
  for (int i = 0; i < eh->e_phnum; ++i) {
    if (ph[i].p_type == PT_DYNAMIC) dyn = (Elf64_Dyn*)(image + ph[i].p_offset);
  }
  if (!dyn) die("the vdso has no dynamic section");
  size_t symtab = 0, strtab = 0, hash = 0, count = 0;
  for (; dyn->d_tag != DT_NULL; ++dyn) {
    if (dyn->d_tag == DT_SYMTAB) symtab = dyn->d_un.d_ptr;
    if (dyn->d_tag == DT_STRTAB) strtab = dyn->d_un.d_ptr;
    if (dyn->d_tag == DT_HASH) hash = dyn->d_un.d_ptr;
  }
  if (!symtab || !strtab || symtab >= size || strtab >= size) {
    die("the vdso has no symbol table");
  }
  if (hash && hash + 8 <= size) {
    count = ((Elf64_Word*)(image + hash))[1];
  } else if (strtab > symtab) {
    count = (strtab - symtab) / sizeof(Elf64_Sym);
  }
  Elf64_Sym* sym = (Elf64_Sym*)(image + symtab);
  int patched = 0, clock_found = 0;
  for (size_t i = 0; i < count; ++i) {
    if ((unsigned char*)(sym + i + 1) > image + size) break;
    if (ELF64_ST_TYPE(sym[i].st_info) != STT_FUNC || sym[i].st_value == 0 ||
        sym[i].st_value + 8 > size || strtab + sym[i].st_name >= size) {
      continue;
    }
    const char* name = (const char*)image + strtab + sym[i].st_name;
    if (strncmp(name, "__vdso_", 7) == 0) name += 7;
    for (size_t c = 0; c < sizeof(calls) / sizeof(calls[0]); ++c) {
      if (strcmp(name, calls[c].name) != 0) continue;
      unsigned char* p = image + sym[i].st_value;
      p[0] = 0xb8;  // mov $nr, %eax
      memcpy(p + 1, &calls[c].nr, 4);
      p[5] = 0x0f; p[6] = 0x05;  // syscall
      p[7] = 0xc3;  // ret
      ++patched;
      if (c == 0) clock_found = 1;
    }
  }
  if (!clock_found) die("clock_gettime not found in the vdso");
  fprintf(stderr, "frz-dump: vdso: %d entry points now make system calls\n",
      patched);
}

static int is_zero(const unsigned char* p) {
  return p[0] == 0 && memcmp(p, p + 1, 4095) == 0;
}

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) {
    fprintf(stderr, "usage: frz-dump <pid> <image> [command]\n");
    return 2;
  }
  pid = atoi(argv[1]);
  const char* image_path = argv[2];
  double t0 = now();

  struct FrzHeader hdr;
  memset(&hdr, 0, sizeof(hdr));
  hdr.magic = FRZ_MAGIC;
  static struct FrzRegion regions[FRZ_MAX_REGIONS];
  static struct FrzFd fds[FRZ_MAX_FDS];
  static unsigned char xstate[FRZ_XSTATE];
  char line[1024];

  if (ptrace(PTRACE_SEIZE, pid, 0, 0) != 0) {
    die("cannot attach to %d: %s", pid, strerror(errno));
  }
  attached = 1;

  struct user_regs_struct regs;
  unsigned long long vdso_start = 0, vdso_end = 0;
  for (int attempt = 0;; ++attempt) {
    stop();
    if (ptrace(PTRACE_GETREGS, pid, 0, &regs) != 0) {
      die("PTRACE_GETREGS: %s", strerror(errno));
    }
    FILE* maps = proc_open("maps");
    while (fgets(line, sizeof(line), maps)) {
      unsigned long long s, e;
      if (strstr(line, "[vdso]") && sscanf(line, "%llx-%llx", &s, &e) == 2 &&
          s < FRZ_THAW_BASE) {
        vdso_start = s;
        vdso_end = e;
      }
    }
    fclose(maps);
    // In a system call the registers are not the whole story (the kernel
    // may be about to restart the call), and in the vdso the code about to
    // run is the code that gets replaced. Both are rare and brief.
    int in_syscall = (long long)regs.orig_rax != -1;
    int in_vdso = regs.rip >= vdso_start && regs.rip < vdso_end;
    if (!in_syscall && !in_vdso && regs.rip < 0x7ffffffff000ULL) break;
    if (attempt >= 1000) die("never caught the process in its own code");
    ptrace(PTRACE_CONT, pid, 0, 0);
    usleep(3000 + attempt % 7 * 1000);
  }
  memcpy(hdr.regs, &regs, sizeof(hdr.regs));
  _Static_assert(sizeof(regs) == sizeof(hdr.regs), "user_regs_struct");

  struct iovec iov = {xstate, sizeof(xstate)};
  if (ptrace(PTRACE_GETREGSET, pid, NT_X86_XSTATE, &iov) != 0) {
    die("PTRACE_GETREGSET: %s", strerror(errno));
  }
  if (iov.iov_len >= sizeof(xstate)) die("the xstate is too large");
  hdr.xstate_size = iov.iov_len;

  // /proc/<pid>/status, comm, stat
  FILE* f = proc_open("status");
  while (fgets(line, sizeof(line), f)) {
    unsigned long long v;
    if (sscanf(line, "Threads: %llu", &v) == 1 && v != 1) {
      die("the process has %llu threads", v);
    }
    if (sscanf(line, "SigBlk: %llx", &v) == 1) hdr.sigblk = v;
    if (sscanf(line, "SigCgt: %llx", &v) == 1 && v != 0) {
      die("the process has signal handlers (%llx)", v);
    }
  }
  fclose(f);
  f = proc_open("comm");
  if (fgets(line, sizeof(line), f)) {
    line[strcspn(line, "\n")] = 0;
    strncpy(hdr.comm, line, sizeof(hdr.comm) - 1);
  }
  fclose(f);
  f = proc_open("stat");
  if (!fgets(line, sizeof(line), f)) die("cannot read stat");
  fclose(f);
  unsigned long long stat[64];
  int nstat = 0;
  char* p = strrchr(line, ')');
  if (!p) die("cannot parse stat");
  p += 2;  // the state letter is field 3
  ++p;
  for (char* tok = strtok(p, " "); tok && nstat < 64; tok = strtok(NULL, " ")) {
    stat[nstat++] = strtoull(tok, NULL, 10);
  }
  if (nstat < 48) die("stat has only %d fields", nstat);
#define FIELD(n) stat[(n) - 4]
  unsigned long long start_brk = FIELD(47), brk = start_brk;
  hdr.mm[0] = FIELD(26);   // start_code
  hdr.mm[1] = FIELD(27);   // end_code
  hdr.mm[2] = FIELD(45);   // start_data
  hdr.mm[3] = FIELD(46);   // end_data
  hdr.mm[4] = start_brk;
  hdr.mm[6] = FIELD(28);   // start_stack
  hdr.mm[7] = FIELD(48);   // arg_start
  hdr.mm[8] = FIELD(49);   // arg_end
  hdr.mm[9] = FIELD(50);   // env_start
  hdr.mm[10] = FIELD(51);  // env_end

  // the mappings
  size_t n = 0;
  f = proc_open("maps");
  while (fgets(line, sizeof(line), f)) {
    unsigned long long s, e, off;
    char perms[8];
    int path_at = 0;
    if (sscanf(line, "%llx-%llx %7s %llx %*s %*s %n", &s, &e, perms, &off,
        &path_at) < 4) {
      die("cannot parse maps line: %s", line);
    }
    char* path = line + path_at;
    path[strcspn(path, "\n")] = 0;
    if (s >= 0x7ffffffff000ULL) continue;  // vsyscall
    if (s >= FRZ_THAW_BASE && e <= FRZ_THAW_BASE + FRZ_THAW_SPAN) continue;
    if (strncmp(path, "[vvar", 5) == 0) continue;
    if (strcmp(path, "[heap]") == 0 && e > brk) brk = e;
    if (n == FRZ_MAX_REGIONS) die("too many mappings");
    struct FrzRegion* r = &regions[n++];
    r->start = s;
    r->end = e;
    r->prot = (perms[0] == 'r' ? 1 : 0) | (perms[1] == 'w' ? 2 : 0) |
        (perms[2] == 'x' ? 4 : 0);
    if (perms[3] == 's') {
      if (path[0] != '/' || strstr(path, " (deleted)") ||
          strlen(path) >= FRZ_PATH) {
        die("cannot thaw the shared mapping of %s", path);
      }
      r->flags = FRZ_SHARED;
      r->offset = off;
      strcpy(r->path, path);
    } else {
      r->flags = FRZ_CONTENT;
      if (strcmp(path, "[stack]") == 0 || (regs.rsp >= s && regs.rsp < e)) {
        r->flags |= FRZ_STACK;
      }
      if (strcmp(path, "[vdso]") == 0) strcpy(r->path, "[vdso]");
    }
  }
  fclose(f);
  hdr.mm[5] = brk;
  hdr.nregions = n;

  // MADV_HUGEPAGE
  f = proc_open("smaps");
  unsigned long long current = 0;
  while (fgets(line, sizeof(line), f)) {
    unsigned long long s, e;
    if (isxdigit((unsigned char)line[0]) && !isupper((unsigned char)line[0]) &&
        sscanf(line, "%llx-%llx ", &s, &e) == 2) {
      current = s;
    } else if (strncmp(line, "VmFlags:", 8) == 0 && strstr(line, " hg")) {
      for (size_t i = 0; i < n; ++i) {
        if (regions[i].start == current && (regions[i].flags & FRZ_CONTENT)) {
          regions[i].flags |= FRZ_HUGE;
        }
      }
    }
  }
  fclose(f);

  // the open files
  char path[64];
  snprintf(path, sizeof(path), "/proc/%d/fd", pid);
  DIR* dir = opendir(path);
  if (!dir) die("cannot open %s", path);
  size_t nfds = 0;
  for (struct dirent* de; (de = readdir(dir)) != NULL;) {
    if (!isdigit((unsigned char)de->d_name[0])) continue;
    if (nfds == FRZ_MAX_FDS) die("too many open files");
    struct FrzFd* d = &fds[nfds++];
    d->fd = atoi(de->d_name);
    char link[80];
    snprintf(link, sizeof(link), "/proc/%d/fd/%d", pid, d->fd);
    ssize_t len = readlink(link, d->path, FRZ_PATH - 1);
    if (len < 0) die("readlink %s: %s", link, strerror(errno));
    d->path[len] = 0;
    snprintf(link, sizeof(link), "fdinfo/%d", d->fd);
    FILE* info = proc_open(link);
    while (fgets(line, sizeof(line), info)) {
      unsigned long long v;
      unsigned flags;
      if (sscanf(line, "pos: %llu", &v) == 1) d->pos = v;
      if (sscanf(line, "flags: %o", &flags) == 1) d->flags = flags;
    }
    fclose(info);
    if (d->path[0] != '/' || strstr(d->path, " (deleted)") ||
        strncmp(d->path, "/memfd:", 7) == 0) {
      fprintf(stderr, "frz-dump: fd %d (%s) will be /dev/null\n", d->fd,
          d->path);
      strcpy(d->path, "/dev/null");
      d->flags = O_RDWR;
      d->pos = 0;
    }
  }
  closedir(dir);
  hdr.nfds = nfds;

  // the memory
  int out = open(image_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (out < 0) die("cannot write %s: %s", image_path, strerror(errno));
  snprintf(path, sizeof(path), "/proc/%d/mem", pid);
  int mem = open(path, O_RDONLY);
  if (mem < 0) die("cannot open %s: %s", path, strerror(errno));
  const size_t kChunk = 8 << 20;
  unsigned char* buf = malloc(kChunk);
  unsigned long long at = FRZ_DATA_START, written = 0, unreadable = 0;
  for (size_t i = 0; i < n; ++i) {
    struct FrzRegion* r = &regions[i];
    if (!(r->flags & FRZ_CONTENT)) continue;
    r->offset = at;
    int vdso = strcmp(r->path, "[vdso]") == 0;
    if (vdso && r->end - r->start > kChunk) die("the vdso is too large");
    for (unsigned long long a = r->start; a < r->end;) {
      size_t want = r->end - a < kChunk ? r->end - a : kChunk;
      ssize_t got = pread(mem, buf, want, a);
      if (got <= 0) {
        // a page that cannot be read (no access rights and never touched):
        // it reads as zeros after the thaw, too
        if (r->prot & 1) die("cannot read %llx: %s", a, strerror(errno));
        unreadable += 4096;
        a += 4096;
        continue;
      }
      if (got % 4096) die("short read at %llx", a);
      if (vdso) patch_vdso(buf, got);
      for (ssize_t b = 0; b < got;) {
        if (is_zero(buf + b)) { b += 4096; continue; }
        ssize_t e = b + 4096;
        while (e < got && !is_zero(buf + e)) e += 4096;
        unsigned long long pos = at + (a - r->start) + b;
        if (pwrite(out, buf + b, e - b, pos) != e - b) {
          die("cannot write %s: %s", image_path, strerror(errno));
        }
        written += e - b;
        b = e;
      }
      a += got;
    }
    at += r->end - r->start;
    r->path[0] = 0;
  }
  free(buf);
  close(mem);
  if (ftruncate(out, at) != 0) die("ftruncate: %s", strerror(errno));
  if (pwrite(out, &hdr, sizeof(hdr), 0) != sizeof(hdr) ||
      pwrite(out, xstate, sizeof(xstate), FRZ_XSTATE_AT) != sizeof(xstate) ||
      pwrite(out, regions, sizeof(regions), FRZ_REGIONS_AT) !=
          sizeof(regions) ||
      pwrite(out, fds, sizeof(fds), FRZ_FDS_AT) != sizeof(fds) ||
      fsync(out) != 0 || close(out) != 0) {
    die("cannot write %s: %s", image_path, strerror(errno));
  }
  double t1 = now();

  int rc = 0;
  if (argc == 4) {
    rc = system(argv[3]);
    if (rc != 0) fprintf(stderr, "frz-dump: the command failed (%d)\n", rc);
  }
  ptrace(PTRACE_DETACH, pid, 0, 0);
  fprintf(stderr, "frz-dump: %zu mappings, %zu files, %.2f GB of memory in "
      "%.1f s, command %.1f s; rip=%llx\n", n, nfds, written / 1e9, t1 - t0,
      now() - t1, (unsigned long long)regs.rip);
  if (unreadable) {
    fprintf(stderr, "frz-dump: %llu inaccessible bytes left out\n", unreadable);
  }
  return rc != 0;
}
