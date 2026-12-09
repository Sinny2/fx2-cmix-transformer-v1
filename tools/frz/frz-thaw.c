// frz-thaw <image> [<old path prefix> <new path prefix>]
//
// Continues the process that frz-dump froze into <image>: this program
// turns into it. It maps the memory back at the same addresses, reopens the
// files at the same descriptors and offsets (which have to have the
// contents they had at the freeze; with the optional arguments, under
// another directory), restores the registers and jumps to where the
// process was. See README.md.
//
// Freestanding, linked far away from where programs and libraries live
// (FRZ_THAW_BASE), with its stack in its own image: everything else in the
// address space belongs to the thawed process.
#include "frz.h"

typedef unsigned long ul;

static long sys(long n, long a, long b, long c, long d, long e, long f) {
  register long r10 __asm__("r10") = d;
  register long r8 __asm__("r8") = e;
  register long r9 __asm__("r9") = f;
  long ret;
  __asm__ volatile("syscall"
      : "=a"(ret)
      : "a"(n), "D"(a), "S"(b), "d"(c), "r"(r10), "r"(r8), "r"(r9)
      : "rcx", "r11", "memory");
  return ret;
}

enum {
  SYS_write = 1, SYS_open = 2, SYS_close = 3, SYS_lseek = 8, SYS_mmap = 9,
  SYS_mprotect = 10, SYS_munmap = 11, SYS_rt_sigprocmask = 14,
  SYS_pread64 = 17, SYS_madvise = 28, SYS_dup2 = 33, SYS_exit = 60,
  SYS_ftruncate = 77, SYS_prctl = 157, SYS_arch_prctl = 158, SYS_read = 0,
};

void* memcpy(void* d, const void* s, ul n) {
  char* dp = d;
  const char* sp = s;
  while (n--) *dp++ = *sp++;
  return d;
}

void* memset(void* d, int c, ul n) {
  char* dp = d;
  while (n--) *dp++ = c;
  return d;
}

static ul length(const char* s) {
  ul n = 0;
  while (s[n]) ++n;
  return n;
}

static void say(const char* s) { sys(SYS_write, 2, (long)s, length(s), 0, 0, 0); }

static void say_hex(ul v) {
  char buf[19] = "0x";
  for (int i = 0; i < 16; ++i) buf[2 + i] = "0123456789abcdef"[v >> (60 - 4 * i) & 15];
  buf[18] = 0;
  say(buf);
}

static void die(const char* what, ul value) {
  say("frz-thaw: ");
  say(what);
  say(" ");
  say_hex(value);
  say("\n");
  sys(SYS_exit, 1, 0, 0, 0, 0, 0);
  for (;;) {}
}

unsigned char thaw_stack[1 << 16] __attribute__((aligned(64)));
static unsigned char xstate[FRZ_XSTATE] __attribute__((aligned(64)));
static struct FrzHeader hdr;
static struct FrzRegion regions[FRZ_MAX_REGIONS];
static struct FrzFd fds[FRZ_MAX_FDS];
static char maps[1 << 18];
static char image_path[FRZ_PATH], old_prefix[FRZ_PATH], new_prefix[FRZ_PATH];
static char mapped_path[2 * FRZ_PATH];

__asm__(
    ".globl _start\n"
    "_start:\n"
    "  mov %rsp, %rdi\n"
    "  lea thaw_stack+65536(%rip), %rsp\n"
    "  call thaw_main\n"
    // thaw_jump(regs, xstate): never returns
    "thaw_jump:\n"
    "  mov $-1, %eax\n"
    "  mov $-1, %edx\n"
    "  xrstor64 (%rsi)\n"
    "  mov %rdi, %rsp\n"
    "  pop %r15\n  pop %r14\n  pop %r13\n  pop %r12\n  pop %rbp\n"
    "  pop %rbx\n  pop %r11\n  pop %r10\n  pop %r9\n  pop %r8\n"
    "  pop %rax\n  pop %rcx\n  pop %rdx\n  pop %rsi\n  pop %rdi\n"
    "  add $8, %rsp\n"  // orig_rax; then rip, cs, eflags, rsp, ss
    "  iretq\n");
void thaw_jump(u64* regs, unsigned char* xstate) __attribute__((noreturn));

static const char* remap(const char* path) {
  ul n = length(old_prefix);
  if (n == 0) return path;
  for (ul i = 0; i < n; ++i) {
    if (path[i] != old_prefix[i]) return path;
  }
  ul m = length(new_prefix), rest = length(path + n);
  memcpy(mapped_path, new_prefix, m);
  memcpy(mapped_path + m, path + n, rest + 1);
  return mapped_path;
}

static void read_at(int fd, void* to, ul size, ul offset) {
  char* p = to;
  while (size) {
    long got = sys(SYS_pread64, fd, (long)p, size > (1UL << 30) ? 1UL << 30 : size, offset, 0, 0);
    if (got <= 0) die("cannot read the image at", offset);
    p += got;
    offset += got;
    size -= got;
  }
}

static ul parse_hex(const char** p) {
  ul v = 0;
  for (;; ++*p) {
    char c = **p;
    if (c >= '0' && c <= '9') v = v << 4 | (c - '0');
    else if (c >= 'a' && c <= 'f') v = v << 4 | (c - 'a' + 10);
    else return v;
  }
}

void thaw_main(long* sp) {
  long argc = sp[0];
  char** argv = (char**)(sp + 1);
  if (argc != 2 && argc != 4) {
    say("usage: frz-thaw <image> [<old path prefix> <new path prefix>]\n");
    sys(SYS_exit, 2, 0, 0, 0, 0, 0);
  }
  if (length(argv[1]) >= FRZ_PATH) die("path too long", 0);
  memcpy(image_path, argv[1], length(argv[1]) + 1);
  if (argc == 4) {
    if (length(argv[2]) >= FRZ_PATH || length(argv[3]) >= FRZ_PATH) die("path too long", 0);
    memcpy(old_prefix, argv[2], length(argv[2]) + 1);
    memcpy(new_prefix, argv[3], length(argv[3]) + 1);
  }

  const int kImage = 1000;
  long fd = sys(SYS_open, (long)image_path, 0, 0, 0, 0, 0);
  if (fd < 0) die("cannot open the image", -fd);
  if (sys(SYS_dup2, fd, kImage, 0, 0, 0, 0) != kImage) die("dup2", 0);
  sys(SYS_close, fd, 0, 0, 0, 0, 0);
  read_at(kImage, &hdr, sizeof(hdr), 0);
  if (hdr.magic != FRZ_MAGIC) die("not a frz image", hdr.magic);
  if (hdr.nregions > FRZ_MAX_REGIONS || hdr.nfds > FRZ_MAX_FDS) die("bad image", 0);
  read_at(kImage, xstate, sizeof(xstate), FRZ_XSTATE_AT);
  read_at(kImage, regions, sizeof(regions), FRZ_REGIONS_AT);
  read_at(kImage, fds, sizeof(fds), FRZ_FDS_AT);

  // The saved state must not use processor features this machine lacks.
  unsigned eax, edx;
  __asm__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
  u64 xcr0 = (u64)edx << 32 | eax, xstate_bv;
  memcpy(&xstate_bv, xstate + 512, 8);
  if (xstate_bv & ~xcr0) die("this processor lacks the state components", xstate_bv & ~xcr0);

  // Remove everything that is not this program: the stack the kernel made,
  // the vdso. (The process's own copies come from the image.)
  fd = sys(SYS_open, (long)"/proc/self/maps", 0, 0, 0, 0, 0);
  if (fd < 0) die("cannot open /proc/self/maps", -fd);
  ul size = 0;
  for (;;) {
    long got = sys(SYS_read, fd, (long)maps + size, sizeof(maps) - 1 - size, 0, 0, 0);
    if (got < 0) die("cannot read /proc/self/maps", -got);
    if (got == 0) break;
    size += got;
    if (size >= sizeof(maps) - 1) die("/proc/self/maps is too long", size);
  }
  maps[size] = 0;
  sys(SYS_close, fd, 0, 0, 0, 0, 0);
  for (const char* p = maps; *p;) {
    ul start = parse_hex(&p);
    if (*p != '-') die("cannot parse /proc/self/maps", 0);
    ++p;
    ul end = parse_hex(&p);
    while (*p && *p != '\n') ++p;
    if (*p) ++p;
    if (start >= FRZ_THAW_BASE && end <= FRZ_THAW_BASE + FRZ_THAW_SPAN) continue;
    if (start >= 0x7ffffffff000UL) continue;
    long rc = sys(SYS_munmap, start, end - start, 0, 0, 0, 0);
    if (rc != 0) die("cannot unmap", start);
  }

  // the memory
  for (ul i = 0; i < hdr.nregions; ++i) {
    struct FrzRegion* r = &regions[i];
    ul len = r->end - r->start;
    const long kFixedNoReplace = 0x100000, kPrivate = 2, kShared = 1, kAnonymous = 0x20, kGrowsDown = 0x100;
    if (r->flags & FRZ_SHARED) {
      long file = sys(SYS_open, (long)remap(r->path), r->prot & 2 ? 2 : 0, 0, 0, 0, 0);
      if (file < 0) die("cannot open a mapped file, error", -file);
      long at = sys(SYS_mmap, r->start, len, r->prot, kShared | kFixedNoReplace, file, r->offset);
      if ((ul)at != r->start) die("cannot map a file at", r->start);
      sys(SYS_close, file, 0, 0, 0, 0, 0);
      continue;
    }
    long flags = kPrivate | kAnonymous | kFixedNoReplace;
    if (r->flags & FRZ_STACK) flags |= kGrowsDown;
    long at = sys(SYS_mmap, r->start, len, 3, flags, -1, 0);
    if ((ul)at != r->start) die("cannot map memory at", r->start);
    if (r->flags & FRZ_HUGE) sys(SYS_madvise, r->start, len, 14, 0, 0, 0);
    // only the parts of the image that hold data: the rest was zero
    ul from = r->offset, to = r->offset + len;
    while (from < to) {
      long data = sys(SYS_lseek, kImage, from, 3 /* SEEK_DATA */, 0, 0, 0);
      if (data < 0 || (ul)data >= to) break;
      long hole = sys(SYS_lseek, kImage, data, 4 /* SEEK_HOLE */, 0, 0, 0);
      if (hole < 0 || (ul)hole > to) hole = to;
      read_at(kImage, (void*)(r->start + (data - r->offset)), hole - data, data);
      from = hole;
    }
    if (r->prot != 3 && sys(SYS_mprotect, r->start, len, r->prot, 0, 0, 0) != 0) {
      die("cannot protect", r->start);
    }
  }

  // the open files
  for (int i = 0; i < kImage; ++i) {
    int keep = 0;
    for (ul j = 0; j < hdr.nfds; ++j) keep |= fds[j].fd == i;
    if (i > 2 && !keep) sys(SYS_close, i, 0, 0, 0, 0, 0);
  }
  for (ul j = 0; j < hdr.nfds; ++j) {
    struct FrzFd* d = &fds[j];
    const int kCreate = 0100, kExclusive = 0200, kTruncate = 01000, kAppend = 02000;
    long file = sys(SYS_open, (long)remap(d->path), d->flags & ~(kCreate | kExclusive | kTruncate), 0, 0, 0, 0);
    if (file < 0) {
      say("frz-thaw: cannot open ");
      say(remap(d->path));
      die(", error", -file);
    }
    if (file != d->fd) {
      if (sys(SYS_dup2, file, d->fd, 0, 0, 0, 0) != d->fd) die("dup2", d->fd);
      sys(SYS_close, file, 0, 0, 0, 0, 0);
    }
    // What the process wrote after the freeze goes: it writes it again.
    // (Not for devices; a failure here is theirs.)
    if ((d->flags & 3) != 0 && !(d->flags & kAppend)) sys(SYS_ftruncate, d->fd, d->pos, 0, 0, 0, 0);
    sys(SYS_lseek, d->fd, d->pos, 0, 0, 0, 0);
  }
  for (int i = 0; i <= 2; ++i) {
    int keep = 0;
    for (ul j = 0; j < hdr.nfds; ++j) keep |= fds[j].fd == i;
    if (!keep) sys(SYS_close, i, 0, 0, 0, 0, 0);
  }
  sys(SYS_close, kImage, 0, 0, 0, 0, 0);

  // what the kernel knows about the layout (the heap, in particular, has
  // to be where the C library thinks it is, or it cannot grow)
  struct {
    u64 mm[11];
    u64* auxv;
    u32 auxv_size, exe_fd;
  } map;
  memcpy(map.mm, hdr.mm, sizeof(map.mm));
  map.auxv = 0;
  map.auxv_size = 0;
  map.exe_fd = (u32)-1;
  long rc = sys(SYS_prctl, 35 /* PR_SET_MM */, 14 /* PR_SET_MM_MAP */, (long)&map, sizeof(map), 0, 0);
  if (rc != 0) {
    say("frz-thaw: warning: PR_SET_MM_MAP failed, error ");
    say_hex(-rc);
    say("\n");
  }
  sys(SYS_prctl, 15 /* PR_SET_NAME */, (long)hdr.comm, 0, 0, 0, 0);
  sys(SYS_rt_sigprocmask, 2 /* SIG_SETMASK */, (long)&hdr.sigblk, 0, 8, 0, 0);
  if (hdr.regs[22]) sys(SYS_arch_prctl, 0x1001 /* ARCH_SET_GS */, hdr.regs[22], 0, 0, 0, 0);
  if (sys(SYS_arch_prctl, 0x1002 /* ARCH_SET_FS */, hdr.regs[21], 0, 0, 0, 0) != 0) die("ARCH_SET_FS", 0);
  thaw_jump(hdr.regs, xstate);
}
