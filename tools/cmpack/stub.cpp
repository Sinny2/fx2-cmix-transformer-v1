// The unpacking stub of cmpack: the first ~2KB of the archive. Freestanding
// (no libc, no writable data), linked by stub.ld into a flat image that
// cmpack.cpp wraps in an ELF header and follows with the coded program.
//
// It decodes the program (the real decompressor) with the model of model.h
// into anonymous memory, writes it to a memfd and executes that with the
// arguments and environment it was started with. If the kernel has no
// memfd_create or no execveat (before Linux 3.19), it writes the program to
// the file ./.cmix_unpacked in the current directory instead and executes
// that. If neither works, it exits with status 113.
//
// The decompressor never looks at /proc/self/exe; it opens ./archive9 by
// name, so it does not notice that it runs from a memfd.
#include "model.h"

extern "C" {

// The byte after the stub: the size of the program, then the coded program.
extern const u8 cm_payload[];

static inline long Syscall(long n, long a = 0, long b = 0, long c = 0,
    long d = 0, long e = 0, long f = 0) {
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
  kWrite = 1, kOpen = 2, kClose = 3, kMmap = 9, kExecve = 59, kExit = 60,
  kMemfdCreate = 319, kExecveat = 322
};

// Returns false if not everything could be written.
static bool WriteAll(long fd, const u8* p, long n) {
  while (n > 0) {
    long r = Syscall(kWrite, fd, (long)p, n);
    if (r <= 0) return false;
    p += r;
    n -= r;
  }
  return true;
}

// One more environment variable for the program, in front of its own: with
// it glibc's malloc asks for transparent huge pages (glibc 2.35 and later;
// older ones ignore it, and a GLIBC_TUNABLES of the user's comes later in
// the list and wins). The model reads and writes ~45KB of mixer weights per
// bit, scattered over hundreds of megabytes, and with 4KB pages most of
// those accesses miss the TLB: 5-7% of the run time.
extern __attribute__((used)) const char cm_tunables[] =
    "GLIBC_TUNABLES=glibc.malloc.hugetlb=1";

// Only returns if the program could not be unpacked or started.
__attribute__((used)) void cm_main(char** argv, char** envp) {
  const u8* in = cm_payload;
  u32 n = in[0] | in[1] << 8 | in[2] << 16 | (u32)in[3] << 24;
  in += 4;
  // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS
  CM* m = (CM*)Syscall(kMmap, 0, sizeof(CM) + n + 8, 3, 0x22, -1, 0);
  if ((unsigned long)m >= (unsigned long)-4095) return;
  u8* out = (u8*)(m + 1);
  cm_init(m, out);

  u32 x1 = 0, x2 = 0xffffffff, x = 0;
  for (int i = 0; i < 4; ++i) x = x << 8 | *in++;
  for (u32 i = 0; i < n; ++i) {
    u32 c = 1;
    while (c < 256) {
      u32 xmid = x1 + ((x2 - x1) >> 12) * cm_predict(m);
      int bit = x <= xmid;
      if (bit) x2 = xmid; else x1 = xmid + 1;
      while (((x1 ^ x2) & 0xff000000) == 0) {
        x1 <<= 8;
        x2 = x2 << 8 | 255;
        x = x << 8 | *in++;
      }
      c = c * 2 + bit;
      if (c >= 256) out[i] = c;
      cm_update(m, bit);
    }
  }
  cm_x86(out, n, 0);

  static const char kEmpty[] = "";
  long fd = Syscall(kMemfdCreate, (long)kEmpty, 0);
  if (fd >= 0 && WriteAll(fd, out, n)) {
    // AT_EMPTY_PATH: execute the file the descriptor refers to
    Syscall(kExecveat, fd, (long)kEmpty, (long)argv, (long)envp, 0x1000);
  }
  static const char kPath[] = "./.cmix_unpacked";
  // O_WRONLY | O_CREAT | O_TRUNC, rwx for the owner
  fd = Syscall(kOpen, (long)kPath, 01101, 0700);
  if (fd >= 0 && WriteAll(fd, out, n)) {
    Syscall(kClose, fd);
    Syscall(kExecve, (long)kPath, (long)argv, (long)envp);
  }
}

// The entry point. The kernel passes argc, argv[0..argc-1], 0, envp..., 0 on
// the stack. The argv pointers are moved down one slot, over argc; that
// frees the slot in front of envp for cm_tunables. Exit status 113 if
// cm_main returns.
__attribute__((naked, noreturn, section(".text.start"))) void _start() {
  __asm__("mov %rsp, %rdi\n"
          "mov (%rdi), %rcx\n"
          "lea 8(%rdi), %rsi\n"
          "rep movsq\n"            // rsi ends at the freed slot: the new envp
          "xor %eax, %eax\n"
          "stosq\n"                // argv's terminator
          "mov $cm_tunables, %eax\n"
          "stosq\n"
          "mov %rsp, %rdi\n"       // the new argv
          "and $-16, %rsp\n"
          "call cm_main\n"
          "push $113\n"
          "pop %rdi\n"
          "push $60\n"             // exit
          "pop %rax\n"
          "syscall\n");
}

}  // extern "C"
