// Image format shared by the two halves of the freeze/thaw tool (see
// README.md in this directory): frz-dump writes it, frz-thaw maps it back.
#ifndef FRZ_H
#define FRZ_H

typedef unsigned long long u64;
typedef unsigned int u32;

#define FRZ_MAGIC 0x315a5246786d6966ULL  // "fimxFRZ1"
#define FRZ_MAX_REGIONS 512
#define FRZ_MAX_FDS 64
#define FRZ_PATH 400
#define FRZ_XSTATE 16384

// frz-thaw is linked here; frz-dump leaves out whatever a thawed process
// has in this range (the previous frz-thaw), so images can be taken of
// processes that were themselves thawed.
#define FRZ_THAW_BASE 0x200000000000ULL
#define FRZ_THAW_SPAN 0x000040000000ULL

enum {
  FRZ_CONTENT = 1,  // private memory, contents at `offset` in the image
  FRZ_SHARED = 2,   // MAP_SHARED mapping of `path` at file offset `offset`
  FRZ_HUGE = 4,     // had MADV_HUGEPAGE
  FRZ_STACK = 8,    // the stack: grows downwards on demand
};

struct FrzRegion {
  u64 start, end;
  u32 prot, flags;
  u64 offset;
  char path[FRZ_PATH];
};

struct FrzFd {
  int fd, flags;
  u64 pos;
  char path[FRZ_PATH];
};

struct FrzHeader {
  u64 magic;
  u64 nregions, nfds;
  u64 regs[27];  // struct user_regs_struct
  u64 mm[11];    // the first eleven fields of struct prctl_mm_map
  u64 sigblk;
  u64 xstate_size;
  char comm[16];
  // followed at 4096 by the xstate (FRZ_XSTATE bytes), then
  // FrzRegion[FRZ_MAX_REGIONS], then FrzFd[FRZ_MAX_FDS]; page contents
  // start at FRZ_DATA_START.
};

#define FRZ_XSTATE_AT 4096ULL
#define FRZ_REGIONS_AT (FRZ_XSTATE_AT + FRZ_XSTATE)
#define FRZ_FDS_AT (FRZ_REGIONS_AT + sizeof(struct FrzRegion) * FRZ_MAX_REGIONS)
#define FRZ_DATA_START (1ULL << 20)

#endif
