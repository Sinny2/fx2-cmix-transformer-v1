# frz: freeze and thaw a running compressor

Compressing enwik9 is one single-threaded process that runs for about three
days and keeps roughly 6 GB of learned state in memory. It has no way to
save that state, so a machine that restarts after two days costs two days.
These tools give the run checkpoints without touching the compressor: the
scored binary and its output are exactly what they are without them.

Not part of the compressor or the archive. Linux x86-64 only.

## The pieces

| File | What it does |
|---|---|
| `frz-dump <pid> <image> [command]` | Stops the process for a few seconds, writes its registers, memory and open-file table to `<image>`, runs `[command]` while it is still stopped, lets it continue. |
| `frz-thaw <image> [<old prefix> <new prefix>]` | Becomes the frozen process: maps the memory back at the same addresses, reopens the files at the same descriptors and offsets, restores the registers, jumps. |
| `freeze.sh <pid> <run dir> <store dir> <file>...` | A complete checkpoint: the image plus copies, taken in the same instant, of the files the process writes. Keeps the two newest in `<store dir>/a` and `/b`; a slot only counts once all of it is on disk. |
| `thaw.sh <store dir> [<new run dir>]` | Puts the files of the newest complete checkpoint back and starts `frz-thaw`. With `<new run dir>`, into a copy, to try a checkpoint while the original keeps running. |

Build with `make` in this directory.

## Using it on the enwik9 run

`./cmix -e enwik9 out` runs the model as a child of the compressor front
end, and a child cannot be thawed back under its parent. So the three stages
of `-e` are run by hand; the bytes are the same:

```bash
./cmix -E enwik9 enwik9.comp.cmix.temp        # preprocessing, about a minute
setsid nohup ./.decomp_bin -m .dict enwik9.comp.cmix.temp enwik9.comp \
    >> out.txt 2>> err.txt < /dev/null &       # the model, days
# every couple of hours:
tools/frz/freeze.sh <pid> <run dir> <store dir> \
    ppm.temp enwik9.comp progress.log out.txt err.txt
# after a restart of the machine:
tools/frz/thaw.sh <store dir>
```

`archive9` is then `.decomp_bin`, `.dict.comp`, `.tfweights`, `enwik9.comp`
and the 12-byte header (three little-endian 32-bit sizes: `.dict.comp`,
`.tfweights`, `enwik9.comp`) one after the other, as `CompressEnwik9` in
`src/compressor.cpp` writes it.

A checkpoint is the memory image (about 5.7 GB) plus a copy of `ppm.temp`
(sparse; up to 14 GB late in the run). The process is stopped for 5 to 60
seconds while it is taken.

## What was tested

* A toy program (heap growth, deep recursion after the thaw, x87 and AVX
  state, a shared file mapping, buffered output, clock calls): frozen,
  killed and thawed twice, output identical to an uninterrupted run.
* The compressor on the first 1 MB of enwik9: frozen at 30%, 60% and 85%,
  killed each time and continued from the checkpoint (so the second and
  third checkpoints were taken of processes that were themselves thawed):
  `enwik6.comp` and `progress.log` byte-identical to an uninterrupted run.
* The enwik9 run itself: its first checkpoint was thawed into a copy of the
  run directory next to the running original, and the copy's `progress.log`
  matched the original's line for line.

## What it relies on, and where it can fail

* One thread, no signal handlers, files only (no sockets or pipes).
  `frz-dump` refuses anything else.
* The files the process reads must be unchanged and at the same paths (or
  moved as a whole with the prefix arguments).
* The same processor features. The image holds the extended register state
  and the C library's choice of routines for this processor; `frz-thaw`
  refuses if the saved register state needs features the machine lacks.
* A different kernel works: the image carries the process's own copy of
  every library page, and the vdso (the kernel's page of time functions, the
  one thing that belongs to the running kernel) is replaced by plain system
  calls at freeze time. This happened for real 4.7 hours into the enwik9
  run: the VM was restarted with another kernel build, the run was thawed
  from the checkpoint two hours back and reproduced, line for line, the
  progress the lost process had logged.
* The thawed process has a new process id, and the kernel no longer knows
  its thread-exit bookkeeping (robust list, rseq registration). Nothing in
  the compressor depends on either.

## How it works

`frz-dump` attaches with ptrace, interrupts the process and retries until it
is stopped in its own code (not in a system call, where the registers are
not the whole state, and not in the vdso). It reads every private mapping
through `/proc/<pid>/mem`, skips pages that are entirely zero, and records
shared file mappings by path. Whatever lies in the address range reserved
for `frz-thaw` is left out, which is what allows a thawed process to be
frozen again.

`frz-thaw` has no C library and is linked at `0x200000000000`, far from
where programs, heaps, libraries and stacks live, with its stack inside its
own image. It unmaps everything else the kernel gave it, maps the saved
regions at their addresses (the stack as a growing mapping, transparent
huge pages where the process had asked for them), reopens the files, tells
the kernel where the heap is (`PR_SET_MM_MAP`, so that `brk` keeps
working), restores the extended state with `xrstor` and the rest with a
sequence of pops ending in `iretq`.
