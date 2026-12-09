# The freeze/thaw tool for multi-day runs (see README.md). Not part of the
# compressor or the archive.
CFLAGS = -O2 -Wall -Wextra

all: frz-dump frz-thaw

frz-dump: frz-dump.c frz.h
	$(CC) $(CFLAGS) -o $@ frz-dump.c

# No C library, and linked at FRZ_THAW_BASE.
frz-thaw: frz-thaw.c frz.h
	$(CC) $(CFLAGS) -ffreestanding -fno-stack-protector -fno-builtin \
	    -mgeneral-regs-only -fpie -nostdlib -static -no-pie \
	    -Wl,-Ttext-segment=0x200000000000 -Wl,--build-id=none \
	    -Wl,-z,noexecstack -o $@ frz-thaw.c

clean:
	rm -f frz-dump frz-thaw
