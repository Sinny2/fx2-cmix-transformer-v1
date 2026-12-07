/* Links tools/cmpack/stub.cpp into a flat image that runs at 0x100000 + 120:
   cmpack.cpp puts a 64-byte ELF header and one 56-byte program header in
   front of it and the coded program behind it, and loads the whole file at
   0x100000 as one read+execute segment. */
ENTRY(_start)
SECTIONS
{
  /* SUBALIGN(1): no padding anywhere, so the image starts exactly at the
     address below, with _start as its first byte. */
  .text 0x100000 + 120 : SUBALIGN(1) {
    *(.text.start)
    *(.text .text.*)
    *(.rodata .rodata.*)
  }
  cm_payload = .;
  /* The segment is not writable. */
  .data : { *(.data .data.*) *(.bss .bss.*) *(COMMON) }
  ASSERT(SIZEOF(.data) == 0, "the stub must not have writable data")
  /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) *(.llvm_addrsig) }
}
