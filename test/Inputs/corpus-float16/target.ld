ENTRY(_start)
SECTIONS {
  /* The probe executes helper machine code, not Loom's embedded payload. */
  /DISCARD/ : { *(.loom.*) }
  . = 0x80000000;
  .text : { *(.text*) }
  .rodata : { *(.rodata*) }
  .data : { *(.sdata*) *(.data*) }
  .bss : { *(.sbss*) *(.bss*) }
}
