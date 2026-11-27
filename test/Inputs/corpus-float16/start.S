.globl _start
_start:
  li t0, 0x6000
  csrs mstatus, t0
  fscsr zero
  la sp, stack_end
  call check
  beqz a0, good
  li t1, 0x13333
  j finish
good:
  li t1, 0x5555
finish:
  li t0, 0x100000
  sw t1, 0(t0)
1: j 1b
.bss
.balign 16
stack:
.space 16384
stack_end:
