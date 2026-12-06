    .section .text.boot, "ax"
    .globl _start
_start:
    /* Set up 16-byte aligned M-mode stack pointer. */
    la sp, _stack_top

    /* Zero .bss cleanly before entering C code. */
    la t0, __bss_start
    la t1, __bss_end
1:
    bgeu t0, t1, 2f
    sd zero, 0(t0)
    addi t0, t0, 8
    j 1b
2:
    call main

    /* Power off cleanly via QEMU virt / prism-rv sifive_test (0x100000). */
    li t0, 0x100000
    li t1, 0x5555
    sw t1, 0(t0)
3:
    wfi
    j 3b
