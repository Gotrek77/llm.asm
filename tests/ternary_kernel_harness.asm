; Zero-libc Linux x86-64 driver for scripts/ternary_kernel_test.py.
; stdin starts with three little-endian u64s: mode, width, flags or row count.
; Mode 0: f32 x[width], then i8 signs[width] unless flags & 4.
;         flags & 1 selects inverse, flags & 2 selects in-place.
;         stdout: f32 transformed[width].
; Mode 1: f32 x[width], then packed Q2_0 rows.
;         stdout: f32 product[rows], then f32 unpacked[rows][width].

bits 64
default rel

%define MAX_WIDTH 32768
%define MAX_ROWS  64
%define SYS_read  0
%define SYS_write 1
%define SYS_exit  60

extern ternary_fwht_f32
extern q2_0_unpack_f32
extern matmul_q2_0_f32
global _start

section .text
_start:
    and     rsp, -16
    lea     rsi, [header]
    mov     edx, 24
    call    read_exact
    mov     r12, [header + 8]          ; width
    mov     r13, [header + 16]         ; flags or rows
    cmp     r12, MAX_WIDTH
    ja      fail
    lea     rsi, [input]
    lea     rdx, [r12*4]
    call    read_exact
    cmp     qword [header], 0
    je      .fwht
    cmp     qword [header], 1
    jne     fail

    test    r12b, 63
    jnz     fail
    cmp     r13, MAX_ROWS
    ja      fail
    mov     r14, r12
    shr     r14, 6
    imul    r14, 18                   ; packed row bytes
    lea     rsi, [weights]
    mov     rdx, r14
    imul    rdx, r13
    call    read_exact
    lea     rdi, [weights]
    lea     rsi, [input]
    lea     rdx, [product]
    mov     rcx, r13
    mov     r8, r12
    call    matmul_q2_0_f32
    lea     rsi, [product]
    lea     rdx, [r13*4]
    call    write_exact

    lea     r15, [weights]
.unpack:
    test    r13, r13
    jz      success
    mov     rdi, r15
    lea     rsi, [output]
    mov     rdx, r12
    call    q2_0_unpack_f32
    lea     rsi, [output]
    lea     rdx, [r12*4]
    call    write_exact
    add     r15, r14
    dec     r13
    jmp     .unpack

.fwht:
    test    r12d, 1023
    jnz     fail
    cmp     r13, 7
    ja      fail
    xor     r14d, r14d
    test    r13b, 4
    jnz     .transform
    lea     r14, [signs]
    mov     rsi, r14
    mov     rdx, r12
    call    read_exact
.transform:
    lea     rsi, [input]
    lea     r15, [output]
    test    r13b, 2
    cmovnz  r15, rsi
    mov     rdi, r15
    mov     rdx, r14
    mov     rcx, r12
    mov     r8d, r13d
    and     r8d, 1
    call    ternary_fwht_f32
    mov     rsi, r15
    lea     rdx, [r12*4]
    call    write_exact
success:
    xor     edi, edi
    jmp     exit
fail:
    mov     edi, 1
exit:
    mov     eax, SYS_exit
    syscall

; Transfer exactly rdx bytes at rsi or fail on an error or early EOF.
read_exact:
    xor     edi, edi
    mov     r8d, SYS_read
    jmp     transfer_exact
write_exact:
    mov     edi, 1
    mov     r8d, SYS_write
transfer_exact:
    test    rdx, rdx
    jz      .done
    mov     eax, r8d
    syscall
    cmp     rax, -4                    ; EINTR
    je      transfer_exact
    test    rax, rax
    jle     fail
    add     rsi, rax
    sub     rdx, rax
    jmp     transfer_exact
.done:
    ret

section .bss
alignb 32
header:  resq 3
alignb 32
         resb 4
input:   resd MAX_WIDTH
alignb 32
         resb 12
output:  resd MAX_WIDTH
alignb 32
         resb 4
product: resd MAX_ROWS
alignb 32
         resb 3
signs:   resb MAX_WIDTH
alignb 32
         resb 1
weights: resb MAX_ROWS * (MAX_WIDTH / 64) * 18

section .note.GNU-stack noalloc noexec nowrite progbits
