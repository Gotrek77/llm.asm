; Public GGML Q2_0 (type 42) and Prism Hadamard kernels. SysV x86-64.
; Requires AVX2, FMA and F16C. All loads and stores accept unaligned buffers.

bits 64
default rel

%define FWHT_N      1024
%define FWHT_BYTES  (4 * FWHT_N)
%define Q2_0_N      64
%define Q2_0_BYTES  (2 + Q2_0_N / 4)

section .text
global ternary_fwht_f32
global q2_0_unpack_f32
global matmul_q2_0_f32

; Sylvester butterflies at distances 1, 2 and 4 within ymm0.
; Blending the reversed subtraction into the upper lanes gives a-b there.
%macro FWHT8 0
    vpermilps   ymm1, ymm0, 0xb1
    vsubps      ymm2, ymm1, ymm0
    vaddps      ymm0, ymm0, ymm1
    vblendps    ymm0, ymm0, ymm2, 0xaa
    vpermilps   ymm1, ymm0, 0x4e
    vsubps      ymm2, ymm1, ymm0
    vaddps      ymm0, ymm0, ymm1
    vblendps    ymm0, ymm0, ymm2, 0xcc
    vperm2f128  ymm1, ymm0, ymm0, 0x01
    vsubps      ymm2, ymm1, ymm0
    vaddps      ymm0, ymm0, ymm1
    vblendps    ymm0, ymm0, ymm2, 0xf0
%endmacro

%macro FWHT_SIGN 2
    vpmovsxbd   ymm1, %2
    vpand       ymm1, ymm1, ymm3
    vxorps      %1, %1, ymm1
%endmacro

%macro FWHT_LAST_PAIR 0
    vmovups     ymm0, [rdi + rax*4]
    vmovups     ymm1, [rdi + rax*4 + FWHT_BYTES/2]
    vsubps      ymm2, ymm0, ymm1
    vaddps      ymm0, ymm0, ymm1
    vmulps      ymm0, ymm0, ymm4
    vmulps      ymm2, ymm2, ymm4
%endmacro

; void ternary_fwht_f32(float *dst, const float *src, const int8_t *signs,
;                      uint64_t n, uint32_t inverse)
; rdi=dst, rsi=src, rdx=signs, rcx=n (multiple of 1024), r8d=inverse
; dst may equal src. signs is an n-element vector of +/-1 or NULL for +1.
; Each 1024-element block is independent, with H[row,col]=(-1)^popcnt(row&col)/32.
; Forward: H(Dx). Inverse: D(Hx).
ternary_fwht_f32:
    shr         rcx, 10
    jz          .done
    vbroadcastss ymm3, [f32_sign_bit]
    vbroadcastss ymm4, [fwht_norm]
.group:
    xor         eax, eax
    test        r8d, r8d
    jnz         .first_unsigned
    test        rdx, rdx
    jz          .first_unsigned
.first_signed:
    vmovups     ymm0, [rsi + rax*4]
    FWHT_SIGN   ymm0, [rdx + rax]
    FWHT8
    vmovups     [rdi + rax*4], ymm0
    add         eax, 8
    cmp         eax, FWHT_N
    jb          .first_signed
    jmp         .middle
.first_unsigned:
    vmovups     ymm0, [rsi + rax*4]
    FWHT8
    vmovups     [rdi + rax*4], ymm0
    add         eax, 8
    cmp         eax, FWHT_N
    jb          .first_unsigned

.middle:
    mov         r9d, 32                  ; half span in bytes (8 floats)
    lea         r11, [rdi + FWHT_BYTES]
.stage:
    mov         r10, rdi
.tile:
    lea         rax, [r10 + r9]
.pair:
    vmovups     ymm0, [r10]
    vmovups     ymm1, [r10 + r9]
    vsubps      ymm2, ymm0, ymm1
    vaddps      ymm0, ymm0, ymm1
    vmovups     [r10], ymm0
    vmovups     [r10 + r9], ymm2
    add         r10, 32
    cmp         r10, rax
    jb          .pair
    add         r10, r9
    cmp         r10, r11
    jb          .tile
    add         r9d, r9d
    cmp         r9d, FWHT_BYTES/2
    jb          .stage

    ; Normalize in the last butterfly pass (distance 512).
    xor         eax, eax
    test        r8d, r8d
    jz          .last_unsigned
    test        rdx, rdx
    jz          .last_unsigned
.last_signed:
    FWHT_LAST_PAIR
    FWHT_SIGN   ymm0, [rdx + rax]
    FWHT_SIGN   ymm2, [rdx + rax + FWHT_N/2]
    vmovups     [rdi + rax*4], ymm0
    vmovups     [rdi + rax*4 + FWHT_BYTES/2], ymm2
    add         eax, 8
    cmp         eax, FWHT_N/2
    jb          .last_signed
    jmp         .next
.last_unsigned:
    FWHT_LAST_PAIR
    vmovups     [rdi + rax*4], ymm0
    vmovups     [rdi + rax*4 + FWHT_BYTES/2], ymm2
    add         eax, 8
    cmp         eax, FWHT_N/2
    jb          .last_unsigned
.next:
    add         rdi, FWHT_BYTES
    add         rsi, FWHT_BYTES
    test        rdx, rdx
    lea         rax, [rdx + FWHT_N]
    cmovnz      rdx, rax
    dec         rcx
    jnz         .group
.done:
    vzeroupper
    ret

; Q2_0 block: little-endian FP16 scale followed by 16 bytes of LSB-first
; 2-bit codes. Two bytes contain eight consecutive weights, in shifts 0..14.
; Convert all four codes with (code - 1) * d, including code 3 -> +2*d.
%macro Q2_0_CONSTANTS 0
    vmovdqa     ymm6, [q2_0_shifts]
    vpbroadcastd ymm7, [q2_0_mask]
    vpbroadcastd ymm8, [q2_0_bias]
%endmacro

%macro Q2_0_SCALE 0
    vpbroadcastw xmm5, [rdi]
    vcvtph2ps   ymm5, xmm5
%endmacro

%macro Q2_0_DEQUANT8 2
    vpbroadcastw %1, [rdi + 2 + 2*(%2)]
    vpsrlvd     %1, %1, ymm6
    vpand       %1, %1, ymm7
    vpsubd      %1, %1, ymm8
    vcvtdq2ps   %1, %1
    vmulps      %1, %1, ymm5
%endmacro

; void q2_0_unpack_f32(const void *row, float *dst, uint64_t k)
; rdi=row, rsi=dst, rdx=k (multiple of 64). Buffers do not overlap.
q2_0_unpack_f32:
    shr         rdx, 6
    jz          .done
    Q2_0_CONSTANTS
.block:
    Q2_0_SCALE
%assign q2_vec 0
%rep Q2_0_N / 8
    Q2_0_DEQUANT8 ymm0, q2_vec
    vmovups     [rsi + 32*q2_vec], ymm0
%assign q2_vec q2_vec + 1
%endrep
    add         rdi, Q2_0_BYTES
    add         rsi, Q2_0_N * 4
    dec         rdx
    jnz         .block
.done:
    vzeroupper
    ret

%macro Q2_0_FMA8 2
    Q2_0_DEQUANT8 ymm4, %2
    vfmadd231ps %1, ymm4, [r9 + 32*(%2)]
%endmacro

; void matmul_q2_0_f32(const void *weights, const float *rotated_x, float *out,
;                      uint64_t m, uint64_t k)
; rdi=weights, rsi=rotated_x, rdx=out, rcx=m, r8=k (multiple of 64).
; Contiguous rows of (k/64)*18 bytes; out has m floats and does not overlap.
; Scale and decode directly into registers, with four independent FMA chains.
matmul_q2_0_f32:
    test        rcx, rcx
    jz          .done
    shr         r8, 6
    Q2_0_CONSTANTS
.row:
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    mov         r9, rsi
    mov         r10, r8
    test        r10, r10
    jz          .store
.block:
    Q2_0_SCALE
    Q2_0_FMA8   ymm0, 0
    Q2_0_FMA8   ymm1, 1
    Q2_0_FMA8   ymm2, 2
    Q2_0_FMA8   ymm3, 3
    Q2_0_FMA8   ymm0, 4
    Q2_0_FMA8   ymm1, 5
    Q2_0_FMA8   ymm2, 6
    Q2_0_FMA8   ymm3, 7
    add         rdi, Q2_0_BYTES
    add         r9, Q2_0_N * 4
    dec         r10
    jnz         .block
.store:
    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vmovss      [rdx], xmm0
    add         rdx, 4
    dec         rcx
    jnz         .row
.done:
    vzeroupper
    ret

section .rodata align=32
q2_0_shifts: dd 0, 2, 4, 6, 8, 10, 12, 14
q2_0_mask:   dd 3
q2_0_bias:   dd 1
f32_sign_bit: dd 0x80000000
fwht_norm:   dd 0.03125

section .note.GNU-stack noalloc noexec nowrite progbits
