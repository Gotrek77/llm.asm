; ============================================================================
; kernels_qwen4.asm - Ampere SM86 (GA102) Hand-Assembled SASS Kernels for
;                     Qwen4-35B-A3B (qwen4exp):
;                       - 4-stream Hyper-Connections (HC)
;                       - PLE / Engram N-gram GPU block (layer 1)
;                       - Turbo 4-warp/CTA IQ4_XS MoE Gate+Up+SwiGLU
;                       - MTP eh_proj stream combine helper
; ============================================================================

; Helper: write 16-entry float kvalues_iq4nl LUT into SMEM[0..63]
; Clobbers R10, P0; uses tid in R0. Uses predicated STS (ZERO warp divergence on SM86 ITS!).
%macro EMIT_INIT_IQ4NL_SMEM 0
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_MOV_I             R10, 0xc2fe0000, CTRL_ALU(6)    ; -127.0f
    S_STS               RZ,  0, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2d00000, CTRL_WAIT(32, 6) ; -104.0f
    S_STS               RZ,  4, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2a60000, CTRL_WAIT(32, 6) ; -83.0f
    S_STS               RZ,  8, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2820000, CTRL_WAIT(32, 6) ; -65.0f
    S_STS               RZ, 12, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2440000, CTRL_WAIT(32, 6) ; -49.0f
    S_STS               RZ, 16, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc20c0000, CTRL_WAIT(32, 6) ; -35.0f
    S_STS               RZ, 20, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc1b00000, CTRL_WAIT(32, 6) ; -22.0f
    S_STS               RZ, 24, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc1200000, CTRL_WAIT(32, 6) ; -10.0f
    S_STS               RZ, 28, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x3f800000, CTRL_WAIT(32, 6) ; +1.0f
    S_STS               RZ, 32, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x41500000, CTRL_WAIT(32, 6) ; +13.0f
    S_STS               RZ, 36, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x41c80000, CTRL_WAIT(32, 6) ; +25.0f
    S_STS               RZ, 40, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42180000, CTRL_WAIT(32, 6) ; +38.0f
    S_STS               RZ, 44, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42540000, CTRL_WAIT(32, 6) ; +53.0f
    S_STS               RZ, 48, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x428a0000, CTRL_WAIT(32, 6) ; +69.0f
    S_STS               RZ, 52, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42b20000, CTRL_WAIT(32, 6) ; +89.0f
    S_STS               RZ, 56, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42e20000, CTRL_WAIT(32, 6) ; +113.0f
    S_STS               RZ, 60, R10, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
%endmacro

; ============================================================================
; 1. k_hc_broadcast
;    Broadcast [batch, dim] -> [batch, 4, dim] (4 identical residual streams)
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 src_va
;    c0[0x168] u64 dst_va
;    c0[0x170] u32 dim
; ============================================================================
KERNEL k_hc_broadcast
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; src_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; dst_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d = cta_x*256 + tid
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; src_ptr = src_va + (b * dim + d) * 4
    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)

    ; dst_ptr = dst_va + (b * 4 * dim + d) * 4
    S_SHL_I             R14, R2, 2, CTRL_ALU(6)         ; b * 4
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(6)
    S_SHL_I             R15, R10, 2, CTRL_ALU(6)        ; stride = dim * 4

    S_STG_E             R6, 0, R16, CTRL_WR_RD_WAIT(7, 5, 1, 2)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_WAIT(32, 6)
    S_STG_E             R6, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_WAIT(32, 6)
    S_STG_E             R6, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_WAIT(32, 6)
    S_STG_E             R6, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; 2. k_hc_norm4
;    Per-stream RMSNorm over [batch, 4, dim] with weight [4, dim] -> [batch, 4, dim]
;    grid = (4, batch, 1), block = 256, regs = 48, shmem = 0x400
;    c0[0x160] u64 x_va
;    c0[0x168] u64 w_va
;    c0[0x170] u64 y_va
;    c0[0x178] u32 dim            (multiple of 4; 1-pass fast path for dim==2048)
;    c0[0x17c] f32 eps
;    c0[0x180] f32 inv_dim        (1.0 / dim)
; ============================================================================
%ifdef GSQ_MMQ
; One float4 per thread for 2048-wide streams. CUDA's aligned RMS path
; reduces those 512 partials first within each warp, then across 16 warps.
KERNEL k_gsq_norm512
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    S_MOV_C0 R10,0x17c,CTRL_ALU(1)
    S_MOV_C0 R11,0x180,CTRL_ALU(1)
    S_IMAD_I R3,R1,512,R0,ALU
    ADDR R6,R6,R3,16
    S_IMAD_I R3,R2,2048,R3,ALU
    ADDR R4,R4,R3,16
    ADDR R8,R8,R3,16
    S_LDG_E_128 R16,R4,0,CTRL_WR(0,1)
    S_LDG_E_128 R20,R6,0,CTRL_WR(1,1)
    S_LOP3_I R12,R0,31,LOP3_AND,CTRL_ALU(1)
    S_SHF_R_U32_I R13,R0,5,CTRL_ALU(4)
    S_ISETP_U32_I CMP_EQ,P0,R12,0,CTRL_YLD(13)
    S_SHL_I R12,R12,2,CTRL_ALU(1)
    S_SHL_I R13,R13,2,CTRL_ALU(1)
    S_FMUL_R R14,R17,R17,READY
    S_FFMA_R R14,R16,R16,R14,CTRL_ALU(4)
    S_FFMA_R R14,R18,R18,R14,CTRL_ALU(4)
    S_FFMA_R R14,R19,R19,R14,ALU
    REDUCE R14,R15,S_FADD_R
    S_STS R13,0,R14,CTRL_RD(2,2),PRED_P0
    S_BAR_SYNC CTRL_WAIT(4,6)
    S_LOP3_I R12,R12,63,LOP3_AND,ALU
    LOAD R14,R12,0,S_LDS
    %assign delta 8
    %rep 4
        S_SHFL_BFLY R15,R14,delta,WRITE0
        S_FADD_R R14,R14,R15,READY
        %assign delta delta/2
    %endrep
    S_FFMA_R R14,R14,R11,R10,ALU
    S_MUFU MUFU_RSQ,R14,R14,WRITE0
    S_NOP CTRL_WAIT(3,1)
    %assign c 0
    %rep 4
        S_FMUL_R (R16+c),(R16+c),R14,CTRL_ALU(2)
        %assign c c+1
    %endrep
    %assign c 0
    %rep 4
        S_FMUL_R (R16+c),(R16+c),(R20+c),CTRL_ALU(2)
        %assign c c+1
    %endrep
    S_NOP ALU
    S_STG_E_128 R8,0,R16,STORE
    S_NOP READY
    FINISH
%endif
KERNEL k_hc_norm4
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; c (0..3)
    S_S2R               R38, SR_CTAID_Y, CTRL_WR(2, 1)  ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; eps
    S_MOV_C0            R12, 0x180, CTRL_ALU(4)         ; inv_dim

    ; stream_idx = b * 4 + c
    S_IMAD_I            R39, R38, 4, R1, CTRL_WAIT(6, 6)
    S_IMAD_R            R14, R39, R10, RZ, CTRL_ALU(6)  ; stream_idx * dim
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)     ; x_base
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)     ; y_base
    S_IMAD_R            R14, R1, R10, RZ, CTRL_ALU(6)   ; c * dim
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(4)     ; w_base

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_SHL_I             R15, R0, 2, CTRL_ALU(1)         ; tid * 4
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P3, R10, 2048, CTRL_YLD(13)
    S_BRA               .hcn_fast2048, PRED_P3, CTRL_ALU(5)
    S_BRA               .hcn_gen_ss,   PRED_PT, CTRL_ALU(5)

.hcn_fast2048:
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R15, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0,    CTRL_WR(1, 1)
    S_LDG_E_128         R20, R32, 4096, CTRL_WR(2, 1)
    S_LDG_E_128         R24, R34, 0,    CTRL_WR_RD_WAIT(3, RB120(5), 0, 1)
    S_LDG_E_128         R28, R34, 4096, CTRL_WR_RD_WAIT(4, RB120(5), 0, 2)

    S_FMUL_R            R13, R16, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R14, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R19, R19, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R20, R20, R13, CTRL_WAIT(4, 1)
    S_FFMA_R            R14, R21, R21, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R22, R22, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R23, R23, R14, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)
    S_BRA               .hcn_reduce, PRED_PT, CTRL_ALU(5)

.hcn_gen_ss:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .hcn_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(1)
    S_FFMA_R            R13, R16, R16, R13, CTRL_WAIT(2, 4)
    S_FFMA_R            R13, R17, R17, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R19, R19, R13, CTRL_ALU(4)
    S_BRA               .hcn_gen_ss, PRED_PT, CTRL_ALU(5)

.hcn_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(0, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, 0, R13, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS read R13/R14, w LDG read R34 (3.7)

    S_LDS_128           R32, RZ, 0, CTRL_WR(0, 4)
    S_FADD_R            R13, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R14, R34, R35, CTRL_ALU(4)
    S_LDS_128           R32, RZ, 16, CTRL_WR(0, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R15, R34, R35, CTRL_ALU(4)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R13, R12, R11, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R13, R13, CTRL_WR(0, 4)

    S_BRA               .hcn_wr2048, PRED_P3, CTRL_ALU(5)
    S_BRA               .hcn_gen_wr, PRED_PT, CTRL_ALU(5)

.hcn_wr2048:
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(25, 1)
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R13, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R13, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R13, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R31, CTRL_ALU(4)
    S_STG_E_128         R36, 0,    R16, CTRL_ALU(1)
    S_STG_E_128         R36, 4096, R20, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.hcn_gen_wr:
    S_SHL_I             R15, R0, 2, CTRL_WAIT(1, 6)
.hcn_gen_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .hcn_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_WAIT(8, 1) ; last trip's STG read R16/R36
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R15, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R24, R34, 0, CTRL_WR(2, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(2)
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(6, 1)
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(4)
    S_STG_E_128         R36, 0, R16, CTRL_RD(3, 6)
    S_BRA               .hcn_gen_lp, PRED_PT, CTRL_ALU(5)
.hcn_done:
    FINISH

; ============================================================================
; 3. k_hc_down_silu
;    In-place: lo[i] = silu(lo[i] * inv_hc)
;    grid = ((count + 255) / 256, 1, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 lo_va
;    c0[0x168] u32 count
;    c0[0x16c] f32 inv_hc         (0.25f = 1/4)
; ============================================================================
KERNEL k_hc_down_silu
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)         ; count
    S_MOV_C0            R11, 0x16c, CTRL_ALU(4)         ; inv_hc

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_LDG_E             R14, R4, 0, CTRL_WR(0, 4)
    S_FMUL_R            R14, R14, R11, CTRL_WAIT(1, 6)  ; v = lo * inv_hc
    S_FMUL_I            R15, R14, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R15, R15, CTRL_WR(0, 4)
    S_FADD_I            R15, R15, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(0, 4)
    S_FMUL_R            R14, R14, R15, CTRL_WAIT(1, 6)
    S_STG_E             R4, 0, R14, CTRL_ALU(6)
    FINISH

; ============================================================================
; 4. k_hc_gate_mean
;    mixed[b, d] = 0.25 * sum_{c=0..3} (xn[b, c, d] * sigmoid(gr[b, c, d]))
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 xn_va
;    c0[0x168] u64 gr_va
;    c0[0x170] u64 out_va
;    c0[0x178] u32 dim
; ============================================================================
KERNEL k_hc_gate_mean
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; xn_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; gr_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R13, R2, 2, CTRL_WAIT(4, 6)     ; b * 4
    S_IMAD_R            R13, R13, R10, R12, CTRL_ALU(6) ; b*4*dim + d
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)     ; xn_ptr
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)     ; gr_ptr
    S_IMAD_R            R14, R2, R10, R12, CTRL_ALU(6)  ; b*dim + d
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)     ; out_ptr
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)        ; stride = dim * 4

    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(4)             ; c = 0
.hcgm_lp:
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)       ; xn[c]
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 4)       ; gr[c]
    S_FMUL_I            R18, R17, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(1, 4)
    S_FADD_I            R18, R18, F32_ONE, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(1, 4)
    S_FFMA_R            R20, R16, R18, R20, CTRL_WAIT(3, 6)
    S_IMAD_WIDE_U32_I   R4, R15, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R21, 4, CTRL_YLD(13)
    S_BRA               .hcgm_lp, PRED_P0, CTRL_ALU(5)

    S_FMUL_I            R20, R20, 0x3e800000, CTRL_ALU(6) ; * 0.25f
    S_STG_E             R8, 0, R20, CTRL_ALU(6)
    FINISH

; ============================================================================
; 4b. k_hc_gate_mean_unfused
;     Exact bitwise match to llama.cpp qwen4exp.cpp il == -1 (output head):
;     unfused g[c] = FMUL(xn[c], sigmoid(gr[c])), (((g0+g1)+g2)+g3) * 0.25f.
;     grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
; ============================================================================
KERNEL k_hc_gate_mean_unfused
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; xn_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; gr_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R13, R2, 2, CTRL_WAIT(4, 6)     ; b * 4
    S_IMAD_R            R13, R13, R10, R12, CTRL_ALU(6) ; b*4*dim + d
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)     ; xn_ptr
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)     ; gr_ptr
    S_IMAD_R            R14, R2, R10, R12, CTRL_ALU(6)  ; b*dim + d
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)     ; out_ptr
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)        ; stride = dim * 4

    %assign _c 0
    %rep 4
        S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)
        S_LDG_E             R17, R6, 0, CTRL_WR(1, 4)
        S_FMUL_I            R18, R17, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
        S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(1, 4)
        S_FADD_I            R18, R18, F32_ONE, CTRL_WAIT(2, 6)
        S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(1, 4)
        %if _c == 0
            S_FMUL_R        R20, R16, R18, CTRL_WAIT(3, 6)
        %else
            S_FMUL_R        R18, R16, R18, CTRL_WAIT(3, 6)
            S_FADD_R        R20, R20, R18, CTRL_ALU(6)
        %endif
        %if _c < 3
            S_IMAD_WIDE_U32_I R4, R15, 1, R4, CTRL_ALU(1)
            S_IMAD_WIDE_U32_I R6, R15, 1, R6, CTRL_ALU(4)
        %endif
        %assign _c (_c + 1)
    %endrep

    S_FMUL_I            R20, R20, 0x3e800000, CTRL_ALU(6) ; * 0.25f
    S_STG_E             R8, 0, R20, CTRL_ALU(6)
    FINISH

; ============================================================================
; 5. k_hc_write
;    R[b, c, d] += blk_out[b, d] * (2.0 * sigmoid(inject[b, c] * 0.25))
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 R_va           (in-place [batch, 4*dim])
;    c0[0x168] u64 bo_va          ([batch, dim])
;    c0[0x170] u64 inj_va         ([batch, 4])
;    c0[0x178] u32 dim
; ============================================================================
KERNEL k_hc_write
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; R_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; bo_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; inj_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)     ; bo_ptr
    S_IMAD_WIDE_U32_I   R8, R2, 16, R8, CTRL_ALU(1)     ; inj_ptr[b]
    S_SHL_I             R14, R2, 2, CTRL_ALU(6)         ; b * 4
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)     ; R_ptr[b,0,d]
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)        ; stride = dim * 4

    S_LDG_E             R24, R6, 0, CTRL_WR(0, 1)       ; bo (bar 0)
    S_LDG_E_128         R16, R8, 0, CTRL_WR(1, 4)       ; inj[0..3] (bar 1)

    ; w[c] = 2.0 * sigmoid(inj[c] * 0.25) for c=0..3
    %assign _c 0
    %rep 4
        %if _c == 0
            S_FMUL_I    R20, (R16+_c), 0xbe800000, CTRL_WAIT(2, 6) ; -0.25 * inj -> wait bar 1
        %else
            S_FMUL_I    R20, (R16+_c), 0xbe800000, CTRL_ALU(6)
        %endif
        S_FMUL_I        R20, R20, F32_LOG2E, CTRL_ALU(6)
        S_MUFU          MUFU_EX2, R20, R20, CTRL_WR(2, 4)
        S_FADD_I        R20, R20, F32_ONE, CTRL_WAIT(4, 6)
        S_MUFU          MUFU_RCP, R20, R20, CTRL_WR(2, 4)
        S_FMUL_I        R20, R20, 0x40000000, CTRL_WAIT(4, 6) ; 2.0 * sigmoid
        S_LDG_E         R25, R4, 0, CTRL_WR(3, 4)
%ifdef GSQ_MMQ
        ; CUDA's fused HC post combines the residual in one rounding.
        %if _c == 0
            S_FFMA_R    R25,R24,R20,R25,CTRL_WAIT(9,6)
        %else
            S_FFMA_R    R25,R24,R20,R25,CTRL_WAIT(8,6)
        %endif
%else
        %if _c == 0
            S_FMUL_R    R21, R24, R20, CTRL_WAIT(1, 6)  ; wait bar 0 (bo)
        %else
            S_FMUL_R    R21, R24, R20, CTRL_ALU(6)
        %endif
        S_FADD_R        R25, R25, R21, CTRL_WAIT(8, 6)  ; wait bar 3 (R)
%endif
        S_STG_E         R4, 0, R25, CTRL_RD(5, 2)
        %if _c < 3
            S_IMAD_WIDE_U32_I R4, R15, 1, R4, CTRL_WAIT(32, 6)
        %endif
        %assign _c _c+1
    %endrep
    FINISH

; ============================================================================
; 6. k_ple_gate_bcast
;    For each (b, c):
;      s = dot(key[b,c], qry[b,c]) * inv_sqrt_dim
;      g = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
;      gated[b, c, d] = val[b, d] * g
;    grid = (4, batch, 1), block = 256, regs = 48, shmem = 0x400
;    c0[0x160] u64 key_va         ([batch, 4*dim])
;    c0[0x168] u64 qry_va         ([batch, 4*dim])
;    c0[0x170] u64 val_va         ([batch, dim])
;    c0[0x178] u64 gated_va       ([batch, 4*dim])
;    c0[0x180] u32 dim            (multiple of 4; 2048 for Qwen4-35B-A3B)
;    c0[0x184] f32 inv_sqrt_dim   (1 / sqrt(dim))
; ============================================================================
KERNEL k_ple_gate_bcast
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; c (0..3)
    S_S2R               R38, SR_CTAID_Y, CTRL_WR(2, 1)  ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; key_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; qry_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; val_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)         ; gated_va
    S_MOV_C0            R25, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x184, CTRL_ALU(4)         ; inv_sqrt_dim

    ; stream_idx = b * 4 + c
    S_IMAD_I            R39, R38, 4, R1, CTRL_WAIT(6, 6)
    S_IMAD_R            R14, R39, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)   ; key_base
    S_IMAD_WIDE_U32_I   R6,  R14, 4, R6,  CTRL_ALU(1)   ; qry_base
    S_IMAD_WIDE_U32_I   R24, R14, 4, R24, CTRL_ALU(1)   ; gated_base
    S_IMAD_R            R14, R38, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(4)   ; val_base

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_SHL_I             R15, R0, 2, CTRL_ALU(1)         ; tid * 4
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(4)

%ifdef GSQ_MMQ
    ; PLE materializes key*query before SUM_ROWS. Emulate the two halves
    ; of its 512-thread CTA without changing our launch geometry.
    S_ISETP_U32_I CMP_NE,P3,R10,2048,CTRL_YLD(13)
    S_BRA .pg_dot_lp,PRED_P3
    S_MOV_C0 R39,0x188,ALU
    S_ISETP_U32_I CMP_GE,P3,R39,41,CTRL_YLD(13)
    S_BRA .pg_wide,PRED_P3
    ADDR R40,R4,R0,4
    ADDR R42,R6,R0,4
    %assign i 0
    %rep 8
        S_LDG_E (R12+i),R40,1024*i,CTRL_WR(1,1)
        S_LDG_E (R26+i),R42,1024*i,CTRL_WR(2,2)
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(6,1)
    %assign i 0
    %rep 8
        S_FMUL_R (R12+i),(R12+i),(R26+i),CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 2
    %rep 3
        S_FADD_R R12,R12,(R12+i),CTRL_ALU(1)
        S_FADD_R R13,R13,(R13+i),CTRL_ALU(3)
        %assign i i+2
    %endrep
    REDUCE R12,R14,S_FADD_R
    REDUCE R13,R14,S_FADD_R
    S_FADD_R R13,R13,R12,CTRL_ALU(4)
    S_ISETP_U32_I CMP_EQ,P0,R2,0,CTRL_YLD(13)
    S_SHL_I R14,R3,2,ALU
    S_STS R14,0,R13,CTRL_RD(3,2),PRED_P0
    S_BAR_SYNC CTRL_WAIT(8,6)
    S_LOP3_I R14,R2,7,LOP3_AND,ALU
    S_SHL_I R14,R14,2,ALU
    S_LDS R13,R14,0,WRITE0
    S_NOP READY
    %assign _d 4
    %rep 3
        S_SHFL_BFLY R14,R13,_d,WRITE0
        S_FADD_R R13,R13,R14,READY
        %assign _d _d/2
    %endrep
    S_BRA .pg_scale,PRED_PT
.pg_wide:
    ; 4*B >= 2*82 rows: CUDA switches to a 128-thread CTA and
    ; eight partials, each spanning the two halves of a 2048 row.
    S_LOP3_I R39,R0,127,LOP3_AND,ALU
    ADDR R40,R4,R39,4
    ADDR R42,R6,R39,4
    S_MOV_I R13,0,ALU
    %assign i 0
    %rep 8
        S_LDG_E R16,R40,512*i,CTRL_WR(0,1)
        S_LDG_E R17,R42,512*i,CTRL_WR(0,1)
        S_LDG_E R18,R40,512*i+4096,CTRL_WR(0,1)
        S_LDG_E R19,R42,512*i+4096,CTRL_WR(0,2)
        S_FMUL_R R16,R16,R17,READY
        S_FMUL_R R18,R18,R19,ALU
        S_FADD_R R16,R16,R18,ALU
        S_FADD_R R13,R13,R16,ALU
        %assign i i+1
    %endrep
    REDUCE R13,R14,S_FADD_R
    S_ISETP_U32_I CMP_EQ,P0,R2,0,CTRL_YLD(13)
    S_SHL_I R14,R3,2,ALU
    S_STS R14,0,R13,CTRL_RD(3,2),PRED_P0
    S_BAR_SYNC CTRL_WAIT(8,6)
    S_LOP3_I R14,R2,3,LOP3_AND,ALU
    S_SHL_I R14,R14,2,ALU
    S_LDS R13,R14,0,WRITE0
    S_NOP READY
    S_SHFL_BFLY R14,R13,2,WRITE0
    S_FADD_R R13,R13,R14,READY
    S_SHFL_BFLY R14,R13,1,WRITE0
    S_FADD_R R13,R13,R14,READY
    S_BRA .pg_scale,PRED_PT
%endif
.pg_dot_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .pg_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 1)      ; key[4]
    S_LDG_E_128         R20, R34, 0, CTRL_WR(2, 2)      ; qry[4]
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(2)
    S_FFMA_R            R13, R16, R20, R13, CTRL_WAIT(6, 4)
    S_FFMA_R            R13, R17, R21, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R22, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R19, R23, R13, CTRL_ALU(4)
    S_BRA               .pg_dot_lp, PRED_PT, CTRL_ALU(5)

.pg_reduce:
%include "stream_sum.inc"
.pg_scale:
    S_FMUL_R            R13, R13, R11, CTRL_ALU(6)      ; s = dot * inv_sqrt_dim

%include "ple_sigmoid.inc"

    ; gated[stream_idx, d] = val[b, d] * g
    S_SHL_I             R15, R0, 2, CTRL_WAIT(1, 6)
.pg_wr_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .pg_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R8,  CTRL_WAIT(8, 1) ; val (last trip's STG read R16/R34)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R24, CTRL_ALU(6)   ; gated
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(2)
    S_FMUL_R            R16, R16, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R28, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R28, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R28, CTRL_ALU(4)
    S_STG_E_128         R34, 0, R16, CTRL_RD(3, 6)
    S_BRA               .pg_wr_lp, PRED_PT, CTRL_ALU(5)
.pg_done:
    FINISH

%ifdef Q4_WIDE_PLE
%ifdef SASS_SM120
    %error "Q4_WIDE_PLE requires SM86"
%endif
%include "ple_rows.inc"
%endif

; ============================================================================
; 7. k_ple_conv_add
;    Causal dilated depthwise conv (kern=4, dil=3, nhist=9) + SiLU + add3 + shift hist
;    Processes full batch sequentially per channel in registers (1 load + 1 store of hist!).
;    grid = ((hc_dim + 255) / 256, 1, 1), block = 256, regs = 48, shmem = 0x400
;    c0[0x160] u64 R_va           (in-place [batch, hc_dim])
;    c0[0x168] u64 gated_va       ([batch, hc_dim])
;    c0[0x170] u64 norm_va        ([batch, hc_dim])
;    c0[0x178] u64 hist_va        ([hc_dim, 9], row-fastest: hist[ch*9 + r])
;    c0[0x180] u64 kw_va          ([hc_dim, 4] f16/bf16: kw[ch*4 + k])
;    c0[0x188] u32 hc_dim         (8192)
;    c0[0x18c] u32 batch
;    c0[0x190] u32 GGML tap type  (1 = F16, 30 = BF16)
; ============================================================================
KERNEL k_ple_conv_add
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; R_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; gated_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; norm_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; hist_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; kw_f16_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)         ; hc_dim
    S_MOV_C0            R15, 0x18c, CTRL_ALU(4)         ; batch

    S_IMAD_I            R2, R1, 256, R0, CTRL_WAIT(3, 6) ; ch
    S_ISETP_U32_R       CMP_GE, P0, R2, R14, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Advance pointers to channel ch
    S_IMAD_WIDE_U32_I   R4,  R2, 4,  R4,  CTRL_ALU(1)   ; R[0, ch]
    S_IMAD_WIDE_U32_I   R6,  R2, 4,  R6,  CTRL_ALU(1)   ; gated[0, ch]
    S_IMAD_WIDE_U32_I   R8,  R2, 4,  R8,  CTRL_ALU(1)   ; norm[0, ch]
    S_IMAD_WIDE_U32_I   R10, R2, 36, R10, CTRL_ALU(1)   ; hist[ch*9] (9*4=36B)
    S_IMAD_WIDE_U32_I   R12, R2, 8,  R12, CTRL_ALU(6)   ; kw_f16[ch*4] (4*2=8B)

    S_MOV_C0            R39, 0x190, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R39, 30, CTRL_YLD(13)
    ; Load 4 taps -> R16..R19 (f32)
    S_LDG_E_64          R30, R12, 0, CTRL_WR(0, 1)      ; R30=w0|w1, R31=w2|w3
    ; Load 9 history floats -> R20..R28
    S_LDG_E             R20, R10, 0,  CTRL_WR(1, 1)
    S_LDG_E             R21, R10, 4,  CTRL_WR(1, 1)
    S_LDG_E             R22, R10, 8,  CTRL_WR(1, 1)
    S_LDG_E             R23, R10, 12, CTRL_WR(1, 1)
    S_LDG_E             R24, R10, 16, CTRL_WR(1, 1)
    S_LDG_E             R25, R10, 20, CTRL_WR(1, 1)
    S_LDG_E             R26, R10, 24, CTRL_WR(1, 1)
    S_LDG_E             R27, R10, 28, CTRL_WR(1, 1)
    S_LDG_E             R28, R10, 32, CTRL_WR(1, 2)

    S_F16_TO_F32_H0     R16, R30, CTRL_WAIT(1, 1)       ; w0
    S_F16_TO_F32_H1     R17, R30, CTRL_ALU(1)           ; w1
    S_F16_TO_F32_H0     R18, R31, CTRL_ALU(1)           ; w2
    S_F16_TO_F32_H1     R19, R31, CTRL_ALU(1)           ; w3
    S_SHL_I             R36, R14, 2, CTRL_ALU(1)        ; row_stride_bytes = hc_dim * 4
    S_MOV_I             R37, 0, CTRL_WAIT(2, 4)         ; b = 0, wait bar 1 (hist)
    ; BF16 is the high half of FP32, not an IEEE half.
    S_SHL_I             R16, R30, 16, CTRL_ALU(1), PRED_P1
    S_LOP3_I            R17, R30, 0xffff0000, LOP3_AND, CTRL_ALU(1), PRED_P1
    S_SHL_I             R18, R31, 16, CTRL_ALU(1), PRED_P1
    S_LOP3_I            R19, R31, 0xffff0000, LOP3_AND, CTRL_ALU(6), PRED_P1
%ifdef GSQ_MMQ
    ; Batched im2col + BF16 matmul rounds the normalized RHS, including
    ; samples from previous chunks. Keep the actual history in FP32.
    S_ISETP_U32_I       CMP_GT, P2, R15, 8, CTRL_YLD(13)
    S_MOV_I             R38, 0, CTRL_ALU(1)
    S_MOV_I             R38, 1, CTRL_ALU(6), PRED_P1
    S_MOV_I             R38, 0, CTRL_ALU(6), PRED_NP2
    S_ISETP_U32_I       CMP_EQ, P2, R38, 1, CTRL_YLD(13)
    S_MOV_C0            R39, 0x194, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R39, 0, CTRL_YLD(13)
%endif

.pc_lp:
    S_LDG_E             R29, R8, 0, CTRL_WR(0, 1)       ; h9 = norm[b, ch]
    S_LDG_E             R32, R6, 0, CTRL_WR(1, 1)       ; g  = gated[b, ch]
    S_LDG_E             R33, R4, 0, CTRL_WR(2, 2)       ; r  = R[b, ch]

    ; acc = w0*h0 + w1*h3 + w2*h6 + w3*h9
%ifdef GSQ_MMQ
    S_NOP CTRL_WAIT(1,1)
    %assign tap 0
    %rep 4
        S_SHF_R_U32_I (R40+tap),(R20+3*tap),16,CTRL_ALU(1)
        %assign tap tap+1
    %endrep
    %assign tap 0
    %rep 4
        S_LOP3_I (R40+tap),(R40+tap),1,LOP3_AND,CTRL_ALU(1)
        %assign tap tap+1
    %endrep
    %assign tap 0
    %rep 4
        S_IADD3_I (R40+tap),(R20+3*tap),32767,(R40+tap),CTRL_ALU(2)
        %assign tap tap+1
    %endrep
    %assign tap 0
    %rep 4
        S_LOP3_I (R40+tap),(R40+tap),0xffff0000,LOP3_AND,CTRL_ALU(1)
        S_MOV_R (R40+tap),(R20+3*tap),CTRL_ALU(2),PRED_NP2
        %assign tap tap+1
    %endrep
    S_FMUL_R R34,R16,R40,CTRL_ALU(1)
    S_FMUL_R R35,R18,R42,CTRL_ALU(1),PRED_NP3
    S_FMUL_R R35,R17,R41,CTRL_ALU(4),PRED_P3
    S_FFMA_R R34,R17,R41,R34,CTRL_ALU(1),PRED_NP3
    S_FFMA_R R34,R18,R42,R34,CTRL_ALU(1),PRED_P3
    S_FFMA_R R35,R19,R43,R35,CTRL_ALU(6)
    S_FADD_R R34,R34,R35,CTRL_ALU(6)
%else
    S_FMUL_R            R34, R16, R20, CTRL_ALU(4)
    S_FFMA_R            R34, R17, R23, R34, CTRL_ALU(4)
    S_FFMA_R            R34, R18, R26, R34, CTRL_ALU(4)
    S_FFMA_R            R34, R19, R29, R34, CTRL_WAIT(1, 6) ; wait bar 0 (h9)
%endif

    ; silu(acc) = acc * sigmoid(acc)
    S_FMUL_I            R35, R34, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(3, 4)
    S_FADD_I            R35, R35, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R35, R35, CTRL_WR(3, 4)
    S_FMUL_R            R34, R34, R35, CTRL_WAIT(8, 6)  ; conv

    ; R[b, ch] = r + g + conv
%ifdef GSQ_MMQ
    S_FADD_R            R32, R32, R34, CTRL_WAIT(6, 6)
    S_FADD_R            R33, R33, R32, CTRL_ALU(6)
%else
    S_FADD_R            R33, R33, R32, CTRL_WAIT(6, 6)  ; wait bars 1+2 (g, r)
    S_FADD_R            R33, R33, R34, CTRL_ALU(6)
%endif
    S_STG_E             R4, 0, R33, CTRL_RD(5, 2)

    ; Shift history in registers: h0..h7 <- h1..h8, h8 <- h9
    S_MOV_R             R20, R21, CTRL_ALU(1)
    S_MOV_R             R21, R22, CTRL_ALU(1)
    S_MOV_R             R22, R23, CTRL_ALU(1)
    S_MOV_R             R23, R24, CTRL_ALU(1)
    S_MOV_R             R24, R25, CTRL_ALU(1)
    S_MOV_R             R25, R26, CTRL_ALU(1)
    S_MOV_R             R26, R27, CTRL_ALU(1)
    S_MOV_R             R27, R28, CTRL_ALU(1)
    S_MOV_R             R28, R29, CTRL_ALU(1)

    S_IMAD_WIDE_U32_I   R4, R36, 1, R4, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R6, R36, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R36, 1, R8, CTRL_ALU(1)
    S_IADD3_I           R37, R37, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R37, R15, CTRL_YLD(13)
    S_BRA               .pc_lp, PRED_P0, CTRL_ALU(5)

    ; Write back updated 9 history floats
    S_STG_E             R10, 0,  R20, CTRL_ALU(1)
    S_STG_E             R10, 4,  R21, CTRL_ALU(1)
    S_STG_E             R10, 8,  R22, CTRL_ALU(1)
    S_STG_E             R10, 12, R23, CTRL_ALU(1)
    S_STG_E             R10, 16, R24, CTRL_ALU(1)
    S_STG_E             R10, 20, R25, CTRL_ALU(1)
    S_STG_E             R10, 24, R26, CTRL_ALU(1)
    S_STG_E             R10, 28, R27, CTRL_ALU(1)
    S_STG_E             R10, 32, R28, CTRL_ALU(6)
    FINISH

; ============================================================================
; 8. k_moe_gate_up_swiglu_iq4xs
;    High-throughput 4-warp/CTA fused IQ4_XS Gate+Up+SwiGLU for MoE experts!
;    Reads x ONCE per warp for both Gate and Up projections.
;    IQ4_XS block (256 elems = 136 bytes):
;      +0: d (fp16), +2: scales_h (u16), +4: scales_l (u32), +8: qs (128B)
;      8 sub-blocks of 32 elems (ib=0..7):
;        ls = ((sl >> (4*ib)) & 15) | (((sh >> (2*ib)) & 3) << 4)
;        dl = d * (float)(ls - 32)
;        lane 0..15 -> low nibble of qs[16*ib + lane], lane 16..31 -> high nibble of qs[16*ib + lane-16]
;    grid = ((N + 3) / 4, topk, batch), block = 128, regs = 64, shmem = 0x400
;    Same ABI as k_moe_gate_up_swiglu_q4k:
;      c0[0x160] u64 w_gate_va
;      c0[0x168] u64 w_up_va
;      c0[0x170] u64 x_va
;      c0[0x178] u64 y_va
;      c0[0x180] u64 ids_va
;      c0[0x188] u32 N (ffwidth)
;      c0[0x18c] u32 K (dim, mult of 256)
;      c0[0x190] u32 row_stride ((K / 256) * 136)
;      c0[0x194] u32 topk
; ============================================================================
KERNEL k_moe_gate_up_swiglu_iq4xs
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)  ; rank (0..topk-1)
    S_S2R               R3,  SR_CTAID_Z, CTRL_WR(3, 1)  ; tok (0..batch-1)

    ; Initialize 16-entry float kvalues_iq4nl LUT in SMEM[0..63]
    S_NOP               CTRL_WAIT(1, 1)                 ; wait R0 (tid)
    EMIT_INIT_IQ4NL_SMEM

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; w_gate_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; w_up_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R40, 0x178, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R41, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x180, CTRL_ALU(1)         ; ids_va
    S_MOV_C0            R43, 0x184, CTRL_ALU(1)
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)         ; K
    S_MOV_C0            R46, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x194, CTRL_ALU(4)         ; topk

    ; warp = tid >> 5, lane = tid & 31, row = cta_x*4 + warp
    S_SHF_R_U32_I       R12, R0, 5, CTRL_WAIT(14, 1)    ; wait bars 1..3
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R12, CTRL_ALU(6)     ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R44, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Load expert id = ids[tok * topk + rank]
    S_IMAD_R            R13, R3, R47, R2, CTRL_ALU(6)   ; slot = tok*topk + rank
    S_IMAD_WIDE_U32_I   R42, R13, 4, R42, CTRL_ALU(6)
    S_LDG_E             R14, R42, 0, CTRL_WR(0, 1)      ; eid (bar 0)

    ; y_ptr = y_va + (slot * N + row) * 4
    S_IMAD_R            R15, R13, R44, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R15, 4, R40, CTRL_ALU(1)

    ; x_ptr = x_va + (tok * K + lane) * 4
    S_IMAD_R            R15, R3, R45, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)

    ; Persistent lane helpers: R48 = lane & 15, P1 = (lane >= 16)
    S_LOP3_I            R48, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P1, R0, 16, CTRL_ALU(1)
    S_MOV_I             R49, 136, CTRL_ALU(1)           ; IQ4_XS block bytes
    S_MOV_I             R50, 1024, CTRL_ALU(1)          ; 256 floats = 1024 bytes

    ; w_gate_ptr & w_up_ptr = base + (eid * N + row) * row_stride
    S_IMAD_R            R14, R14, R44, R1, CTRL_WAIT(1, 6) ; wait bar 0 (eid)
    S_IMAD_WIDE_U32_R   R4, R14, R46, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R14, R46, R6, CTRL_ALU(4)

    S_MOV_I             R28, F32_ZERO, CTRL_ALU(1)      ; acc_gate
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)      ; acc_up
    S_MOV_I             R51, 0, CTRL_ALU(4)             ; k = 0

%assign Q4_IQ_PIPELINE 0
%ifdef SASS_SM120
%ifdef PP_Q4_IQ
    %assign Q4_IQ_PIPELINE 1
%endif
%endif
%if Q4_IQ_PIPELINE
    S_IADD3_I           R56, R48, 8, RZ, CTRL_ALU(1)    ; invariant qs lane offset
    S_MOV_I             R15, 0x4b000000, CTRL_ALU(1)   ; exact scale conversion bias

    ; Four slots per warp. Refill each slot for ib+4 after both FFMAs read x.
    ; Each slot has its own LDG barrier (1..4); LDS uses 0 and 5.
    %macro IQ4GU_LOAD 2
        S_LDG_E         (57 + %1), R8,  (%2)*128, CTRL_WR(1 + %1, 2)
        S_LDG_E_U8      (32 + %1), R52, (%2)*16,  CTRL_WR(1 + %1, 2)
        S_LDG_E_U8      (36 + %1), R54, (%2)*16,  CTRL_WR(1 + %1, 2)
    %endmacro

.iq4gu_blk:
    ; Keep the original 4-byte alignment. H0 is d; H1 holds scales_h.
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 2)
    S_LDG_E             R17, R4, 4, CTRL_WR(0, 2)
    S_LDG_E             R20, R6, 0, CTRL_WR(0, 2)
    S_LDG_E             R21, R6, 4, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R52, R56, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R56, 1, R6, CTRL_ALU(3)
    %assign _j 0
    %rep 4
        IQ4GU_LOAD _j, _j
        %assign _j _j+1
    %endrep
    S_F16_TO_F32_H0     R18, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R19, R20, CTRL_ALU(1)

    %assign _ib 0
    %rep 8
        %assign _j (_ib & 3)
        S_NOP               CTRL_WAIT(2 << _j, 1)       ; x and both qs for this slot
        ; Interleave nibble addressing and scale extraction. Shift the packed
        ; header's bits 16+2*ib directly into bits 4:5 of the mantissa.
        S_SHF_R_U32_I       (32 + _j), (32 + _j), 4, CTRL_ALU(1), PRED_P1
        S_SHF_R_U32_I       (36 + _j), (36 + _j), 4, CTRL_ALU(1), PRED_P1
        S_SHF_R_U32_I       R10, R16, 12+2*_ib, CTRL_ALU(1)
        S_SHF_R_U32_I       R11, R20, 12+2*_ib, CTRL_ALU(2)
        S_LOP3_I            R23, (32 + _j), 15, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I            R24, (36 + _j), 15, LOP3_AND, CTRL_ALU(1)
        S_SHF_R_U32_I       R12, R17, 4*_ib, CTRL_ALU(1)
        S_SHF_R_U32_I       R13, R21, 4*_ib, CTRL_ALU(2)
        S_SHL_I             R23, R23, 2, CTRL_ALU(1)
        S_SHL_I             R24, R24, 2, CTRL_ALU(1)
        S_LOP3_3I           R25, R12, 15, R15, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I           R26, R13, 15, R15, LOP3_AB_OR_C, CTRL_ALU(2)
        S_LDS               R30, R23, 0, CTRL_WR(0, 2)
        S_LDS               R31, R24, 0, CTRL_WR(5, 2)
        S_LOP3_3I           R25, R10, 0x30, R25, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I           R26, R11, 0x30, R26, LOP3_AB_OR_C, CTRL_ALU(4)
        S_FADD_I            R25, R25, 0xcb000020, CTRL_ALU(1)
        S_FADD_I            R26, R26, 0xcb000020, CTRL_ALU(3)
        S_FMUL_R            R25, R25, R18, CTRL_ALU(1)
        S_FMUL_R            R26, R26, R19, CTRL_ALU(3)
        S_FMUL_R            R30, R30, R25, CTRL_WAIT(1, 1)
        S_FMUL_R            R31, R31, R26, CTRL_WAIT(32, 3)
        S_FFMA_R            R28, R30, (57 + _j), R28, CTRL_ALU(1)
        S_FFMA_R            R29, R31, (57 + _j), R29, CTRL_ALU(1)
        %if _ib < 4
            IQ4GU_LOAD _j, _ib+4
        %endif
        %assign _ib _ib+1
    %endrep
    %unmacro IQ4GU_LOAD 2
%else
.iq4gu_blk:
    ; Load headers of Gate (R4) and Up (R6) super-blocks (136 B each)
    S_LDG_E_U16         R16, R4, 0, CTRL_WR(0, 1)       ; g_d (fp16)
    S_LDG_E_U16         R17, R4, 2, CTRL_WR(0, 1)       ; g_sh (u16)
    S_LDG_E             R18, R4, 4, CTRL_WR(0, 1)       ; g_sl (u32)
    S_LDG_E_U16         R19, R6, 0, CTRL_WR(1, 1)       ; u_d (fp16)
    S_LDG_E_U16         R20, R6, 2, CTRL_WR(1, 1)       ; u_sh (u16)
    S_LDG_E             R21, R6, 4, CTRL_WR(1, 2)       ; u_sl (u32)

    ; Lane qs pointers: R52 = R4 + 8 + (lane&15), R54 = R6 + 8 + (lane&15)
    S_IADD3_I           R56, R48, 8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R56, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R56, 1, R6, CTRL_ALU(2)

    S_F16_TO_F32_H0     R16, R16, CTRL_WAIT(1, 1)       ; g_d f32
    S_F16_TO_F32_H0     R19, R19, CTRL_WAIT(2, 4)       ; u_d f32

    ; Process 8 sub-blocks in 2 waves of 4 (batch-issue 12 LDGs per wave to hide VRAM latency!)
    %assign _half 0
    %rep 2
        %assign _base (_half * 4)
        %assign _j 0
        %rep 4
            %assign _ib (_base + _j)
            S_LDG_E     (57 + _j), R8,  _ib*128, CTRL_WR(2, 1)
            S_LDG_E_U8  (32 + _j), R52, _ib*16,  CTRL_WR(3, 1)
            S_LDG_E_U8  (36 + _j), R54, _ib*16,  CTRL_WR(4, 1)
            %assign _j _j+1
        %endrep

        %assign _j 0
        %rep 4
            %assign _ib (_base + _j)
            ; Compute g_ls = ((g_sl >> 4*ib) & 15) | (((g_sh >> 2*ib) & 3) << 4)
            %if _ib == 0
                S_LOP3_I    R25, R18, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R26, R17, 3,  LOP3_AND, CTRL_ALU(6)
            %else
                S_SHF_R_U32_I R25, R18, _ib*4, CTRL_ALU(1)
                S_SHF_R_U32_I R26, R17, _ib*2, CTRL_ALU(6)
                S_LOP3_I    R25, R25, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R26, R26, 3,  LOP3_AND, CTRL_ALU(6)
            %endif
            S_SHL_I         R26, R26, 4, CTRL_ALU(6)
            S_LOP3_R        R25, R25, R26, LOP3_OR, CTRL_ALU(6)
            ; Exact float(ls - 32) without XU pipe: (0x4b000000 | ls) + (-8388640.0f)
            S_LOP3_I        R25, R25, 0x4b000000, LOP3_OR, CTRL_ALU(6)
            S_FADD_I        R25, R25, 0xcb000020, CTRL_ALU(1)

            ; Compute u_ls = ((u_sl >> 4*ib) & 15) | (((u_sh >> 2*ib) & 3) << 4)
            %if _ib == 0
                S_LOP3_I    R26, R21, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R27, R20, 3,  LOP3_AND, CTRL_ALU(6)
            %else
                S_SHF_R_U32_I R26, R21, _ib*4, CTRL_ALU(1)
                S_SHF_R_U32_I R27, R20, _ib*2, CTRL_ALU(6)
                S_LOP3_I    R26, R26, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R27, R27, 3,  LOP3_AND, CTRL_ALU(6)
            %endif
            S_SHL_I         R27, R27, 4, CTRL_ALU(6)
            S_LOP3_R        R26, R26, R27, LOP3_OR, CTRL_ALU(6)
            S_LOP3_I        R26, R26, 0x4b000000, LOP3_OR, CTRL_ALU(6)
            S_FADD_I        R26, R26, 0xcb000020, CTRL_ALU(6)

            ; Decode nibbles -> SMEM LUT byte offset (code * 4); wait bars 3+4 once per wave
            %if _j == 0
                S_NOP       CTRL_WAIT(24, 1)
            %endif
            S_SHF_R_U32_I   (32 + _j), (32 + _j), 4, CTRL_ALU(1), PRED_P1
            S_SHF_R_U32_I   (36 + _j), (36 + _j), 4, CTRL_ALU(6), PRED_P1
            S_LOP3_I        R23, (32 + _j), 15, LOP3_AND, CTRL_ALU(1)
            S_LOP3_I        R24, (36 + _j), 15, LOP3_AND, CTRL_ALU(6)
            S_SHL_I         R23, R23, 2, CTRL_ALU(1)
            S_SHL_I         R24, R24, 2, CTRL_ALU(6)
            S_LDS           R30, R23, 0, CTRL_WR(0, 1)      ; kvalues[g_q] (bar 0)
            S_LDS           R31, R24, 0, CTRL_WR(5, 2)      ; kvalues[u_q] (bar 5)

            ; dl = d * (ls - 32), val = dl * kvalue, acc += val * x
            S_FMUL_R        R25, R25, R16, CTRL_ALU(1)      ; g_dl
            S_FMUL_R        R26, R26, R19, CTRL_ALU(6)      ; u_dl
            S_FMUL_R        R30, R30, R25, CTRL_WAIT(1, 1)  ; g_w (wait bar 0)
            S_FMUL_R        R31, R31, R26, CTRL_WAIT(32, 4) ; u_w (wait bar 5)
            S_FFMA_R        R28, R30, (57 + _j), R28, CTRL_WAIT((_j == 0) * 4, 1)
            S_FFMA_R        R29, R31, (57 + _j), R29, CTRL_ALU(4)
            %assign _j _j+1
        %endrep
        %assign _half _half+1
    %endrep
%endif
%undef Q4_IQ_PIPELINE

    S_IMAD_WIDE_U32_I   R4, R49, 1, R4, CTRL_ALU(1)     ; +136
    S_IMAD_WIDE_U32_I   R6, R49, 1, R6, CTRL_ALU(1)     ; +136
    S_IMAD_WIDE_U32_I   R8, R50, 1, R8, CTRL_ALU(1)     ; +1024
    S_IADD3_I           R51, R51, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R51, R45, CTRL_YLD(13)
    S_BRA               .iq4gu_blk, PRED_P0, CTRL_ALU(5)

    ; Warp reductions of R28 (gate) and R29 (up)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R28, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R21, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R28, R28, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R29, R29, R21, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; silu(gate) * up -> y_ptr
    S_FMUL_I            R20, R28, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(0, 4)
    S_FADD_I            R20, R20, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R20, R20, CTRL_WR(0, 4)
    S_FMUL_R            R28, R28, R20, CTRL_WAIT(1, 6)
    S_FMUL_R            R28, R28, R29, CTRL_ALU(6)
    S_STG_E             R40, 0, R28, CTRL_ALU(6)
    FINISH

%ifdef SASS_SM120 ; launched only by the SM120 host path
; ============================================================================
; 8b. k_moe_gate_up_swiglu_iq4xs_pairs
;    Same ABI, grid and block as k_moe_gate_up_swiglu_iq4xs, shmem = 0x900.
;    There a lane takes one weight of every sub-block, so all 32 lanes decode the
;    same eight scales. Here a lane takes eight weights of one sub-block: one
;    scale, one 32-bit word of codes, four table reads. The table maps a byte of
;    qs to the FP32 values of its two nibbles. The FP32 summation order differs.
;    Two block buffers: while one is computed, the next one loads.
; ============================================================================
%define IQ4_BLOCK_BYTES 136
%define IQ4_PAIRS 64            ; table offset, after the 16 code values
; %1 = buffer (0, 1), %2 = block offset, %3 = read barrier, %4 = predicate
%macro IQ4P_LOAD 4
    S_LDG_E_64  (16+16*%1), R4,  (%2*IQ4_BLOCK_BYTES), CTRL_WR_RD_WAIT((2*%1), %3, 0, 1), %4
    S_LDG_E_64  (18+16*%1), R6,  (%2*IQ4_BLOCK_BYTES), CTRL_WR_RD_WAIT((2*%1), %3, 0, 1), %4
    S_LDG_E     (20+16*%1), R12, (%2*IQ4_BLOCK_BYTES), CTRL_WR_RD_WAIT((2*%1), %3, 0, 1), %4
    S_LDG_E     (21+16*%1), R14, (%2*IQ4_BLOCK_BYTES), CTRL_WR_RD_WAIT((2*%1), %3, 0, 1), %4
    S_LDG_E_128 (24+16*%1), R8,  (%2*1024),      CTRL_WR_RD_WAIT((2*%1+1), %3, 0, 1), %4
    S_LDG_E_128 (28+16*%1), R8,  (%2*1024+64),   CTRL_WR_RD_WAIT((2*%1+1), %3, 0, 2), %4
%endmacro
; Add buffer %1 to R0 (gate) and R1 (up). Clobbers R22, R23, R38, R39, R48..63.
%macro IQ4P_BLOCK 1
    %assign _h (16+16*%1)
    %assign _x (24+16*%1)
    %assign _w 0
    %rep 2
        S_SHL_I         (48+8*_w), (_h+4+_w), 3, CTRL_WAIT((_w==0) << (2*%1), 1)
        S_SHF_R_U32_I   (50+8*_w), (_h+4+_w), 5,  CTRL_ALU(1)
        S_SHF_R_U32_I   (52+8*_w), (_h+4+_w), 13, CTRL_ALU(1)
        S_SHF_R_U32_I   (54+8*_w), (_h+4+_w), 21, CTRL_ALU(1)
        %assign _w _w+1
    %endrep
    ; Scale = d * (6-bit ls - 32)
    S_SHF_R_U32_R       R22, _h,     R10, CTRL_ALU(1)
    S_SHF_R_U32_R       R23, (_h+1), R11, CTRL_ALU(1)
    S_SHF_R_U32_R       R38, (_h+2), R10, CTRL_ALU(1)
    S_SHF_R_U32_R       R39, (_h+3), R11, CTRL_ALU(1)
    %assign _i 0
    %rep 8
        S_LOP3_I        (48+2*_i), (48+2*_i), 0x7f8, LOP3_AND, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_LOP3_I            R22, R22, 0x30, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R23, 15,   LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 0x30, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 15,   LOP3_AND, CTRL_ALU(1)
    %assign _i 0
    %rep 8
        S_LDS_64        (48+2*_i), (48+2*_i), IQ4_PAIRS, CTRL_WR(4, 1)
        %assign _i _i+1
    %endrep
    S_LOP3_3I           R22, R22, 0x4b000000, R23, 0xfe, CTRL_ALU(1)
    S_LOP3_3I           R38, R38, 0x4b000000, R39, 0xfe, CTRL_ALU(1)
    S_F16_TO_F32_H0     _h, _h, CTRL_ALU(1)
    S_F16_TO_F32_H0     (_h+2), (_h+2), CTRL_ALU(4)
    S_FADD_I            R22, R22, 0xcb000020, CTRL_ALU(1)
    S_FADD_I            R38, R38, 0xcb000020, CTRL_ALU(6)
    S_FMUL_R            _h, _h, R22, CTRL_ALU(1)
    S_FMUL_R            (_h+2), (_h+2), R38, CTRL_ALU(6)
    S_FMUL_R            R22, R48, _x,     CTRL_WAIT(16 | (2 << (2*%1)), 1)
    S_FMUL_R            R23, R49, (_x+4), CTRL_ALU(1)
    S_FMUL_R            R38, R56, _x,     CTRL_ALU(1)
    S_FMUL_R            R39, R57, (_x+4), CTRL_ALU(2)
    %assign _i 1
    %rep 3
        S_FFMA_R        R22, (48+2*_i), (_x+_i),   R22, CTRL_ALU(1)
        S_FFMA_R        R23, (49+2*_i), (_x+4+_i), R23, CTRL_ALU(1)
        S_FFMA_R        R38, (56+2*_i), (_x+_i),   R38, CTRL_ALU(1)
        S_FFMA_R        R39, (57+2*_i), (_x+4+_i), R39, CTRL_ALU(2+(_i==3)*3)
        %assign _i _i+1
    %endrep
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FFMA_R            R0, R22, _h,     R0, CTRL_ALU(1)
    S_FFMA_R            R1, R38, (_h+2), R1, CTRL_ALU(4)
%endmacro

KERNEL k_moe_gate_up_swiglu_iq4xs_pairs
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)  ; rank
    S_S2R               R3,  SR_CTAID_Z, CTRL_WR(3, 1)  ; tok
    S_NOP               CTRL_WAIT(15, 1)
    EMIT_INIT_IQ4NL_SMEM
    ; Thread t fills the table's entries t and t + 128.
    S_LOP3_I            R16, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R0, 4, CTRL_ALU(6)
    S_SHL_I             R16, R16, 2, CTRL_ALU(1)
    S_SHL_I             R17, R17, 2, CTRL_ALU(1)
    S_SHL_I             R22, R0, 3, CTRL_ALU(6)
    S_LDS               R18, R16, 0,  CTRL_WR(0, 2)
    S_LDS               R19, R17, 0,  CTRL_WR(0, 2)
    S_LDS               R21, R17, 32, CTRL_WR(0, 2)
    S_MOV_R             R20, R18, CTRL_WAIT(1, 6)
    S_STS_64            R22, IQ4_PAIRS,        R18, CTRL_RD(RB120(5), 2)
    S_STS_64            R22, (IQ4_PAIRS+1024), R20, CTRL_RD(RB120(5), 2)
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; w_gate_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; w_up_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R42, 0x180, CTRL_ALU(1)         ; ids_va
    S_MOV_C0            R43, 0x184, CTRL_ALU(1)
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)         ; K
    S_MOV_C0            R46, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x194, CTRL_ALU(4)         ; topk
    S_SHF_R_U32_I       R12, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IMAD_I            R1, R1, 4, R12, CTRL_ALU(6)     ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R44, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R13, R3, R47, R2, CTRL_ALU(6)   ; slot = tok*topk + rank
    S_IMAD_WIDE_U32_I   R42, R13, 4, R42, CTRL_ALU(6)
    S_LDG_E             R14, R42, 0, CTRL_WR(0, 1)      ; expert
    S_IMAD_R            R2, R13, R44, R1, CTRL_ALU(1)   ; output index
    S_SHF_R_U32_I       R16, R0, 2, CTRL_ALU(1)         ; sub-block
    S_LOP3_I            R17, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 16, RZ, CTRL_ALU(1)
    S_IMAD_R            R15, R3, R45, RZ, CTRL_ALU(6)
    S_IMAD_I            R17, R16, 128, R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R17, 1, R8, CTRL_ALU(1)     ; lane's first x
    S_SHL_I             R11, R16, 2, CTRL_ALU(1)        ; shift of the low scale bits
    S_IMAD_R            R14, R14, R44, R1, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_R   R4, R14, R46, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R14, R46, R6, CTRL_ALU(1)
    S_SHL_I             R10, R16, 1, CTRL_ALU(1)
    S_SHL_I             R17, R0, 2, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 12, RZ, CTRL_ALU(1)   ; shift of the high scale bits
    S_IADD3_I           R17, R17, 8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R17, 1, R4, CTRL_ALU(1)    ; lane's word of codes
    S_IMAD_WIDE_U32_I   R14, R17, 1, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R45, 8, CTRL_ALU(1)         ; blocks left
    S_ISETP_U32_I       CMP_NE, P3, R0, 0, CTRL_YLD(13)
    S_MOV_I             R0, F32_ZERO, CTRL_ALU(1)       ; acc_gate
    S_MOV_I             R1, F32_ZERO, CTRL_ALU(6)       ; acc_up
    IQ4P_LOAD 0, 0, 7, PRED_PT
.pair:
    S_ISETP_U32_I       CMP_GT, P1, R3, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R3, 2, CTRL_YLD(13)
    IQ4P_LOAD 1, 1, 7, PRED_P1
    IQ4P_BLOCK 0
    S_BRA               .sum, PRED_NP1, CTRL_ALU(5)
    IQ4P_LOAD 0, 2, RB120(5), PRED_P2
    IQ4P_BLOCK 1
    S_BRA               .sum, PRED_NP2, CTRL_ALU(5)
    ; Buffer 1 is consumed and the pending loads have read their pointers.
    S_MOV_I             R22, 1, CTRL_WAIT(WB120(32), 6)
    S_IMAD_WIDE_U32_I   R4,  R22, (2*IQ4_BLOCK_BYTES), R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R22, (2*IQ4_BLOCK_BYTES), R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R22, (2*IQ4_BLOCK_BYTES), R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R22, (2*IQ4_BLOCK_BYTES), R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R22, 2048, R8, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -2, RZ, CTRL_ALU(6)
    S_BRA               .pair, PRED_PT, CTRL_ALU(5)

.sum:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R0, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R21, R1, _d, CTRL_WR(1, 4)
        S_FADD_R        R0, R0, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R1, R1, R21, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_EXIT              PRED_P3, CTRL_ALU(5)
    S_MOV_C0            R4, 0x178, CTRL_WAIT(15, 1)          ; y_va
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_FMUL_I            R20, R0, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(6)
    S_FADD_I            R20, R20, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R20, R20, CTRL_WR(0, 4)
    S_FMUL_R            R0, R0, R20, CTRL_WAIT(1, 6)
    S_FMUL_R            R0, R0, R1, CTRL_ALU(6)
    S_STG_E             R4, 0, R0, CTRL_ALU(6)
    FINISH

%endif

; ============================================================================
; 9. k_mtp_eh_combine
;    For MTP input: R_out[b, c, d] = e2[b, d] + h2[b, c, d]
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 e2_va          ([batch, dim])
;    c0[0x168] u64 h2_va          ([batch, 4*dim])
;    c0[0x170] u64 out_va         ([batch, 4*dim])
;    c0[0x178] u32 dim
; ============================================================================
KERNEL k_mtp_eh_combine
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)       ; e2[b, d]

    S_SHL_I             R14, R2, 2, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)

    %assign _c 0
    %rep 4
        S_LDG_E         R17, R6, 0, CTRL_WR(1, 4)
        %if _c == 0
            S_FADD_R    R17, R17, R16, CTRL_WAIT(3, 6)
        %else
            S_FADD_R    R17, R17, R16, CTRL_WAIT(2, 6)
        %endif
        S_STG_E         R8, 0, R17, CTRL_RD(5, 2)
        %if _c < 3
            S_IMAD_WIDE_U32_I R6, R15, 1, R6, CTRL_ALU(1)
            S_IMAD_WIDE_U32_I R8, R15, 1, R8, CTRL_WAIT(32, 6)
        %endif
        %assign _c _c+1
    %endrep
    FINISH

; ============================================================================
; 10. k_rmsnorm_sigmoid_heads
;     Qwen4 GDN output norm: y = rms_norm(o, eps) * ssm_norm * sigmoid(z)
;     grid = (hvalue, T, 1), block = 128, regs = 32, shmem = 0x400
; ============================================================================
KERNEL k_rmsnorm_sigmoid_heads
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(4)

    S_IMAD_I            R14, R1, 128, R0, CTRL_WAIT(7, 6)
    S_IMAD_R            R14, R2, R12, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R0,  4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(6)

    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 1)
    S_LDG_E             R18, R8, 0, CTRL_WR(2, 1)

    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)

    ; Start sigmoid(z) = 1 / (1 + exp(-z))
    S_FMUL_I            R21, R18, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R21, R21, CTRL_WR(3, 1)

    ; RMSNorm over 128 elements (wait bar 0 = sout)
%ifdef GSQ_MMQ
    S_SHL_I R19,R19,4,CTRL_ALU(1)
    S_SHL_I R20,R0,2,CTRL_ALU(4)
    S_STS R20,0,R16,CTRL_RD_WAIT(4,1,2)
    S_BAR_SYNC CTRL_WAIT(16,6)
    S_LDS_128 R24,R19,0,CTRL_WR(4,2)
    S_FMUL_R R22,R25,R25,CTRL_WAIT(16,4)
    S_FFMA_R R22,R24,R24,R22,CTRL_ALU(4)
    S_FFMA_R R22,R26,R26,R22,CTRL_ALU(4)
    S_FFMA_R R22,R27,R27,R22,CTRL_ALU(4)
    REDUCE R22,R23,S_FADD_R
%else
    S_FMUL_R            R22, R16, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R23, R22, _d, CTRL_WR(4, 4)
        S_FADD_R        R22, R22, R23, CTRL_WAIT(16, 6)
        %assign _d (_d >> 1)
    %endrep
    S_STS               R20, 0, R22, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS read R22 (3.7)
    S_LDS_128           R24, RZ, 0, CTRL_WR(4, 4)
    S_FADD_R            R22, R24, R25, CTRL_WAIT(16, 1)
    S_FADD_R            R23, R26, R27, CTRL_ALU(4)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
%endif
    S_FFMA_I            R22, R22, 0x3c000000, R13, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R22, R22, CTRL_WR(4, 1)

    ; Finish sigmoid(z) = 1 / (1 + exp(-z)) (wait bar 3)
    S_FADD_I            R21, R21, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(3, 4)

    ; out = sout * inv_rms * w * sigmoid(z) (wait bars 1+3+4 = mask 26)
    S_FMUL_R            R16, R16, R22, CTRL_WAIT(26, 4)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R21, CTRL_ALU(6)
    S_STG_E             R10, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; 11. k_gemv_q5k_1w
;     Turbo 4-warp/CTA (1 warp/row, 2-stage software pipelined) Q5_K GEMV!
;     Reuses EMIT_Q5K_COMPUTE_STAGE from kernels_decode.asm.
;     grid = ((M + 3) / 4, batch, 1), block = 128, regs = 64, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K (mult of 256), c0[0x180] u32 row_stride, c0[0x184] u32 flags (bit0=add_res)
; ============================================================================
KERNEL k_gemv_q5k_1w
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R37, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)      ; warp = tid >> 5
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane = tid & 31
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)      ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    ; Weight pointers: R6 = w_hdr, R10 = w_hdr + 48 + lane*4, R42 = w_hdr + 16 + (lane&7)*4
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_SHL_I             R5, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R12, 1, R6, CTRL_ALU(2)

    ; X pointer: x_va + (tok * K + (lane>>3)*64 + (lane&7)*4) * 4
    S_IMAD_R            R12, R37, R3, RZ, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 1, R8, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_blocks = K / 256
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(6)

    ; Prologue: load Stage A (hdr->R12..15, qs->R30, qh->R31) + x (R16..23)
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

.q5_1w_lp:
    S_LDG_E_128         R48, R6,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R52, R10, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R53, R42, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2), PRED_P1
    EMIT_Q5K_COMPUTE_STAGE 12, 30, 31, 2, 0
    S_BRA               .q5_1w_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R31, R42, 0, CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1
    EMIT_Q5K_COMPUTE_STAGE 48, 52, 53, 4, 0
    S_BRA               .q5_1w_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .q5_1w_lp, PRED_PT, CTRL_ALU(5)

.q5_1w_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_WAIT(WB120(1), 1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_R            R12, R37, R2, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q5_1w_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q5_1w_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; 12. k_mtp_pack_eh
;     Pack [enorm(emb) (dim) | hnorm(R)[c] (dim)] into dst[b*4 + c, 2*dim]
;     so blk.40.nextn.eh_proj.weight (Q5_K, K=2*dim, N=dim) runs in ONE GEMV!
;     grid = ((dim + 255) / 256, 4, batch), block = 256, regs = 32, shmem = 0x400
;     c0[0x160] u64 emb_norm_va    ([batch, dim])
;     c0[0x168] u64 hid_norm_va    ([batch, 4*dim])
;     c0[0x170] u64 dst_va         ([batch*4, 2*dim])
;     c0[0x178] u32 dim
; ============================================================================
KERNEL k_mtp_pack_eh
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; c (0..3)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 1)   ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(15, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; emb_ptr = emb_va + (b * dim + d) * 4
    S_IMAD_R            R13, R3, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)
    ; stream = b * 4 + c
    S_IMAD_I            R14, R3, 4, R2, CTRL_ALU(6)
    ; hid_ptr = hid_va + (stream * dim + d) * 4
    S_IMAD_R            R15, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(1)
    ; dst_ptr = dst_va + (stream * 2*dim + d) * 4
    S_SHL_I             R16, R14, 1, CTRL_ALU(6)        ; stream * 2
    S_IMAD_R            R16, R16, R10, R12, CTRL_ALU(6) ; stream * 2*dim + d
    S_IMAD_WIDE_U32_I   R8, R16, 4, R8, CTRL_ALU(1)
    S_SHL_I             R17, R10, 2, CTRL_ALU(4)        ; dim * 4 bytes

    S_LDG_E             R18, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R19, R6, 0, CTRL_WR(1, 2)
    S_STG_E             R8, 0, R18, CTRL_WR_RD_WAIT(7, 5, 1, 2)
    S_IMAD_WIDE_U32_I   R8, R17, 1, R8, CTRL_WAIT(32, 6)
    S_STG_E             R8, 0, R19, CTRL_WAIT(2, 6)
    FINISH

; ============================================================================
; 13. k_vram_copy_128
;     High-bandwidth 128-bit GPU->GPU copy for MTP state snapshots/rollbacks.
;     grid = ((n_f32 + 1023) / 1024, 1, 1), block = 256, regs = 32, shmem = 0x400
;     c0[0x160] u64 dst_va
;     c0[0x168] u64 src_va
;     c0[0x170] u32 n_f32          (multiple of 4)
; ============================================================================
KERNEL k_vram_copy_128
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; dst_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; src_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(4)         ; n_f32

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)        ; idx = (cta*256 + tid) * 4
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_LDG_E_128         R16, R6, 0, CTRL_WR(0, 4)
    S_STG_E_128         R4, 0, R16, CTRL_WAIT(1, 6)
    FINISH

; ============================================================================
; 14. k_gemv_q8_b4
;     4-token shared-weight Q8_0 GEMV (reads every weight byte ONCE for batch=4!).
;     Supports any K % 32 == 0, flags bit0=add_res, bit1=mul_sigmoid(scale_va).
;     grid = ((M + 3) / 4, 1, 1), block = 128, regs = 48, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K, c0[0x180] u32 row_stride, c0[0x184] u32 flags
;     c0[0x188] u64 scale_va
; ============================================================================
%macro GEMV_Q8_BN 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)      ; acc0
    S_MOV_I             R25, F32_ZERO, CTRL_ALU(1)      ; acc1
%if %2 == 4
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(1)      ; acc2
    S_MOV_I             R27, F32_ZERO, CTRL_ALU(4)      ; acc3
%else
    S_NOP               CTRL_ALU(4)
%endif

    S_SHF_R_U32_I       R23, R0, 5, CTRL_WAIT(3, 1)     ; warp = tid >> 5
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane = tid & 31
    S_IMAD_I            R1, R1, 4, R23, CTRL_ALU(6)     ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Weight pointers: R4 = w_va + row*row_stride, R6 = R4 + 2 + lane
    S_IMAD_WIDE_U32_R   R4, R1, R22, R4, CTRL_ALU(6)
    S_IADD3_I           R23, R0, 2, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R23, 1, R4, CTRL_ALU(1)

    ; X pointers: x0..x{NB-1} spaced by K*4 bytes
    S_SHL_I             R22, R3, 2, CTRL_ALU(6)         ; K * 4
    S_IMAD_WIDE_U32_I   R8, R0, 4, R8, CTRL_ALU(6)      ; x0
    S_IMAD_WIDE_U32_I   R10, R22, 1, R8, CTRL_ALU(6)    ; x1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R12, R22, 1, R10, CTRL_ALU(6)   ; x2
    S_IMAD_WIDE_U32_I   R14, R22, 1, R12, CTRL_ALU(2)   ; x3
%endif
    S_SHF_R_U32_I       R3, R3, 5, CTRL_ALU(4)          ; n_blocks = K / 32

%%lp:
    S_LDG_E_U16         R16, R4,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_S8          R17, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R18, R8,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R19, R10, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1+(%2 != 4))
%if %2 == 4
    S_LDG_E             R20, R12, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R21, R14, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2)
%endif

    S_IMAD_WIDE_U32_I   R4,  R28, 34,  R4,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R6,  R28, 34,  R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 128, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 128, R10, CTRL_ALU(1)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R12, R28, 128, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, 128, R14, CTRL_ALU(1)
%endif
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    S_F16_TO_F32_H0     R16, R16, CTRL_WAIT(2, 1)
    ; Exact float(s8) without XU pipe: ((q + 128) | 0x4b000000) + (-8388736.0f)
    S_IADD3_I           R17, R17, 128, RZ, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 0x4b000000, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R17, R17, 0xcb000080, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(6)      ; w = d * float(q)
    S_FFMA_R            R24, R16, R18, R24, CTRL_WAIT(4, 1)
%if %2 == 4
    S_FFMA_R            R25, R16, R19, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R16, R20, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R16, R21, R27, CTRL_ALU(4)
%else
    S_FFMA_R            R25, R16, R19, R25, CTRL_ALU(4)
%endif
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R24, _d, CTRL_WR(1, 1)
%if %2 == 4
        S_SHFL_BFLY     R17, R25, _d, CTRL_WR(2, 1)
        S_SHFL_BFLY     R18, R26, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R19, R27, _d, CTRL_WR(4, 4)
        S_FADD_R        R24, R24, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R25, R25, R17, CTRL_WAIT(4, 1)
        S_FADD_R        R26, R26, R18, CTRL_WAIT(8, 1)
        S_FADD_R        R27, R27, R19, CTRL_WAIT(16, 6)
%else
        S_SHFL_BFLY     R17, R25, _d, CTRL_WR(2, 4)
        S_FADD_R        R24, R24, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R25, R25, R17, CTRL_WAIT(4, 6)
%endif
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R22, 0x184, CTRL_ALU(1)         ; flags
    S_MOV_C0            R30, 0x188, CTRL_ALU(1)         ; scale_va
    S_MOV_C0            R31, 0x18c, CTRL_ALU(6)

    ; Optional mul_sigmoid(scale_va[0..NB-1]) when flags & 2
    S_LOP3_I            R23, R22, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R23, 0, CTRL_YLD(13)
    S_BRA               %%no_sig, PRED_P2, CTRL_ALU(5)
%if %2 == 4
    S_LDG_E_128         R16, R30, 0, CTRL_WR(1, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R18, R18, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R19, R19, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R19, R19, CTRL_WR(4, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R18, R18, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R19, R19, F32_ONE, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R19, R19, CTRL_WR(4, 4)
    S_FMUL_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R25, R17, CTRL_WAIT(4, 1)
    S_FMUL_R            R26, R26, R18, CTRL_WAIT(8, 1)
    S_FMUL_R            R27, R27, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E_64          R16, R30, 0, CTRL_WR(1, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(2, 4)
    S_FMUL_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R25, R17, CTRL_WAIT(4, 6)
%endif
%%no_sig:
    ; Compute y0..y{NB-1} pointers
    S_SHL_I             R23, R2, 2, CTRL_ALU(6)         ; M * 4
    S_IMAD_WIDE_U32_I   R6,  R1,  4, R6,  CTRL_ALU(6)   ; y0
    S_IMAD_WIDE_U32_I   R8,  R23, 1, R6,  CTRL_ALU(6)   ; y1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R10, R23, 1, R8,  CTRL_ALU(6)   ; y2
    S_IMAD_WIDE_U32_I   R12, R23, 1, R10, CTRL_ALU(6)   ; y3
%endif

    S_LOP3_I            R23, R22, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R23, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R16, R6,  0, CTRL_WR(1, 1)
%if %2 == 4
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 1)
    S_LDG_E             R18, R10, 0, CTRL_WR(3, 1)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 4)
    S_FADD_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R25, R25, R17, CTRL_WAIT(4, 1)
    S_FADD_R            R26, R26, R18, CTRL_WAIT(8, 1)
    S_FADD_R            R27, R27, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 4)
    S_FADD_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R25, R25, R17, CTRL_WAIT(4, 6)
%endif
%%st:
    S_STG_E             R6,  0, R24, CTRL_ALU(1)
%if %2 == 4
    S_STG_E             R8,  0, R25, CTRL_ALU(1)
    S_STG_E             R10, 0, R26, CTRL_ALU(1)
    S_STG_E             R12, 0, R27, CTRL_ALU(6)
%else
    S_STG_E             R8,  0, R25, CTRL_ALU(6)
%endif
    FINISH
%endmacro

GEMV_Q8_BN k_gemv_q8_b4, 4
GEMV_Q8_BN k_gemv_q8_b2, 2

; ============================================================================
; 15. k_gemv_q5k_b4
;     4-token shared-weight Q5_K GEMV (reads every Q5_K block ONCE for batch=4!).
;     grid = ((M + 3) / 4, 1, 1), block = 128, regs = 64, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K (mult of 256), c0[0x180] u32 row_stride, c0[0x184] u32 flags
; ============================================================================
; Third argument: Qwen4 one-token EH projection. The four inputs share
; the first 2048 elements; c0[0x188] points at four 2048-wide hidden rows.
%macro GEMV_Q5K_BN 2-3 0
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)      ; acc0
    S_MOV_I             R45, F32_ZERO, CTRL_ALU(1)      ; acc1
%if %2 == 4
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(1)      ; acc2
    S_MOV_I             R47, F32_ZERO, CTRL_ALU(4)      ; acc3
%else
    S_NOP               CTRL_ALU(4)
%endif

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    ; Weight pointers: R6 = w_hdr, R10 = w_qs, R42 = w_qh
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_SHL_I             R5, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R12, 1, R6, CTRL_ALU(2)

    ; X pointers: x0..x{NB-1} at lane offset + b * K * 4
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 1, R8, CTRL_ALU(6)      ; x0
%if %3
    ; Keep the lane offset. R54:R55 takes over from x0 after block 7.
    S_MOV_C0            R54, 0x188, CTRL_ALU(1)
    S_MOV_C0            R55, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R54, R5, 1, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R28, 8192, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R50, R28, 8192, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R28, 8192, R50, CTRL_ALU(2)
%else
    S_SHL_I             R5, R3, 2, CTRL_ALU(6)          ; K * 4
    S_IMAD_WIDE_U32_I   R48, R5, 1, R8,  CTRL_ALU(6)    ; x1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R50, R5, 1, R48, CTRL_ALU(6)    ; x2
    S_IMAD_WIDE_U32_I   R52, R5, 1, R50, CTRL_ALU(2)    ; x3
%endif
%endif

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_blocks = K / 256
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(6)

%%lp:
    ; Load Q5_K weight block ONCE + x0
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    ; Wait bar 1 (mask 2): decode scales + mins + 8 float weights into R32..R39!
    S_SHF_R_U32_I       R31, R31, 4, CTRL_WAIT(2, PAD120(4, 1)), PRED_P4
    S_SHF_R_U32_I       R31, R31, 2, CTRL_ALU(PAD120(4, 1)), PRED_P5

    S_LOP3_I            R24, R31, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R31, 0x02020202, LOP3_AND, CTRL_ALU(4)
    S_SHL_I             R24, R24, 4, CTRL_ALU(1)
    S_SHL_I             R25, R25, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R30, 4, CTRL_ALU(4)
    S_LOP3_3I           R30, R30, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1) ; 4x 5-bit q_lo
    S_LOP3_3I           R31, R26, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(4) ; 4x 5-bit q_hi

    ; Decode header scales/mins (R12=d|dmin, R13..15=scales[0..11])
    S_SHF_R_U32_I       R24, R13, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, R14, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R58, R15, 4, CTRL_ALU(4), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(4), PRED_P4
    S_F16_TO_F32_H0     R26, R12, CTRL_ALU(1)           ; d
    S_LOP3_3I           R13, R15, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, R12, CTRL_ALU(1)           ; dmin
    S_LOP3_3I           R14, R58, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(4), PRED_P4

    S_SHF_R_U32_I       R13, R13, 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R24, R13, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R14, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R58, R13, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R59, R14, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; sc_lo
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; m_lo
    S_FADD_I            R58, R58, F32_NEG_MAGIC_B1, CTRL_ALU(1) ; sc_hi
    S_FADD_I            R59, R59, F32_NEG_MAGIC_B1, CTRL_ALU(4) ; m_hi

    ; ds_lo = d*sc_lo (R24), dm_lo = -dmin*m_lo (R25), ds_hi = d*sc_hi (R58), dm_hi = -dmin*m_hi (R59)
    S_FMUL_R            R24, R26, R24, CTRL_ALU(1)
    S_FMUL_R            R25, R27, R25, CTRL_ALU(1)
    S_FMUL_R            R58, R26, R58, CTRL_ALU(1)
    S_FMUL_R            R59, R27, R59, CTRL_ALU(4)
    S_LOP3_I            R25, R25, 0x80000000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R59, R59, 0x80000000, LOP3_XOR, CTRL_ALU(6)

    ; Materialize 8 dequantized float weights: w_lo[0..3] -> R32..35, w_hi[0..3] -> R36..39
    S_SHF_R_U32_I       R12, R30, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R13, R31, 16, CTRL_ALU(4)
    S_LOP3_3I           R32, R30, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R30, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R12, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R12, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R31, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R37, R31, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R38, R13, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R39, R13, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(4)

    S_FADD_I            R32, R32, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R34, R34, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R37, R37, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R38, R38, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R39, R39, F32_NEG_MAGIC_B1, CTRL_ALU(4)

    S_FFMA_R            R32, R24, R32, R25, CTRL_ALU(1)
    S_FFMA_R            R33, R24, R33, R25, CTRL_ALU(1)
    S_FFMA_R            R34, R24, R34, R25, CTRL_ALU(1)
    S_FFMA_R            R35, R24, R35, R25, CTRL_ALU(1)
    S_FFMA_R            R36, R58, R36, R59, CTRL_ALU(1)
    S_FFMA_R            R37, R58, R37, R59, CTRL_ALU(1)
    S_FFMA_R            R38, R58, R38, R59, CTRL_ALU(1)
    S_FFMA_R            R39, R58, R39, R59, CTRL_ALU(4)

%if %3
    ; R3 already counts the remaining blocks. P2 is the switch point.
    S_ISETP_U32_I       CMP_EQ, P2, R3, 8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P3, R3, 8, CTRL_ALU(1)
%endif
%ifdef SASS_SM120
    %assign _serial 1
%else
    %assign _serial %3
%endif
%if _serial
    ; Token 0 dot product (wait bar 3 & 4 = mask 24)
    S_FFMA_R            R44, R32, R16, R44, CTRL_WAIT(24, 4)
    S_FFMA_R            R44, R33, R17, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R34, R18, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R19, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R20, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R37, R21, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R38, R22, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R39, R23, R44, CTRL_ALU(4)

%if %3
    ; All four lane accumulators are identical at the midpoint. Copy
    ; before any hidden-state FFMA, preserving the original summation.
    S_MOV_R             R8, R54, CTRL_ALU(1), PRED_P2
    S_MOV_R             R9, R55, CTRL_ALU(1), PRED_P2
    S_MOV_R             R45, R44, CTRL_ALU(1), PRED_P2
    S_MOV_R             R46, R44, CTRL_ALU(1), PRED_P2
    S_MOV_R             R47, R44, CTRL_ALU(1), PRED_P2
    S_BRA               %%lp, PRED_P3, CTRL_ALU(5)
%endif
    ; Token 1
    S_LDG_E_128         R16, R48, 0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R48, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R48, R28, 1024, R48, CTRL_WAIT(1, 2)
    S_FFMA_R            R45, R32, R16, R45, CTRL_WAIT(24, 4)
    S_FFMA_R            R45, R33, R17, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R34, R18, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R35, R19, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R36, R20, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R37, R21, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R38, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R39, R23, R45, CTRL_ALU(4)

%if %2 == 4
    ; Token 2
    S_LDG_E_128         R16, R50, 0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R50, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R50, R28, 1024, R50, CTRL_WAIT(1, 2)
    S_FFMA_R            R46, R32, R16, R46, CTRL_WAIT(24, 4)
    S_FFMA_R            R46, R33, R17, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R34, R18, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R35, R19, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R20, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R37, R21, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R38, R22, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R39, R23, R46, CTRL_ALU(4)

    ; Token 3
    S_LDG_E_128         R16, R52, 0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R52, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R52, R28, 1024, R52, CTRL_WAIT(1, 2)
    S_FFMA_R            R47, R32, R16, R47, CTRL_WAIT(24, 4)
    S_FFMA_R            R47, R33, R17, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R34, R18, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R35, R19, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R36, R20, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R37, R21, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R38, R22, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R39, R23, R47, CTRL_ALU(4)
%endif
%else
    ; The scale registers are dead. Reuse them for the first half
    ; of the other token and R12:15 for its second half. Alternate
    ; independent chains without reordering products in either sum.
    %assign _pair 0
    %rep %2/2
%if _pair
    S_LDG_E_128         R16, R50, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R50, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R50, R28, 1024, R50, CTRL_WAIT(1, 5)
%endif
    ; Drain both first-token loads before reusing write barriers 3/4.
    ; The first FFMA then waits for both second-token loads.
    S_NOP CTRL_WAIT(24, 6)
    S_LDG_E_128         R24, (48+4*_pair), 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R12, (48+4*_pair), 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   (48+4*_pair), R28, 1024, (48+4*_pair), CTRL_WAIT(1, 2)
    %assign _acc (44+2*_pair)
    %assign _i 0
    %rep 8
        S_FFMA_R        _acc, (32+_i), (16+_i), _acc, CTRL_WAIT(24*(_i=0), 1)
        S_FFMA_R        (_acc+1), (32+_i), (24+_i-16*(_i>>2)), (_acc+1), CTRL_ALU(3)
        %assign _i _i+1
    %endrep
    %assign _pair _pair+1
    %endrep
    %undef _pair
    %undef _acc
%endif
    %undef _serial
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R44, _d, CTRL_WR(1, 1)
%if %2 == 4
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 1)
        S_SHFL_BFLY     R18, R46, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R19, R47, _d, CTRL_WR(4, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 1)
        S_FADD_R        R46, R46, R18, CTRL_WAIT(8, 1)
        S_FADD_R        R47, R47, R19, CTRL_WAIT(16, 6)
%else
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 6)
%endif
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_SHL_I             R23, R2, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R1,  4, R6,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R23, 1, R6,  CTRL_ALU(6)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R10, R23, 1, R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R23, 1, R10, CTRL_ALU(6)
%endif
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R16, R6,  0, CTRL_WR(1, 1)
%if %2 == 4
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 1)
    S_LDG_E             R18, R10, 0, CTRL_WR(3, 1)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 1)
    S_FADD_R            R46, R46, R18, CTRL_WAIT(8, 1)
    S_FADD_R            R47, R47, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 6)
%endif
%%st:
    S_STG_E             R6,  0, R44, CTRL_ALU(1)
%if %2 == 4
    S_STG_E             R8,  0, R45, CTRL_ALU(1)
    S_STG_E             R10, 0, R46, CTRL_ALU(1)
    S_STG_E             R12, 0, R47, CTRL_ALU(6)
%else
    S_STG_E             R8,  0, R45, CTRL_ALU(6)
%endif
    FINISH
%endmacro

GEMV_Q5K_BN k_gemv_q5k_b4, 4
GEMV_Q5K_BN k_gemv_q5k_b2, 2
%ifdef SASS_SM120
%ifdef PP_Q4_MTP
GEMV_Q5K_BN k_mtp_eh_q5k, 4, 1
%endif
%endif

; ============================================================================
; 16. k_gemv_q6k_b4
;     4-token shared-weight Q6_K GEMV (reads lm_head / hc_up ONCE for batch=4!).
;     grid = ((M + 3) / 4, 1, 1), block = 128, regs = 64, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K (mult of 256), c0[0x180] u32 row_stride, c0[0x184] u32 flags
; ============================================================================
%macro GEMV_Q6K_BN 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)      ; acc0
    S_MOV_I             R45, F32_ZERO, CTRL_ALU(1)      ; acc1
%if %2 == 4
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(1)      ; acc2
    S_MOV_I             R47, F32_ZERO, CTRL_ALU(4)      ; acc3
%else
    S_NOP               CTRL_ALU(4)
%endif

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)

    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R18, R17, 3, CTRL_ALU(1)
    S_SHL_I             R19, R17, 1, CTRL_ALU(6)

    S_IMAD_I            R20, R16, 64, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(2)    ; ql ptr

    S_IMAD_I            R20, R16, 32, R19, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(2)    ; qh ptr

    S_IMAD_I            R20, R16, 8, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(2)    ; sc ptr

    S_SHL_I             R20, R17, 3, CTRL_ALU(6)
    S_IMAD_I            R20, R16, 512, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R20, 1, R8,  CTRL_ALU(6)   ; x0
    S_SHL_I             R20, R3, 2, CTRL_ALU(6)         ; K * 4
    S_IMAD_WIDE_U32_I   R48, R20, 1, R8,  CTRL_ALU(6)   ; x1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R50, R20, 1, R48, CTRL_ALU(6)   ; x2
    S_IMAD_WIDE_U32_I   R52, R20, 1, R50, CTRL_ALU(2)   ; x3
%endif

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_blocks = K / 256
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

%%lp:
    S_LDG_E_U16         R16, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R17, R10, 32,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R18, R12, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_S8          R30, R14, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R31, R14, 2,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R32, R14, 4,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R33, R14, 6,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_U16         R34, R6,  208, CTRL_WR_RD_WAIT(2, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R28, Q6K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q6K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R28, Q6K_BLOCK_BYTES, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, Q6K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    ; Convert scales * d -> R30..R33
    S_IADD3_I           R30, R30, I32_MAGIC_S8_BIAS, RZ, CTRL_WAIT(4, 1)
    S_IADD3_I           R31, R31, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R32, R32, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R33, R33, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R34, CTRL_ALU(2)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(4)
    S_FMUL_R            R30, R30, R34, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R34, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R34, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R34, CTRL_ALU(4)

    ; Group 1 (offset 0, scale R30)
    S_LDG_E_64          R20, R8,  0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%if %2 == 4
    S_LDG_E_64          R24, R50, 0, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 0, CTRL_WR_RD_WAIT(4, 0, 0, 1)
%endif
    S_LOP3_I            R19, R18, 0x0303, LOP3_AND, CTRL_WAIT(2, 6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_LOP3_3I           R19, R16, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R30, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R30, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif

    ; Group 2 (offset 128, scale R31)
    S_LDG_E_64          R20, R8,  128, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 128, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%if %2 == 4
    S_LDG_E_64          R24, R50, 128, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 128, CTRL_WR_RD_WAIT(4, 0, 0, 1)
%endif
    S_LOP3_I            R19, R18, 0x0c0c, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)
    S_LOP3_3I           R19, R17, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R31, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R31, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif

    ; Group 3 (offset 256, scale R32)
    S_LDG_E_64          R20, R8,  256, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 256, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%if %2 == 4
    S_LDG_E_64          R24, R50, 256, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 256, CTRL_WR_RD_WAIT(4, 0, 0, 1)
%endif
    S_SHF_R_U32_I       R16, R16, 4, CTRL_ALU(1)
    S_LOP3_I            R19, R18, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R19, R16, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R32, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R32, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif

    ; Group 4 (offset 384, scale R33) + advance x0..x{NB-1}
    S_LDG_E_64          R20, R8,  384, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 384, CTRL_WR_RD_WAIT(3, 0, 0, 2)
%if %2 == 4
    S_LDG_E_64          R24, R50, 384, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 384, CTRL_WR_RD_WAIT(4, 0, 0, 2)
%endif
    S_IMAD_WIDE_U32_I   R8,  R28, 1024, R8,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R48, R28, 1024, R48, CTRL_ALU(1)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R50, R28, 1024, R50, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R28, 1024, R52, CTRL_ALU(1)
%endif
    S_SHF_R_U32_I       R17, R17, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R18, 2, CTRL_ALU(6)
    S_LOP3_I            R19, R18, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R19, R17, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R33, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R33, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R44, _d, CTRL_WR(1, 1)
%if %2 == 4
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 1)
        S_SHFL_BFLY     R18, R46, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R19, R47, _d, CTRL_WR(4, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 1)
        S_FADD_R        R46, R46, R18, CTRL_WAIT(8, 1)
        S_FADD_R        R47, R47, R19, CTRL_WAIT(16, 6)
%else
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 6)
%endif
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_SHL_I             R23, R2, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R1,  4, R6,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R23, 1, R6,  CTRL_ALU(6)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R10, R23, 1, R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R23, 1, R10, CTRL_ALU(6)
%endif
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R16, R6,  0, CTRL_WR(1, 1)
%if %2 == 4
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 1)
    S_LDG_E             R18, R10, 0, CTRL_WR(3, 1)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 1)
    S_FADD_R            R46, R46, R18, CTRL_WAIT(8, 1)
    S_FADD_R            R47, R47, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 6)
%endif
%%st:
    S_STG_E             R6,  0, R44, CTRL_ALU(1)
%if %2 == 4
    S_STG_E             R8,  0, R45, CTRL_ALU(1)
    S_STG_E             R10, 0, R46, CTRL_ALU(1)
    S_STG_E             R12, 0, R47, CTRL_ALU(6)
%else
    S_STG_E             R8,  0, R45, CTRL_ALU(6)
%endif
    FINISH
%endmacro

GEMV_Q6K_BN k_gemv_q6k_b4, 4
GEMV_Q6K_BN k_gemv_q6k_b2, 2

%ifdef Q4_MOE_X4
%ifndef Q4_MOE_WALK
    %error "Q4_MOE_X4 requires Q4_MOE_WALK"
%endif
%endif
%ifdef Q4_MOE_WALK
%ifdef SASS_SM120
    %error "Q4_MOE_WALK requires SM86"
%endif
%include "iq4_walk.inc"
%endif
%ifndef SASS_SM120
; ============================================================================
; QSA Sparse Lightning Indexer Kernels (SM86)
;   Exact bit-for-bit match to llama.cpp-glimmer15 qwen4exp QSA indexer:
;     - k_idx_store_and_pool_b1 : B==1 F32->F16 raw store + 4-tok pool/norm/RoPE
;     - k_idx_store_raw_f16     : B>1  F32->F16 raw store
;     - k_idx_pool_norm_rope    : B>1  4-tok mean -> rms_norm_f32<32,1> + rope_neox -> F16
;     - k_idx_q_norm_rope       : in-place rms_norm_mul_rope<64> on [B,4,128]
;     - k_idx_score_vec         : B<8  lightning_indexer_kernel_vec (1 warp/pool)
;     - k_idx_score_tile        : B>=8 lightning_indexer_kernel_tile (8x64 tile)
;     - k_idx_topk_512          : exact top-512 radix select + ascending sort
;     - k_idx_group_union       : B>=9 8-query union + per-pool 8-bit mask
; ============================================================================

; Helper macro: inline GPU RoPE on (R26=v0, R28=v1) at position %1 (reg),
; lane tid in R0 (0..31), freq_base_step in R15 -> rot0 in R35, rot1 in R31.
; %2 = 0: rms_norm_mul_rope FMA order rot1 = fma(v1, cos, +(v0*sin)) (indexer_q)
; %2 = 1: rope_neox         FMA order rot1 = fma(v0, sin, +(v1*cos)) (indexer_k)
; Clobbers R29, R30, R32, R34, R24.
%macro IDX_INLINE_ROPE 2
    S_I2F_S32           R30, R0, CTRL_ALU(1)
    S_I2F_S32           R24, %1, CTRL_ALU(6)
    S_MUFU              MUFU_LG2, R29, R15, CTRL_WR(1, 6)
    S_FMUL_R            R30, R30, R29, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_EX2, R29, R30, CTRL_WR(1, 6)
    S_FMUL_R            R29, R24, R29, CTRL_WAIT(2, 6)
    ; FMUL.RZ R29, R29, 1/(2*pi) (0x3e22f983)
    dq (0x0820 | (PRED_PT << 12) | (R29 << 16) | (R29 << 24) | (0x3e22f983 << 32))
    dq (0x000000000040c000 | CTRL_ALU(6))
    S_MUFU              MUFU_SIN, R30, R29, CTRL_WR(1, 2)
    S_MUFU              MUFU_COS, R32, R29, CTRL_WR(2, 4)
    S_FMUL_R            R34, R28, R30, CTRL_WAIT(3, 1)  ; v1 * sin
%if %2 == 0
    S_FMUL_R            R31, R26, R30, CTRL_ALU(6)      ; v0 * sin
    S_FFMA_NEGC_R       R35, R26, R32, R34, CTRL_WAIT(4, 1) ; rot0 = v0*cos - v1*sin
    S_FFMA_R            R31, R28, R32, R31, CTRL_ALU(6) ; rot1 = v1*cos + v0*sin
%else
    S_FMUL_R            R31, R28, R32, CTRL_WAIT(4, 6)  ; v1 * cos
    S_FFMA_NEGC_R       R35, R26, R32, R34, CTRL_ALU(1) ; rot0 = v0*cos - v1*sin
    S_FFMA_R            R31, R26, R30, R31, CTRL_ALU(6) ; rot1 = v0*sin + v1*cos
%endif
%endmacro

; Helper macro: 2-warp (block=64) exact rms_norm_mul_rope<64> on (R26=x_lo, R27=x_hi),
; used by k_idx_q_norm_rope (matches fused rms_norm_mul_rope<64> in llama.cpp).
; q_norm ptr in R10:R11 (already offset by tid*4), eps in R14, freq_base_step in R15,
; pos in %1, dst_va in R8:R9 (base of 128-elem F32 output row).
; Clobbers R20..R36, P0..P2.
%macro IDX_NORM_MUL_ROPE_64 1
    ; Load norm weights w_lo (tid) and w_hi (tid+64)
    S_LDG_E             R28, R10, 0,   CTRL_WR(0, 1)
    S_LDG_E             R29, R10, 256, CTRL_WR(1, 1)

    ; Sum of squares: (0 + x_lo^2) + x_hi^2 -> 2-warp block_reduce<SUM, 64>
    S_FMUL_R            R30, R26, R26, CTRL_ALU(6)
    S_FFMA_R            R30, R27, R27, R30, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R31, R30, _d, CTRL_WR(2, 4)
        S_FADD_R        R30, R30, R31, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P2, R0, 32, CTRL_YLD(13)
    S_STS               RZ, 0, R30, CTRL_RD(5, 1), PRED_P1
    S_STS               RZ, 4, R30, CTRL_RD(5, 4), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS               R32, RZ, 0, CTRL_WR(2, 1)
    S_LDS               R33, RZ, 4, CTRL_WR(2, 4)
    S_FADD_R            R30, R32, R33, CTRL_WAIT(4, 6)
    ; scale = rsqrtf(tmp * (1/128) + eps)  [1/128 = 0x3c000000]
    S_FFMA_I            R30, R30, 0x3c000000, R14, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R30, R30, CTRL_WR(2, 4)

    ; Normalize: v = (scale * x) * w  (wait bars 0,1,2 = mask 7)
    S_FMUL_R            R26, R30, R26, CTRL_WAIT(7, 1)
    S_FMUL_R            R27, R30, R27, CTRL_ALU(6)
    S_FMUL_R            R26, R26, R28, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R29, CTRL_ALU(6)

    ; Store unrotated upper half (64..127) directly
    S_IMAD_WIDE_U32_I   R24, R0, 4, R8, CTRL_ALU(6)
    S_STG_E             R24, 256, R27, CTRL_RD(5, 2)

    ; Publish lower half (0..63) to SMEM[0..255] for split-half RoPE
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_SHL_I             R20, R0, 2, CTRL_ALU(6)
    S_STS               R20, 0, R26, CTRL_RD(5, 4)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Only threads 0..31 rotate pairs (tid, tid+32)
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R28, R20, 128, CTRL_WR(0, 1)    ; v1 = smem[tid + 32]
    IDX_INLINE_ROPE     %1, 0

    S_IMAD_WIDE_U32_I   R24, R0, 4, R8, CTRL_ALU(6)
    S_STG_E             R24, 0,   R35, CTRL_RD(5, 1)
    S_STG_E             R24, 128, R31, CTRL_RD(5, 6)
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

; Helper macro: 1-warp (block=32) exact rms_norm_f32<float, 32, 1, true, true> + split-half RoPE
; + FP16 store for pooled indexer keys (matches llama.cpp qwen4exp.cpp:1065-1074 where reshape
; between norm and rope dispatches unfused 1-warp float4 rms_norm_f32<32,1,true,true> then rope).
; Expects: R0 = tid (0..31), R16..R19 = pooled float4 x[4*tid..4*tid+3], R8:R9 = &idx_pool[p,0],
; R10:R11 = &k_norm[0] (base), R14 = eps, R15 = freq_base_step, %1 = pos0 reg (4*p).
; Clobbers R16..R36, P0.
%macro IDX_POOL_NORM_ROPE_32 1
    ; Load k_norm[4*tid..4*tid+3] via LDG.E.128 into R20..R23
    S_IMAD_WIDE_U32_I   R24, R0, 16, R10, CTRL_ALU(6)
    S_LDG_E_128         R20, R24, 0, CTRL_WR(0, 1)

    ; Exact NVCC rms_norm_f32<32,1,true,true> sum-of-squares order:
    ;   t = x1*x1; t = fma(x0,x0,t); t = fma(x2,x2,t); t = fma(x3,x3,t); warp_reduce_sum<32>(t)
    S_FMUL_R            R30, R17, R17, CTRL_ALU(6)
    S_FFMA_R            R30, R16, R16, R30, CTRL_ALU(6)
    S_FFMA_R            R30, R18, R18, R30, CTRL_ALU(6)
    S_FFMA_R            R30, R19, R19, R30, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R31, R30, _d, CTRL_WR(2, 4)
        S_FADD_R        R30, R30, R31, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    ; scale = rsqrtf(tmp * (1/128) + eps)  [1/128 = 0x3c000000]
    S_FFMA_I            R30, R30, 0x3c000000, R14, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R30, R30, CTRL_WR(2, 4)

    ; Normalize: v_i = (x_i * scale) * w_i  (wait bars 0 & 2 = mask 5)
    S_FMUL_R            R16, R16, R30, CTRL_WAIT(5, 1)
    S_FMUL_R            R17, R17, R30, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R30, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R30, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R20, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    ; Lanes 16..31 store unrotated upper half (dims 64..127) directly as 4 FP16 (64 bits)
    S_ISETP_U32_I       CMP_GE, P0, R0, 16, CTRL_YLD(13)
    S_F32_TO_F16_PACK   R32, R17, R16, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R33, R19, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R0, 8, R8, CTRL_ALU(6)
    S_STG_E_64          R24, 0, R32, CTRL_RD(5, 2), PRED_P0

    ; Lanes 0..15 publish lower half (dims 0..63) to SMEM[tid*16 .. tid*16+15]
    S_SHL_I             R20, R0, 4, CTRL_ALU(6)
    S_STS_128           R20, 0, R16, CTRL_RD(4, 4), PRED_NP0
    S_BAR_SYNC          CTRL_WAIT(48, 6)

    ; All 32 lanes rotate pairs (tid, tid + 32) and store FP16
    S_SHL_I             R20, R0, 2, CTRL_ALU(6)
    S_LDS               R26, R20, 0,   CTRL_WR(0, 1)    ; v0 = smem[tid]
    S_LDS               R28, R20, 128, CTRL_WR(3, 2)    ; v1 = smem[tid + 32]
    S_NOP               CTRL_WAIT(9, 1)
    IDX_INLINE_ROPE     %1, 1

    S_F32_TO_F16_PACK   R34, R31, R35, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R0, 2, R8, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R34, 16, CTRL_ALU(6)
    S_STG_E_U16         R24, 0,  R34, CTRL_RD(5, 1)
    S_STG_E_U16         R24, 64, R36, CTRL_RD(5, 6)
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

; ----------------------------------------------------------------------------
; 1. k_idx_store_and_pool_b1
;    grid = (1, 1, 1), block = 32 (1 warp), regs = 48, shmem = 512
;    c0[0x160] u64 s_idx_k_va   ([128] F32)
;    c0[0x168] u64 idx_raw_va   ([max_seq, 128] F16)
;    c0[0x170] u64 idx_pool_va  ([max_seq/4, 128] F16)
;    c0[0x178] u64 k_norm_va    ([128] F32)
;    c0[0x180] u64 state_va     ([state_va+4] = pos)
;    c0[0x188] f32 epsilon
;    c0[0x18c] f32 freq_base_step
; ----------------------------------------------------------------------------
KERNEL k_idx_store_and_pool_b1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)

    S_LDG_E             R2, R12, 4, CTRL_WR(3, 1)       ; pos = [state_va + 4]
    S_IMAD_WIDE_U32_I   R4, R0, 16, R4, CTRL_WAIT(1, 6) ; &s_idx_k[4*tid]
    S_LDG_E_128         R16, R4, 0, CTRL_WR(0, 2)       ; R16..R19 = k3[4*tid..4*tid+3]
    S_F32_TO_F16_PACK   R28, R17, R16, CTRL_WAIT(1, 1)
    S_F32_TO_F16_PACK   R29, R19, R18, CTRL_ALU(6)

    ; Store raw FP16 at idx_raw[pos, 4*tid..4*tid+3] via STG.E.64
    S_SHL_I             R20, R2, 8, CTRL_WAIT(8, 6)     ; pos * 256 B
    S_IMAD_I            R20, R0, 8, R20, CTRL_ALU(6)    ; + tid * 8 B
    S_IMAD_WIDE_U32_I   R22, R20, 1, R6, CTRL_ALU(6)
    S_STG_E_64          R22, 0, R28, CTRL_RD(5, 4)

    ; Check if 4-token pool completes: (pos & 3) == 3
    S_LOP3_I            R3, R2, 3, LOP3_AND, CTRL_WAIT(32, 6)
    S_ISETP_U32_I       CMP_NE, P0, R3, 3, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Pool completes! pos0 = pos - 3 = 4 * p
    S_IADD3_I           R3, R2, -3, RZ, CTRL_ALU(6)
    S_SHL_I             R20, R3, 8, CTRL_ALU(6)         ; pos0 * 256 B
    S_IMAD_I            R20, R0, 8, R20, CTRL_ALU(6)    ; + tid * 8 B
    S_IMAD_WIDE_U32_I   R20, R20, 1, R6, CTRL_ALU(6)    ; &idx_raw[4p, 4*tid]

    ; Load k0, k1, k2 (4 FP16 each = 64 bits) at offsets 0, 256, 512
    S_LDG_E_64          R22, R20, 0,   CTRL_WR(0, 1)
    S_LDG_E_64          R24, R20, 256, CTRL_WR(1, 1)
    S_LDG_E_64          R26, R20, 512, CTRL_WR(2, 2)

    ; Exact sequential (((k0 + k1) + k2) + k3) * 0.25f into R16..R19
    S_F16_TO_F32_H0     R16, R22, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R17, R22, CTRL_ALU(1)
    S_F16_TO_F32_H0     R18, R23, CTRL_ALU(1)
    S_F16_TO_F32_H1     R19, R23, CTRL_ALU(6)

    S_F16_TO_F32_H0     R32, R24, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R33, R24, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R25, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R25, CTRL_ALU(6)
    S_FADD_R            R16, R16, R32, CTRL_ALU(1)
    S_FADD_R            R17, R17, R33, CTRL_ALU(1)
    S_FADD_R            R18, R18, R34, CTRL_ALU(1)
    S_FADD_R            R19, R19, R35, CTRL_ALU(6)

    S_F16_TO_F32_H0     R32, R26, CTRL_WAIT(4, 1)
    S_F16_TO_F32_H1     R33, R26, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R27, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R27, CTRL_ALU(6)
    S_FADD_R            R16, R16, R32, CTRL_ALU(1)
    S_FADD_R            R17, R17, R33, CTRL_ALU(1)
    S_FADD_R            R18, R18, R34, CTRL_ALU(1)
    S_FADD_R            R19, R19, R35, CTRL_ALU(6)

    S_F16_TO_F32_H0     R32, R28, CTRL_ALU(1)
    S_F16_TO_F32_H1     R33, R28, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R29, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R29, CTRL_ALU(6)
    S_FADD_R            R16, R16, R32, CTRL_ALU(1)
    S_FADD_R            R17, R17, R33, CTRL_ALU(1)
    S_FADD_R            R18, R18, R34, CTRL_ALU(1)
    S_FADD_R            R19, R19, R35, CTRL_ALU(6)

    S_FMUL_I            R16, R16, 0x3e800000, CTRL_ALU(1)
    S_FMUL_I            R17, R17, 0x3e800000, CTRL_ALU(1)
    S_FMUL_I            R18, R18, 0x3e800000, CTRL_ALU(1)
    S_FMUL_I            R19, R19, 0x3e800000, CTRL_ALU(6)

    S_SHF_R_U32_I       R20, R2, 2, CTRL_ALU(6)         ; p = pos >> 2
    S_IMAD_WIDE_U32_I   R8, R20, 256, R8, CTRL_ALU(6)   ; &idx_pool[p, 0]

    IDX_POOL_NORM_ROPE_32 R3
    FINISH

; ----------------------------------------------------------------------------
; 2. k_idx_store_raw_f16
;    grid = (1, B, 1), block = 64, regs = 32, shmem = 1024
;    c0[0x160] u64 s_idx_k_va
;    c0[0x168] u64 idx_raw_va
;    c0[0x170] u64 state_va  ([state_va+4] = start_pos)
; ----------------------------------------------------------------------------
KERNEL k_idx_store_raw_f16
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)   ; b
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)

    S_LDG_E             R2, R8, 4, CTRL_WR(2, 1)        ; start_pos
    S_SHL_I             R10, R1, 7, CTRL_WAIT(3, 6)     ; b * 128
    S_IADD3_R           R10, R10, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R10, 4, R4, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0,   CTRL_WR(0, 1)
    S_LDG_E             R17, R4, 256, CTRL_WR(1, 2)
    S_F32_TO_F16_PACK   R18, R17, R16, CTRL_WAIT(3, 6)
    S_SHF_R_U32_I       R19, R18, 16, CTRL_ALU(6)

    S_IADD3_R           R11, R2, R1, RZ, CTRL_WAIT(4, 6) ; start_pos + b
    S_SHL_I             R11, R11, 7, CTRL_ALU(6)
    S_IADD3_R           R11, R11, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R11, 2, R6, CTRL_ALU(6)
    S_STG_E_U16         R6, 0,   R18, CTRL_RD(5, 1)
    S_STG_E_U16         R6, 128, R19, CTRL_RD(5, 6)
    S_NOP               CTRL_WAIT(32, 1)
    FINISH

; ----------------------------------------------------------------------------
; 3. k_idx_pool_norm_rope
;    grid = (n_new, 1, 1), block = 32 (1 warp), regs = 48, shmem = 512
;    c0[0x160] u64 idx_raw_va
;    c0[0x168] u64 idx_pool_va
;    c0[0x170] u64 k_norm_va
;    c0[0x178] u32 p_first
;    c0[0x17c] f32 epsilon
;    c0[0x180] f32 freq_base_step
; ----------------------------------------------------------------------------
KERNEL k_idx_pool_norm_rope
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; p_first
    S_MOV_C0            R14, 0x17c, CTRL_ALU(1)         ; eps
    S_MOV_C0            R15, 0x180, CTRL_ALU(6)         ; freq_base_step

    S_IADD3_R           R2, R2, R1, RZ, CTRL_WAIT(3, 6) ; p = p_first + cta_x
    S_SHL_I             R3, R2, 2, CTRL_ALU(6)          ; pos0 = 4 * p
    S_SHL_I             R20, R3, 8, CTRL_ALU(6)         ; pos0 * 256 B
    S_IMAD_I            R20, R0, 8, R20, CTRL_ALU(6)    ; + tid * 8 B
    S_IMAD_WIDE_U32_I   R20, R20, 1, R6, CTRL_ALU(6)    ; &idx_raw[4p, 4*tid]

    S_LDG_E_64          R22, R20, 0,   CTRL_WR(0, 1)
    S_LDG_E_64          R24, R20, 256, CTRL_WR(1, 1)
    S_LDG_E_64          R26, R20, 512, CTRL_WR(2, 1)
    S_LDG_E_64          R28, R20, 768, CTRL_WR(3, 2)

    S_F16_TO_F32_H0     R16, R22, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R17, R22, CTRL_ALU(1)
    S_F16_TO_F32_H0     R18, R23, CTRL_ALU(1)
    S_F16_TO_F32_H1     R19, R23, CTRL_ALU(6)

    S_F16_TO_F32_H0     R32, R24, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R33, R24, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R25, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R25, CTRL_ALU(6)
    S_FADD_R            R16, R16, R32, CTRL_ALU(1)
    S_FADD_R            R17, R17, R33, CTRL_ALU(1)
    S_FADD_R            R18, R18, R34, CTRL_ALU(1)
    S_FADD_R            R19, R19, R35, CTRL_ALU(6)

    S_F16_TO_F32_H0     R32, R26, CTRL_WAIT(4, 1)
    S_F16_TO_F32_H1     R33, R26, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R27, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R27, CTRL_ALU(6)
    S_FADD_R            R16, R16, R32, CTRL_ALU(1)
    S_FADD_R            R17, R17, R33, CTRL_ALU(1)
    S_FADD_R            R18, R18, R34, CTRL_ALU(1)
    S_FADD_R            R19, R19, R35, CTRL_ALU(6)

    S_F16_TO_F32_H0     R32, R28, CTRL_WAIT(8, 1)
    S_F16_TO_F32_H1     R33, R28, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R29, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R29, CTRL_ALU(6)
    S_FADD_R            R16, R16, R32, CTRL_ALU(1)
    S_FADD_R            R17, R17, R33, CTRL_ALU(1)
    S_FADD_R            R18, R18, R34, CTRL_ALU(1)
    S_FADD_R            R19, R19, R35, CTRL_ALU(6)

    S_FMUL_I            R16, R16, 0x3e800000, CTRL_ALU(1)
    S_FMUL_I            R17, R17, 0x3e800000, CTRL_ALU(1)
    S_FMUL_I            R18, R18, 0x3e800000, CTRL_ALU(1)
    S_FMUL_I            R19, R19, 0x3e800000, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R8, R2, 256, R8, CTRL_ALU(6)    ; &idx_pool[p, 0]

    IDX_POOL_NORM_ROPE_32 R3
    FINISH

; ----------------------------------------------------------------------------
; 4. k_idx_q_norm_rope
;    grid = (4, B, 1), block = 64, regs = 48, shmem = 512
;    In-place exact rms_norm_mul_rope<64> on s_idx_q[B, 4, 128] F32.
;    c0[0x160] u64 s_idx_q_va
;    c0[0x168] u64 q_norm_va
;    c0[0x170] u64 state_va  ([state_va+4] = start_pos)
;    c0[0x178] f32 epsilon
;    c0[0x17c] f32 freq_base_step
; ----------------------------------------------------------------------------
KERNEL k_idx_q_norm_rope
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; h (0..3)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b (0..B-1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(6)

    S_LDG_E             R3, R12, 4, CTRL_WR(3, 1)       ; start_pos
    ; row = b*4 + h -> R8:R9 = s_idx_q_va + row * 512
    S_IMAD_I            R20, R2, 4, R1, CTRL_WAIT(7, 6)
    S_IMAD_WIDE_U32_I   R8, R20, 512, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R0, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R0, 4, R10, CTRL_ALU(6)

    S_LDG_E             R26, R22, 0,   CTRL_WR(0, 1)
    S_LDG_E             R27, R22, 256, CTRL_WR(1, 1)
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT(8, 6) ; pos = start_pos + b
    S_NOP               CTRL_WAIT(3, 1)                 ; wait x_lo, x_hi

    IDX_NORM_MUL_ROPE_64 R3
    FINISH

; ----------------------------------------------------------------------------
; 5. k_idx_score_vec (B < 8, including persistent B == 1 decode)
;    grid = (grid_x, B, 1), block = 256 (8 warps), regs = 48, shmem = 1024
;    c0[0x160] u64 s_idx_q_va
;    c0[0x168] u64 idx_pool_va
;    c0[0x170] u64 s_idx_scores_va
;    c0[0x178] u64 state_va  ([+4] = start_pos, [+8] = B)
;    c0[0x180] u32 score_stride
;    c0[0x184] u32 grid_stride_pools (grid_x * 8)
; ----------------------------------------------------------------------------
KERNEL k_idx_score_vec
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; s_idx_q_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; idx_pool_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; s_idx_scores_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; score_stride
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)         ; grid_stride_pools

    S_LDG_E             R14, R10, 4, CTRL_WR(3, 1)      ; start_pos
    S_LDG_E             R15, R10, 8, CTRL_WR(4, 1)      ; B
    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(7, 1)      ; warp (0..7)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)

    ; Preload all 4 heads of Q[b, h, 4*lane..4*lane+3] into R24..R39
    S_SHL_I             R20, R2, 9, CTRL_ALU(1)         ; b * 512
    S_SHL_I             R21, R0, 2, CTRL_ALU(6)         ; 4 * lane
    S_IADD3_R           R20, R20, R21, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R20, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R24, R4, 0,    CTRL_WR(0, 1)    ; h = 0
    S_LDG_E_128         R28, R4, 512,  CTRL_WR(1, 1)    ; h = 1
    S_LDG_E_128         R32, R4, 1024, CTRL_WR(2, 1)    ; h = 2
    S_LDG_E_128         R36, R4, 1536, CTRL_WR(5, 1)    ; h = 3

    ; Score row base: R8:R9 += b * score_stride * 4
    S_IMAD_R            R20, R2, R12, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R20, 4, R8, CTRL_ALU(1)
    ; Pool base for this lane: R6:R7 += lane * 8 (4 FP16 = 8 B)
    S_IMAD_WIDE_U32_I   R6, R0, 8, R6, CTRL_ALU(6)

    ; nv = (start_pos + b + 1) >> 2, n_pool_real = (start_pos + B) >> 2
    ; Both state loads still read R10:R11. Retire start_pos AND B before reusing R10.
    S_IADD3_R           R10, R14, R2, RZ, CTRL_WAIT(24, 6)
    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R10, 2, CTRL_ALU(1)        ; R10 = nv
    S_IADD3_R           R11, R14, R15, RZ, CTRL_WAIT(16, 6)
    S_SHF_R_U32_I       R11, R11, 2, CTRL_ALU(1)        ; R11 = n_pool_real

    ; First pool p = cta_x * 8 + warp -> R12
    S_IMAD_I            R12, R1, 8, R3, CTRL_ALU(6)
    ; Wait for all 4 Q head loads (bars 0,1,2,5 = mask 39)
    S_NOP               CTRL_WAIT(39, 1)
    S_ISETP_U32_I       CMP_EQ, P4, R0, 0, CTRL_ALU(6)  ; P4 = (lane == 0)

.idx_vec_lp:
    S_ISETP_U32_R       CMP_GE, P0, R12, R11, CTRL_YLD(13)
    S_BRA               .idx_vec_done, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_GE, P1, R12, R10, CTRL_YLD(13)
    S_BRA               .idx_vec_mask, PRED_P1, CTRL_ALU(5)

    ; Load 4 FP16 from idx_pool[p, 4*lane..4*lane+3]
    S_IMAD_WIDE_U32_I   R40, R12, 256, R6, CTRL_ALU(6)
    S_LDG_E_64          R16, R40, 0, CTRL_WR(0, 2)
    S_F16_TO_F32_H0     R18, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R19, R16, CTRL_ALU(1)
    S_F16_TO_F32_H0     R20, R17, CTRL_ALU(1)
    S_F16_TO_F32_H1     R21, R17, CTRL_ALU(6)

    S_MOV_I             R22, 0, CTRL_ALU(1)             ; score = 0.0f
    %assign _h 0
    %rep 4
        S_FMUL_R        R23, (24+_h*4), R18, CTRL_ALU(6)
        S_FFMA_R        R23, (25+_h*4), R19, R23, CTRL_ALU(6)
        S_FFMA_R        R23, (26+_h*4), R20, R23, CTRL_ALU(6)
        S_FFMA_R        R23, (27+_h*4), R21, R23, CTRL_ALU(6)
        %assign _d 16
        %rep 5
            S_SHFL_BFLY R42, R23, _d, CTRL_WR(1, 4)
            S_FADD_R    R23, R23, R42, CTRL_WAIT(2, 6)
            %assign _d (_d >> 1)
        %endrep
        S_FMAX_R        R23, R23, RZ, CTRL_ALU(6)
        S_FFMA_I        R22, R23, F32_INV_SQRT128, R22, CTRL_ALU(6)
        %assign _h _h+1
    %endrep
    S_BRA               .idx_vec_store, PRED_PT, CTRL_ALU(5)

.idx_vec_mask:
    S_MOV_I             R22, F32_NEG_INF, CTRL_ALU(6)

.idx_vec_store:
    S_IMAD_WIDE_U32_I   R40, R12, 4, R8, CTRL_ALU(6)
    S_STG_E             R40, 0, R22, CTRL_RD(5, 2), PRED_P4
    S_IADD3_R           R12, R12, R13, RZ, CTRL_WAIT(32, 6)
    S_BRA               .idx_vec_lp, PRED_PT, CTRL_ALU(5)

.idx_vec_done:
    FINISH

; ----------------------------------------------------------------------------
; 6. k_idx_score_tile (B >= 8, exact lightning_indexer_kernel_tile)
;    grid = (ceil(n_pool_real/64), ceil(B/8), 1), block = 256, regs = 64,
;    shmem = 25600 (smem_cfg = 17).
;    c0[0x160] u64 s_idx_q_va
;    c0[0x168] u64 idx_pool_va
;    c0[0x170] u64 s_idx_scores_va
;    c0[0x178] u32 start_pos
;    c0[0x17c] u32 batch
;    c0[0x180] u32 n_pool_real
;    c0[0x184] u32 score_stride
; ----------------------------------------------------------------------------
KERNEL k_idx_score_tile
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; kv_blk
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; tok_blk
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; start_pos
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; batch
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; n_pool_real
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)         ; score_stride

    S_SHL_I             R14, R1, 6, CTRL_WAIT(7, 1)     ; start_kv = kv_blk * 64
    S_SHL_I             R15, R2, 3, CTRL_ALU(6)         ; start_batch = tok_blk * 8

    ; Phase 1: load 64 K vectors FP16 into SMEM[0..16639] with stride 260 B (0 bank conflicts!)
    ; 256 threads x 4 iterations (i = tid + k*256): kv_loc = i >> 4, c4 = i & 15 (16 B = 4 half2)
    S_MOV_I             R16, 0, CTRL_ALU(6)
.idx_tile_k_lp:
    S_IADD3_R           R17, R0, R16, RZ, CTRL_ALU(6)   ; i
    S_SHF_R_U32_I       R18, R17, 4, CTRL_ALU(1)        ; kv_loc (0..63)
    S_LOP3_I            R19, R17, 15, LOP3_AND, CTRL_ALU(6) ; c4 (0..15)
    S_IADD3_R           R20, R14, R18, RZ, CTRL_ALU(6)  ; i_kv = start_kv + kv_loc
    S_ISETP_U32_R       CMP_LT, P0, R20, R12, CTRL_YLD(13)
    S_SHL_I             R21, R20, 8, CTRL_ALU(1)        ; i_kv * 256
    S_SHL_I             R22, R19, 4, CTRL_ALU(6)        ; c4 * 16
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R21, 1, R6, CTRL_ALU(6)
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(6)
    S_LDG_E_128         R28, R24, 0, CTRL_WR(0, 2), PRED_P0
    S_IMAD_I            R23, R18, 260, R22, CTRL_ALU(6) ; smem offset = kv_loc*260 + c4*16
    S_STS               R23, 0,  R28, CTRL_RD_WAIT(4, 1, 1)
    S_STS               R23, 4,  R29, CTRL_RD(4, 1)
    S_STS               R23, 8,  R30, CTRL_RD(4, 1)
    S_STS               R23, 12, R31, CTRL_RD(4, 4)
    S_IADD3_I           R16, R16, 256, RZ, CTRL_WAIT(16, 6)
    S_ISETP_U32_I       CMP_LT, P1, R16, 1024, CTRL_YLD(13)
    S_BRA               .idx_tile_k_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; Zero qk[0..3][0..1] in R32..R39
    %assign _i 0
    %rep 8
        S_MOV_I         (32+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep

    ; Thread mapping: tl = tid >> 5 (0..7), kl = tid & 31 (0..31)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(1)          ; tl
    S_LOP3_I            R3, R0, 31, LOP3_AND, CTRL_ALU(6) ; kl
    ; Precompute SMEM bases for inner loop:
    ;   R40 = kl * 260 (k_shared[kl][0])
    ;   R41 = (kl + 32) * 260 = kl*260 + 8320 (k_shared[kl+32][0])
    ;   R42 = 16640 + tl * 512 (q_shared[0][tl][0])
    S_IMAD_I            R40, R3, 260, RZ, CTRL_ALU(1)
    S_SHL_I             R42, R2, 9, CTRL_ALU(6)
    S_IADD3_I           R41, R40, 8320, RZ, CTRL_ALU(1)
    S_IADD3_I           R42, R42, 16640, RZ, CTRL_ALU(6)

    ; 2 passes of 2 heads each: pass 0 (h0=0 -> R32..R35), pass 1 (h0=2 -> R36..R39)
    %assign _pass 0
    %rep 2
        ; Cooperative load 2 heads x 8 tokens x 128 f32 = 512 float4 (2 per thread)
        %assign _qit 0
        %rep 2
            ; i = tid + _qit*256 => h_loc = _qit, r = (tid >> 5) & 7 = R2, c4 = tid & 31 = R3
            S_IADD3_R   R18, R15, R2, RZ, CTRL_ALU(6)   ; tok = start_batch + r
            S_ISETP_U32_R CMP_LT, P0, R18, R11, CTRL_YLD(13)
            S_SHL_I     R19, R18, 2, CTRL_ALU(6)        ; tok * 4
            %if (2*_pass + _qit) != 0
            S_IADD3_I   R19, R19, (2*_pass + _qit), RZ, CTRL_ALU(6) ; tok*4 + h
            %endif
            S_SHL_I     R19, R19, 9, CTRL_ALU(1)        ; * 512 bytes
            S_SHL_I     R20, R3, 4, CTRL_ALU(6)         ; c4 * 16 bytes
            S_IADD3_R   R19, R19, R20, RZ, CTRL_ALU(6)
            S_IMAD_WIDE_U32_I R24, R19, 1, R4, CTRL_ALU(6)
            S_MOV_I     R28, 0, CTRL_ALU(1)
            S_MOV_I     R29, 0, CTRL_ALU(1)
            S_MOV_I     R30, 0, CTRL_ALU(1)
            S_MOV_I     R31, 0, CTRL_ALU(6)
            S_LDG_E_128 R28, R24, 0, CTRL_WR(0, 2), PRED_P0
            ; smem = 16640 + (_qit*8 + r)*512 + c4*16 = R42 + _qit*4096 + c4*16
            S_IADD3_R   R21, R42, R20, RZ, CTRL_ALU(6)
            S_STS_128   R21, (_qit*4096), R28, CTRL_RD_WAIT(4, 1, 2)
            S_NOP       CTRL_WAIT(16, 1)
            %assign _qit _qit+1
        %endrep
        S_BAR_SYNC      CTRL_ALU(6)

        ; Inner FMA loop over c = 0..63 (byte offsets: k_off = c*4, q_off = c*8)
        S_MOV_I         R43, 0, CTRL_ALU(1)             ; c = 0
        S_MOV_R         R44, R40, CTRL_ALU(1)           ; k0_smem
        S_MOV_R         R45, R41, CTRL_ALU(1)           ; k1_smem
        S_MOV_R         R46, R42, CTRL_ALU(6)           ; q_smem
.idx_tile_c_lp_%[_pass]:
        S_LDS           R48, R44, 0, CTRL_WR(0, 1)      ; k0 half2
        S_LDS           R49, R45, 0, CTRL_WR(1, 1)      ; k1 half2
        S_LDS_64        R50, R46, 0,    CTRL_WR(2, 1)   ; q[0] float2 (R50, R51)
        S_LDS_64        R52, R46, 4096, CTRL_WR(3, 1)   ; q[1] float2 (R52, R53)
        S_F16_TO_F32_H0 R54, R48, CTRL_WAIT(1, 1)       ; k0.x
        S_F16_TO_F32_H1 R55, R48, CTRL_ALU(1)           ; k0.y
        S_F16_TO_F32_H0 R56, R49, CTRL_WAIT(2, 1)       ; k1.x
        S_F16_TO_F32_H1 R57, R49, CTRL_ALU(6)           ; k1.y
        S_FFMA_R        (32+4*_pass+0), R54, R50, (32+4*_pass+0), CTRL_WAIT(4, 1)
        S_FFMA_R        (32+4*_pass+1), R56, R50, (32+4*_pass+1), CTRL_ALU(1)
        S_FFMA_R        (32+4*_pass+2), R54, R52, (32+4*_pass+2), CTRL_WAIT(8, 1)
        S_FFMA_R        (32+4*_pass+3), R56, R52, (32+4*_pass+3), CTRL_ALU(6)
        S_FFMA_R        (32+4*_pass+0), R55, R51, (32+4*_pass+0), CTRL_ALU(1)
        S_FFMA_R        (32+4*_pass+1), R57, R51, (32+4*_pass+1), CTRL_ALU(1)
        S_FFMA_R        (32+4*_pass+2), R55, R53, (32+4*_pass+2), CTRL_ALU(1)
        S_FFMA_R        (32+4*_pass+3), R57, R53, (32+4*_pass+3), CTRL_ALU(1)
        S_IADD3_I       R44, R44, 4, RZ, CTRL_ALU(1)
        S_IADD3_I       R45, R45, 4, RZ, CTRL_ALU(1)
        S_IADD3_I       R46, R46, 8, RZ, CTRL_ALU(1)
        S_IADD3_I       R43, R43, 1, RZ, CTRL_ALU(6)
        S_ISETP_U32_I   CMP_LT, P0, R43, 64, CTRL_YLD(13)
        S_BRA           .idx_tile_c_lp_%[_pass], PRED_P0, CTRL_ALU(5)

        %if _pass == 0
            S_BAR_SYNC  CTRL_ALU(6)
        %endif
        %assign _pass _pass+1
    %endrep

    ; Phase 5: ReLU, scale by 1/sqrt(128), apply causal pool mask, store
    S_IADD3_R           R18, R15, R2, RZ, CTRL_ALU(6)   ; i_batch = start_batch + tl
    S_ISETP_U32_R       CMP_GE, P0, R18, R11, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_I             R48, 0, CTRL_ALU(1)             ; score0
    S_MOV_I             R49, 0, CTRL_ALU(6)             ; score1
    %assign _h 0
    %rep 4
        S_FMAX_R        R50, (32+2*_h),   RZ, CTRL_ALU(1)
        S_FMAX_R        R51, (32+2*_h+1), RZ, CTRL_ALU(6)
        S_FFMA_I        R48, R50, F32_INV_SQRT128, R48, CTRL_ALU(1)
        S_FFMA_I        R49, R51, F32_INV_SQRT128, R49, CTRL_ALU(6)
        %assign _h _h+1
    %endrep

    ; nv = (start_pos + i_batch + 1) >> 2
    S_IADD3_R           R19, R10, R18, RZ, CTRL_ALU(6)
    S_IADD3_I           R19, R19, 1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R19, 2, CTRL_ALU(6)        ; nv

    ; p0 = start_kv + kl, p1 = p0 + 32
    S_IADD3_R           R20, R14, R3, RZ, CTRL_ALU(6)
    S_IADD3_I           R21, R20, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P1, R20, R19, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P2, R21, R19, CTRL_YLD(13)
    S_MOV_I             R48, F32_NEG_INF, CTRL_ALU(1), PRED_P1
    S_MOV_I             R49, F32_NEG_INF, CTRL_ALU(6), PRED_P2

    ; dst row = s_idx_scores_va + (i_batch * score_stride + p0) * 4
    S_IMAD_R            R22, R18, R13, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R22, 4, R8, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R20, R12, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R21, R12, CTRL_YLD(13)
    S_STG_E             R8, 0,   R48, CTRL_RD(5, 1), PRED_P1
    S_STG_E             R8, 128, R49, CTRL_RD(5, 6), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)
    FINISH

; ----------------------------------------------------------------------------
; 7. k_idx_topk_512
;    Exact Top-512 radix select with lowest-index tie-breaking + ascending sort.
;    grid = (B, 1, 1), block = 256 (8 warps), regs = 48, shmem = 16896 (cfg 17)
;    c0[0x160] u64 s_idx_scores_va
;    c0[0x168] u64 s_idx_topk_va  ([B, 512] i32)
;    c0[0x170] u64 state_va       ([state_va+4] = start_pos)
;    c0[0x178] u32 score_stride
;    c0[0x17c] u32 batch
; ----------------------------------------------------------------------------
KERNEL k_idx_topk_512
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; b
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; scores_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; topk_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; state_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; score_stride
    S_MOV_C0            R17, 0x17c, CTRL_ALU(6)         ; batch

    S_LDG_E             R11, R8, 4, CTRL_WR(2, 1)       ; start_pos
    ; out_va = topk_va + b * 2048 -> R6:R7
    S_IMAD_WIDE_U32_I   R6, R1, 2048, R6, CTRL_WAIT(3, 6)
    ; nv = (start_pos + b + 1) >> 2 -> R11
    S_IADD3_R           R11, R11, R1, RZ, CTRL_WAIT(4, 6)
    S_IADD3_I           R11, R11, 1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R11, R11, 2, CTRL_ALU(6)        ; R11 = nv

    ; Fast path if nv <= 512: output 0..nv-1 and -1 for nv..511
    S_ISETP_U32_I       CMP_GT, P0, R11, 512, CTRL_YLD(13)
    S_BRA               .tk_radix_init, PRED_P0, CTRL_ALU(5)

    S_IADD3_I           R12, R0, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R0,  R11, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R12, R11, CTRL_YLD(13)
    S_MOV_I             R13, -1, CTRL_ALU(1)
    S_MOV_I             R14, -1, CTRL_ALU(6)
    S_MOV_R             R13, R0,  CTRL_ALU(1), PRED_P1
    S_MOV_R             R14, R12, CTRL_ALU(6), PRED_P2
    S_IMAD_WIDE_U32_I   R16, R0, 4, R6, CTRL_ALU(6)
    S_STG_E             R16, 0,    R13, CTRL_RD(5, 1)
    S_STG_E             R16, 1024, R14, CTRL_RD(5, 6)
    S_NOP               CTRL_WAIT(32, 1)
    FINISH

.tk_radix_init:
    ; Score row base: R4:R5 = scores_va + b * score_stride * 4
    S_IMAD_R            R12, R1, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_LOP3_I            R3, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane (0..31)
    S_SHL_I             R15, R0, 2, CTRL_ALU(6)         ; tid * 4
    S_MOV_I             R18, 0, CTRL_ALU(1)             ; prefix
    S_MOV_I             R19, 0, CTRL_ALU(1)             ; prefix_mask
    S_MOV_I             R20, 512, CTRL_ALU(1)           ; rank
    S_MOV_I             R21, 28, CTRL_ALU(6)            ; shift (28, 24, ..., 0)
    ; Single-row CUB regime (batch == 1 && ncols <= 4096, i.e., nv <= 4095):
    ; DeviceRadixSort treats -0.0 and +0.0 as equal; R14 = 0x80000000 normalizes
    ; -0.0 -> +0.0 dynamically across persistent B=1 transitions, else R14 = 0 (no-op).
    S_ISETP_U32_I       CMP_EQ, P1, R17, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P2, R11, 4095, CTRL_YLD(13)
    S_MOV_I             R14, 0, CTRL_ALU(1)
    S_MOV_I             R14, 0x80000000, CTRL_ALU(1), PRED_P1
    S_MOV_I             R14, 0, CTRL_ALU(6), PRED_NP2

.tk_pass:
    ; Zero smem_cnt[0..15][tid]
    %assign _b 0
    %rep 16
        S_STS           R15, (_b*1024), RZ, CTRL_ALU(1)
        %assign _b _b+1
    %endrep

    ; Count matching elements into per-thread smem_cnt[bin][tid] (CTA-uniform loop: zero warp divergence!)
    S_MOV_I             R12, 0, CTRL_ALU(6)             ; base = 0
.tk_cnt_lp:
    S_ISETP_U32_R       CMP_GE, P0, R12, R11, CTRL_YLD(13)
    S_BRA               .tk_cnt_done, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R13, R12, R0, RZ, CTRL_ALU(6)   ; col = base + tid
    S_ISETP_U32_R       CMP_LT, P0, R13, R11, CTRL_YLD(13) ; P0 = (col < nv)
    S_IMAD_WIDE_U32_I   R24, R13, 4, R4, CTRL_ALU(6)
    S_MOV_I             R26, 0, CTRL_ALU(6)
    S_LDG_E             R26, R24, 0, CTRL_WR(0, 2), PRED_P0
    ; Normalize -0.0 -> +0.0 in single-row CUB regime (R14 = 0x80000000; else 0 no-op)
    S_ISETP_U32_R       CMP_EQ, P1, R26, R14, CTRL_WAIT_YLD(1, 13)
    S_MOV_I             R26, 0, CTRL_ALU(6), PRED_P1
    ; Ordered u32 key from IEEE-754 f32 bits
    S_ISETP_S32_I       CMP_LT, P1, R26, 0, CTRL_YLD(13)
    S_MOV_I             R27, 0x80000000, CTRL_ALU(1)
    S_MOV_I             R27, 0xffffffff, CTRL_ALU(6), PRED_P1
    S_LOP3_R            R26, R26, R27, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R28, R26, R19, LOP3_AND, CTRL_ALU(6)
    ; P1 = P0 && ((key & prefix_mask) == prefix)
    S_MOV_I             R27, 0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P1, R28, R18, CTRL_YLD(13)
    S_MOV_I             R27, 1, CTRL_ALU(6), PRED_P1
    S_MOV_I             R27, 0, CTRL_ALU(6), PRED_NP0
    S_ISETP_U32_I       CMP_NE, P1, R27, 0, CTRL_YLD(13)
    S_SHF_R_U32_R       R29, R26, R21, CTRL_ALU(6)
    S_LOP3_I            R29, R29, 15, LOP3_AND, CTRL_ALU(6) ; bin (0..15)
    S_SHL_I             R29, R29, 10, CTRL_ALU(6)       ; bin * 1024
    S_IADD3_R           R29, R29, R15, RZ, CTRL_ALU(6)  ; + tid * 4
    S_LDS               R30, R29, 0, CTRL_WR(1, 2), PRED_P1
    S_IADD3_I           R30, R30, 1, RZ, CTRL_WAIT(2, 6), PRED_P1
    S_STS               R29, 0, R30, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(16, 1)
    S_IADD3_I           R12, R12, 256, RZ, CTRL_ALU(6)
    S_BRA               .tk_cnt_lp, PRED_PT, CTRL_ALU(5)

.tk_cnt_done:
    S_BAR_SYNC          CTRL_ALU(6)

    ; Reduce 16 bins across 256 threads: warp w reduces bins 2*w and 2*w+1
    S_SHL_I             R12, R2, 1, CTRL_ALU(1)         ; b0 = 2*warp
    S_SHL_I             R13, R3, 2, CTRL_ALU(6)         ; lane * 4
    %assign _k 0
    %rep 2
        %if _k == 0
            S_SHL_I     R29, R12, 10, CTRL_ALU(6)
        %else
            S_IADD3_I   R29, R12, 1, RZ, CTRL_ALU(6)
            S_SHL_I     R29, R29, 10, CTRL_ALU(6)
        %endif
        S_IADD3_R       R29, R29, R13, RZ, CTRL_ALU(6)  ; bin*1024 + lane*4
        S_MOV_I         R30, 0, CTRL_ALU(6)
        %assign _j 0
        %rep 8
            S_LDS       R31, R29, (_j*128), CTRL_WR(0, 2)
            S_IADD3_R   R30, R30, R31, RZ, CTRL_WAIT(1, 6)
            %assign _j _j+1
        %endrep
        %assign _d 16
        %rep 5
            S_SHFL_BFLY R31, R30, _d, CTRL_WR(1, 4)
            S_IADD3_R   R30, R30, R31, RZ, CTRL_WAIT(2, 6)
            %assign _d (_d >> 1)
        %endrep
        S_ISETP_U32_I   CMP_EQ, P1, R3, 0, CTRL_YLD(13)
        S_SHL_I         R29, R12, 2, CTRL_ALU(6)
        S_STS           R29, (16384 + _k*4), R30, CTRL_RD(4, 2), PRED_P1
        S_NOP           CTRL_WAIT(16, 1)
        %assign _k _k+1
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)

    ; Scan smem_hist[15..0] redundantly in every thread -> pick digit R12
    S_MOV_I             R12, 15, CTRL_ALU(6)
.tk_scan_bin:
    S_SHL_I             R29, R12, 2, CTRL_ALU(6)
    S_LDS               R30, R29, 16384, CTRL_WR(0, 2)
    S_ISETP_U32_I       CMP_EQ, P0, R12, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R30, R20, CTRL_WAIT_YLD(1, 13) ; hist[b] >= rank?
    S_BRA               .tk_bin_found, PRED_P1, CTRL_ALU(5)
    S_BRA               .tk_bin_found, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R20, R20, R30, CTRL_ALU(1)      ; rank -= hist[b]
    S_IADD3_I           R12, R12, -1, RZ, CTRL_ALU(6)
    S_BRA               .tk_scan_bin, PRED_PT, CTRL_ALU(5)

.tk_bin_found:
    ; prefix |= (bin << shift); prefix_mask |= (15 << shift)
    S_SHF_L_U32_R       R29, R12, R21, RZ, CTRL_ALU(1)
    S_MOV_I             R30, 15, CTRL_ALU(6)
    S_SHF_L_U32_R       R30, R30, R21, RZ, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R29, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R19, R19, R30, LOP3_OR, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P0, R21, 0, CTRL_YLD(13)
    S_BRA               .tk_gather_init, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R21, R21, -4, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .tk_pass, PRED_PT, CTRL_ALU(5)

.tk_gather_init:
    ; R18 = threshold, R20 = tie_limit.
    ; Single ascending pass base = 0, 256, ... < nv
    S_MOV_I             R24, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R24, R24, R3, RZ, CTRL_ALU(6)
    S_IADD3_I           R24, R24, -1, RZ, CTRL_ALU(1)   ; R24 = lane_mask_lt
    S_MOV_I             R22, 0, CTRL_ALU(1)             ; eq_seen
    S_MOV_I             R23, 0, CTRL_ALU(1)             ; out_written
    S_MOV_I             R12, 0, CTRL_ALU(1)             ; base
    S_SHL_I             R16, R2, 2, CTRL_ALU(6)         ; warp * 4
    S_ISETP_U32_I       CMP_EQ, P5, R3, 0, CTRL_ALU(6)  ; P5 = (lane == 0)

.tk_g_lp:
    S_ISETP_U32_R       CMP_GE, P0, R12, R11, CTRL_YLD(13)
    S_BRA               .tk_done, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R13, R12, R0, RZ, CTRL_ALU(6)   ; col = base + tid
    S_ISETP_U32_R       CMP_LT, P0, R13, R11, CTRL_YLD(13) ; P0 = (col < nv)
    S_IMAD_WIDE_U32_I   R26, R13, 4, R4, CTRL_ALU(6)
    S_MOV_I             R28, 0, CTRL_ALU(6)
    S_LDG_E             R28, R26, 0, CTRL_WR(0, 2), PRED_P0
    S_ISETP_U32_R       CMP_EQ, P1, R28, R14, CTRL_WAIT_YLD(1, 13)
    S_MOV_I             R28, 0, CTRL_ALU(6), PRED_P1
    S_ISETP_S32_I       CMP_LT, P1, R28, 0, CTRL_YLD(13)
    S_MOV_I             R29, 0x80000000, CTRL_ALU(1)
    S_MOV_I             R29, 0xffffffff, CTRL_ALU(6), PRED_P1
    S_LOP3_R            R28, R28, R29, LOP3_XOR, CTRL_ALU(6) ; key

    ; Safe flags R30 = is_gt, R31 = is_eq (always 0 if !P0)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P1, R28, R18, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P2, R28, R18, CTRL_YLD(13)
    S_MOV_I             R30, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I             R31, 1, CTRL_ALU(6), PRED_P2
    S_MOV_I             R30, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R31, 0, CTRL_ALU(6), PRED_NP0

    ; 8-warp prefix sum of is_eq (P2)
    S_ISETP_U32_I       CMP_NE, P2, R31, 0, CTRL_YLD(13)
    S_VOTE_ANY          R32, P3, P2, CTRL_YLD(13)
    S_LOP3_R            R33, R32, R24, LOP3_AND, CTRL_ALU(6)
    S_POPC              R34, R32, CTRL_WR(0, 1)         ; warp eq tot
    S_POPC              R35, R33, CTRL_WR(1, 2)         ; in-warp eq rank
    S_NOP               CTRL_WAIT(1, 1)
    S_STS               R16, 16448, R34, CTRL_RD(4, 2), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    ; Sum smem_wsum[0..7] -> R36 = w_off (< warp), R37 = block_tot
    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(6)
    %assign _w 0
    %rep 8
        S_LDS           R38, RZ, (16448+_w*4), CTRL_WR(0, 2)
        S_ISETP_U32_I   CMP_GT, P3, R2, _w, CTRL_YLD(13)
        S_IADD3_R       R37, R37, R38, RZ, CTRL_WAIT(1, 1)
        S_IADD3_R       R36, R36, R38, RZ, CTRL_ALU(6), PRED_P3
        %assign _w _w+1
    %endrep
    S_IADD3_R           R35, R35, R36, RZ, CTRL_WAIT(2, 6)
    S_IADD3_R           R35, R35, R22, RZ, CTRL_ALU(1)  ; eq_rank = eq_seen + w_off + in_warp
    S_IADD3_R           R22, R22, R37, RZ, CTRL_ALU(6)  ; eq_seen += block_eq_tot
    S_BAR_SYNC          CTRL_ALU(6)

    ; picked = (R30 != 0) || (R31 != 0 && eq_rank < tie_limit) -> P4
    S_ISETP_U32_R       CMP_LT, P3, R35, R20, CTRL_YLD(13)
    S_MOV_I             R31, 0, CTRL_ALU(6), PRED_NP3
    S_LOP3_R            R30, R30, R31, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R30, 0, CTRL_YLD(13)

    ; 8-warp prefix sum of picked (P4)
    S_VOTE_ANY          R32, P3, P4, CTRL_YLD(13)
    S_LOP3_R            R33, R32, R24, LOP3_AND, CTRL_ALU(6)
    S_POPC              R34, R32, CTRL_WR(0, 1)
    S_POPC              R35, R33, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_STS               R16, 16448, R34, CTRL_RD(4, 2), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(6)
    %assign _w 0
    %rep 8
        S_LDS           R38, RZ, (16448+_w*4), CTRL_WR(0, 2)
        S_ISETP_U32_I   CMP_GT, P3, R2, _w, CTRL_YLD(13)
        S_IADD3_R       R37, R37, R38, RZ, CTRL_WAIT(1, 1)
        S_IADD3_R       R36, R36, R38, RZ, CTRL_ALU(6), PRED_P3
        %assign _w _w+1
    %endrep
    S_IADD3_R           R35, R35, R36, RZ, CTRL_WAIT(2, 6)
    S_IADD3_R           R35, R35, R23, RZ, CTRL_ALU(1)  ; out_pos
    S_IADD3_R           R23, R23, R37, RZ, CTRL_ALU(6)  ; out_written += block_pick_tot

    ; Store col to out_va[out_pos] if picked (P4)
    S_IMAD_WIDE_U32_I   R26, R35, 4, R6, CTRL_ALU(6)
    S_STG_E             R26, 0, R13, CTRL_RD(5, 2), PRED_P4
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_IADD3_I           R12, R12, 256, RZ, CTRL_ALU(6)
    S_BRA               .tk_g_lp, PRED_PT, CTRL_ALU(5)

.tk_done:
    FINISH

; ----------------------------------------------------------------------------
; 7b. k_idx_topk_512_bitonic
;    Exact bitonic few-row Top-512 matching llama.cpp-glimmer15
;    argsort_f32_i32_cuda_bitonic<GGML_SORT_ORDER_DESC> (512 < ncols <= 1024,
;    ncols_pad = 1024), followed by ascending index compaction into out_va.
;    grid = (B, 1, 1), block = 256 (8 warps), regs = 48, shmem = 8448 (cfg 9)
;    c0[0x160] u64 s_idx_scores_va
;    c0[0x168] u64 s_idx_topk_va  ([B, 512] i32)
;    c0[0x170] u64 state_va       ([state_va+4] = start_pos)
;    c0[0x178] u32 score_stride
;    c0[0x17c] u32 ncols          (kpool_pad(n_pool_real) in 576..1024)
; ----------------------------------------------------------------------------
KERNEL k_idx_topk_512_bitonic
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; b
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; scores_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; topk_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; state_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; score_stride
    S_MOV_C0            R14, 0x17c, CTRL_ALU(6)         ; ncols (576..1024)

    S_LDG_E             R11, R8, 4, CTRL_WR(2, 1)       ; start_pos
    ; out_va = topk_va + b * 2048 -> R6:R7
    S_IMAD_WIDE_U32_I   R6, R1, 2048, R6, CTRL_WAIT(3, 6)
    ; nv = (start_pos + b + 1) >> 2 -> R11
    S_IADD3_R           R11, R11, R1, RZ, CTRL_WAIT(4, 6)
    S_IADD3_I           R11, R11, 1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R11, R11, 2, CTRL_ALU(6)        ; R11 = nv

    ; Fast path if nv <= 512: output 0..nv-1 and -1 for nv..511
    S_ISETP_U32_I       CMP_GT, P0, R11, 512, CTRL_YLD(13)
    S_BRA               .bt_init, PRED_P0, CTRL_ALU(5)

    S_IADD3_I           R12, R0, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R0,  R11, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R12, R11, CTRL_YLD(13)
    S_MOV_I             R13, -1, CTRL_ALU(1)
    S_MOV_I             R15, -1, CTRL_ALU(6)
    S_MOV_R             R13, R0,  CTRL_ALU(1), PRED_P1
    S_MOV_R             R15, R12, CTRL_ALU(6), PRED_P2
    S_IMAD_WIDE_U32_I   R16, R0, 4, R6, CTRL_ALU(6)
    S_STG_E             R16, 0,    R13, CTRL_RD(5, 1)
    S_STG_E             R16, 1024, R15, CTRL_RD(5, 6)
    S_NOP               CTRL_WAIT(32, 1)
    FINISH

.bt_init:
    ; Score row base: R4:R5 = scores_va + b * score_stride * 4
    S_IMAD_R            R12, R1, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_LOP3_I            R3, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane (0..31)
    S_SHL_I             R15, R0, 2, CTRL_ALU(6)         ; tid * 4

    ; Init s_idx[0..1023] = 0..1023 and s_val[0..1023] = (c < nv ? score[c] : -inf)
    %assign _m 0
    %rep 4
        %if _m == 0
            S_MOV_R     R12, R0, CTRL_ALU(6)
        %else
            S_IADD3_I   R12, R0, (_m*256), RZ, CTRL_ALU(6)
        %endif
        S_STS           R15, (_m*1024), R12, CTRL_RD(4, 1)
        S_ISETP_U32_R   CMP_LT, P0, R12, R11, CTRL_YLD(13)
        S_IMAD_WIDE_U32_I R24, R12, 4, R4, CTRL_ALU(6)
        S_MOV_I         R26, 0xff800000, CTRL_ALU(6)    ; -INFINITY
        S_LDG_E         R26, R24, 0, CTRL_WR(0, 2), PRED_P0
        ; Match -use_fast_math FSETP.FTZ comparator: flush subnormals (exp == 0) to +0.0
        S_LOP3_I        R27, R26, 0x7f800000, LOP3_AND, CTRL_WAIT(1, 6)
        S_ISETP_U32_I   CMP_EQ, P1, R27, 0, CTRL_YLD(13)
        S_MOV_I         R26, 0, CTRL_ALU(6), PRED_P1
        S_STS           R15, (4096 + _m*1024), R26, CTRL_RD(5, 2)
        S_NOP           CTRL_WAIT(48, 1)
        %assign _m _m+1
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)

    ; Exact 1024-wide bitonic network (55 stages, 2 active pairs per thread per stage)
    S_MOV_I             R18, 2, CTRL_ALU(6)             ; k = 2
.bt_k_lp:
    S_SHF_R_U32_I       R19, R18, 1, CTRL_ALU(6)        ; j = k >> 1
.bt_j_lp:
    S_IADD3_I           R20, R19, -1, RZ, CTRL_ALU(6)   ; j - 1
    %assign _pair 0
    %rep 2
        %if _pair == 0
            S_MOV_R     R21, R0, CTRL_ALU(6)
        %else
            S_IADD3_I   R21, R0, 256, RZ, CTRL_ALU(6)
        %endif
        S_LOP3_R        R22, R21, R20, LOP3_AND, CTRL_ALU(1) ; lo = p & (j - 1)
        S_SHL_I         R23, R21, 1, CTRL_ALU(6)             ; 2 * p
        S_ISUB_R        R22, R23, R22, CTRL_ALU(6)           ; col = 2*p - lo
        S_IADD3_R       R23, R22, R19, RZ, CTRL_ALU(6)       ; ixj = col + j
        S_SHL_I         R24, R22, 2, CTRL_ALU(1)
        S_SHL_I         R25, R23, 2, CTRL_ALU(6)
        S_LDS           R26, R24, 0,    CTRL_WR(0, 1)        ; a = s_idx[col]
        S_LDS           R27, R25, 0,    CTRL_WR(1, 1)        ; b = s_idx[ixj]
        S_LDS           R28, R24, 4096, CTRL_WR(2, 1)        ; va = s_val[col]
        S_LDS           R29, R25, 4096, CTRL_WR(3, 1)        ; vb = s_val[ixj]
        S_LOP3_R        R30, R22, R18, LOP3_AND, CTRL_ALU(6)
        S_ISETP_U32_I   CMP_NE, P0, R30, 0, CTRL_YLD(13)     ; P0 = ((col & k) != 0)
        S_SEL_R         R31, R27, R26, P0, CTRL_WAIT(3, 1)   ; hi = P0 ? b : a
        S_SEL_R         R32, R26, R27, P0, CTRL_ALU(1)       ; lo = P0 ? a : b
        S_SEL_R         R33, R29, R28, P0, CTRL_WAIT(12, 1)  ; ca = P0 ? vb : va
        S_SEL_R         R34, R28, R29, P0, CTRL_ALU(6)       ; cb = P0 ? va : vb
        S_ISETP_U32_R   CMP_GE, P1, R31, R14, CTRL_ALU(1)    ; P1 = (hi >= ncols)
        S_ISETP_U32_R   CMP_LT, P2, R32, R14, CTRL_ALU(1)    ; P2 = (lo < ncols)
        S_FSETP_R       CMP_LT, P3, R33, R34, CTRL_YLD(13)   ; P3 = (ca < cb)
        S_MOV_I         R35, 0, CTRL_ALU(6)
        S_MOV_I         R35, 1, CTRL_ALU(6), PRED_P3
        S_MOV_I         R35, 0, CTRL_ALU(6), PRED_NP2
        S_MOV_I         R35, 1, CTRL_ALU(6), PRED_P1
        S_ISETP_U32_I   CMP_NE, P4, R35, 0, CTRL_YLD(13)     ; P4 = swap
        S_STS           R24, 0,    R27, CTRL_RD(4, 1), PRED_P4
        S_STS           R25, 0,    R26, CTRL_RD(4, 1), PRED_P4
        S_STS           R24, 4096, R29, CTRL_RD(4, 1), PRED_P4
        S_STS           R25, 4096, R28, CTRL_RD(4, 2), PRED_P4
        S_NOP           CTRL_WAIT(16, 1)
        %assign _pair _pair+1
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R19, 1, CTRL_ALU(6)        ; j >>= 1
    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_YLD(13)
    S_BRA               .bt_j_lp, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R18, R18, 1, CTRL_ALU(6)        ; k <<= 1
    S_ISETP_U32_I       CMP_LE, P0, R18, 1024, CTRL_YLD(13)
    S_BRA               .bt_k_lp, PRED_P0, CTRL_ALU(5)

    ; Compact the 512 selected indices s_idx[0..511] in ascending pool order
    ; Reuse s_val[0..1023] at shmem offset 4096 as s_mark[0..1023]
    %assign _m 0
    %rep 4
        S_STS           R15, (4096 + _m*1024), RZ, CTRL_ALU(1)
        %assign _m _m+1
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)

    S_LDS               R20, R15, 0,    CTRL_WR(0, 1)
    S_LDS               R21, R15, 1024, CTRL_WR(1, 2)
    S_MOV_I             R22, 1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R20, R11, CTRL_WAIT(1, 1)
    S_ISETP_U32_R       CMP_LT, P2, R21, R11, CTRL_WAIT_YLD(2, 13)
    S_SHL_I             R24, R20, 2, CTRL_ALU(1)
    S_SHL_I             R25, R21, 2, CTRL_ALU(6)
    S_STS               R24, 4096, R22, CTRL_RD(4, 1), PRED_P1
    S_STS               R25, 4096, R22, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(48, 6)

    ; 8-warp ascending prefix scan over col = 0 .. nv-1 (<= 1023)
    S_MOV_I             R24, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R24, R24, R3, RZ, CTRL_ALU(6)
    S_IADD3_I           R24, R24, -1, RZ, CTRL_ALU(1)   ; lane_mask_lt
    S_SHL_I             R16, R2, 2, CTRL_ALU(1)         ; warp * 4
    S_MOV_I             R23, 0, CTRL_ALU(1)             ; out_written
    S_MOV_I             R12, 0, CTRL_ALU(6)             ; base = 0
    S_ISETP_U32_I       CMP_EQ, P5, R3, 0, CTRL_ALU(6)  ; P5 = (lane == 0)

.bt_c_lp:
    S_ISETP_U32_R       CMP_GE, P0, R12, R11, CTRL_YLD(13)
    S_BRA               .bt_done, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R13, R12, R0, RZ, CTRL_ALU(6)   ; col = base + tid
    S_ISETP_U32_R       CMP_LT, P1, R13, R11, CTRL_YLD(13)
    S_SHL_I             R26, R13, 2, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(6)
    S_LDS               R28, R26, 4096, CTRL_WR(0, 2), PRED_P1
    S_ISETP_U32_I       CMP_NE, P4, R28, 0, CTRL_WAIT_YLD(1, 13)

    S_VOTE_ANY          R32, P3, P4, CTRL_YLD(13)
    S_LOP3_R            R33, R32, R24, LOP3_AND, CTRL_ALU(6)
    S_POPC              R34, R32, CTRL_WR(0, 1)
    S_POPC              R35, R33, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_STS               R16, 8192, R34, CTRL_RD(4, 2), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(6)
    %assign _w 0
    %rep 8
        S_LDS           R38, RZ, (8192 + _w*4), CTRL_WR(0, 2)
        S_ISETP_U32_I   CMP_GT, P3, R2, _w, CTRL_YLD(13)
        S_IADD3_R       R37, R37, R38, RZ, CTRL_WAIT(1, 1)
        S_IADD3_R       R36, R36, R38, RZ, CTRL_ALU(6), PRED_P3
        %assign _w _w+1
    %endrep
    S_IADD3_R           R35, R35, R36, RZ, CTRL_WAIT(2, 6)
    S_IADD3_R           R35, R35, R23, RZ, CTRL_ALU(1)  ; out_pos
    S_IADD3_R           R23, R23, R37, RZ, CTRL_ALU(6)  ; out_written += block_tot

    S_IMAD_WIDE_U32_I   R26, R35, 4, R6, CTRL_ALU(6)
    S_STG_E             R26, 0, R13, CTRL_RD(5, 2), PRED_P4
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_IADD3_I           R12, R12, 256, RZ, CTRL_ALU(6)
    S_BRA               .bt_c_lp, PRED_PT, CTRL_ALU(5)

.bt_done:
    FINISH

; ----------------------------------------------------------------------------
; 8. k_idx_group_union (B >= 9, 8-token group union of top-512 pools + 8-bit mask)
;    grid = (ceil(B/8), 1, 1), block = 256 (8 warps), regs = 48,
;    shmem = dynamic PAD(64 + 2*n_pool_real, 256), smem_cfg = 17.
;    c0[0x160] u64 s_idx_topk_va  ([B, 512] i32)
;    c0[0x168] u64 grp_pools_va   ([ceil(B/8), 4096] i32)
;    c0[0x170] u64 grp_rmask_va   ([ceil(B/8), 4096] u32)
;    c0[0x178] u64 grp_n_va       ([ceil(B/8)] u32)
;    c0[0x180] u32 batch
;    c0[0x184] u32 n_pool_real
; ----------------------------------------------------------------------------
KERNEL k_idx_group_union
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; g
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; batch
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)         ; n_pool_real

    S_SHF_R_U32_I       R2, R0, 5, CTRL_WAIT(3, 1)      ; warp
    S_LOP3_I            R3, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane

    ; Step 1: zero smem_rows[0..n_pool_real-1] (u16 at offset 64, CTA-uniform loop!)
    S_MOV_I             R14, 0, CTRL_ALU(6)
.gu_zero:
    S_ISETP_U32_R       CMP_GE, P0, R14, R13, CTRL_YLD(13)
    S_BRA               .gu_zero_done, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R15, R14, R0, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R15, R13, CTRL_YLD(13)
    S_SHL_I             R15, R15, 1, CTRL_ALU(6)
    S_STS_U16           R15, 64, RZ, CTRL_ALU(1), PRED_P1
    S_IADD3_I           R14, R14, 256, RZ, CTRL_ALU(6)
    S_BRA               .gu_zero, PRED_PT, CTRL_ALU(5)
.gu_zero_done:
    S_BAR_SYNC          CTRL_ALU(6)

    ; Step 2: for j = 0..7, mark each query's 512 distinct pools (race-free!)
    S_SHL_I             R14, R1, 3, CTRL_ALU(1)         ; g_tok0 = g * 8
    S_MOV_I             R15, 0, CTRL_ALU(1)             ; j = 0
    S_MOV_I             R16, 1, CTRL_ALU(6)             ; bit = 1 << j
.gu_j_lp:
    S_IADD3_R           R17, R14, R15, RZ, CTRL_ALU(6)  ; tok = g*8 + j
    S_ISETP_U32_R       CMP_GE, P0, R17, R12, CTRL_YLD(13)
    S_BRA               .gu_compact_init, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R18, R17, 2048, R4, CTRL_ALU(6) ; &topk[tok, 0]
    S_IMAD_WIDE_U32_I   R18, R0, 4, R18, CTRL_ALU(6)    ; &topk[tok, tid]
    S_LDG_E             R20, R18, 0,    CTRL_WR(0, 1)   ; p0
    S_LDG_E             R21, R18, 1024, CTRL_WR(1, 2)   ; p1

    ; Mark p0 if 0 <= p0 < n_pool_real (unsigned < n_pool_real handles -1 too!)
    S_ISETP_U32_R       CMP_LT, P1, R20, R13, CTRL_WAIT_YLD(1, 13)
    S_SHL_I             R22, R20, 1, CTRL_ALU(6)
    S_MOV_I             R23, 0, CTRL_ALU(6)
    S_LDS_U16           R23, R22, 64, CTRL_WR(2, 2), PRED_P1
    S_LOP3_R            R23, R23, R16, LOP3_OR, CTRL_WAIT(4, 6)
    S_STS_U16           R22, 64, R23, CTRL_RD(4, 2), PRED_P1

    ; Mark p1 if 0 <= p1 < n_pool_real
    S_ISETP_U32_R       CMP_LT, P2, R21, R13, CTRL_WAIT_YLD(2, 13)
    S_SHL_I             R24, R21, 1, CTRL_ALU(6)
    S_MOV_I             R25, 0, CTRL_ALU(6)
    S_LDS_U16           R25, R24, 64, CTRL_WR(3, 2), PRED_P2
    S_LOP3_R            R25, R25, R16, LOP3_OR, CTRL_WAIT(8, 6)
    S_STS_U16           R24, 64, R25, CTRL_RD(4, 2), PRED_P2

    S_BAR_SYNC          CTRL_WAIT(16, 6)
    S_SHL_I             R16, R16, 1, CTRL_ALU(1)
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R15, 8, CTRL_YLD(13)
    S_BRA               .gu_j_lp, PRED_P0, CTRL_ALU(5)

.gu_compact_init:
    ; Group output bases: grp_pools[g*4096], grp_rmask[g*4096]
    S_IMAD_WIDE_U32_I   R6, R1, 16384, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R1, 16384, R8, CTRL_ALU(1)
    S_MOV_I             R24, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R24, R24, R3, RZ, CTRL_ALU(6)
    S_IADD3_I           R24, R24, -1, RZ, CTRL_ALU(1)   ; lane_mask_lt
    S_SHL_I             R16, R2, 2, CTRL_ALU(1)         ; warp * 4
    S_MOV_I             R14, 0, CTRL_ALU(1)             ; base = 0
    S_MOV_I             R23, 0, CTRL_ALU(6)             ; total_listed = 0
    S_ISETP_U32_I       CMP_EQ, P5, R3, 0, CTRL_ALU(6)  ; P5 = (lane == 0)

.gu_c_lp:
    S_ISETP_U32_R       CMP_GE, P0, R14, R13, CTRL_YLD(13)
    S_BRA               .gu_done, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R15, R14, R0, RZ, CTRL_ALU(6)   ; p = base + tid
    S_ISETP_U32_R       CMP_LT, P1, R15, R13, CTRL_YLD(13)
    S_SHL_I             R17, R15, 1, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(6)
    S_LDS_U16           R18, R17, 64, CTRL_WR(0, 2), PRED_P1 ; rmask
    S_ISETP_U32_I       CMP_NE, P4, R18, 0, CTRL_WAIT_YLD(1, 13)

    S_VOTE_ANY          R32, P3, P4, CTRL_YLD(13)
    S_LOP3_R            R33, R32, R24, LOP3_AND, CTRL_ALU(6)
    S_POPC              R34, R32, CTRL_WR(0, 1)
    S_POPC              R35, R33, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_STS               R16, 0, R34, CTRL_RD(4, 2), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(6)
    %assign _w 0
    %rep 8
        S_LDS           R38, RZ, (_w*4), CTRL_WR(0, 2)
        S_ISETP_U32_I   CMP_GT, P3, R2, _w, CTRL_YLD(13)
        S_IADD3_R       R37, R37, R38, RZ, CTRL_WAIT(1, 1)
        S_IADD3_R       R36, R36, R38, RZ, CTRL_ALU(6), PRED_P3
        %assign _w _w+1
    %endrep
    S_IADD3_R           R35, R35, R36, RZ, CTRL_WAIT(2, 6)
    S_IADD3_R           R35, R35, R23, RZ, CTRL_ALU(1)  ; out_pos
    S_IADD3_R           R23, R23, R37, RZ, CTRL_ALU(6)  ; total_listed += block_tot

    S_IMAD_WIDE_U32_I   R26, R35, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R35, 4, R8, CTRL_ALU(6)
    S_STG_E             R26, 0, R15, CTRL_RD(5, 1), PRED_P4
    S_STG_E             R28, 0, R18, CTRL_RD(5, 2), PRED_P4
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_IADD3_I           R14, R14, 256, RZ, CTRL_ALU(6)
    S_BRA               .gu_c_lp, PRED_PT, CTRL_ALU(5)

.gu_done:
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R26, R1, 4, R10, CTRL_ALU(6)
    S_STG_E             R26, 0, R23, CTRL_RD(5, 2), PRED_P0
    S_NOP               CTRL_WAIT(32, 1)
    FINISH
%endif
