%include "wide_q6.inc"

; Dispatch only complete pairs to the interleaved butterflies. An odd
; last row takes the same reduction as the solo kernel, in R48.
%macro WIDE_REDUCE_PAIRS 1
    %assign %%i 0
    %rep %1/2
        S_ISETP_U32_I CMP_LE, P0, R64, (%%i+1), CTRL_YLD(13)
        S_BRA %%single %+ %%i, PRED_P0, CTRL_ALU(5)
        ; R22:R23 are dead after the dot product. Prepare the second
        ; address under the butterflies; drain both stores together.
        S_IMAD_WIDE_U32_I R22, R2, 4, R6, CTRL_ALU(1)
        REDUCE_FP32_PAIR (48+%%i), (49+%%i), R20, R21
        S_STG_E R6, 0, (48+%%i), CTRL_RD(5, 2), PRED_P2
        S_STG_E R22, 0, (49+%%i), CTRL_RD(5, 2), PRED_P2
%if %%i+2 < %1
        S_IMAD_WIDE_U32_I R6, R2, 4, R22, CTRL_WAIT(32, 6)
%endif
        %assign %%i %%i+2
    %endrep
    S_EXIT PRED_PT, CTRL_WAIT(32, 5)
    %rep %1/2
        %assign %%i %%i-2
%%single %+ %%i:
        S_ISETP_U32_I CMP_LE, P0, R64, %%i, CTRL_YLD(13)
        S_EXIT PRED_P0, CTRL_ALU(5)
%if %%i
        S_MOV_R R48, (48+%%i), CTRL_ALU(6)
        S_BRA %%odd, PRED_PT, CTRL_ALU(5)
%endif
    %endrep
%%odd:
    WIDE_SUM R48
    S_STG_E R6, 0, R48, CTRL_ALU(6), PRED_P2
%endmacro

; Separate output streams with the original token stride. Keep R1 as
; the global column until every accumulator has consumed its weights.
%macro WIDE_OUTPUT 2-3 0
    S_MOV_C0 R6, 0x160, CTRL_ALU(1)
    S_MOV_C0 R7, 0x164, CTRL_ALU(1)
%if %3
    S_MOV_I R2, 8192, CTRL_ALU(6)
    S_ISETP_U32_I CMP_GE, P0, R1, 8192, CTRL_YLD(13)
%if %3 == 3
    S_ISETP_U32_I CMP_GE, P1, R1, 8704, CTRL_YLD(13)
%endif
    S_MOV_C0 R6, 0x190, CTRL_ALU(1), PRED_P0
    S_MOV_C0 R7, 0x194, CTRL_ALU(1), PRED_P0
%if %3 == 2
    S_MOV_I R2, 4096, CTRL_ALU(1), PRED_P0
%else
    S_MOV_I R2, 512, CTRL_ALU(1), PRED_P0
%endif
    S_IADD3_I R1, R1, -8192, RZ, CTRL_ALU(6), PRED_P0
%if %3 == 3
    S_MOV_C0 R6, 0x198, CTRL_ALU(1), PRED_P1
    S_MOV_C0 R7, 0x19c, CTRL_ALU(1), PRED_P1
    S_IADD3_I R1, R1, -512, RZ, CTRL_ALU(6), PRED_P1
%endif
%else
    S_MOV_C0 R2, %2, CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_I R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P2, R0, 0, CTRL_ALU(6)
    WIDE_REDUCE_PAIRS %1
    FINISH
%endmacro

%macro WIDE_Q6 1
    WIDE_Q6_ACCUM %1
    WIDE_OUTPUT %1, 0x178
%endmacro

; Planar Q8_0, same Q8_1 input ABI as Q6_K. One 32-byte block per
; lane per 1024 columns. R16..23 and R34 are shared by all tokens.
%macro WIDE_Q8_DOT 2
    WIDE_INPUT %1, R26
    S_LDG_E_128 R40, R30, 0, CTRL_WR(2, 1)
    S_LDG_E_128 R44, R30, 16, CTRL_WR(3, 1)
    S_LDG_E R35, R32, 0, CTRL_WR(4, 4)
    S_IDP4A_S8 R24, R16, R40, RZ, CTRL_WAIT(4, 1)
    S_IDP4A_S8 R25, R20, R44, RZ, CTRL_WAIT(8, 4)
    %assign %%i 1
    %rep 3
        S_IDP4A_S8 R24, (16+%%i), (40+%%i), R24, CTRL_ALU(1)
        S_IDP4A_S8 R25, (20+%%i), (44+%%i), R25, CTRL_ALU(4)
        %assign %%i %%i+1
    %endrep
    S_FMUL_R R35, R34, R35, CTRL_WAIT(16, 1)
    S_IADD3_R R24, R24, R25, RZ, CTRL_ALU(6)
    S_I2F_S32 R24, R24, CTRL_WR(1, 6)
    S_FFMA_R %2, R24, R35, %2, CTRL_WAIT(2, 4)
%endmacro

%macro WIDE_HEADER 1-2 0
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R2, 0x178, CTRL_ALU(1)
    S_MOV_C0 R4, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R3, 0x180, CTRL_ALU(1)
    S_MOV_C0 R6, 0x168, CTRL_ALU(1)
    S_MOV_C0 R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x170, CTRL_ALU(1)
    S_MOV_C0 R9, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x188, CTRL_ALU(1)
    S_MOV_C0 R27, 0x18c, CTRL_ALU(1)
    S_MOV_I R28, 1, CTRL_ALU(1)
    WIDE_INIT %1, 0x184
    S_SHF_R_U32_I R5, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(4)
%if %2 == 3
    ; K/V are separate planar allocations. Select the exact base and
    ; local column, including when either tensor is below Q in memory.
    S_ISETP_U32_I CMP_GE, P0, R1, 8192, CTRL_YLD(13)
    S_ISETP_U32_I CMP_GE, P1, R1, 8704, CTRL_YLD(13)
    S_MOV_R R12, R1, CTRL_ALU(1)
    S_MOV_C0 R6, 0x1a0, CTRL_ALU(1), PRED_P0
    S_MOV_C0 R7, 0x1a4, CTRL_ALU(1), PRED_P0
    S_IADD3_I R12, R1, -8192, RZ, CTRL_ALU(6), PRED_P0
    S_MOV_C0 R6, 0x1a8, CTRL_ALU(1), PRED_P1
    S_MOV_C0 R7, 0x1ac, CTRL_ALU(1), PRED_P1
    S_IADD3_I R12, R1, -8704, RZ, CTRL_ALU(6), PRED_P1
    S_IMAD_WIDE_U32_R R6, R12, R3, R6, CTRL_ALU(6)
%else
    S_IMAD_WIDE_U32_R R6, R1, R3, R6, CTRL_ALU(6)
%endif
%endmacro

%macro WIDE_Q8 1-2 0
%if %2
KERNEL k_gemm_q8kv_wide_b %+ %1
%else
KERNEL k_gemm_q8_wide_b %+ %1
%endif
    WIDE_HEADER %1, %2
    S_IMAD_I R14, R0, 2, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R14, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R0, 32, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R0, 32, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R26, R0, 8, R26, CTRL_ALU(1)
    S_SHF_R_U32_I R5, R4, 2, CTRL_ALU(1)
    S_SHF_R_U32_I R3, R4, 10, CTRL_ALU(6)
%%block:
    S_LDG_E_128 R16, R6, 0, CTRL_WR(1, 1)
    S_LDG_E_128 R20, R6, 16, CTRL_WR(1, 1)
    S_LDG_E_U16 R34, R10, 0, CTRL_WR(1, 4)
    S_F16_TO_F32_H0 R34, R34, CTRL_WAIT(2, 6)
    WIDE_ROWS %1, WIDE_Q8_DOT
    S_IADD3_I R3, R3, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R28, 1024, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R28, 1024, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R28, 64, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R26, R28, 256, R26, CTRL_ALU(2)
    S_ISETP_U32_I CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA %%block, PRED_P1, CTRL_ALU(5)
    WIDE_OUTPUT %1, 0x178, %2
%endmacro

; The two GDN projections have K=2048. A warp consumes four GGUF
; blocks per stage, just like k_mv_q5kg. The minimum term uses sums
; of the quantized activation bytes, not the original FP32 values.
%macro WIDE_Q5_DOT 2
    S_LDG_E_128 R32, R8,  (2048*%1), CTRL_WR(1, 1)
    S_LDG_E_128 R36, R8,  (2048*%1+32), CTRL_WR(1, 1)
    S_LDG_E_128 R40, R10, (512*%1), CTRL_WR(2, 4)
    S_NOP CTRL_WAIT(2, 1)
    %assign %%i 0
    %assign %%prev_lo RZ
    %assign %%prev_hi RZ
    %assign %%sum_lo RZ
    %assign %%sum_hi RZ
    %rep 4
        S_IDP4A_S8 R24, (72+%%i), (32+%%i), %%prev_lo, CTRL_ALU(1)
        S_IDP4A_S8 R25, (76+%%i), (36+%%i), %%prev_hi, CTRL_ALU(1)
        S_IDP4A_S8 R26, R21, (32+%%i), %%sum_lo, CTRL_ALU(1)
        S_IDP4A_S8 R27, R21, (36+%%i), %%sum_hi, CTRL_ALU(3)
        %assign %%prev_lo R24
        %assign %%prev_hi R25
        %assign %%sum_lo R26
        %assign %%sum_hi R27
        %assign %%i %%i+1
    %endrep
    S_I2F_S32 R24, R24, CTRL_WR(1, 1)
    S_I2F_S32 R25, R25, CTRL_WR(3, 1)
    S_I2F_S32 R26, R26, CTRL_WR(4, 1)
    S_I2F_S32 R27, R27, CTRL_WR(5, 4)
    S_FMUL_R R24, R24, R40, CTRL_WAIT(62, 1)
    S_FMUL_R R25, R25, R42, CTRL_ALU(1)
    S_FMUL_R R26, R26, R40, CTRL_ALU(1)
    S_FMUL_R R27, R27, R42, CTRL_ALU(6)
    S_FMUL_R R24, R24, R16, CTRL_ALU(1)
    S_FMUL_R R26, R26, R18, CTRL_ALU(6)
    S_FFMA_R R24, R25, R17, R24, CTRL_ALU(1)
    S_FFMA_R R26, R27, R19, R26, CTRL_ALU(6)
    S_FFMA_R %2, R22, R24, %2, CTRL_ALU(6)
    S_FFMA_NEGA_R %2, R23, R26, %2, CTRL_ALU(6)
%endmacro


%macro WIDE_Q5 1-2 0
%if %2
KERNEL k_gemm_q5z_wide_b %+ %1
%else
KERNEL k_gemm_q5_wide_b %+ %1
%endif
    EMIT_MV_KG 5, 176, 1
    WIDE_INIT %1, 0x18c
%%block:
    S_LDG_E_128 R24, R6, 48, CTRL_WR(1, 1)
    S_LDG_E_128 R44, R14, 16, CTRL_WR(1, 1)
    S_LDG_E_128 R28, R4, 0, CTRL_WR(1, 4)
    MVG_COMPUTE R24, R28, R32, R40, R44, 2, PRED_PT, 1, 1
    S_LOP3_3I R80, R31, 0x0f0f0f0f, R80, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I R81, R82, 0x0f0f0f0f, R81, LOP3_AB_OR_C, CTRL_ALU(6)
    S_MOV_R R83, R80, CTRL_ALU(1), PRED_P5
    S_MOV_R R84, R81, CTRL_ALU(6), PRED_P5
    S_PRMT_I R82, R83, 0x5410, R84, CTRL_ALU(1), PRED_NP6
    S_PRMT_I R82, R83, 0x7632, R84, CTRL_ALU(6), PRED_P6
    S_F16_TO_F32_H0 R22, R28, CTRL_ALU(1)
    S_F16_TO_F32_H1 R23, R28, CTRL_ALU(1)
    S_PRMT_I R16, R82, 0x4440, RZ, CTRL_ALU(1)
    S_PRMT_I R17, R82, 0x4441, RZ, CTRL_ALU(1)
    S_PRMT_I R18, R82, 0x4442, RZ, CTRL_ALU(1)
    S_PRMT_I R19, R82, 0x4443, RZ, CTRL_ALU(6)
    S_I2F_S32 R16, R16, CTRL_WR(1, 1)
    S_I2F_S32 R17, R17, CTRL_WR(2, 1)
    S_I2F_S32 R18, R18, CTRL_WR(3, 1)
    S_I2F_S32 R19, R19, CTRL_WR(4, 4)
    S_NOP CTRL_WAIT(30, 1)
    WIDE_ROWS %1, WIDE_Q5_DOT
    S_IADD3_I R3, R3, 4, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R13, 704, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R13, 704, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R14, R13, 704, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R13, 1024, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R13, 256, R10, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P1, R3, R2, CTRL_YLD(13)
    S_BRA %%block, PRED_P1, CTRL_ALU(5)
    WIDE_OUTPUT %1, 0x180, %2
%endmacro

; --no-kq-gemm keeps the FP32 association of k_gemv_q5k_1w.
; R24..31 hold two sets of four unpacked 5-bit values as floats.
%macro WIDE_Q5F_DOT 2
    S_LDG_E_128 R16, R8, (8192*%1), CTRL_WR(1, 1)
    S_LDG_E_128 R20, R8, (8192*%1+128), CTRL_WR(2, 4)
    S_NOP CTRL_WAIT(6, 1)
    %assign %%i 0
    %rep 2
        %assign %%q (24+4*%%i)
        %assign %%x (16+4*%%i)
        %assign %%dot (38+2*%%i)
        %assign %%sum (39+2*%%i)
        S_FMUL_R %%dot, %%q, %%x, CTRL_ALU(1)
        S_FMUL_R R42, (%%q+1), (%%x+1), CTRL_ALU(1)
        S_FADD_R %%sum, %%x, (%%x+1), CTRL_ALU(1)
        S_FADD_R R43, (%%x+2), (%%x+3), CTRL_ALU(4)
        S_FFMA_R %%dot, (%%q+2), (%%x+2), %%dot, CTRL_ALU(1)
        S_FFMA_R R42, (%%q+3), (%%x+3), R42, CTRL_ALU(1)
        S_FADD_R %%sum, %%sum, R43, CTRL_ALU(4)
        S_FADD_R %%dot, %%dot, R42, CTRL_ALU(4)
        %assign %%i %%i+1
    %endrep
    S_FMUL_R R38, R32, R38, CTRL_ALU(1)
    S_FMUL_R R39, R33, R39, CTRL_ALU(6)
    S_FFMA_R R38, R34, R40, R38, CTRL_ALU(1)
    S_FFMA_R R39, R35, R41, R39, CTRL_ALU(6)
    S_FFMA_R %2, R36, R38, %2, CTRL_ALU(6)
    S_FFMA_NEGA_R %2, R37, R39, %2, CTRL_ALU(6)
%endmacro

%macro WIDE_Q5F 1
KERNEL k_gemm_q5f_wide_b %+ %1
    WIDE_HEADER %1
    S_SHF_R_U32_I R5, R0, 3, CTRL_ALU(1)
    S_LOP3_I R12, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R13, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_ISETP_U32_I CMP_NE, P5, R13, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R0, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R44, R12, 4, R6, CTRL_ALU(1)
    S_IMAD_I R5, R5, 16, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R8, R5, 16, R8, CTRL_ALU(1)
    S_SHF_R_U32_I R3, R4, 8, CTRL_ALU(1)
    S_MOV_I R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I R4, F32_MAGIC_B1, CTRL_ALU(6)
    S_MOV_I R46, 1, CTRL_ALU(1)
%%block:
    S_LDG_E_128 R12, R6, 0, CTRL_WR(1, 1)
    S_LDG_E R16, R10, 48, CTRL_WR(1, 1)
    S_LDG_E R17, R44, 16, CTRL_WR(1, 4)
    S_NOP CTRL_WAIT(2, 1)
    S_SHF_R_U32_I R17, R17, 4, CTRL_ALU(6), PRED_P4
    S_SHF_R_U32_I R17, R17, 2, CTRL_ALU(6), PRED_P5
    S_LOP3_I R18, R17, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R19, R17, 0x02020202, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R18, R18, 4, CTRL_ALU(1)
    S_SHL_I R19, R19, 3, CTRL_ALU(1)
    S_SHF_R_U32_I R17, R16, 4, CTRL_ALU(6)
    S_LOP3_3I R16, R16, 0x0f0f0f0f, R18, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I R17, R17, 0x0f0f0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_SHF_R_U32_I R18, R16, 16, CTRL_ALU(1)
    S_SHF_R_U32_I R19, R17, 16, CTRL_ALU(6)
    %assign %%i 0
    %rep 4
        %assign %%v (16+(%%i >> 1)+2*(%%i & 1))
        S_LOP3_3I (24+2*%%i), %%v, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I (25+2*%%i), %%v, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
    S_SHF_R_U32_I R16, R13, 2, CTRL_ALU(1)
    S_SHF_R_U32_I R17, R14, 2, CTRL_ALU(1)
    S_SHF_R_U32_I R18, R15, 4, CTRL_ALU(6)
    S_LOP3_I R16, R16, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R17, R17, 0x30303030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I R13, R15, 0x0f0f0f0f, R16, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_LOP3_3I R14, R18, 0x0f0f0f0f, R17, LOP3_AB_OR_C, CTRL_ALU(6), PRED_P4
    S_SHF_R_U32_I R13, R13, 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I R14, R14, 16, CTRL_ALU(6), PRED_P5
    S_LOP3_3I R32, R13, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I R33, R14, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I R34, R13, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I R35, R14, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(6)
    S_F16_TO_F32_H0 R36, R12, CTRL_ALU(1)
    S_F16_TO_F32_H1 R37, R12, CTRL_ALU(1)
    %assign %%i 0
    %rep 4
        S_FADD_I (24+2*%%i), (24+2*%%i), F32_NEG_MAGIC_B0, CTRL_ALU(1)
        S_FADD_I (25+2*%%i), (25+2*%%i), F32_NEG_MAGIC_B1, CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
    S_FADD_I R32, R32, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I R33, R33, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I R34, R34, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I R35, R35, F32_NEG_MAGIC_B1, CTRL_ALU(6)
    WIDE_ROWS %1, WIDE_Q5F_DOT
    S_IADD3_I R3, R3, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R46, 176, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R46, 176, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R44, R46, 176, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R46, 1024, R8, CTRL_ALU(2)
    S_ISETP_U32_I CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA %%block, PRED_P1, CTRL_ALU(5)
    WIDE_OUTPUT %1, 0x178
%endmacro

%assign wide_width 4
%rep 3
    WIDE_Q8 wide_width
    WIDE_Q5 wide_width
    WIDE_Q5F wide_width
    WIDE_Q5 wide_width, 2
    WIDE_Q8 wide_width, 3
    %assign wide_width wide_width*2
%endrep
%undef wide_width
