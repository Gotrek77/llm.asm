; SM86/89. One warp per output column, four warps per CTA. Keep a
; register sum for each independent token and unpack W once per K tile.
; The live count replaces the solo flags field. No add-res or sigmoid.
; R64 is warp uniform: a partial tile never loads an inactive activation.
%macro WIDE_INIT 2
    S_MOV_C0 R64, %2, CTRL_ALU(1)
    %assign %%i 0
    %rep %1
        S_MOV_I (48+%%i), F32_ZERO, CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
%endmacro

%macro WIDE_ROWS 2
    %assign %%i 0
    %rep %1
        S_ISETP_U32_I CMP_LE, P0, R64, %%i, CTRL_YLD(13)
        S_BRA %%end, PRED_P0, CTRL_ALU(5)
        %2 %%i, (48+%%i)
        %assign %%i %%i+1
    %endrep
%%end:
%endmacro

%macro WIDE_SUM 1
    %assign %%d 16
    %rep 5
        S_SHFL_BFLY R20, %1, %%d, CTRL_WR(1, 4)
        S_FADD_R %1, %1, R20, CTRL_WAIT(2, 6)
        %assign %%d (%%d >> 1)
    %endrep
%endmacro

; One byte per activation, one FP32 (scale,sum) pair per 32.
%macro WIDE_INPUT 2
    S_IMAD_WIDE_U32_I R30, R4, %1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R32, R5, %1, %2, CTRL_ALU(6)
%endmacro

; Native Q6_K lane mapping and accumulation order. R40:R41 contain
; the unpacked signed weights, R42:R43 the two sub-block scales.
%macro WIDE_Q6_LOAD 2
    S_LDG_E R25, %1, 0,  CTRL_WR(3, 1)
    S_LDG_E R26, %1, 64, CTRL_WR(3, 1)
    S_LDG_E R27, %2, 0,  CTRL_WR(4, 1)
    S_LDG_E R37, %2, 16, CTRL_WR(4, 4)
%endmacro

%macro WIDE_Q6_DOT 2
    WIDE_INPUT %1, R22
    WIDE_Q6_LOAD R30, R32
    S_IDP4A_S8 R25, R40, R25, RZ, CTRL_WAIT(8, 1)
    S_IDP4A_S8 R26, R41, R26, RZ, CTRL_ALU(6)
    S_I2F_S32 R25, R25, CTRL_WR(1, 1)
    S_I2F_S32 R26, R26, CTRL_WR(2, 1)
    S_FMUL_R R27, R42, R27, CTRL_WAIT(16, 1)
    S_FMUL_R R37, R43, R37, CTRL_ALU(6)
    S_FMUL_R R25, R25, R27, CTRL_WAIT(6, 6)
    S_FFMA_R R25, R26, R37, R25, CTRL_ALU(6)
    S_FFMA_R %2, R24, R25, %2, CTRL_ALU(4)
%endmacro

; Entered from the same prologue as k_matvec_q6_k_q8_1.
%macro WIDE_Q6_ACCUM 1
    WIDE_INIT %1, 0x184
    S_MOV_R R4, R3, CTRL_ALU(1)
    S_SHF_R_U32_I R5, R3, 2, CTRL_ALU(1)
    S_SHF_R_U32_I R3, R3, 8, CTRL_ALU(6)
%%block:
    EMIT_Q6K_DP4A_LD_A PRED_PT
    EMIT_Q6K_DP4A_COMPUTE R16, R17, R18, R19, R20, R21, R24, 2, 1
    WIDE_ROWS %1, WIDE_Q6_DOT
    EMIT_Q6K_DP4A_ADVANCE R3, 1
    S_BRA %%block, PRED_P1, CTRL_ALU(5)
%endmacro
