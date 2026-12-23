; Every warp ranks one route by (expert, original slot). Each eight-byte
; job is (4*expert + ordinal%4, token*topk + rank). A leader reuses both
; weight rows for up to four activations and scatters to original slots.
KERNEL k_q4_moe_group
%ifdef Q4_MOE_X4
    ; Y=0 builds route descriptors. Other CTAs transpose independent
    ; 4x32 activation tiles for the next launch, once per input row.
    S_S2R R2, SR_CTAID_Y, CTRL_WR(0, 4)
    S_ISETP_U32_I CMP_EQ, P0, R2, 0, CTRL_WAIT_YLD(1, 13)
    S_BRA .routes, PRED_P0, CTRL_ALU(5)
.pack_x4:
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_IADD3_I R2, R2, -1, RZ, CTRL_ALU(1)
    S_MOV_C0 R3, 0x174, CTRL_ALU(6)     ; grid X
    S_IMAD_R R1, R2, R3, R1, CTRL_WAIT(3, 6)
    S_IMAD_I R1, R1, 128, R0, CTRL_ALU(1)
    S_MOV_C0 R3, 0x178, CTRL_ALU(1)     ; number of float4 vectors
    PTR R6, 5
    PTR R4, 4
    S_ISETP_U32_R CMP_GE, P0, R1, R3, CTRL_YLD(13)
    S_EXIT PRED_P0, ALU
    ; Vector i holds source i + 3*(i & -32) + 32*j for j=0..3.
    S_LOP3_I R2, R1, 0xffffffe0, LOP3_AND, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R1, 16, R6, CTRL_ALU(5)
    S_IMAD_I R2, R2, 3, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R4, R2, 4, R4, CTRL_ALU(6)
    S_LDG_E R8, R4, 0, CTRL_WR(0, 1)
    S_LDG_E R9, R4, 128, CTRL_WR(0, 1)
    S_LDG_E R10, R4, 256, CTRL_WR(1, 1)
    S_LDG_E R11, R4, 384, CTRL_WR(1, 4)
    S_STG_E_128 R6, 0, R8, CTRL_WAIT(3, 6)
    S_EXIT PRED_PT, ALU
.routes:
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    PTR                 R4, 0                          ; ids
    PTR                 R6, 1                          ; jobs
    ARG32               R8, 2                          ; routes
    S_MOV_I             R9, 256, ALU
    S_SHF_R_U32_I       R2, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, ALU
    S_IMAD_I            R3, R1, 4, R2, ALU
    S_ISETP_U32_R       CMP_GE, P0, R3, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, ALU
    ADDR                R20, R4, R3, 4
    S_LDG_E             R10, R20, 0, CTRL_WR(0, 2)
    S_MOV_I             R11, 0, ALU                    ; lower experts
    S_MOV_I             R12, 0, ALU                    ; earlier matches
    S_MOV_R             R13, R0, ALU
    S_MOV_I             R19, 0xffffffff, ALU
    S_IMIN_U32_R        R10, R10, R9, CTRL_WAIT(1, 6)
.scan:
    ADDR                R14, R4, R13, 4
    S_ISETP_U32_R       CMP_LT, P0, R13, R8, CTRL_YLD(13)
    S_LDG_E             R16, R14, 0, CTRL_WR(0, 2), PRED_P0
    S_ISETP_U32_R       CMP_LT, P1, R13, R3, CTRL_YLD(13)
    S_IMIN_U32_R        R16, R16, R9, CTRL_WAIT(1, 6), PRED_P0
    S_MOV_R             R16, R19, ALU, PRED_NP0
    S_SEL_R             R17, R16, R19, P1, ALU
    S_ISETP_U32_R       CMP_LT, P2, R16, R10, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_EQ, P3, R17, R10, CTRL_YLD(13)
    S_VOTE_ANY          R16, P4, P2, CTRL_YLD(13)
    S_VOTE_ANY          R17, P4, P3, CTRL_YLD(13)
    S_POPC              R16, R16, CTRL_WR(0, 2)
    S_POPC              R17, R17, CTRL_WR(1, 2)
    S_IADD3_I           R13, R13, 32, RZ, ALU
    S_ISUB_R            R18, R13, R0, ALU
    S_ISETP_U32_R       CMP_LT, P0, R18, R8, CTRL_YLD(13)
    S_IADD3_R           R11, R11, R16, RZ, CTRL_WAIT(1, 1)
    S_IADD3_R           R12, R12, R17, RZ, CTRL_WAIT(2, 6)
    S_BRA               .scan, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R13, R11, R12, RZ, ALU
    S_LOP3_I            R14, R12, 4-1, LOP3_AND, ALU
    ADDR                R6, R6, R13, 8
    S_IMAD_I            R14, R10, 4, R14, ALU
    S_MOV_R             R15, R3, ALU
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STG_E_64          R6, 0, R14, ALU, PRED_P0
    FINISH

; SHFL.IDX PT, Rd, Ra, Rb, 0x1f (lane selector in a register)
%macro S_SHFL_IDX_R 4-5 PRED_PT
    dq (0x00001f0000000589 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000000e0000 | (%4))
%endmacro

; Interleave the XOR butterflies without reassociating either sum.
%macro IQ4_WALK_REDUCE_PAIR 4
    %assign %%d 16
    %rep 5
        S_SHFL_BFLY %3, %1, %%d, CTRL_WR(1, 1)
        S_SHFL_BFLY %4, %2, %%d, CTRL_WR(2, 4)
        S_FADD_R %1, %1, %3, CTRL_WAIT(2, 1)
        S_FADD_R %2, %2, %4, CTRL_WAIT(4, 6)
        %assign %%d (%%d >> 1)
    %endrep
%endmacro

; Four warps compute independent output rows over the same slice.
; R42 = valid group leaders, R43 = first sorted job. Only the tag is
; needed for the ballot. A leader may own followers in the next slice.
KERNEL k_q4_moe_iq4xs_walk
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    ; Keep the launch parameters live across leaders, below the SM86
    ; register reserve. R90:R91 is the last output address in the 96-reg QMD.
    S_MOV_C0            R44, 0x16c, ALU       ; output rows
    S_MOV_C0            R45, 0x194, ALU       ; K
    S_MOV_C0            R46, 0x198, ALU       ; row stride in bytes
    S_MOV_C0            R47, 0x190, ALU       ; log2(topk)
    PTR                 R48, 0                ; jobs
    ARG32               R50, 1                ; routes
    S_SHF_R_U32_I       R12, R0, 5, CTRL_WAIT(7, 6)
    S_IMAD_I            R1, R1, 4, R12, ALU
    ; Keep IQ4_NL[lane % 16] in R27 across all leaders. Pack the
    ; signed table as bytes biased by 128. Convert the extracted byte
    ; exactly: (2^23 + byte) - (2^23 + 128).
    S_LOP3_I R7, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R6, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_MOV_I R15, 0x4b000000, CTRL_ALU(4)
    S_ISETP_U32_I CMP_GE, P0, R7, 4, CTRL_ALU(1)
    S_ISETP_U32_I CMP_GE, P1, R7, 8, CTRL_ALU(1)
    S_ISETP_U32_I CMP_GE, P2, R7, 12, CTRL_ALU(1)
    S_SHL_I R6, R6, 3, CTRL_YLD(13)
    S_MOV_I R27, 0x3f2d1801, CTRL_ALU(1)             ; -127 -104 -83 -65
    S_MOV_I R27, 0x766a5d4f, CTRL_ALU(1), PRED_P0    ;  -49  -35 -22 -10
    S_MOV_I R27, 0xa6998d81, CTRL_ALU(1), PRED_P1    ;    1   13  25  38
    S_MOV_I R27, 0xf1d9c5b5, CTRL_ALU(6), PRED_P2    ;   53   69  89 113
    S_SHF_R_U32_R R27, R27, R6, CTRL_ALU(6)
    S_LOP3_3I R27, R27, 255, R15, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FADD_I R27, R27, 0xcb000080, CTRL_ALU(6)
    ; Per-lane offsets for the eight group scales of every block.
    S_LOP3_I R22, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_MOV_I R24, 12, CTRL_ALU(5)
    S_SHL_I R23, R22, 2, CTRL_ALU(1)
    S_IMAD_I R22, R22, 2, R24, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R44, CTRL_YLD(13)
    S_EXIT              PRED_P0, ALU
    S_LOP3_I            R0, R0, 31, LOP3_AND, ALU
    S_MOV_I             R24, 1, ALU
%ifdef Q4_MOE_X4
    ; LDG.128 needs aligned tuples R56:59 and R72:75. Keep the
    ; quant byte offset and third input pointer outside those tuples.
    %define GU_OFFSET R60
    %define GU_THIRD R76
    %define GU_LANE R61
%else
    %define GU_OFFSET R56
    %define GU_THIRD R72
    %define GU_LANE R0
%endif
    S_IADD3_I           GU_OFFSET, R7, 8, RZ, ALU
    ; Only four tags contribute to this ballot. Stay in their 32-byte sector.
    S_SHL_I             R43, R2, 2, ALU
    S_LOP3_I            R2, R0, 3, LOP3_AND, ALU
    S_IADD3_R           R2, R43, R2, RZ, ALU
    S_ISETP_U32_R       CMP_LT, P0, R2, R50, CTRL_YLD(13)
    ADDR                R4, R48, R2, 8
    S_MOV_I             R6, 0xffffffff, ALU
    S_LDG_E             R6, R4, 0, CTRL_WR(0, 4), PRED_P0
    S_LOP3_I            R6, R6, 0xfffffc03, LOP3_AND, CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_VOTE_ANY          R42, P1, P0, CTRL_YLD(13)
    S_LOP3_I            R42, R42, 15, LOP3_AND, ALU
    S_ISETP_U32_I       CMP_GE, P1, R0, 16, CTRL_YLD(13)
.take:
    S_ISETP_U32_I       CMP_EQ, P0, R42, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, ALU
    ; Bits below the first leader are set in (mask-1) & ~mask.
    S_IADD3_I           R61, R42, -1, RZ, ALU
    S_LOP3_R            R12, R61, R42, LOP3_AND_NOT_B, ALU
    S_LOP3_R            R42, R42, R61, LOP3_AND, ALU
    S_POPC              R2, R12, CTRL_WR(0, 4)
    S_IADD3_R           R2, R2, R43, RZ, CTRL_WAIT(1, 6)
    ADDR                R4, R48, R2, 8
    S_IADD3_I           R12, R2, 1, RZ, ALU
    S_ISETP_U32_R       CMP_LT, P2, R12, R50, CTRL_YLD(13)
    S_MOV_I             R8, 0xffffffff, ALU
    S_LDG_E_64          R6, R4, 0, CTRL_WR(0, 2)
    S_LDG_E_64          R8, R4, 8, CTRL_WR(1, 2), PRED_P2
    ; One read per candidate, predicated on the remaining route count.
    ; A nonmatching tag cannot carry over into a neighbouring expert.
    S_MOV_I             R72, 0xffffffff, ALU
    S_MOV_I             R82, 0xffffffff, ALU
    S_IADD3_I           R12, R2, 2, RZ, ALU
    S_IADD3_I           R13, R2, 3, RZ, ALU
    S_ISETP_U32_R       CMP_LT, P3, R12, R50, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P4, R13, R50, CTRL_YLD(13)
    S_LDG_E_64          R72, R4, 16, CTRL_WR(2, 2), PRED_P3
    S_LDG_E_64          R82, R4, 24, CTRL_WR(3, 2), PRED_P4
    S_LOP3_I            R10, R6, 0xfffffc03, LOP3_AND, CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, ALU
    S_SHF_R_U32_I       R2, R6, 2, ALU
    S_IADD3_I           R12, R6, 2, RZ, ALU
    S_IADD3_I           R13, R6, 3, RZ, ALU
    S_ISETP_U32_R       CMP_EQ, P3, R72, R12, CTRL_WAIT_YLD(4, 13)
    S_ISETP_U32_R       CMP_EQ, P4, R82, R13, CTRL_WAIT_YLD(8, 13)
    S_IADD3_I           R6, R6, 1, RZ, ALU
    S_ISETP_U32_R       CMP_EQ, P2, R8, R6, CTRL_WAIT_YLD(2, 13)
    S_MOV_R             R3, R7, ALU
    S_MOV_R             R5, R9, ALU, PRED_P2
    ; The tag and slot have been consumed. Use R6:R7 for the output
    ; base so the walk can keep its descriptor in R42:R43.
    PTR                 R6, 5
    S_IMAD_R            R12, R3, R44, R1, ALU
    S_IMAD_R            R13, R5, R44, R1, ALU, PRED_P2
    ADDR                R40, R6, R12, 4
    S_IMAD_WIDE_U32_I   R70, R13, 4, R6, ALU, PRED_P2

    PTR                 R8, 4
%ifdef Q4_MOE_X4
    S_SHL_I             GU_LANE, R0, 2, ALU
%endif
    S_SHF_R_U32_R       R3, R3, R47, ALU
    S_SHF_R_U32_R       R5, R5, R47, ALU, PRED_P2
    S_IMAD_R            R3, R3, R45, GU_LANE, ALU
    S_IMAD_R            R5, R5, R45, GU_LANE, ALU, PRED_P2
    S_IMAD_WIDE_U32_I   R62, R5, 4, R8, ALU, PRED_P2
    ; R72..81 / R82..91: input VA, X lanes, Gate/Up, output VA.
    S_IMAD_R            R12, R73, R44, R1, ALU, PRED_P3
    S_IMAD_R            R13, R83, R44, R1, ALU, PRED_P4
    S_IMAD_WIDE_U32_I   R80, R12, 4, R6, ALU, PRED_P3
    S_IMAD_WIDE_U32_I   R90, R13, 4, R6, ALU, PRED_P4
    S_SHF_R_U32_R       R12, R73, R47, ALU, PRED_P3
    S_SHF_R_U32_R       R13, R83, R47, ALU, PRED_P4
    S_IMAD_R            R12, R12, R45, GU_LANE, ALU, PRED_P3
    S_IMAD_R            R13, R13, R45, GU_LANE, ALU, PRED_P4
    S_IMAD_WIDE_U32_I   GU_THIRD, R12, 4, R8, ALU, PRED_P3
    S_IMAD_WIDE_U32_I   R82, R13, 4, R8, ALU, PRED_P4
    S_MOV_I             R78, 0, ALU
    S_MOV_I             R79, 0, ALU
    S_MOV_I             R88, 0, ALU
    S_MOV_I             R89, 0, ALU
    %undef GU_LANE
    ADDR                R8, R8, R3, 4

    PTR                 R4, 2
    PTR                 R6, 3
    S_IMAD_R            R14, R2, R44, R1, ALU
    S_IMAD_WIDE_U32_R   R4, R14, R46, R4, ALU
    S_IMAD_WIDE_U32_R   R6, R14, R46, R6, ALU
    S_MOV_I             R28, 0, ALU
    S_MOV_I             R29, 0, ALU
    S_MOV_I             R68, 0, ALU
    S_MOV_I             R69, 0, ALU
    S_SHF_R_U32_I       R51, R45, 8, ALU
    ; All lanes saw the same sorted tags. Select the dot loop once
    ; per leader, not once per block. P4 still distinguishes 3 from 4.
    S_BRA               .single, PRED_NP2, CTRL_ALU(5)
    S_BRA               .two, PRED_NP3, CTRL_ALU(5)
%assign iq4_span 4
%rep 3
%if iq4_span == 2
.two:
%elif iq4_span == 1
.single:
%endif
; One loop per group size. The last load of a three-row group is predicated.
; R10..R13 are scratch.
%ifdef Q4_MOE_X4
    %assign _x1 56
    %assign _x3 72
%else
    %assign _x1 57
    %assign _x3 74
%endif

    ; Four slots per warp. Refill each slot for ib+4 after both FFMAs read x.
    ; Each slot has its own LDG barrier (1..4); shuffles use 0 and 5.
    %macro IQ4GU_LOAD 2
%ifdef Q4_MOE_X4
        ; Refill after both projections have consumed lane 3. Barrier
        ; 1 is waited on before the first FFMA of each four-lane set.
%if %2 == 0 || %2 == 7
        S_LDG_E_128     _x1, R8, ((%2 >> 2)*512), CTRL_WR(1, 2)
%if iq4_span >= 2
        S_LDG_E_128     R64, R62, ((%2 >> 2)*512), CTRL_WR(1, 2)
%endif
%if iq4_span == 4
        S_LDG_E_128     _x3, GU_THIRD, ((%2 >> 2)*512), CTRL_WR(1, 2)
        S_LDG_E_128     R84, R82, ((%2 >> 2)*512), CTRL_WR(1, 2), PRED_P4
%endif
%endif
%else
        S_LDG_E         (57 + %1), R8,  (%2)*128, CTRL_WR(1 + %1, 2)
%if iq4_span >= 2
        S_LDG_E         (64 + %1), R62, (%2)*128, CTRL_WR(1 + %1, 2)
%endif
%if iq4_span == 4
        S_LDG_E         (74 + %1), R72, (%2)*128, CTRL_WR(1 + %1, 2)
        S_LDG_E         (84 + %1), R82, (%2)*128, CTRL_WR(1 + %1, 2), PRED_P4
%endif
%endif
        S_LDG_E_U8      (32 + %1), R52, (%2)*16,  CTRL_WR(1 + %1, 2)
        S_LDG_E_U8      (36 + %1), R54, (%2)*16,  CTRL_WR(1 + %1, 2)
    %endmacro

%if iq4_span == 1
.iq4gu_blk:
%elif iq4_span == 2
.iq4gu_pair:
%else
.iq4gu_quad:
%endif
    ; Keep the original 4-byte alignment. H0 is d; H1 holds scales_h.
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 2)
    S_LDG_E             R17, R4, 4, CTRL_WR(0, 2)
    S_LDG_E             R20, R6, 0, CTRL_WR(0, 2)
    S_LDG_E             R21, R6, 4, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R52, GU_OFFSET, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, GU_OFFSET, 1, R6, CTRL_ALU(3)
    %assign _j 0
    %rep 4
        IQ4GU_LOAD _j, _j
        %assign _j _j+1
    %endrep
    S_F16_TO_F32_H0     R18, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R19, R20, CTRL_ALU(1)

    ; Each lane holds scale i=(lane & 7) of each header. R22/R23
    ; contain (12+2*i) and 4*i. Preserve d * signed_scale rounding.
    S_SHF_R_U32_R R10, R16, R22, CTRL_ALU(1)
    S_SHF_R_U32_R R11, R20, R22, CTRL_ALU(1)
    S_SHF_R_U32_R R12, R17, R23, CTRL_ALU(1)
    S_SHF_R_U32_R R13, R21, R23, CTRL_ALU(3)
    S_LOP3_3I R12, R12, 15, R15, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I R13, R13, 15, R15, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I R12, R10, 0x30, R12, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I R13, R11, 0x30, R13, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I R12, R12, 0xcb000020, CTRL_ALU(1)
    S_FADD_I R13, R13, 0xcb000020, CTRL_ALU(3)
    S_FMUL_R R12, R12, R18, CTRL_ALU(1)
    S_FMUL_R R13, R13, R19, CTRL_ALU(4)
    %assign _ib 0
    %rep 8
        %assign _j (_ib & 3)
        ; Issue both broadcasts before waiting for this slot's X and
        ; quantized bytes. Drain 0 and 5 before the codebook lookups.
        S_SHFL_IDX R25, R12, _ib, CTRL_WR(0, 1)
        S_SHFL_IDX R26, R13, _ib, CTRL_WR(5, 2)
        S_NOP CTRL_WAIT(2 << _j, 1)
        S_SHF_R_U32_I (32 + _j), (32 + _j), 4, CTRL_ALU(1), PRED_P1
        S_SHF_R_U32_I (36 + _j), (36 + _j), 4, CTRL_ALU(2), PRED_P1
        S_NOP CTRL_WAIT(33, 2)
        S_SHFL_IDX_R R30, R27, (32 + _j), CTRL_WR(0, 1)
        S_SHFL_IDX_R R31, R27, (36 + _j), CTRL_WR(5, 4)
        S_FMUL_R            R30, R30, R25, CTRL_WAIT(1, 1)
        S_FMUL_R            R31, R31, R26, CTRL_WAIT(32, 3)
        S_FFMA_R            R28, R30, (_x1 + _j), R28, CTRL_ALU(1)
        S_FFMA_R            R29, R31, (_x1 + _j), R29, CTRL_ALU(1)
%if iq4_span >= 2
        S_FFMA_R            R68, R30, (64 + _j), R68, CTRL_ALU(1)
        S_FFMA_R            R69, R31, (64 + _j), R69, CTRL_ALU(1)
%endif
%if iq4_span == 4
        S_FFMA_R            R78, R30, (_x3 + _j), R78, CTRL_ALU(1)
        S_FFMA_R            R79, R31, (_x3 + _j), R79, CTRL_ALU(1)
        S_FFMA_R            R88, R30, (84 + _j), R88, CTRL_ALU(1), PRED_P4
        S_FFMA_R            R89, R31, (84 + _j), R89, CTRL_ALU(1), PRED_P4
%endif
        %if _ib < 4
            IQ4GU_LOAD _j, _ib+4
        %endif
        %assign _ib _ib+1
    %endrep
    %unmacro IQ4GU_LOAD 2
    %undef _x1
    %undef _x3
    S_IMAD_WIDE_U32_I   R4, R24, 136, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R24, 136, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R24, 1024, R8, CTRL_ALU(1)
%if iq4_span >= 2
    S_IMAD_WIDE_U32_I   R62, R24, 1024, R62, CTRL_ALU(1)
%endif
%if iq4_span == 4
    S_IMAD_WIDE_U32_I   GU_THIRD, R24, 1024, GU_THIRD, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R82, R24, 1024, R82, CTRL_ALU(1), PRED_P4
%endif
    S_IADD3_I           R51, R51, -1, RZ, ALU
    S_ISETP_U32_I       CMP_NE, P0, R51, 0, CTRL_YLD(13)
%if iq4_span == 4
    S_BRA               .iq4gu_quad, PRED_P0, CTRL_ALU(5)
%elif iq4_span == 2
    S_BRA               .iq4gu_pair, PRED_P0, CTRL_ALU(5)
%else
    S_BRA               .iq4gu_blk, PRED_P0, CTRL_ALU(5)
%endif
%if iq4_span > 1
    S_BRA               .reduce, PRED_PT, CTRL_ALU(5)
%endif
%assign iq4_span iq4_span/2
%endrep
%undef iq4_span
.reduce:
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    %assign _pair 0
    %rep 4
        %if _pair == 0
            %assign _g 28
            %assign _dst 40
        %else
            %assign _g (58 + 10*_pair)
            %assign _dst (_g+2)
        %endif
        ; R20:R21 and barriers 1:2 are free after both K projections.
        IQ4_WALK_REDUCE_PAIR _g, (_g+1), R20, R21
        SIGMOID         _g, R20
        S_FMUL_R        _g, _g, R20, ALU
        S_FMUL_R        _g, _g, (_g+1), ALU
        S_STG_E         _dst, 0, _g, CTRL_RD(3, 2), PRED_P0
        %if _pair == 0
            S_BRA       .take, PRED_NP2, CTRL_WAIT(8, 5)
        %elif _pair == 1
            S_BRA       .take, PRED_NP3, CTRL_WAIT(8, 5)
        %elif _pair == 2
            S_BRA       .take, PRED_NP4, CTRL_WAIT(8, 5)
        %else
            S_BRA       .take, PRED_PT, CTRL_WAIT(8, 5)
        %endif
        %assign _pair _pair+1
    %endrep
    FINISH

%undef GU_OFFSET
%undef GU_THIRD
%unmacro S_SHFL_IDX_R 4-5
%unmacro IQ4_WALK_REDUCE_PAIR 4
