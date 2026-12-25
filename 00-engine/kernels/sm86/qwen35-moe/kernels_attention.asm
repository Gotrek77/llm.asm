; Online softmax of the 8 scores in R48..55: two query rows, four key columns a
; lane, over the four lanes of a row. Both rows advance together.
%define FLASH_BUF(b) (64+(b)*16+((b)!=0)*112)
%define FLASH_T(r,n) (240+(r)*6+(n))
; A MUFU must not set a write barrier that another one still holds, so take
; barriers 2 to 5 in turn and wait for each before its reuse.
%macro FLASH_EX2 2
    S_MUFU MUFU_EX2, %1, %2, CTRL_WR_WAIT(2+(_x&3), (_x>3)*(4<<(_x&3)), 1)
    %assign _x _x+1
%endmacro
%macro FLASH_SOFTMAX 0
    %assign _x 0
    %assign _r 0
    %rep 2
        S_FMAX_R FLASH_T(_r,0), (48+2*_r), (49+2*_r), CTRL_ALU(1)
        S_FMAX_R FLASH_T(_r,1), (52+2*_r), (53+2*_r), CTRL_ALU(6)
        S_FMAX_R FLASH_T(_r,0), FLASH_T(_r,0), FLASH_T(_r,1), CTRL_ALU(6)
        S_SHFL_BFLY FLASH_T(_r,3), FLASH_T(_r,0), 2, CTRL_WR(4, 2)
        %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 2
        S_FMAX_R FLASH_T(_r,4), FLASH_T(_r,0), FLASH_T(_r,3), CTRL_WAIT((_r==0)*16, 6)
        %assign _r _r+1
    %endrep
    S_SHFL_BFLY FLASH_T(0,5), FLASH_T(0,4), 1, CTRL_WR(4, 2)
    S_SHFL_BFLY FLASH_T(1,5), FLASH_T(1,4), 1, CTRL_WR(4, 2)
    %assign _r 0
    %rep 2
        S_FMAX_R FLASH_T(_r,0), FLASH_T(_r,4), FLASH_T(_r,5), CTRL_WAIT((_r==0)*16, 6)
        S_FMAX_R FLASH_T(_r,0), FLASH_T(_r,0), (40+_r), CTRL_ALU(6)
        S_FSUB_R FLASH_T(_r,1), (40+_r), FLASH_T(_r,0), CTRL_ALU(1)
        S_MOV_R (40+_r), FLASH_T(_r,0), CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FSUB_R _s, _s, FLASH_T(_r,0), CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FMUL_I FLASH_T(_r,1), FLASH_T(_r,1), F32_LOG2E, CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FMUL_I _s, _s, F32_LOG2E, CTRL_ALU(1+(_j==3)*5)
            %assign _j _j+1
        %endrep
        FLASH_EX2 FLASH_T(_r,2), FLASH_T(_r,1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            FLASH_EX2 _s, _s
            %assign _j _j+1
        %endrep
        %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 2
        S_FADD_R FLASH_T(_r,0), (48+2*_r), (49+2*_r), CTRL_WAIT((_r==0)*60, 1)
        S_FADD_R FLASH_T(_r,1), (52+2*_r), (53+2*_r), CTRL_ALU(1)
        %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 2
        %assign _j 0
        %rep 8
            S_FMUL_R (160+4*_j+2*_r), (160+4*_j+2*_r), FLASH_T(_r,2), CTRL_ALU(1)
            S_FMUL_R (161+4*_j+2*_r), (161+4*_j+2*_r), FLASH_T(_r,2), CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FADD_R FLASH_T(_r,0), FLASH_T(_r,0), FLASH_T(_r,1), CTRL_ALU(6)
        S_SHFL_BFLY FLASH_T(_r,3), FLASH_T(_r,0), 2, CTRL_WR(4, 2)
        %assign _r _r+1
    %endrep
    S_FADD_R FLASH_T(0,4), FLASH_T(0,0), FLASH_T(0,3), CTRL_WAIT(16, 1)
    S_FADD_R FLASH_T(1,4), FLASH_T(1,0), FLASH_T(1,3), CTRL_ALU(6)
    S_SHFL_BFLY FLASH_T(0,5), FLASH_T(0,4), 1, CTRL_WR(4, 2)
    S_SHFL_BFLY FLASH_T(1,5), FLASH_T(1,4), 1, CTRL_WR(4, 2)
    S_FADD_R FLASH_T(0,0), FLASH_T(0,4), FLASH_T(0,5), CTRL_WAIT(16, 1)
    S_FADD_R FLASH_T(1,0), FLASH_T(1,4), FLASH_T(1,5), CTRL_ALU(6)
    S_FFMA_R R42, R42, FLASH_T(0,2), FLASH_T(0,0), CTRL_ALU(1)
    S_FFMA_R R43, R43, FLASH_T(1,2), FLASH_T(1,0), CTRL_ALU(1)
%endmacro
; Head dimension 256, FP16 cache. One warp computes 16 queries and a
; 64-channel value panel. The host selects complete 16-token causal tiles.
; R96..159 hold all Q fragments. R160..191 hold the FP32 output fragments.
; FLASH256 %1 emits that one-warp kernel; grid z picks the panel. The FLASH_*
; macros are shared with k_flash256_decode below, where four warps each score one
; key tile and share the result through shared memory: R64..79 and R192..239
; (FLASH_BUF) buffer keys, then values; 2 KiB of staged values per warp, then
; 1 KiB of scores per warp at FLASH_SCORES. Prefill's four-warp kernel is P23's
; k_flash256_half_4w (kernels_sm120_prefill.asm).
%define FLASH_SCORES 0x2000
; Score this warp's key tile: R92 and R94 point at the lane's two rows of K.
%macro FLASH_SCORE 0
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    ; Load the whole key tile at once. Barrier _b guards FLASH_BUF(_b).
    %assign _k 0
    %rep 16
        %assign _b (_k>>2)
        %assign _g (FLASH_BUF(_b)+4*(_k&3))
        S_LDG_E (_g),   R92, (_k*32),    CTRL_WR(_b, 1)
        S_LDG_E (_g+1), R92, (_k*32+16), CTRL_WR(_b, 1)
        S_LDG_E (_g+2), R94, (_k*32),    CTRL_WR(_b, 1)
        S_LDG_E (_g+3), R94, (_k*32+16), CTRL_WR(_b, 1)
        %assign _k _k+1
    %endrep
    %assign _k 0
    %rep 16
        %assign _b (_k>>2)
        %assign _g (FLASH_BUF(_b)+4*(_k&3))
        S_HMMA_16816_F32 R48, (96+4*_k), (_g), R48, CTRL_WAIT(((_k&3)==0) << _b, 4)
        S_HMMA_16816_F32 R52, (96+4*_k), (_g+2), R52, CTRL_ALU(4)
        %assign _k _k+1
    %endrep
%endmacro
%macro FLASH_SCALE 0
    %assign _i 0
    %rep 8
        S_FMUL_I (48+_i), (48+_i), 0x3d800000, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
%endmacro
; Share the scores, then reduce the group's four tiles in order.
%macro FLASH_REDUCE 0
    S_NOP CTRL_ALU(6)
    S_STS_128 R46, FLASH_SCORES, R48, CTRL_RD(RB120(4), 2)
    S_STS_128 R46, (FLASH_SCORES+16), R52, CTRL_RD(RB120(4), 2)
    S_BAR_SYNC CTRL_WAIT(WB120(16), 6)
    ; Barriers 0 and 1 still guard the pending values: the rest uses 2 to 5.
    %assign _t 0
    %rep 4
        S_ISETP_U32_R CMP_EQ, P4, R38, R39, CTRL_ALU(1)
        S_LDS_128 R48, R44, (FLASH_SCORES+_t*1024), CTRL_WR(4, 2)
        S_LDS_128 R52, R44, (FLASH_SCORES+_t*1024+16), CTRL_WR(4, 2)
        S_NOP CTRL_WAIT(16, 1)
        FLASH_SOFTMAX
        S_F32_TO_F16_PACK R56, R49, R48, CTRL_ALU(1)
        S_F32_TO_F16_PACK R57, R51, R50, CTRL_ALU(1)
        S_F32_TO_F16_PACK R58, R53, R52, CTRL_ALU(1)
        S_F32_TO_F16_PACK R59, R55, R54, CTRL_ALU(6)
        %assign _i 0
        %rep 4
            S_STS_128 R30, (_i*512), (FLASH_BUF(_t)+4*_i), CTRL_RD_WAIT(4, (1 << (_t>>1)), 1)
            %assign _i _i+1
        %endrep
        S_BAR_SYNC CTRL_WAIT(16, 6)
        %assign _i 0
        %rep 4
            S_LDSM_16_MT88_4 (FLASH_BUF(_t)+4*_i), R31, (_i*32), CTRL_WR(4+(_i>>1), 1)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 8
            S_HMMA_16816_F32 (160+4*_i), R56, (FLASH_BUF(_t)+2*_i), (160+4*_i), CTRL_WAIT(((_i&3)==0) << (4+(_i>>2)), 4)
            %assign _i _i+1
        %endrep
        S_IADD3_I R38, R38, 16, RZ, CTRL_ALU(1)
        S_BRA .last, PRED_P4, CTRL_ALU(5)
        %assign _t _t+1
    %endrep
%endmacro
%macro FLASH_LOAD_Q 0
    ; Each lane owns two adjacent channels of query g and query g+8.
    %assign _k 0
    %rep 16
        S_LDG_E_64 R64, R10, (_k*64), CTRL_WR(0, 1)
        S_LDG_E_64 R66, R12, (_k*64), CTRL_WR(1, 1)
        S_LDG_E_64 R68, R10, (_k*64+32), CTRL_WR(2, 1)
        S_LDG_E_64 R70, R12, (_k*64+32), CTRL_WR(3, 1)
        S_F32_TO_F16_PACK (96+_k*4), R65, R64, CTRL_WAIT(1, 1)
        S_F32_TO_F16_PACK (97+_k*4), R67, R66, CTRL_WAIT(2, 1)
        S_F32_TO_F16_PACK (98+_k*4), R69, R68, CTRL_WAIT(4, 1)
        S_F32_TO_F16_PACK (99+_k*4), R71, R70, CTRL_WAIT(8, 4)
        %assign _k _k+1
    %endrep
%endmacro
%macro FLASH256 1
KERNEL %1
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 R14, 0x168, CTRL_ALU(1)
    S_MOV_C0 R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R80, 0x170, CTRL_ALU(1)
    S_MOV_C0 R81, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x178, CTRL_ALU(1)
    S_MOV_C0 R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x180, CTRL_ALU(1)
    S_MOV_C0 R23, 0x184, CTRL_ALU(1)
    S_MOV_C0 R6, 0x1a4, CTRL_ALU(1)     ; qwidth
    S_MOV_C0 R7, 0x1a8, CTRL_ALU(1)     ; kvwidth
    S_MOV_C0 R39, 0x1ac, CTRL_ALU(1)    ; position before this batch
    S_MOV_C0 R9, 0x198, CTRL_ALU(4)     ; log2 GQA group size
    S_SHF_R_U32_I R4, R0, 2, CTRL_WAIT(15, 1)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R5, R5, 1, CTRL_ALU(1)      ; pair column
    S_SHL_I R2, R2, 4, CTRL_ALU(1)      ; tile's first query
    S_SHL_I R3, R3, 6, CTRL_ALU(6)
    S_IADD3_R R39, R39, R2, RZ, CTRL_ALU(1)
    S_IADD3_R R8, R2, R4, RZ, CTRL_ALU(6)
    S_IMAD_R R8, R8, R6, RZ, CTRL_ALU(6)
    S_IMAD_I R8, R1, 256, R8, CTRL_ALU(6)
    S_IADD3_R R32, R8, R5, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R32, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R12, R6, 32, R10, CTRL_ALU(1)
    S_IADD3_R R32, R32, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R32, 4, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R24, R6, 32, R22, CTRL_ALU(1)
    S_IADD3_R R32, R32, R8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R26, R32, 4, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R28, R6, 64, R26, CTRL_ALU(1)
    S_MOV_R R8, R1, CTRL_ALU(6)
.kh:
    S_ISETP_U32_I CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA .kh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R8, R8, 1, CTRL_ALU(1)
    S_IADD3_I R9, R9, -1, RZ, CTRL_ALU(6)
    S_BRA .kh, PRED_PT, CTRL_ALU(5)
.kh_done:
    S_IMAD_I R32, R8, 256, R5, CTRL_ALU(6)
    S_IMAD_R R32, R4, R7, R32, CTRL_ALU(6)
%ifdef Q4_BLOCKS
    S_MOV_R R92, R32, CTRL_ALU(1)     ; lane's first K element in each page
%else
    S_IMAD_WIDE_U32_I R14, R32, 2, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R7, 16, R14, CTRL_ALU(1)
%endif
    S_SHF_R_U32_I R32, R0, 3, CTRL_ALU(1)
    S_LOP3_I R33, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R33, R33, 8, R3, CTRL_ALU(6)
    S_IMAD_I R33, R8, 256, R33, CTRL_ALU(6)
    S_IMAD_R R32, R32, R7, R33, CTRL_ALU(6)
%ifdef Q4_BLOCKS
    S_MOV_R R93, R32, CTRL_ALU(1)     ; lane's first V element in each page
%else
    S_IMAD_WIDE_U32_I R80, R32, 2, R80, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R82, R7, 8, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R84, R7, 16, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R86, R7, 24, R80, CTRL_ALU(1)
%endif
    S_SHL_I R30, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(1)
    S_LOP3_I R32, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R32, 128, R31, CTRL_ALU(6)
    FLASH_LOAD_Q
    S_MOV_R R32, R4, CTRL_ALU(1)
    S_IADD3_I R33, R4, 8, RZ, CTRL_ALU(1)
    S_MOV_R R34, R5, CTRL_ALU(1)
    S_IADD3_I R35, R5, 1, RZ, CTRL_ALU(1)
    S_IADD3_I R36, R5, 8, RZ, CTRL_ALU(1)
    S_IADD3_I R37, R5, 9, RZ, CTRL_ALU(1)
    S_MOV_I R38, 0, CTRL_ALU(1)
    S_MOV_I R40, 0xff800000, CTRL_ALU(1)
    S_MOV_I R41, 0xff800000, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    S_MOV_I R43, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 16
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
.tile:
%ifdef Q4_BLOCKS
    ; 16-key tiles never straddle a 256-row page. Reload both planes at
    ; page boundaries only. Keep the same HMMA and softmax reduction order.
    S_LOP3_I R94, R38, 255, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P0, R94, 0, CTRL_YLD(13)
    S_BRA .mapped, PRED_NP0, CTRL_ALU(5)
    S_MOV_C0 R94, 0x168, CTRL_ALU(1)
    S_MOV_C0 R95, 0x16c, CTRL_ALU(1)
    S_SHF_R_U32_I R88, R38, 8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R94, R88, 8, R94, CTRL_ALU(6)
    S_LDG_E_64 R14, R94, 0, CTRL_WR(0, 1)
    S_LDG_E_64 R80, R94, 2048, CTRL_WR(1, 4)
    S_IMAD_WIDE_U32_I R14, R92, 2, R14, CTRL_WAIT(3, 1)
    S_IMAD_WIDE_U32_I R80, R93, 2, R80, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R7, 16, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R82, R7, 8, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R84, R7, 16, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R86, R7, 24, R80, CTRL_ALU(6)
.mapped:
%endif
    ; Stage 16 rows x 64 FP16 values while the warp multiplies Q by K.
    %assign _i 0
    %rep 4
        S_LDG_E_128 (64+4*_i), (80+2*_i), 0, CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 4
        S_STS_128 R30, (_i*512), (64+4*_i), CTRL_RD_WAIT(4, (1 << _i), 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_NOP CTRL_WAIT(16, 1)
    %assign _k 0
    %rep 4
        %assign _i 0
        %rep 4
            S_LDG_E (64+4*_i), R14, ((_k+_i)*32), CTRL_WR(_i, 1)
            S_LDG_E (65+4*_i), R14, ((_k+_i)*32+16), CTRL_WR(_i, 1)
            S_LDG_E (66+4*_i), R16, ((_k+_i)*32), CTRL_WR(_i, 1)
            S_LDG_E (67+4*_i), R16, ((_k+_i)*32+16), CTRL_WR(_i, 1)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_HMMA_16816_F32 R48, (96+4*(_k+_i)), (64+4*_i), R48, CTRL_WAIT((1<<_i), 4)
            S_HMMA_16816_F32 R52, (96+4*(_k+_i)), (66+4*_i), R52, CTRL_ALU(4)
            %assign _i _i+1
        %endrep
        %assign _k _k+4
    %endrep
    S_ISETP_U32_R CMP_EQ, P4, R38, R39, CTRL_YLD(13)
    S_NOP CTRL_YLD(12)
    %assign _i 0
    %rep 8
        S_FMUL_I (48+_i), (48+_i), 0x3d800000, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_BRA .scores, PRED_NP4, CTRL_ALU(5)
    %assign _i 0
    %rep 8
        S_ISETP_U32_R CMP_GT, P0, (34+(_i>>2)*2+(_i&1)), (32+((_i>>1)&1)), CTRL_YLD(13)
        S_MOV_I (48+_i), 0xff800000, CTRL_ALU(1), PRED_P0
        %assign _i _i+1
    %endrep
.scores:
    ; Softmax statistics are shared by the four lanes of each query row.
    %assign _r 0
    %rep 2
        S_FMAX_R R56, (48+2*_r), (49+2*_r), CTRL_ALU(1)
        S_FMAX_R R57, (52+2*_r), (53+2*_r), CTRL_ALU(6)
        S_FMAX_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FMAX_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FMAX_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FADD_I R56, R56, 0x40051340, CTRL_ALU(6)
        S_FMAX_R R56, R56, (40+_r), CTRL_ALU(6)
        S_FSUB_R R57, (40+_r), R56, CTRL_ALU(1)
        S_MOV_R (40+_r), R56, CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FSUB_R _s, _s, R56, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FMUL_I R57, R57, F32_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R58, R57, CTRL_WR(4, 1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FMUL_I _s, _s, F32_LOG2E, CTRL_ALU(6)
            S_MUFU MUFU_EX2, _s, _s, CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        S_F32_TO_F16_PACK R59, R58, R58, CTRL_WAIT(16, 6)
        %assign _j 0
        %rep 8
            S_HMUL2_R (160+2*_j+_r), (160+2*_j+_r), R59, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FADD_R R56, (48+2*_r), (49+2*_r), CTRL_WAIT(3, 1)
        S_FADD_R R57, (52+2*_r), (53+2*_r), CTRL_WAIT(12, 6)
        S_FADD_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FADD_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FADD_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FFMA_R (42+_r), (42+_r), R58, R56, CTRL_ALU(6)
        %assign _r _r+1
    %endrep
    S_F32_TO_F16_PACK R56, R49, R48, CTRL_ALU(1)
    S_F32_TO_F16_PACK R57, R51, R50, CTRL_ALU(1)
    S_F32_TO_F16_PACK R58, R53, R52, CTRL_ALU(1)
    S_F32_TO_F16_PACK R59, R55, R54, CTRL_ALU(6)
    S_BAR_SYNC CTRL_ALU(6)
    %assign _i 0
    %rep 4
        S_LDSM_16_MT88_4 (64+4*_i), R31, (_i*32), CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HMMA_16816_F16 (160+2*_i), R56, (64+2*_i), (160+2*_i), CTRL_WAIT(((_i&1)==0) << (_i/2), 4)
        %assign _i _i+1
    %endrep
    S_IMAD_WIDE_U32_I R14, R7, 32, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R16, R7, 32, R16, CTRL_ALU(1)
    %assign _i 0
    %rep 4
        S_IMAD_WIDE_U32_I (80+2*_i), R7, 32, (80+2*_i), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_IADD3_I R38, R38, 16, RZ, CTRL_ALU(6)
    S_BRA .tile, PRED_NP4, CTRL_ALU(5)
    ; The gate follows its query in the interleaved raw projection.
    S_MUFU MUFU_RCP, R42, R42, CTRL_WR(0, 1)
    S_MUFU MUFU_RCP, R43, R43, CTRL_WR(1, 2)
    S_NOP CTRL_WAIT(3, 1)
    %assign _i 0
    %rep 8
        S_LDG_E_64 R64, R26, (1024+32*_i), CTRL_WR(2, 1)
        S_LDG_E_64 R66, R28, (1024+32*_i), CTRL_WR(3, 1)
        %assign _j 0
        %rep 4
            S_FMUL_I (64+_j), (64+_j), F32_NEG_LOG2E, CTRL_WAIT(((_j&1)==0) << (2+(_j/2)), 6)
            S_MUFU MUFU_EX2, (68+_j), (64+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FADD_I (68+_j), (68+_j), F32_ONE, CTRL_WAIT(1<<_j, 6)
            S_MUFU MUFU_RCP, (68+_j), (68+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        S_F16_TO_F32_H0 R72, (160+_i*2), CTRL_ALU(1)
        S_F16_TO_F32_H1 R73, (160+_i*2), CTRL_ALU(1)
        S_F16_TO_F32_H0 R74, (160+_i*2+1), CTRL_ALU(1)
        S_F16_TO_F32_H1 R75, (160+_i*2+1), CTRL_ALU(6)
        %assign _j 0
        %rep 4
            S_FMUL_R (72+_j), (72+_j), (42+(_j/2)), CTRL_ALU(1+(_j==3)*5)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FMUL_R (68+_j), (68+_j), (72+_j), CTRL_WAIT(1<<_j, 6)
            %assign _j _j+1
        %endrep
        S_STG_E_64 R22, (_i*32), R68, CTRL_RD(5, 1)
        S_STG_E_64 R24, (_i*32), R70, CTRL_RD(5, 2)
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i+1
    %endrep
    FINISH
%endmacro
FLASH256 k_flash256_half

; Exact QSA-ordered (kpool=4, n_group=8, nbatch_fa=32, scale_h2*Q, HMMA.16816.F16)
; prefill flash attention for hdim=256, FP16 KV, B > 8, position + B <= 2048.
; Grid: (nhead, ceil(B/8), 4), Block: 32, Regs: 224 (max 213 <= 221), Shmem: 2048.
; Register map (high = 213, limit = 224):
;   R0=lane, R1=h, R2=group_local_base (8*g), R3=d_quarter (64*CTAID_Z)
;   R4=g_row (lane>>2), R5=2*ti ((lane&3)<<1), R6=qwidth, R7=kvwidth, R8=kh
;   R10:11=Q_ptr, R14:15=KptrA, R16:17=KptrB, R22:23=Out_ptr, R26:27=Gate_ptr
;   R30=smem_sts_off, R31=smem_ldsm_off, R38=t0 (tile pos), R40=m, R42=l
;   R48..R55=HMMA_F32 scores (sub1), R56..R59=P_sub0, R64..R79=K/V/gate scratch
;   R80..R87=4x V_ptr64, R89..R91=shfl scratch, R96..R159=scaled Q_f16
;   160..175=VKQ_f16 (even regs), 176..179=scores sub0, 180..183=P_sub1
;   184..185=rowsum scratch, 190=batch, 191=pos0, 192=q_base, 193=q_end
;   194=q_max, 195=n_full, 196=L_g, 198=fb_q, 199=tb_q, 200=te_q
;   201..207=QSA_KV_ROW/mask scratch, 208:209=K_base, 210:211=V_base
;   212=v_sub_base, 213=t_local

%macro QSA_KV_ROW 3
    ; Branchless kv_row(%3) -> %1 (reg), validity -> %2 (pred, not P0/P1).
    ; Clobbers 202..207, P0, P1. Reads 192(q_base), 193(q_end), 195(n_full).
    S_ISETP_U32_R CMP_LT, P0, %3, 195, CTRL_YLD(13)  ; P0 = (pos < n_full)
    S_ISUB_R 202, %3, 195, CTRL_ALU(6)               ; rel = pos - n_full
    S_MOV_I 202, 24, CTRL_ALU(6), PRED_P0            ; clamp rel=24 if pos < n_full
    S_IMAD_I 203, 202, 43, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I 203, 203, 7, CTRL_ALU(6)           ; j_slot = rel / 3
    S_IMAD_I 204, 203, 3, RZ, CTRL_ALU(6)
    S_ISUB_R 204, 202, 204, CTRL_ALU(6)              ; s_slot = rel % 3
    S_IADD3_R 205, 192, 203, RZ, CTRL_ALU(6)         ; q_slot = q_base + j_slot
    S_IADD3_I 206, 205, 1, RZ, CTRL_ALU(6)
    S_LOP3_I 206, 206, 3, LOP3_AND, CTRL_ALU(6)      ; tl_slot = (q_slot + 1) & 3
    S_ISUB_R %1, 205, 204, CTRL_ALU(6)               ; kv_tail = q_slot - s_slot
    S_MOV_R %1, %3, CTRL_ALU(1), PRED_P0             ; kv = pos if pos < n_full
    ; valid_tail = (rel < 24) && (q_slot < q_end) && (s_slot < tl_slot)
    S_MOV_I 207, 1, CTRL_ALU(1)
    S_ISETP_U32_I CMP_GE, P1, 202, 24, CTRL_YLD(13)
    S_MOV_I 207, 0, CTRL_ALU(1), PRED_P1
    S_ISETP_U32_R CMP_GE, P1, 205, 193, CTRL_YLD(13)
    S_MOV_I 207, 0, CTRL_ALU(1), PRED_P1
    S_ISETP_U32_R CMP_GE, P1, 204, 206, CTRL_YLD(13)
    S_MOV_I 207, 0, CTRL_ALU(1), PRED_P1
    S_MOV_I 207, 1, CTRL_ALU(6), PRED_P0
    S_ISETP_U32_I CMP_NE, %2, 207, 0, CTRL_YLD(13)
%endmacro

%macro QSA_MASK_SCORE 2
    ; If pos (%2 = reg or imm offset from 201=t0+R5) is not valid for lane's query, set %1 = -inf.
    ; Valid iff (pos < 198) || (199 <= pos && pos < 200). Clobbers 202..204, P0..P2.
    S_IADD3_I 202, 201, %2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P0, 202, 198, CTRL_YLD(13)
    S_ISETP_U32_R CMP_GE, P1, 202, 199, CTRL_YLD(13)
    S_ISETP_U32_R CMP_LT, P2, 202, 200, CTRL_YLD(13)
    S_MOV_I 203, 0, CTRL_ALU(1)
    S_MOV_I 203, 1, CTRL_ALU(1), PRED_P0
    S_MOV_I 204, 0, CTRL_ALU(1)
    S_MOV_I 204, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I 204, 0, CTRL_ALU(6), PRED_NP2
    S_IADD3_R 203, 203, 204, RZ, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P0, 203, 0, CTRL_YLD(13)
    S_MOV_I %1, 0xff800000, CTRL_ALU(1), PRED_P0
%endmacro

%macro QSA_KV_ROW_SPARSE 3
    ; Branchless sparse kv_row(%3) -> %1 (reg), validity -> %2 (pred, not P0/P1).
    ; When pos < n_full (195): loads p = grp_pools_g[pos >> 2] via 218:219 (bar 5),
    ; kv = (p << 2) | (pos & 3), valid = 1. Else exact descending tail (identical to dense).
    ; Clobbers 202..207, P0, P1. Reads 192(q_base), 193(q_end), 195(n_full), 218:219(grp_pools_g).
    S_ISETP_U32_R CMP_LT, P0, %3, 195, CTRL_YLD(13)  ; P0 = (pos < n_full)
    S_SHF_R_U32_I 202, %3, 2, CTRL_ALU(1)            ; u = pos >> 2
    S_LOP3_I 203, %3, 3, LOP3_AND, CTRL_ALU(6)       ; r = pos & 3
    S_IMAD_WIDE_U32_I 204, 202, 4, 218, CTRL_ALU(6)  ; &grp_pools_g[u] (even pair 204:205!)
    S_MOV_I 206, 0, CTRL_ALU(6)
    S_LDG_E 206, 204, 0, CTRL_WR(5, 2), PRED_P0      ; p = grp_pools_g[u] (bar 5 free in QK & PV!)
    S_SHL_I 206, 206, 2, CTRL_WAIT(32, 6)
    S_LOP3_R 206, 206, 203, LOP3_OR, CTRL_ALU(6)     ; kv_full = (p << 2) | r
    ; Tail math (identical to QSA_KV_ROW)
    S_ISUB_R 202, %3, 195, CTRL_ALU(6)               ; rel = pos - n_full
    S_MOV_I 202, 24, CTRL_ALU(6), PRED_P0
    S_IMAD_I 203, 202, 43, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I 203, 203, 7, CTRL_ALU(6)           ; j_slot = rel / 3
    S_IMAD_I 204, 203, 3, RZ, CTRL_ALU(6)
    S_ISUB_R 204, 202, 204, CTRL_ALU(6)              ; s_slot = rel % 3
    S_IADD3_R 205, 192, 203, RZ, CTRL_ALU(6)         ; q_slot = q_base + j_slot
    S_IADD3_I 207, 205, 1, RZ, CTRL_ALU(6)
    S_LOP3_I 207, 207, 3, LOP3_AND, CTRL_ALU(6)      ; tl_slot = (q_slot + 1) & 3
    S_ISUB_R %1, 205, 204, CTRL_ALU(6)               ; kv_tail = q_slot - s_slot
    S_MOV_R %1, 206, CTRL_ALU(1), PRED_P0            ; kv = kv_full if pos < n_full
    ; valid_tail = (rel < 24) && (q_slot < q_end) && (s_slot < tl_slot)
    S_MOV_I 206, 1, CTRL_ALU(1)
    S_ISETP_U32_I CMP_GE, P1, 202, 24, CTRL_YLD(13)
    S_MOV_I 206, 0, CTRL_ALU(1), PRED_P1
    S_ISETP_U32_R CMP_GE, P1, 205, 193, CTRL_YLD(13)
    S_MOV_I 206, 0, CTRL_ALU(1), PRED_P1
    S_ISETP_U32_R CMP_GE, P1, 204, 207, CTRL_YLD(13)
    S_MOV_I 206, 0, CTRL_ALU(1), PRED_P1
    S_MOV_I 206, 1, CTRL_ALU(6), PRED_P0
    S_ISETP_U32_I CMP_NE, %2, 206, 0, CTRL_YLD(13)
%endmacro

%macro QSA_MASK_PAIR_SPARSE 3
    ; Mask consecutive even-aligned pair (%1 at 201+%3, %2 at 201+%3+1).
    ; Since (201+%3) is even and n_full (195) is a multiple of 4, both share the
    ; same pool u = (201+%3)>>2 and the same (pos < n_full) status!
    ; 198 holds (t_local < batch) ? (1 << g_row) : 0. 220:221 = grp_rmask_g.
    ; Clobbers 202..207, P0..P2.
    S_IADD3_I 202, 201, %3, RZ, CTRL_ALU(6)          ; pos_a
    S_ISETP_U32_R CMP_LT, P0, 202, 195, CTRL_YLD(13) ; P0 = (pos_a < n_full)
    ; Full path: load rmask = grp_rmask_g[pos_a >> 2]
    S_SHF_R_U32_I 203, 202, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 204, 203, 4, 220, CTRL_ALU(6)
    S_MOV_I 206, 0, CTRL_ALU(6)
    S_LDG_E 206, 204, 0, CTRL_WR(5, 2), PRED_P0
    S_LOP3_R 206, 206, 198, LOP3_AND, CTRL_WAIT(32, 6) ; non-zero iff query picked pool
    S_ISETP_U32_I CMP_EQ, P1, 206, 0, CTRL_YLD(13)   ; P1 = full_masked
    ; Mask both %1 and %2 if (P0 && P1): use temp reg 207 = (P0 && P1)
    S_MOV_I 207, 0, CTRL_ALU(1)
    S_MOV_I 207, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I 207, 0, CTRL_ALU(6), PRED_NP0
    S_ISETP_U32_I CMP_NE, P2, 207, 0, CTRL_YLD(13)
    S_MOV_I %1, 0xff800000, CTRL_ALU(1), PRED_P2
    S_MOV_I %2, 0xff800000, CTRL_ALU(6), PRED_P2
    ; Tail path (!P0): valid iff (199 <= pos && pos < 200)
    ; Score %1 at pos_a = 202:
    S_ISETP_U32_R CMP_GE, P1, 202, 199, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P2, 202, 200, CTRL_YLD(13)
    S_MOV_I 207, 1, CTRL_ALU(1)
    S_MOV_I 207, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I 207, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I 207, 1, CTRL_ALU(6), PRED_P0             ; don't touch if full!
    S_ISETP_U32_I CMP_EQ, P1, 207, 0, CTRL_YLD(13)
    S_MOV_I %1, 0xff800000, CTRL_ALU(1), PRED_P1
    ; Score %2 at pos_b = 202 + 1:
    S_IADD3_I 202, 202, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_GE, P1, 202, 199, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P2, 202, 200, CTRL_YLD(13)
    S_MOV_I 207, 1, CTRL_ALU(1)
    S_MOV_I 207, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I 207, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I 207, 1, CTRL_ALU(6), PRED_P0
    S_ISETP_U32_I CMP_EQ, P1, 207, 0, CTRL_YLD(13)
    S_MOV_I %2, 0xff800000, CTRL_ALU(1), PRED_P1
%endmacro

%ifdef Q4_BLOCKS
; Resolve a dense QSA logical row through a per-layer K or V table.
; A padded lane must not fetch an unleased page, even for a masked LDG.
; Only the dense QSA families are reachable: kv_try_cover refuses
; indexed sequences before sparse dispatch. In dense single-warp QSA,
; registers 218:219 are free for the K/V offsets instead of a pool list.
; %1 result pair, %2 row (clobbered), %3 table, %4 head + lane in
; half elements, %5 scratch pair, %6 invalid predicate. R7 = row stride.
%macro QSA_BLOCK_ADDR 6
    S_MOV_I %2, 0, CTRL_ALU(6), %6
    S_SHF_R_U32_I %5, %2, 8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I %5, %5, 8, %3, CTRL_ALU(6)
    S_LDG_E_64 %5, %5, 0, CTRL_WR(5, 1)
    S_LOP3_I %2, %2, 255, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R %2, %2, R7, %4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I %1, %2, 2, %5, CTRL_WAIT(32, 6)
%endmacro
%endif

%macro QSA_SUBTILE_QK 1-2 0
    ; Compute 16-key sub-tile Q@K^T at base pos = R38 + %1 into R48..R55 (%2: 0=dense, 1=sparse).
    S_IADD3_I 201, R38, %1, RZ, CTRL_ALU(6)
    S_IADD3_R 201, 201, R4, RZ, CTRL_ALU(6)
    %if %2 == 0
        QSA_KV_ROW R14, P4, 201
    %else
        QSA_KV_ROW_SPARSE R14, P4, 201
    %endif
%ifdef Q4_BLOCKS
    QSA_BLOCK_ADDR R14, R14, 208, 218, 202, PRED_NP4
%else
    S_IMAD_R R14, R14, R7, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R14, R14, 2, 208, CTRL_ALU(6)
%endif
    S_IADD3_I 201, 201, 8, RZ, CTRL_ALU(6)
    %if %2 == 0
        QSA_KV_ROW R16, P5, 201
    %else
        QSA_KV_ROW_SPARSE R16, P5, 201
    %endif
%ifdef Q4_BLOCKS
    QSA_BLOCK_ADDR R16, R16, 208, 218, 202, PRED_NP5
%else
    S_IMAD_R R16, R16, R7, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R16, 2, 208, CTRL_ALU(6)
%endif
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _k 0
    %rep 4
        %assign _i 0
        %rep 4
            S_MOV_I (64+4*_i), 0, CTRL_ALU(1)
            S_MOV_I (65+4*_i), 0, CTRL_ALU(1)
            S_MOV_I (66+4*_i), 0, CTRL_ALU(1)
            S_MOV_I (67+4*_i), 0, CTRL_ALU(6)
            S_LDG_E (64+4*_i), R14, ((_k+_i)*32),    CTRL_WR(_i, 1), PRED_P4
            S_LDG_E (65+4*_i), R14, ((_k+_i)*32+16), CTRL_WR(_i, 1), PRED_P4
            S_LDG_E (66+4*_i), R16, ((_k+_i)*32),    CTRL_WR(_i, 1), PRED_P5
            S_LDG_E (67+4*_i), R16, ((_k+_i)*32+16), CTRL_WR(_i, 1), PRED_P5
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_HMMA_16816_F32 R48, (96+4*(_k+_i)), (64+4*_i), R48, CTRL_WAIT((1<<_i), 4)
            S_HMMA_16816_F32 R52, (96+4*(_k+_i)), (66+4*_i), R52, CTRL_ALU(4)
            %assign _i _i+1
        %endrep
        %assign _k _k+4
    %endrep
    S_NOP CTRL_YLD(12)
%endmacro

%macro QSA_SUBTILE_PV 2-3 0
    ; Load 16-key V sub-tile at base pos = R38 + %1 into smem, LDSM, HMMA.16816.F16 with P=%2 (%3: 0=dense, 1=sparse).
    S_SHF_R_U32_I 212, R0, 3, CTRL_ALU(6)
    S_IADD3_R 212, 212, R38, RZ, CTRL_ALU(6)
    %if %1 != 0
        S_IADD3_I 212, 212, %1, RZ, CTRL_ALU(6)
    %endif
    %assign _i 0
    %rep 4
        %if _i == 0
            S_MOV_R 201, 212, CTRL_ALU(6)
        %else
            S_IADD3_I 201, 212, (4*_i), RZ, CTRL_ALU(6)
        %endif
        %if %3 == 0
            QSA_KV_ROW (80+2*_i), P4, 201
        %else
            QSA_KV_ROW_SPARSE (80+2*_i), P4, 201
        %endif
%ifdef Q4_BLOCKS
        QSA_BLOCK_ADDR (80+2*_i), (80+2*_i), 210, 219, 202, PRED_NP4
%else
        S_IMAD_R (80+2*_i), (80+2*_i), R7, RZ, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I (80+2*_i), (80+2*_i), 2, 210, CTRL_ALU(6)
%endif
        S_MOV_I (64+4*_i), 0, CTRL_ALU(1)
        S_MOV_I (65+4*_i), 0, CTRL_ALU(1)
        S_MOV_I (66+4*_i), 0, CTRL_ALU(1)
        S_MOV_I (67+4*_i), 0, CTRL_ALU(6)
        S_LDG_E_128 (64+4*_i), (80+2*_i), 0, CTRL_WR(_i, 1), PRED_P4
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 4
        S_STS_128 R30, (_i*512), (64+4*_i), CTRL_RD_WAIT(4, (1 << _i), 2)
        %assign _i _i+1
    %endrep
    S_BAR_SYNC CTRL_WAIT(16, 6)
    %assign _i 0
    %rep 4
        S_LDSM_16_MT88_4 (64+4*_i), R31, (_i*32), CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HMMA_16816_F16 (160+2*_i), %2, (64+2*_i), (160+2*_i), CTRL_WAIT(((_i&1)==0) << (_i/2), 4)
        %assign _i _i+1
    %endrep
    S_NOP CTRL_YLD(12)
%endmacro

%macro FLASH256_QSA_KERNEL 2
KERNEL %1
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)    ; sq
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 208, 0x168, CTRL_ALU(1)   ; k_cache
    S_MOV_C0 209, 0x16c, CTRL_ALU(1)
    S_MOV_C0 210, 0x170, CTRL_ALU(1)   ; v_cache
    S_MOV_C0 211, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x178, CTRL_ALU(1)    ; sqkv (gate)
    S_MOV_C0 R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x180, CTRL_ALU(1)    ; snorm (out)
    S_MOV_C0 R23, 0x184, CTRL_ALU(1)
    S_MOV_C0 190, 0x1a0, CTRL_ALU(1)   ; batch
    S_MOV_C0 R6, 0x1a4, CTRL_ALU(1)     ; qwidth
    S_MOV_C0 R7, 0x1a8, CTRL_ALU(1)     ; kvwidth
    S_MOV_C0 191, 0x1ac, CTRL_ALU(1)   ; position (pos0)
    S_MOV_C0 R9, 0x198, CTRL_ALU(4)     ; gqa_shift

    S_SHF_R_U32_I R4, R0, 2, CTRL_WAIT(15, 1) ; g_row = lane >> 2 (0..7)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R5, R5, 1, CTRL_ALU(1)      ; 2*ti (0, 2, 4, 6)
    S_SHL_I R2, R2, 3, CTRL_ALU(1)      ; group_local_base = 8 * CTAID_Y
    S_SHL_I R3, R3, 6, CTRL_ALU(6)      ; d_quarter = 64 * CTAID_Z

    S_IADD3_R 192, 191, R2, RZ, CTRL_ALU(1)    ; q_base = pos0 + 8*g
    S_IADD3_R 193, 191, 190, RZ, CTRL_ALU(6)  ; q_end = pos0 + batch
%if %2 == 0
    S_IADD3_I 194, 192, 7, RZ, CTRL_ALU(1)     ; q_base + 7
    S_IADD3_I 201, 193, -1, RZ, CTRL_ALU(6)    ; q_end - 1
    S_ISETP_U32_R CMP_LT, P0, 201, 194, CTRL_YLD(13)
    S_MOV_R 194, 201, CTRL_ALU(6), PRED_P0     ; q_max = min(q_base+7, q_end-1)
    S_IADD3_I 195, 194, 1, RZ, CTRL_ALU(6)
    S_LOP3_I 195, 195, 0xfffffffc, LOP3_AND, CTRL_ALU(6) ; n_full = (q_max + 1) & ~3
    S_IADD3_I 196, 195, 24, RZ, CTRL_ALU(1)    ; L_g = n_full + 24
%else
    ; Sparse mode: load grp_pools_g (218:219), grp_rmask_g (220:221), n_listed = grp_n[g]
    S_MOV_C0 218, 0x1b8, CTRL_ALU(1)           ; grp_pools_va
    S_MOV_C0 219, 0x1bc, CTRL_ALU(1)
    S_MOV_C0 220, 0x1c0, CTRL_ALU(1)           ; grp_rmask_va
    S_MOV_C0 221, 0x1c4, CTRL_ALU(1)
    S_MOV_C0 204, 0x1c8, CTRL_ALU(1)           ; grp_n_va
    S_MOV_C0 205, 0x1cc, CTRL_ALU(6)
    S_SHF_R_U32_I 201, R2, 3, CTRL_ALU(6)      ; g = CTAID_Y
    S_IMAD_WIDE_U32_I 204, 201, 4, 204, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I 218, 201, 16384, 218, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I 220, 201, 16384, 220, CTRL_ALU(6)
    S_LDG_E 195, 204, 0, CTRL_WR(5, 2)         ; n_listed = grp_n[g]
    S_SHL_I 195, 195, 2, CTRL_WAIT(32, 6)      ; n_full = n_listed * 4
    S_IADD3_I 196, 195, 24, RZ, CTRL_ALU(1)    ; L_g = n_full + 24
%endif

    ; Lane's local token t_local = R2 + R4, clamped t_safe for Q/gate loads
    S_IADD3_R 213, R2, R4, RZ, CTRL_ALU(1)      ; t_local
    S_IADD3_I 201, 190, -1, RZ, CTRL_ALU(6)    ; batch - 1
    S_ISETP_U32_R CMP_LT, P3, 213, 190, CTRL_YLD(13) ; P3 = (t_local < batch)
    S_MOV_R R8, 201, CTRL_ALU(1)
    S_MOV_R R8, 213, CTRL_ALU(6), PRED_P3       ; t_safe = min(t_local, batch-1)

    ; Query masking params: fb_q/q_bit (198), tb_q (199), te_q (200)
    S_IADD3_R 202, 192, R4, RZ, CTRL_ALU(6)    ; q = q_base + g_row
    S_IADD3_I 203, 202, 1, RZ, CTRL_ALU(6)     ; q + 1
%if %2 == 0
    S_LOP3_I 198, 203, 0xfffffffc, LOP3_AND, CTRL_ALU(1) ; (q+1) & ~3
%else
    S_MOV_I 198, 1, CTRL_ALU(6)
    S_SHF_L_U32_R 198, 198, R4, RZ, CTRL_ALU(1) ; 1 << g_row
%endif
    S_LOP3_I 204, 203, 3, LOP3_AND, CTRL_ALU(1)          ; (q+1) & 3
    S_MOV_I 198, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I 204, 0, CTRL_ALU(6), PRED_NP3
    S_IMAD_I 199, R4, 3, 195, CTRL_ALU(6)      ; tb_q = n_full + 3*g_row
    S_IADD3_R 200, 199, 204, RZ, CTRL_ALU(6)  ; te_q = tb_q + tl_q

    ; Compute Q_ptr (R10:11), Out_ptr (R22:23), Gate_ptr (R26:27)
    S_IMAD_R R8, R8, R6, RZ, CTRL_ALU(6)
    S_IMAD_I R8, R1, 256, R8, CTRL_ALU(6)
    S_IADD3_R R32, R8, R5, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R32, 4, R10, CTRL_ALU(6)
    S_IADD3_R R32, R32, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R32, 4, R22, CTRL_ALU(6)
    S_IADD3_R R32, R32, R8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R26, R32, 4, R26, CTRL_ALU(6)

    ; KV head kh = h >> gqa_shift -> R8
    S_MOV_R R8, R1, CTRL_ALU(6)
.qsa_kh:
    S_ISETP_U32_I CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA .qsa_kh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R8, R8, 1, CTRL_ALU(1)
    S_IADD3_I R9, R9, -1, RZ, CTRL_ALU(6)
    S_BRA .qsa_kh, PRED_PT, CTRL_ALU(5)
.qsa_kh_done:
    ; Immutable K_base (208:209) = k_cache + (kh*256 + R5)*2
    S_IMAD_I R32, R8, 256, R5, CTRL_ALU(6)
%ifdef Q4_BLOCKS
    S_MOV_R 218, R32, CTRL_ALU(6)
%else
    S_IMAD_WIDE_U32_I 208, R32, 2, 208, CTRL_ALU(6)
%endif
    ; Immutable V_base (210:211) = v_cache + (kh*256 + R3 + (lane&7)*8)*2
    S_LOP3_I R33, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R33, R33, 8, R3, CTRL_ALU(6)
    S_IMAD_I R33, R8, 256, R33, CTRL_ALU(6)
%ifdef Q4_BLOCKS
    S_MOV_R 219, R33, CTRL_ALU(6)
%else
    S_IMAD_WIDE_U32_I 210, R33, 2, 210, CTRL_ALU(6)
%endif

    ; Shared memory offsets for V staging (identical to k_flash256_half)
    S_SHL_I R30, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(1)
    S_LOP3_I R32, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R32, 128, R31, CTRL_ALU(6)

    ; Load Q[t_safe, h] -> FP16 * half2(0.0625, 0.0625) in R96..R159 (rows 0..7 only)
    S_MOV_I 201, 0x2c002c00, CTRL_ALU(6) ; half2(0.0625, 0.0625)
    %assign _k 0
    %rep 16
        S_LDG_E_64 R64, R10, (_k*64),    CTRL_WR(0, 1)
        S_LDG_E_64 R68, R10, (_k*64+32), CTRL_WR(2, 1)
        S_F32_TO_F16_PACK (96+_k*4), R65, R64, CTRL_WAIT(1, 6)
        S_HMUL2_R (96+_k*4), (96+_k*4), 201, CTRL_ALU(1)
        S_MOV_I (97+_k*4), 0, CTRL_ALU(1)
        S_F32_TO_F16_PACK (98+_k*4), R69, R68, CTRL_WAIT(4, 6)
        S_HMUL2_R (98+_k*4), (98+_k*4), 201, CTRL_ALU(1)
        S_MOV_I (99+_k*4), 0, CTRL_ALU(4)
        %assign _k _k+1
    %endrep

    ; Optional Stream-K reverse-FP32 fixup plan: c0[0x1b0..0x1b4] = u64 plan_va (0 = fast 1-segment path)
    S_MOV_C0 214, 0x1b0, CTRL_ALU(1)
    S_MOV_C0 215, 0x1b4, CTRL_ALU(6)
    S_LOP3_R R64, 214, 215, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P0, R64, 0, CTRL_YLD(13)
    S_BRA .qsa_fast_init, PRED_P0, CTRL_ALU(5)

    ; Stream-K plan path: tile = CTAID_Y * nkv + kh (sequence=jt outer, z_KV=kh inner)
    S_SHF_R_U32_I R64, R7, 8, CTRL_ALU(6)           ; nkv = kvwidth >> 8
    S_SHF_R_U32_I R65, R2, 3, CTRL_ALU(6)           ; jt = CTAID_Y
    S_IMAD_R R64, R65, R64, R8, CTRL_ALU(6)         ; tile = jt * nkv + kh
    S_IMAD_WIDE_U32_I R66, R64, 4, 214, CTRL_ALU(6)
    S_LDG_E R68, R66, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I 214, R68, 1, 214, CTRL_WAIT(1, 6)

    ; Initialize per-lane FP32 fixup accumulator in SMEM [2048 + slot*128 + lane*4]
    S_SHL_I 217, R0, 2, CTRL_ALU(6)
    S_IADD3_I 217, 217, 2048, RZ, CTRL_ALU(6)
    S_MOV_I R64, 0xf1749d80, CTRL_ALU(1)            ; acc_m = -1e30f
    S_MOV_I R65, 0, CTRL_ALU(6)                     ; 0.0f
    S_STS 217, 0, R64, CTRL_RD(4, 1)
    S_STS 217, 128, R65, CTRL_RD(4, 1)
    %assign _i 0
    %rep 16
        %if _i == 15
            S_STS 217, (256+_i*128), R65, CTRL_RD(4, 2)
        %else
            S_STS 217, (256+_i*128), R65, CTRL_RD(4, 1)
        %endif
        %assign _i _i+1
    %endrep
    S_NOP CTRL_WAIT(16, 1)

.qsa_seg_start:
    S_LDG_E 216, 214, 0, CTRL_WR(0, 2)
    S_ISETP_U32_I CMP_EQ, P0, 216, -1, CTRL_WAIT_YLD(1, 13)
    S_BRA .qsa_fixup_epilogue, PRED_P0, CTRL_ALU(5)
%if %2 == 0
    S_MOV_I R40, 0xf1749d80, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 16
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_LOP3_I R38, 216, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R38, R38, 5, CTRL_ALU(6)
    S_BRA .qsa_tile, PRED_PT, CTRL_ALU(5)
%else
    ; Compact sparse Stream-K entry: lo16 = kb0_rot, hi16 = kb0_end (iter_k = 576).
    S_MOV_I R64, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 214, R64, 4, 214, CTRL_ALU(1) ; advance plan ptr now
    S_LOP3_I R64, 216, 0xffff, LOP3_AND, CTRL_ALU(1) ; kb0_rot
    S_SHF_R_U32_I R65, 216, 16, CTRL_ALU(1)         ; kb0_end
    S_IADD3_I R66, 196, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I R66, R66, 5, CTRL_ALU(6)          ; n_live = ceil(L_g / 32)
    ; pre_end = min(kb0_end, n_live) -> R67
    S_IMIN_U32_R R67, R65, R66, CTRL_ALU(6)
    ; post_end = (kb0_end > 576) ? min(kb0_end - 576, n_live) : 0 -> 223
    S_ISETP_U32_I CMP_GT, P1, R65, 576, CTRL_ALU(1)
    S_IADD3_I R68, R65, -576, RZ, CTRL_ALU(6)
    S_IMIN_U32_R 223, R68, R66, CTRL_ALU(6)
    S_MOV_I 223, 0, CTRL_ALU(6), PRED_NP1
    ; Check pre_ok: kb0_rot < pre_end
    S_ISETP_U32_R CMP_LT, P0, R64, R67, CTRL_YLD(13)
    S_BRA .qsa_sp_use_pre, PRED_P0, CTRL_ALU(5)
    ; No pre-wrap tiles: check post_end > 0
    S_ISETP_U32_I CMP_EQ, P0, 223, 0, CTRL_YLD(13)
    S_BRA .qsa_seg_start, PRED_P0, CTRL_ALU(5)      ; empty segment -> skip!
    S_MOV_I R38, 0, CTRL_ALU(1)
    S_SHL_I 222, 223, 5, CTRL_ALU(1)                ; cur_end_pos = post_end * 32
    S_MOV_I 223, 0, CTRL_ALU(6)
    S_BRA .qsa_sp_seg_init, PRED_PT, CTRL_ALU(5)
.qsa_sp_use_pre:
    S_SHL_I R38, R64, 5, CTRL_ALU(1)                ; t0 = kb0_rot * 32
    S_SHL_I 222, R67, 5, CTRL_ALU(6)                ; cur_end_pos = pre_end * 32
.qsa_sp_seg_init:
    S_MOV_I R40, 0xf1749d80, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 16
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_BRA .qsa_tile, PRED_PT, CTRL_ALU(5)
%endif

.qsa_fast_init:
    ; Initialize online softmax & VKQ accumulators
    S_MOV_I R38, 0, CTRL_ALU(1)           ; t0 = 0
    S_MOV_I R40, 0xf1749d80, CTRL_ALU(1)  ; m = -1e30f (prevents -inf - (-inf) NaN)
    S_MOV_I R42, 0, CTRL_ALU(1)           ; l = 0.0f
    %assign _i 0
    %rep 16
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep

.qsa_tile:
    ; Sub-tile 0: pos = R38 .. R38+15
    QSA_SUBTILE_QK 0, %2
    S_MOV_R 176, R48, CTRL_ALU(1)
    S_MOV_R 177, R49, CTRL_ALU(1)
    S_MOV_R 178, R52, CTRL_ALU(1)
    S_MOV_R 179, R53, CTRL_ALU(6)

    ; Sub-tile 1: pos = R38+16 .. R38+31 (skip K loads if R38+16 >= L_g)
    S_IADD3_I 201, R38, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P6, 201, 196, CTRL_YLD(13)
    S_BRA .qsa_sub1_skip, PRED_NP6, CTRL_ALU(5)
    QSA_SUBTILE_QK 16, %2
    S_BRA .qsa_mask, PRED_PT, CTRL_ALU(5)
.qsa_sub1_skip:
    S_MOV_I R48, 0xff800000, CTRL_ALU(1)
    S_MOV_I R49, 0xff800000, CTRL_ALU(1)
    S_MOV_I R52, 0xff800000, CTRL_ALU(1)
    S_MOV_I R53, 0xff800000, CTRL_ALU(6)

.qsa_mask:
    ; Mask all 8 scores owned by this lane (pos = R38 + R5 + {0,1,8,9,16,17,24,25})
    S_IADD3_R 201, R38, R5, RZ, CTRL_ALU(6)
%if %2 == 0
    QSA_MASK_SCORE 176, 0
    QSA_MASK_SCORE 177, 1
    QSA_MASK_SCORE 178, 8
    QSA_MASK_SCORE 179, 9
    QSA_MASK_SCORE R48,  16
    QSA_MASK_SCORE R49,  17
    QSA_MASK_SCORE R52,  24
    QSA_MASK_SCORE R53,  25
%else
    QSA_MASK_PAIR_SPARSE 176, 177, 0
    QSA_MASK_PAIR_SPARSE 178, 179, 8
    QSA_MASK_PAIR_SPARSE R48,  R49,  16
    QSA_MASK_PAIR_SPARSE R52,  R53,  24
%endif

    ; Online softmax across all 32 keys (8 scores per lane x 4 lanes)
    S_FMAX_R R56, 176, 177, CTRL_ALU(1)
    S_FMAX_R R57, 178, 179, CTRL_ALU(1)
    S_FMAX_R R58, R48,  R49,  CTRL_ALU(1)
    S_FMAX_R R59, R52,  R53,  CTRL_ALU(6)
    S_FMAX_R R56, R56,  R57,  CTRL_ALU(1)
    S_FMAX_R R58, R58,  R59,  CTRL_ALU(6)
    S_FMAX_R R56, R56,  R58,  CTRL_ALU(6)
    S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
    S_FMAX_R R90, R56, R89, CTRL_WAIT(1, 6)
    S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
    S_FMAX_R R56, R90, R91, CTRL_WAIT(2, 6)
    S_FADD_I R56, R56, 0x40051340, CTRL_ALU(6)   ; + 3.0f * 0.6931f
    S_FMAX_R R56, R56, R40, CTRL_ALU(6)          ; new_m = max(tile_m+off, old_m)
    S_FSUB_R R57, R40, R56, CTRL_ALU(1)          ; old_m - new_m
    S_MOV_R  R40, R56, CTRL_ALU(1)
    S_MOV_I  R58, 0xc1a00000, CTRL_ALU(6)        ; SOFTMAX_FTZ_THRESHOLD = -20.0f
    S_FSETP_R CMP_GE, P0, R57, R58, CTRL_ALU(1)  ; P0 = (old_m - new_m >= -20.0f)
    S_FMUL_I R57, R57, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R88, R57, CTRL_WR(4, 1)     ; scale = exp2((old_m - new_m)*log2e)

    ; Sub-tile 0 exp2 (barriers 0..3)
    S_FSUB_R 176, 176, R56, CTRL_ALU(1)
    S_FSUB_R 177, 177, R56, CTRL_ALU(1)
    S_FSUB_R 178, 178, R56, CTRL_ALU(1)
    S_FSUB_R 179, 179, R56, CTRL_ALU(6)
    S_FMUL_I 176, 176, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I 177, 177, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I 178, 178, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I 179, 179, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, 176, 176, CTRL_WR(0, 1)
    S_MUFU MUFU_EX2, 177, 177, CTRL_WR(1, 1)
    S_MUFU MUFU_EX2, 178, 178, CTRL_WR(2, 1)
    S_MUFU MUFU_EX2, 179, 179, CTRL_WR(3, 1)

    ; Rescale VKQ (wait barrier 4 = scale R88, flush to 0 if old_m - new_m < -20.0f)
    S_FSEL_R R88, R88, RZ, P0, CTRL_WAIT(16, 6)
    S_F32_TO_F16_PACK R59, R88, R88, CTRL_ALU(6)
    %assign _j 0
    %rep 8
        S_HMUL2_R (160+2*_j), (160+2*_j), R59, CTRL_ALU(1)
        %assign _j _j+1
    %endrep

    ; Sum sub-tile 0 probs sequentially (fattn-mma-f16.cuh: (((e0 + e1) + e8) + e9))
    S_FADD_R 184, 176, 177, CTRL_WAIT(3, 6)
    S_FADD_R 184, 184, 178, CTRL_WAIT(4, 6)
    S_FADD_R 184, 184, 179, CTRL_WAIT(8, 6)

    ; Sub-tile 1 exp2 (barriers 0..3, now free!)
    S_FSUB_R R48, R48, R56, CTRL_ALU(1)
    S_FSUB_R R49, R49, R56, CTRL_ALU(1)
    S_FSUB_R R52, R52, R56, CTRL_ALU(1)
    S_FSUB_R R53, R53, R56, CTRL_ALU(6)
    S_FMUL_I R48, R48, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R49, R49, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R52, R52, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R53, R53, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R48, R48, CTRL_WR(0, 1)
    S_MUFU MUFU_EX2, R49, R49, CTRL_WR(1, 1)
    S_MUFU MUFU_EX2, R52, R52, CTRL_WR(2, 1)
    S_MUFU MUFU_EX2, R53, R53, CTRL_WR(3, 1)

    ; Pack sub-tile 0 P into R56..R59 while sub-tile 1 EX2 runs
    S_F32_TO_F16_PACK R56, 177, 176, CTRL_ALU(1)
    S_MOV_I R57, 0, CTRL_ALU(1)
    S_F32_TO_F16_PACK R58, 179, 178, CTRL_ALU(1)
    S_MOV_I R59, 0, CTRL_ALU(6)

    ; Sum sub-tile 1 probs sequentially & update lane-local rowsum R42
    S_FADD_R 184, 184, R48, CTRL_WAIT(1, 6)
    S_FADD_R 184, 184, R49, CTRL_WAIT(2, 6)
    S_FADD_R 184, 184, R52, CTRL_WAIT(4, 6)
    S_FADD_R 184, 184, R53, CTRL_WAIT(8, 6)
    S_FFMA_R R42, R42, R88, 184, CTRL_ALU(6)

    ; Pack sub-tile 1 P into 180..183
    S_F32_TO_F16_PACK 180, R49, R48, CTRL_ALU(1)
    S_MOV_I 181, 0, CTRL_ALU(1)
    S_F32_TO_F16_PACK 182, R53, R52, CTRL_ALU(1)
    S_MOV_I 183, 0, CTRL_ALU(6)

    ; P @ V for sub-tile 0, then sub-tile 1 (if R38+16 < L_g)
    QSA_SUBTILE_PV 0, R56, %2
    S_IADD3_I 201, R38, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P6, 201, 196, CTRL_YLD(13)
    S_BRA .qsa_pv1_skip, PRED_NP6, CTRL_ALU(5)
    QSA_SUBTILE_PV 16, 180, %2
.qsa_pv1_skip:

    ; Check if running Stream-K plan path (214:215 != 0)
    S_LOP3_R R64, 214, 215, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P0, R64, 0, CTRL_YLD(13)
    S_BRA .qsa_seg_next, PRED_P0, CTRL_ALU(5)

    ; Fast 1-segment path: advance tile by 32
    S_IADD3_I R38, R38, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P6, R38, 196, CTRL_YLD(13)
    S_BRA .qsa_tile, PRED_P6, CTRL_ALU(5)

    ; Warp-reduce rowsum R42 across 4 lanes (fattn-mma-f16.cuh: offset 2 then 1)
    S_SHFL_BFLY R89, R42, 2, CTRL_WR(0, 2)
    S_FADD_R R90, R42, R89, CTRL_WAIT(1, 6)
    S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
    S_FADD_R R42, R90, R91, CTRL_WAIT(2, 6)

    ; Finalize: divide by R42, multiply by sigmoid(gate), store if t_local < batch
    S_MUFU MUFU_RCP, R42, R42, CTRL_WR(0, 2)
    S_ISETP_U32_R CMP_LT, P3, 213, 190, CTRL_YLD(13)
    S_NOP CTRL_WAIT(1, 1)
    %assign _i 0
    %rep 8
        S_LDG_E_64 R64, R26, (1024+32*_i), CTRL_WR(2, 2)
        S_FMUL_I R64, R64, F32_NEG_LOG2E, CTRL_WAIT(4, 1)
        S_FMUL_I R65, R65, F32_NEG_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R68, R64, CTRL_WR(0, 1)
        S_MUFU MUFU_EX2, R69, R65, CTRL_WR(1, 1)
        S_FADD_I R68, R68, F32_ONE, CTRL_WAIT(1, 1)
        S_FADD_I R69, R69, F32_ONE, CTRL_WAIT(2, 6)
        S_MUFU MUFU_RCP, R68, R68, CTRL_WR(0, 1)
        S_MUFU MUFU_RCP, R69, R69, CTRL_WR(1, 1)
        S_F16_TO_F32_H0 R72, (160+_i*2), CTRL_ALU(1)
        S_F16_TO_F32_H1 R73, (160+_i*2), CTRL_ALU(6)
        S_FMUL_R R72, R72, R42, CTRL_ALU(1)
        S_FMUL_R R73, R73, R42, CTRL_ALU(6)
        S_FMUL_R R68, R68, R72, CTRL_WAIT(1, 1)
        S_FMUL_R R69, R69, R73, CTRL_WAIT(2, 6)
        S_STG_E_64 R22, (_i*32), R68, CTRL_RD(5, 2), PRED_P3
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i+1
    %endrep
    FINISH

.qsa_seg_next:
%if %2 == 0
    S_MOV_I R64, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 214, R64, 4, 214, CTRL_ALU(6) ; seg_ptr += 4
    S_SHF_R_U32_I R65, 216, 31, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P0, R65, 0, CTRL_YLD(13)  ; bit 31 => end of segment
    S_BRA .qsa_seg_fold, PRED_P0, CTRL_ALU(5)
    S_LDG_E 216, 214, 0, CTRL_WR(0, 2)
    S_LOP3_I R38, 216, 0x7fffffff, LOP3_AND, CTRL_WAIT(1, 6)
    S_SHL_I R38, R38, 5, CTRL_ALU(6)
    S_BRA .qsa_tile, PRED_PT, CTRL_ALU(5)
%else
    S_IADD3_I R38, R38, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P0, R38, 222, CTRL_YLD(13)
    S_BRA .qsa_tile, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I CMP_EQ, P0, 223, 0, CTRL_YLD(13)
    S_BRA .qsa_seg_fold, PRED_P0, CTRL_ALU(5)
    S_MOV_I R38, 0, CTRL_ALU(1)
    S_SHL_I 222, 223, 5, CTRL_ALU(1)
    S_MOV_I 223, 0, CTRL_ALU(6)
    S_BRA .qsa_tile, PRED_PT, CTRL_ALU(5)
%endif

.qsa_seg_fold:
    ; Warp-reduce segment rowsum R42 across 4 lanes (offset 2 then 1)
    S_SHFL_BFLY R89, R42, 2, CTRL_WR(0, 2)
    S_FADD_R R90, R42, R89, CTRL_WAIT(1, 6)
    S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
    S_FADD_R R42, R90, R91, CTRL_WAIT(2, 6)

    ; Reverse-order FP32 Stream-K fold into SMEM (acc_m, acc_l, acc_v[0..15])
    S_LDS R64, 217, 0, CTRL_WR(0, 1)                ; acc_m
    S_LDS R65, 217, 128, CTRL_WR(1, 2)              ; acc_l
    S_FMAX_R R66, R64, R40, CTRL_WAIT(1, 6)         ; m_new = fmaxf(acc_m, tile_m)
    S_FSUB_R R67, R64, R66, CTRL_ALU(1)             ; diff_acc
    S_FSUB_R R68, R40, R66, CTRL_ALU(1)             ; diff_t
    S_MOV_I  R69, 0xc1a00000, CTRL_ALU(6)           ; SOFTMAX_FTZ_THRESHOLD = -20.0f
    S_FSETP_R CMP_GE, P4, R67, R69, CTRL_ALU(1)
    S_FSETP_R CMP_GE, P5, R68, R69, CTRL_ALU(1)
    S_FSETP_R CMP_GT, P3, R65, RZ,  CTRL_WAIT_YLD(2, 13)
    S_FMUL_I R67, R67, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R68, R68, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R70, R67, CTRL_WR(0, 1)        ; s_acc
    S_MUFU MUFU_EX2, R71, R68, CTRL_WR(1, 4)        ; s_t
    S_FSEL_R R70, R70, RZ, P4, CTRL_WAIT(1, 6)
    S_FSEL_R R70, R70, RZ, P3, CTRL_ALU(1)
    S_FSEL_R R71, R71, RZ, P5, CTRL_WAIT(2, 6)
    S_FMUL_R R42, R42, R71, CTRL_ALU(6)
    S_FFMA_R R65, R70, R65, R42, CTRL_ALU(6)        ; acc_l = fma(s_acc, acc_l, s_t * tile_l)
    S_STS 217, 0, R66, CTRL_RD(4, 1)                ; store acc_m = m_new
    S_STS 217, 128, R65, CTRL_RD(4, 2)              ; store acc_l
    S_NOP CTRL_WAIT(16, 1)

    %assign _i 0
    %rep 8
        S_LDS R74, 217, (256+(2*_i)*128), CTRL_WR(0, 1)
        S_LDS R75, 217, (256+(2*_i+1)*128), CTRL_WR(1, 2)
        S_F16_TO_F32_H0 R72, (160+_i*2), CTRL_ALU(1)
        S_F16_TO_F32_H1 R73, (160+_i*2), CTRL_ALU(6)
        S_FMUL_R R72, R72, R71, CTRL_ALU(1)
        S_FMUL_R R73, R73, R71, CTRL_ALU(6)
        S_FFMA_R R74, R70, R74, R72, CTRL_WAIT(1, 1)
        S_FFMA_R R75, R70, R75, R73, CTRL_WAIT(2, 6)
        S_STS 217, (256+(2*_i)*128), R74, CTRL_RD(4, 1)
        S_STS 217, (256+(2*_i+1)*128), R75, CTRL_RD(4, 2)
        S_NOP CTRL_WAIT(16, 1)
        %assign _i _i+1
    %endrep
    S_BRA .qsa_seg_start, PRED_PT, CTRL_ALU(5)

.qsa_fixup_epilogue:
    S_LDS R42, 217, 128, CTRL_WR(0, 2)
    S_NOP CTRL_WAIT(1, 1)
    S_MUFU MUFU_RCP, R42, R42, CTRL_WR(0, 2)
    S_ISETP_U32_R CMP_LT, P3, 213, 190, CTRL_YLD(13)
    S_NOP CTRL_WAIT(1, 1)
    %assign _i 0
    %rep 8
        S_LDS R72, 217, (256+(2*_i)*128), CTRL_WR(3, 1)
        S_LDS R73, 217, (256+(2*_i+1)*128), CTRL_WR(4, 1)
        S_LDG_E_64 R64, R26, (1024+32*_i), CTRL_WR(2, 2)
        S_FMUL_I R64, R64, F32_NEG_LOG2E, CTRL_WAIT(4, 1)
        S_FMUL_I R65, R65, F32_NEG_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R68, R64, CTRL_WR(0, 1)
        S_MUFU MUFU_EX2, R69, R65, CTRL_WR(1, 1)
        S_FADD_I R68, R68, F32_ONE, CTRL_WAIT(1, 1)
        S_FADD_I R69, R69, F32_ONE, CTRL_WAIT(2, 6)
        S_MUFU MUFU_RCP, R68, R68, CTRL_WR(0, 1)
        S_MUFU MUFU_RCP, R69, R69, CTRL_WR(1, 1)
        S_FMUL_R R72, R72, R42, CTRL_WAIT(8, 1)
        S_FMUL_R R73, R73, R42, CTRL_WAIT(16, 6)
        S_FMUL_R R68, R68, R72, CTRL_WAIT(1, 1)
        S_FMUL_R R69, R69, R73, CTRL_WAIT(2, 6)
        S_STG_E_64 R22, (_i*32), R68, CTRL_RD(5, 2), PRED_P3
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i+1
    %endrep
    FINISH
%endmacro

FLASH256_QSA_KERNEL k_flash256_qsa, 0
FLASH256_QSA_KERNEL k_flash256_qsa_sparse, 1

%ifndef SASS_SM120
; ============================================================================
; Multi-warp GQA-8 Flash Attention (dense & sparse, fast 1-segment path):
;   grid = (nkv, ceil(B/8), 1), block = (128, 1, 1) [4 warps = all 8 GQA heads,
;   2 heads/warp packed into HMMA.16816 rows 0..7 (h0) and 8..15 (h1)],
;   D = 256 in a single CTA (all 64 VKQ regs in R160..R223), regs = 224 (2 CTAs/SM),
;   smem = 8480 B (8192 B XOR-swizzled KV tile [16,256] + 288 B tile metadata).
;   32x less K global bandwidth, 8x less V bandwidth, 40x fewer pool/rmask loads,
;   16x fewer Q@K^T HMMAs, 4x fewer P@V HMMAs — 100% 0-ULP bit-exact!
; ============================================================================
%macro QSA_GQA8_LOAD_KV 2
    ; Cooperatively load 16x256 fp16 tile (sub=%2: 0 or 16) from base %1 (R8=K, R10=V)
    ; into SMEM[0..0x1FFF] (4 strips x 2048 B, XOR-swizzled via R25) + BAR_SYNC.
    S_LDS R30, R29, (0x2020 + %2*4), CTRL_WR(0, 1)      ; kv_row
    S_LDS R31, R29, (0x20A0 + %2*4), CTRL_WR(1, 2)      ; kv_valid
%ifdef Q4_BLOCKS
    S_ISETP_U32_I CMP_NE, P4, R31, 0, CTRL_WAIT_YLD(3, 13)
    QSA_BLOCK_ADDR R32, R30, %1, 226, 224, PRED_NP4
%else
    S_IMAD_R R30, R30, R7, RZ, CTRL_WAIT(1, 6)          ; kv_row * kvwidth
    S_IMAD_WIDE_U32_I R32, R30, 2, %1, CTRL_ALU(1)      ; base + kv_row*kvwidth*2
    S_ISETP_U32_I CMP_NE, P4, R31, 0, CTRL_WAIT_YLD(2, 13)
%endif
    %assign _z 64
    %rep 16
        S_MOV_I _z, 0, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep
    S_NOP CTRL_ALU(5)
    S_LDG_E_128 R64, R32, 0,   CTRL_WR(0, 1), PRED_P4
    S_LDG_E_128 R68, R32, 128, CTRL_WR(1, 1), PRED_P4
    S_LDG_E_128 R72, R32, 256, CTRL_WR(2, 1), PRED_P4
    S_LDG_E_128 R76, R32, 384, CTRL_WR(3, 2), PRED_P4
    S_STS_128 R25, 0,    R64, CTRL_RD_WAIT(4, 1, 2)
    S_STS_128 R25, 2048, R68, CTRL_RD_WAIT(4, 2, 2)
    S_STS_128 R25, 4096, R72, CTRL_RD_WAIT(4, 4, 2)
    S_STS_128 R25, 6144, R76, CTRL_RD_WAIT(4, 8, 2)
    S_BAR_SYNC CTRL_WAIT(16, 6)
%endmacro

%macro QSA_GQA8_QK_MMA 0
    ; Compute 16x16 Q @ K^T from SMEM[0..0x1FFF] -> R48..R55 (both h0 and h1).
    S_MOV_R   R44, R26, CTRL_ALU(1)
    S_LOP3_I  R45, R26, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I  R46, R26, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I  R47, R26, 96, LOP3_XOR, CTRL_ALU(1)
    %assign _z 48
    %rep 8
        S_MOV_I _z, 0, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep
    S_NOP CTRL_ALU(5)
    %assign _s 0
    %rep 4
        S_LDSM_16_M88_4 R64, R44, (_s*2048), CTRL_WR(0, 1)
        S_LDSM_16_M88_4 R68, R45, (_s*2048), CTRL_WR(1, 1)
        S_LDSM_16_M88_4 R72, R46, (_s*2048), CTRL_WR(2, 1)
        S_LDSM_16_M88_4 R76, R47, (_s*2048), CTRL_WR(3, 1)
        %assign _c 0
        %rep 4
            %assign _k (4*_s + _c)
            S_HMMA_16816_F32 R48, (96 + 4*_k), (64 + 4*_c),     R48, CTRL_WAIT((1<<_c), 4)
            S_HMMA_16816_F32 R52, (96 + 4*_k), (64 + 4*_c + 2), R52, CTRL_ALU(4)
            %assign _c _c + 1
        %endrep
        %assign _s _s + 1
    %endrep
    S_NOP CTRL_YLD(12)
%endmacro

%macro QSA_GQA8_PV_MMA 1
    ; Compute 16x256 P @ V from SMEM[0..0x1FFF] with P in %1..%1+3 -> accumulate into R160..R223.
    S_MOV_R   R44, R27, CTRL_ALU(1)
    S_LOP3_I  R45, R27, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I  R46, R27, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I  R47, R27, 96, LOP3_XOR, CTRL_ALU(6)
    %assign _s 0
    %rep 4
        S_LDSM_16_MT88_4 R64, R44, (_s*2048), CTRL_WR(0, 1)
        S_LDSM_16_MT88_4 R68, R45, (_s*2048), CTRL_WR(1, 1)
        S_LDSM_16_MT88_4 R72, R46, (_s*2048), CTRL_WR(2, 1)
        S_LDSM_16_MT88_4 R76, R47, (_s*2048), CTRL_WR(3, 1)
        %assign _c 0
        %rep 4
            %assign _v (160 + 16*_s + 4*_c)
            S_HMMA_16816_F16 _v,     %1, (64 + 4*_c),     _v,     CTRL_WAIT((1<<_c), 4)
            S_HMMA_16816_F16 (_v+2), %1, (64 + 4*_c + 2), (_v+2), CTRL_ALU(4)
            %assign _c _c + 1
        %endrep
        %assign _s _s + 1
    %endrep
    S_NOP CTRL_YLD(12)
%endmacro

%macro QSA_GQA8_MASK_DENSE 3
    ; Mask both h0 (%1) and h1 (%2) at pos = R30 + %3. Valid iff (pos < R20) || (R21 <= pos < R22).
    S_IADD3_I R32, R30, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P0, R32, R20, CTRL_ALU(1)
    S_ISETP_U32_R CMP_GE, P1, R32, R21, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P2, R32, R22, CTRL_YLD(13)
    S_MOV_I R33, 0, CTRL_ALU(1)
    S_MOV_I R33, 1, CTRL_ALU(1), PRED_P0
    S_MOV_I R34, 0, CTRL_ALU(1)
    S_MOV_I R34, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I R34, 0, CTRL_ALU(6), PRED_NP2
    S_IADD3_R R33, R33, R34, RZ, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P0, R33, 0, CTRL_YLD(13)
    S_MOV_I %1, 0xff800000, CTRL_ALU(1), PRED_P0
    S_MOV_I %2, 0xff800000, CTRL_ALU(1), PRED_P0
%endmacro

%macro QSA_GQA8_MASK_PAIR_SPARSE 5
    ; Mask consecutive even-aligned pair (%1/%2 = h0_a/b, %3/%4 = h1_a/b) at R30 + %5.
    ; Reads rmask from SMEM[0x2000 + (((R5 + %5) >> 2) * 4)]!
    S_IADD3_I R32, R30, %5, RZ, CTRL_ALU(1)             ; pos_a
    S_IADD3_I R33, R5,  %5, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P0, R32, R18, CTRL_YLD(13)    ; P0 = (pos_a < n_full)
    S_LOP3_I  R33, R33, 0xfffffffc, LOP3_AND, CTRL_ALU(6) ; ((R5+%5)>>2)*4
    S_LDS     R34, R33, 0x2000, CTRL_WR(5, 2)           ; rmask from SMEM!
    S_LOP3_R  R34, R34, R20, LOP3_AND, CTRL_WAIT(32, 6)
    S_ISETP_U32_I CMP_EQ, P1, R34, 0, CTRL_YLD(13)      ; full_masked
    S_MOV_I R35, 0, CTRL_ALU(1)
    S_MOV_I R35, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I R35, 0, CTRL_ALU(6), PRED_NP0
    S_ISETP_U32_I CMP_NE, P2, R35, 0, CTRL_YLD(13)
    S_MOV_I %1, 0xff800000, CTRL_ALU(1), PRED_P2
    S_MOV_I %2, 0xff800000, CTRL_ALU(1), PRED_P2
    S_MOV_I %3, 0xff800000, CTRL_ALU(1), PRED_P2
    S_MOV_I %4, 0xff800000, CTRL_ALU(1), PRED_P2
    ; Tail path (!P0) for pos_a (%1, %3):
    S_ISETP_U32_R CMP_GE, P1, R32, R21, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P2, R32, R22, CTRL_YLD(13)
    S_MOV_I R35, 1, CTRL_ALU(1)
    S_MOV_I R35, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I R35, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I R35, 1, CTRL_ALU(6), PRED_P0
    S_ISETP_U32_I CMP_EQ, P1, R35, 0, CTRL_YLD(13)
    S_MOV_I %1, 0xff800000, CTRL_ALU(1), PRED_P1
    S_MOV_I %3, 0xff800000, CTRL_ALU(1), PRED_P1
    ; Tail path (!P0) for pos_b = pos_a + 1 (%2, %4):
    S_IADD3_I R32, R32, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_GE, P1, R32, R21, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P2, R32, R22, CTRL_YLD(13)
    S_MOV_I R35, 1, CTRL_ALU(1)
    S_MOV_I R35, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I R35, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I R35, 1, CTRL_ALU(6), PRED_P0
    S_ISETP_U32_I CMP_EQ, P1, R35, 0, CTRL_YLD(13)
    S_MOV_I %2, 0xff800000, CTRL_ALU(1), PRED_P1
    S_MOV_I %4, 0xff800000, CTRL_ALU(1), PRED_P1
%endmacro

%macro QSA_GQA8_SOFTMAX_HEAD 13
    ; Exact 0-ULP online softmax for one head:
    ;   %1..%4 = sub0 scores (s0,s1,s8,s9), %5..%8 = sub1 scores (s16,s17,s24,s25)
    ;   %9 = m_reg (R40/R41), %10 = l_reg (R42/R43), %11 = vkq_parity (0 for h0, 1 for h1)
    ;   %12 = P0 base (R56/R57), %13 = P1 base (R60/R61) -> writes %12, %12+2, %13, %13+2
    S_FMAX_R R64, %1, %2, CTRL_ALU(1)
    S_FMAX_R R65, %3, %4, CTRL_ALU(1)
    S_FMAX_R R66, %5, %6, CTRL_ALU(1)
    S_FMAX_R R67, %7, %8, CTRL_ALU(6)
    S_FMAX_R R64, R64, R65, CTRL_ALU(1)
    S_FMAX_R R66, R66, R67, CTRL_ALU(6)
    S_FMAX_R R64, R64, R66, CTRL_ALU(6)
    S_SHFL_BFLY R89, R64, 2, CTRL_WR(0, 2)
    S_FMAX_R R90, R64, R89, CTRL_WAIT(1, 6)
    S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
    S_FMAX_R R64, R90, R91, CTRL_WAIT(2, 6)
    S_FADD_I R64, R64, 0x40051340, CTRL_ALU(6)          ; + 3.0f * 0.6931f
    S_FMAX_R R64, R64, %9, CTRL_ALU(6)                  ; new_m
    S_FSUB_R R65, %9, R64, CTRL_ALU(1)                  ; old_m - new_m
    S_MOV_R  %9,  R64, CTRL_ALU(1)
    S_MOV_I  R66, 0xc1a00000, CTRL_ALU(6)               ; -20.0f
    S_FSETP_R CMP_GE, P0, R65, R66, CTRL_ALU(1)
    S_FMUL_I R65, R65, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R88, R65, CTRL_WR(4, 1)            ; scale on bar 4

    ; Sub-tile 0 exp2 (bars 0..3)
    S_FSUB_R %1, %1, R64, CTRL_ALU(1)
    S_FSUB_R %2, %2, R64, CTRL_ALU(1)
    S_FSUB_R %3, %3, R64, CTRL_ALU(1)
    S_FSUB_R %4, %4, R64, CTRL_ALU(6)
    S_FMUL_I %1, %1, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I %2, %2, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I %3, %3, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I %4, %4, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, %1, %1, CTRL_WR(0, 1)
    S_MUFU MUFU_EX2, %2, %2, CTRL_WR(1, 1)
    S_MUFU MUFU_EX2, %3, %3, CTRL_WR(2, 1)
    S_MUFU MUFU_EX2, %4, %4, CTRL_WR(3, 1)

    ; Rescale all 32 VKQ half2 regs for this head (wait bar 4)
    S_FSEL_R R88, R88, RZ, P0, CTRL_WAIT(16, 6)
    S_F32_TO_F16_PACK R67, R88, R88, CTRL_ALU(6)
    %assign _j 0
    %rep 32
        S_HMUL2_R (160 + 2*_j + %11), (160 + 2*_j + %11), R67, CTRL_ALU(1)
        %assign _j _j + 1
    %endrep

    ; Sum sub-tile 0 probs in exact sequential order (((e0 + e1) + e8) + e9)
    S_FADD_R R92, %1, %2, CTRL_WAIT(3, 6)
    S_FADD_R R92, R92, %3, CTRL_WAIT(4, 6)
    S_FADD_R R92, R92, %4, CTRL_WAIT(8, 6)

    ; Sub-tile 1 exp2 (bars 0..3)
    S_FSUB_R %5, %5, R64, CTRL_ALU(1)
    S_FSUB_R %6, %6, R64, CTRL_ALU(1)
    S_FSUB_R %7, %7, R64, CTRL_ALU(1)
    S_FSUB_R %8, %8, R64, CTRL_ALU(6)
    S_FMUL_I %5, %5, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I %6, %6, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I %7, %7, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I %8, %8, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, %5, %5, CTRL_WR(0, 1)
    S_MUFU MUFU_EX2, %6, %6, CTRL_WR(1, 1)
    S_MUFU MUFU_EX2, %7, %7, CTRL_WR(2, 1)
    S_MUFU MUFU_EX2, %8, %8, CTRL_WR(3, 1)

    ; Pack sub-tile 0 P while sub-tile 1 EX2 runs
    S_F32_TO_F16_PACK %12,     %2, %1, CTRL_ALU(1)
    S_F32_TO_F16_PACK (%12+2), %4, %3, CTRL_ALU(1)

    ; Sum sub-tile 1 probs in exact sequential order & update l_reg
    S_FADD_R R92, R92, %5, CTRL_WAIT(1, 6)
    S_FADD_R R92, R92, %6, CTRL_WAIT(2, 6)
    S_FADD_R R92, R92, %7, CTRL_WAIT(4, 6)
    S_FADD_R R92, R92, %8, CTRL_WAIT(8, 6)
    S_FFMA_R %10, %10, R88, R92, CTRL_ALU(1)

    ; Pack sub-tile 1 P
    S_F32_TO_F16_PACK %13,     %6, %5, CTRL_ALU(1)
    S_F32_TO_F16_PACK (%13+2), %8, %7, CTRL_ALU(6)
%endmacro

%macro FLASH256_QSA_GQA8_KERNEL 2
KERNEL %1
    S_S2R R0, SR_TID_X,   CTRL_WR(0, 1)                 ; tid (0..127)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)                 ; kh (0..nkv-1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)                 ; g (0..ceil(B/8)-1)
    S_MOV_C0 R8,  0x168, CTRL_ALU(1)                    ; k_cache
    S_MOV_C0 R9,  0x16c, CTRL_ALU(1)
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)                    ; v_cache
    S_MOV_C0 R11, 0x174, CTRL_ALU(1)
    S_MOV_C0 R24, 0x1a0, CTRL_ALU(1)                    ; batch
    S_MOV_C0 R7,  0x1a8, CTRL_ALU(1)                    ; kvwidth
    S_MOV_C0 R16, 0x1ac, CTRL_ALU(1)                    ; pos0
    S_MOV_C0 R30, 0x1a4, CTRL_ALU(4)                    ; qwidth

    ; Unpack tid -> warp (R3), lane (R6), g_row (R4), 2*ti (R5)
    S_SHF_R_U32_I R3, R0, 5, CTRL_WAIT(7, 1)            ; warp (0..3)
    S_LOP3_I      R6, R0, 31, LOP3_AND, CTRL_ALU(6)     ; lane (0..31)
    S_SHF_R_U32_I R4, R6, 2, CTRL_ALU(1)                ; g_row (0..7)
    S_LOP3_I      R5, R6, 3, LOP3_AND, CTRL_ALU(1)
    S_SHL_I       R2, R2, 3, CTRL_ALU(5)                ; group_local_base = 8*g
    S_SHL_I       R5, R5, 1, CTRL_ALU(1)                ; 2*ti (0,2,4,6)

    S_IADD3_R R17, R16, R24, RZ, CTRL_ALU(1)            ; q_end = pos0 + batch
    S_IADD3_R R16, R16, R2,  RZ, CTRL_ALU(6)            ; q_base = pos0 + 8*g
%if %2 == 0
    S_IADD3_I R32, R16, 7, RZ, CTRL_ALU(1)
    S_IADD3_I R33, R17, -1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R R32, R32, R33, CTRL_ALU(6)             ; q_max = min(q_base+7, q_end-1)
    S_IADD3_I R18, R32, 1, RZ, CTRL_ALU(6)
    S_LOP3_I  R18, R18, 0xfffffffc, LOP3_AND, CTRL_ALU(6) ; n_full = (q_max+1) & ~3
    S_IADD3_I R19, R18, 24, RZ, CTRL_ALU(1)             ; L_g = n_full + 24
%else
    S_MOV_C0 R12, 0x1b8, CTRL_ALU(1)                    ; grp_pools_va
    S_MOV_C0 R13, 0x1bc, CTRL_ALU(1)
    S_MOV_C0 R14, 0x1c0, CTRL_ALU(1)                    ; grp_rmask_va
    S_MOV_C0 R15, 0x1c4, CTRL_ALU(1)
    S_MOV_C0 R32, 0x1c8, CTRL_ALU(1)                    ; grp_n_va
    S_MOV_C0 R33, 0x1cc, CTRL_ALU(5)
    S_SHF_R_U32_I R34, R2, 3, CTRL_ALU(6)               ; g
    S_IMAD_WIDE_U32_I R32, R34, 4,     R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R12, R34, 16384, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R14, R34, 16384, R14, CTRL_ALU(6)
    S_LDG_E R18, R32, 0, CTRL_WR(5, 2)                  ; n_listed = grp_n[g]
    S_SHL_I R18, R18, 2, CTRL_WAIT(32, 6)               ; n_full = n_listed * 4
    S_IADD3_I R19, R18, 24, RZ, CTRL_ALU(1)             ; L_g = n_full + 24
%endif

    ; Local query coords & masking params
    S_IADD3_R R23, R2, R4, RZ, CTRL_ALU(1)              ; t_local = 8*g + g_row
    S_IADD3_I R32, R24, -1, RZ, CTRL_ALU(6)             ; batch - 1
    S_ISETP_U32_R CMP_LT, P3, R23, R24, CTRL_YLD(13)    ; P3 = (t_local < batch)
    S_IMIN_U32_R  R31, R23, R32, CTRL_ALU(6)            ; t_safe = min(t_local, batch-1)

    S_IADD3_R R32, R16, R4, RZ, CTRL_ALU(6)             ; q = q_base + g_row
    S_IADD3_I R33, R32, 1,  RZ, CTRL_ALU(6)             ; q + 1
%if %2 == 0
    S_LOP3_I  R20, R33, 0xfffffffc, LOP3_AND, CTRL_ALU(1) ; fb_q = (q+1)&~3
%else
    S_MOV_I   R20, 1, CTRL_ALU(6)
    S_SHF_L_U32_R R20, R20, R4, RZ, CTRL_ALU(1)         ; q_bit = 1 << g_row
%endif
    S_LOP3_I  R34, R33, 3, LOP3_AND, CTRL_ALU(1)        ; tl_q = (q+1) & 3
    S_MOV_I   R20, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I   R34, 0, CTRL_ALU(6), PRED_NP3
    S_IMAD_I  R21, R4, 3, R18, CTRL_ALU(6)              ; tb_q = n_full + 3*g_row
    S_IADD3_R R22, R21, R34, RZ, CTRL_ALU(1)            ; te_q = tb_q + tl_q

    ; Cooperative K/V base pointers: R8:R9 = k_cache + kh*512 + (tid&7)*16, R10:R11 = v_cache + ...
    S_SHF_R_U32_I R32, R0, 3, CTRL_ALU(1)               ; row_ld = tid >> 3 (0..15)
    S_LOP3_I      R33, R0, 7, LOP3_AND, CTRL_ALU(6)     ; chunk = tid & 7 (0..7)
    S_SHL_I       R29, R32, 2, CTRL_ALU(1)              ; row_ld * 4 (for kv_row/valid LDS)
    S_IMAD_I      R34, R1, 256, RZ, CTRL_ALU(6)         ; kh * 256
    S_IMAD_I      R34, R33, 8, R34, CTRL_ALU(6)         ; kh*256 + chunk*8 (fp16 elems)
%ifdef Q4_BLOCKS
    S_MOV_R 226, R34, CTRL_ALU(1)
%else
    S_IMAD_WIDE_U32_I R8,  R34, 2, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R34, 2, R10, CTRL_ALU(1)
%endif

    ; XOR-swizzled SMEM store offset R25 = row_ld*128 + (chunk ^ (row_ld & 7))*16
    S_LOP3_I R35, R32, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R R35, R33, R35, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I  R35, R35, 4, CTRL_ALU(6)
    S_IMAD_I R25, R32, 128, R35, CTRL_ALU(1)

    ; XOR-swizzled LDSM K offset R26: k_row = ((lane>>4)<<3)|(lane&7), k_half = (lane>>3)&1
    S_SHF_R_U32_I R32, R6, 4, CTRL_ALU(1)
    S_LOP3_I      R33, R6, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I R34, R6, 3, CTRL_ALU(5)
    S_IMAD_I      R35, R32, 8, R33, CTRL_ALU(1)         ; k_row (0..15)
    S_LOP3_I      R34, R34, 1, LOP3_AND, CTRL_ALU(6)    ; k_half (0..1)
    S_LOP3_R      R34, R34, R33, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I       R34, R34, 4, CTRL_ALU(6)
    S_IMAD_I      R26, R35, 128, R34, CTRL_ALU(1)

    ; XOR-swizzled LDSM V offset R27: v_row = lane&15, v_half = lane>>4
    S_LOP3_I      R35, R6, 15, LOP3_AND, CTRL_ALU(6)    ; v_row (0..15)
    S_LOP3_I      R34, R35, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R      R34, R32, R34, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I       R34, R34, 4, CTRL_ALU(6)
    S_IMAD_I      R27, R35, 128, R34, CTRL_ALU(1)

    ; Load Q[h0] and Q[h1] -> FP16 * 0.0625 into R96..R159 (h0 = kh*8 + 2*warp, h1 = h0+1)
    S_MOV_C0 R32, 0x160, CTRL_ALU(1)                    ; sq_va
    S_MOV_C0 R33, 0x164, CTRL_ALU(1)
    S_IMAD_I R36, R1,  8,   RZ, CTRL_ALU(1)             ; kh * 8
    S_IMAD_R R37, R31, R30, R5, CTRL_ALU(5)             ; t_safe * qwidth + 2*ti
    S_IMAD_I R36, R3,  2,   R36, CTRL_ALU(6)            ; h0 = kh*8 + 2*warp
    S_IMAD_I R37, R36, 256, R37, CTRL_ALU(6)            ; t_safe*qwidth + h0*256 + 2*ti
    S_IMAD_WIDE_U32_I R32, R37, 4, R32, CTRL_ALU(6)     ; Q_ptr_h0
    S_MOV_I  R38, 1024, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R34, R38, 1, R32, CTRL_ALU(6)     ; Q_ptr_h1 = Q_ptr_h0 + 1024
    S_MOV_I  R39, 0x2c002c00, CTRL_ALU(6)               ; half2(0.0625, 0.0625)
    %assign _k 0
    %rep 16
        S_LDG_E_64 R64, R32, (_k*64),    CTRL_WR(0, 1)
        S_LDG_E_64 R66, R34, (_k*64),    CTRL_WR(1, 1)
        S_LDG_E_64 R68, R32, (_k*64+32), CTRL_WR(2, 1)
        S_LDG_E_64 R70, R34, (_k*64+32), CTRL_WR(3, 1)
        S_F32_TO_F16_PACK (96+_k*4), R65, R64, CTRL_WAIT(1, 6)
        S_HMUL2_R (96+_k*4), (96+_k*4), R39, CTRL_ALU(1)
        S_F32_TO_F16_PACK (97+_k*4), R67, R66, CTRL_WAIT(2, 6)
        S_HMUL2_R (97+_k*4), (97+_k*4), R39, CTRL_ALU(1)
        S_F32_TO_F16_PACK (98+_k*4), R69, R68, CTRL_WAIT(4, 6)
        S_HMUL2_R (98+_k*4), (98+_k*4), R39, CTRL_ALU(1)
        S_F32_TO_F16_PACK (99+_k*4), R71, R70, CTRL_WAIT(8, 6)
        S_HMUL2_R (99+_k*4), (99+_k*4), R39, CTRL_ALU(4)
        %assign _k _k + 1
    %endrep

    ; Initialize online softmax state & 64 VKQ half2 accumulators (R160..R223)
    S_MOV_I R28, 0, CTRL_ALU(1)                         ; t0 = 0
    S_MOV_I R40, 0xf1749d80, CTRL_ALU(1)                ; m_h0 = -1e30f
    S_MOV_I R41, 0xf1749d80, CTRL_ALU(1)                ; m_h1 = -1e30f
    S_MOV_I R42, 0, CTRL_ALU(1)                         ; l_h0 = 0.0f
    S_MOV_I R43, 0, CTRL_ALU(1)                         ; l_h1 = 0.0f
    %assign _z 160
    %rep 64
        S_MOV_I _z, 0, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep

.gqa8_tile:
    ; Warp 0 (tid < 32) resolves kv_row[0..31], kv_valid[0..31], and (sparse) rmask[0..7] into SMEM!
    S_ISETP_U32_I CMP_NE, P0, R3, 0, CTRL_YLD(13)
    S_BRA .gqa8_meta_sync, PRED_P0, CTRL_ALU(5)
    S_IADD3_R R30, R28, R6, RZ, CTRL_ALU(6)             ; pos = t0 + lane (0..31)
    S_ISETP_U32_R CMP_LT, P0, R30, R18, CTRL_YLD(13)    ; P0 = (pos < n_full)
%if %2 == 1
    ; Sparse: lanes 0..7 load rmask[(t0>>2) + lane] -> SMEM[0x2000 + lane*4]
    S_ISETP_U32_I CMP_LT, P1, R6, 8, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R28, 2, CTRL_ALU(5)              ; t0 >> 2
    S_IADD3_R R31, R31, R6, RZ, CTRL_ALU(6)             ; u_rm
    S_SHL_I   R32, R31, 2, CTRL_ALU(6)                  ; u_rm * 4
    S_ISETP_U32_R CMP_LT, P2, R32, R18, CTRL_YLD(13)    ; (u_rm*4) < n_full
    S_MOV_I   R33, 0, CTRL_ALU(1)
    S_MOV_I   R33, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I   R33, 0, CTRL_ALU(6), PRED_NP2
    S_ISETP_U32_I CMP_NE, P2, R33, 0, CTRL_YLD(13)      ; P2 = (lane<8 && u_rm*4 < n_full)
    S_IMAD_WIDE_U32_I R34, R31, 4, R14, CTRL_ALU(6)     ; &grp_rmask_g[u_rm]
    S_MOV_I   R36, 0, CTRL_ALU(6)
    S_LDG_E   R36, R34, 0, CTRL_WR(1, 1), PRED_P2
    ; All 32 lanes: load pool = grp_pools_g[pos >> 2] if pos < n_full
    S_SHF_R_U32_I R31, R30, 2, CTRL_ALU(1)              ; u = pos >> 2
    S_LOP3_I      R32, R30, 3, LOP3_AND, CTRL_ALU(5)    ; r = pos & 3
    S_IMAD_WIDE_U32_I R44, R31, 4, R12, CTRL_ALU(6)     ; &grp_pools_g[u]
    S_MOV_I   R37, 0, CTRL_ALU(6)
    S_LDG_E   R37, R44, 0, CTRL_WR(0, 2), PRED_P0
    S_SHL_I   R33, R6, 2, CTRL_ALU(6)                   ; lane * 4
    S_STS     R33, 0x2000, R36, CTRL_RD_WAIT(4, 2, 2), PRED_P1
    S_SHL_I   R37, R37, 2, CTRL_WAIT(17, 6)             ; wait bar 0 + STS RD bar 4
    S_LOP3_R  R37, R37, R32, LOP3_OR, CTRL_ALU(1)       ; kv_full = (p << 2) | r
%else
    S_MOV_R   R37, R30, CTRL_ALU(1)                     ; kv_full = pos
    S_SHL_I   R33, R6,  2, CTRL_ALU(1)                  ; lane * 4
%endif
    ; Exact descending tail math (rel = pos - n_full)
    S_ISUB_R  R31, R30, R18, CTRL_ALU(6)
    S_MOV_I   R31, 24, CTRL_ALU(6), PRED_P0
    S_IMAD_I  R32, R31, 43, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I R32, R32, 7, CTRL_ALU(6)              ; j_slot = rel / 3
    S_IMAD_I  R34, R32, 3, RZ, CTRL_ALU(6)
    S_ISUB_R  R34, R31, R34, CTRL_ALU(6)                ; s_slot = rel % 3
    S_IADD3_R R35, R16, R32, RZ, CTRL_ALU(6)            ; q_slot = q_base + j_slot
    S_IADD3_I R36, R35, 1, RZ, CTRL_ALU(6)
    S_LOP3_I  R36, R36, 3, LOP3_AND, CTRL_ALU(6)        ; tl_slot = (q_slot + 1) & 3
    S_ISUB_R  R38, R35, R34, CTRL_ALU(6)                ; kv_tail = q_slot - s_slot
    S_MOV_R   R38, R37, CTRL_ALU(1), PRED_P0            ; kv_row
    S_MOV_I   R39, 1, CTRL_ALU(1)
    S_ISETP_U32_I CMP_GE, P1, R31, 24, CTRL_YLD(13)
    S_MOV_I   R39, 0, CTRL_ALU(1), PRED_P1
    S_ISETP_U32_R CMP_GE, P1, R35, R17, CTRL_YLD(13)
    S_MOV_I   R39, 0, CTRL_ALU(1), PRED_P1
    S_ISETP_U32_R CMP_GE, P1, R34, R36, CTRL_YLD(13)
    S_MOV_I   R39, 0, CTRL_ALU(1), PRED_P1
    S_MOV_I   R39, 1, CTRL_ALU(6), PRED_P0              ; kv_valid
    S_STS     R33, 0x2020, R38, CTRL_RD(4, 1)
    S_STS     R33, 0x20A0, R39, CTRL_RD(4, 2)
    S_NOP     CTRL_WAIT(16, 1)
.gqa8_meta_sync:
    S_BAR_SYNC CTRL_ALU(6)

    ; Sub-tile 0 Q @ K^T (pos = t0 .. t0+15) -> save into R80..R87
    QSA_GQA8_LOAD_KV R8, 0
    QSA_GQA8_QK_MMA
    %assign _m 0
    %rep 8
        S_MOV_R (80 + _m), (48 + _m), CTRL_ALU(1)
        %assign _m _m + 1
    %endrep

    ; Sub-tile 1 Q @ K^T (pos = t0+16 .. t0+31; skip if t0+16 >= L_g, uniform across CTA!)
    S_IADD3_I R30, R28, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P6, R30, R19, CTRL_YLD(13)
    S_BRA .gqa8_sub1_skip, PRED_NP6, CTRL_ALU(5)
    S_BAR_SYNC CTRL_ALU(6)                              ; wait all warps done reading K0
    QSA_GQA8_LOAD_KV R8, 16
    QSA_GQA8_QK_MMA
    S_BRA .gqa8_mask, PRED_PT, CTRL_ALU(5)
.gqa8_sub1_skip:
    %assign _m 48
    %rep 8
        S_MOV_I _m, 0xff800000, CTRL_ALU(1)
        %assign _m _m + 1
    %endrep

.gqa8_mask:
    ; Mask all 8 key scores for BOTH h0 and h1 (R30 = t0 + 2*ti)
    S_IADD3_R R30, R28, R5, RZ, CTRL_ALU(6)
%if %2 == 0
    QSA_GQA8_MASK_DENSE R80, R82, 0
    QSA_GQA8_MASK_DENSE R81, R83, 1
    QSA_GQA8_MASK_DENSE R84, R86, 8
    QSA_GQA8_MASK_DENSE R85, R87, 9
    QSA_GQA8_MASK_DENSE R48, R50, 16
    QSA_GQA8_MASK_DENSE R49, R51, 17
    QSA_GQA8_MASK_DENSE R52, R54, 24
    QSA_GQA8_MASK_DENSE R53, R55, 25
%else
    QSA_GQA8_MASK_PAIR_SPARSE R80, R81, R82, R83, 0
    QSA_GQA8_MASK_PAIR_SPARSE R84, R85, R86, R87, 8
    QSA_GQA8_MASK_PAIR_SPARSE R48, R49, R50, R51, 16
    QSA_GQA8_MASK_PAIR_SPARSE R52, R53, R54, R55, 24
%endif

    ; Online softmax for h0 (even VKQ) and h1 (odd VKQ) -> P0 in R56..R59, P1 in R60..R63
    QSA_GQA8_SOFTMAX_HEAD R80, R81, R84, R85, R48, R49, R52, R53, R40, R42, 0, R56, R60
    QSA_GQA8_SOFTMAX_HEAD R82, R83, R86, R87, R50, R51, R54, R55, R41, R43, 1, R57, R61

    ; Sub-tile 0 P @ V (pos = t0 .. t0+15)
    S_BAR_SYNC CTRL_ALU(6)                              ; wait all warps done reading K
    QSA_GQA8_LOAD_KV R10, 0
    QSA_GQA8_PV_MMA R56

    ; Sub-tile 1 P @ V (if t0+16 < L_g, uniform across CTA!)
    S_IADD3_I R30, R28, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P6, R30, R19, CTRL_YLD(13)
    S_BRA .gqa8_pv1_skip, PRED_NP6, CTRL_ALU(5)
    S_BAR_SYNC CTRL_ALU(6)                              ; wait all warps done reading V0
    QSA_GQA8_LOAD_KV R10, 16
    QSA_GQA8_PV_MMA R60
.gqa8_pv1_skip:

    ; Advance t0 by 32; sync before next tile overwrites metadata/KV SMEM!
    S_IADD3_I R28, R28, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P6, R28, R19, CTRL_YLD(13)
    S_BRA .gqa8_done, PRED_NP6, CTRL_ALU(5)
    S_BAR_SYNC CTRL_ALU(6)
    S_BRA .gqa8_tile, PRED_PT, CTRL_ALU(5)

.gqa8_done:
    ; Warp-reduce rowsums l_h0 (R42) and l_h1 (R43) across 4 lanes (offset 2 then 1)
    S_SHFL_BFLY R89, R42, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY R90, R43, 2, CTRL_WR(1, 2)
    S_FADD_R R42, R42, R89, CTRL_WAIT(1, 1)
    S_FADD_R R43, R43, R90, CTRL_WAIT(2, 6)
    S_SHFL_BFLY R89, R42, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY R90, R43, 1, CTRL_WR(1, 2)
    S_FADD_R R42, R42, R89, CTRL_WAIT(1, 1)
    S_FADD_R R43, R43, R90, CTRL_WAIT(2, 6)
    S_MUFU MUFU_RCP, R42, R42, CTRL_WR(0, 1)
    S_MUFU MUFU_RCP, R43, R43, CTRL_WR(1, 1)

    ; Compute Out_ptr & Gate_ptr for h0 (R32:33, R34:35) and h1 (R36:37, R38:39)
    S_IADD3_I R30, R24, -1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R R31, R23, R30, CTRL_ALU(1)             ; t_safe
    S_MOV_C0 R30, 0x1a4, CTRL_ALU(1)                    ; qwidth
    S_MOV_C0 R32, 0x180, CTRL_ALU(1)                    ; snorm_va
    S_MOV_C0 R33, 0x184, CTRL_ALU(1)
    S_MOV_C0 R34, 0x178, CTRL_ALU(1)                    ; sqkv_va
    S_MOV_C0 R35, 0x17c, CTRL_ALU(5)
    S_IMAD_I R44, R1,  8, RZ, CTRL_ALU(1)
    S_IMAD_R R45, R31, R30, RZ, CTRL_ALU(5)             ; t_safe * qwidth
    S_IMAD_I R44, R3,  2, R44, CTRL_ALU(6)              ; h0 = kh*8 + 2*warp
    S_IMAD_I R45, R44, 256, R45, CTRL_ALU(6)            ; base_elem = t_safe*qwidth + h0*256
    S_IADD3_R R46, R45, R5, RZ, CTRL_ALU(1)             ; + 2*ti
    S_SHL_I   R47, R45, 1,  CTRL_ALU(5)                 ; 2 * base_elem
    S_IADD3_R R47, R47, R5, RZ, CTRL_ALU(6)             ; + 2*ti
    S_IMAD_WIDE_U32_I R32, R46, 4, R32, CTRL_ALU(1)     ; Out_ptr_h0
    S_IMAD_WIDE_U32_I R34, R47, 4, R34, CTRL_ALU(6)     ; Gate_ptr_h0 (-1024)
    S_MOV_I   R44, 1024, CTRL_ALU(1)
    S_MOV_I   R45, 2048, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R36, R44, 1, R32, CTRL_ALU(1)     ; Out_ptr_h1 = Out_ptr_h0 + 1024
    S_IMAD_WIDE_U32_I R38, R45, 1, R34, CTRL_ALU(1)     ; Gate_ptr_h1 = Gate_ptr_h0 + 2048 (-1024)
    S_ISETP_U32_R CMP_LT, P3, R23, R24, CTRL_WAIT_YLD(3, 13) ; wait RCP bars 0,1

    ; Finalize & store all 32 col-pairs (256 cols) for BOTH h0 and h1!
    %assign _i 0
    %rep 32
        S_LDG_E_64 R64, R34, (1024 + 32*_i), CTRL_WR(2, 1) ; gate h0
        S_LDG_E_64 R66, R38, (1024 + 32*_i), CTRL_WR(3, 2) ; gate h1
        S_FMUL_I R64, R64, F32_NEG_LOG2E, CTRL_WAIT(4, 1)
        S_FMUL_I R65, R65, F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I R66, R66, F32_NEG_LOG2E, CTRL_WAIT(8, 1)
        S_FMUL_I R67, R67, F32_NEG_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R68, R64, CTRL_WR(0, 1)
        S_MUFU MUFU_EX2, R69, R65, CTRL_WR(1, 1)
        S_MUFU MUFU_EX2, R70, R66, CTRL_WR(2, 1)
        S_MUFU MUFU_EX2, R71, R67, CTRL_WR(3, 1)
        S_F16_TO_F32_H0 R72, (160 + 2*_i),     CTRL_ALU(1)
        S_F16_TO_F32_H1 R73, (160 + 2*_i),     CTRL_ALU(1)
        S_F16_TO_F32_H0 R74, (161 + 2*_i),     CTRL_ALU(1)
        S_F16_TO_F32_H1 R75, (161 + 2*_i),     CTRL_ALU(6)
        S_FMUL_R R72, R72, R42, CTRL_ALU(1)
        S_FMUL_R R73, R73, R42, CTRL_ALU(1)
        S_FMUL_R R74, R74, R43, CTRL_ALU(1)
        S_FMUL_R R75, R75, R43, CTRL_ALU(1)
        S_FADD_I R68, R68, F32_ONE, CTRL_WAIT(1, 1)
        S_FADD_I R69, R69, F32_ONE, CTRL_WAIT(2, 1)
        S_FADD_I R70, R70, F32_ONE, CTRL_WAIT(4, 1)
        S_FADD_I R71, R71, F32_ONE, CTRL_WAIT(8, 6)
        S_MUFU MUFU_RCP, R68, R68, CTRL_WR(0, 1)
        S_MUFU MUFU_RCP, R69, R69, CTRL_WR(1, 1)
        S_MUFU MUFU_RCP, R70, R70, CTRL_WR(2, 1)
        S_MUFU MUFU_RCP, R71, R71, CTRL_WR(3, 2)
        S_FMUL_R R68, R68, R72, CTRL_WAIT(1, 1)
        S_FMUL_R R69, R69, R73, CTRL_WAIT(2, 1)
        S_FMUL_R R70, R70, R74, CTRL_WAIT(4, 1)
        S_FMUL_R R71, R71, R75, CTRL_WAIT(8, 6)
        S_STG_E_64 R32, (32*_i), R68, CTRL_RD(5, 1), PRED_P3
        S_STG_E_64 R36, (32*_i), R70, CTRL_RD(5, 2), PRED_P3
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i + 1
    %endrep
    FINISH
%endmacro

FLASH256_QSA_GQA8_KERNEL k_flash256_qsa_gqa8, 0
FLASH256_QSA_GQA8_KERNEL k_flash256_qsa_sparse_gqa8, 1
%endif

%ifndef SASS_SM120
; Batch=1..8 GQA-8 FP16-KV HMMA Flash Attention matching llama.cpp flash_attn_ext_f16<256,256,1,8>.
; grid = (nkv, batch, 4), block = (128, 1, 1) [4 warps = np=4, nbatch_fa=64 (16 keys/warp)],
; regs = 224, smem = 8192 (4 warps x 2048 B). Reads start_pos dynamically from [state_va + 4].
; %2 = 0: dense (n_kv <= 2051), %2 = 1: sparse (c0[0x1a8..0x1af] = u64 sel_pools_va [B, 512] i32).
%macro FLASH256_DEC_GQA8_KERNEL 2
KERNEL %1
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)         ; kh (0..nkv-1)
    S_S2R R3, SR_CTAID_Z, CTRL_WR(2, 1)         ; v_chunk (0..3)
    S_S2R R34, SR_CTAID_Y, CTRL_WR(4, 1)        ; b (0..batch-1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)            ; sq_va
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 208, 0x168, CTRL_ALU(1)            ; k_cache_va
    S_MOV_C0 209, 0x16c, CTRL_ALU(1)
    S_MOV_C0 210, 0x170, CTRL_ALU(1)            ; v_cache_va
    S_MOV_C0 211, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x178, CTRL_ALU(1)            ; sqkv_va
    S_MOV_C0 R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x180, CTRL_ALU(1)            ; snorm_va
    S_MOV_C0 R23, 0x184, CTRL_ALU(1)
    S_MOV_C0 R14, 0x188, CTRL_ALU(1)            ; state_va
    S_MOV_C0 R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0 R35, 0x190, CTRL_ALU(1)            ; nhead
    S_MOV_C0 R7,  0x194, CTRL_ALU(6)            ; nkv

    ; Load dynamic start_pos from [state_va + 4] on bar 3
    S_LDG_E R6, R14, 4, CTRL_WR(3, 1)
    S_SHL_I R7, R7, 8, CTRL_ALU(1)              ; kvwidth = nkv * 256
    S_SHL_I R35, R35, 8, CTRL_ALU(1)            ; qwidth = nhead * 256
    S_SHF_R_U32_I R2, R0, 5, CTRL_WAIT(23, 1)   ; warp (0..3), wait bars 0,1,2,4
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(6)  ; lane (0..31)
    S_SHL_I R3, R3, 6, CTRL_ALU(1)              ; v_col_base = v_chunk * 64
    S_SHF_R_U32_I R4, R0, 2, CTRL_ALU(1)        ; g_row = lane >> 2 (0..7)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R5, R5, 1, CTRL_ALU(6)              ; 2*ti = (lane & 3) * 2

    ; kv_len = start_pos + b + 1 (wait bar 3)
    S_IADD3_I R6, R6, 1, RZ, CTRL_WAIT(8, 6)
    S_IADD3_R R6, R6, R34, RZ, CTRL_ALU(6)

    ; h_abs = kh * 8 + g_row -> R8
    S_IMAD_I R8, R1, 8, R4, CTRL_ALU(6)
    ; Q_ptr = sq_va + (b*qwidth + h_abs*256 + R5)*4
    S_IMAD_R R32, R34, R35, R5, CTRL_ALU(6)
    S_IMAD_I R32, R8, 256, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R32, 4, R10, CTRL_ALU(6)
    ; Out_ptr = snorm_va + (b*qwidth + h_abs*256 + v_col_base + R5)*4
    S_IADD3_R R32, R32, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R32, 4, R22, CTRL_ALU(6)
    ; Gate_ptr = sqkv_va + (b*2*qwidth + h_abs*512 + v_col_base + R5)*4 (gate at +1024 B)
    S_SHL_I R35, R35, 1, CTRL_ALU(6)
    S_IMAD_R R33, R34, R35, R3, CTRL_ALU(6)
    S_IMAD_I R33, R8, 512, R33, CTRL_ALU(6)
    S_IADD3_R R33, R33, R5, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R26, R33, 4, R26, CTRL_ALU(6)

    ; Immutable K_base (208:209) = k_cache + (kh*256 + R5)*2
    S_IMAD_I R32, R1, 256, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 208, R32, 2, 208, CTRL_ALU(6)
    ; Immutable V_base (210:211) = v_cache + (kh*256 + v_col_base + (lane&7)*8)*2
    S_LOP3_I R33, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R33, R33, 8, R3, CTRL_ALU(6)
    S_IMAD_I R33, R1, 256, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 210, R33, 2, 210, CTRL_ALU(6)

    ; Per-warp SMEM staging offsets (warp * 2048)
    S_SHL_I R32, R2, 11, CTRL_ALU(1)
    S_SHL_I R30, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(1)
    S_LOP3_I R33, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R R30, R30, R32, RZ, CTRL_ALU(1)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R33, 128, R31, CTRL_ALU(6)
    S_IADD3_R R31, R31, R32, RZ, CTRL_ALU(6)

    ; Load Q[h_abs] -> FP16 * half2(0.0625, 0.0625) in R96..R159 (rows 0..7)
    S_MOV_I 201, 0x2c002c00, CTRL_ALU(6)
    %assign _k 0
    %rep 16
        S_LDG_E_64 R64, R10, (_k*64),    CTRL_WR(0, 1)
        S_LDG_E_64 R68, R10, (_k*64+32), CTRL_WR(2, 1)
        S_F32_TO_F16_PACK (96+_k*4), R65, R64, CTRL_WAIT(1, 6)
        S_HMUL2_R (96+_k*4), (96+_k*4), 201, CTRL_ALU(1)
        S_MOV_I (97+_k*4), 0, CTRL_ALU(1)
        S_F32_TO_F16_PACK (98+_k*4), R69, R68, CTRL_WAIT(4, 6)
        S_HMUL2_R (98+_k*4), (98+_k*4), 201, CTRL_ALU(1)
        S_MOV_I (99+_k*4), 0, CTRL_ALU(4)
        %assign _k _k+1
    %endrep

    ; Initialize reverse-order FP32 stream-K accumulator (warp 0) and tile range:
    ;   n_full = kv_len & ~3, n_tail = kv_len & 3.
    ;   If n_tail != 0: first tile is [n_full, kv_len), next_full = n_full.
    ;   Else:           first tile is [(n_full-1)&~63, n_full), next_full = tile_start.
    ; Matches llama.cpp QSA top_k_rows (tail in block [256..]) + stream_k reverse FP32 fixup.
    S_MOV_I 192, 0xf1749d80, CTRL_ALU(1)        ; acc_m = -1e30f
    S_MOV_I 193, 0, CTRL_ALU(1)                 ; acc_l = 0.0f
    %assign _i 0
    %rep 16
        S_MOV_I (176+_i), 0, CTRL_ALU(1)        ; acc_v[0..15] = 0.0f
        %assign _i _i+1
    %endrep
    ; Optional Stream-K reverse-order multi-tile plan for batch=2..8:
    ;   c0[0x1a0..0x1a7]: u64 plan_va (0 = fast 1-tile/segment unrotated path for batch=1/nblocks==nkbc)
    ;   Plan entries (u32): bit30=is_tail ([n_full,kv_len)), bits0..29=full k_tile,
    ;   bit31=end-of-segment, 0xffffffff=end-of-tile. tile = b*nkv + kh.
    S_LOP3_I 213, R6, 0xfffffffc, LOP3_AND, CTRL_ALU(6) ; n_full = kv_len & ~3
%if %2 == 1
    ; Sparse mode: 217 = true_n_full (tail start), 213 = min(true_n_full, 2048) (<= 512 pools),
    ; 218:219 = sel_pools_va + b * 2048.
    S_MOV_R 217, 213, CTRL_ALU(1)
    S_MOV_I R64, 2048, CTRL_ALU(6)
    S_IMIN_U32_R 213, 213, R64, CTRL_ALU(1)
    S_MOV_C0 218, 0x1a8, CTRL_ALU(1)
    S_MOV_C0 219, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 218, R34, 2048, 218, CTRL_ALU(6)
%endif
    S_MOV_C0 214, 0x1a0, CTRL_ALU(1)                    ; plan_va lo
    S_MOV_C0 215, 0x1a4, CTRL_ALU(6)                    ; plan_va hi
    S_LOP3_R R64, 214, 215, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P0, R64, 0, CTRL_YLD(13)
    S_BRA .dec_fast_init, PRED_P0, CTRL_ALU(5)

    ; Stream-K plan path: tile = b * nkv + kh
    S_SHF_R_U32_I R64, R7, 8, CTRL_ALU(6)               ; nkv = kvwidth >> 8
    S_IMAD_R R64, R34, R64, R1, CTRL_ALU(6)             ; tile = b * nkv + kh
    S_IMAD_WIDE_U32_I R66, R64, 4, 214, CTRL_ALU(6)
    S_LDG_E R68, R66, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I 214, R68, 1, 214, CTRL_WAIT(1, 6)

.dec_plan_seg_start:
    S_LDG_E 216, 214, 0, CTRL_WR(0, 2)
    S_ISETP_U32_I CMP_EQ, P0, 216, -1, CTRL_WAIT_YLD(1, 13)
    S_BRA .dec_epilogue, PRED_P0, CTRL_ALU(5)
    S_MOV_I R40, 0xf1749d80, CTRL_ALU(1)                ; m = -1e30f
    S_MOV_I R42, 0, CTRL_ALU(1)                         ; s_even = 0.0f
    S_MOV_I 198, 0, CTRL_ALU(1)                         ; s_odd = 0.0f
    %assign _i 0
    %rep 16
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
.dec_plan_decode:
    S_LOP3_I R64, 216, 0x40000000, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P0, R64, 0, CTRL_YLD(13)
    S_BRA .dec_plan_tail, PRED_P0, CTRL_ALU(5)
    S_MOV_I R37, 0, CTRL_ALU(1)                         ; full tile (ascending)
    S_LOP3_I R38, 216, 0x3fffffff, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R38, R38, 6, CTRL_ALU(6)                    ; tile_start = k_tile * 64
    S_IADD3_I R39, R38, 64, RZ, CTRL_ALU(6)             ; tile_start + 64
    S_ISETP_U32_R CMP_GT, P0, R39, 213, CTRL_YLD(13)
    S_SEL_R R39, 213, R39, P0, CTRL_ALU(6)              ; tile_end = min(tile_start+64, n_full)
    S_BRA .dec_tile_body, PRED_PT, CTRL_ALU(5)
.dec_plan_tail:
    S_MOV_I R37, 1, CTRL_ALU(1)                         ; tail tile (descending)
%if %2 == 0
    S_MOV_R R38, 213, CTRL_ALU(1)                       ; tile_start = n_full
%else
    S_MOV_R R38, 217, CTRL_ALU(1)                       ; tile_start = true_n_full
%endif
    S_MOV_R R39, R6, CTRL_ALU(6)                        ; tile_end = kv_len
    S_BRA .dec_tile_body, PRED_PT, CTRL_ALU(5)

.dec_fast_init:
    S_MOV_R R36, 213, CTRL_ALU(1)                       ; next_full = n_full
    S_LOP3_I R37, R6, 3, LOP3_AND, CTRL_ALU(6)          ; n_tail = kv_len & 3
    S_ISETP_U32_I CMP_NE, P0, R37, 0, CTRL_YLD(13)
    S_BRA .dec_init_tail, PRED_P0, CTRL_ALU(5)
    ; n_tail == 0: first tile is [(n_full - 1) & ~63, n_full)
    S_IADD3_I R38, R36, -1, RZ, CTRL_ALU(6)
    S_LOP3_I R38, R38, 0xffffffc0, LOP3_AND, CTRL_ALU(6)
    S_MOV_R R39, R36, CTRL_ALU(1)                       ; tile_end = n_full
    S_MOV_R R36, R38, CTRL_ALU(6)                       ; next_full = tile_start
    S_BRA .dec_tile, PRED_PT, CTRL_ALU(5)
.dec_init_tail:
%if %2 == 0
    S_MOV_R R38, R36, CTRL_ALU(1)                       ; tile_start = n_full
%else
    S_MOV_R R38, 217, CTRL_ALU(1)                       ; tile_start = true_n_full
%endif
    S_MOV_R R39, R6, CTRL_ALU(6)                        ; tile_end = kv_len

.dec_tile:
    ; Fresh per-segment warp state (fast path: 1 tile per segment)
    S_MOV_I R40, 0xf1749d80, CTRL_ALU(1)                ; m = -1e30f
    S_MOV_I R42, 0, CTRL_ALU(1)                         ; s_even = 0.0f
    S_MOV_I 198, 0, CTRL_ALU(1)                         ; s_odd = 0.0f
    %assign _i 0
    %rep 16
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
.dec_tile_body:
    ; t0 = tile_start + warp*16 (199); P6 = (t0 < tile_end)
    ; P2 = is_tail (R37 != 0): llama.cpp top_k_rows lists tail keys in descending order
    ; [tile_end-1 .. tile_start], so map pos -> (tile_start + tile_end - 1) - pos.
    S_IADD3_R R35, R38, R39, RZ, CTRL_ALU(6)
    S_IADD3_I R35, R35, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P2, R37, 0, CTRL_ALU(6)
    S_SHL_I 201, R2, 4, CTRL_ALU(6)
    S_IADD3_R 199, R38, 201, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P6, 199, R39, CTRL_YLD(13)
    S_BRA .dec_sync, PRED_NP6, CTRL_ALU(5)

    ; 16-key Q @ K^T at t0..t0+15 -> R48, R49, R52, R53
    S_IADD3_R 201, 199, R4, RZ, CTRL_ALU(6)     ; t0 + g_row
    S_ISETP_U32_R CMP_LT, P4, 201, R39, CTRL_YLD(13)
    S_IADD3_I 202, 201, 8, RZ, CTRL_ALU(6)      ; t0 + g_row + 8
    S_ISETP_U32_R CMP_LT, P5, 202, R39, CTRL_YLD(13)
%if %2 == 0
    S_ISUB_R 201, R35, 201, CTRL_ALU(6), PRED_P2
%else
    S_BRA .dec_qk_tail, PRED_P2, CTRL_ALU(5)
    S_SHF_R_U32_I R14, 201, 2, CTRL_ALU(1)
    S_SHF_R_U32_I R16, 202, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R14, R14, 4, 218, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R16, R16, 4, 218, CTRL_ALU(6)
    S_MOV_I R64, 0, CTRL_ALU(1)
    S_MOV_I R65, 0, CTRL_ALU(6)
    S_LDG_E R64, R14, 0, CTRL_WR(0, 1), PRED_P4
    S_LDG_E R65, R16, 0, CTRL_WR(1, 2), PRED_P5
    S_LOP3_I 201, 201, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I 202, 202, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R64, R64, 2, CTRL_WAIT(1, 1)
    S_SHL_I R65, R65, 2, CTRL_WAIT(2, 6)
    S_LOP3_R 201, R64, 201, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R 202, R65, 202, LOP3_OR, CTRL_ALU(6)
    S_BRA .dec_qk_addr, PRED_PT, CTRL_ALU(5)
.dec_qk_tail:
    S_ISUB_R 201, R35, 201, CTRL_ALU(6)
.dec_qk_addr:
%endif
    S_IMAD_R R14, 201, R7, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R14, R14, 2, 208, CTRL_ALU(6)
    S_IMAD_R R16, 202, R7, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R16, 2, 208, CTRL_ALU(6)
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _k 0
    %rep 4
        %assign _i 0
        %rep 4
            S_MOV_I (64+4*_i), 0, CTRL_ALU(1)
            S_MOV_I (65+4*_i), 0, CTRL_ALU(1)
            S_MOV_I (66+4*_i), 0, CTRL_ALU(1)
            S_MOV_I (67+4*_i), 0, CTRL_ALU(6)
            S_LDG_E (64+4*_i), R14, ((_k+_i)*32),    CTRL_WR(_i, 1), PRED_P4
            S_LDG_E (65+4*_i), R14, ((_k+_i)*32+16), CTRL_WR(_i, 1), PRED_P4
            S_LDG_E (66+4*_i), R16, ((_k+_i)*32),    CTRL_WR(_i, 1), PRED_P5
            S_LDG_E (67+4*_i), R16, ((_k+_i)*32+16), CTRL_WR(_i, 1), PRED_P5
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_HMMA_16816_F32 R48, (96+4*(_k+_i)), (64+4*_i), R48, CTRL_WAIT((1<<_i), 4)
            S_HMMA_16816_F32 R52, (96+4*(_k+_i)), (66+4*_i), R52, CTRL_ALU(4)
            %assign _i _i+1
        %endrep
        %assign _k _k+4
    %endrep
    S_NOP CTRL_YLD(12)

    ; Mask out-of-bounds scores (pos = t0 + R5 + {0, 1, 8, 9} >= tile_end)
    S_IADD3_R 201, 199, R5, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_GE, P0, 201, R39, CTRL_YLD(13)
    S_MOV_I R48, 0xff800000, CTRL_ALU(1), PRED_P0
    S_IADD3_I 202, 201, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_GE, P0, 202, R39, CTRL_YLD(13)
    S_MOV_I R49, 0xff800000, CTRL_ALU(1), PRED_P0
    S_IADD3_I 202, 201, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_GE, P0, 202, R39, CTRL_YLD(13)
    S_MOV_I R52, 0xff800000, CTRL_ALU(1), PRED_P0
    S_IADD3_I 202, 201, 9, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_GE, P0, 202, R39, CTRL_YLD(13)
    S_MOV_I R53, 0xff800000, CTRL_ALU(6), PRED_P0

    ; Per-tile softmax over 16 keys (4 scores/lane x 4 lanes) + KQ_MAX_OFFSET
    S_FMAX_R R56, R48, R49, CTRL_ALU(1)
    S_FMAX_R R57, R52, R53, CTRL_ALU(6)
    S_FMAX_R R56, R56, R57, CTRL_ALU(6)
    S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
    S_FMAX_R R90, R56, R89, CTRL_WAIT(1, 6)
    S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
    S_FMAX_R R56, R90, R91, CTRL_WAIT(2, 6)
    S_FADD_I R56, R56, 0x40051340, CTRL_ALU(6)  ; + 3.0f * 0.6931f
    S_FMAX_R R57, R56, R40, CTRL_ALU(6)         ; m_new = max(score_max + offset, m_old)

    ; Exact fattn-mma-f16.cuh KQ_max_scale = (m_old - m_new >= -20) ? exp(m_old - m_new) : 0
    S_FSUB_R R64, R40, R57, CTRL_ALU(1)
    S_MOV_I  R66, 0xc1a00000, CTRL_ALU(6)       ; SOFTMAX_FTZ_THRESHOLD = -20.0f
    S_FSETP_R CMP_GE, P0, R64, R66, CTRL_ALU(1)
    S_FMUL_I R64, R64, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R65, R64, CTRL_WR(4, 4)    ; exp(m_old - m_new) on bar 4
    S_MOV_R  R40, R57, CTRL_ALU(6)              ; m = m_new (wait 6c before FSUB reads R40)

    ; exp2((score - m_new) * log2e) on bars 0..3
    S_FSUB_R R48, R48, R40, CTRL_ALU(1)
    S_FSUB_R R49, R49, R40, CTRL_ALU(1)
    S_FSUB_R R52, R52, R40, CTRL_ALU(1)
    S_FSUB_R R53, R53, R40, CTRL_ALU(6)
    S_FMUL_I R48, R48, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R49, R49, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R52, R52, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R53, R53, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R48, R48, CTRL_WR(0, 1)
    S_MUFU MUFU_EX2, R49, R49, CTRL_WR(1, 1)
    S_MUFU MUFU_EX2, R52, R52, CTRL_WR(2, 1)
    S_MUFU MUFU_EX2, R53, R53, CTRL_WR(3, 2)

    ; Rescale previous VKQ (half2) and accumulate s_even (R42) / s_odd (198) in exact tree
    S_FSEL_R R65, R65, RZ, P0, CTRL_WAIT(16, 6) ; KQ_max_scale (wait bar 4)
    S_F32_TO_F16_PACK R64, R65, R65, CTRL_ALU(6)
    %assign _i 0
    %rep 8
        %if _i == 7
            S_HMUL2_R (160+2*_i), (160+2*_i), R64, CTRL_ALU(6)
        %else
            S_HMUL2_R (160+2*_i), (160+2*_i), R64, CTRL_ALU(1)
        %endif
        %assign _i _i+1
    %endrep
    S_FADD_R R66, R48, R52, CTRL_WAIT(5, 1)
    S_FADD_R R67, R49, R53, CTRL_WAIT(10, 6)
    S_FFMA_R R42, R65, R42, R66, CTRL_ALU(1)
    S_FFMA_R 198, R65, 198, R67, CTRL_ALU(6)

    ; Pack P into R56..R59
    S_F32_TO_F16_PACK R56, R49, R48, CTRL_ALU(1)
    S_MOV_I R57, 0, CTRL_ALU(1)
    S_F32_TO_F16_PACK R58, R53, R52, CTRL_ALU(1)
    S_MOV_I R59, 0, CTRL_ALU(6)

    ; Load 16-key V tile at t0..t0+15 into this warp's SMEM slice (R30)
    S_SHF_R_U32_I 212, R0, 3, CTRL_ALU(6)
    S_IADD3_R 212, 212, 199, RZ, CTRL_ALU(6)
    %assign _i 0
    %rep 4
        %if _i == 0
            S_MOV_R 201, 212, CTRL_ALU(6)
        %else
            S_IADD3_I 201, 212, (4*_i), RZ, CTRL_ALU(6)
        %endif
        S_ISETP_U32_R CMP_LT, P4, 201, R39, CTRL_YLD(13)
        %if %2 == 0
            %if _i == 0
                S_ISUB_R 201, R35, 201, CTRL_ALU(6), PRED_P2
            %endif
        %else
            S_BRA .dec_v_tail_%[_i], PRED_P2, CTRL_ALU(5)
            S_SHF_R_U32_I R88, 201, 2, CTRL_ALU(6)
            S_IMAD_WIDE_U32_I R88, R88, 4, 218, CTRL_ALU(6)
            S_MOV_I R90, 0, CTRL_ALU(6)
            S_LDG_E R90, R88, 0, CTRL_WR(5, 2), PRED_P4
            S_LOP3_I 201, 201, 3, LOP3_AND, CTRL_ALU(6)
            S_SHL_I R90, R90, 2, CTRL_WAIT(32, 6)
            S_LOP3_R 201, R90, 201, LOP3_OR, CTRL_ALU(6)
            S_BRA .dec_v_addr_%[_i], PRED_PT, CTRL_ALU(5)
.dec_v_tail_%[_i]:
            %if _i == 0
                S_ISUB_R 201, R35, 201, CTRL_ALU(6)
            %endif
.dec_v_addr_%[_i]:
        %endif
        S_IMAD_R (80+2*_i), 201, R7, RZ, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I (80+2*_i), (80+2*_i), 2, 210, CTRL_ALU(6)
        S_MOV_I (64+4*_i), 0, CTRL_ALU(1)
        S_MOV_I (65+4*_i), 0, CTRL_ALU(1)
        S_MOV_I (66+4*_i), 0, CTRL_ALU(1)
        S_MOV_I (67+4*_i), 0, CTRL_ALU(6)
        S_LDG_E_128 (64+4*_i), (80+2*_i), 0, CTRL_WR(_i, 1), PRED_P4
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 4
        S_STS_128 R30, (_i*512), (64+4*_i), CTRL_RD_WAIT(4, (1 << _i), 2)
        %assign _i _i+1
    %endrep

.dec_sync:
    ; Unconditional barrier: all 4 warps reach here for every tile
    S_BAR_SYNC CTRL_WAIT(16, 6)
    S_BRA .dec_after_hmma, PRED_NP6, CTRL_ALU(5)

    %assign _i 0
    %rep 4
        S_LDSM_16_MT88_4 (64+4*_i), R31, (_i*32), CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HMMA_16816_F16 (160+2*_i), R56, (64+2*_i), (160+2*_i), CTRL_WAIT(((_i&1)==0) << (_i/2), 4)
        %assign _i _i+1
    %endrep
    S_NOP CTRL_YLD(12)

.dec_after_hmma:
    ; In Stream-K plan mode, if bit31 == 0, continue accumulating next tile in same segment
    S_LOP3_R R64, 214, 215, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P0, R64, 0, CTRL_YLD(13)
    S_BRA .dec_seg_reduce, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R65, 216, 31, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P0, R65, 0, CTRL_YLD(13)
    S_BRA .dec_seg_reduce, PRED_P0, CTRL_ALU(5)
    S_BAR_SYNC CTRL_ALU(6)
    S_MOV_I R64, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 214, R64, 4, 214, CTRL_ALU(6)
    S_LDG_E 216, 214, 0, CTRL_WR(0, 2)
    S_NOP CTRL_WAIT(1, 1)
    S_BRA .dec_plan_decode, PRED_PT, CTRL_ALU(5)

.dec_seg_reduce:
    ; Warp-reduce even (R42) and odd (198) sums across 4 lanes (shfl 2, shfl 1, then even+odd)
    ; Matches fattn-mma-f16.cuh 0x1c550..0x1c660 shfl(16)->shfl(8)->shfl(4) tree bit-for-bit!
    S_SHFL_BFLY R89, R42, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY R90, 198, 2, CTRL_WR(1, 2)
    S_FADD_R R42, R42, R89, CTRL_WAIT(1, 1)
    S_FADD_R 198, 198, R90, CTRL_WAIT(2, 6)
    S_SHFL_BFLY R89, R42, 1, CTRL_WR(2, 1)
    S_SHFL_BFLY R90, 198, 1, CTRL_WR(3, 2)
    S_FADD_R R42, R42, R89, CTRL_WAIT(4, 1)
    S_FADD_R 198, 198, R90, CTRL_WAIT(8, 6)
    S_FADD_R R42, R42, 198, CTRL_ALU(6)

.dec_publish:
    ; Publish each warp's per-tile (m_w, l_w, 8x VKQ half2) to smem[warp*2048 + lane*64]
    S_SHL_I R32, R2, 11, CTRL_ALU(1)
    S_SHL_I R33, R0, 6, CTRL_ALU(6)
    S_IADD3_R R32, R32, R33, RZ, CTRL_ALU(6)
    S_STS R32, 0, R40, CTRL_RD(4, 1)
    S_STS R32, 4, R42, CTRL_RD(4, 1)
    %assign _i 0
    %rep 8
        S_STS R32, (8+_i*4), (160+_i*2), CTRL_RD(4, 2)
        %assign _i _i+1
    %endrep
    S_BAR_SYNC CTRL_WAIT(16, 6)

    ; Only warp 0 merges this tile's 4 warps in FP32 and folds into (acc_m, acc_l, acc_v)
    S_ISETP_U32_I CMP_NE, P0, R2, 0, CTRL_YLD(13)
    S_BRA .dec_tile_done, PRED_P0, CTRL_ALU(5)

    ; Load m0..m3 (bar 0) and l0..l3 (bar 1) from smem[w*2048 + lane*64]
    S_LDS R48, R33, 0x0000, CTRL_WR(0, 1)
    S_LDS R49, R33, 0x0800, CTRL_WR(0, 1)
    S_LDS R50, R33, 0x1000, CTRL_WR(0, 1)
    S_LDS R51, R33, 0x1800, CTRL_WR(0, 1)
    S_LDS R52, R33, 0x0004, CTRL_WR(1, 1)
    S_LDS R53, R33, 0x0804, CTRL_WR(1, 1)
    S_LDS R54, R33, 0x1004, CTRL_WR(1, 1)
    S_LDS R55, R33, 0x1804, CTRL_WR(1, 1)

    ; tile_m = max(m0, m1, m2, m3) -> R40 (wait bar 0)
    S_FMAX_R R56, R48, R49, CTRL_WAIT(1, 1)
    S_FMAX_R R57, R50, R51, CTRL_ALU(6)
    S_FMAX_R R40, R56, R57, CTRL_ALU(6)

    ; c_w = exp2((m_w - tile_m) * log2e) -> R56..R59 (bars 2..5)
    S_FSUB_R R56, R48, R40, CTRL_ALU(1)
    S_FSUB_R R57, R49, R40, CTRL_ALU(1)
    S_FSUB_R R58, R50, R40, CTRL_ALU(1)
    S_FSUB_R R59, R51, R40, CTRL_ALU(6)
    S_FMUL_I R56, R56, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R57, R57, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R58, R58, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R59, R59, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R56, R56, CTRL_WR(2, 1)
    S_MUFU MUFU_EX2, R57, R57, CTRL_WR(3, 1)
    S_MUFU MUFU_EX2, R58, R58, CTRL_WR(4, 1)
    S_MUFU MUFU_EX2, R59, R59, CTRL_WR(5, 4)

    ; Zero c_w where l_w == 0 (wait bars 1..5 = mask 62)
    S_FSETP_R CMP_GT, P0, R52, RZ, CTRL_WAIT(62, 1)
    S_FSETP_R CMP_GT, P1, R53, RZ, CTRL_ALU(1)
    S_FSETP_R CMP_GT, P2, R54, RZ, CTRL_ALU(1)
    S_FSETP_R CMP_GT, P3, R55, RZ, CTRL_YLD(13)
    S_FSEL_R R56, R56, RZ, P0, CTRL_ALU(1)
    S_FSEL_R R57, R57, RZ, P1, CTRL_ALU(1)
    S_FSEL_R R58, R58, RZ, P2, CTRL_ALU(1)
    S_FSEL_R R59, R59, RZ, P3, CTRL_ALU(6)

    ; tile_l = (l0*c0 + l2*c2) + (l1*c1 + l3*c3) -> R197 (exact fattn-mma-f16.cuh shfl_xor(16,8) tree)
    S_FMUL_R R64, R52, R56, CTRL_ALU(1)
    S_FMUL_R R65, R53, R57, CTRL_ALU(1)
    S_FMUL_R R66, R54, R58, CTRL_ALU(1)
    S_FMUL_R R67, R55, R59, CTRL_ALU(6)
    S_FADD_R R64, R64, R66, CTRL_ALU(1)
    S_FADD_R R65, R65, R67, CTRL_ALU(6)
    S_FADD_R 197, R64, R65, CTRL_ALU(6)

    ; Stream-K reverse FP32 fold into (acc_m=192, acc_l=193, acc_v=176..191):
    ;   m_new = fmaxf(acc_m, tile_m) -> 196
    ;   s_acc = (acc_l > 0 && acc_m - m_new >= -20.0f) ? exp(acc_m - m_new) : 0.0f -> 194
    ;   s_t   = (tile_m - m_new >= -20.0f) ? exp(tile_m - m_new) : 0.0f -> 195
    S_FMAX_R 196, 192, R40, CTRL_ALU(6)
    S_FSUB_R R64, 192, 196, CTRL_ALU(1)         ; diff_acc
    S_FSUB_R R65, R40, 196, CTRL_ALU(1)         ; diff_t
    S_MOV_I  R66, 0xc1a00000, CTRL_ALU(6)       ; SOFTMAX_FTZ_THRESHOLD = -20.0f
    S_FSETP_R CMP_GE, P4, R64, R66, CTRL_ALU(1)
    S_FSETP_R CMP_GE, P5, R65, R66, CTRL_ALU(1)
    S_FSETP_R CMP_GT, P3, 193, RZ,  CTRL_YLD(13)
    S_FMUL_I R64, R64, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I R65, R65, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, 194, R64, CTRL_WR(0, 1)
    S_MUFU MUFU_EX2, 195, R65, CTRL_WR(1, 4)
    S_FSEL_R 194, 194, RZ, P4, CTRL_WAIT(1, 6)
    S_FSEL_R 194, 194, RZ, P3, CTRL_ALU(1)
    S_FSEL_R 195, 195, RZ, P5, CTRL_WAIT(2, 6)
    ; acc_l = fma(s_acc, acc_l, s_t * tile_l); acc_m = m_new (exact stream_k_fixup SASS order)
    S_FMUL_R 197, 197, 195, CTRL_ALU(6)
    S_FFMA_R 193, 194, 193, 197, CTRL_ALU(1)
    S_MOV_R  192, 196, CTRL_ALU(6)

    ; Merge 8 pairs (16 V cols) for this tile in FP32 and fold into acc_v[0..15]
    %assign _i 0
    %rep 8
        S_LDS R74, R33, (0x0008+_i*4), CTRL_WR(1, 1)
        S_LDS R75, R33, (0x0808+_i*4), CTRL_WR(1, 1)
        S_LDS R76, R33, (0x1008+_i*4), CTRL_WR(1, 1)
        S_LDS R77, R33, (0x1808+_i*4), CTRL_WR(1, 2)
        S_F16_TO_F32_H0 R70, R74, CTRL_WAIT(2, 1)
        S_F16_TO_F32_H1 R71, R74, CTRL_ALU(6)
        S_FMUL_R R72, R70, R56, CTRL_ALU(1)
        S_FMUL_R R73, R71, R56, CTRL_ALU(1)
        S_F16_TO_F32_H0 R70, R75, CTRL_ALU(1)
        S_F16_TO_F32_H1 R71, R75, CTRL_ALU(6)
        S_FFMA_R R72, R70, R57, R72, CTRL_ALU(1)
        S_FFMA_R R73, R71, R57, R73, CTRL_ALU(1)
        S_F16_TO_F32_H0 R70, R76, CTRL_ALU(1)
        S_F16_TO_F32_H1 R71, R76, CTRL_ALU(6)
        S_FFMA_R R72, R70, R58, R72, CTRL_ALU(1)
        S_FFMA_R R73, R71, R58, R73, CTRL_ALU(1)
        S_F16_TO_F32_H0 R70, R77, CTRL_ALU(1)
        S_F16_TO_F32_H1 R71, R77, CTRL_ALU(6)
        S_FFMA_R R72, R70, R59, R72, CTRL_ALU(1)
        S_FFMA_R R73, R71, R59, R73, CTRL_ALU(6)
        ; acc_v = fma(s_acc, acc_v, s_t * tile_v) (exact stream_k_fixup SASS order)
        S_FMUL_R R72, R72, 195, CTRL_ALU(1)
        S_FMUL_R R73, R73, 195, CTRL_ALU(6)
        S_FFMA_R (176+2*_i), 194, (176+2*_i), R72, CTRL_ALU(1)
        S_FFMA_R (177+2*_i), 194, (177+2*_i), R73, CTRL_ALU(6)
        %assign _i _i+1
    %endrep

.dec_tile_done:
    ; Sync all 4 warps before next segment overwrites SMEM
    S_BAR_SYNC CTRL_ALU(6)
    ; Check if Stream-K plan mode (214:215 != 0)
    S_LOP3_R R64, 214, 215, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P0, R64, 0, CTRL_YLD(13)
    S_BRA .dec_fast_next, PRED_P0, CTRL_ALU(5)
    S_MOV_I R64, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 214, R64, 4, 214, CTRL_ALU(6)
    S_BRA .dec_plan_seg_start, PRED_PT, CTRL_ALU(5)
.dec_fast_next:
    ; Fast 1-tile/segment path: advance to next lower 64-key tile if next_full (R36) > 0
    S_ISETP_U32_I CMP_EQ, P0, R36, 0, CTRL_YLD(13)
    S_BRA .dec_epilogue, PRED_P0, CTRL_ALU(5)
    S_MOV_I R37, 0, CTRL_ALU(1)                 ; full tiles are ascending
    S_MOV_R R39, R36, CTRL_ALU(1)               ; tile_end = next_full
    S_IADD3_I R38, R36, -1, RZ, CTRL_ALU(6)
    S_LOP3_I R38, R38, 0xffffffc0, LOP3_AND, CTRL_ALU(6) ; tile_start = (next_full-1)&~63
    S_MOV_R R36, R38, CTRL_ALU(6)               ; next_full = tile_start
    S_BRA .dec_tile, PRED_PT, CTRL_ALU(5)

.dec_epilogue:
    S_ISETP_U32_I CMP_NE, P0, R2, 0, CTRL_YLD(13)
    S_BRA .dec_done, PRED_P0, CTRL_ALU(5)

    ; inv_l = rcp(acc_l) -> R42 (bar 0)
    S_MUFU MUFU_RCP, R42, 193, CTRL_WR(0, 2)
    S_NOP CTRL_WAIT(1, 1)

    ; Normalize acc_v[0..15] by inv_l, apply sigmoid(gate), store to snorm
    %assign _i 0
    %rep 8
        S_LDG_E_64 R64, R26, (1024+32*_i), CTRL_WR(2, 2)
        S_FMUL_I R64, R64, F32_NEG_LOG2E, CTRL_WAIT(4, 1)
        S_FMUL_I R65, R65, F32_NEG_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R68, R64, CTRL_WR(3, 1)
        S_MUFU MUFU_EX2, R69, R65, CTRL_WR(4, 1)

        S_FADD_I R68, R68, F32_ONE, CTRL_WAIT(8, 1)
        S_FADD_I R69, R69, F32_ONE, CTRL_WAIT(16, 6)
        S_MUFU MUFU_RCP, R68, R68, CTRL_WR(3, 1)
        S_MUFU MUFU_RCP, R69, R69, CTRL_WR(4, 1)

        S_FMUL_R R72, (176+2*_i), R42, CTRL_ALU(1)
        S_FMUL_R R73, (177+2*_i), R42, CTRL_ALU(6)
        S_FMUL_R R68, R68, R72, CTRL_WAIT(8, 1)
        S_FMUL_R R69, R69, R73, CTRL_WAIT(16, 6)
        S_STG_E_64 R22, (_i*32), R68, CTRL_RD(5, 2)
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i+1
    %endrep
.dec_done:
    FINISH
%endmacro

FLASH256_DEC_GQA8_KERNEL k_flash256_dec_gqa8, 0
FLASH256_DEC_GQA8_KERNEL k_flash256_dec_gqa8_sparse, 1
%endif


%ifdef SASS_SM120 ; launched only by the SM120 host path
; Decode with a 256 head dimension, eight heads per KV head and an FP16 cache.
; One CTA takes one KV head and one of 32 key stripes. The eight heads that
; share the cache are the query rows, for two batch rows, so each key is read
; once instead of eight times.
; A stripe owns every 32nd group of 64 keys, whatever the batch or position, so
; a query gives the same bits alone or next to another one.
; k_attn_merge_stripes reduces the records: 256 FP32 values, maximum, sum.
;     c0[0x160] u64 sq_va, c0[0x168] u64 k_cache_va, c0[0x170] u64 v_cache_va
;     c0[0x188] u64 state_va ([+4] = u32 start_pos), c0[0x190] u32 nhead
;     c0[0x194] u32 nkv, c0[0x1a0] u64 records_va, c0[0x1a8] u32 batch
;     grid = (nkv, ceil(batch / 2), FLASH_STRIPES)
%define FLASH_STRIPES 32
%define FLASH_GROUP_KEYS 64
KERNEL k_flash256_decode
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)         ; KV head
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R R38, SR_CTAID_Z, CTRL_WR(3, 1)        ; stripe
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 R14, 0x168, CTRL_ALU(1)
    S_MOV_C0 R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R28, 0x170, CTRL_ALU(1)
    S_MOV_C0 R29, 0x174, CTRL_ALU(1)
    S_MOV_C0 R12, 0x188, CTRL_ALU(1)
    S_MOV_C0 R13, 0x18c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x1a0, CTRL_ALU(1)
    S_MOV_C0 R23, 0x1a4, CTRL_ALU(1)
    S_MOV_C0 R6, 0x190, CTRL_ALU(1)
    S_MOV_C0 R7, 0x194, CTRL_ALU(1)
    S_MOV_C0 R9, 0x1a8, CTRL_ALU(6)
    S_LDG_E R39, R12, 4, CTRL_WR(4, 2)          ; start_pos
    S_SHF_R_U32_I R3, R0, 5, CTRL_WAIT(15, 1)   ; warp = value panel
    S_LOP3_I R63, R0, 0x63, LOP3_AND, CTRL_ALU(1) ; 0 for a row's first thread
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(6)  ; lane
    S_SHF_R_U32_I R4, R0, 2, CTRL_ALU(1)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_SHL_I R2, R2, 1, CTRL_ALU(1)              ; first batch row
    S_IADD3_I R9, R9, -1, RZ, CTRL_ALU(1)
    S_IMAD_I R19, R7, 512, RZ, CTRL_ALU(6)      ; bytes per key row
    S_SHL_I R5, R5, 1, CTRL_ALU(1)              ; pair column
    S_IADD3_I R8, R2, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R R8, R8, R9, CTRL_ALU(6)        ; second row, or the first again
    S_IADD3_R R32, R39, R2, RZ, CTRL_WAIT(16, 1) ; query positions
    S_IADD3_R R33, R39, R8, RZ, CTRL_ALU(6)
    S_LOP3_I R39, R33, 0xfffffff0, LOP3_AND, CTRL_ALU(1) ; last tile
    S_IMAD_I R20, R1, 8, R4, CTRL_ALU(6)        ; query head
    S_IMAD_R R56, R2, R6, R20, CTRL_ALU(1)
    S_IMAD_R R57, R8, R6, R20, CTRL_ALU(6)
    S_IMAD_I R58, R56, 256, R5, CTRL_ALU(1)
    S_IMAD_I R59, R57, 256, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R12, R59, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R58, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R24, R57, 33792, R22, CTRL_ALU(1) ; 32 records per head
    S_IMAD_WIDE_U32_I R22, R56, 33792, R22, CTRL_ALU(1)
    S_IMAD_I R58, R38, 1056, RZ, CTRL_ALU(6)
    S_IMAD_I R58, R3, 256, R58, CTRL_ALU(6)
    S_IMAD_I R58, R5, 4, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R58, 1, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R24, R58, 1, R24, CTRL_ALU(1)
    S_IMAD_I R58, R1, 256, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R14, R58, 2, R14, CTRL_ALU(1)
    S_LOP3_I R58, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R58, R58, 8, RZ, CTRL_ALU(6)
    S_IMAD_I R58, R3, 64, R58, CTRL_ALU(6)
    S_IMAD_I R58, R1, 256, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R28, R58, 2, R28, CTRL_ALU(1)
    S_SHF_R_U32_I R61, R0, 3, CTRL_ALU(1)       ; lane's value row
    S_SHL_I R38, R38, 6, CTRL_ALU(1)            ; stripe's first key
    S_SHL_I R30, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(1)
    S_LOP3_I R58, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R58, 128, R31, CTRL_ALU(6)
    S_IMAD_I R30, R3, 2048, R30, CTRL_ALU(1)    ; 2 KiB value stage per warp
    S_IMAD_I R31, R3, 2048, R31, CTRL_ALU(1)
    S_SHL_I R44, R0, 5, CTRL_ALU(6)             ; lane's score slot
    S_IMAD_I R46, R3, 1024, R44, CTRL_ALU(1)    ; where this warp puts its scores
    S_SHL_I R47, R3, 4, CTRL_ALU(1)             ; warp's first key in a group
    S_MOV_R R34, R5, CTRL_ALU(1)
    S_IADD3_I R35, R5, 1, RZ, CTRL_ALU(1)
    S_IADD3_I R36, R5, 8, RZ, CTRL_ALU(1)
    S_IADD3_I R37, R5, 9, RZ, CTRL_ALU(1)
    ; Finite, so that a tile with every key masked leaves the state as it is.
    S_MOV_I R40, F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I R41, F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    S_MOV_I R43, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 32
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_ISETP_U32_R CMP_GT, P5, R38, R39, CTRL_YLD(13)
    S_BRA .last, PRED_P5, CTRL_ALU(5)
    FLASH_LOAD_Q
.group:
    ; No load may pass the last key: stop the rows there. Their scores are masked.
    S_IADD3_R R18, R38, R47, RZ, CTRL_ALU(6)
    S_IADD3_R R20, R18, R4, RZ, CTRL_ALU(6)
    S_IADD3_I R21, R20, 8, RZ, CTRL_ALU(6)
    S_IMIN_U32_R R20, R20, R33, CTRL_ALU(1)
    S_IMIN_U32_R R21, R21, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R R92, R20, R19, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R R94, R21, R19, R14, CTRL_ALU(6)
    FLASH_SCORE
    S_ISETP_U32_R CMP_GE, P4, R18, R39, CTRL_YLD(13)
    S_NOP CTRL_YLD(12)
    %assign _t 0
    %rep 4
        %assign _i 0
        %rep 4
            S_IADD3_I (88+_i), R38, (_t*16+4*_i), R61, CTRL_ALU(1+(_i==3)*5)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_IMIN_U32_R (88+_i), (88+_i), R33, CTRL_ALU(1+(_i==3)*5)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_IMAD_WIDE_U32_R (80+2*_i), (88+_i), R19, R28, CTRL_WAIT((_t!=0)*(_i==0)*WB120(16), (1+(_i==3)*5))
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_LDG_E_128 (FLASH_BUF(_t)+4*_i), (80+2*_i), 0, CTRL_WR_RD_WAIT((_t>>1), RB120(4), 0, 1)
            %assign _i _i+1
        %endrep
        %assign _t _t+1
    %endrep
    FLASH_SCALE
    S_BRA .scores, PRED_NP4, CTRL_WAIT(WB120(16), 5)
    %assign _i 0
    %rep 4
        S_IADD3_R (56+_i), R18, (34+_i), RZ, CTRL_ALU(1+(_i==3)*5)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_ISETP_U32_R CMP_GT, P0, (56+(_i>>2)*2+(_i&1)), (32+((_i>>1)&1)), CTRL_YLD(13)
        S_MOV_I (48+_i), 0xff800000, CTRL_ALU(1), PRED_P0
        %assign _i _i+1
    %endrep
.scores:
    FLASH_REDUCE
    S_IADD3_I R38, R38, ((FLASH_STRIPES-1)*FLASH_GROUP_KEYS), RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LE, P5, R38, R39, CTRL_YLD(13)
    S_BRA .group, PRED_P5, CTRL_ALU(5)
.last:
    S_ISETP_U32_I CMP_EQ, P5, R63, 0, CTRL_YLD(13)
    S_STG_E R22, 1024, R40, CTRL_ALU(2), PRED_P5
    S_STG_E R22, 1028, R42, CTRL_ALU(2), PRED_P5
    S_STG_E R24, 1024, R41, CTRL_ALU(2), PRED_P5
    S_STG_E R24, 1028, R43, CTRL_ALU(2), PRED_P5
    %assign _i 0
    %rep 8
        S_STG_E_64 R22, (_i*32), (160+4*_i), CTRL_ALU(2)
        S_STG_E_64 R24, (_i*32), (162+4*_i), CTRL_ALU(2)
        %assign _i _i+1
    %endrep
    FINISH

%endif

; A lane owns one score stripe. All eight warps in a head CTA compute identical
; coefficients, then each thread reduces one of the 256 output channels.
%assign merge_private 0
%assign merge_variants 1
%ifdef Q4_BATCH_WIDE
%assign merge_variants 2
%endif
%rep merge_variants
%if merge_private
KERNEL k_attn_merge_wide
%else
KERNEL k_attn_merge_stripes
%endif
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0 R4, 0x1a0, CTRL_ALU(1)
    S_MOV_C0 R5, 0x1a4, CTRL_ALU(1)
    S_MOV_C0 R6, 0x178, CTRL_ALU(1)
    S_MOV_C0 R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x180, CTRL_ALU(1)
    S_MOV_C0 R9, 0x184, CTRL_ALU(1)
    S_MOV_C0 R14, 0x190, CTRL_ALU(6)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1)
%if merge_private
    S_MOV_C0 R10, 0x188, CTRL_ALU(1)
    S_MOV_C0 R11, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R3, 64, R10, CTRL_WAIT(6, 6)
    S_LDG_E R3, R10, 32, CTRL_WR(1, 2)
    S_IMAD_R R1, R3, R14, R1, CTRL_WAIT(2, 6)
%else
    S_IMAD_R R1, R3, R14, R1, CTRL_WAIT(6, 6)
%endif
    S_IMAD_WIDE_U32_I R4, R1, 33792, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R2, 1056, R4, CTRL_ALU(6)
    S_LDG_E_64 R16, R10, 1024, CTRL_WR(0, 1)
    S_IMAD_I R12, R1, 512, R0, CTRL_ALU(1)
    S_IMAD_I R13, R1, 256, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R6, R12, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R13, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R0, 4, R4, CTRL_ALU(6)
    S_LDG_E R24, R6, 1024, CTRL_WR(1, 1)
    S_MOV_R R18, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R19, R18, _d, CTRL_WR(2, 4)
        S_FMAX_R R18, R18, R19, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FSUB_R R18, R16, R18, CTRL_ALU(6)
    S_FMUL_I R18, R18, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R18, R18, CTRL_WR(2, 4)
    S_FMUL_R R19, R17, R18, CTRL_WAIT(4, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R19, _d, CTRL_WR(2, 4)
        S_FADD_R R19, R19, R20, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_MUFU MUFU_RCP, R19, R19, CTRL_WR(2, 4)
    S_FMUL_R R18, R18, R19, CTRL_WAIT(4, 6)
    S_FMUL_I R24, R24, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
    S_MUFU MUFU_EX2, R24, R24, CTRL_WR(2, 4)
    S_FADD_I R24, R24, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU MUFU_RCP, R24, R24, CTRL_WR(2, 4)
    S_MOV_R R25, R24, CTRL_WAIT(4, 4)
    S_MOV_I R26, 0, CTRL_ALU(1)
    S_MOV_I R27, 0, CTRL_ALU(1)
    %assign _part 0
    %rep 8
        %assign _j 0
        %rep 4
            S_LDG_E (28+_j), R4, ((_part+_j)*1056), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_SHFL_IDX R20, R18, (_part+_j), CTRL_WR(4, 4)
            S_FFMA_R (26+(_j & 1)), (28+_j), R20, (26+(_j & 1)), CTRL_WAIT(16 | (1<<_j), 4)
            %assign _j _j+1
        %endrep
        %assign _part _part+4
    %endrep
    S_FADD_R R26, R26, R27, CTRL_ALU(6)
    S_FMUL_R R26, R26, R25, CTRL_ALU(6)
    S_STG_E R8, 0, R26, CTRL_ALU(4)
    FINISH
%assign merge_private 1
%endrep
%undef merge_private
%undef merge_variants
