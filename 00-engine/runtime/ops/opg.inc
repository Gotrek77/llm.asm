; ============================================================================
; opg.inc -- graph programs as NASM source: the macros that write a model
; family's graph program (the op runtime's TIEOPG1 format) into the current
; section, byte for byte, with nothing but NASM.
;
; A family source file:
;
;       %include "opg.inc"
;       family qwen3 1
;       ...                     (the statements below, one per line)
;       endfamily
;
; assembles alone to the program's bytes (nasm -f bin -o qwen3.opb qwen3.asm),
; or is included where a runtime carries it (prog_qwen3: %include
; "qwen3.asm", after an align 8). Comments are NASM's (';').
;
; Statements (a program starts with family and ends with endfamily):
;
;   family NAME ID          arch NAME|"NAME"...     tokenizer dense|qwen35
;   weights pack|gguf       flags N (llm_info)      shortname "Name"
;   scratch E               (the largest K of a matmul input)
;   context cap=E per_pos=E reserve=E
;   u32 NAME = E            f32 NAME = E            (scalars, in order)
;   tensor NAME "gguf name" [optional] [types T...]
;   ltensor NAME "blk.%d.name" [optional] [types T...]   (per layer)
;                           (types: the GGUF types the program and its pack
;                           rows serve, f32 f16 bf16 q8_0 q4_k q5_k q6_k;
;                           none: any; another type: the file is not served)
;   act NAME E [rows]       (f32, E elements; rows: x MAX_CHUNK)
;   view NAME = ACT + E     (E elements into ACT's first row)
;   state NAME E [when E] [zero]  (per layer, E bytes; zero: zeroed at reset)
;   rope NAME static|angles theta=E dims=E
;   graph forward|head ... end
;      for L in E ... end       if E ... [else ...] end
;      OPNAME key=value ...     (embed norm matmul rope_kv attention swiglu
;                               argmax last_row conv_l2 delta gated_norm
;                               ffn_glu; the keys below)
;
; Expressions: integers, floats, scalar names, L (the layer), B (the graph's
; rows), WTS (weight bytes), MAXSEQ, CHUNK (1 in a prompt chunk's graph,
; 0 in a decode step's), meta(@key) / meta_or(@key, E) and
; metaf / metaf_or for f32 values ('@' is "<general.architecture>."),
; has(T), rows(T), cols(T), f32(E), u32(E),
; sqrt(E), min/max(E, E), + - * / % << >> == != < <= > >= && || ! and
; c ? a : b. Float arithmetic is used when either side is f32. A weight is
; NAME, NAME[L] (a per-layer tensor) and NAME|OTHER (OTHER when NAME is
; absent). An op's value runs to the next key=. Write % with a space after
; it: NASM reads %1, %name and the like as its own.
;
; Format (little-endian): the magic 'TIEOPG1',0, then 35 dwords: version (1),
; family id, tokenizer, weight layout, then count / offset pairs of the
; string table (offsets into the string data, then the NUL-terminated
; strings), the expression table (offsets into the expression data, then
; the byte codes), scalars (expression, is f32), tensors (name string, per
; layer, optional), tensor references (tensor, fallback or -1), activations
; (expression, 0 / 1 rows / 2 view, base or -1), states (expression, when
; expression or -1, zero), RoPE tables (kind 1 static / 2 angles, theta and
; dims expressions), architectures (strings); the forward and head code's
; offsets and lengths; the context's cap, per-position and reserve
; expressions, flags, the short name's string, the scratch expression (or
; -1), and the offset of the tensors' type masks. The header takes 160
; bytes; every section starts 8-aligned, and the program ends so.
; Expressions are RPN byte codes, each ending in 0 (listed below).
; Graph code is records: op (1, op id, a word of field count, then per
; field: OPA offset word, kind byte, 0, value dword: an expression,
; activation, state, RoPE table or tensor reference), for (2, 0, 0, count
; expression, body length, body), if (3, 0, 0, condition, then and else
; lengths, bodies). Weight fields come first (w, w1, w2), the others in
; source order. Strings, expressions and tensor references are numbered in
; the order the source first uses them (an expression's operands before it;
; a state's when before its size; last, the family's name as the short name
; when there is no shortname, then the architectures), and strings and
; tensor references once each.
;
; Everything is computed by the preprocessor: the macros keep the program in
; numbered single-line macros and write it at endfamily as db / dd lines of
; constants (no labels), so the bytes do not depend on where they land.
; ============================================================================

%ifndef OPG_INC_ENGINE
%define OPG_INC_ENGINE

%assign OPG_P 0                         ; programs begun (names are per program)
%assign OPG_INFAM 0                     ; in family ... endfamily
%assign OPG_CG 0                        ; the graph being written (1 forward, 2 head)
%define OPG_LS ''                       ; the statement being read

; ---- field keys: OPG_KO_<op>_<key> offset, OPG_KK_<op>_<key> kind (op ''
; for every op's keys). Kinds: 1 u32 expression, 2 f32 expression, 3 W0,
; 4 W1, 5 W2 (weights), 6 a tensor in AUX, 7 activation, 8 state, 9 RoPE
%define OPG_KO__w       8
%define OPG_KK__w       3
%define OPG_KO__w1      272
%define OPG_KK__w1      4
%define OPG_KO__w2      288
%define OPG_KK__w2      5
%define OPG_KO__m       20
%define OPG_KK__m       1
%define OPG_KO__k       24
%define OPG_KK__k       1
%define OPG_KO__add     28
%define OPG_KK__add     1
%define OPG_KO__ldy     44
%define OPG_KK__ldy     1
%define OPG_KO__in      32
%define OPG_KK__in      7
%define OPG_KO__in2     36
%define OPG_KK__in2     7
%define OPG_KO__out     40
%define OPG_KK__out     7
%define OPG_KO__a3      208
%define OPG_KK__a3      7
%define OPG_KO__a4      212
%define OPG_KK__a4      7
%define OPG_KO__a5      216
%define OPG_KK__a5      7
%define OPG_KO__a6      220
%define OPG_KK__a6      7
%define OPG_KO__a7      224
%define OPG_KK__a7      7
; rope_kv and attention (AUX = 48)
%macro OPG_ATTKEYS 1
 %define OPG_KO_%1_qnorm        48
 %define OPG_KK_%1_qnorm        6
 %define OPG_KO_%1_knorm        56
 %define OPG_KK_%1_knorm        6
 %define OPG_KO_%1_kcache       64
 %define OPG_KK_%1_kcache       8
 %define OPG_KO_%1_vcache       72
 %define OPG_KK_%1_vcache       8
 %define OPG_KO_%1_cos          80
 %define OPG_KK_%1_cos          9
 %define OPG_KO_%1_sin          88
 %define OPG_KK_%1_sin          9
 %define OPG_KO_%1_nh           96
 %define OPG_KK_%1_nh           1
 %define OPG_KO_%1_nkv          100
 %define OPG_KK_%1_nkv          1
 %define OPG_KO_%1_hdim         104
 %define OPG_KK_%1_hdim         1
 %define OPG_KO_%1_kvstride     108
 %define OPG_KK_%1_kvstride     1
 %define OPG_KO_%1_scale        112
 %define OPG_KK_%1_scale        2
 %define OPG_KO_%1_eps          116
 %define OPG_KK_%1_eps          2
 %define OPG_KO_%1_flags        120
 %define OPG_KK_%1_flags        1
 %define OPG_KO_%1_rot          124
 %define OPG_KK_%1_rot          1
 %define OPG_KO_%1_maxseq       152
 %define OPG_KK_%1_maxseq       1
 %define OPG_KO_%1_bq           128
 %define OPG_KK_%1_bq           6
 %define OPG_KO_%1_bk           136
 %define OPG_KK_%1_bk           6
 %define OPG_KO_%1_bv           144
 %define OPG_KK_%1_bv           6
%endmacro
OPG_ATTKEYS rope_kv
OPG_ATTKEYS attention
%define OPG_KO_norm_weight      48
%define OPG_KK_norm_weight      6
%define OPG_KO_norm_eps         56
%define OPG_KK_norm_eps         2
%define OPG_KO_norm_flags       60
%define OPG_KK_norm_flags       1
%macro OPG_DELTAKEYS 1
 %define OPG_KO_%1_state        48
 %define OPG_KK_%1_state        8
 %define OPG_KO_%1_nqk          56
 %define OPG_KK_%1_nqk          1
 %define OPG_KO_%1_nv           60
 %define OPG_KK_%1_nv           1
 %define OPG_KO_%1_dk           64
 %define OPG_KK_%1_dk           1
 %define OPG_KO_%1_dv           68
 %define OPG_KK_%1_dv           1
%endmacro
OPG_DELTAKEYS conv_l2
OPG_DELTAKEYS delta
%define OPG_KO_conv_l2_eps      72
%define OPG_KK_conv_l2_eps      2
%define OPG_KO_gated_norm_eps   56
%define OPG_KK_gated_norm_eps   2
%define OPG_KO_gated_norm_hdim  60
%define OPG_KK_gated_norm_hdim  1

; GGUF tensor types (types T...)
%define OPG_GT_f32      0
%define OPG_GT_f16      1
%define OPG_GT_q8_0     8
%define OPG_GT_q4_k     12
%define OPG_GT_q5_k     13
%define OPG_GT_q6_k     14
%define OPG_GT_bf16     30

; expression byte codes (the runtime's evaluator)
; END 0, U32 1 (+ dword), F32 2 (+ dword), META 3 (+ string), META_OR 4
; (+ string; the default below it), SCALAR 5, LAYER 6, ROWS 7, COLS 8, HAS 9
; (+ tensor reference), BROWS 10, WTS 11, MAXSEQ 12, CHUNK 14; ADD 0x10 SUB
; MUL DIV MOD EQ NE LT LE GT GE LAND LOR NOT SEL MIN MAX(0x20) SHL SHR(0x22);
; FADD 0x30 FSUB FMUL FDIV U2F F2U FSQRT FLT FGT(0x38)

%define OPG_ISD(c) ((c) >= '0' && (c) <= '9')
%define OPG_ISW(c) (((c) >= 'a' && (c) <= 'z') || ((c) >= 'A' && (c) <= 'Z') || OPG_ISD(c) || (c) == '_')
%define OPG_ISX(c) (OPG_ISD(c) || ((c) >= 'a' && (c) <= 'f') || ((c) >= 'A' && (c) <= 'F'))
%define OPG_ISK(c) (OPG_ISW(c) || (c) == '.')
%define OPG_NOTQ(c) ((c) != '"' && (c) != 0)

%macro OPG_ERR 1
 %strcat OPG_EM 'opg: ', %1, ': ', OPG_LS
 %error OPG_EM
%endmacro

; ---- the lexer: OPG_LS -> tokens 1 .. OPG_TN: OPG_TT_i type (1 integer,
; 2 float, 3 word, 4 @key, 5 "string", 6 punctuation; 0 past the end) and
; OPG_TV_i value (the integer; the float's binary32 bits; the text as a
; string; the punctuation as a character constant, '<=' for two)

%macro OPG_CHAR 1                       ; OPG_CH = OPG_LS's character %1 (from 1), 0 past its end
 %assign OPG_CI %1
 %if OPG_CI > OPG_LL
  %assign OPG_CH 0
 %else
  %substr OPG_C OPG_LS OPG_CI
  %assign OPG_CH OPG_C
 %endif
%endmacro

%macro OPG_SCAN 2                       ; OPG_K = the first index from %1 whose character is not %2
 %assign OPG_K %1
 %rep OPG_LL + 1
  OPG_CHAR OPG_K
  %if %2(OPG_CH)
   %assign OPG_K OPG_K + 1
  %else
   %exitrep
  %endif
 %endrep
%endmacro

%macro OPG_TOK 2                        ; a token: type, value
 %assign OPG_TN OPG_TN + 1
 %assign OPG_TT_%[OPG_TN] %1
 %xdefine OPG_TV_%[OPG_TN] %2
%endmacro

%macro OPG_F32BITS 0                    ; OPG_D (binary64 bits, positive) -> OPG_FV (binary32, nearest even)
 %assign OPG_FE (OPG_D >> 52) & 0x7ff
 %assign OPG_FM OPG_D & 0xfffffffffffff
 %if OPG_FE == 0 && OPG_FM == 0
  %assign OPG_FV 0
 %else
  %assign OPG_FE OPG_FE - 1023 + 127
  %assign OPG_FM OPG_FM | (1 << 52)
  %assign OPG_FQ OPG_FM >> 29
  %assign OPG_FR OPG_FM & 0x1fffffff
  %if (OPG_FR > 0x10000000) || ((OPG_FR == 0x10000000) && ((OPG_FQ & 1) == 1))
   %assign OPG_FQ OPG_FQ + 1
  %endif
  %if OPG_FQ == 0x1000000
   %assign OPG_FQ OPG_FQ >> 1
   %assign OPG_FE OPG_FE + 1
  %endif
  %if OPG_FE < 1 || OPG_FE > 254
   OPG_ERR 'float outside f32 normal numbers'
   %assign OPG_FE 0
  %endif
  %assign OPG_FV (OPG_FE << 23) | (OPG_FQ & 0x7fffff)
 %endif
%endmacro

%macro OPG_LEXNUM 0                     ; a number at OPG_I
 %assign OPG_J OPG_I
 %assign OPG_NK 1                       ; 1 integer, 2 float
 %assign OPG_NE 0                       ; a float's exponent without a '.': its index
 OPG_CHAR OPG_I + 2
 %if OPG_C0 == '0' && (OPG_C1 == 'x' || OPG_C1 == 'X') && OPG_ISX(OPG_CH)
  OPG_SCAN OPG_I + 2, OPG_ISX
 %else
  OPG_SCAN OPG_I, OPG_ISD
  OPG_CHAR OPG_K
  %if OPG_CH == '.'
   %assign OPG_NK 2
   OPG_SCAN OPG_K + 1, OPG_ISD
  %endif
  OPG_CHAR OPG_K
  %if OPG_CH == 'e' || OPG_CH == 'E'
   %assign OPG_KE OPG_K
   OPG_CHAR OPG_KE + 1
   %assign OPG_E1 OPG_CH
   OPG_CHAR OPG_KE + 2
   %if OPG_ISD(OPG_E1)
    %if OPG_NK == 1
     %assign OPG_NE OPG_KE
    %endif
    %assign OPG_NK 2
    OPG_SCAN OPG_KE + 1, OPG_ISD
   %elif (OPG_E1 == '+' || OPG_E1 == '-') && OPG_ISD(OPG_CH)
    %if OPG_NK == 1
     %assign OPG_NE OPG_KE
    %endif
    %assign OPG_NK 2
    OPG_SCAN OPG_KE + 2, OPG_ISD
   %endif
  %endif
 %endif
 %if OPG_NE                             ; 1e5: NASM's floats want 1.e5
  %substr OPG_SUB OPG_LS OPG_J, OPG_NE - OPG_J
  %substr OPG_SUB2 OPG_LS OPG_NE, OPG_K - OPG_NE
  %strcat OPG_SUB OPG_SUB, '.', OPG_SUB2
 %else
  %substr OPG_SUB OPG_LS OPG_J, OPG_K - OPG_J
  %substr OPG_SUB2 OPG_LS OPG_K - 1
  %if OPG_SUB2 == '.'                   ; 1. is 1.0 to NASM
   %strcat OPG_SUB OPG_SUB, '0'
  %endif
 %endif
 %deftok OPG_NT OPG_SUB
 %if OPG_NK == 1
  %assign OPG_NV OPG_NT
 %else
  %assign OPG_D __?float64?__(OPG_NT)
  OPG_F32BITS
  %assign OPG_NV OPG_FV
 %endif
 OPG_TOK OPG_NK, OPG_NV
 %assign OPG_I OPG_K
%endmacro

%macro OPG_LEX 0
 %strlen OPG_LL OPG_LS
 %assign OPG_TN 0
 %assign OPG_I 1
 %rep OPG_LL                            ; (each pass takes a character or more)
  %if OPG_I <= OPG_LL
  OPG_CHAR OPG_I
  %assign OPG_C0 OPG_CH
  OPG_CHAR OPG_I + 1
  %assign OPG_C1 OPG_CH
  %assign OPG_PC OPG_C0 + OPG_C1 * 256
  %if OPG_C0 == ' ' || OPG_C0 == 9
   %assign OPG_I OPG_I + 1
  %elif OPG_ISD(OPG_C0)
   OPG_LEXNUM
  %elif OPG_C0 == '@'
   OPG_SCAN OPG_I + 1, OPG_ISK
   %if OPG_K == OPG_I + 1
    OPG_ERR 'a name after @'
    %assign OPG_K OPG_K + 1
   %endif
   %substr OPG_SUB OPG_LS OPG_I, OPG_K - OPG_I
   OPG_TOK 4, OPG_SUB
   %assign OPG_I OPG_K
  %elif OPG_ISW(OPG_C0)
   OPG_SCAN OPG_I, OPG_ISW
   %substr OPG_SUB OPG_LS OPG_I, OPG_K - OPG_I
   OPG_TOK 3, OPG_SUB
   %assign OPG_I OPG_K
  %elif OPG_C0 == '"'
   OPG_SCAN OPG_I + 1, OPG_NOTQ
   %if OPG_CH != '"'
    OPG_ERR 'unterminated string'
   %endif
   %substr OPG_SUB OPG_LS OPG_I + 1, OPG_K - OPG_I - 1
   OPG_TOK 5, OPG_SUB
   %assign OPG_I OPG_K + 1
  %elif OPG_PC == '==' || OPG_PC == '!=' || OPG_PC == '<=' || OPG_PC == '>=' || OPG_PC == '<<' || OPG_PC == '>>' || OPG_PC == '&&' || OPG_PC == '||'
   OPG_TOK 6, OPG_PC
   %assign OPG_I OPG_I + 2
  %elif OPG_C0 == '+' || OPG_C0 == '-' || OPG_C0 == '*' || OPG_C0 == '/' || OPG_C0 == 37 || OPG_C0 == '(' || OPG_C0 == ')' || OPG_C0 == '<' || OPG_C0 == '>' || OPG_C0 == '!' || OPG_C0 == '?' || OPG_C0 == ':' || OPG_C0 == ',' || OPG_C0 == '|' || OPG_C0 == '[' || OPG_C0 == ']' || OPG_C0 == '='
   OPG_TOK 6, OPG_C0
   %assign OPG_I OPG_I + 1
  %else
   OPG_ERR 'bad character'
   %assign OPG_I OPG_I + 1
  %endif
  %endif
 %endrep
 %assign OPG_K OPG_TN + 1
 %rep 4
  %assign OPG_TT_%[OPG_K] 0
  %assign OPG_TV_%[OPG_K] 0
  %assign OPG_K OPG_K + 1
 %endrep
%endmacro

%macro OPG_STMT 1+                      ; a statement's text -> tokens
 %defstr OPG_LS %1
 OPG_LEX
 %assign OPG_END_ OPG_TN + 1
%endmacro

%macro OPG_ISP 2                        ; OPG_R = token %1 is the punctuation %2 (and before OPG_END_)
 %assign OPG_R 0
 %assign OPG_RX %1
 %if OPG_RX < OPG_END_
  %if OPG_TT_%[OPG_RX] == 6
   %if OPG_TV_%[OPG_RX] == %2
    %assign OPG_R 1
   %endif
  %endif
 %endif
%endmacro

%macro OPG_NEEDP 3                      ; token %1 must be the punctuation %2 (%3: its text)
 OPG_ISP %1, %2
 %if !OPG_R
  OPG_ERR %3
 %endif
%endmacro

%macro OPG_ISKW 2                       ; OPG_R = token %1 is the word %2 (and before OPG_END_)
 %assign OPG_R 0
 %assign OPG_RX %1
 %if OPG_RX < OPG_END_
  %if OPG_TT_%[OPG_RX] == 3
   %deftok OPG_RW OPG_TV_%[OPG_RX]
   %ifidn OPG_RW, %2
    %assign OPG_R 1
   %endif
  %endif
 %endif
%endmacro

%macro OPG_WORD 1                       ; token %1 must be a word: OPG_W (as a token)
 %assign OPG_RX %1
 %if OPG_RX >= OPG_END_
  OPG_ERR 'a name expected'
  %define OPG_W OPG_none_
 %elif OPG_TT_%[OPG_RX] != 3
  OPG_ERR 'a name expected'
  %define OPG_W OPG_none_
 %else
  %deftok OPG_W OPG_TV_%[OPG_RX]
 %endif
%endmacro

; ---- the program's tables

%macro OPG_INTERN 0                     ; the string OPG_SV -> OPG_SID (a new one at the end)
 %assign OPG_SID -1
 %assign OPG_IK 0
 %rep OPG_SN
  %ifidn OPG_S_%[OPG_IK], OPG_SV
   %assign OPG_SID OPG_IK
   %exitrep
  %else
   %assign OPG_IK OPG_IK + 1
  %endif
 %endrep
 %if OPG_SID < 0
  %xdefine OPG_S_%[OPG_SN] OPG_SV
  %strlen OPG_SL_%[OPG_SN] OPG_SV
  %assign OPG_SID OPG_SN
  %assign OPG_SN OPG_SN + 1
 %endif
%endmacro

%macro OPG_EB 1                         ; a byte to OPG_CB (OPG_CBN bytes)
 %assign OPG_BV (%1) & 0xff
 %if OPG_CBN
  %xdefine OPG_CB OPG_CB, OPG_BV
 %else
  %xdefine OPG_CB OPG_BV
 %endif
 %assign OPG_CBN OPG_CBN + 1
%endmacro

%macro OPG_EI 1                         ; a dword to OPG_CB
 %assign OPG_IV (%1) & 0xffffffff
 OPG_EB OPG_IV
 OPG_EB OPG_IV >> 8
 OPG_EB OPG_IV >> 16
 OPG_EB OPG_IV >> 24
%endmacro

%macro OPG_TREF 2                       ; tensor reference (%1, fallback %2 or -1) -> OPG_TRID
 %assign OPG_RT %1
 %assign OPG_RF1 (%2) + 1
 %ifdef OPG_N%[OPG_P]_tr_%[OPG_RT]_%[OPG_RF1]
  %assign OPG_TRID OPG_N%[OPG_P]_tr_%[OPG_RT]_%[OPG_RF1]
 %else
  %assign OPG_N%[OPG_P]_tr_%[OPG_RT]_%[OPG_RF1] OPG_TRC
  %assign OPG_TRT_%[OPG_TRC] OPG_RT
  %assign OPG_TRF_%[OPG_TRC] OPG_RF1 - 1
  %assign OPG_TRID OPG_TRC
  %assign OPG_TRC OPG_TRC + 1
 %endif
%endmacro

%macro OPG_TENSOR_ 1                    ; the tensor named by token %1 -> OPG_TNID
 OPG_WORD %1
 %ifdef OPG_N%[OPG_P]_tn_%[OPG_W]
  %assign OPG_TNID OPG_N%[OPG_P]_tn_%[OPG_W]
 %else
  OPG_ERR 'unknown tensor'
  %assign OPG_TNID 0
 %endif
%endmacro

%macro OPG_TREFP 1                      ; a weight at token %1: NAME, NAME[L], NAME|OTHER -> OPG_TRID, OPG_TRNX (the token after it)
 %assign OPG_TRNX %1
 OPG_TENSOR_ OPG_TRNX
 %assign OPG_TRA OPG_TNID
 %assign OPG_TRB -1
 %assign OPG_TRNX OPG_TRNX + 1
 OPG_ISP OPG_TRNX, '['
 %if OPG_R
  OPG_ISKW OPG_TRNX + 1, L
  %if !OPG_R
   OPG_ERR 'expected L in [ ]'
  %endif
  OPG_NEEDP OPG_TRNX + 2, ']', 'expected ]'
  %assign OPG_TRNX OPG_TRNX + 3
 %endif
 OPG_ISP OPG_TRNX, '|'
 %if OPG_R
  OPG_TENSOR_ OPG_TRNX + 1
  %assign OPG_TRB OPG_TNID
  %assign OPG_TRNX OPG_TRNX + 2
 %endif
 OPG_TREF OPG_TRA, OPG_TRB
%endmacro

; ---- expressions: shunting-yard over tokens, the byte code in the order of
; a recursive descent (operands, then the operator; c ? a : b as c a b SEL)

%macro OPG_VPUSH 1                      ; a value's type (1: f32)
 %assign OPG_VSN OPG_VSN + 1
 %assign OPG_VS_%[OPG_VSN] %1
%endmacro

%macro OPG_VPOP 0                       ; -> OPG_VT
 %if OPG_VSN > 0
  %assign OPG_VT OPG_VS_%[OPG_VSN]
  %assign OPG_VSN OPG_VSN - 1
 %else
  %assign OPG_VT 0                      ; (after an error)
 %endif
%endmacro

%macro OPG_OPUSH 3                      ; an operator: kind (1 binary, 2 !, 3 '(', 4 function, 5 '?', 6 ':'), value, aux
 %assign OPG_OSN OPG_OSN + 1
 %assign OPG_OK_%[OPG_OSN] %1
 %assign OPG_OV_%[OPG_OSN] %2
 %assign OPG_OA_%[OPG_OSN] %3
%endmacro

%macro OPG_PREC 1                       ; a binary operator's precedence -> OPG_PR (0: not one)
 %assign OPG_PX %1
 %assign OPG_PR 0
 %if OPG_PX == '||'
  %assign OPG_PR 1
 %elif OPG_PX == '&&'
  %assign OPG_PR 2
 %elif OPG_PX == '==' || OPG_PX == '!='
  %assign OPG_PR 3
 %elif OPG_PX == '<' || OPG_PX == '<=' || OPG_PX == '>' || OPG_PX == '>='
  %assign OPG_PR 4
 %elif OPG_PX == '<<' || OPG_PX == '>>'
  %assign OPG_PR 5
 %elif OPG_PX == '+' || OPG_PX == '-'
  %assign OPG_PR 6
 %elif OPG_PX == '*' || OPG_PX == '/' || OPG_PX == 37
  %assign OPG_PR 7
 %endif
%endmacro

%macro OPG_XBIN 1                       ; emit binary operator %1 on the top two values
 %assign OPG_BOP %1
 OPG_VPOP
 %assign OPG_BR OPG_VT
 OPG_VPOP
 %assign OPG_BL OPG_VT
 %assign OPG_BC 0
 %assign OPG_BRES 0
 %if OPG_BL || OPG_BR
  %if OPG_BOP == '+'
   %assign OPG_BC 0x30
   %assign OPG_BRES 1
  %elif OPG_BOP == '-'
   %assign OPG_BC 0x31
   %assign OPG_BRES 1
  %elif OPG_BOP == '*'
   %assign OPG_BC 0x32
   %assign OPG_BRES 1
  %elif OPG_BOP == '/'
   %assign OPG_BC 0x33
   %assign OPG_BRES 1
  %elif OPG_BOP == '<'
   %assign OPG_BC 0x37
  %elif OPG_BOP == '>'
   %assign OPG_BC 0x38
  %else
   OPG_ERR 'operator on floats'
  %endif
 %else
  %if OPG_BOP == '+'
   %assign OPG_BC 0x10
  %elif OPG_BOP == '-'
   %assign OPG_BC 0x11
  %elif OPG_BOP == '*'
   %assign OPG_BC 0x12
  %elif OPG_BOP == '/'
   %assign OPG_BC 0x13
  %elif OPG_BOP == 37
   %assign OPG_BC 0x14
  %elif OPG_BOP == '=='
   %assign OPG_BC 0x15
  %elif OPG_BOP == '!='
   %assign OPG_BC 0x16
  %elif OPG_BOP == '<'
   %assign OPG_BC 0x17
  %elif OPG_BOP == '<='
   %assign OPG_BC 0x18
  %elif OPG_BOP == '>'
   %assign OPG_BC 0x19
  %elif OPG_BOP == '>='
   %assign OPG_BC 0x1a
  %elif OPG_BOP == '&&'
   %assign OPG_BC 0x1b
  %elif OPG_BOP == '||'
   %assign OPG_BC 0x1c
  %elif OPG_BOP == '<<'
   %assign OPG_BC 0x21
  %elif OPG_BOP == '>>'
   %assign OPG_BC 0x22
  %endif
 %endif
 OPG_EB OPG_BC
 OPG_VPUSH OPG_BRES
%endmacro

%macro OPG_XSEL 0                       ; c a b -> SEL
 OPG_VPOP
 %assign OPG_SB OPG_VT
 OPG_VPOP
 %assign OPG_SA OPG_VT
 OPG_VPOP
 OPG_EB 0x1e
 OPG_VPUSH OPG_SA || OPG_SB
%endmacro

%macro OPG_XRED 2                       ; pop binary operators of precedence >= %1 and !; with %2, finished ternaries too
 %assign OPG_RP %1
 %assign OPG_XGO 1
 %rep OPG_OSN + 1
  %if OPG_OSN == 0
   %assign OPG_XGO 0
  %else
   %assign OPG_OKT OPG_OK_%[OPG_OSN]
   %assign OPG_OVT OPG_OV_%[OPG_OSN]
   %assign OPG_PR 0
   %if OPG_OKT == 1
    OPG_PREC OPG_OVT
   %endif
  %endif
  %if !OPG_XGO
  %elif OPG_OKT == 1 && OPG_PR >= OPG_RP
   %assign OPG_OSN OPG_OSN - 1
   OPG_XBIN OPG_OVT
  %elif OPG_OKT == 2
   %assign OPG_OSN OPG_OSN - 1
   OPG_VPOP
   OPG_EB 0x1d
   OPG_VPUSH 0
  %elif OPG_OKT == 6 && %2
   %assign OPG_OSN OPG_OSN - 1
   OPG_XSEL
  %else
   %assign OPG_XGO 0
  %endif
  %if !OPG_XGO
   %exitrep
  %endif
 %endrep
%endmacro

%macro OPG_XKEY 1                       ; token %1 is meta's key: OPG_SV
 %assign OPG_RX %1
 %if OPG_RX >= OPG_END_
  OPG_ERR 'a key expected'
  %define OPG_SV 'none'
 %elif OPG_TT_%[OPG_RX] != 3 && OPG_TT_%[OPG_RX] != 4
  OPG_ERR 'a key expected'
  %define OPG_SV 'none'
 %else
  %xdefine OPG_SV OPG_TV_%[OPG_RX]
 %endif
%endmacro

%macro OPG_XWORD 0                      ; a name where an operand goes
 %deftok OPG_W OPG_V
 %assign OPG_XO 0
 %ifidn OPG_W, L
  %if !OPG_XL
   OPG_ERR 'L outside a layer loop'
  %endif
  OPG_EB 6
  OPG_VPUSH 0
 %elifidn OPG_W, B
  OPG_EB 10
  OPG_VPUSH 0
 %elifidn OPG_W, WTS
  OPG_EB 11
  OPG_VPUSH 0
 %elifidn OPG_W, MAXSEQ
  OPG_EB 12
  OPG_VPUSH 0
 %elifidn OPG_W, CHUNK
  OPG_EB 14
  OPG_VPUSH 0
 %elifidn OPG_W, meta
  OPG_XMETA 0
 %elifidn OPG_W, metaf
  OPG_XMETA 1
 %elifidn OPG_W, meta_or
  OPG_XFUN 1
 %elifidn OPG_W, metaf_or
  OPG_XFUN 2
 %elifidn OPG_W, has
  OPG_XTENS 9
 %elifidn OPG_W, rows
  OPG_XTENS 7
 %elifidn OPG_W, cols
  OPG_XTENS 8
 %elifidn OPG_W, f32
  OPG_XFUN 3
 %elifidn OPG_W, u32
  OPG_XFUN 4
 %elifidn OPG_W, sqrt
  OPG_XFUN 5
 %elifidn OPG_W, min
  OPG_XFUN 6
 %elifidn OPG_W, max
  OPG_XFUN 7
 %elifdef OPG_N%[OPG_P]_sc_%[OPG_W]
  OPG_EB 5
  OPG_EI OPG_N%[OPG_P]_sc_%[OPG_W]
  OPG_VPUSH OPG_N%[OPG_P]_sf_%[OPG_W]
 %else
  OPG_ERR 'unknown name'
  OPG_VPUSH 0
 %endif
%endmacro

%macro OPG_XMETA 1                      ; meta(@key) (%1: metaf)
 OPG_NEEDP OPG_X + 1, '(', 'expected ('
 OPG_XKEY OPG_X + 2
 OPG_NEEDP OPG_X + 3, ')', 'expected )'
 %assign OPG_X OPG_X + 3
 OPG_INTERN
 OPG_EB 3
 OPG_EI OPG_SID
 OPG_VPUSH %1
%endmacro

%macro OPG_XTENS 1                      ; has / rows / cols (tensor)
 OPG_NEEDP OPG_X + 1, '(', 'expected ('
 OPG_TREFP OPG_X + 2
 OPG_NEEDP OPG_TRNX, ')', 'expected )'
 %assign OPG_X OPG_TRNX
 OPG_EB %1
 OPG_EI OPG_TRID
 OPG_VPUSH 0
%endmacro

%macro OPG_XFUN 1                       ; a function's frame: 1 meta_or 2 metaf_or (aux: the key's token) 3 f32 4 u32 5 sqrt 6 min 7 max (aux: arguments)
 OPG_NEEDP OPG_X + 1, '(', 'expected ('
 %if %1 <= 2
  OPG_XKEY OPG_X + 2
  OPG_NEEDP OPG_X + 3, ',', 'expected ,'
  OPG_OPUSH 4, %1, OPG_X + 2
  %assign OPG_X OPG_X + 3
 %else
  OPG_OPUSH 4, %1, 1
  %assign OPG_X OPG_X + 1
 %endif
 %assign OPG_XO 1
%endmacro

%macro OPG_XENDF 0                      ; ')' of the function frame on top
 %assign OPG_FID_ OPG_OV_%[OPG_OSN]
 %assign OPG_FAX OPG_OA_%[OPG_OSN]
 %assign OPG_OSN OPG_OSN - 1
 %if OPG_FID_ <= 2
  OPG_VPOP
  %xdefine OPG_SV OPG_TV_%[OPG_FAX]
  OPG_INTERN
  OPG_EB 4
  OPG_EI OPG_SID
  OPG_VPUSH OPG_FID_ == 2
 %elif OPG_FID_ == 3
  OPG_VPOP
  %if !OPG_VT
   OPG_EB 0x34
  %endif
  OPG_VPUSH 1
 %elif OPG_FID_ == 4
  OPG_VPOP
  %if OPG_VT
   OPG_EB 0x35
  %endif
  OPG_VPUSH 0
 %elif OPG_FID_ == 5
  OPG_VPOP
  %if !OPG_VT
   OPG_EB 0x34
  %endif
  OPG_EB 0x36
  OPG_VPUSH 1
 %else
  %if OPG_FAX != 2
   OPG_ERR 'min / max take two arguments'
  %endif
  OPG_VPOP
  %assign OPG_SB OPG_VT
  OPG_VPOP
  %if OPG_VT || OPG_SB
   OPG_ERR 'min / max on floats'
  %endif
  %if OPG_FID_ == 6
   OPG_EB 0x1f
  %else
   OPG_EB 0x20
  %endif
  OPG_VPUSH 0
 %endif
%endmacro

%macro OPG_XOPND 0                      ; token OPG_X where an operand goes
 %if OPG_Y == 1
  OPG_EB 1
  OPG_EI OPG_V
  OPG_VPUSH 0
  %assign OPG_XO 0
 %elif OPG_Y == 2
  OPG_EB 2
  OPG_EI OPG_V
  OPG_VPUSH 1
  %assign OPG_XO 0
 %elif OPG_Y == 3
  OPG_XWORD
 %elif OPG_Y == 6
  %if OPG_V == '('
   OPG_OPUSH 3, 0, 0
  %elif OPG_V == '!'
   OPG_OPUSH 2, 0, 0
  %elif OPG_V == '-'
   OPG_ERR 'no unary minus: write (0 - x)'
  %else
   OPG_ERR 'an operand expected'
  %endif
 %else
  OPG_ERR 'an operand expected'
 %endif
%endmacro

%macro OPG_XOPER 0                      ; token OPG_X where an operator goes
 %assign OPG_XO 1
 %if OPG_Y != 6
  OPG_ERR 'trailing tokens'
 %else
  %assign OPG_INOP OPG_V
  OPG_PREC OPG_INOP
  %if OPG_PR
   OPG_XRED OPG_PR, 0
   OPG_OPUSH 1, OPG_INOP, 0
  %elif OPG_INOP == '?'
   OPG_XRED 1, 0
   OPG_OPUSH 5, 0, 0
  %elif OPG_INOP == ':'
   OPG_XRED 1, 1
   %if OPG_OSN == 0
    OPG_ERR ': without ?'
   %elif OPG_OK_%[OPG_OSN] != 5
    OPG_ERR ': without ?'
   %else
    %assign OPG_OK_%[OPG_OSN] 6
   %endif
  %elif OPG_INOP == ','
   OPG_XRED 1, 1
   %assign OPG_R 0
   %if OPG_OSN
    %if OPG_OK_%[OPG_OSN] == 4 && OPG_OV_%[OPG_OSN] >= 6 && OPG_OA_%[OPG_OSN] == 1
     %assign OPG_OA_%[OPG_OSN] 2
     %assign OPG_R 1
    %endif
   %endif
   %if !OPG_R
    OPG_ERR 'unexpected ,'
   %endif
  %elif OPG_INOP == ')'
   OPG_XRED 1, 1
   %assign OPG_XO 0
   %if OPG_OSN == 0
    OPG_ERR 'unbalanced )'
   %elif OPG_OK_%[OPG_OSN] == 3
    %assign OPG_OSN OPG_OSN - 1
   %elif OPG_OK_%[OPG_OSN] == 4
    OPG_XENDF
   %else
    OPG_ERR 'expected :'
   %endif
  %else
   OPG_ERR 'trailing tokens'
  %endif
 %endif
%endmacro

; OPG_EXPR first, end, layer: tokens [first, end) -> a new expression
; OPG_EID (OPG_EF: it is f32); layer: L allowed
%macro OPG_EXPR 3
 %assign OPG_X %1
 %assign OPG_XE %2
 %assign OPG_XL %3
 %assign OPG_XSAVE OPG_END_
 %assign OPG_END_ OPG_XE
 %assign OPG_CBN 0
 %assign OPG_VSN 0
 %assign OPG_OSN 0
 %assign OPG_XO 1
 %if OPG_X >= OPG_XE
  OPG_ERR 'an expression expected'
 %endif
 %rep OPG_XE - OPG_X                    ; (each pass takes a token or more)
  %if OPG_X < OPG_XE
  %assign OPG_Y OPG_TT_%[OPG_X]
  %xdefine OPG_V OPG_TV_%[OPG_X]
  %if OPG_XO
   OPG_XOPND
  %else
   OPG_XOPER
  %endif
  %assign OPG_X OPG_X + 1
  %endif
 %endrep
 %if OPG_XO
  OPG_ERR 'unexpected end of expression'
 %endif
 OPG_XRED 1, 1
 %if OPG_OSN
  OPG_ERR 'unbalanced expression'
 %endif
 %if OPG_VSN != 1
  OPG_ERR 'bad expression'
  %assign OPG_VS_1 0
 %endif
 %assign OPG_EF OPG_VS_1
 OPG_EB 0
 %xdefine OPG_EX_%[OPG_EXC] OPG_CB
 %assign OPG_EXL_%[OPG_EXC] OPG_CBN
 %assign OPG_EID OPG_EXC
 %assign OPG_EXC OPG_EXC + 1
 %assign OPG_END_ OPG_XSAVE
%endmacro

; ---- statements

%macro OPG_KVP 1                        ; tokens from %1 on as key=value pairs: OPG_KVN, OPG_KVK_i (key), OPG_KVA_i / OPG_KVB_i (the value's tokens)
 %assign OPG_KVN 0
 %assign OPG_Q %1
 %rep OPG_TN                            ; (each pass takes two tokens or more)
  %if OPG_Q <= OPG_TN
  OPG_WORD OPG_Q
  OPG_NEEDP OPG_Q + 1, '=', 'expected key=value'
  %assign OPG_KVN OPG_KVN + 1
  %xdefine OPG_KVK_%[OPG_KVN] OPG_TV_%[OPG_Q]
  %assign OPG_Q OPG_Q + 2
  %assign OPG_KVA_%[OPG_KVN] OPG_Q
  %assign OPG_DEP 0
  %rep OPG_TN
   %assign OPG_R 0
   %if OPG_Q > OPG_TN
    %assign OPG_R 1
   %elif OPG_TT_%[OPG_Q] == 6
    %if OPG_TV_%[OPG_Q] == '('
     %assign OPG_DEP OPG_DEP + 1
    %elif OPG_TV_%[OPG_Q] == ')'
     %assign OPG_DEP OPG_DEP - 1
    %endif
   %elif OPG_TT_%[OPG_Q] == 3 && OPG_DEP == 0
    OPG_ISP OPG_Q + 1, '='              ; the next key
   %endif
   %if OPG_R
    %exitrep
   %else
    %assign OPG_Q OPG_Q + 1
   %endif
  %endrep
  %assign OPG_KVB_%[OPG_KVN] OPG_Q
  %if OPG_Q == OPG_KVA_%[OPG_KVN]
   OPG_ERR 'a value expected'
  %endif
  %endif
 %endrep
%endmacro

%macro OPG_KVEXPR 2                     ; compile the value of key %1 (layer: %2) -> OPG_EID
 %assign OPG_KVI 0
 %assign OPG_K 1
 %rep OPG_KVN
  %deftok OPG_RW OPG_KVK_%[OPG_K]
  %ifidn OPG_RW, %1
   %assign OPG_KVI OPG_K
  %endif
  %assign OPG_K OPG_K + 1
 %endrep
 %if OPG_KVI
  OPG_EXPR OPG_KVA_%[OPG_KVI], OPG_KVB_%[OPG_KVI], %2
 %else
  OPG_ERR 'a key is missing'
  %assign OPG_EID 0
 %endif
%endmacro

%macro OPG_OUTSIDE 0
 %if !OPG_INFAM
  OPG_ERR 'outside family ... endfamily'
 %elif OPG_CG
  OPG_ERR 'not an op'
 %endif
%endmacro

%macro OPG_INSIDE 0                     ; OPG_R = in a graph (else an error)
 %assign OPG_R OPG_INFAM && OPG_CG
 %if !OPG_R
  OPG_ERR 'outside a graph'
 %endif
%endmacro

%macro OPG_LAST 1                       ; nothing after token %1
 %if (%1) <= OPG_TN
  OPG_ERR 'trailing tokens'
 %endif
%endmacro

%macro OPG_FAMILY 0
 %assign OPG_P OPG_P + 1
 %assign OPG_INFAM 1
 %assign OPG_SN 0
 %assign OPG_EXC 0
 %assign OPG_SCN 0
 %assign OPG_TEC 0
 %assign OPG_TRC 0
 %assign OPG_ACC 0
 %assign OPG_STC 0
 %assign OPG_ROC 0
 %assign OPG_ARC 0
 %assign OPG_TOKZ 0
 %assign OPG_LAY 0
 %assign OPG_FLAGS 0
 %assign OPG_SHORT -1
 %assign OPG_SCRATCH 0xffffffff
 %assign OPG_CTX 0
 %assign OPG_CG 0
 %assign OPG_BSN 0
 %assign OPG_GD1 0
 %assign OPG_GD2 0
 %assign OPG_GN1 0
 %assign OPG_GN2 0
 %assign OPG_GL1 0
 %assign OPG_GL2 0
 OPG_WORD 1
 %xdefine OPG_FAMN OPG_TV_1
 %assign OPG_FAMID 0
 %if OPG_TT_2 == 1
  %assign OPG_FAMID OPG_TV_2
 %else
  OPG_ERR 'family NAME ID'
 %endif
 OPG_LAST 3
%endmacro

%macro OPG_ARCH 0
 OPG_OUTSIDE
 %assign OPG_K 1
 %rep OPG_TN
  %if OPG_TT_%[OPG_K] == 3 || OPG_TT_%[OPG_K] == 5
   %xdefine OPG_AR_%[OPG_ARC] OPG_TV_%[OPG_K]
   %assign OPG_ARC OPG_ARC + 1
  %else
   OPG_ERR 'arch NAME...'
  %endif
  %assign OPG_K OPG_K + 1
 %endrep
%endmacro

%macro OPG_CHOICE 3                     ; OPG_R = 1 + the index of token 1 among the words %1 %2, else an error %3
 %assign OPG_R 0
 OPG_ISKW 1, %1
 %if OPG_R
  %assign OPG_R 1
 %else
  OPG_ISKW 1, %2
  %if OPG_R
   %assign OPG_R 2
  %else
   OPG_ERR %3
  %endif
 %endif
 OPG_LAST 2
%endmacro

%macro OPG_SCALAR 1                     ; u32 / f32 (%1: f32)
 OPG_OUTSIDE
 OPG_WORD 1
 %xdefine OPG_SCW OPG_W
 OPG_NEEDP 2, '=', 'expected ='
 OPG_EXPR 3, OPG_TN + 1, 0
 %if OPG_EF != %1
  OPG_ERR 'the expression is of the other type (u32 / f32)'
 %endif
 %assign OPG_N%[OPG_P]_sc_%[OPG_SCW] OPG_SCN
 %assign OPG_N%[OPG_P]_sf_%[OPG_SCW] %1
 %assign OPG_SCE_%[OPG_SCN] OPG_EID
 %assign OPG_SCF_%[OPG_SCN] %1
 %assign OPG_SCN OPG_SCN + 1
%endmacro

%macro OPG_TENSOR 1                     ; tensor / ltensor (%1: per layer)
 OPG_OUTSIDE
 OPG_WORD 1
 %assign OPG_N%[OPG_P]_tn_%[OPG_W] OPG_TEC
 %if OPG_TT_2 != 5
  OPG_ERR 'expected "gguf name"'
  %define OPG_SV 'none'
 %else
  %xdefine OPG_SV OPG_TV_2
 %endif
 OPG_INTERN
 %assign OPG_TEN_%[OPG_TEC] OPG_SID
 %assign OPG_TEL_%[OPG_TEC] %1
 %assign OPG_TEO_%[OPG_TEC] 0
 %assign OPG_TEM_%[OPG_TEC] 0
 %assign OPG_K 3
 OPG_ISKW OPG_K, optional
 %if OPG_R
  %assign OPG_TEO_%[OPG_TEC] 1
  %assign OPG_K OPG_K + 1
 %endif
 OPG_ISKW OPG_K, types
 %if OPG_R
  %assign OPG_K OPG_K + 1
  %if OPG_K > OPG_TN
   OPG_ERR 'types T...'
  %endif
  %rep OPG_TN
   %if OPG_K <= OPG_TN
    OPG_WORD OPG_K
    %ifdef OPG_GT_%[OPG_W]
     %assign OPG_TEM_%[OPG_TEC] OPG_TEM_%[OPG_TEC] | (1 << OPG_GT_%[OPG_W])
    %else
     OPG_ERR 'unknown type'
    %endif
    %assign OPG_K OPG_K + 1
   %endif
  %endrep
 %endif
 OPG_LAST OPG_K
 %assign OPG_TEC OPG_TEC + 1
%endmacro

%macro OPG_ACT 0
 OPG_OUTSIDE
 OPG_WORD 1
 %xdefine OPG_ACW OPG_W
 %assign OPG_ACR_%[OPG_ACC] 0
 %assign OPG_K OPG_TN + 1
 %if OPG_TN >= 3
  OPG_ISKW OPG_TN, rows
  %if OPG_R
   %assign OPG_ACR_%[OPG_ACC] 1
   %assign OPG_K OPG_TN
  %endif
 %endif
 OPG_EXPR 2, OPG_K, 0
 %assign OPG_N%[OPG_P]_ac_%[OPG_ACW] OPG_ACC
 %assign OPG_ACE_%[OPG_ACC] OPG_EID
 %assign OPG_ACB_%[OPG_ACC] 0xffffffff
 %assign OPG_ACC OPG_ACC + 1
%endmacro

%macro OPG_ACTID 1                      ; the activation named by token %1 -> OPG_ACID
 OPG_WORD %1
 %ifdef OPG_N%[OPG_P]_ac_%[OPG_W]
  %assign OPG_ACID OPG_N%[OPG_P]_ac_%[OPG_W]
 %else
  OPG_ERR 'unknown activation'
  %assign OPG_ACID 0
 %endif
%endmacro

%macro OPG_VIEW 0
 OPG_OUTSIDE
 OPG_WORD 1
 %xdefine OPG_ACW OPG_W
 OPG_NEEDP 2, '=', 'expected ='
 OPG_ACTID 3
 OPG_NEEDP 4, '+', 'expected +'
 OPG_EXPR 5, OPG_TN + 1, 0
 %assign OPG_N%[OPG_P]_ac_%[OPG_ACW] OPG_ACC
 %assign OPG_ACE_%[OPG_ACC] OPG_EID
 %assign OPG_ACR_%[OPG_ACC] 2
 %assign OPG_ACB_%[OPG_ACC] OPG_ACID
 %assign OPG_ACC OPG_ACC + 1
%endmacro

%macro OPG_STATE 0
 OPG_OUTSIDE
 OPG_WORD 1
 %xdefine OPG_STW_ OPG_W
 %assign OPG_STZ_%[OPG_STC] 0
 %assign OPG_K OPG_TN + 1               ; the end of the size (or when) expression
 %if OPG_TN >= 3
  OPG_ISKW OPG_TN, zero
  %if OPG_R
   %assign OPG_STZ_%[OPG_STC] 1
   %assign OPG_K OPG_TN
  %endif
 %endif
 %assign OPG_WH 0
 %assign OPG_Q 3
 %rep OPG_TN
  %if OPG_Q < OPG_K && !OPG_WH
   OPG_ISKW OPG_Q, when
   %if OPG_R
    %assign OPG_WH OPG_Q
   %endif
   %assign OPG_Q OPG_Q + 1
  %endif
 %endrep
 %if OPG_WH
  OPG_EXPR OPG_WH + 1, OPG_K, 1
  %assign OPG_STW_%[OPG_STC] OPG_EID
  OPG_EXPR 2, OPG_WH, 0
 %else
  %assign OPG_STW_%[OPG_STC] 0xffffffff
  OPG_EXPR 2, OPG_K, 0
 %endif
 %assign OPG_N%[OPG_P]_st_%[OPG_STW_] OPG_STC
 %assign OPG_STE_%[OPG_STC] OPG_EID
 %assign OPG_STC OPG_STC + 1
%endmacro

%macro OPG_ROPE 0
 OPG_OUTSIDE
 OPG_WORD 1
 %assign OPG_N%[OPG_P]_ro_%[OPG_W] OPG_ROC
 %assign OPG_ROK_%[OPG_ROC] 0
 OPG_ISKW 2, static
 %if OPG_R
  %assign OPG_ROK_%[OPG_ROC] 1
 %endif
 OPG_ISKW 2, angles
 %if OPG_R
  %assign OPG_ROK_%[OPG_ROC] 2
 %endif
 %if OPG_ROK_%[OPG_ROC] == 0
  OPG_ERR 'rope NAME static|angles'
 %endif
 OPG_KVP 3
 OPG_KVEXPR theta, 0
 %assign OPG_ROT_%[OPG_ROC] OPG_EID
 OPG_KVEXPR dims, 0
 %assign OPG_ROD_%[OPG_ROC] OPG_EID
 %assign OPG_ROC OPG_ROC + 1
%endmacro

%macro OPG_CONTEXT 0
 OPG_OUTSIDE
 OPG_KVP 1
 OPG_KVEXPR cap, 0
 %assign OPG_CTX0 OPG_EID
 OPG_KVEXPR per_pos, 0
 %assign OPG_CTX1 OPG_EID
 OPG_KVEXPR reserve, 0
 %assign OPG_CTX2 OPG_EID
 %assign OPG_CTX 1
%endmacro

; ---- graphs: chunks OPG_G<g>_<n> (byte lists) of graph g (1 forward,
; 2 head), OPG_GL<g> bytes; a block's header chunk is filled at its end

%macro OPG_CHUNK 0                      ; OPG_CB as the current graph's next chunk
 %xdefine OPG_G%[OPG_CG]_%[OPG_GN%[OPG_CG]] OPG_CB
 %assign OPG_GN%[OPG_CG] OPG_GN%[OPG_CG] + 1
 %assign OPG_GL%[OPG_CG] OPG_GL%[OPG_CG] + OPG_CBN
%endmacro

%macro OPG_BLOCK 3                      ; open a block: kind (1 for, 2 if), expression, header bytes
 %assign OPG_BSN OPG_BSN + 1
 %assign OPG_BK_%[OPG_BSN] %1
 %assign OPG_BE_%[OPG_BSN] %2
 %assign OPG_BH_%[OPG_BSN] OPG_GN%[OPG_CG]
 %assign OPG_GN%[OPG_CG] OPG_GN%[OPG_CG] + 1
 %assign OPG_GL%[OPG_CG] OPG_GL%[OPG_CG] + %3
 %assign OPG_BB_%[OPG_BSN] OPG_GL%[OPG_CG]
 %assign OPG_BT_%[OPG_BSN] 0
%endmacro

%macro OPG_GRAPH 0
 OPG_OUTSIDE
 OPG_CHOICE forward, head, 'graph forward|head'
 %if OPG_GD%[OPG_R]
  OPG_ERR 'a second graph of that name'
 %endif
 %assign OPG_CG OPG_R
 %assign OPG_BSN 0
%endmacro

%macro OPG_FOR 0
 OPG_INSIDE
 %if OPG_R
 OPG_ISKW 1, L
 %assign OPG_K OPG_R
 OPG_ISKW 2, in
 %if !OPG_K || !OPG_R
  OPG_ERR 'for L in E'
 %endif
 OPG_EXPR 3, OPG_TN + 1, 0
 OPG_BLOCK 1, OPG_EID, 12
 %endif
%endmacro

%macro OPG_IF 0
 OPG_INSIDE
 %if OPG_R
  OPG_EXPR 1, OPG_TN + 1, 1
  OPG_BLOCK 2, OPG_EID, 16
 %endif
%endmacro

%macro OPG_ELSE 0
 OPG_INSIDE
 %if !OPG_R
 %elif OPG_BSN == 0
  OPG_ERR 'else without if'
 %elif OPG_BK_%[OPG_BSN] != 2
  OPG_ERR 'else without if'
 %else
  %assign OPG_BK_%[OPG_BSN] 3
  %assign OPG_BT_%[OPG_BSN] OPG_GL%[OPG_CG] - OPG_BB_%[OPG_BSN]
  %assign OPG_BB_%[OPG_BSN] OPG_GL%[OPG_CG]
 %endif
%endmacro

%macro OPG_END 0
 %if !OPG_INFAM || !OPG_CG
  OPG_ERR 'end outside a graph'
 %elif OPG_BSN == 0
  %assign OPG_GD%[OPG_CG] 1
  %assign OPG_CG 0
 %else
  %assign OPG_CBN 0
  %assign OPG_BLEN OPG_GL%[OPG_CG] - OPG_BB_%[OPG_BSN]
  %if OPG_BK_%[OPG_BSN] == 1
   OPG_EI 2
   OPG_EI OPG_BE_%[OPG_BSN]
   OPG_EI OPG_BLEN
  %else
   OPG_EI 3
   OPG_EI OPG_BE_%[OPG_BSN]
   %if OPG_BK_%[OPG_BSN] == 2
    OPG_EI OPG_BLEN
    OPG_EI 0
   %else
    OPG_EI OPG_BT_%[OPG_BSN]
    OPG_EI OPG_BLEN
   %endif
  %endif
  %xdefine OPG_G%[OPG_CG]_%[OPG_BH_%[OPG_BSN]] OPG_CB
  %assign OPG_BSN OPG_BSN - 1
 %endif
%endmacro

%macro OPG_OP 2                         ; an op call: its name (the keys), its id
 OPG_INSIDE
 %if OPG_R
  OPG_OP_ %1, %2
 %endif
%endmacro

%macro OPG_OP_ 2
 OPG_KVP 1
 %assign OPG_FN 0
 %assign OPG_KV 1
 %rep OPG_KVN
  %deftok OPG_FK OPG_KVK_%[OPG_KV]
  %ifdef OPG_KO_%1_%[OPG_FK]
   %assign OPG_FOFF OPG_KO_%1_%[OPG_FK]
   %assign OPG_FKIND OPG_KK_%1_%[OPG_FK]
  %elifdef OPG_KO__%[OPG_FK]
   %assign OPG_FOFF OPG_KO__%[OPG_FK]
   %assign OPG_FKIND OPG_KK__%[OPG_FK]
  %else
   OPG_ERR 'the op has no such field'
   %assign OPG_FOFF 0
   %assign OPG_FKIND 1
  %endif
  %assign OPG_FA OPG_KVA_%[OPG_KV]
  %assign OPG_FB OPG_KVB_%[OPG_KV]
  %if OPG_FKIND >= 3 && OPG_FKIND <= 6
   %assign OPG_XSAVE2 OPG_END_
   %assign OPG_END_ OPG_FB
   OPG_TREFP OPG_FA
   %assign OPG_END_ OPG_XSAVE2
   OPG_LAST2 OPG_TRNX
   %assign OPG_FVAL OPG_TRID
  %elif OPG_FKIND == 7
   OPG_ACTID OPG_FA
   OPG_LAST2 OPG_FA + 1
   %assign OPG_FVAL OPG_ACID
  %elif OPG_FKIND == 8
   OPG_WORD OPG_FA
   %ifdef OPG_N%[OPG_P]_st_%[OPG_W]
    %assign OPG_FVAL OPG_N%[OPG_P]_st_%[OPG_W]
   %else
    OPG_ERR 'unknown state'
    %assign OPG_FVAL 0
   %endif
  %elif OPG_FKIND == 9
   OPG_WORD OPG_FA
   OPG_LAST2 OPG_FA + 1
   %ifdef OPG_N%[OPG_P]_ro_%[OPG_W]
    %assign OPG_FVAL OPG_N%[OPG_P]_ro_%[OPG_W]
   %else
    OPG_ERR 'unknown rope table'
    %assign OPG_FVAL 0
   %endif
   %ifidn OPG_FK, sin
    %assign OPG_FVAL OPG_FVAL | 0x80000000
   %endif
  %else
   OPG_EXPR OPG_FA, OPG_FB, 1
   %if OPG_EF != OPG_FKIND - 1
    OPG_ERR 'the value is of the other type (u32 / f32)'
   %endif
   %assign OPG_FVAL OPG_EID
  %endif
  %assign OPG_FN OPG_FN + 1
  %assign OPG_FO_%[OPG_FN] OPG_FOFF
  %assign OPG_FT_%[OPG_FN] OPG_FKIND
  %assign OPG_FV_%[OPG_FN] OPG_FVAL
  %assign OPG_KV OPG_KV + 1
 %endrep
 %assign OPG_CBN 0
 OPG_EB 1
 OPG_EB %2
 OPG_EB OPG_FN
 OPG_EB OPG_FN >> 8
 OPG_OPFIELDS 3
 OPG_OPFIELDS 4
 OPG_OPFIELDS 5
 OPG_OPFIELDS 0
 OPG_CHUNK
%endmacro

%macro OPG_LAST2 1                      ; nothing after token %1 in the value (before OPG_FB)
 %if (%1) < OPG_FB
  OPG_ERR 'trailing tokens in a value'
 %endif
%endmacro

%macro OPG_OPFIELDS 1                   ; the fields of kind %1 (0: every kind but the weights'), in order
 %assign OPG_K 1
 %rep OPG_FN
  %if OPG_FT_%[OPG_K] == %1 || (%1 == 0 && (OPG_FT_%[OPG_K] < 3 || OPG_FT_%[OPG_K] > 5))
   OPG_EB OPG_FO_%[OPG_K]
   OPG_EB OPG_FO_%[OPG_K] >> 8
   OPG_EB OPG_FT_%[OPG_K]
   OPG_EB 0
   OPG_EI OPG_FV_%[OPG_K]
  %endif
  %assign OPG_K OPG_K + 1
 %endrep
%endmacro

; ---- endfamily: the layout, then the bytes

%macro OPG_SEC 2                        ; a section of %2 bytes, 8-aligned -> its offset in OPG_O%1
 %assign OPG_O (OPG_O + 7) & ~7
 %assign OPG_O%1 OPG_O
 %assign OPG_O OPG_O + (%2)
%endmacro

%macro OPG_PADTO 1                      ; zeros up to offset %1
 %if (%1) > OPG_EMT
  times (%1) - OPG_EMT db 0
 %endif
 %assign OPG_EMT %1
%endmacro

%macro OPG_ENDFAMILY 0
 %if !OPG_INFAM
  OPG_ERR 'endfamily without family'
 %elif OPG_CG
  OPG_ERR 'a graph is not closed'
 %elif !OPG_GD1 || !OPG_GD2
  OPG_ERR 'graph forward and graph head are needed'
 %elif !OPG_CTX
  OPG_ERR 'no context statement'
 %endif
 %assign OPG_INFAM 0
 %if OPG_SHORT < 0                      ; the short name: the family's, if not given
  %xdefine OPG_SV OPG_FAMN
  OPG_INTERN
  %assign OPG_SHORT OPG_SID
 %endif
 %assign OPG_K 0                        ; architectures: strings too
 %rep OPG_ARC
  %xdefine OPG_SV OPG_AR_%[OPG_K]
  OPG_INTERN
  %assign OPG_ARS_%[OPG_K] OPG_SID
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_SDN 0                      ; string offsets
 %assign OPG_K 0
 %rep OPG_SN
  %assign OPG_SO_%[OPG_K] OPG_SDN
  %assign OPG_SDN OPG_SDN + OPG_SL_%[OPG_K] + 1
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_XDN 0                      ; expression offsets
 %assign OPG_K 0
 %rep OPG_EXC
  %assign OPG_XO_%[OPG_K] OPG_XDN
  %assign OPG_XDN OPG_XDN + OPG_EXL_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_O 160
 OPG_SEC STAB, 4 * OPG_SN
 OPG_SEC SDAT, OPG_SDN
 OPG_SEC XTAB, 4 * OPG_EXC
 OPG_SEC XDAT, OPG_XDN
 OPG_SEC SC, 8 * OPG_SCN
 OPG_SEC TE, 12 * OPG_TEC
 OPG_SEC TR, 8 * OPG_TRC
 OPG_SEC AC, 12 * OPG_ACC
 OPG_SEC ST, 12 * OPG_STC
 OPG_SEC RO, 12 * OPG_ROC
 OPG_SEC AR, 4 * OPG_ARC
 OPG_SEC TM, 4 * OPG_TEC
 OPG_SEC GF, OPG_GL1
 OPG_SEC GH, OPG_GL2
 OPG_SEC END, 0

 db 'TIEOPG1', 0
 dd 1, OPG_FAMID, OPG_TOKZ, OPG_LAY
 dd OPG_SN, OPG_OSTAB, OPG_OSDAT, OPG_EXC, OPG_OXTAB, OPG_OXDAT
 dd OPG_SCN, OPG_OSC, OPG_TEC, OPG_OTE, OPG_TRC, OPG_OTR
 dd OPG_ACC, OPG_OAC, OPG_STC, OPG_OST, OPG_ROC, OPG_ORO, OPG_ARC, OPG_OAR
 dd OPG_OGF, OPG_GL1, OPG_OGH, OPG_GL2
 dd OPG_CTX0, OPG_CTX1, OPG_CTX2, OPG_FLAGS, OPG_SHORT, OPG_SCRATCH, OPG_OTM
 %assign OPG_EMT 148

 OPG_PADTO OPG_OSTAB
 %assign OPG_K 0
 %rep OPG_SN
  dd OPG_SO_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + 4 * OPG_SN
 OPG_PADTO OPG_OSDAT
 %assign OPG_K 0
 %rep OPG_SN
  db OPG_S_%[OPG_K], 0
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + OPG_SDN
 OPG_PADTO OPG_OXTAB
 %assign OPG_K 0
 %rep OPG_EXC
  dd OPG_XO_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + 4 * OPG_EXC
 OPG_PADTO OPG_OXDAT
 %assign OPG_K 0
 %rep OPG_EXC
  db OPG_EX_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + OPG_XDN
 OPG_PADTO OPG_OSC
 OPG_ROWS OPG_SCN, OPG_SCE, OPG_SCF
 OPG_PADTO OPG_OTE
 OPG_ROWS OPG_TEC, OPG_TEN, OPG_TEL, OPG_TEO
 OPG_PADTO OPG_OTR
 OPG_ROWS OPG_TRC, OPG_TRT, OPG_TRF
 OPG_PADTO OPG_OAC
 OPG_ROWS OPG_ACC, OPG_ACE, OPG_ACR, OPG_ACB
 OPG_PADTO OPG_OST
 OPG_ROWS OPG_STC, OPG_STE, OPG_STW, OPG_STZ
 OPG_PADTO OPG_ORO
 OPG_ROWS OPG_ROC, OPG_ROK, OPG_ROT, OPG_ROD
 OPG_PADTO OPG_OAR
 OPG_ROWS OPG_ARC, OPG_ARS
 OPG_PADTO OPG_OTM
 OPG_ROWS OPG_TEC, OPG_TEM
 OPG_PADTO OPG_OGF
 OPG_CODE 1
 OPG_PADTO OPG_OGH
 OPG_CODE 2
 OPG_PADTO OPG_OEND
%endmacro

%macro OPG_ROWS 2-4                     ; count, then the dword arrays of a row
 %assign OPG_K 0
 %rep %1
  %if %0 == 2
   dd %{2}_%[OPG_K]
  %elif %0 == 3
   dd %{2}_%[OPG_K], %{3}_%[OPG_K]
  %else
   dd %{2}_%[OPG_K], %{3}_%[OPG_K], %{4}_%[OPG_K]
  %endif
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + 4 * (%0 - 1) * (%1)
%endmacro

%macro OPG_CODE 1                       ; graph %1's chunks
 %assign OPG_K 0
 %rep OPG_GN%1
  db OPG_G%1_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + OPG_GL%1
%endmacro

%macro endfamily 0
 %define OPG_LS 'endfamily'
 OPG_ENDFAMILY
 %undef OPG_INC_STMTS
 %unmacro family 1+
 %unmacro arch 1+
 %unmacro tokenizer 1+
 %unmacro weights 1+
 %unmacro flags 1+
 %unmacro shortname 1+
 %unmacro scratch 1+
 %unmacro context 1+
 %unmacro u32 1+
 %unmacro f32 1+
 %unmacro tensor 1+
 %unmacro ltensor 1+
 %unmacro act 1+
 %unmacro view 1+
 %unmacro state 1+
 %unmacro rope 1+
 %unmacro graph 1+
 %unmacro for 1+
 %unmacro if 1+
 %unmacro else 0
 %unmacro end 0
 %unmacro embed 1+
 %unmacro norm 1+
 %unmacro matmul 1+
 %unmacro rope_kv 1+
 %unmacro attention 1+
 %unmacro swiglu 1+
 %unmacro argmax 1+
 %unmacro last_row 1+
 %unmacro conv_l2 1+
 %unmacro delta 1+
 %unmacro gated_norm 1+
 %unmacro ffn_glu 1+
%endmacro

%endif ; OPG_INC_ENGINE

; ---- the statements (defined again by each include; endfamily removes them)
%ifndef OPG_INC_STMTS
%define OPG_INC_STMTS
%macro family 1+
 OPG_STMT %1
 OPG_FAMILY
%endmacro
%macro arch 1+
 OPG_STMT %1
 OPG_ARCH
%endmacro
%macro tokenizer 1+
 OPG_STMT %1
 OPG_OUTSIDE
 OPG_CHOICE dense, qwen35, 'tokenizer dense|qwen35'
 %assign OPG_TOKZ OPG_R
%endmacro
%macro weights 1+
 OPG_STMT %1
 OPG_OUTSIDE
 OPG_CHOICE pack, gguf, 'weights pack|gguf'
 %assign OPG_LAY OPG_R - 1
%endmacro
%macro flags 1+
 OPG_STMT %1
 OPG_OUTSIDE
 %if OPG_TT_1 == 1
  %assign OPG_FLAGS OPG_TV_1
 %else
  OPG_ERR 'flags N'
 %endif
 OPG_LAST 2
%endmacro
%macro shortname 1+
 OPG_STMT %1
 OPG_OUTSIDE
 %if OPG_TT_1 == 5
  %xdefine OPG_SV OPG_TV_1
 %else
  OPG_ERR 'shortname "Name"'
  %define OPG_SV 'none'
 %endif
 OPG_LAST 2
 OPG_INTERN
 %assign OPG_SHORT OPG_SID
%endmacro
%macro scratch 1+
 OPG_STMT %1
 OPG_OUTSIDE
 OPG_EXPR 1, OPG_TN + 1, 0
 %assign OPG_SCRATCH OPG_EID
%endmacro
%macro context 1+
 OPG_STMT %1
 OPG_CONTEXT
%endmacro
%macro u32 1+
 OPG_STMT %1
 OPG_SCALAR 0
%endmacro
%macro f32 1+
 OPG_STMT %1
 OPG_SCALAR 1
%endmacro
%macro tensor 1+
 OPG_STMT %1
 OPG_TENSOR 0
%endmacro
%macro ltensor 1+
 OPG_STMT %1
 OPG_TENSOR 1
%endmacro
%macro act 1+
 OPG_STMT %1
 OPG_ACT
%endmacro
%macro view 1+
 OPG_STMT %1
 OPG_VIEW
%endmacro
%macro state 1+
 OPG_STMT %1
 OPG_STATE
%endmacro
%macro rope 1+
 OPG_STMT %1
 OPG_ROPE
%endmacro
%macro graph 1+
 OPG_STMT %1
 OPG_GRAPH
%endmacro
%macro for 1+
 OPG_STMT %1
 OPG_FOR
%endmacro
%macro if 1+
 OPG_STMT %1
 OPG_IF
%endmacro
%macro else 0
 %define OPG_LS 'else'
 OPG_ELSE
%endmacro
%macro end 0
 %define OPG_LS 'end'
 OPG_END
%endmacro
%macro embed 1+
 OPG_STMT %1
 OPG_OP embed, 1
%endmacro
%macro norm 1+
 OPG_STMT %1
 OPG_OP norm, 2
%endmacro
%macro matmul 1+
 OPG_STMT %1
 OPG_OP matmul, 3
%endmacro
%macro rope_kv 1+
 OPG_STMT %1
 OPG_OP rope_kv, 4
%endmacro
%macro attention 1+
 OPG_STMT %1
 OPG_OP attention, 5
%endmacro
%macro swiglu 1+
 OPG_STMT %1
 OPG_OP swiglu, 6
%endmacro
%macro argmax 1+
 OPG_STMT %1
 OPG_OP argmax, 7
%endmacro
%macro last_row 1+
 OPG_STMT %1
 OPG_OP last_row, 8
%endmacro
%macro conv_l2 1+
 OPG_STMT %1
 OPG_OP conv_l2, 10
%endmacro
%macro delta 1+
 OPG_STMT %1
 OPG_OP delta, 11
%endmacro
%macro gated_norm 1+
 OPG_STMT %1
 OPG_OP gated_norm, 12
%endmacro
%macro ffn_glu 1+
 OPG_STMT %1
 OPG_OP ffn_glu, 13
%endmacro
%endif ; OPG_INC_STMTS
