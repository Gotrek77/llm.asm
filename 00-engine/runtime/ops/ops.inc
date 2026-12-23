; ============================================================================
; runtime/ops/ops.inc - the op interface (runtime/ops/README.md).
;
; Four parts meet here:
;
;   graph program   runtime/ops/families/<family>.asm: a model family as data
;                   (its tensors, activations, per-layer state and forward
;                   pass as op calls), written as program bytes by the
;                   macros of opg.inc. It knows tensor shapes and weight
;                   types, never kernels or GPUs.
;   op runtime      runtime/ops/prog.asm (runs a program: GGUF, tensors,
;                   activations, state, the llm_ops entry points) and
;                   graph.asm (records op calls into graphs: picks each
;                   op's row in the kernel pack, settles activation formats
;                   between producer and consumer, fuses the op pairs the
;                   pack has one kernel for).
;   kernel pack     kernels/<isa>/ops_pack.asm: one table per ISA, op x
;                   weight type x layout (x condition) -> kernel, registers,
;                   shared memory, block, its argument writer and launch
;                   shape; plus the device layout of each weight type.
;   encoder         runtime/ops/encoders/<hw>.asm (NVIDIA: qmd3.asm, QMD v3
;                   chains): launch descriptors, chains, submit and wait,
;                   through the host's GPU calls (bm_env).
;
; A model family is a program; a kernel is a pack row (no model code
; changes); new hardware is an encoder and a pack.
; ============================================================================
%ifndef OPS_INC
%define OPS_INC

; ---------------------------------------------------------------------------
; Weight types: GGML's type numbers (the GGUF file's), or WT_NONE.
; ---------------------------------------------------------------------------
%define WT_F32          0
%define WT_F16          1
%define WT_Q8_0         8
%define WT_Q4_K         12
%define WT_Q5_K         13
%define WT_Q6_K         14
%define WT_BF16         30
%define WT_NONE         0xffffffff
%define WT_ANY          0xfffffffe      ; pack rows only: any weight type

; weight layouts in device memory (OPA_WLAY, PE_LAYOUT, TR_LAY)
%define LAY_PACK        0               ; the pack's own converted layout (PL_*)
%define LAY_GGUF        1               ; the file's bytes, uploaded in place
%define LAY_Q8PLANAR    2               ; Q8_0 rows as K int8, then K/32 fp16 scales,
                                        ; made on the GPU from the file's (pack_derive)
%define LAY_ANY         0xffffffff

; ---------------------------------------------------------------------------
; Activation formats (bit flags). An activation is f32 unless a producer
; wrote another form for the consumer that asked for it.
; ---------------------------------------------------------------------------
%define FMT_F32         1       ; f32 rows
%define FMT_Q8_1        2       ; int8 + {f32 d, f32 sum/8} per 32 (one row)
%define FMT_F16P        4       ; FP16 in the HMMA B-fragment order (B rows)
%define FMT_Q8          8       ; int8 + f32 scale per 32 (B rows)
%define FMT_Q8S         16      ; FMT_Q8 plus per-32 sums (q8_1-style, B rows)
%define PF_SHARE_Q81    0x80000000      ; pack_forms: FMT_Q8_1 kept in FMT_Q8's storage
%define PF_ONE_ACTS     0x40000000      ; pack_forms: one buffer per activation (a
                                        ; decode step and a head use the first rows
                                        ; of the chunk's, as the qwen35 engine does)

; ---------------------------------------------------------------------------
; Ops: one id, one meaning, over the B token rows of the graph being
; recorded (B = 1: a decode step). Operand slots: A0 (IN), A1 (IN2), A2
; (OUT), A3..A7 activations; W0 (W), W1, W2 weights; AUX op parameters.
; README.md gives each op's semantics.
; ---------------------------------------------------------------------------
%define OP_EMBED        1       ; A2[B, K] = rows ids[b] of W0
%define OP_NORM         2       ; A2 = rmsnorm(A0) * NRA_W (K, NRA_EPS)
%define OP_MATMUL       3       ; A2[B, M] (+)= A0[B, K] W0[M, K]^T (ADD, LDY)
%define OP_ROPE_KV      4       ; q/k norm + RoPE, K/V stored (ATA_*)
%define OP_ATTENTION    5       ; causal GQA over the cache (ATA_*)
%define OP_SWIGLU       6       ; A2 = silu(A0) * A1 (M, LDY)
%define OP_ARGMAX       7       ; state.out_tok = argmax A0[M]
%define OP_LAST_ROW     8       ; A2[K] = A0[B-1, K]
%define OP_QUANT        9       ; runtime only: A0 f32 -> the form a consumer reads
%define OP_CONV_L2      10      ; causal conv4 + SiLU, q/k L2-normalized (CVA_*)
%define OP_DELTA        11      ; gated delta rule (DTA_*)
%define OP_GATED_NORM   12      ; A2 = rmsnorm_head(A0) * W0 * silu(A1)
%define OP_FFN_GLU      13      ; A2 = silu(A0 W0^T) * (A0 W1^T); A3: scratch [B, 2M]
%define OP_COUNT        14

; ---------------------------------------------------------------------------
; One op call (the program fills it; ops_record reads it).
; ---------------------------------------------------------------------------
%define OPA_OP          0       ; u32 OP_*
%define OPA_WT          4       ; u32 WT_* of W0
%define OPA_W           8       ; u64 device VA of W0
%define OPA_WSTRIDE     16      ; u32 W0 row stride in bytes (device layout)
%define OPA_M           20      ; u32
%define OPA_K           24      ; u32
%define OPA_ADD         28      ; u32 1: accumulate into OUT
%define OPA_IN          32      ; u32 A0 activation handle (ops_act)
%define OPA_IN2         36      ; u32 A1
%define OPA_OUT         40      ; u32 A2
%define OPA_LDY         44      ; u32 OUT row stride in elements (0: M)
%define OPA_AUX         48      ; u64 x 16, op-specific (14 at most; the last
                                ;   two are OPA_W0F, OPA_W1F)
%define OPA_IN_VA       176     ; runtime: A0's VA (filled by ops_record)
%define OPA_IN2_VA      184     ; A1's
%define OPA_OUT_VA      192     ; A2's
%define OPA_FMT         200     ; runtime: the format this record writes
%define OPA_WLAY        204     ; u32 LAY_* of W0
%define OPA_A3          208     ; u32 x 5: A3..A7 handles
%define OPA_A3_VA       232     ; u64 x 5: their VAs (runtime)
%define OPA_W1          272     ; u64 W1 VA
%define OPA_WT1         280     ; u32
%define OPA_M1          284     ; u32 W1 rows
%define OPA_W2          288     ; u64 W2 VA
%define OPA_WT2         296     ; u32
%define OPA_ROWS        300     ; u32 runtime: B of the graph being recorded
%define OPA_SIZE        304
%define OPA_NACT        8       ; activation slots: IN, IN2, OUT, A3..A7
%define OPA_W0F         (OPA_AUX + 112) ; u64 W0 as uploaded, when W0 is a copy in a
                                        ;   derived layout (pack_derive); else W0
%define OPA_W1F         (OPA_AUX + 120) ; u64 W1 likewise

%define NO_ACT          0xffffffff

; OP_ROPE_KV / OP_ATTENTION auxiliaries
%define ATA_QNORM       (OPA_AUX + 0)   ; q norm weights VA
%define ATA_KNORM       (OPA_AUX + 8)   ; k norm weights VA
%define ATA_KCACHE      (OPA_AUX + 16)  ; this layer's K cache VA
%define ATA_VCACHE      (OPA_AUX + 24)  ; this layer's V cache VA
%define ATA_COS         (OPA_AUX + 32)  ; RoPE tables [max_seq][rot/2] (or angles)
%define ATA_SIN         (OPA_AUX + 40)
%define ATA_NH          (OPA_AUX + 48)  ; u32 n_heads
%define ATA_NKV         (OPA_AUX + 52)  ; u32 n_kv_heads
%define ATA_HDIM        (OPA_AUX + 56)  ; u32 head_dim
%define ATA_KVSTRIDE    (OPA_AUX + 60)  ; u32 KV head stride in bytes
%define ATA_SCALE       (OPA_AUX + 64)  ; f32 1/sqrt(head_dim)
%define ATA_EPS         (OPA_AUX + 68)  ; f32 rms eps
%define ATA_FLAGS       (OPA_AUX + 72)  ; u32 ATF_*
%define ATA_ROT         (OPA_AUX + 76)  ; u32 rotary dims (0: head_dim)
%define ATA_BIAS        (OPA_AUX + 80)  ; q, k, v bias VAs (ATF_BIAS)
%define ATA_MAXSEQ      (OPA_AUX + 104) ; u32 cache positions
%define NRA_W           (OPA_AUX + 0)   ; OP_NORM: weights VA
%define NRA_EPS         (OPA_AUX + 8)   ; OP_NORM: f32 eps
%define NRA_FLAGS       (OPA_AUX + 12)  ; OP_NORM: NRF_*
%define NRF_LAST        1               ; only the last of the B rows

%define ATF_QKNORM      1
%define ATF_F16KV       2
%define ATF_BIAS        4
%define ATF_QGATE       8               ; q and its gate interleaved per head
%define ATF_GATE        16              ; ATTENTION: out *= sigmoid(gate)

; OP_CONV_L2: A0 qkv in, A2 q out, A1 k out, A3 v out, W0 conv weights
%define CVA_STATE       (OPA_AUX + 0)   ; this layer's conv state VA
%define CVA_NQK         (OPA_AUX + 8)   ; u32 q/k heads
%define CVA_NV          (OPA_AUX + 12)  ; u32 v heads
%define CVA_DK          (OPA_AUX + 16)  ; u32 q/k head dim
%define CVA_DV          (OPA_AUX + 20)  ; u32 v head dim
%define CVA_EPS         (OPA_AUX + 24)  ; f32 L2 eps
; OP_DELTA: A0 q, A1 k, A3 v, A4 alpha, A5 beta in; A2 out; W0 A_log, W1 dt_bias
%define DTA_STATE       (OPA_AUX + 0)   ; this layer's recurrent state VA
%define DTA_NQK         (OPA_AUX + 8)
%define DTA_NV          (OPA_AUX + 12)
%define DTA_DK          (OPA_AUX + 16)
%define DTA_DV          (OPA_AUX + 20)
; OP_QUANT on an activation (the runtime's): the call whose row reads the form
%define QTA_READER      (OPA_AUX + 0)   ; u64 its OPA (host; not resolved), u64 its row
; OP_GATED_NORM: A0 in, A1 z, A2 out, W0 weights [head dim]
%define GNA_EPS         (OPA_AUX + 8)
%define GNA_HDIM        (OPA_AUX + 12)

; ---------------------------------------------------------------------------
; Kernel pack rows (pack_table .. pack_table_end). The first row whose OP,
; WT, LAYOUT, MODE, B class, family, condition and predicate match is used.
; ---------------------------------------------------------------------------
%define PE_OP           0       ; u32 OP_*
%define PE_WT           4       ; u32 WT_*, WT_ANY or WT_NONE
%define PE_IN_FMT       8       ; u32 FMT_* the row reads from IN (0: none)
%define PE_OUT_FMT      12      ; u32 FMT_* bits it writes to OUT
%define PE_MODE         16      ; u32 PM_* bits: the modes the row serves
%define PE_COND         20      ; u32 PC_* condition on M / K
%define PE_KERNEL       24      ; u64 kernel (CPU address in a code image)
%define PE_REGS         32      ; u32
%define PE_SMEM         36      ; u32 shared memory bytes
%define PE_BLOCK        40      ; u32 threads per CTA
%define PE_SLOTS        44      ; u32 launches the row records (1 or more)
%define PE_ARGS         48      ; u64 fn(rdi = cbuf, rsi = OPA, rdx = OPS ctx,
                                ;   rcx = QMD, r8 = second OPA of a fused row):
                                ;   constant bank and grid
%define PE_SHAPE        56      ; u64 fn(rdi = QMD, rsi = OPA, edx = B, rcx = ctx)
                                ;   after the args: grid / kernel for B; 0: none
%define PE_PRED         64      ; u64 fn(rdi = OPA, rsi = ctx, rdx = the next call
                                ;   for a fused row) -> eax 1 match; 0: none
%define PE_FUSE         72      ; u32 0, or the op of the calls this row takes
                                ;   after its own (bits 0-7) and their count
                                ;   less one (bits 8-9: 1 to 4 calls); its
                                ;   predicate sees them in a row, OPA_SIZE apart
%define PE_LAYOUT       76      ; u32 LAY_* W0 must have (LAY_ANY)
%define PE_BCLASS       80      ; u32 PB_*: the B the row serves
%define PE_FAM          84      ; u32 0 any, else the family id (numerics profile)
%define PE_CFG          88      ; u32 shared carveout config (0: the graph's default)
%define PE_PF           92      ; u32 program prefetch bytes (0: the graph's default)
%define PE_SIZE         96

; modes (PE_MODE, ops_mode): the runtime records a run's graphs in one mode
; and takes only the rows that serve it
%define PM_FAST         1

%define PB_ANY          3
%define PB_ONE          1       ; B == 1 (decode)
%define PB_MANY         2       ; B > 1 (a prefill chunk)

; conditions on M / K
%define PC_ANY          0
%define PC_K_GE_4096    1       ; K >= 4096
%define PC_K_LT_4096    2
%define PC_KSB_EVEN     3       ; K / 256 even
%define PC_KSB_ODD      4

; ---------------------------------------------------------------------------
; Weight layouts (pack_layouts .. pack_layouts_end): how the pack's kernels
; want each weight type in device memory when a tensor's layout is LAY_PACK.
; ---------------------------------------------------------------------------
%define PL_WT           0       ; u32 WT_*
%define PL_BLK_ELEMS    4       ; u32 elements per source block
%define PL_SRC_BYTES    8       ; u32 GGUF bytes per block
%define PL_DST_BYTES    12      ; u32 device bytes per block
%define PL_ROW_ALIGN    16      ; u32 device row stride alignment
%define PL_CONVERT      24      ; u64 fn(rdi = dst row, rsi = src row, rdx = cols)
%define PL_SIZE         32

; ---------------------------------------------------------------------------
; The runtime's record of a GGUF tensor (what pack_derive reads)
; ---------------------------------------------------------------------------
%define TR_NAME         0               ; u64 name bytes
%define TR_NLEN         8               ; u32
%define TR_TYPE         12              ; u32
%define TR_NE0          16              ; u64 cols
%define TR_NE1          24              ; u64 rows (product of the rest)
%define TR_OFF          32              ; u64 file offset in the data region
%define TR_VA           40              ; u64 device VA (0: not uploaded)
%define TR_STRIDE       48              ; u32 device row stride
%define TR_LAY          52              ; u32 LAY_*
%define TR_SRCSTR       56              ; u32 file row stride
%define TR_NEXT         60              ; u32 hash chain (index + 1)
%define TR_VA0          64              ; u64 its VA as uploaded, when TR_VA is a
                                        ;   derived copy (pack_derive); else 0
%define TR_SIZE         72

%define KQ_FX_BYTES     (256 * 128 * 64 * 4)    ; stream-K partial tiles (<= 256 CTAs)

; ---------------------------------------------------------------------------
; The run-time context the pack's functions see (rdx / rcx above).
; ---------------------------------------------------------------------------
%define OC_STATE        0       ; u64 state block VA (its layout: pack_state)
%define OC_IDS          8       ; u64 prompt ids VA (u32 [MAX_CHUNK])
%define OC_Q81          16      ; u64 Q8_1 scratch: int8 [max K]
%define OC_Q81_DS       24      ; u64 {d, s} per 32
%define OC_F16P         32      ; u64 packed FP16 scratch [MAX_CHUNK][max K]
%define OC_Q8B          40      ; u64 batched int8 [MAX_CHUNK][max K]
%define OC_Q8B_SC       48      ; u64 batched scales
%define OC_Q8B_SS       56      ; u64 batched per-32 sums
%define OC_FX           64      ; u64 stream-K partial tiles
%define OC_SCRATCH      72      ; u64 argmax scratch
%define OC_ROPE         80      ; u64 host-written RoPE angle table (rows of the chunk)
%define OC_GQA_RECIP    88      ; u32 ceil(65536 / (n_heads / n_kv_heads))
%define OC_GQA_GROUP    92      ; u32 n_heads / n_kv_heads
%define OC_INV_DIM      96      ; f32 1/dim
%define OC_INV_HDIM     100     ; f32 1/head_dim
%define OC_DIM          104     ; u32 model dim (norms)
%define OC_GQA_PAIR     108     ; u32 2 when the group size is even, else 1
%define OC_MAX_CHUNK    112     ; u32
%define OC_B            116     ; u32 B of the graph being recorded
%define OC_START        120     ; u32 its first position (decode: the current one)
%define OC_FAM          124     ; u32 the program's family id
%define OC_SMS          128     ; u32 the GPU's SMs (0: unknown)
%define OC_CHUNK        132     ; u32 rows of the chunk (the head's B: its last row)
%define OC_ROPE_STEP    136     ; f32 the angle table's second frequency (1: one pair)
%define OC_SIZE         144

%define MAX_CHUNK       512     ; tokens per prefill chunk

; graph kinds (ops_begin): carveout and prefetch defaults of their launches
%define GK_DECODE       0
%define GK_BATCH        1

; family ids (PE_FAM; the program header's)
%define FAM_QWEN3       1
%define FAM_QWEN35      2

%endif
