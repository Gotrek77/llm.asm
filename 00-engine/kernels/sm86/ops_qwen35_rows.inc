; ============================================================================
; kernels/sm86/ops_qwen35_rows.inc - the sm86 pack's rows for the Qwen3.5
; family (FAM_QWEN35), included at the head of ops_pack.asm's table: the
; qwen35 engine's kernels (kernels/sm86/qwen35-moe, kernels.o assembled
; again with their symbols prefixed q35_) with the launches its host graph
; makes (host_graph.asm: emit_embed, emit_rmsnorm, emit_fast_gemv,
; kq_pack_gemm, kq_mv_gguf, kq_ffn_*, ab_*, the multi-projection Q8_0
; GEMVs, the DeltaNet and attention blocks, emit_project_head,
; emit_argmax), so a Qwen3.5 file's launches on the op runtime are qwen35's.
; Weights are the file's blocks in place (LAY_GGUF); a layer's Q8_0 matrix
; with K <= 4096 also has the planar copy qwen35 makes at load (LAY_Q8PLANAR,
; pack_derive), and its rows read the file's blocks through OPA_W0F where
; qwen35's kernels do. Argument writers: ops_qwen35.inc.
; ============================================================================
%define F35 FAM_QWEN35
%define LG LAY_GGUF
%define LQ LAY_Q8PLANAR
%define ANYB PB_ANY
%define FUSE(op, n) ((op) | (((n) - 1) << 8))

; the planar copies of the Q8_0 layer matrices (OP_QUANT on a weight, at load)
ROW OP_QUANT, WT_Q8_0, LQ, ONE, F35, 0, 0, PC_ANY, 0, 0, q35_k_q8_planar, 32, 0x400, 256, 1, q_planar, 0, 9, 4096
; activation forms, all in one int8 buffer as qwen35 keeps them (PF_SHARE_Q81):
; one row's Q8_1; a chunk's Q8 rows (the Q8_0 IMMA GEMMs'); and those rows
; with the K-quant GEMMs' scales and block sums (FMT_Q8S)
ROW OP_QUANT, WT_NONE, LA, ONE, F35, FMT_F32, FMT_Q8_1, PC_ANY, 0, 0, q35_k_quant_q8_1_vec, 32, 0x400, 256, 1, q_quant1, 0, 9, 4096
ROW OP_QUANT, WT_NONE, LA, MANY, F35, FMT_F32, FMT_Q8, PC_ANY, 0, 0, q35_k_quant_q8_batch, 32, 0x400, 256, 1, q_quant8, 0, 9, 4096
ROW OP_QUANT, WT_NONE, LA, MANY, F35, FMT_F32, FMT_Q8|FMT_Q8S, PC_ANY, 0, 0, q35_k_quant_q8_xs_batch, 48, 0x400, 256, 1, q_quantxs, 0, 9, 4096
; embeddings: Q8_0 rows by 256 columns, the others in qwen35's legacy launch
; (32 threads, 64 registers)
ROW OP_EMBED, WT_Q8_0, LG, ANYB, F35, 0, FMT_F32, PC_ANY, p_k256, 0, q35_k_embed_q8_fast, 32, 0x400, 256, 1, q_embed8, 0, 9, 4096
ROW OP_EMBED, WT_Q6_K, LG, ANYB, F35, 0, FMT_F32, PC_ANY, 0, 0, q35_k_embed_q6k, 64, 0x400, 32, 1, q_embed, 0, 9, 4096
ROW OP_EMBED, WT_Q4_K, LG, ANYB, F35, 0, FMT_F32, PC_ANY, 0, 0, q35_k_embed_q4k, 64, 0x400, 32, 1, q_embed, 0, 9, 4096
ROW OP_EMBED, WT_Q5_K, LG, ANYB, F35, 0, FMT_F32, PC_ANY, 0, 0, q35_k_embed_q5k, 64, 0x400, 32, 1, q_embed, 0, 9, 4096
; RMSNorm: one row (decode, the head) also writes its Q8_1 form
ROW OP_NORM, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, p_dim128, 0, q35_k_norm_quant256, 56, 0x400, 256, 1, q_norm1, 0, 9, 4096
ROW OP_NORM, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_rmsnorm_256, 48, 0x400, 256, 1, q_normb, 0, 9, 4096
; projections, one token, Q8_0: qkv | z | alpha | beta and q | k | v in one
; launch (the multi-projection GEMV: dp4a on the Q8_1 row when K % 1024 is
; 0, else on f32), alpha | beta in one (K % 1024 not 0), one matrix
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mp4_dp, FUSE(OP_MATMUL, 3), q35_k_gemv_q8_dp4a, 64, 0x400, 128, 1, q_mp4d, 0, 9, 4096
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_mp4_pl, FUSE(OP_MATMUL, 3), q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_mp4p, 0, 9, 4096
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mp3_dp, FUSE(OP_MATMUL, 2), q35_k_gemv_q8_dp4a, 64, 0x400, 128, 1, q_mp3d, 0, 9, 4096
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_mp3_pl, FUSE(OP_MATMUL, 2), q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_mp3p, 0, 9, 4096
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_ab_pair, FUSE(OP_MATMUL, 1), q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_ab_pair, 0, 9, 4096
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_k1024, 0, q35_k_gemv_q8_dp4a, 64, 0x400, 128, 1, q_q8dp, 0, 9, 4096
; ... K-quants: the GGUF-block GEMVs on the Q8_1 row
ROW OP_MATMUL, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mvg, 0, q35_k_mv_q4kg, 96, 0x400, 128, 1, q_mvg, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mvg, 0, q35_k_mv_q5kg, 96, 0x400, 128, 1, q_mvg, 0, 9, 4096
ROW OP_MATMUL, WT_Q6_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_k256, 0, q35_k_matvec_q6_k_q8_1, 48, 0x400, 128, 1, q_q6mv, 0, 9, 4096
; projections, a chunk of 16 or more: K-quants as the GGUF-block IMMA GEMMs
; (stream-K or tiles; alpha | beta as one), Q8_0 as the IMMA GEMMs on the
; planar copies (64 rows or more) or the FP16 HMMA GEMM on the file's blocks
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_Q8S, FMT_F32, PC_ANY, p_ab_kq, FUSE(OP_MATMUL, 1), q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q_ab_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_Q8S, FMT_F32, PC_ANY, p_ab_kq, FUSE(OP_MATMUL, 1), q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, q_ab_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_Q8S, FMT_F32, PC_ANY, p_ab_kq, FUSE(OP_MATMUL, 1), q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q_ab_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_Q8S, FMT_F32, PC_ANY, p_kq, 0, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_Q8S, FMT_F32, PC_ANY, p_kq, 0, q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_Q8S, FMT_F32, PC_ANY, p_kq, 0, q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q8_0, LQ, MANY, F35, FMT_Q8, FMT_F32, PC_ANY, p_q8imma, 0, q35_k_gemm_imma_64x128_q8_0, 128, 0x7800, 256, 1, q_q8imma, 0, 17, 8192
ROW OP_MATMUL, WT_Q8_0, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_q8hmma, 0, q35_k_gemm_q8_0_hmma_sm86, 128, 0x4000, 128, 1, q_q8hmma, 0, 17, 4096
; projections, the rest (2 to 15 rows, a shape the GEMMs do not take, a
; Q8_0 matrix with K % 1024 not 0 or without a planar copy)
ROW OP_MATMUL, WT_Q8_0, LQ, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_k256, 0, q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_gemv_q8, 0, 9, 4096
ROW OP_MATMUL, WT_Q8_0, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_k256, 0, q35_k_gemv_q8_1w, 64, 0x400, 128, 1, q_gemv_q8, 0, 9, 4096
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_gemv_q4k, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_k256, 0, q35_k_gemv_q5k_1w, 64, 0x400, 128, 1, q_gemv_q5k, 0, 9, 4096
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_gemv_q6k_1w, 48, 0x400, 128, 1, q_gemv_q6k, 0, 9, 4096
; gate | up and SwiGLU. Q8_0, up to 15 rows: one GEMV over both (the file's
; blocks); a chunk of 16 or more: two GEMMs, then SwiGLU
ROW OP_FFN_GLU, WT_Q8_0, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_glu_q8sw, 0, q35_k_gemv_q8_swiglu_1w, 64, 0x400, 128, 1, q_glu_q8sw, 0, 9, 4096
ROW OP_FFN_GLU, WT_Q8_0, LQ, MANY, F35, FMT_Q8, FMT_F32, PC_ANY, p_glu_q8imma, 0, q35_k_gemm_imma_64x128_q8_0, 128, 0x7800, 256, 1, q_glu_q8mm, 0, 17, 8192
ROW OP_FFN_GLU, WT_Q8_0, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_glu_q8hmma, 0, q35_k_gemm_q8_0_hmma_sm86, 128, 0x4000, 128, 1, q_glu_q8mm, 0, 17, 4096
; ... K-quants, one token: one GEMV over both, then the Q8_1 SwiGLU
ROW OP_FFN_GLU, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32|FMT_Q8_1, PC_ANY, p_glu1, 0, q35_k_mv_q4kg, 96, 0x400, 128, 2, q_glu1, 0, 9, 4096
ROW OP_FFN_GLU, WT_Q5_K, LG, ONE, F35, FMT_Q8_1, FMT_F32|FMT_Q8_1, PC_ANY, p_glu1, 0, q35_k_mv_q5kg, 96, 0x400, 128, 2, q_glu1, 0, 9, 4096
; ... gate and up apart in the file (not one matrix): two GEMVs on the Q8_1
; x, then SwiGLU (kq_mv_gguf twice); else two f32 GEMVs
ROW OP_FFN_GLU, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_glu1_apart, 0, q35_k_mv_q4kg, 96, 0x400, 128, 1, q_glu1_apart, 0, 9, 4096
ROW OP_FFN_GLU, WT_Q4_K, LG, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_glu_q4pair, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_glu_small, 0, 9, 4096
; ... a chunk of 16 or more: one GEMM over both (two when gate and up are
; apart in the file), then the SwiGLU that writes the down projection's Q8
; rows and sums
ROW OP_FFN_GLU, WT_Q4_K, LG, MANY, F35, FMT_Q8S, FMT_Q8|FMT_Q8S, PC_ANY, p_glu_kq, 0, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq, 0, 17, 8192
ROW OP_FFN_GLU, WT_Q5_K, LG, MANY, F35, FMT_Q8S, FMT_Q8|FMT_Q8S, PC_ANY, p_glu_kq, 0, q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq, 0, 17, 8192
ROW OP_FFN_GLU, WT_Q6_K, LG, MANY, F35, FMT_Q8S, FMT_Q8|FMT_Q8S, PC_ANY, p_glu_kq, 0, q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq, 0, 17, 8192
; ... other chunks: two GEMVs, f32 SwiGLU
ROW OP_FFN_GLU, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_glu_q4pair, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_glu_small, 0, 9, 4096
; Gated DeltaNet: conv4 + SiLU + q/k L2 norm; the delta rule (a chunk of 16
; or more: the gates, then the chunked rule); the gated head norm
ROW OP_CONV_L2, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_conv4_l2_fused, 48, 0x400, 128, 1, q_conv, 0, 9, 4096
ROW OP_DELTA, WT_F32, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_delta_pf, 0, q35_k_delta_gates_precompute, 32, 0x400, 128, 2, q_delta_pf, 0, 9, 4096
ROW OP_DELTA, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_delta128_fast, 48, 0x400, 128, 1, q_delta, 0, 9, 4096
ROW OP_GATED_NORM, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_rmsnorm_swiglu_heads, 32, 0x400, 128, 1, q_gnorm, 0, 9, 4096
; gated attention, FP16 KV: q/k norm + partial RoPE + the cache; a chunk of
; 9 or more up to position 4096: the QSA flash (per KV head when it has 8
; heads); past it, of 16 or more: flash (positions and rows by 16) or the
; prefill kernel; up to 4 rows from position 512: 8 stripes, merged; else
; the vector kernel
ROW OP_ROPE_KV, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_qk_norm_rope_kv_half, 48, 0x400, 128, 1, q_rope, 0, 9, 4096
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_qsa8, 0, q35_k_flash256_qsa_gqa8, 232, 8704, 128, 1, q_qsa8, 0, 17, 12288
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_qsa, 0, q35_k_flash256_qsa, 224, 2048, 32, 1, q_qsa, 0, 9, 12288
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_flash, 0, q35_k_flash256_half, 224, 2048, 32, 1, q_flash, 0, 9, 12288
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_attn_pf, 0, q35_k_attn_gate_256_prefill_half, 128, 0x400, 128, 1, q_attn_pf, 0, 9, 12288
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_stripes, 0, q35_k_attn_gate_256_stripes, 56, 0x400, 128, 2, q_stripes, 0, 9, 4096
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_hd256, 0, q35_k_attn_gate_256_half, 64, 0x1400, 128, 1, q_attn_vec, 0, 9, 4096
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_hd128, 0, q35_k_attn_gate_128_half, 64, 0x1400, 128, 1, q_attn_vec, 0, 9, 4096
; the token: per-CTA maxima, then one
ROW OP_ARGMAX, WT_NONE, LA, ONE, F35, FMT_F32, 0, PC_ANY, 0, 0, q35_k_argmax_fast_p1, 32, 0x400, 256, 2, q_argmax, 0, 9, 4096
