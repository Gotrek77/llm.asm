; ============================================================================
; kernels/sm86/dense_rows.inc - the dense family's attention with q, k, v
; biases (ATF_BIAS: Qwen2 / Qwen2.5), after ops_pack.asm's rows, which
; refuse that flag (p_attn_pair, p_rope_plain), so the order does not
; matter. Argument writers and predicates: dense_args.inc.
; ============================================================================
; the dense engine's Qwen2 kernels (gpu_model.asm with gg_has_bias: the same
; launches as asm-llm-gpu --kv-fp16 on a qwen2 file)
; the biases, RoPE, KV store and the attention of one token: one kernel
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_attn_pair_bias, OP_ATTENTION, k_fused_qk_rope_gqa_bias_f16, 48, 0x2800, 512, 1, a_attn_fused_bias, 0, 0, 0
; a chunk's biases, RoPE and KV store (the bias variants use R39: 48 registers)
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_rope_bias, 0, k_qk_norm_rope_kv_batch_bias_f16, 48, 0x400, 32, 1, a_rope_b_bias, s_gy_b, 0, 0
