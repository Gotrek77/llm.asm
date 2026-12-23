#!/bin/sh
# test_trace.sh - asm-llm-ops against the engines, launch by launch, without
# a GPU (tools/trace: the tracing NVRM, synthetic GGUFs, cmp.py):
#  1. Qwen3-4B Q4_K_M, asm-llm-ops vs asm-llm-gpu --kv-fp16: a short prompt
#     (one chunk) and a long one (two chunks), 8 tokens each; --bench-pp 513
#     --bench-tg 4 (a one-token last chunk). cmp.py: no difference. The same
#     two prompts on Qwen2.5-3B Q4_K_M (the q / k / v bias rows).
#  2. Qwen3.5-0.8B Q8_0, asm-llm-ops vs qwen35 (whose KV cache is FP16 by
#     default): the short and the long prompt, 8 tokens each, a one-token
#     prompt, and --bench. Qwen3.5-4B Q4_K_M (the K-quant rows: Q4_K / Q5_K /
#     Q6_K GEMVs, the pack GEMMs with stream-K, the Q4_K FFN rows; layer 1
#     has ffn_gate and ffn_up apart in the file): the short prompt (one
#     chunk) and the long one (two chunks), 8 tokens each. cmp.py: no
#     difference.
#  3. Runs the op runtime does not take go to the file's engine, and the
#     traces are that engine's own, byte for byte: Qwen3-0.6B Q8_0 (no
#     program serves it: asm-llm-gpu); Qwen3-4B without --kv-fp16
#     (asm-llm-gpu, FP32 KV); Qwen3.5-0.8B with --kv-fp32 after and before -m
#     (an option asm-llm-ops does not take: qwen35, by the file's
#     architecture).
# make -C 00-engine/runtime/ops test-trace (needs python3).
set -eu
ops=$(cd "$(dirname "$0")/.." && pwd)
e=$(cd "$ops/../.." && pwd)
tr=$e/tools/trace
dense=$e/kernels/sm86/dense/build/asm-llm-gpu-trace
q35=$e/kernels/sm86/qwen35-moe/build/qwen35-trace
me=$ops/build/asm-llm-ops-trace
export LLM_OPS_DENSE="$dense" LLM_OPS_HYBRID="$q35"    # (the fallbacks: the traced engines)
make -s -C "$e/kernels/sm86/dense" build/asm-llm-gpu-trace
make -s -C "$e/kernels/sm86/qwen35-moe" build/qwen35-trace
mkdir -p "$tr/build"
for m in qwen3-4b qwen3-0.6b qwen2.5-3b qwen35-0.8b qwen35-4b; do
	[ -f "$tr/build/$m.gguf" ] || (cd "$tr" && python3 -B synth_gguf.py $m build/$m.gguf)
done
out=$ops/build/trace
rm -rf "$out"
mkdir -p "$out"
short="Explain x86 assembly language in one sentence."
long=""
for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14; do long="$long$short"; done
rc=0
# run NAME BINARY ARGS...: in out/NAME, which keeps the binary (cmp.py reads
# its symbols), trace.bin and out.txt
run() {
	d=$out/$1; b=$2; shift 2
	mkdir -p "$d"; cp "$b" "$d/engine"
	(cd "$d" && ./engine "$@" > out.txt 2>&1) || { tail -5 "$d/out.txt"; echo "test_trace: $d failed"; rc=1; }
}
# same A B [CMP OPTIONS]
same() {
	python3 -B "$tr/cmp.py" "$out/$1/engine" "$out/$1/trace.bin" "$out/$2/engine" "$out/$2/trace.bin" ${3:-} > "$out/$2.cmp" 2>&1 \
		&& echo "$2: $(head -1 "$out/$2.cmp"), $(tail -1 "$out/$2.cmp")" \
		|| { head -20 "$out/$2.cmp"; echo "test_trace: $2 differs from $1"; rc=1; }
}
m4=$tr/build/qwen3-4b.gguf
run dense-short "$dense" -m "$m4" --gpu 0 --kv-fp16 --raw --tokens -n 8 -p "$short"
run ops-short "$me" -m "$m4" --gpu 0 --kv-fp16 --raw --tokens -n 8 -p "$short"
same dense-short ops-short
run dense-long "$dense" -m "$m4" --gpu 0 --kv-fp16 --raw --tokens -n 8 -p "$long"
run ops-long "$me" -m "$m4" --gpu 0 --kv-fp16 --raw --tokens -n 8 -p "$long"
same dense-long ops-long
run dense-tail "$dense" -m "$m4" --gpu 0 --kv-fp16 --bench-pp 513 --bench-tg 4
run ops-tail "$me" -m "$m4" --gpu 0 --kv-fp16 --bench-pp 513 --bench-tg 4
same dense-tail ops-tail
# the dense family's other programs (the engine fallback disabled: a fallback
# by mistake fails; --worder: the dense engine keeps room for q / k norms)
dpair() {
	n=$1; shift
	run dense-$n "$dense" "$@"
	h=$LLM_OPS_DENSE; LLM_OPS_DENSE=/nonexistent
	run ops-$n "$me" "$@"
	LLM_OPS_DENSE=$h
	same dense-$n ops-$n --worder
}
m25=$tr/build/qwen2.5-3b.gguf
dpair 25-short -m "$m25" --gpu 0 --kv-fp16 --raw --tokens -n 8 -p "$short"
dpair 25-long -m "$m25" --gpu 0 --kv-fp16 --raw --tokens -n 8 -p "$long"
# 2. Qwen3.5 (the engine fallback disabled: a fallback by mistake fails)
m35=$tr/build/qwen35-0.8b.gguf
pair() {
	n=$1; shift
	run q35-$n "$q35" "$@"
	h=$LLM_OPS_HYBRID; LLM_OPS_HYBRID=/nonexistent
	run ops35-$n "$me" "$@"
	LLM_OPS_HYBRID=$h
	same q35-$n ops35-$n
}
pair short -m "$m35" --gpu 0 --raw --tokens -n 8 -p "$short"
pair long -m "$m35" --gpu 0 --raw --tokens -n 8 -p "$long"
pair one -m "$m35" --gpu 0 --raw --tokens -n 4 -p "x"
pair bench -m "$m35" --gpu 0 --bench
m354=$tr/build/qwen35-4b.gguf
pair 4b-short -m "$m354" --gpu 0 --raw --tokens -n 8 -p "$short"
pair 4b-long -m "$m354" --gpu 0 --raw --tokens -n 8 -p "$long"
# 3. the fallbacks
m06=$tr/build/qwen3-0.6b.gguf
run dense-06 "$dense" -m "$m06" --gpu 0 --kv-fp16 --raw --tokens -n 8 -p "$short"
run ops-06 "$me" -m "$m06" --gpu 0 --kv-fp16 --raw --tokens -n 8 -p "$short"
run dense-fp32 "$dense" -m "$m4" --gpu 0 --raw --tokens -n 8 -p "$short"
run ops-fp32 "$me" -m "$m4" --gpu 0 --raw --tokens -n 8 -p "$short"
run q35-fp32 "$q35" -m "$m35" --gpu 0 --kv-fp32 --raw -n 8 -p "$short"
run ops-q35-fp32 "$me" -m "$m35" --gpu 0 --kv-fp32 --raw -n 8 -p "$short"
run q35-first "$q35" --kv-fp32 -m "$m35" --gpu 0 --raw -n 8 -p "$short"
run ops-q35-first "$me" --kv-fp32 -m "$m35" --gpu 0 --raw -n 8 -p "$short"
nf="no graph program serves this file"
kv="the op runtime keeps the KV cache in FP16 (--kv-fp16)"
opt="an option the op runtime does not take"
while IFS='|' read -r a b why; do
	if grep -qF "asm-llm-ops: $why; running " "$out/$b/out.txt" && cmp -s "$out/$a/trace.bin" "$out/$b/trace.bin"; then
		echo "$b: ran its engine ($why), the same trace ($(wc -c < "$out/$b/trace.bin" | tr -d ' ') bytes)"
	else
		head -3 "$out/$b/out.txt"; echo "test_trace: $b is not $a's run"; rc=1
	fi
done <<EOT
dense-06|ops-06|$nf
dense-fp32|ops-fp32|$kv
q35-fp32|ops-q35-fp32|$opt
q35-first|ops-q35-first|$opt
EOT
[ "$rc" = 0 ] && echo "test_trace: asm-llm-ops traces as asm-llm-gpu --kv-fp16 and qwen35; the others ran their engines"
exit $rc
