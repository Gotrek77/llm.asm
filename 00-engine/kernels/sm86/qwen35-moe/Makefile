BASE := ../dense
SHARED := ../../../../shared
BUILD := build
# make SASS_DEFINES=-DSASS_SM120 builds for the RTX 5090 (see ../../../PORTING_SM120.md).
ASM := nasm $(ASMFLAGS) $(SASS_DEFINES) -Werror -f elf64 -I./ -I$(BUILD)/ -I../../../runtime/http-server/ -I$(BASE)/ -I$(SHARED)/
ifneq ($(filter -DGSQ_MMQ,$(SASS_DEFINES)),)
ifeq ($(GGML_COMMON),)
$(error GSQ_MMQ requires GGML_COMMON)
endif
ifneq ($(filter -DSASS_SM120,$(SASS_DEFINES)),)
$(error GSQ_MMQ is SM86 only)
endif
endif
ifneq ($(GGML_COMMON),)
ASM += -DQWEN4_GSQ
$(BUILD)/main.o: $(BUILD)/iq.bin
$(BUILD)/iq.bin: tests/iq_tables.py $(GGML_COMMON) $(BUILD)/sass.flags | $(BUILD)
	python3 -B $< "$(GGML_COMMON)" $@ $(if $(findstring -DGSQ_MMQ,$(SASS_DEFINES)),--xs)
endif
.DEFAULT_GOAL := all
$(BUILD)/kernels.o: kernels_iq.inc kernels_gsq_k.inc kernels_gsq_stream.inc kernels_gsq_wy.inc kernels_gsq_mmq.inc kernels_gsq_verify.inc
DISASM ?= nvdisasm
OBJS := $(addprefix $(BUILD)/,main.o kernels.o nvrm.o math.o syscalls.o tokenizer.o pretok.o)
$(BUILD)/gsq_probe.o $(BUILD)/gsq_panel.o: $(BUILD)/%.o: tests/%.asm $(BUILD)/main.o
	$(ASM) -o $@ $<
$(BUILD)/gsq_group_probe.o: tests/gsq_probe.asm tests/gsq_group.inc $(BUILD)/main.o
	$(ASM) -DGSQ_GROUP_TEST -o $@ $<
$(BUILD)/gsq_layout_probe.o: tests/gsq_probe.asm $(BUILD)/main.o
	$(ASM) -DGSQ_TEST_LAYOUTS -o $@ $<
$(BUILD)/gsq_probe $(BUILD)/gsq_panel $(BUILD)/gsq_group_probe $(BUILD)/gsq_layout_probe: $(BUILD)/%: $(BUILD)/%.o $(filter-out $(BUILD)/main.o,$(OBJS))
	ld -static -nostdlib -z noexecstack -o $@ $^
.PHONY: all verify clean FORCE
all: $(BUILD)/qwen35
clean:
	rm -rf $(BUILD)
$(BUILD):
	mkdir -p $@
# Rebuild the objects that depend on SASS_DEFINES (e.g. -DSASS_SM120) when it changes.
$(BUILD)/sass.flags: FORCE | $(BUILD)
	@echo '$(SASS_DEFINES) $(GGML_COMMON)' | cmp -s - $@ || echo '$(SASS_DEFINES) $(GGML_COMMON)' > $@
$(BUILD)/main.o: main.asm $(BUILD)/sass.flags $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/q8_imma.inc: base_kernels/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' $< > $@
$(BUILD)/decode_quant.inc: base_kernels/kernels_q4k_dp4a_sm86.asm Makefile | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" } /^%endmacro/ { macro = 0 }' $< > $@
# P20: the dense pack's SM120 k_swiglu_quant_q8_batch, included by kernels_sm120_prefill.asm only.
$(BUILD)/swiglu_q8.inc: $(BASE)/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "4:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' $< > $@
# The dense pack's K-quant IMMA prefill GEMM core and its GGUF-block loaders.
$(BUILD)/kq_imma.inc: $(BASE)/q4k/kernels_kq_imma_sm86.inc $(BASE)/q4k/kernels_kq_gguf_sm86.inc $(BASE)/q4k/kernels_mv_gguf_sm86.inc Makefile | $(BUILD)
	cat $(BASE)/q4k/kernels_kq_imma_sm86.inc $(BASE)/q4k/kernels_kq_gguf_sm86.inc $(BASE)/q4k/kernels_mv_gguf_sm86.inc | awk '{ if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' > $@
$(BUILD)/kernels.o: kernels_batch_wide.inc gdn_decay.inc wide_q6.inc
$(BUILD)/kernels.o: kernels.asm stream_sum.inc ple_sigmoid.inc ple_rows.inc resident_top2.inc $(BUILD)/sass.flags $(BUILD)/kq_imma.inc $(BUILD)/swiglu_q8.inc $(BUILD)/decode_quant.inc kernels_dp4a.asm $(BUILD)/q8_imma.inc kernels_decode.asm q4_down_setup.inc q4_down_pair.inc down_window.inc kernels_mtp_pair.asm conv4_output.inc kernels_prefill.asm kernels_attention.asm kernels_qwen4.asm kernels_delta_wy.asm kernels_sm120_prefill.asm kernels_sm120_decode.asm sass_qwen35_ext.inc p20_flags.inc $(BASE)/sass_sm86.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/nvrm.o: $(BASE)/nvrm.asm $(BUILD)/sass.flags $(BASE)/nvrm_consts.inc $(BASE)/qmd_v5_table.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm $(ASMFLAGS) -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)
$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/qwen35: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
# The engine linked against the tracing NVRM (../../../tools/trace), which
# records its launch stream without a GPU.
$(BUILD)/trace_nvrm.o: ../../../tools/trace/trace_nvrm.asm | $(BUILD)
	nasm -Werror -f elf64 -o $@ $<
$(BUILD)/qwen35-trace: $(BUILD)/trace_nvrm.o $(OBJS)
	ld -static -nostdlib -z noexecstack -z muldefs -o $@ $^
ifneq (,$(filter -DQ4_MIXED,$(SASS_DEFINES)))
ifneq (,$(filter -DPAGED_KV,$(SASS_DEFINES)))
ifeq (,$(wildcard kv_cover.inc))
$(error PAGED_KV needs the demand-backed KV implementation; omit it for eager allocation)
endif
endif
SCHED := ../../../runtime/scheduler
$(BUILD)/main.o: $(SCHED)/scheduler_abi.inc
$(BUILD)/qwen35 $(BUILD)/qwen35-trace: $(BUILD)/scheduler.o
$(BUILD)/scheduler.o: $(SCHED)/scheduler.asm $(wildcard $(SCHED)/*.inc) | $(BUILD)
	nasm -Werror -f elf64 -I$(SCHED)/ -o $@ $<
endif
ifneq (,$(filter -DQ4_BATCH_HEAD,$(SASS_DEFINES)))
ifeq (,$(shell grep -l 'k_gemm_q6_k_q8_1_b2' base_kernels/kernels_q4k_dp4a_sm86.asm))
$(error Q4_BATCH_HEAD needs the two-row Q6_K kernel; omit it for chained decode)
endif
endif
SLOT_OBJS := $(BUILD)/slot-scheduler.o $(BUILD)/syscalls.o
.PHONY: test-slot-prompt
test-slot-prompt:
	$(MAKE) BUILD=$(BUILD)/turn SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP" $(BUILD)/turn/slot-prompt $(BUILD)/turn/qwen35-trace
	PYTHONPATH=tests python3 -B -c "from pathlib import Path; from test_model import fixture; fixture(Path('$(BUILD)/turn/slot.gguf'), (12,12,13))"
	$(BUILD)/turn/slot-prompt $(BUILD)/turn/slot.gguf

$(BUILD)/slot-prompt: tests/slot_prompt.asm $(BUILD)/qwen35
	$(ASM) -o $@.o $<
	ld -static -nostdlib -z noexecstack -e check_slot_prompt -o $@ $@.o $(filter-out $(BUILD)/main.o,$(OBJS)) $(BUILD)/scheduler.o

.PHONY: test-kv-blocks
test-kv-blocks: test-slots
	$(MAKE) BUILD=$(BUILD)/demand SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP -DPAGED_KV -DSERVE_REPLAY" all
	nasm -Werror -f elf64 -o $(BUILD)/kv-blocks.o tests/test_kv_blocks.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/kv-blocks $(BUILD)/kv-blocks.o
	$(BUILD)/kv-blocks
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/slot-oom.o tests/slot_oom.asm
	ld -static -nostdlib -z noexecstack -e oom_start -o $(BUILD)/slot-oom $(BUILD)/slot-oom.o $(SLOT_OBJS)
	python3 -B tests/test_slot_oom.py $(BUILD)/slot-oom

.PHONY: test-slot-radix
test-decode-checks: test-slot-radix
test-slot-radix: test-slots
	@if $(ASM) -DQ4_MIXED -DQ4_BLOCKS -DQ4_RADIX -DQ4_SLOT_ASYNC -o $(BUILD)/radix-async.o main.asm 2>$(BUILD)/radix-async.err; then \
	    echo "unexpectedly accepted Q4_RADIX with Q4_SLOT_ASYNC"; exit 1; \
	fi
	grep -q 'Q4_RADIX requires synchronous decode; omit Q4_SLOT_ASYNC' $(BUILD)/radix-async.err
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/cold.o tests/slot_radix.asm
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -o $(BUILD)/warm.o tests/slot_radix.asm
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -DNO_SNAPSHOT -o $(BUILD)/none.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/cold $(BUILD)/cold.o $(SLOT_OBJS)
	ld -static -nostdlib -z noexecstack -o $(BUILD)/warm $(BUILD)/warm.o $(SLOT_OBJS)
	ld -static -nostdlib -z noexecstack -o $(BUILD)/none $(BUILD)/none.o $(SLOT_OBJS)
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -DFULL_CHUNK -DQ4_POOL_BLOCKS=3 -o $(BUILD)/tight.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/tight $(BUILD)/tight.o $(SLOT_OBJS)
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -DFULL_CHUNK -DQ4_POOL_BLOCKS=9 -o $(BUILD)/indexed.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/indexed $(BUILD)/indexed.o $(SLOT_OBJS)
	python3 -B tests/test_slot_radix.py $(BUILD)/cold $(BUILD)/warm $(BUILD)/none $(BUILD)/tight $(BUILD)/indexed
	$(MAKE) BUILD=$(BUILD)/credit-engine SASS_DEFINES="-DQ4_MIXED -DQ4_BLOCKS -DQ4_RADIX -DQ4_RADIX_CREDIT" $(BUILD)/credit-engine/main.o
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -DQ4_RADIX_CREDIT -DFULL_CHUNK -DQ4_POOL_BLOCKS=3 -o $(BUILD)/credit-tight.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/credit-tight $(BUILD)/credit-tight.o $(SLOT_OBJS)
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -DQ4_RADIX_CREDIT -DFULL_CHUNK -DQ4_POOL_BLOCKS=9 -o $(BUILD)/credit-indexed.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/credit-indexed $(BUILD)/credit-indexed.o $(SLOT_OBJS)
	python3 -B tests/test_slot_radix.py credit $(BUILD)/cold $(BUILD)/credit-tight $(BUILD)/credit-indexed
	$(MAKE) BUILD=$(BUILD)/hot-engine SASS_DEFINES="-DQ4_MIXED -DQ4_BLOCKS -DQ4_RADIX -DQ4_RADIX_HOT" $(BUILD)/hot-engine/main.o
	nasm -Werror -f elf64 -DQ4_RADIX -DQ4_RADIX_HOT -I../../../runtime/http-server/ -o $(BUILD)/hot.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/hot $(BUILD)/hot.o $(SLOT_OBJS)
	python3 -B tests/test_radix_hot.py $(BUILD)/warm $(BUILD)/hot
	$(MAKE) BUILD=$(BUILD)/async-radix-engine SASS_DEFINES="-DQ4_MIXED -DQ4_BLOCKS -DQ4_RADIX_ASYNC" $(BUILD)/async-radix-engine/main.o
	nasm -Werror -f elf64 -DQ4_RADIX -DQ4_SLOT_ASYNC -I../../../runtime/http-server/ -o $(BUILD)/async-radix.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/async-radix $(BUILD)/async-radix.o $(SLOT_OBJS)
	python3 -B tests/test_slot_radix.py async $(BUILD)/cold $(BUILD)/async-radix

.PHONY: test-slot-sampling
test-decode-checks: test-slot-sampling
test-slot-sampling:
	$(MAKE) $(if $(filter -j%,$(MAKEFLAGS)),,-j2) BUILD=$(BUILD)/sampling SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP -DQ4_SLOT_SAMPLE -DSERVE_REPLAY" $(BUILD)/sampling/qwen35 $(BUILD)/sampling/slot-sampler
	python3 -B tests/test_slot_sampling.py $(BUILD)/sampling/slot-sampler $(BUILD)/sampling/qwen35

$(BUILD)/slot-sampler: tests/slot_http.asm host_slots.inc host_sampling.asm $(BUILD)/scheduler.o $(BUILD)/syscalls.o $(BUILD)/math.o
	$(ASM) -o $@.o $<
	ld -static -nostdlib -z noexecstack -o $@ $@.o $(filter %.o,$^)

.PHONY: test-slot-replay
test-slot-replay: test-slots
	nasm -Werror -f elf64 -DTRACE_TURNS -I../../../runtime/http-server/ -o $(BUILD)/slot-base.o tests/slot_http.asm
	nasm -Werror -f elf64 -DTRACE_TURNS -DSERVE_REPLAY -I../../../runtime/http-server/ -o $(BUILD)/slot-replay.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-base $(BUILD)/slot-base.o $(SLOT_OBJS)
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-replay $(BUILD)/slot-replay.o $(SLOT_OBJS)
	python3 -B tests/test_slot_replay.py $(BUILD)/slot-base $(BUILD)/slot-replay

.PHONY: test-slots
test-slots: $(BUILD)/syscalls.o | $(BUILD)
	cd ../../../runtime/scheduler && nasm -Werror -f elf64 -o $(abspath $(BUILD))/slot-scheduler.o scheduler.asm
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/slot-fixture.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-fixture $(BUILD)/slot-fixture.o $(SLOT_OBJS)
	python3 -B tests/test_slot_stream.py $(BUILD)/slot-fixture
	python3 -B tests/test_slot_errors.py $(BUILD)/slot-fixture
	python3 -B tests/test_multi_slots.py $(BUILD)/slot-fixture
	nasm -Werror -f elf64 -DQ4_BUDGET -DTRACE_CHUNKS -I../../../runtime/http-server/ -o $(BUILD)/slot-budget.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-budget $(BUILD)/slot-budget.o $(SLOT_OBJS)
	python3 -B tests/test_slot_budget.py $(BUILD)/slot-budget
	nasm -Werror -f elf64 -DQ4_ADAPTIVE -DTRACE_CHUNKS -I../../../runtime/http-server/ -o $(BUILD)/slot-adaptive.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-adaptive $(BUILD)/slot-adaptive.o $(SLOT_OBJS)
	python3 -B tests/test_slot_adaptive.py $(BUILD)/slot-adaptive
ifneq (,$(wildcard kv_cover.inc))
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/slot-kv.o tests/test_slot_kv.asm
	ld -static -nostdlib -z noexecstack -e check_slot_kv -o $(BUILD)/slot-kv $(BUILD)/slot-kv.o $(SLOT_OBJS)
	$(BUILD)/slot-kv
endif

.PHONY: test-slot-async
test-decode-checks: test-slot-async
test-slot-async: test-slots
	nasm -Werror -f elf64 -DQ4_SLOT_ASYNC -I../../../runtime/http-server/ -o $(BUILD)/slot-async.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-async $(BUILD)/slot-async.o $(SLOT_OBJS)
	python3 -B tests/test_slot_async.py $(BUILD)/slot-async
	python3 -B tests/test_multi_slots.py $(BUILD)/slot-async
	$(MAKE) BUILD=$(BUILD)/async SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP -DQ4_SLOT_ASYNC" $(BUILD)/async/main.o
	$(MAKE) BUILD=$(BUILD)/first-engine SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP -DQ4_SLOT_ASYNC -DQ4_DECODE_FIRST" $(BUILD)/first-engine/main.o
	nasm -Werror -f elf64 -DQ4_SLOT_ASYNC -DQ4_DECODE_FIRST -I../../../runtime/http-server/ -o $(BUILD)/first.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/first $(BUILD)/first.o $(SLOT_OBJS)
	python3 -B tests/test_slot_decode_first.py $(BUILD)/slot-async $(BUILD)/first

verify: $(BUILD)/qwen35
	objcopy -O binary -j .rodata $(BUILD)/kernels.o $(BUILD)/sm86.bin
	$(DISASM) -b SM86 $(BUILD)/sm86.bin >$(BUILD)/sm86.dis
	python3 tests/verify_sass.py $(BUILD)/sm86.bin $(BUILD)/sm86.dis
	! readelf -l $(BUILD)/qwen35 | grep INTERP
	wc -c $(BUILD)/sm86.bin $(BUILD)/qwen35

.PHONY: test-ple-rows
test-ple-rows: test_dir = $(BUILD)/ple-rows
test-ple-rows:
	$(MAKE) BUILD=$(test_dir) SASS_DEFINES="-DQ4_WIDE_PLE" $(test_dir)/qwen35
	python3 -B tests/test_ple_rows.py $(test_dir)/kernels.o

.PHONY: test-q4-down-pair
test-q4-down-pair:
	$(MAKE) BUILD=$(BUILD)/q4-down-pair SASS_DEFINES=-DQ4_DOWN_PAIR all
	python3 -B tests/test_q4_down_pair.py $(BUILD)/q4-down-pair

.PHONY: test-emu test-emu-core
ifeq ($(findstring -DSASS_SM120,$(SASS_DEFINES)),)
# The page-table cases build only in flat/ and blocks/.
test-emu:
	$(MAKE) $(if $(filter -j%,$(MAKEFLAGS)),,-j2) test-emu-core test-block-attention
else
test-emu: test-emu-core
endif
test-emu-core: test-gpu-sample
	$(MAKE) -C ../dense build/kernels_sm86.o
	python3 -B -m unittest -v tests/test_sass_emu.py
ifeq ($(findstring -DSASS_SM120,$(SASS_DEFINES)),)
	$(MAKE) $(BUILD)/kernels.o
	python3 -B tests/test_stream_k_tail.py $(BUILD)/kernels.o
	python3 -B tests/check_warp_router.py $(BUILD)/kernels.o
	# Each check builds its own variant in a separate directory.
	$(MAKE) $(if $(filter -j%,$(MAKEFLAGS)),,-j2) test-ple-rows test-batch-head test-q4-down-pair test-down-windows test-iq4-walk test-iq4-x4
endif

$(BUILD)/kernels.o: iq4_walk.inc
.PHONY: test-iq4-walk
test-iq4-walk: test_dir = $(BUILD)/iq4-walk
test-iq4-walk:
	$(MAKE) BUILD=$(test_dir) SASS_DEFINES="-DQ4_MOE_WALK" $(test_dir)/qwen35
	python3 -B tests/test_iq4_walk.py $(test_dir)/kernels.o

.PHONY: test-down-windows test-window-only test-window-pair
test-window-only: test_dir = $(BUILD)/down-windows
test-window-pair: joint_dir = $(BUILD)/down-windows-pair
test-down-windows: test-window-only test-window-pair
test-window-only:
	$(MAKE) BUILD=$(test_dir) SASS_DEFINES="-DQ4_DOWN_WINDOWS" $(test_dir)/qwen35
	python3 -B tests/test_down_windows.py $(test_dir)/kernels.o
test-window-pair:
	$(MAKE) BUILD=$(joint_dir) SASS_DEFINES="-DQ4_DOWN_WINDOWS -DQ4_DOWN_PAIR" all
	python3 -B tests/test_down_windows.py $(joint_dir)/kernels.o
	python3 -B tests/test_q4_down_pair.py $(joint_dir)

.PHONY: test-iq4-x4
test-iq4-x4: test_dir = $(BUILD)/iq4-x4
test-iq4-x4:
	$(MAKE) BUILD=$(test_dir) SASS_DEFINES="-DQ4_MOE_WALK -DQ4_MOE_X4" $(test_dir)/qwen35
	python3 -B tests/test_iq4_walk.py $(test_dir)/kernels.o --x4

.PHONY: test-block-attention
test-block-attention:
	$(MAKE) BUILD=$(BUILD)/flat SASS_DEFINES="" $(BUILD)/flat/kernels.o
	$(MAKE) BUILD=$(BUILD)/blocks SASS_DEFINES="-DQ4_BLOCKS" $(BUILD)/blocks/kernels.o
	python3 -B tests/test_blocks.py $(BUILD)/flat $(BUILD)/blocks

.PHONY: test-gguf-ple
test-gguf-ple: tests/test_gguf_ple.asm gguf_qwen35.asm | $(BUILD)
	$(ASM) -o $(BUILD)/gguf-ple.o $<
	ld -z noexecstack $(BUILD)/gguf-ple.o -o $(BUILD)/gguf-ple
	timeout 10 $(BUILD)/gguf-ple

.PHONY: test-serve-replay
test-serve-replay: $(BUILD)/syscalls.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o
	python3 -B tests/test_serve_replay.py $(BUILD)

test-decode-checks: test-serve-replay
.PHONY: test-decode-checks test-kv-cover
test-kv-cover: tests/test_kv_cover.asm kv_cover.inc | $(BUILD)
	$(ASM) -o $(BUILD)/kv-cover.o $<
	ld -z noexecstack $(BUILD)/kv-cover.o -o $(BUILD)/kv-cover
	$(BUILD)/kv-cover
	$(MAKE) BUILD=$(BUILD)/paged-mtp-engine SASS_DEFINES="-DPAGED_KV -DPAGED_MTP" $(BUILD)/paged-mtp-engine/main.o

test-decode-checks: test-kv-cover test-slot-replay test-slot-prompt test-kv-blocks
	python3 -m py_compile tests/check_d*_decode.py

.PHONY: test-prefill-ref
test-prefill-ref:
	python3 -m py_compile tests/check_p2*_prefill.py tests/sim_moe_hmma_sm120.py tests/test_delta_wy.py
	python3 tests/test_delta_wy.py
	python3 tests/sim_moe_hmma_sm120.py

# Requires NumPy and nvdisasm, but no GPU.
.PHONY: test-wy-tail test-wy-sm86
test-wy-tail: wy_dir = $(BUILD)/wy-tail
test-wy-tail:
	$(MAKE) BUILD=$(wy_dir) SASS_DEFINES="-DSASS_SM120 -DWY_MASK_TAIL" all
	objcopy -O binary -j .rodata $(wy_dir)/kernels.o $(wy_dir)/k.bin
	$(DISASM) -b SM120 -raw $(wy_dir)/k.bin > $(wy_dir)/k.dis
	nm -n $(wy_dir)/kernels.o > $(wy_dir)/k.syms
	python3 -B tests/test_delta_wy.py $(wy_dir)
	python3 -B tests/check_p20_prefill.py $(wy_dir) ab

test-wy-sm86: wy_dir = $(BUILD)/wy-sm86
test-wy-sm86:
	$(MAKE) BUILD=$(wy_dir) SASS_DEFINES="" all
	objcopy -O binary -j .rodata $(wy_dir)/kernels.o $(wy_dir)/k.bin
	$(DISASM) -b SM86 -raw $(wy_dir)/k.bin > $(wy_dir)/k.dis
	nm -n $(wy_dir)/kernels.o > $(wy_dir)/k.syms
	python3 -B tests/test_delta_wy.py --sm86 $(wy_dir)

.PHONY: test-pdl
$(BUILD)/libpdl_test.so: tests/native_pdl_test.asm host_pdl.inc pdl_whitelist.inc | $(BUILD)
	nasm -Werror -f elf64 -I./ $< -o $(BUILD)/native_pdl_test.o
	ld -shared -Bsymbolic -z noexecstack -o $@ $(BUILD)/native_pdl_test.o

test-pdl: $(BUILD)/libpdl_test.so tests/test_pdl_bake.py
	python3 -B tests/test_pdl_bake.py $(BUILD)/libpdl_test.so

# GPU checks (need a GPU, so not in CI). Build with the same SASS_DEFINES as the target, e.g.
#   make SASS_DEFINES=-DSASS_SM120 test-mtp MODEL=qwen4.gguf PLE=qwen4-ple.gguf GPU=0
# test-mtp checks MTP against --no-mtp on Qwen4 (SM86 or SM120).
# GSQ is opt-in: test the actual speculative path, not two trunk-only runs.
GPU ?= 0
.PHONY: test-mtp test-long-prefill test-max-seq-hint
test-mtp: $(BUILD)/qwen35
	python3 tests/test_mtp.py $(BUILD)/qwen35 "$(MODEL)" "$(PLE)" --gpu $(GPU) $(if $(filter -DGSQ_MMQ,$(SASS_DEFINES)),--gsq)
test-long-prefill: $(BUILD)/qwen35
	python3 tests/test_long_prefill.py $(BUILD)/qwen35 "$(MODEL)" --gpu $(GPU) $(if $(PLE),--ple-gguf "$(PLE)")
test-max-seq-hint: $(BUILD)/qwen35
	python3 tests/test_max_seq_hint.py $(BUILD)/qwen35 "$(MODEL)" --gpu $(GPU) $(if $(PLE),--ple-gguf "$(PLE)")

.PHONY: test-resident-top2
test-resident-top2: top2_dir = $(BUILD)/top2
test-resident-top2:
	$(MAKE) BUILD=$(top2_dir) SASS_DEFINES=-DRESIDENT_TOP2 verify
	nm -n $(top2_dir)/kernels.o > $(top2_dir)/syms
	python3 -B tests/test_resident_top2.py $(top2_dir)

.PHONY: test-batch-head
test-batch-head: test_dir = $(BUILD)/batch-head
test-batch-head:
	$(MAKE) BUILD=$(test_dir) SASS_DEFINES="-DQ4_MIXED -DQ4_BATCH_HEAD" $(test_dir)/kernels.o
	python3 -B tests/check_batch_head.py $(test_dir)

.PHONY: test-gpu-sample
test-gpu-sample: sample_dir = $(BUILD)/gpu-sample
test-gpu-sample: $(BUILD)/math.o
	$(MAKE) BUILD=$(sample_dir) SASS_DEFINES=-DGPU_SAMPLE $(sample_dir)/kernels.o
	python3 -B tests/test_gpu_sample.py --object $(sample_dir)/kernels.o
	nasm $(ASMFLAGS) -DGPU_SAMPLE -Werror -f elf64 -I./ -o $(sample_dir)/fallback.o tests/test_sample_fallback.asm
	ld -z noexecstack -o $(sample_dir)/fallback $(sample_dir)/fallback.o $(BUILD)/math.o
	$(sample_dir)/fallback

$(BUILD)/slot-wide: tests/slot_wide.asm tests/wide_park_fixture.inc $(BUILD)/qwen35
	$(ASM) -o $@.o $<
	ld -static -nostdlib -z noexecstack -e check_slot_wide -o $@ $@.o \
	    --wrap=gpu_alloc --wrap=gpu_submit_compute --wrap=gpu_wait_u64 \
	    $(if $(filter -DQ4_BATCH_WIDE,$(SASS_DEFINES)),--wrap=sb_plan) \
	    $(filter-out $(BUILD)/main.o,$(OBJS)) $(BUILD)/scheduler.o

test-decode-checks: test-wide-plan
.PHONY: test-wide-plan
test-wide-plan:
	$(MAKE) BUILD=$(BUILD)/wide SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP -DQ4_BATCH_WIDE" $(BUILD)/wide/slot-wide
	python3 -B tests/test_slot_wide.py $(BUILD)/wide/slot-wide
