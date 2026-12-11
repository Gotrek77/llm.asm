BASE := ../dense
SHARED := ../../../../shared
BUILD := build
ASM := nasm $(ASMFLAGS) $(SASS_DEFINES) -Werror -f elf64 -I./ -I$(BUILD)/ -I../../../runtime/http-server/ -I$(BASE)/ -I$(SHARED)/
DISASM ?= nvdisasm
OBJS := $(addprefix $(BUILD)/,main.o kernels.o nvrm.o math.o syscalls.o tokenizer.o pretok.o)
.PHONY: all verify verify-sm120 test-qmd5 clean FORCE
all: $(BUILD)/qwen35
clean:
	rm -rf $(BUILD)
$(BUILD):
	mkdir -p $@
# Rebuild everything that depends on the ISA when SASS_DEFINES (e.g. -DSASS_SM120) changes.
$(BUILD)/sass.flags: FORCE | $(BUILD)
	@echo '$(SASS_DEFINES)' | cmp -s - $@ || echo '$(SASS_DEFINES)' > $@
$(BUILD)/main.o: $(BUILD)/sass.flags
$(BUILD)/kernels.o: $(BUILD)/sass.flags
$(BUILD)/nvrm.o: $(BUILD)/sass.flags $(BASE)/qmd_v5_table.inc
$(BUILD)/main.o: main.asm $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/q8_imma.inc: base_kernels/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]+:/) print "KERNEL_ENTRY" }' $< > $@
$(BUILD)/decode_quant.inc: base_kernels/kernels_q4k_dp4a_sm86.asm Makefile | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]+:/) print "KERNEL_ENTRY" } /^%endmacro/ { macro = 0 }' $< > $@
$(BUILD)/kernels.o: kernels.asm $(BUILD)/decode_quant.inc kernels_dp4a.asm $(BUILD)/q8_imma.inc kernels_decode.asm kernels_prefill.asm kernels_attention.asm kernels_qwen4.asm kernels_mtp_pair.asm sass_qwen35_ext.inc $(BASE)/sass_sm86.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/nvrm.o: $(BASE)/nvrm.asm $(BASE)/nvrm_consts.inc | $(BUILD)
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
verify: $(BUILD)/qwen35
	objcopy -O binary -j .rodata $(BUILD)/kernels.o $(BUILD)/sm86.bin
	$(DISASM) -b SM86 $(BUILD)/sm86.bin >$(BUILD)/sm86.dis
	python3 tests/verify_sass.py $(BUILD)/sm86.bin $(BUILD)/sm86.dis
	! readelf -l $(BUILD)/qwen35 | grep INTERP
	wc -c $(BUILD)/sm86.bin $(BUILD)/qwen35
# SM120 QMD v05 conversion, offline: make test-qmd5
test-qmd5:
	$(MAKE) BUILD=build/sm120 SASS_DEFINES=-DSASS_SM120 build/sm120/nvrm.o
	$(ASM) -DSASS_SM120 -o build/sm120/test_qmd5.o test_qmd5.asm
	ld -static -nostdlib -z noexecstack -o build/sm120/test_qmd5 build/sm120/test_qmd5.o build/sm120/nvrm.o
	build/sm120/test_qmd5
# Offline SM120 gates (no GPU): encodings against the SM86 build, fixed latencies, scoreboards.
verify-sm120:
	$(MAKE) BUILD=build/sm86 build/sm86/kernels.o
	$(MAKE) BUILD=build/sm120 SASS_DEFINES=-DSASS_SM120 build/sm120/kernels.o
	python3 -B $(BASE)/check_sm120.py encodings build/sm86/kernels.o build/sm120/kernels.o
	python3 -B $(BASE)/check_sm120.py latency build/sm120/kernels.o
	python3 -B $(BASE)/audit_sass.py build/sm120/kernels.o build/sm120/kernels.o --sm120
