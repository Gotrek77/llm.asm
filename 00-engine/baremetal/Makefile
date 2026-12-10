SHELL := /bin/bash
export TMPDIR := $(CURDIR)/build

TARGET ?= nvidia-ga10x
include ../targets/$(TARGET).mk

# Ada (AD10x) shares the Ampere driver sources; only its PCI table lives in drivers/nvidia_ad10x.
GPU_DRIVER_SRC ?= $(GPU_DRIVER)
GSP_CHIP ?= GA102
TARGET_DEFINES := $(filter -DGPU_TARGET_%,$(BAREMETAL_DEFINES))
DRV_DIR := drivers/$(GPU_DRIVER_SRC)
# SASS kernel pack directory; Ada (sm89) runs the binary-compatible sm86 pack.
KERNEL_DIR := $(or $(GPU_KERNEL_DIR),$(GPU_ISA))
GPU := r610_rpc radix3 vbios_fwsec gmmu_v2
OBJECTS := $(addprefix build/,$(addsuffix .o,$(GPU)))
FIRMWARE ?= $(GSP_FIRMWARE)
MODEL ?= /mnt/ssd/models/qwen3-0.6b/asm-q8_0/qwen3-0.6b-q8_0-fp16s.asmbin
GGUF ?=
ISO_OUT ?= build/llm-asm-$(TARGET).iso
NVIDIA ?= build/open-gpu-kernel-modules-610.43.02

.PHONY: all qwen35-efi iso media boot verify test-net clean fuzz fuzz-replay

all: build/BOOTX64.EFI build/libgpu.so

build:
	mkdir -p $@

build/manifest.inc: tests/fixtures.py $(MODEL) $(FIRMWARE) | build
	python3 $< "$(MODEL)" "$(FIRMWARE)"

# Stamp so that switching TARGET (GA102 <-> AD102 bindata) regenerates the blobs and the EFI.
build/.gsp-chip-$(GSP_CHIP): | build
	rm -f build/.gsp-chip-*
	touch $@

build/ga102_blobs.inc: tests/extract_ga102_blobs.py build/.gsp-chip-$(GSP_CHIP) | build
	python3 $< "$(NVIDIA)" $@ $(GSP_CHIP)

NET_DEPS := $(wildcard hal/*.inc drivers/net_*/*.inc net/*.inc)
OS_DEPS := $(wildcard os/*.inc)

.PHONY: build/nasm.flags.force
build/nasm.flags: build/nasm.flags.force | build
	@printf '%s\n' '$(NASMFLAGS)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

build/BOOTX64.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* drivers/$(GPU_DRIVER)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc build/nasm.flags
	nasm -Wall -Werror $(TARGET_DEFINES) $(NASMFLAGS) -f bin $< -o $@

qwen35/build/qwen35_bm.bin: qwen35/bm_qwen35_main.asm qwen35/bm_qwen35.ld $(wildcard ../kernels/$(KERNEL_DIR)/qwen35-moe/*.asm ../kernels/$(KERNEL_DIR)/qwen35-moe/*.inc)
	$(MAKE) -C qwen35 GPU_ISA=$(KERNEL_DIR)

build/BOOTX64_QWEN35.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* drivers/$(GPU_DRIVER)/* tests/*.inc) $(NET_DEPS) $(OS_DEPS) qwen35/build/qwen35_bm.bin build/manifest.inc build/ga102_blobs.inc build/nasm.flags
	nasm -Wall -Werror $(BAREMETAL_DEFINES) $(NASMFLAGS) -f bin $< -o $@

qwen35-efi: build/BOOTX64_QWEN35.EFI

iso: build/BOOTX64_QWEN35.EFI
	@if [ -z "$(GGUF)" ]; then echo "Usage: make iso GGUF=/path/to/model.gguf [PLE_GGUF=/path/to/ple.gguf] [TARGET=nvidia-ga10x] [ISO_OUT=out.iso]"; exit 1; fi
	bash qwen35/pack_iso.sh "$(GGUF)" "$(ISO_OUT)" build/BOOTX64_QWEN35.EFI build/GSP.DAT "$(PLE_GGUF)"

# TARGET_DEFINES selects the target's GSP signature section in radix3.asm; the chip stamp
# rebuilds these objects when TARGET switches between GA102 and AD102.
build/%.o: $(DRV_DIR)/%.asm $(DRV_DIR)/r610_structs.inc build/.gsp-chip-$(GSP_CHIP) | build
	nasm -Wall -Werror $(TARGET_DEFINES) -f elf64 $< -o $@

build/libgpu.so: $(OBJECTS)
	ld -shared -z noexecstack -o $@ $^

media: build/BOOTX64.EFI
	bash tests/media.sh

boot: media
	python3 tests/boot.py iso
	python3 tests/boot.py img
	python3 tests/boot.py img reboot
	python3 tests/boot.py img corrupt

build/native: tests/native.asm tests/shared.inc crc32.inc $(OBJECTS)
	nasm -Wall -Werror -f elf64 $< -o build/native.o
	ld -z noexecstack -o $@ build/native.o $(OBJECTS)

build/test_tiny_c: tests/native_tiny_c.asm os/tiny_c.inc os/tiny_c_state.inc | build
	nasm -Werror -f elf64 $< -o build/native_tiny_c.o
	ld -z noexecstack -o $@ build/native_tiny_c.o

build/native_http_sec: tests/native_http_sec.asm net/http_openai.inc net/net_data.inc net/tcp_layout.inc net/web_ui.inc hal/net_layout.inc state.inc os/tiny_c_state.inc build/nasm.flags | build
	nasm -Werror $(NASMFLAGS) -f elf64 $< -o build/native_http_sec.o
	ld -z noexecstack -o $@ build/native_http_sec.o

build/test_rtl8168h: tests/native_rtl8168h.asm $(NET_DEPS) | build
	nasm -Werror -f elf64 $< -o build/native_rtl8168h.o
	ld -z noexecstack -o $@ build/native_rtl8168h.o

test-net: build/test_rtl8168h
	$<

verify: build/libgpu.so build/native build/test_tiny_c build/native_http_sec test-net
	build/native "$(FIRMWARE)"
	PYTHONDONTWRITEBYTECODE=1 python3 tests/verify.py "$(FIRMWARE)" "$(NVIDIA)" "$(TARGET)"
	PYTHONDONTWRITEBYTECODE=1 python3 tests/test_tiny_c.py build/test_tiny_c
	PYTHONDONTWRITEBYTECODE=1 python3 tests/test_http_security.py build/native_http_sec

# ---- Parser fuzzers (host libFuzzer; see tests/fuzz/README.md) ------------------
# Build the REAL HTTP and DHCP parsers host-side and drive them with a PROT_NONE guard-page
# oracle. `fuzz-replay` is the deterministic CI gate (committed corpus must run clean);
# `fuzz` adds a short bounded libFuzzer run. Both need clang; neither needs a model.
FUZZ_CC      ?= clang
FUZZ_DIR     := tests/fuzz
FUZZ_SECONDS ?= 30
HTTP_FUZZ_DEPS := net/http_openai.inc net/net_data.inc net/tcp_layout.inc net/web_ui.inc state.inc os/tiny_c_state.inc
DHCP_FUZZ_DEPS := net/udp_dhcp.inc

build/http_shim.o: $(FUZZ_DIR)/http_shim.asm $(HTTP_FUZZ_DEPS) | build
	nasm -Werror $(NASMFLAGS) -f elf64 -I. $< -o $@
build/dhcp_shim.o: $(FUZZ_DIR)/dhcp_shim.asm $(DHCP_FUZZ_DEPS) | build
	nasm -Werror $(NASMFLAGS) -f elf64 -I. $< -o $@

build/replay_http: $(FUZZ_DIR)/fuzz_http.c build/http_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -DREPLAY_MAIN -fsanitize=address -I$(FUZZ_DIR) $< build/http_shim.o -Wl,-z,noexecstack -o $@
build/replay_json: $(FUZZ_DIR)/fuzz_json.c build/http_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -DREPLAY_MAIN -fsanitize=address -I$(FUZZ_DIR) $< build/http_shim.o -Wl,-z,noexecstack -o $@
build/replay_dhcp: $(FUZZ_DIR)/fuzz_dhcp.c build/dhcp_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -DREPLAY_MAIN -fsanitize=address -I$(FUZZ_DIR) $< build/dhcp_shim.o -Wl,-z,noexecstack -o $@
build/fuzz_selftest: $(FUZZ_DIR)/fuzz_selftest.c $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -I$(FUZZ_DIR) $< -o $@

fuzz-replay: build/fuzz_selftest build/replay_http build/replay_json build/replay_dhcp
	./build/fuzz_selftest
	./build/replay_http $(FUZZ_DIR)/corpus/http/*
	./build/replay_json $(FUZZ_DIR)/corpus/json/*
	./build/replay_dhcp $(FUZZ_DIR)/corpus/dhcp/*

build/fuzz_http: $(FUZZ_DIR)/fuzz_http.c build/http_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -fsanitize=fuzzer,address -I$(FUZZ_DIR) $< build/http_shim.o -Wl,-z,noexecstack -o $@
build/fuzz_json: $(FUZZ_DIR)/fuzz_json.c build/http_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -fsanitize=fuzzer,address -I$(FUZZ_DIR) $< build/http_shim.o -Wl,-z,noexecstack -o $@
build/fuzz_dhcp: $(FUZZ_DIR)/fuzz_dhcp.c build/dhcp_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -fsanitize=fuzzer,address -I$(FUZZ_DIR) $< build/dhcp_shim.o -Wl,-z,noexecstack -o $@

# Fuzz into a scratch copy so the committed corpus stays pristine.
fuzz: build/fuzz_http build/fuzz_json build/fuzz_dhcp
	rm -rf build/corpus && cp -r $(FUZZ_DIR)/corpus build/corpus
	./build/fuzz_http -max_total_time=$(FUZZ_SECONDS) -max_len=24576 -dict=$(FUZZ_DIR)/http.dict build/corpus/http
	./build/fuzz_json -max_total_time=$(FUZZ_SECONDS) -max_len=24576 -dict=$(FUZZ_DIR)/json.dict build/corpus/json
	./build/fuzz_dhcp -max_total_time=$(FUZZ_SECONDS) -max_len=1200  -dict=$(FUZZ_DIR)/dhcp.dict build/corpus/dhcp

clean:
	rm -rf build
	$(MAKE) -C qwen35 clean
