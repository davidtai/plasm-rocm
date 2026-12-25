# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT      := ../../../../..
NASM      ?= nasm
CC        ?= gcc
PYTHON    ?= python3
LLVM      ?= /opt/rocm/llvm/bin
MC        := $(LLVM)/llvm-mc
LLD       := $(LLVM)/ld.lld
OBJDUMP   := $(LLVM)/llvm-objdump
AMDGPU    := $(ROOT)/toolchain/verify/amdgpu.py
TRANSLATE := $(ROOT)/arch/gfx1151/translate/plasm_isa.py
MKBLOB    := $(ROOT)/arch/gfx1151/tools/mkblob.py

INC_GPU   := -I. -I$(ROOT)/toolchain/isa -I$(ROOT)/serving/stq
CFLAGS    := -O2 -Wall -Wextra -Werror -std=c11

TRANS_KERNELS := \
	k_dsv41_had128_suh_batch \
	k_dsv41_pf_glue

WMMA_KERNELS := \
	k_stq_spec1_n96_wmma_pf \
	k_stq_pair1_wmma_moe_gu \
	k_stq_pair1_wmma_moe_dn

ALL_KERNELS := $(TRANS_KERNELS) $(WMMA_KERNELS)

BUILD      := build
GFX12_BINS := $(patsubst %,$(BUILD)/gfx1201/%.bin,$(ALL_KERNELS))
GFX11_BINS := $(patsubst %,$(BUILD)/gfx1151/%.bin,$(ALL_KERNELS))

.PHONY: all gfx1201 gfx1151 verify-gfx1201 verify-gfx1151 oracle clean

all: gfx1201

gfx1201: $(GFX12_BINS) $(BUILD)/test_dsv41_pf_gfx1201

gfx1151: $(GFX11_BINS) $(BUILD)/test_dsv41_pf_gfx1151

$(BUILD) $(BUILD)/gfx1201 $(BUILD)/gfx1151 $(BUILD)/work:
	mkdir -p $@

$(BUILD)/gfx1201/%.bin: %.asm dsv41_pf_isa.inc $(ROOT)/serving/stq/stq_isa.inc $(ROOT)/serving/stq/stq_tables.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)/gfx1201
	$(NASM) -Wall -Werror $(INC_GPU) -f bin $< -o $@

verify-gfx1201: $(GFX12_BINS)
	@for k in $(ALL_KERNELS); do \
		out=$$($(PYTHON) $(AMDGPU) --arch gfx1201 --skip-desc 256 --objdump $(OBJDUMP) $(BUILD)/gfx1201/$$k.bin) || exit 1; \
		printf '%s\n' "$$out" | tail -n 1; \
	done

# Auto-translate non-WMMA kernels gfx1201 -> gfx1151/*.s and assemble/pack
$(patsubst %,$(BUILD)/gfx1151/%.bin,$(TRANS_KERNELS)): $(BUILD)/gfx1151/%.bin: $(BUILD)/gfx1201/%.bin | $(BUILD)/gfx1151 $(BUILD)/work
	@w=$(BUILD)/work/$*; mkdir -p gfx1151 $$w && \
	$(PYTHON) -I $(TRANSLATE) split $< $$w/k.code $$w/k.desc.json && \
	printf '.text\n.p2align 8\nplasm_kernel:\n.incbin "%s"\n' "$$w/k.code" > $$w/k.wrap.s && \
	$(MC) -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize32 -filetype=obj $$w/k.wrap.s -o $$w/k.wrap.o && \
	$(OBJDUMP) -d --mcpu=gfx1201 --mattr=+wavefrontsize32 $$w/k.wrap.o > $$w/k.gfx12.dis && \
	$(PYTHON) -I $(TRANSLATE) rtsrc $$w/k.gfx12.dis $$w/k.desc.json $$w/k.rt.s && \
	$(MC) -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize32 -filetype=obj $$w/k.rt.s -o $$w/k.rt.o && \
	$(PYTHON) -I $(TRANSLATE) elftext $$w/k.rt.o $$w/k.rt.code && \
	$(PYTHON) -I $(TRANSLATE) cmp $$w/k.code $$w/k.rt.code $$w/k.gfx12.dis && \
	$(PYTHON) -I $(TRANSLATE) translate dsv41_pf/$* $$w/k.gfx12.dis $$w/k.desc.json gfx1151/$*.s $$w/report.json && \
	! grep -q HAND-REWRITE gfx1151/$*.s && \
	$(MC) -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj gfx1151/$*.s -o $$w/k.gfx11.o && \
	$(PYTHON) -I $(TRANSLATE) elftext $$w/k.gfx11.o $$w/k.gfx11.code && \
	$(PYTHON) -I $(TRANSLATE) pack $$w/k.gfx11.code $$w/k.desc.json $$w/report.json $@ && \
	$(PYTHON) -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]); b=p.read_bytes(); c=b[256:]; n=next((i for i in range(len(c),0,-4) if c[i-4:i]!=b"\x00\x00\x9f\xbf"),0); p.write_bytes(b[:256]+c[:n])' $@ && \
	$(OBJDUMP) -d --mcpu=gfx1151 --mattr=+wavefrontsize32 $$w/k.gfx11.o > $$w/k.gfx11.dis && \
	$(PYTHON) -I $(TRANSLATE) verify $$w/k.gfx11.dis gfx1151/$*.s $$(stat -c %s $$w/k.gfx11.code)

# Assemble native gfx1151 WMMA kernels directly with llvm-mc + ld.lld + mkblob.py
$(patsubst %,$(BUILD)/gfx1151/%.bin,$(WMMA_KERNELS)): $(BUILD)/gfx1151/%.bin: gfx1151/%.s | $(BUILD)/gfx1151 $(BUILD)/work
	@w=$(BUILD)/work/$*; mkdir -p $$w && \
	$(MC) -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj $< -o $$w/k.o && \
	$(LLD) -shared $$w/k.o -o $$w/k.so && \
	$(OBJDUMP) -d --mcpu=gfx1151 --mattr=+wavefrontsize32 $$w/k.so > $$w/k.dis && \
	! grep -qiE 'invalid|<unknown>' $$w/k.dis && \
	$(PYTHON) -I $(MKBLOB) $$w/k.so $* $@

verify-gfx1151: $(GFX11_BINS)
	@for k in $(ALL_KERNELS); do \
		out=$$($(PYTHON) $(AMDGPU) --arch gfx1151 --skip-desc 256 --objdump $(OBJDUMP) $(BUILD)/gfx1151/$$k.bin) || exit 1; \
		printf '%s\n' "$$out" | tail -n 1; \
	done
	@echo "GFX1151_VERIFY_OK: all 5 DeepSeek-V4.1 prefill kernels verified (0 invalid)"

$(BUILD)/kfd_gfx1201.o: $(ROOT)/arch/gfx1201/runtime/kfd.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)/gfx1201
	$(NASM) -I$(ROOT)/arch/gfx1201/runtime/ -I$(ROOT)/tools/prof/ -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_gfx1151.o: $(ROOT)/arch/gfx1151/runtime/kfd.asm $(ROOT)/arch/gfx1151/runtime/kfd_consts.inc | $(BUILD)/gfx1151
	$(NASM) -I$(ROOT)/arch/gfx1151/runtime/ -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/test_dsv41_pf_gfx1201: test_dsv41_pf_kernels.c $(BUILD)/kfd_gfx1201.o
	$(CC) $(CFLAGS) -no-pie -DDSV41_ARCH_GFX1201 $< $(BUILD)/kfd_gfx1201.o -lm -o $@

$(BUILD)/test_dsv41_pf_gfx1151: test_dsv41_pf_kernels.c $(BUILD)/kfd_gfx1151.o
	$(CC) $(CFLAGS) -no-pie $< $(BUILD)/kfd_gfx1151.o -lm -o $@

oracle: | $(BUILD)
	$(PYTHON) test_dsv41_pf_oracle.py --out $(BUILD)/oracle_pf.bin

clean:
	rm -rf $(BUILD)
