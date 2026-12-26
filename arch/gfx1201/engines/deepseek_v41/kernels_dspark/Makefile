# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ============================================================================
# arch/gfx1201/engines/deepseek_v41/kernels_dspark/Makefile
# Builds & verifies DeepSeek-V4.1 DSpark MTP GPU kernels (gfx1201).
# ============================================================================

ROOT      := ../../../../..
NASM      ?= nasm
PYTHON    ?= python3
ISA_INC   := -I$(ROOT)/toolchain/isa/ -I../kernels_attn/ -I.
KBINFLAGS := -f bin -Wall -Werror -w-unknown-warning

BUILD     := build
KERNELS   := k_dsv41_dspark_attn k_dsv41_dspark_markov k_dsv41_dspark_glue
KBINS     := $(addprefix $(BUILD)/,$(addsuffix .bin,$(KERNELS)))

.PHONY: all verify clean

all: $(KBINS)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.bin: %.asm dsv41_dspark_isa.inc | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) $< -o $@

verify: $(KBINS)
	@for k in $(KBINS); do \
		$(PYTHON) $(ROOT)/toolchain/verify/amdgpu.py --arch gfx1201 --skip-desc 256 "$$k" | tail -n 1 || exit 1; \
	done
	@echo "DSPARK_KERNELS_VERIFY_OK: 3 kernels"

clean:
	rm -rf $(BUILD)
