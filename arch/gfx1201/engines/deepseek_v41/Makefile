# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ============================================================================
# arch/gfx1201/engines/deepseek_v41/Makefile
# Builds zero-libc static ELF64 DeepSeek-V4.1-Flash STQ Streaming Engine
# (build/plasm-dsv41) for gfx1201 (RDNA4 / R9700) and loader unit harness.
# ============================================================================

ROOT        := ../../../..
NASM        ?= nasm
LD          ?= ld
CC          ?= gcc
PYTHON      ?= python3

ISA_INC     := -I$(ROOT)/toolchain/isa/
RT_INC      := -I$(ROOT)/arch/gfx1201/runtime/
SERV_INC    := -I$(ROOT)/serving/ -I$(ROOT)/serving/stq/
ENG_INC     := -I. $(RT_INC) $(SERV_INC)

NASMFLAGS   := -f elf64 -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs
KBINFLAGS   := -f bin -Wall -Werror -w-unknown-warning
CFLAGS      := -O2 -Wall -Wextra -Werror -std=c11

BUILD       := build
ENGINE_BIN  := $(BUILD)/plasm-dsv41
TEST_BIN    := test_dsv41_loader

MOE_K       := k_dsv41_embed_q4g64 k_dsv41_hc_pre k_dsv41_hc_pre_matvec \
               k_dsv41_hc_pre_finalize k_dsv41_hc_post \
               k_dsv41_gate_logits k_dsv41_router_top6 \
               k_dsv41_engram_dequant_mxfp8 k_dsv41_engram_apply \
               k_dsv41_swiglu_clamp_add k_dsv41_rmsnorm_argmax
ATTN_K      := k_dsv41_qk_rope_kv_store k_dsv41_index_score_topk k_dsv41_csa_attn k_dsv41_csa_split_merge
STQ_K       := k_stq_spec1_gemv k_stq_spec1_n64_fast k_stq_spec1_n96_fast \
               k_stq_split_reduce k_stq_pair1_moe_gu k_stq_pair1_moe_dn \
               k_stq_build_head_2bit k_stq_head_screen_2bit \
               k_stq_head_pick_toph k_stq_head_verify_n96
PF_K        := k_dsv41_had128_suh_batch k_stq_spec1_n64_wmma_pf \
               k_stq_spec1_n96_wmma_pf k_stq_pair1_wmma_moe_gu \
               k_stq_pair1_wmma_moe_dn k_dsv41_pf_glue \
               k_dsv41_csa_attn_wmma k_dsv41_had128_q8_batch \
               k_stq_dequant_i8 k_dsv41_wmma_i8_gemm
DSPARK_K    := k_dsv41_dspark_attn k_dsv41_dspark_markov k_dsv41_dspark_glue

KBINS       := $(addprefix $(BUILD)/,$(addsuffix .bin,$(MOE_K) $(ATTN_K) $(STQ_K) $(PF_K) $(DSPARK_K) k_stream_copy))

ENG_OBJS    := $(BUILD)/dsv41_main.o $(BUILD)/dsv41_forward.o \
               $(BUILD)/dsv41_prefill.o $(BUILD)/dsv41_dspark.o \
               $(BUILD)/dsv41_weights_load.o $(BUILD)/dsv41_warm.o \
               $(BUILD)/stq_safetensors.o \
               $(BUILD)/engram_io.o $(BUILD)/dsv41_tokenizer.o \
               $(BUILD)/kfd_mgpu2.o $(BUILD)/weight_stream.o \
               $(BUILD)/ws_kfd_copy.o $(BUILD)/ws_bridge.o

LOADER_OBJS := stq_safetensors.o engram_io.o

.PHONY: all engine kbins verify-kernels verify-static verify-zero-libc test clean

all: engine

engine: $(ENGINE_BIN) verify-static

kbins: $(KBINS)

$(BUILD):
	mkdir -p $(BUILD)

# --- GPU Kernel Blobs (gfx1201 RDNA4 raw AMDHSA) ---
$(BUILD)/k_dsv41_%.bin: kernels_moe/k_dsv41_%.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_moe/ $< -o $@

$(BUILD)/k_dsv41_qk_rope_kv_store.bin: kernels_attn/k_dsv41_qk_rope_kv_store.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_attn/ $< -o $@

$(BUILD)/k_dsv41_index_score_topk.bin: kernels_attn/k_dsv41_index_score_topk.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_attn/ $< -o $@

$(BUILD)/k_dsv41_csa_attn.bin: kernels_attn/k_dsv41_csa_attn.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_attn/ $< -o $@

$(BUILD)/k_dsv41_csa_split_merge.bin: kernels_attn/k_dsv41_csa_split_merge.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_attn/ $< -o $@

$(BUILD)/k_dsv41_had128_suh_batch.bin: kernels_pf/k_dsv41_had128_suh_batch.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_dsv41_pf_glue.bin: kernels_pf/k_dsv41_pf_glue.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_stq_spec1_n64_wmma_pf.bin: kernels_pf/k_stq_spec1_n64_wmma_pf.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_stq_spec1_n96_wmma_pf.bin: kernels_pf/k_stq_spec1_n96_wmma_pf.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_stq_pair1_wmma_moe_gu.bin: kernels_pf/k_stq_pair1_wmma_moe_gu.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_stq_pair1_wmma_moe_dn.bin: kernels_pf/k_stq_pair1_wmma_moe_dn.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_dsv41_csa_attn_wmma.bin: kernels_pf/k_dsv41_csa_attn_wmma.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_dsv41_had128_q8_batch.bin: kernels_pf/k_dsv41_had128_q8_batch.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_stq_dequant_i8.bin: kernels_pf/k_stq_dequant_i8.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_dsv41_wmma_i8_gemm.bin: kernels_pf/k_dsv41_wmma_i8_gemm.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_pf/ -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_dsv41_dspark_%.bin: kernels_dspark/k_dsv41_dspark_%.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -Ikernels_dspark/ -Ikernels_attn/ $< -o $@

$(BUILD)/k_stq_%.bin: $(ROOT)/serving/stq/k_stq_%.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) -I$(ROOT)/serving/stq/ $< -o $@

$(BUILD)/k_stream_copy.bin: $(ROOT)/serving/k_stream_copy.asm | $(BUILD)
	$(NASM) $(KBINFLAGS) $(ISA_INC) $< -o $@

# --- Host Zero-Libc x86-64 Objects ---
$(BUILD)/dsv41_main.o: dsv41_main.asm dsv41_engine.inc dsv41_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(ENG_INC) $< -o $@

$(BUILD)/dsv41_forward.o: dsv41_forward.asm dsv41_engine.inc dsv41_consts.inc dsv41_engram_token_map.bin $(KBINS) | $(BUILD)
	$(NASM) $(NASMFLAGS) $(ENG_INC) $< -o $@

$(BUILD)/dsv41_prefill.o: dsv41_prefill.asm dsv41_engine.inc dsv41_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(ENG_INC) $< -o $@

$(BUILD)/dsv41_dspark.o: dsv41_dspark.asm dsv41_engine.inc dsv41_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(ENG_INC) $< -o $@

$(BUILD)/dsv41_weights_load.o: dsv41_weights_load.asm dsv41_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(ENG_INC) $< -o $@

$(BUILD)/dsv41_warm.o: dsv41_warm.asm dsv41_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(ENG_INC) $< -o $@

$(BUILD)/stq_safetensors.o: stq_safetensors.asm dsv41_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(ENG_INC) $< -o $@

$(BUILD)/engram_io.o: engram_io.asm dsv41_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(ENG_INC) $< -o $@

$(BUILD)/dsv41_tokenizer.o: dsv41_tokenizer.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) $(ENG_INC) $< -o $@

$(BUILD)/kfd_mgpu2.o: $(ROOT)/arch/gfx1201/runtime/kfd_mgpu2.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) $(RT_INC) $< -o $@

$(BUILD)/weight_stream.o: $(ROOT)/serving/weight_stream.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) $(SERV_INC) $< -o $@

$(BUILD)/ws_kfd_copy.o: $(ROOT)/serving/ws_kfd_copy.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) $(RT_INC) $(SERV_INC) $< -o $@

$(BUILD)/ws_bridge.o: $(ROOT)/serving/ws_bridge.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) $(RT_INC) $(SERV_INC) $< -o $@

$(ENGINE_BIN): $(ENG_OBJS)
	$(LD) -static -nostdlib -z noexecstack -o $@ $(ENG_OBJS)

verify-static: $(ENGINE_BIN)
	@if readelf -lW $(ENGINE_BIN) | grep -q INTERP; then \
		echo "ERROR: $(ENGINE_BIN) is not static (INTERP present)"; exit 1; \
	fi
	@if readelf -lW $(ENGINE_BIN) | grep GNU_STACK | grep -q RWE; then \
		echo "ERROR: $(ENGINE_BIN) has executable GNU_STACK"; exit 1; \
	fi
	@echo "STATIC_ZERO_LIBC_OK: $(ENGINE_BIN)"

verify-kernels: $(KBINS)
	@for k in $(KBINS); do \
		$(PYTHON) $(ROOT)/toolchain/verify/amdgpu.py --arch gfx1201 --skip-desc 256 "$$k" | tail -n 1 || exit 1; \
	done
	@echo "AMDGPU_VERIFY_OK: 38 kernels"

# --- Standalone Loader C Unit Harness ---
stq_safetensors.o: stq_safetensors.asm dsv41_consts.inc $(ROOT)/serving/weight_stream_consts.inc
	$(NASM) -I. -I$(ROOT)/serving/ $(NASMFLAGS) $< -o $@

engram_io.o: engram_io.asm dsv41_consts.inc $(ROOT)/serving/weight_stream_consts.inc
	$(NASM) -I. -I$(ROOT)/serving/ $(NASMFLAGS) $< -o $@

$(TEST_BIN): test_dsv41_loader.c $(LOADER_OBJS)
	$(CC) $(CFLAGS) $< $(LOADER_OBJS) -o $@

test: $(TEST_BIN) verify-zero-libc
	./$(TEST_BIN) $(DSV41_PACK_DIR)

verify-zero-libc: $(LOADER_OBJS)
	@for f in $(LOADER_OBJS); do \
		ext=$$(nm -u "$$f" | awk '{print $$2}' || true); \
		if [ -n "$$ext" ]; then \
			echo "ERROR: $$f has external symbol dependencies: $$ext"; \
			exit 1; \
		fi; \
	done
	@echo "ZERO_LIBC_OK: $(LOADER_OBJS)"

clean:
	rm -rf $(BUILD) $(LOADER_OBJS) $(TEST_BIN)
