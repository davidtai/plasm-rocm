# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1201/runtime/ -I../muse_glimmer/kernels/
BUILD := build
CLI_MAX_SEQ ?= 131072
CB_MAX_SEQ ?= 32768
CB_MAX_SLOTS ?= 8
OBJDUMP ?= $(if $(wildcard /opt/rocm/llvm/bin/llvm-objdump),/opt/rocm/llvm/bin/llvm-objdump,$(if $(wildcard /usr/lib/llvm-21/bin/llvm-objdump),/usr/lib/llvm-21/bin/llvm-objdump,$(shell command -v llvm-objdump-21 || command -v llvm-objdump)))

KERNELS := k_rmsnorm_q8 k_attn_res_mix k_loop_ctrl_down k_loop_ctrl_apply \
           k_sconv4 k_sconv4_commit k_qkvr_prep k_gemv_q8_fast k_gemv_small \
           k_attn_dec_s1 k_attn_dec_s2 k_router_ik k_router_dedup_ik \
           k_moe_gu_nvfp4_b8_sr k_moe_dn_nvfp4_b8_sr k_moe_gu_q5k_b8_sr k_moe_dn_q8_b8_sr \
           k_moe_group_tokens k_moe_gu_nvfp4_pf k_moe_dn_nvfp4_pf \
           k_moe_gu_q5k_pf k_moe_dn_q8_pf k_moe_reduce \
           k_lmhead_q8_full k_argmax_partials \
           k_head_screen_2bit_ik k_head_pick_toph_ik k_head_verify_q8_ik \
           k_q8_wmma_pf_v2 k_attn_wmma_pf k_logit_sample k_copy_f32 k_add_f32 \
           k_dspark_ctx_mix k_dspark_rope_kv k_dspark_attn k_dspark_swiglu \
           k_dspark_rnn_step k_dspark_markov_logits \
           k_df2_concat_q8 k_df2_dyn_conv_q8 k_df2_qk_rope_kv \
           k_df2_noncausal_gqa_q8 k_df2_swiglu_q8 k_df2_topk16_s1 k_df2_topk16_s2 \
           k_embed_toks k_attn_wmma_pf_i8 k_q8_wmma_b16_i8 k_head_screen_2bit_ik_i8 \
           k_qkvr_prep_kv8 k_attn_dec_s1_kv8 k_attn_wmma_pf_kv8 k_attn_wmma_pf_i8_kv8
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

CLI_DEFS := -DIK_MAX_SEQ=$(CLI_MAX_SEQ) -DIK_MAX_SLOTS=1 $(EXTRA_DEFS)
CB_DEFS := -DIK_MAX_SEQ=$(CB_MAX_SEQ) -DIK_MAX_SLOTS=$(CB_MAX_SLOTS) -DSERVE_CB $(EXTRA_DEFS)
HOST_FLAGS := $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64

.PHONY: all serve kernels verify-kernels verify clean

all: $(BUILD)/inkling2_kfd $(BUILD)/inkling2_kfd_cb

serve: $(BUILD)/inkling2_kfd_cb

kernels: $(KERNEL_BINS)

$(BUILD):
	mkdir -p $@

KDEFS_STAMP := $(BUILD)/.kdefs.stamp
DEFS_STAMP := $(BUILD)/.defs.stamp
ALL_DEFS := $(CLI_DEFS) | $(CB_DEFS)
ifneq ($(strip $(KDEFS)),$(strip $(shell cat $(KDEFS_STAMP) 2>/dev/null)))
.PHONY: $(KDEFS_STAMP)
endif
ifneq ($(strip $(ALL_DEFS)),$(strip $(shell cat $(DEFS_STAMP) 2>/dev/null)))
.PHONY: $(DEFS_STAMP)
endif
$(KDEFS_STAMP): | $(BUILD)
	@printf '%s\n' '$(KDEFS)' > $@
$(DEFS_STAMP): | $(BUILD)
	@printf '%s\n' '$(ALL_DEFS)' > $@

$(BUILD)/%.bin: kernels/%.asm $(wildcard kernels/*.inc) inkling2_consts.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc $(KDEFS_STAMP) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror $(KDEFS) -I . -I kernels -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx1201/runtime/kfd.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1201/runtime -f elf64 $< -o $@

$(BUILD)/sample_inkling2.o: sample_inkling2.asm | $(BUILD)
	nasm $(HOST_FLAGS) $< -o $@

$(BUILD)/gguf_inkling2_cli.o: gguf_inkling2.asm inkling2_consts.inc lmh_screen_q8.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(HOST_FLAGS) $(CLI_DEFS) $< -o $@

$(BUILD)/gguf_inkling2_cb.o: gguf_inkling2.asm inkling2_consts.inc lmh_screen_q8.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(HOST_FLAGS) $(CB_DEFS) $< -o $@

$(BUILD)/gguf_dspark_cli.o: gguf_dspark.asm inkling2_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(HOST_FLAGS) $(CLI_DEFS) $< -o $@

$(BUILD)/gguf_dspark_cb.o: gguf_dspark.asm inkling2_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(HOST_FLAGS) $(CB_DEFS) $< -o $@

$(BUILD)/gguf_dflash2_cli.o: gguf_dflash2.asm inkling2_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(HOST_FLAGS) $(CLI_DEFS) $< -o $@

$(BUILD)/gguf_dflash2_cb.o: gguf_dflash2.asm inkling2_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(HOST_FLAGS) $(CB_DEFS) $< -o $@

$(BUILD)/main_cli.o: main.asm inkling2_consts.inc kernel_abi.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/model_paths.inc $(KERNEL_BINS) $(DEFS_STAMP) | $(BUILD)
	nasm $(HOST_FLAGS) $(CLI_DEFS) $< -o $@

$(BUILD)/main_cb.o: main.asm inkling2_consts.inc kernel_abi.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/model_paths.inc $(KERNEL_BINS) $(DEFS_STAMP) | $(BUILD)
	nasm $(HOST_FLAGS) $(CB_DEFS) $< -o $@

$(BUILD)/inkling2_kfd: $(BUILD)/main_cli.o $(BUILD)/gguf_inkling2_cli.o $(BUILD)/gguf_dspark_cli.o $(BUILD)/gguf_dflash2_cli.o $(BUILD)/sample_inkling2.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

$(BUILD)/inkling2_kfd_cb: $(BUILD)/main_cb.o $(BUILD)/gguf_inkling2_cb.o $(BUILD)/gguf_dspark_cb.o $(BUILD)/gguf_dflash2_cb.o $(BUILD)/sample_inkling2.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify-kernels: $(KERNEL_BINS)
	@for k in $(KERNELS); do \
		out=$$(python3 $(ROOT)/toolchain/verify/amdgpu.py --objdump "$(OBJDUMP)" --skip-desc 256 $(BUILD)/$$k.bin) || exit 1; \
		printf '%s\n' "$$out" | tail -n 1; \
	done

verify: verify-kernels $(BUILD)/inkling2_kfd $(BUILD)/inkling2_kfd_cb
	! readelf -lW $(BUILD)/inkling2_kfd | grep -q INTERP
	readelf -lW $(BUILD)/inkling2_kfd | grep 'GNU_STACK.* RW '
	! readelf -lW $(BUILD)/inkling2_kfd_cb | grep -q INTERP
	readelf -lW $(BUILD)/inkling2_kfd_cb | grep 'GNU_STACK.* RW '

clean:
	rm -rf $(BUILD)
