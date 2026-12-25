#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# arch/gfx1151/tools/build_inkling2.sh - build Plasm's Inkling-2-Mini engine for gfx1151 (Strix Halo).
# Builds both CLI (inkling2_kfd) and Continuous-Batching server (inkling2_kfd_cb).
set -euo pipefail
PORT="${PORT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
WORK="${WORK:-$PORT/arch/gfx1151/build}"
B="${B:-$WORK/engine_ik}"
NASM="${NASM:-nasm}"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
KBIN="${KBIN:-$WORK/isa_ik/bin}"
CLI_MAX_SEQ="${CLI_MAX_SEQ:-131072}"
CB_MAX_SEQ="${CB_MAX_SEQ:-32768}"
CB_MAX_SLOTS="${CB_MAX_SLOTS:-8}"

rm -rf "$B/inkling2"
mkdir -p "$B/inkling2/build"
cp "$PORT/arch/gfx1151/runtime/kfd_consts.inc" "$B/kfd_consts.inc"
cp "$PORT/arch/gfx1151/runtime/kfd.asm" "$B/kfd.asm"
cp "$PORT/arch/gfx1201/runtime/model_paths.inc" "$B/model_paths.inc"
cp "$PORT"/arch/gfx1201/engines/inkling2/*.asm "$PORT"/arch/gfx1201/engines/inkling2/*.inc "$B/inkling2/"

cd "$B/inkling2"
# Assemble native gfx1151 WMMA kernels directly with llvm-mc + mkblob.py
WMMA_KERNELS=(
  k_q8_wmma_pf_v2
  k_attn_wmma_pf
  k_attn_wmma_pf_i8
  k_attn_wmma_pf_kv8
  k_attn_wmma_pf_i8_kv8
  k_q8_wmma_b16_i8
  k_head_screen_2bit_ik_i8
  k_moe_gu_nvfp4_pf
  k_moe_dn_nvfp4_pf
  k_moe_gu_q5k_pf
  k_moe_dn_q8_pf
)
for wk in "${WMMA_KERNELS[@]}"; do
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj \
    "$PORT/arch/gfx1151/engines/inkling2/$wk.s" -o "build/$wk.o"
  "$LLVM/ld.lld" -shared "build/$wk.o" -o "build/$wk.so"
  "$LLVM/llvm-objdump" -d --mcpu=gfx1151 "build/$wk.so" > "build/$wk.dis"
  if grep -qiE 'invalid|<unknown>' "build/$wk.dis"; then echo "BAD DECODE in $wk" >&2; exit 1; fi
  python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "build/$wk.so" "$wk" "build/$wk.bin"
done

TRANS_KERNELS=(
  k_rmsnorm_q8
  k_attn_res_mix
  k_loop_ctrl_down
  k_loop_ctrl_apply
  k_sconv4
  k_sconv4_commit
  k_qkvr_prep
  k_qkvr_prep_kv8
  k_copy_f32
  k_add_f32
  k_gemv_q8_fast
  k_gemv_small
  k_attn_dec_s1
  k_attn_dec_s1_kv8
  k_attn_dec_s2
  k_router_ik
  k_router_dedup_ik
  k_moe_reduce
  k_moe_gu_nvfp4_b8_sr
  k_moe_dn_nvfp4_b8_sr
  k_moe_gu_q5k_b8_sr
  k_moe_dn_q8_b8_sr
  k_moe_group_tokens
  k_lmhead_q8_full
  k_argmax_partials
  k_head_screen_2bit_ik
  k_head_pick_toph_ik
  k_head_verify_q8_ik
  k_dspark_ctx_mix
  k_dspark_rope_kv
  k_dspark_attn
  k_dspark_swiglu
  k_dspark_rnn_step
  k_dspark_markov_logits
  k_df2_concat_q8
  k_df2_dyn_conv_q8
  k_df2_qk_rope_kv
  k_df2_noncausal_gqa_q8
  k_df2_swiglu_q8
  k_df2_topk16_s1
  k_df2_topk16_s2
  k_logit_sample
  k_embed_toks
)
for k in "${TRANS_KERNELS[@]}"; do
  [ -f "$KBIN/$k.bin" ] || { echo "missing gfx1151 kernel $KBIN/$k.bin" >&2; exit 1; }
  cp "$KBIN/$k.bin" build/
done

W_CLI=(-Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DGFX1151 "-DIK_MAX_SEQ=$CLI_MAX_SEQ" -DIK_MAX_SLOTS=1)
W_CB=(-Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DGFX1151 "-DIK_MAX_SEQ=$CB_MAX_SEQ" "-DIK_MAX_SLOTS=$CB_MAX_SLOTS" -DSERVE_CB)
if [ -n "${EXTRA_DEFS:-}" ]; then
  read -r -a _extra_defs <<< "$EXTRA_DEFS"
  W_CLI+=("${_extra_defs[@]}")
  W_CB+=("${_extra_defs[@]}")
fi

"$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 ../kfd.asm -o build/kfd.o
"$NASM" "${W_CLI[@]}" -I.. -I. -f elf64 sample_inkling2.asm -o build/sample_inkling2.o
"$NASM" "${W_CLI[@]}" -I.. -I. -f elf64 gguf_inkling2.asm -o build/gguf_inkling2_cli.o
"$NASM" "${W_CB[@]}"  -I.. -I. -f elf64 gguf_inkling2.asm -o build/gguf_inkling2_cb.o
"$NASM" "${W_CLI[@]}" -I.. -I. -f elf64 gguf_dspark.asm -o build/gguf_dspark_cli.o
"$NASM" "${W_CB[@]}"  -I.. -I. -f elf64 gguf_dspark.asm -o build/gguf_dspark_cb.o
"$NASM" "${W_CLI[@]}" -I.. -I. -f elf64 gguf_dflash2.asm -o build/gguf_dflash2_cli.o
"$NASM" "${W_CB[@]}"  -I.. -I. -f elf64 gguf_dflash2.asm -o build/gguf_dflash2_cb.o
"$NASM" "${W_CLI[@]}" -I.. -I. -f elf64 main.asm -o build/main_cli.o
"$NASM" "${W_CB[@]}"  -I.. -I. -f elf64 main.asm -o build/main_cb.o

ld -static -nostdlib -z noexecstack -o build/inkling2_kfd \
  build/main_cli.o build/gguf_inkling2_cli.o build/gguf_dspark_cli.o build/gguf_dflash2_cli.o build/sample_inkling2.o build/kfd.o
ld -static -nostdlib -z noexecstack -o build/inkling2_kfd_cb \
  build/main_cb.o build/gguf_inkling2_cb.o build/gguf_dspark_cb.o build/gguf_dflash2_cb.o build/sample_inkling2.o build/kfd.o

for bin in build/inkling2_kfd build/inkling2_kfd_cb; do
  if readelf -lW "$bin" | grep -q INTERP; then echo "$bin not static" >&2; exit 1; fi
done
sha256sum build/inkling2_kfd build/inkling2_kfd_cb
echo "GFX1151 BUILD OK: $B/inkling2/build (CLI_MAX_SEQ=$CLI_MAX_SEQ, CB_MAX_SEQ=$CB_MAX_SEQ, CB_MAX_SLOTS=$CB_MAX_SLOTS)"
