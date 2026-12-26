#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root.

# arch/gfx1151/tools/build_dsv41.sh - build Plasm's zero-libc DeepSeek-V4.1-Flash
# STQ Streaming Engine (plasm-dsv41-gfx1151) for gfx1151 (Strix Halo APU).
set -euo pipefail

PORT="${PORT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
WORK="${WORK:-$PORT/arch/gfx1151/build}"
B="${B:-$WORK/engine_dsv41}"
NASM="${NASM:-nasm}"
LD="${LD:-ld}"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
MC="$LLVM/llvm-mc"
LLD="$LLVM/ld.lld"
OBJDUMP="$LLVM/llvm-objdump"
TRANSLATE="$PORT/arch/gfx1151/translate/plasm_isa.py"
AMDGPU="$PORT/toolchain/verify/amdgpu.py"
SRC="$PORT/arch/gfx1201/engines/deepseek_v41"

rm -rf "$B"
mkdir -p "$B/dsv41/build" "$B/work"
cp "$PORT/arch/gfx1151/runtime/kfd_consts.inc" "$B/kfd_consts.inc"
cp "$PORT/arch/gfx1151/runtime/kfd.asm" "$B/kfd.asm"
cp "$SRC/dsv41_consts.inc" "$SRC/dsv41_engine.inc" "$SRC/dsv41_engram_token_map.bin" "$B/dsv41/"
cp "$SRC/dsv41_main.asm" "$SRC/dsv41_forward.asm" "$SRC/dsv41_prefill.asm" \
   "$SRC/dsv41_dspark.asm" "$SRC/dsv41_weights_load.asm" "$SRC/dsv41_warm.asm" \
   "$SRC/stq_safetensors.asm" "$SRC/engram_io.asm" "$SRC/dsv41_tokenizer.asm" "$B/dsv41/"

cd "$B/dsv41"

# Translate & pack a gfx1201 kernel .asm -> gfx1151 AMDHSA blob via plasm_isa.py
build_translated_kblob() {
  local name="$1"
  local asm_src="$2"
  local inc_dir="$3"
  local extra_inc="${4:-}"
  local w="$B/work/$name"
  mkdir -p "$w"
  local inc_flags=(-I"$PORT/toolchain/isa/" -I"$inc_dir")
  if [ -n "$extra_inc" ]; then
    inc_flags+=(-I"$extra_inc")
  fi
  "$NASM" -Wall -Werror "${inc_flags[@]}" -f bin "$asm_src" -o "$w/k.gfx12.bin"
  python3 -I "$TRANSLATE" split "$w/k.gfx12.bin" "$w/k.code" "$w/k.desc.json"
  printf '.text\n.p2align 8\nplasm_kernel:\n.incbin "%s"\n' "$w/k.code" > "$w/k.wrap.s"
  "$MC" -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize32 -filetype=obj "$w/k.wrap.s" -o "$w/k.wrap.o"
  "$OBJDUMP" -d --mcpu=gfx1201 --mattr=+wavefrontsize32 "$w/k.wrap.o" > "$w/k.gfx12.dis"
  python3 -I "$TRANSLATE" rtsrc "$w/k.gfx12.dis" "$w/k.desc.json" "$w/k.rt.s"
  "$MC" -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize32 -filetype=obj "$w/k.rt.s" -o "$w/k.rt.o"
  python3 -I "$TRANSLATE" elftext "$w/k.rt.o" "$w/k.rt.code"
  python3 -I "$TRANSLATE" cmp "$w/k.code" "$w/k.rt.code" "$w/k.gfx12.dis"
  python3 -I "$TRANSLATE" translate "dsv41/$name" "$w/k.gfx12.dis" "$w/k.desc.json" "$w/k.gfx11.s" "$w/report.json"
  if grep -q 'HAND-REWRITE' "$w/k.gfx11.s"; then
    echo "ERROR: HAND-REWRITE in $name" >&2
    exit 1
  fi
  "$MC" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj "$w/k.gfx11.s" -o "$w/k.gfx11.o"
  python3 -I "$TRANSLATE" elftext "$w/k.gfx11.o" "$w/k.gfx11.code"
  python3 -I "$TRANSLATE" pack "$w/k.gfx11.code" "$w/k.desc.json" "$w/report.json" "build/$name.bin"
  python3 -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]); b=p.read_bytes(); c=b[256:]; n=next((i for i in range(len(c),0,-4) if c[i-4:i]!=b"\x00\x00\x9f\xbf"),0); p.write_bytes(b[:256]+c[:n])' "build/$name.bin"
  "$OBJDUMP" -d --mcpu=gfx1151 --mattr=+wavefrontsize32 "$w/k.gfx11.o" > "$w/k.gfx11.dis"
  if grep -qiE 'invalid|<unknown>' "$w/k.gfx11.dis"; then
    echo "BAD DECODE in $name" >&2
    exit 1
  fi
  python3 -I "$TRANSLATE" verify "$w/k.gfx11.dis" "$w/k.gfx11.s" "$(stat -c %s "$w/k.gfx11.code")"
}

# Build a native gfx1151 .s kernel blob via llvm-mc + ld.lld + mkblob.py
build_native_s_kblob() {
  local name="$1"
  local s_src="$2"
  local w="$B/work/$name"
  mkdir -p "$w"
  "$MC" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj \
    "$s_src" -o "$w/k.o"
  "$LLD" -shared "$w/k.o" -o "$w/k.so"
  "$OBJDUMP" -d --mcpu=gfx1151 --mattr=+wavefrontsize32 "$w/k.so" > "$w/k.dis"
  if grep -qiE 'invalid|<unknown>' "$w/k.dis"; then
    echo "BAD DECODE in $name" >&2
    exit 1
  fi
  python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "$w/k.so" "$name" "build/$name.bin"
}

# 1. Translate & pack all 29 gfx1201 -> gfx1151 GPU kernel blobs
for k in k_dsv41_embed_q4g64 k_dsv41_hc_pre k_dsv41_hc_pre_matvec \
         k_dsv41_hc_pre_finalize k_dsv41_hc_post \
         k_dsv41_gate_logits k_dsv41_router_top6 \
         k_dsv41_engram_dequant_mxfp8 k_dsv41_engram_apply \
         k_dsv41_swiglu_clamp_add k_dsv41_rmsnorm_argmax; do
  build_translated_kblob "$k" "$SRC/kernels_moe/$k.asm" "$SRC/kernels_moe/"
done

for k in k_dsv41_qk_rope_kv_store k_dsv41_index_score_topk k_dsv41_csa_attn k_dsv41_csa_split_merge; do
  build_translated_kblob "$k" "$SRC/kernels_attn/$k.asm" "$SRC/kernels_attn/"
done

for k in k_stq_spec1_gemv k_stq_spec1_n64_fast k_stq_spec1_n96_fast \
         k_stq_split_reduce k_stq_pair1_moe_gu k_stq_pair1_moe_dn \
         k_stq_build_head_2bit k_stq_head_screen_2bit \
         k_stq_head_pick_toph k_stq_head_verify_n96; do
  build_translated_kblob "$k" "$PORT/serving/stq/$k.asm" "$PORT/serving/stq/"
done

for k in k_dsv41_had128_suh_batch k_dsv41_pf_glue; do
  build_translated_kblob "$k" "$SRC/kernels_pf/$k.asm" "$SRC/kernels_pf/" "$PORT/serving/stq/"
done

for k in k_dsv41_dspark_attn k_dsv41_dspark_markov k_dsv41_dspark_glue; do
  build_translated_kblob "$k" "$SRC/kernels_dspark/$k.asm" "$SRC/kernels_dspark/" "$SRC/kernels_attn/"
done

# 8 native gfx1151 WMMA / INT8 prefill kernels (NOT run through plasm_isa.py)
for k in k_stq_spec1_n64_wmma_pf k_stq_spec1_n96_wmma_pf k_stq_pair1_wmma_moe_gu k_stq_pair1_wmma_moe_dn \
         k_dsv41_csa_attn_wmma k_dsv41_had128_q8_batch k_stq_dequant_i8 k_dsv41_wmma_i8_gemm; do
  build_native_s_kblob "$k" "$SRC/kernels_pf/gfx1151/$k.s"
done

# Native gfx1151 k_stream_copy
"$MC" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj \
  "$PORT/arch/gfx1151/engines/qwen4/k_stream_copy.s" -o "$B/work/k_stream_copy.o"
"$OBJDUMP" -d --mcpu=gfx1151 "$B/work/k_stream_copy.o" > "$B/work/k_stream_copy.dis"
if grep -qiE 'invalid|<unknown>' "$B/work/k_stream_copy.dis"; then
  echo "BAD DECODE in k_stream_copy" >&2
  exit 1
fi
python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "$B/work/k_stream_copy.o" "k_stream_copy" "build/k_stream_copy.bin"

# Verify all 34 gfx1151 kernel blobs via amdgpu.py
for kb in build/*.bin; do
  python3 -I "$AMDGPU" --arch gfx1151 --skip-desc 256 --objdump "$OBJDUMP" "$kb" | tail -n 1
done

# 2. Assemble zero-libc x86-64 host engine + runtime objects (-DGFX1151)
WFLAGS=(-f elf64 -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DGFX1151)
INCS=(-I.. -I. -I"$PORT/serving" -I"$PORT/serving/stq")

"$NASM" -f elf64 -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. ../kfd.asm -o build/kfd.o
"$NASM" "${WFLAGS[@]}" -I"$PORT/serving" "$PORT/serving/weight_stream.asm" -o build/weight_stream.o
"$NASM" "${WFLAGS[@]}" -I.. -I"$PORT/serving" "$PORT/serving/ws_bridge.asm" -o build/ws_bridge.o
"$NASM" "${WFLAGS[@]}" "${INCS[@]}" stq_safetensors.asm -o build/stq_safetensors.o
"$NASM" "${WFLAGS[@]}" "${INCS[@]}" engram_io.asm -o build/engram_io.o
"$NASM" "${WFLAGS[@]}" "${INCS[@]}" dsv41_tokenizer.asm -o build/dsv41_tokenizer.o
"$NASM" "${WFLAGS[@]}" "${INCS[@]}" dsv41_weights_load.asm -o build/dsv41_weights_load.o
"$NASM" "${WFLAGS[@]}" "${INCS[@]}" dsv41_warm.asm -o build/dsv41_warm.o
"$NASM" "${WFLAGS[@]}" "${INCS[@]}" dsv41_forward.asm -o build/dsv41_forward.o
"$NASM" "${WFLAGS[@]}" "${INCS[@]}" dsv41_prefill.asm -o build/dsv41_prefill.o
"$NASM" "${WFLAGS[@]}" "${INCS[@]}" dsv41_dspark.asm -o build/dsv41_dspark.o
"$NASM" "${WFLAGS[@]}" "${INCS[@]}" dsv41_main.asm -o build/dsv41_main.o

# 3. Link static zero-libc ELF64 binary
BIN="build/plasm-dsv41-gfx1151"
"$LD" -static -nostdlib -z noexecstack -o "$BIN" \
  build/dsv41_main.o build/dsv41_forward.o build/dsv41_prefill.o build/dsv41_dspark.o \
  build/dsv41_weights_load.o build/dsv41_warm.o build/stq_safetensors.o \
  build/engram_io.o build/dsv41_tokenizer.o build/kfd.o \
  build/weight_stream.o build/ws_bridge.o

# 4. Verify zero-libc static ELF64 + non-executable stack
if readelf -lW "$BIN" | grep -q INTERP; then
  echo "ERROR: $BIN is not static (INTERP present)" >&2
  exit 1
fi
if readelf -lW "$BIN" | grep GNU_STACK | grep -q RWE; then
  echo "ERROR: $BIN has executable GNU_STACK" >&2
  exit 1
fi

sha256sum "$BIN"
echo "GFX1151 DSV41 BUILD OK: $B/dsv41/$BIN"
