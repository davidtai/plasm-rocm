# DeepSeek-V4.1-Flash Batched Prefill + FP16 WMMA STQ Kernel ABI

Batched / chunked prefill kernels for `DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw`
(`H=5120`, `I=2304`, `E=384`, `topk=6`, `G=8` grouped `wo_a`, `V=129280`).

- **RDNA4 (`gfx1201`, Wave32)**: pure NASM kernels under `kernels_pf/*.asm`.
- **RDNA 3.5 (`gfx1151`, Wave32)**:
  - Non-WMMA kernels (`k_dsv41_had128_suh_batch`, `k_dsv41_pf_glue`) auto-translate
    cleanly via `arch/gfx1151/translate/plasm_isa.py` into `gfx1151/*.s`.
  - FP16 WMMA kernels (`k_stq_spec1_n96_wmma_pf`, `k_stq_pair1_wmma_moe_gu`,
    `k_stq_pair1_wmma_moe_dn`) use native `gfx1151/*.s` implementing the RDNA 3.5
    8-VGPR replicated `v_wmma_f32_16x16x16_f16` fragment layout with identical
    kernarg ABIs.
- **FP16 WMMA subnormal safety**: decoded STQ weights (`SPEC1 n=96 w15` and
  `PAIR1 n in [24..64]`) are multiplied in-register by `4096.0` (`0x6C006C00`,
  exact power of 2, zero rounding error) via `v_pk_mul_f16` **before**
  `v_wmma_f32_16x16x16_f16`, preventing subnormal flushing inside the matrix
  unit. Output applies `HAD_SCALE = 1/sqrt(128)` (`0x3DB504F3`) × `svh_fp16`.
- **Full-rate integer multiply**: 15/16/18-bit STQ codewords use full-rate
  `v_mul_u32_u24` (`hi16`/`lo16`) + `v_lshl_add_u32` (bit-exact `mod 2^32`,
  avoiding quarter-rate `v_mul_lo_u32`).

---

## Launch Geometry Summary

| Kernel | `block_x` | `grid_x` | `lds_bytes` | `kernarg_sz` | `gfx1201` / `gfx1151` VGPRs |
|---|---|---|---|---|---|
| `k_dsv41_had128_suh_batch` | 128 | `ceil(G * B * (K/128) / 4) * 128` | 0 | 48 | 48 / 48 |
| `k_stq_spec1_n96_wmma_pf` | 256 | `G * split_k * ceil(B/64) * (N/128) * 256` | 8192 | 96 | 96 / 112 |
| `k_stq_pair1_wmma_moe_gu` | 256 | `n_uniq * (N/128) * 256` | 16384 | 144 | 128 / 128 |
| `k_stq_pair1_wmma_moe_dn` | 256 | `n_uniq * (N/128) * 256` | 16384 | 128 | 96 / 96 |
| `k_dsv41_pf_glue` | 256 | mode-dependent (see §5) | 256 | 128 | 48 / 48 |

---

## Detailed Kernarg Layouts

### 1. `k_dsv41_had128_suh_batch` (48 B)
Computes `x_h_fp16[g, b, :] = fp16_rne(H128(x_f32[g, b, :] * suh_fp16[g, :]))`
with zero LDS (4 blocks of 128 elements per 4-wave WG).

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_fp16` | `fp16[G, B, K]` |
| `+0x08` | `u64` | `x_f32` | `f32[G, B, K]` (unrotated) |
| `+0x10` | `u64` | `suh_fp16` | `fp16[G, K]` |
| `+0x18` | `u32` | `B` | Batch / chunk length (`1..1024+`) |
| `+0x1C` | `u32` | `K` | Input dim (multiple of 128; `5120`, `2304`, `1024`) |
| `+0x20` | `u32` | `G` | Group count (`0` -> `1`; `8` for grouped `wo_a`) |
| `+0x24` | `u32` | `x_row_stride` | Input row stride bytes (`0` -> `K * 4`) |
| `+0x28` | `u32` | `x_group_stride` | Input group stride bytes (`0` -> `B * x_row_stride`) |
| `+0x2C` | `u32` | `reserved` | 0 |

### 2. `k_stq_spec1_n96_wmma_pf` (96 B)
Dense `SPEC1 n=96 w15` FP16 WMMA prefill GEMM (`y = FWHT128(x_h @ W^T) * svh`),
supporting `B = 1..1024+` (tiled in 64-token M-chunks), `pack` and `pair_major`
tile orders, `split_k >= 1`, and grouped `G=8` `wo_a` (`8 x 1024 x 4096`).

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `y_f32` | `f32[split_k, B, N]` (or grouped with `y_row_stride`/`y_group_stride`) |
| `+0x08` | `u64` | `trellis` | `u16[G, K/16, N/16, 96]` (`pack`) or `[G, N/32, K/16, 2, 96]` (`pair_major`) |
| `+0x10` | `u64` | `x_h_fp16` | `fp16[G, B, K]` pre-rotated by `k_dsv41_had128_suh_batch` |
| `+0x18` | `u64` | `svh_fp16` | `fp16[G, N]` |
| `+0x20` | `u32` | `N` | Output dim per group (multiple of 128) |
| `+0x24` | `u32` | `K` | Input dim per group (multiple of `64 * split_k`) |
| `+0x28` | `u32` | `B` | Batch tokens (`1..1024+`) |
| `+0x2C` | `u32` | `y_row_stride` | Output row stride bytes (`0` -> `N * 4`) |
| `+0x30` | `u32` | `y_group_stride` | Output group stride bytes (`0` -> `0`; e.g., `N * 4` for `wo_a`) |
| `+0x34` | `u32` | `G` | Groups (`0` -> `1`; `8` for `wo_a`) |
| `+0x38` | `u32` | `split_k` | Split-K factor (`0` -> `1`; must divide `K / 64`) |
| `+0x3C` | `u32` | `split_out_stride` | Bytes between split-K slices when `split_k > 1` |
| `+0x40` | `u32` | `mult` | `0` -> `0xD0003751` (`SPEC1 n=96 w15`) |
| `+0x44` | `u32` | `mask` | `0` -> `0x8FF98FFF` |
| `+0x48` | `u32` | `win_mask` | `0` -> `0x7FFF` (`w15`) |
| `+0x4C` | `u32` | `tile_order` | `0` = `pack`, `1` = `pair_major` |
| `+0x50` | `u32` | `x_row_stride` | Input `x_h` row stride bytes (`0` -> `K * 2`) |
| `+0x54` | `u32` | `x_group_stride` | Input `x_h` group stride bytes (`0` -> `B * x_row_stride`) |
| `+0x58` | `u64` | `reserved` | 0 |

When `split_k > 1`, reduce partial slices with `k_dsv41_pf_glue` `mode=5, submode=3`.

### 3. `k_stq_pair1_wmma_moe_gu` (144 B)
Deduplicated single-read batched `PAIR1` MoE Gate + Up + Clamped SwiGLU.
Each unique expert `u` (`0 <= u < n_uniq`) with `cnt = uniq_cnt[u]` (`1..64`)
active tokens is streamed from memory **once** per chunk. Pass 0 keeps
`SiLU(min(gate, limit))` in `v[96:127]` (zero global round-trip); Pass 1
computes `SiLU(gate) * clamp(up, -limit, limit)` and writes deterministically
to `out_f32[(tok * topk + slot) * N + col]`.

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_f32` | `f32[B, topk, N]` (`exp_mid_f32`) |
| `+0x08` | `u64` | `x_f32` | `f32[B, K]` (unrotated) |
| `+0x10` | `u64` | `gate_ptrs` | `u64[U]` per-unique-expert gate trellis GPU VA (`0` = skip) |
| `+0x18` | `u64` | `up_ptrs` | `u64[U]` up trellis GPU VA |
| `+0x20` | `u64` | `gate_suh_ptrs` | `u64[U]` gate `suh_fp16[K]` VA |
| `+0x28` | `u64` | `gate_svh_ptrs` | `u64[U]` gate `svh_fp16[N]` VA |
| `+0x30` | `u64` | `up_suh_ptrs` | `u64[U]` up `suh_fp16[K]` VA |
| `+0x38` | `u64` | `up_svh_ptrs` | `u64[U]` up `svh_fp16[N]` VA |
| `+0x40` | `u64` | `gate_n` | `u32[U]` even PAIR1 rate `n in [24..64]` |
| `+0x48` | `u64` | `up_n` | `u32[U]` even PAIR1 rate `n in [24..64]` |
| `+0x50` | `u64` | `uniq_cnt` | `u32[U]` active token count (`0..64`; `0` = skip) |
| `+0x58` | `u64` | `uniq_off` | `u32[U]` start index into `tok_list`/`slot_list` |
| `+0x60` | `u64` | `tok_list` | `u32[B * topk]` token index `0..B-1` |
| `+0x68` | `u64` | `slot_list` | `u32[B * topk]` router slot `0..topk-1` |
| `+0x70` | `u64` | `pair1_table` | `u32[21][4]`: `{mult, (32-rot)&31, mask0, mask1}` for `n=24..64` |
| `+0x78` | `u32` | `K` | Input dim (multiple of 128; `5120`) |
| `+0x7C` | `u32` | `N` | Intermediate dim (multiple of 128; `2304`) |
| `+0x80` | `u32` | `topk` | Router slots per token (`6`) |
| `+0x84` | `u32` | `flags` | bit 0: `0`=pack, `1`=pair_major; bits 2:1: `0`=w16, `1`=w18, `2`=w16_18 |
| `+0x88` | `f32` | `swiglu_limit` | `0.0f` = off; `10.0f` clamps `gate <= L` and `up in [-L, L]` |
| `+0x8C` | `u32` | `reserved` | 0 |

### 4. `k_stq_pair1_wmma_moe_dn` (128 B)
Deduplicated single-read batched `PAIR1` MoE Down projection. Reads
`exp_in_f32[(tok * topk + slot) * K]`, applies on-the-fly `H128(x * suh)`,
streams `down_proj` trellis once, applies `FWHT128 * svh * topk_w[tok, slot]`,
and writes atomics-free to `dn_slot_f32[(tok * topk + slot) * N]`.

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `dn_slot_f32` | `f32[B, topk, N]` (deterministic slot output) |
| `+0x08` | `u64` | `exp_in_f32` | `f32[B, topk, K]` (output of `k_stq_pair1_wmma_moe_gu`) |
| `+0x10` | `u64` | `topk_w` | `f32[B, topk]` router weights (`0` = unscaled `1.0f`) |
| `+0x18` | `u64` | `dn_ptrs` | `u64[U]` down trellis VA (`0` = skip) |
| `+0x20` | `u64` | `dn_suh_ptrs` | `u64[U]` down `suh_fp16[K]` VA |
| `+0x28` | `u64` | `dn_svh_ptrs` | `u64[U]` down `svh_fp16[N]` VA |
| `+0x30` | `u64` | `dn_n` | `u32[U]` even PAIR1 rate `n in [24..64]` |
| `+0x38` | `u64` | `uniq_cnt` | `u32[U]` (`0..64`) |
| `+0x40` | `u64` | `uniq_off` | `u32[U]` |
| `+0x48` | `u64` | `tok_list` | `u32[B * topk]` |
| `+0x50` | `u64` | `slot_list` | `u32[B * topk]` |
| `+0x58` | `u64` | `pair1_table` | `u32[21][4]` |
| `+0x60` | `u32` | `K` | Intermediate dim (`2304`) |
| `+0x64` | `u32` | `N` | Hidden dim (`5120`) |
| `+0x68` | `u32` | `topk` | `6` |
| `+0x6C` | `u32` | `flags` | Same as `moe_gu` |
| `+0x70` | `u64[2]` | `reserved` | 0 |

Reduce across `slot = 0..topk-1` (+ optional shared expert) via `k_dsv41_pf_glue`
`mode=5, submode=2`.

### 5. `k_dsv41_pf_glue` (128 B uniform kernarg)
Single multi-mode batched glue kernel (`block_x = 256`, `lds_bytes = 256`):
`+0x00..+0x47`: `u64 ptr[9]`; `+0x48`: `B`; `+0x4C`: `D`; `+0x50`: `param0`;
`+0x54`: `mode`; `+0x58`: `submode`; `+0x5C`: `flags`; `+0x60`: `fparam0`;
`+0x64`: `fparam1`.

| `mode` | `submode` | Operation | `grid_x` | Pointers |
|---|---|---|---|---|
| `0` | `0` | Batched `embed_q4g64` | `B * ceil((D/8)/256) * 256` | `p0=x_hc[B,4,D]`, `p1=cpre[B,4]` (opt), `p2=emb_w`, `p3=scales`, `p4=biases`, `p5=tok_ids[B]` |
| `1` | `0` | Batched `hc_pre` (Sinkhorn-20 + RMSNorm) | `B * 256` | `p0=out_h`, `p1=out_pre`, `p2=out_post`, `p3=out_comb`, `p4=x_hc`, `p5=cpre`, `p6=fn_w`, `p7=scale`, `p8=base`, `p9(+0x68)=norm_w` |
| `2` | `0` | Batched `hc_post` | `B * ceil((D/4)/256) * 256` | `p0=out_x_hc`, `p1=in_x_hc`, `p2=sub_out`, `p3=post`, `p4=comb` |
| `3` | `0` | Batched `gate_logits` (`bf16`/`f32`) | `B * ceil(E/8) * 256` | `p0=logits[B,E]`, `p1=x[B,D]`, `p2=gate_w[E,D]`; `param0=E`, `flags[0]=0:bf16,1:f32` |
| `3` | `1` | Batched `router_top6` | `ceil(B/8) * 256` | `p0=topk_ids[B,6]`, `p1=topk_w[B,6]`, `p2=logits[B,E]`, `p3=e_bias[E]`; `param0=E` |
| `4` | `0` | Batched `engram_dequant_mxfp8` | `ceil((B*param0/4)/256) * 256` | `p0=out[B,N]`, `p1=u8_w`, `p2=u8_sc`; `param0=N` (6144) |
| `4` | `1` | Batched `engram_apply` | `B * 4 * 256` | `p0=x_hc[B,4,D]`, `p1=in_x_hc`, `p2=kv[B,6144]`, `p3=qw`, `p4=kw` |
| `5` | `0` | Batched `swiglu_clamp` | `ceil((B*D/4)/256) * 256` | `p0=out`, `p1=gate`, `p2=up`; `fparam0=limit` |
| `5` | `1` | Batched `vec_add` | `ceil((B*D/4)/256) * 256` | `p0=out`, `p1=a`, `p2=b` |
| `5` | `2` | Batched `moe_slot_reduce` | `B * 256` | `p0=out[B,D]`, `p1=dn_slot[B,topk,D]`, `p2=shared[B,D]` (opt), `p3=topk_w` (0 if pre-scaled); `param0=topk` |
| `5` | `3` | Batched `split_k_reduce` | `ceil((B*D/4)/256) * 256` | `p0=out[B,D]`, `p1=partial[sk,B,D]`; `param0=split_k` |

---

## Hardware Verification & Benchmarks

Verified on both **AMD Radeon AI PRO R9700 (`gfx1201`)** and **AMD Strix Halo
(`gfx1151`)** against `stq_oracle.py` and exact `B=1` invariance (`0 invalid`
instructions on `toolchain/verify/amdgpu.py` for all 5 kernels on both GPUs,
**21/21 tests PASS, `fails=0`**).

### Parity Summary (21/21 PASS on Both GPUs)

| Test | `gfx1201` `rel_l2` | `gfx1151` `rel_l2` | Status |
|---|---|---|---|
| `had128_suh_batch` (`G=1`, `G=8`) | `2.05e-6` / `5.09e-6` | `2.05e-6` / `5.09e-6` | PASS |
| `spec1_n96_wmma_pf` (`B=17 pack`, `B=33 pm`, `B=64 sk=2`, `G=8 wo_a`) | `3.20e-7` .. `1.34e-5` | `1.50e-6` .. `1.34e-5` | PASS |
| `spec1_n96` `B=1` vs `B=64 (sk=2)` invariance | `2.67e-7` | `1.15e-6` | PASS |
| `pair1_wmma_moe_gu` (`n in {24,28,32,48}`) | `1.31e-5` | `1.33e-5` | PASS |
| `pair1_wmma_moe_dn` (`n in {24,28,32,48}`) | `4.15e-5` | `4.65e-5` | PASS |
| `pf_glue` modes `0..5` (incl. `router_top6` `0/96` ID mismatches) | `0.00` .. `4.20e-5` | `0.00` .. `4.65e-5` | PASS |

### Measured Throughput (VRAM / Cached APU Memory)

#### Dense `SPEC1 n=96 w15` FP16 WMMA Prefill (`k_stq_spec1_n96_wmma_pf`)

| Shape | `B` | `sk` | R9700 GEMM (`us` / TFLOP/s / GB/s) | R9700 E2E (+H128) | Strix Halo GEMM (`us` / TFLOP/s / GB/s) | Strix Halo E2E |
|---|---|---|---|---|---|---|
| `5120x5120` | 16 | 2 | `109.3 us` / `7.67` / `179.9` | `141.4 us` (`5.93`) | `339.4 us` / `2.47` / `57.9` | `356.9 us` (`2.35`) |
| `5120x5120` | 32 | 2 | `123.4 us` / `13.60` / `159.3` | `152.7 us` (`10.98`) | `334.3 us` (`sk=1`) / `5.02` / `58.8` | `349.7 us` (`4.80`) |
| `5120x5120` | 64 | 2 | `138.5 us` / `24.22` / `141.9` | `175.8 us` (`19.09`) | `336.6 us` / `9.97` / `58.4` | `386.4 us` (`8.68`) |
| `5120x2304` | 16 | 4 | `66.1 us` / `5.71` / `133.8` | `103.3 us` (`3.65`) | `167.3 us` / `2.26` / `52.9` | `182.0 us` (`2.07`) |
| `5120x2304` | 32 | 4 | `71.8 us` / `10.52` / `123.2` | `109.6 us` (`6.89`) | `169.7 us` / `4.45` / `52.1` | `192.4 us` (`3.92`) |
| `5120x2304` | 64 | 4 | `79.8 us` / `18.91` / `110.8` | `119.5 us` (`12.64`) | `176.1 us` / `8.57` / `50.2` | `226.0 us` (`6.68`) |

#### Batched Deduplicated `PAIR1` MoE Prefill (`5120x2304` GU + `2304x5120` DN + reduce, `n=28`, `E=384 topk=6`)

| `B` | `U` (uniq) | tok/exp | R9700 Total (`GU` + `DN+red`) | R9700 TFLOP/s / GB/s | Strix Halo Total (`GU` + `DN+red`) | Strix Halo TFLOP/s / GB/s |
|---|---|---|---|---|---|---|
| 16 | 85 | 1.1 | `4.54 ms` (`3.05` + `1.49`) | `1.50` / `144.8` | `8.28 ms` (`5.44` + `2.84`) | `0.82` / `79.4` |
| 32 | 152 | 1.3 | `7.77 ms` (`5.21` + `2.56`) | `1.75` / `151.5` | `14.63 ms` (`9.73` + `4.90`) | `0.93` / `80.4` |
| 64 | 244 | 1.6 | `12.18 ms` (`8.12` + `4.05`) | `2.23` / `155.1` | `23.46 ms` (`15.63` + `7.83`) | `1.16` / `80.5` |
| 256 | 377 | 4.1 | `18.89 ms` (`12.55` + `6.34`) | `5.76` / `154.5` | `37.08 ms` (`24.75` + `12.32`) | `2.93` / `78.7` |
| 512 | 384 | 8.0 | `21.05 ms` (`13.92` + `7.13`) | `10.33` / `141.2` | `40.33 ms` (`26.91` + `13.42`) | `5.39` / `73.7` |

Because `k_stq_pair1_wmma_moe_{gu,dn}` supports up to `cnt = 64` active tokens
per expert (`B <= ~1500` for `E=384, topk=6`), scaling the chunk size from
`B=64` to `B=512` multiplies MoE prefill throughput by **4.6x** (`5,256` ->
`24,325 tok/s/layer` on R9700, `2,728` -> `12,695 tok/s/layer` on Strix Halo)
at nearly constant weight-streaming cost.
