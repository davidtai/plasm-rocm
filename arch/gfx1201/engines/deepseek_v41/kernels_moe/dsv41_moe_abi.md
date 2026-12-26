# DeepSeek-V4.1-Flash MoE, mHC, Embed, Engram & Head Kernel ABI

All kernels target `gfx1201` (RDNA4, Wave32) and translate cleanly to `gfx1151`
(RDNA 3.5, Wave32) via `arch/gfx1151/translate/plasm_isa.py`. Every kernel blob
begins with a 64-byte HSA `kernel_descriptor_t` padded to 256 bytes.

## Launch Geometry Summary (DeepSeek-V4.1-Flash: H=5120, I=2304, E=384, V=129280)

| Kernel | `block_x` | `grid_x` (default) | `lds_bytes` | `kernarg_sz` | Notes |
|---|---|---|---|---|---|
| `k_dsv41_embed_q4g64` | 64 | `((H/8+63)/64)*64` = 640 | 0 | 64 | Affine-4 g64 embed -> `x_hc[4,H]` + `cpre[4]` |
| `k_dsv41_hc_pre` | 256 | 256 | 256 | 96 | 1-WG fallback: `mixes[24]` + Sinkhorn-20 + collapse + RMSNorm |
| `k_dsv41_hc_pre_matvec` | 256 | `(24*split_k)*256` (24576 for `split_k=4`) | 64 | 48 | Parallel split-K `fn_w @ flat` + `sum_sq(flat)` partials |
| `k_dsv41_hc_pre_finalize` | 256 | 256 | 256 | 112 | Fixed-order partial reduce + Sinkhorn-20 + register collapse + RMSNorm |
| `k_dsv41_hc_post` | 256 | `((D/4+255)/256)*256` = 1280 | 0 | 48 | `out[k] = post[k]*y + sum_j comb[j,k]*x[j]` |
| `k_dsv41_gate_logits` | 128 | `E * 128` = 49152 | 32 | 40 | BF16/F32 `gate_w[E,D] @ x[D] -> logits[E]` |
| `k_dsv41_router_top6` | 32 | 32 | 0 | 80 | `sqrtsoftplus` + bias + top-6 + norm*1.5 + `uniq_*` |
| `k_dsv41_engram_dequant_mxfp8` | 256 | `((N/4+255)/256)*256` = 1536 | 0 | 32 | 24x256 FP8 E4M3FN + UE8M0 -> `f32[6144]` |
| `k_dsv41_engram_apply` | 256 | `4 * 256` = 1024 | 128 | 64 | Engram gate + residual inject into `x_hc[4,D]` |
| `k_dsv41_swiglu_clamp_add` | 256 | `((N/4+255)/256)*256` | 0 | 40 | `mode=0`: clamped SwiGLU; `mode=1`: f32 add |
| `k_dsv41_rmsnorm_argmax` | 256 | `m0/2/3: 256`, `m1: 65536` | 2048 | 64 | Final collapse+RMSNorm (`m0`) & argmax (`m1..3`) |
| `serving/stq/k_stq_pair1_moe_gu` | 256 | `(U_max*(N/128))*256` | 4096 | 128 | Opt-in `f32 swiglu_limit` at `+0x78` (`0` = off) |

---

## Detailed Kernarg Layouts

### 1. `k_dsv41_embed_q4g64` (64 B)
| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_x_hc` | `f32[4, H]`; receives 4 identical copies of dequantized row |
| `+0x08` | `u64` | `out_cpre` | `f32[4]` optional (`0` = skip); writes `{1.0, 0.0, 0.0, 0.0}` |
| `+0x10` | `u64` | `embed_w` | `u32[V, H/8]`; 8 unsigned 4-bit nibbles per u32 (LSB first) |
| `+0x18` | `u64` | `embed_scales` | `bf16[V, H/64]` |
| `+0x20` | `u64` | `embed_biases` | `bf16[V, H/64]` |
| `+0x28` | `u64` | `tok_id_ptr` | `u32[1]` GPU pointer (`0` = use `tok_id` at `+0x30`) |
| `+0x30` | `u32` | `tok_id` | Fallback token id when `tok_id_ptr == 0` |
| `+0x34` | `u32` | `H` | Hidden size (multiple of 64; 5120) |
| `+0x38` | `u64` | `reserved` | 0 |

### 2. `k_dsv41_hc_pre` (96 B)
| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_h` | `f32[D]`; collapsed & RMS-normed sublayer input |
| `+0x08` | `u64` | `out_pre` | `f32[4]`; new `pre` coefficients (`sigmoid + hc_eps`) |
| `+0x10` | `u64` | `out_post` | `f32[4]`; new `post` coefficients (`2 * sigmoid`) |
| `+0x18` | `u64` | `out_comb` | `f32[4, 4]`; row-major Sinkhorn-20 doubly-stochastic matrix |
| `+0x20` | `u64` | `x_hc` | `f32[4, D]` input streams |
| `+0x28` | `u64` | `cpre` | `f32[4]` carried `pre` from prior stage (`0` = use new `out_pre`) |
| `+0x30` | `u64` | `fn_w` | `f32[24, 4*D]` |
| `+0x38` | `u64` | `scale` | `f32[3]` |
| `+0x40` | `u64` | `base` | `f32[24]` |
| `+0x48` | `u64` | `norm_w` | `bf16[D]` (`flags=0`) or `f32[D]` (`flags=1`) |
| `+0x50` | `u32` | `D` | Hidden size (multiple of 32; 5120) |
| `+0x54` | `u32` | `flags` | Bit 0: `0` = `norm_w` bf16, `1` = `norm_w` f32 |
| `+0x58` | `u32` | `rms_eps_bits` | f32 bits (`0` -> `1e-20f = 0x1E3CE508`) |
| `+0x5C` | `u32` | `hc_eps_bits` | f32 bits (`0` -> `1e-6f = 0x358637BD`) |

### 2b. `k_dsv41_hc_pre_matvec` (48 B)
Parallel Stage 1 of split HC-pre. Launches `24 * split_k` workgroups (`block_x = 256`, `grid_x = 24 * split_k * 256`, `lds = 64`), decomposed as `s = tgid / 24`, `r = tgid % 24`. Writes deterministic partial dot products `partials[r * split_k + s]` (`r in 0..23`) and partial sum-of-squares `partials[24 * split_k + s]` (from `r == 0`). Scratch buffer size: `25 * split_k * 4` bytes (`400 B` for `split_k = 4`, `512 B` aligned).

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `partials` | `f32[25 * split_k]`; `[0..24*split_k-1]` row dots, `[24*split_k..25*split_k-1]` `sum_sq` |
| `+0x08` | `u64` | `x_hc` | `f32[4, D]` input streams |
| `+0x10` | `u64` | `fn_w` | `f32[24, 4*D]` projection weights |
| `+0x18` | `u32` | `D` | Hidden size (multiple of 32; 5120) |
| `+0x1C` | `u32` | `split_k` | Power of 2 in `{1, 2, 4, 8, 16}` (`0` -> default `4`) |
| `+0x20` | `u64[2]` | `reserved` | 0 |

### 2c. `k_dsv41_hc_pre_finalize` (112 B)
Stage 2 of split HC-pre. Launches 1 workgroup (`block_x = 256`, `grid_x = 256`, `lds = 256`). Sums `partials` in fixed order `s = 0..split_k-1`, computes `out_pre`, `out_post`, Sinkhorn-20 `out_comb`, collapses `x_hc[4, D]` into registers (for `D = 5120`, general fallback otherwise), applies RMSNorm (`eps = rms_eps`), and writes `out_h[D]`.

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_h` | `f32[D]`; collapsed & RMS-normed sublayer input |
| `+0x08` | `u64` | `out_pre` | `f32[4]`; new `pre` coefficients (`sigmoid + hc_eps`) |
| `+0x10` | `u64` | `out_post` | `f32[4]`; new `post` coefficients (`2 * sigmoid`) |
| `+0x18` | `u64` | `out_comb` | `f32[4, 4]`; row-major Sinkhorn-20 doubly-stochastic matrix |
| `+0x20` | `u64` | `x_hc` | `f32[4, D]` input streams |
| `+0x28` | `u64` | `cpre` | `f32[4]` carried `pre` from prior stage (`0` = use new `out_pre`) |
| `+0x30` | `u64` | `partials` | `f32[25 * split_k]` output buffer from `k_dsv41_hc_pre_matvec` |
| `+0x38` | `u64` | `scale` | `f32[3]` |
| `+0x40` | `u64` | `base` | `f32[24]` |
| `+0x48` | `u64` | `norm_w` | `bf16[D]` (`flags=0`) or `f32[D]` (`flags=1`) |
| `+0x50` | `u32` | `D` | Hidden size (multiple of 32; 5120) |
| `+0x54` | `u32` | `flags` | Bit 0: `0` = `norm_w` bf16, `1` = `norm_w` f32 |
| `+0x58` | `u32` | `rms_eps_bits` | f32 bits (`0` -> `1e-20f = 0x1E3CE508`) |
| `+0x5C` | `u32` | `hc_eps_bits` | f32 bits (`0` -> `1e-6f = 0x358637BD`) |
| `+0x60` | `u32` | `split_k` | Matching `split_k` from stage 1 (`0` -> default `4`) |
| `+0x64` | `u32[3]` | `reserved` | 0 |

### 3. `k_dsv41_hc_post` (48 B)
| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_x_hc` | `f32[4, D]` (may alias `in_x_hc` in-place) |
| `+0x08` | `u64` | `in_x_hc` | `f32[4, D]` |
| `+0x10` | `u64` | `sublayer_out` | `f32[D]` (`y`) |
| `+0x18` | `u64` | `post` | `f32[4]` |
| `+0x20` | `u64` | `comb` | `f32[4, 4]` row-major (`out[k] = post[k]*y + sum_j comb[j,k]*x[j]`) |
| `+0x28` | `u32` | `D` | Hidden size (multiple of 4; 5120) |
| `+0x2C` | `u32` | `reserved` | 0 |

### 4. `k_dsv41_gate_logits` (40 B)
| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_logits` | `f32[E]` |
| `+0x08` | `u64` | `x_f32` | `f32[D]` |
| `+0x10` | `u64` | `gate_w` | `bf16[E, D]` (`flags=0`) or `f32[E, D]` (`flags=1`) |
| `+0x18` | `u32` | `E` | Expert count (384) |
| `+0x1C` | `u32` | `D` | Hidden size (multiple of 4; 5120) |
| `+0x20` | `u32` | `flags` | Bit 0: `0` = bf16, `1` = f32 |
| `+0x24` | `u32` | `reserved` | 0 |

### 5. `k_dsv41_router_top6` (80 B)
| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `topk_ids` | `u32[6]` selected expert IDs (descending selection score, lowest ID on tie) |
| `+0x08` | `u64` | `topk_w` | `f32[6]` unbiased `score / (sum + 1e-20) * route_scale` |
| `+0x10` | `u64` | `logits` | `f32[E]` |
| `+0x18` | `u64` | `bias` | `f32[E]` `e_score_correction_bias` (`0` = zero bias) |
| `+0x20` | `u64` | `uniq_ids` | `u32[64]` optional (`0` = skip all `uniq_*` writes) |
| `+0x28` | `u64` | `uniq_mask` | `u32[64]` optional (`1` for `0..5`, `0` for `6..63`) |
| `+0x30` | `u64` | `uniq_slots` | `u32[64]` optional (`0..5` for `0..5`, `0` for `6..63`) |
| `+0x38` | `u32` | `route_scale` | f32 bits (`0` -> `1.5f = 0x3FC00000`) |
| `+0x3C` | `u32` | `E` | Expert count (`0` -> 384; max 384) |
| `+0x40` | `u64` | `reserved` | 0 |

### 6. `k_dsv41_engram_dequant_mxfp8` (32 B)
| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_f32` | `f32[n_elems]` (6144 for 24 rows x 256) |
| `+0x08` | `u64` | `raw_w` | `u8[n_elems]` FP8 E4M3FN codes |
| `+0x10` | `u64` | `raw_s` | `u8[n_elems / 32]` UE8M0 scales (1 per 32 elements) |
| `+0x18` | `u32` | `n_elems` | Element count (multiple of 32; 6144) |
| `+0x1C` | `u32` | `reserved` | 0 |

### 7. `k_dsv41_engram_apply` (64 B)
| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_x_hc` | `f32[4, D]` (may alias `x_hc` in-place) |
| `+0x08` | `u64` | `x_hc` | `f32[4, D]` |
| `+0x10` | `u64` | `kv` | `f32[5, D]` output of `engram.wkv` (`kv[0..3]`=keys, `kv[4]`=value) |
| `+0x18` | `u64` | `q_w` | `[4, D]` pre-multiplied `qk` when `k_w==0`, else `engram.q_weight` |
| `+0x20` | `u64` | `k_w` | `[4, D]` `engram.k_weight` optional (`0` = `q_w` is already `qk`) |
| `+0x28` | `u32` | `D` | Hidden size (multiple of 4; 5120) |
| `+0x2C` | `u32` | `flags` | Bit 0: `0` = `q_w`/`k_w` f32, `1` = `q_w`/`k_w` bf16 |
| `+0x30` | `u32` | `eps_bits` | f32 bits (`0` -> `1e-20f = 0x1E3CE508`) |
| `+0x34` | `u32[3]` | `reserved` | 0 |

### 8. `k_dsv41_swiglu_clamp_add` (40 B)
| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_f32` | `f32[N]` (may alias `in_a` or `in_b` in `mode=1`) |
| `+0x08` | `u64` | `in_a` | `f32[N]` (`gate` for `mode=0`, `a` for `mode=1`) |
| `+0x10` | `u64` | `in_b` | `f32[N]` (`up` for `mode=0`, `b` for `mode=1`) |
| `+0x18` | `u32` | `N` | Element count (multiple of 4; 2304 or 5120) |
| `+0x1C` | `u32` | `mode` | `0` = clamped SwiGLU, `1` = vector add |
| `+0x20` | `u32` | `limit_bits` | f32 bits (`0` = unclamped, `0x41200000` = `10.0f`) |
| `+0x24` | `u32` | `reserved` | 0 |

### 9. `k_dsv41_rmsnorm_argmax` (64 B)
| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out_a` | `m0`: `out_h[H]`; `m1`: `part_val[256]`; `m2/m3`: `out_idx[1]` (`u32`) |
| `+0x08` | `u64` | `out_b` | `m0`: unused; `m1`: `part_idx[256]`; `m2/m3`: `out_val[1]` (`f32`, opt) |
| `+0x10` | `u64` | `in_a` | `m0`: `x_hc[4,H]` or `x[H]`; `m1/m3`: `logits[V]`; `m2`: `part_val[256]` |
| `+0x18` | `u64` | `in_b` | `m0`: `norm_w[H]`; `m1/m3`: unused; `m2`: `part_idx[256]` |
| `+0x20` | `u64` | `aux_ptr` | `m0`: `cpre[4]` (`0` = 1-stream `in_a[H]`) |
| `+0x28` | `u32` | `N` | `m0`: `H` (5120); `m1/m3`: `V` (129280); `m2`: 256 |
| `+0x2C` | `u32` | `mode` | `0`=RMSNorm, `1`=Argmax S1, `2`=Argmax S2, `3`=Argmax 1-WG |
| `+0x30` | `u32` | `flags` | `m0` bit 0: `0` = `norm_w` bf16, `1` = `norm_w` f32 |
| `+0x34` | `u32` | `eps_bits` | `m0` f32 bits (`0` -> `1e-20f = 0x1E3CE508`) |
| `+0x38` | `u64` | `reserved` | 0 |

### 10. Opt-in Clamped SwiGLU in `serving/stq/k_stq_pair1_moe_gu` (+0x78)
- `+0x78`: `f32 swiglu_limit` (`0.0f` = disabled, identical to prior behavior; `10.0f = 0x41200000` clamps `gate = min(gate, 10.0)` and `up = clip(up, -10.0, 10.0)` matching `dsv41_weights.zig:clampedSwiglu`).
- `+0x7C`: `u32 reserved` (0).
