# DeepSeek-V4.1-Flash Attention & Sparse Indexer GPU Kernel ABI

Targets: `gfx1201` (RDNA4 / R9700, hand-assembled NASM) and `gfx1151` (RDNA3.5 / Strix Halo, translated via `arch/gfx1151/translate/plasm_isa.py`).

## Model Geometry & Layer Taxonomy (40 Layers)

- **Attention:** `H = 64` Q heads, `1` shared KV head (`K == V`), `head_dim = 512`, `rope_dim = 64` (tail channels `448..511`, adjacent pairs), `q_lora = 1280`, `o_groups = 8`, `o_lora = 1024` (`group_in = 4096`), `sliding_window = 128`, `rms_norm_eps = 1e-20f` (`0x1E3CE508`), `attn_scale = 1 / sqrt(512) = 0.044194174f` (`0x3D3504F3`).
- **RoPE Tables (`f32[32]`):**
  - `freqs_plain` (layers `0..1`, `compress_ratio = 0`): `1 / 10000^(2i / 64)`.
  - `freqs_yarn` (layers `2..39`, `compress_ratio > 0`): `theta = 160000`, YaRN `factor = 16`, `orig_max_pos = 65536`, `beta_fast = 32`, `beta_slow = 1` (exact `dsv41_qat.zig:invFreqs`).
- **Layer Types:**
  - **L0..L1 (`compress_ratio = 0`):** Sliding-window-128 only, plain RoPE.
  - **L2, L8, L14 (`compress_ratio = 2`, KV source + index owner):** Softmax-gated 2-to-1 KV compression (emits on odd `pos`, rotated at `g * 2 = pos - 1`), owns `comp_kv_cache` + `idx_k_cache`, runs direct indexer scan + top-512.
  - **L3..7, L9..13, L15..19 (`compress_ratio = 2`, consumer):** Window-128 + reuses latest KV source's `comp_kv_cache` and latest index source's `topk_idx`.
  - **L20 (`compress_ratio = 1`, KV source + index owner + candidate source):** 1-to-1 RMSNorm KV compression, owns `comp_kv_cache` + `idx_k_cache`, computes fused 8-key block maxima (newest block pinned to `+INF`) and top-2048 `cand_block_ids` + top-512 `topk_idx`.
  - **L24, L28, L32, L36 (`compress_ratio = 1`, index source only):** Scores L20's `idx_k_cache` via L20's `cand_block_ids` (gather mode when `ceil(seen/8) > 2048`, direct otherwise) and selects top-512 `topk_idx`.
  - **L21..23, L25..27, L29..31, L33..35, L37..39 (`compress_ratio = 1`, consumer):** Window-128 + reuses L20's `comp_kv_cache` and latest index source's `topk_idx`.

## KV Cache & Scratch Layout

| Buffer | Count | Shape & Dtype | Row Stride | Notes |
|---|---|---|---|---|
| `win_ring[L]` | 40 | `bf16[ring_cap, 512]` | 1024 B | Per-layer ring (`ring_cap >= 128`, power of 2 fastest) |
| `comp_kv_cache[src]` | 4 (`L2,8,14,20`) | `bf16[max_comp, 512]` | 1024 B | `max_comp = max_ctx / ratio` |
| `idx_k_cache[src]` | 4 (`L2,8,14,20`) | `bf16[max_comp, 128]` | 256 B | Owned by KV+index sources |
| `pend_kv[src]`, `pend_gate[src]` | 3 (`L2,8,14`) | `f32[512]` | 2048 B | Holds even token (`pos % 2 == 0`) for ratio-2 pooling |
| `scores_scratch` | 1 (reused) | `f32[max_comp]` | 4 B/key | Indexer score scratch (max 4 MiB at 1M ctx) |
| `bmax_scratch` | 1 (reused) | `f32[ceil(max_comp/8)]` | 4 B/blk | L20 block maxima scratch (512 KiB at 1M ctx) |
| `cand_block_ids` | 1 (reused) | `i32[2048]` | 8 KiB | L20 top-2048 candidate block IDs (ascending, `-1` invalid) |
| `topk_idx` | 1 (reused) | `i32[n_tok, 512]` | 2 KiB/tok | Active top-512 compressed indices (ascending, `-1` invalid) |

Norm weights (`q_norm[1280]`, `kv_norm[512]`, `comp_norm[512]`, `idx_k_norm[128]`) and `sinks[64]` are resident `f32`.

---

## Kernel 1: `k_dsv41_qk_rope_kv_store`

- **VGPRs:** 32 | **LDS:** 64 B | **Kernarg:** 128 B
- **Modes:**
  - `mode = 0`: Q tail-RoPE (`64 * n_tok` WGs) + KV RMSNorm/tail-RoPE/bf16 ring store (`n_tok` WGs) + optional KV source compression (`1` WG sequential over `n_tok` when `compress_ratio > 0`).
    - Launch: `block_x = 256`, `grid_x = (65 * n_tok + (is_kv_source ? 1 : 0)) * 256`, `lds = 64`.
    - Note: passing `grid_x = 64 * n_tok * 256` runs Q tail-RoPE only (useful if ring is already populated).
  - `mode = 1`: Indexer Q tail-RoPE (`32 * n_tok` WGs, `D = 128`, tail `64..127`) + optional Indexer K RMSNorm/tail-RoPE/bf16 store (`n_emit` WGs for owners `[2,8,14,20]`, where `n_emit = (pos0 + n_tok)/r - pos0/r`).
    - Launch: `block_x = 64`, `grid_x = (32 * n_tok + n_emit) * 64`, `lds = 64`.
  - `mode = 2`: `q_lora` RMSNorm (`D = 1280`, `eps = 1e-20`).
    - Launch: `block_x = 256`, `grid_x = n_tok * 256`, `lds = 64`.

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `Q_out` | `f32[n_tok,64,512]` (m0) / `idx_q_out` `f32[n_tok,32,128]` (m1) / `qr_out` `f32[n_tok,1280]` (m2) |
| `+0x08` | `u64` | `Q_in` | Input matching `Q_out` (may alias `Q_out` in-place) |
| `+0x10` | `u64` | `KV_in` | `f32[n_tok,512]` (m0) / `idx_k_in` `f32[n_emit,128]` (m1) |
| `+0x18` | `u64` | `kv_norm` | `f32[512]` (m0) / `idx_k_norm` `f32[128]` (m1) / `q_norm` `f32[1280]` (m2) |
| `+0x20` | `u64` | `win_ring` | `bf16[ring_cap,512]` (m0) / `idx_k_cache` `bf16[max_comp,128]` (m1) |
| `+0x28` | `u64` | `freqs` | `f32[32]` (`freqs_plain` for L0..1, `freqs_yarn` for L2..39) |
| `+0x30` | `u64` | `comp_kv_in` | `f32[n_tok,512]` (m0, KV sources only) |
| `+0x38` | `u64` | `comp_gate_in` | `f32[n_tok,512]` (m0, ratio=2 KV sources `[2,8,14]` only) |
| `+0x40` | `u64` | `comp_norm` | `f32[512]` (m0, KV sources only) |
| `+0x48` | `u64` | `pend_kv` | `f32[512]` (m0, ratio=2 pending buffer) |
| `+0x50` | `u64` | `pend_gate` | `f32[512]` (m0, ratio=2 pending buffer) |
| `+0x58` | `u64` | `latent_out` | `f32[n_emit,512]` unrotated latent for `idx_wk` (m0, NULL to skip) |
| `+0x60` | `u64` | `comp_kv_cache` | `bf16[max_comp,512]` (m0, KV sources only) |
| `+0x68` | `u32` | `pos0` | Sequence position of token 0 |
| `+0x6C` | `u32` | `n_tok` | Batch token count (`>= 1`) |
| `+0x70` | `u32` | `ring_cap` | Sliding window ring capacity (`>= 128`) |
| `+0x74` | `u32` | `compress_ratio` | `0` (window/non-src), `1` (L20), or `2` (L2/8/14) |
| `+0x78` | `u32` | `mode` | `0`, `1`, or `2` |
| `+0x7C` | `f32` | `eps` | `1e-20f` (`0x1E3CE508`) |

---

## Kernel 2: `k_dsv41_index_score_topk`

- **VGPRs:** 64 | **LDS:** 16384 B | **Kernarg:** 96 B
- **Modes:**
  - `mode = 0`: Direct scan over `[0, seen)` keys (wave-private 2 KiB swizzled LDS for coalesced 64B `idx_k` staging; `idx_q` and `idx_w` loaded via SMEM `s_load_b256`). If `block_max_out != NULL` (L20), also computes 8-key block maxima via DPP and pins block `(seen - 1) >> 3` to `+INF`.
    - Launch: `block_x = 256`, `grid_x = ceil(seen / 256) * 256`, `lds = 16384`.
  - `mode = 1`: Candidate-block gather scan (L24/28/32/36) over `n_items = n_cand_blocks * 8` slots using `cand_blocks_in`.
    - Launch: `block_x = 256`, `grid_x = ceil(n_items / 256) * 256`, `lds = 16384`.
  - `mode = 2`: Exact 8+8+8+8 radix top-K selector (`sushi_float_key_nan_high`, lower index wins ties, ascending output, `-1` pad when `n_items < topk_k`).
    - Launch: `block_x = 256`, `grid_x = 256`, `lds = 16384` (uses 1280 B).
    - `flags`: bit 0 (`1`) maps `-INF` entries to `-1`; bit 1 (`2`) remaps local gather slot `s` to `cand_blocks_in[s >> 3] * 8 + (s & 7)` (`-1` if `< 0` or `>= seen`).

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `scores` | `f32[n_items]` (m0/m1 out, m2 in) |
| `+0x08` | `u64` | `idx_q` | `f32[32, 128]` (m0/m1) |
| `+0x10` | `u64` | `idx_k_cache` | `bf16[max_comp, 128]` (m0/m1) |
| `+0x18` | `u64` | `idx_w` | `f32[32]` (m0/m1) |
| `+0x20` | `u64` | `cand_blocks_in` | `i32[n_cand_blocks]` (m1 gather / m2 remap, NULL else) |
| `+0x28` | `u64` | `block_max_out` | `f32[ceil(seen/8)]` (m0 L20 only, NULL else) |
| `+0x30` | `u64` | `topk_out` | `i32[topk_k]` (m2 out) |
| `+0x38` | `u32` | `seen` | `(pos + 1) / compress_ratio` |
| `+0x3C` | `u32` | `n_items` | m0: `seen`, m1: `n_cand_blocks * 8`, m2: score count |
| `+0x40` | `u32` | `topk_k` | m2: `512` (keys) or `2048` (L20 candidate blocks) |
| `+0x44` | `u32` | `mode` | `0` (direct), `1` (gather), `2` (radix top-K) |
| `+0x48` | `u32` | `flags` | m2: `0` (direct keys), `1` (L20 cand blocks), `3` (gather remap) |
| `+0x4C` | `f32` | `wscale` | `0.015625f` (`0x3C800000`) |

---

## Kernel 3: `k_dsv41_csa_attn`

- **VGPRs:** 64 | **LDS:** 8256 B | **Kernarg:** 96 B
- **Launch:** `block_x = 128` (4 Wave32s), `grid_x = (n_tok * 64) * 128`, `lds = 8256`.
- Exact FP32 online softmax across `win_ring` (`<= 128`) + `comp_kv_cache` (`<= 512`, entries `< 0` or `>= n_comp` skipped) + per-head `sinks[64]` (denominator only), followed by inverse tail-64 RoPE.

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `out` | `f32[n_tok,64,512]` (`out_grouped=0`) or `f32[8,n_tok,4096]` (`out_grouped=1`) |
| `+0x08` | `u64` | `Q` | `f32[n_tok,64,512]` (forward tail-RoPE applied) |
| `+0x10` | `u64` | `win_ring` | `bf16[ring_cap,512]` |
| `+0x18` | `u64` | `comp_kv_cache` | `bf16[max_comp,512]` (NULL if `compress_ratio == 0`) |
| `+0x20` | `u64` | `topk_idx` | `i32[n_tok,topk_k]` (NULL if `topk_k == 0`) |
| `+0x28` | `u64` | `sinks` | `f32[64]` |
| `+0x30` | `u64` | `freqs` | `f32[32]` (for inverse tail-64 RoPE) |
| `+0x38` | `u32` | `pos0` | Position of token 0 |
| `+0x3C` | `u32` | `n_tok` | Batch tokens (`>= 1`) |
| `+0x40` | `u32` | `window` | `128` |
| `+0x44` | `u32` | `ring_cap` | Ring capacity (`>= 128`) |
| `+0x48` | `u32` | `n_comp` | Valid rows in `comp_kv_cache` (`0` if `compress_ratio == 0`) |
| `+0x4C` | `u32` | `topk_k` | Width of `topk_idx` (`512`, or `0` if none) |
| `+0x50` | `u32` | `compress_ratio` | `0`, `1`, or `2` |
| `+0x54` | `u32` | `floor_pos` | Minimum attended window pos (`0` normal, `>0` CED tail) |
| `+0x58` | `u32` | `out_grouped` | `0` flat `[n_tok,64,512]`, `1` grouped `[8,n_tok,4096]` |
| `+0x5C` | `f32` | `scale` | `0.044194174f` (`0x3D3504F3`) |

---

## Kernel 4: `k_dsv41_grouped_olora`

- **VGPRs:** 32 | **LDS:** 0 B | **Kernarg:** 64 B
- Bridges `k_dsv41_csa_attn` (`[n_tok, 64, 512]`) and `k_stq_spec1_gemv` (`wo_a` 8 groups of `4096 -> 1024`, then `wo_b` `8192 -> 5120`), or runs dense grouped `wo_a` directly.
- Note: for `n_tok = 1`, `[1, 64, 512]` is already `[8, 1, 4096]`, and launching `k_stq_spec1_gemv` for group `g = 0..7` with `y = mid + g*1024*4`, `y_stride_bytes = 8192*4` writes `[n_tok, 8192]` directly with zero repack. For `n_tok > 1`, `k_dsv41_csa_attn` with `out_grouped = 1` writes `[8, n_tok, 4096]` directly.

| Offset | Type | Field | Description |
|---|---|---|---|
| `+0x00` | `u64` | `dst` | m0: `f32[8,n_tok,4096]` / m1,m2: `f32[n_tok,8192]` |
| `+0x08` | `u64` | `src` | m0: `f32[n_tok,64,512]` / m1: `f32[8,n_tok,1024]` / m2: `[n_tok,64,512]` or `[8,n_tok,4096]` |
| `+0x10` | `u64` | `w_oa` | m2 only: `f32[8,1024,4096]` |
| `+0x18` | `u32` | `n_tok` | Batch tokens (`>= 1`) |
| `+0x1C` | `u32` | `mode` | `0` repack, `1` interleave, `2` dense grouped `wo_a` |
| `+0x20` | `u32` | `src_grouped` | m2 only: `0` flat input, `1` grouped `[8,n_tok,4096]` input |
| `+0x24` | `u32` | `o_groups` | `8` |
| `+0x28` | `u32` | `group_in` | `4096` |
| `+0x2C` | `u32` | `o_lora_rank` | `1024` |

Launch:
- `mode 0 / 1`: `block_x = 256`, `grid_x = (n_tok * 8) * 256`, `lds = 0`.
- `mode 2`: `block_x = 256`, `grid_x = (n_tok * 8 * (o_lora_rank / 8)) * 256`, `lds = 0`.
