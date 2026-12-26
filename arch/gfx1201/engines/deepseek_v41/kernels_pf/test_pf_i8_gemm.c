// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// test_pf_i8_gemm.c - Standalone Parity & Peak-TOPS Benchmark Harness for
// DeepSeek-V4.1-Flash Decode-Once INT8 WMMA Prefill Pipeline on BOTH
// RDNA4 (gfx1201 / R9700) and RDNA3.5 (gfx1151 / Strix Halo).
// ============================================================================

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern int64_t kfd_init(void);
extern void *kfd_alloc(uint64_t size, uint64_t flags);
extern int64_t kfd_dispatch(void *kernel_desc_va, void *kernarg_va,
                            uint32_t grid_x, uint32_t block_x, uint32_t lds_bytes);
extern void kfd_fini(void);

#ifdef DSV41_ARCH_GFX1201
extern void kfd_hdp_flush(void);
static inline void pf_hdp_flush(void) { kfd_hdp_flush(); }
static const char *ARCH_NAME = "gfx1201";
#else
static inline void pf_hdp_flush(void) {}
static const char *ARCH_NAME = "gfx1151";
#endif

#define KFD_ALLOC_GTT_COHERENT 0xA6000002ULL
#define KFD_ALLOC_GTT_EXEC     0xE6000002ULL
#define KFD_ALLOC_VRAM_PUBLIC  0xB0000001ULL

static const uint32_t PAIR1_GPU_TBL[21 * 4] = {
    0x58F41BF3u, 29u, 0x8ED78C13u, 0x8EEE8C03u,
    0x58F41BF3u, 29u, 0x8ED78C13u, 0x8EEE8C03u,
    0x7AA2BE15u, 29u, 0x8ED78C13u, 0x8ECE8C03u,
    0x7B229E11u, 29u, 0x8ED78C13u, 0x8ECE8C03u,
    0x3B22BE15u, 29u, 0x8ED78C13u, 0x8ECE8C03u,
    0x46C63E17u, 13u, 0x8F9A8E6Eu, 0x8E258FFEu,
    0x46C63E17u, 13u, 0x8F9A8E6Eu, 0x8E258FFEu,
    0x46C63E17u, 13u, 0x8E6E8F9Au, 0x8E258FFEu,
    0x46C63E17u, 13u, 0x8F9A8E6Eu, 0x8E258FFEu,
    0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu,
    0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu,
    0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu,
    0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu,
    0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu,
    0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu,
    0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu,
    0x82439F67u, 13u, 0x8E6E8F9Au, 0x8E258FAEu,
    0xE2C7FC0Du, 13u, 0x8F408FB0u, 0x8F918F89u,
    0xE2C7FC0Du, 13u, 0x8F408FA0u, 0x8F118FC9u,
    0xE2C7FC0Du, 13u, 0x8F408FA0u, 0x8F118FC9u,
    0xE2C7FC0Du, 13u, 0x8F408FA0u, 0x8F118FC9u,
};

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void *load_blob(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: open %s: %s\n", path, strerror(errno));
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint64_t alloc_sz = ((uint64_t)sz + 4096u + 4095u) & ~4095ULL;
    void *va = kfd_alloc(alloc_sz, KFD_ALLOC_GTT_EXEC);
    if (!va) { fprintf(stderr, "ERROR: kfd_alloc EXEC failed\n"); exit(2); }
    memset(va, 0, alloc_sz);
    if ((long)fread(va, 1, (size_t)sz, f) != sz) exit(2);
    fclose(f);
    return va;
}

static void *alloc_gtt(size_t bytes) {
    uint64_t sz = ((uint64_t)bytes + 4095u) & ~4095ULL;
    if (sz == 0) sz = 4096;
    void *p = kfd_alloc(sz, KFD_ALLOC_GTT_COHERENT);
    if (!p) { fprintf(stderr, "ERROR: kfd_alloc GTT (%zu B) failed\n", bytes); exit(2); }
    memset(p, 0, sz);
    return p;
}

static void *alloc_vram(size_t bytes) {
    uint64_t sz = ((uint64_t)bytes + 4095u) & ~4095ULL;
    if (sz == 0) sz = 4096;
    void *p = kfd_alloc(sz, KFD_ALLOC_VRAM_PUBLIC);
    if (!p) { fprintf(stderr, "ERROR: kfd_alloc VRAM (%zu B) failed\n", bytes); exit(2); }
    memset(p, 0, sz);
    return p;
}

static void check_rc(int64_t rc, const char *name) {
    if (rc != 0) {
        fprintf(stderr, "FAIL: kfd_dispatch(%s) rc=%lld\n", name, (long long)rc);
        exit(3);
    }
}

static uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}

// Deterministic xorshift32 PRNG + fp16 helper
static uint32_t rng_state = 0x12345678u;
static uint32_t rng_u32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}
static float rng_f32(void) {
    // Approximate Gaussian via sum of 4 uniforms in [-1, 1]
    float s = 0.0f;
    for (int i = 0; i < 4; i++) {
        s += ((float)(rng_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    return s * 0.5f;
}
static uint16_t f32_to_fp16(float f) {
    uint32_t u = f32_bits(f);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

static void fill_rand_f32(float *dst_vram, size_t n, float scale) {
    float *tmp = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) tmp[i] = rng_f32() * scale;
    memcpy(dst_vram, tmp, n * sizeof(float));
    free(tmp);
}
static void fill_rand_sign_fp16(uint16_t *dst_vram, size_t n) {
    uint16_t *tmp = (uint16_t *)malloc(n * sizeof(uint16_t));
    for (size_t i = 0; i < n; i++) {
        float v = (rng_u32() & 1u) ? 1.0f : -1.0f;
        float mag = 0.5f + ((float)(rng_u32() & 255u) / 255.0f);
        tmp[i] = f32_to_fp16(v * mag);
    }
    memcpy(dst_vram, tmp, n * sizeof(uint16_t));
    free(tmp);
}
static void fill_rand_u16(uint16_t *dst_vram, size_t n) {
    uint16_t *tmp = (uint16_t *)malloc(n * sizeof(uint16_t));
    for (size_t i = 0; i < n; i++) tmp[i] = (uint16_t)(rng_u32() & 0xFFFFu);
    memcpy(dst_vram, tmp, n * sizeof(uint16_t));
    free(tmp);
}

// Parity metrics
typedef struct {
    double rel_l2;
    double cos_sim;
    double max_abs;
    int nans;
} ParityRes;

static ParityRes compare_f32(const float *got_vram, const float *ref_vram, size_t n) {
    // On discrete GPUs (gfx1201), uncached PCIe BAR reads are ~2-5 MB/s; sample <= 32K
    // strided elements on giant matrices so parity check finishes in <50 ms!
    size_t step = (n > 32768u) ? (n / 32768u) : 1u;
    size_t cnt = (n + step - 1u) / step;
    double sse = 0.0, ssr = 0.0, ssg = 0.0, dot = 0.0, ma = 0.0;
    int nans = 0;
    for (size_t idx = 0; idx < cnt; idx++) {
        size_t i = idx * step;
        float g = got_vram[i];
        float r = ref_vram[i];
        if (isnan(g) || isinf(g) || isnan(r) || isinf(r)) {
            nans++;
            continue;
        }
        double dg = (double)g, dr = (double)r;
        double d = fabs(dg - dr);
        if (d > ma) ma = d;
        sse += d * d;
        ssr += dr * dr;
        ssg += dg * dg;
        dot += dg * dr;
    }
    ParityRes pr;
    pr.rel_l2 = (ssr > 0.0) ? sqrt(sse / ssr) : sqrt(sse);
    pr.cos_sim = (ssr > 0.0 && ssg > 0.0) ? (dot / sqrt(ssr * ssg)) : 0.0;
    pr.max_abs = ma;
    pr.nans = nans;
    return pr;
}

static int report_parity(const char *name, const float *got, const float *ref, size_t n,
                         double max_rel_l2, double min_cos) {
    ParityRes pr = compare_f32(got, ref, n);
    int ok = (pr.nans == 0) && (pr.rel_l2 <= max_rel_l2) && (pr.cos_sim >= min_cos);
    printf("  [%s] %-42s rel_l2=%.4f%%  cos=%.6f  max_abs=%.3e  nan=%d\n",
           ok ? "PASS" : "FAIL", name, pr.rel_l2 * 100.0, pr.cos_sim, pr.max_abs, pr.nans);
    return ok ? 0 : 1;
}

// Kernarg structs (exact ABI match)
typedef struct {
    uint64_t out_fp16, x_f32, suh_fp16;
    uint32_t B, K, G, x_row_stride, x_group_stride, reserved;
} KaHad128;

typedef struct {
    uint64_t y_f32, trellis, x_h_fp16, svh_fp16;
    uint32_t N, K, B, y_row_stride, y_group_stride, G, split_k, split_out_stride;
    uint32_t mult, mask, win_mask, tile_order, x_row_stride, x_group_stride;
    uint64_t reserved;
} KaSpec1Pf;

typedef struct {
    uint64_t out_f32, x_f32, gate_ptrs, up_ptrs;
    uint64_t gate_suh_ptrs, gate_svh_ptrs, up_suh_ptrs, up_svh_ptrs;
    uint64_t gate_n, up_n, uniq_cnt, uniq_off;
    uint64_t tok_list, slot_list, pair1_table;
    uint32_t K, N, topk, flags, swiglu_limit_bits, reserved;
} KaMoeGuPf;

typedef struct {
    uint64_t dn_slot_f32, exp_in_f32, topk_w, dn_ptrs;
    uint64_t dn_suh_ptrs, dn_svh_ptrs, dn_n, uniq_cnt;
    uint64_t uniq_off, tok_list, slot_list, pair1_table;
    uint32_t K, N, topk, flags;
    uint64_t reserved[2];
} KaMoeDnPf;

typedef struct {
    uint64_t x_i8, x_scale, x_f32, suh_fp16, tok_list, slot_list, row_exp;
    uint32_t B, K, G, x_row_stride, x_group_stride, topk, flags;
    uint32_t reserved[3];
} KaHad128Q8;

typedef struct {
    uint64_t w_i8, w_scale, trellis, pair1_table, n_arr;
    uint32_t N, K, G, U, fmt, flags, n_val, mult, mask, win_mask;
    uint64_t reserved[2];
} KaStqDequantI8;

typedef struct {
    uint64_t y_f32, w_i8, w_scale, x_i8, x_scale, svh_fp16, aux_f32;
    uint64_t uniq_cnt, uniq_off, tok_list, slot_list;
    uint32_t N, K, M, G, U, max_bm, y_row_stride, y_group_stride, topk, flags, fparam0;
    uint32_t reserved[3];
} KaWmmaI8Gemm;

typedef struct {
    void *k_had_fp16;
    void *k_spec1_n64;
    void *k_spec1_n96;
    void *k_moe_gu;
    void *k_moe_dn;
    void *k_had_q8;
    void *k_dequant_i8;
    void *k_gemm_i8;
    void *d_pair1_tbl;
} Kernels;

static int run_trunk_test(const Kernels *ks, const char *label,
                          uint32_t G, uint32_t M, uint32_t N, uint32_t K,
                          uint32_t fmt, uint32_t tile_order, int do_bench) {
    uint32_t n_rate = (fmt == 0) ? 64u : 96u;
    size_t t_bytes = (size_t)G * (K / 16) * (N / 16) * n_rate * 2;
    uint32_t y_rs = (G > 1) ? (G * N * 4) : (N * 4);
    uint32_t y_gs = (G > 1) ? (N * 4) : 0u;
    size_t y_elems = (size_t)G * M * N;

    void *d_x       = alloc_vram((size_t)G * M * K * 4);
    void *d_suh     = alloc_vram((size_t)G * K * 2);
    void *d_svh     = alloc_vram((size_t)G * N * 2);
    void *d_t       = alloc_vram(t_bytes);
    void *d_xh      = alloc_vram((size_t)G * M * K * 2);
    void *d_y_ref   = alloc_vram(y_elems * 4);
    void *d_xi8     = alloc_vram((size_t)G * M * K);
    void *d_xsc     = alloc_vram((size_t)G * (K / 128) * M * 4);
    void *d_wi8     = alloc_vram((size_t)G * N * K);
    void *d_wsc     = alloc_vram((size_t)G * (K / 128) * N * 4);
    void *d_y_i8    = alloc_vram(y_elems * 4);

    fill_rand_f32((float *)d_x, (size_t)G * M * K, 1.0f);
    fill_rand_sign_fp16((uint16_t *)d_suh, (size_t)G * K);
    fill_rand_sign_fp16((uint16_t *)d_svh, (size_t)G * N);
    fill_rand_u16((uint16_t *)d_t, t_bytes / 2);
    pf_hdp_flush();

    // Baseline FP16 WMMA kernargs
    KaHad128 *ka_hf = (KaHad128 *)alloc_gtt(sizeof(KaHad128));
    ka_hf->out_fp16 = (uint64_t)d_xh;
    ka_hf->x_f32    = (uint64_t)d_x;
    ka_hf->suh_fp16 = (uint64_t)d_suh;
    ka_hf->B = M; ka_hf->K = K; ka_hf->G = G;

    KaSpec1Pf *ka_sf = (KaSpec1Pf *)alloc_gtt(sizeof(KaSpec1Pf));
    ka_sf->y_f32 = (uint64_t)d_y_ref;
    ka_sf->trellis = (uint64_t)d_t;
    ka_sf->x_h_fp16 = (uint64_t)d_xh;
    ka_sf->svh_fp16 = (uint64_t)d_svh;
    ka_sf->N = N; ka_sf->K = K; ka_sf->B = M; ka_sf->G = G;
    ka_sf->y_row_stride = y_rs; ka_sf->y_group_stride = y_gs;
    ka_sf->split_k = 1; ka_sf->tile_order = tile_order;

    uint32_t g_had = (((G * M * (K / 128)) + 3u) / 4u) * 128u;
    uint32_t n_bm = (M + 63u) / 64u;
    uint32_t g_sf = (G * n_bm * (N / 128)) * 256u;
    void *k_ref = (fmt == 0) ? ks->k_spec1_n64 : ks->k_spec1_n96;

    check_rc(kfd_dispatch(ks->k_had_fp16, ka_hf, g_had, 128, 0), "had_fp16");
    check_rc(kfd_dispatch(k_ref, ka_sf, g_sf, 256, 8192), "spec1_ref");

    // New INT8 Decode-Once pipeline kernargs
    KaHad128Q8 *ka_hq = (KaHad128Q8 *)alloc_gtt(sizeof(KaHad128Q8));
    ka_hq->x_i8 = (uint64_t)d_xi8;
    ka_hq->x_scale = (uint64_t)d_xsc;
    ka_hq->x_f32 = (uint64_t)d_x;
    ka_hq->suh_fp16 = (uint64_t)d_suh;
    ka_hq->B = M; ka_hq->K = K; ka_hq->G = G;

    KaStqDequantI8 *ka_dq = (KaStqDequantI8 *)alloc_gtt(sizeof(KaStqDequantI8));
    ka_dq->w_i8 = (uint64_t)d_wi8;
    ka_dq->w_scale = (uint64_t)d_wsc;
    ka_dq->trellis = (uint64_t)d_t;
    ka_dq->N = N; ka_dq->K = K; ka_dq->G = G; ka_dq->U = 1;
    ka_dq->fmt = fmt; ka_dq->flags = tile_order;

    KaWmmaI8Gemm *ka_gm = (KaWmmaI8Gemm *)alloc_gtt(sizeof(KaWmmaI8Gemm));
    ka_gm->y_f32 = (uint64_t)d_y_i8;
    ka_gm->w_i8 = (uint64_t)d_wi8;
    ka_gm->w_scale = (uint64_t)d_wsc;
    ka_gm->x_i8 = (uint64_t)d_xi8;
    ka_gm->x_scale = (uint64_t)d_xsc;
    ka_gm->svh_fp16 = (uint64_t)d_svh;
    ka_gm->N = N; ka_gm->K = K; ka_gm->M = M; ka_gm->G = G; ka_gm->U = 1;
    uint32_t n_bm_i8 = (M + 63u) / 64u;
    ka_gm->max_bm = n_bm_i8;
    ka_gm->y_row_stride = y_rs; ka_gm->y_group_stride = y_gs;

    uint32_t g_dq = (((G * (K / 128) * (N / 16)) + 3u) / 4u) * 128u;
    uint32_t g_gm = (G * (N / 128) * n_bm_i8) * 128u;

    check_rc(kfd_dispatch(ks->k_had_q8, ka_hq, g_had, 128, 0), "had_q8");
    check_rc(kfd_dispatch(ks->k_dequant_i8, ka_dq, g_dq, 128, 0), "dequant_i8");
    check_rc(kfd_dispatch(ks->k_gemm_i8, ka_gm, g_gm, 128, 24576), "gemm_i8");
    pf_hdp_flush();

    int fail = report_parity(label, (const float *)d_y_i8, (const float *)d_y_ref,
                             y_elems, 0.010, 0.9999);

    if (do_bench) {
        const int WARM = 3, ITERS = 10;
        double ops = 2.0 * (double)G * (double)M * (double)N * (double)K;

        for (int i = 0; i < WARM; i++) {
            kfd_dispatch(ks->k_had_fp16, ka_hf, g_had, 128, 0);
            kfd_dispatch(k_ref, ka_sf, g_sf, 256, 8192);
        }
        double t0 = now_ms();
        for (int i = 0; i < ITERS; i++) {
            kfd_dispatch(ks->k_had_fp16, ka_hf, g_had, 128, 0);
            kfd_dispatch(k_ref, ka_sf, g_sf, 256, 8192);
        }
        double ref_ms = (now_ms() - t0) / ITERS;

        for (int i = 0; i < WARM; i++) {
            kfd_dispatch(ks->k_had_q8, ka_hq, g_had, 128, 0);
            kfd_dispatch(ks->k_dequant_i8, ka_dq, g_dq, 128, 0);
            kfd_dispatch(ks->k_gemm_i8, ka_gm, g_gm, 128, 24576);
        }
        double t_had = now_ms();
        for (int i = 0; i < ITERS; i++) kfd_dispatch(ks->k_had_q8, ka_hq, g_had, 128, 0);
        double had_ms = (now_ms() - t_had) / ITERS;

        double t_dq = now_ms();
        for (int i = 0; i < ITERS; i++) kfd_dispatch(ks->k_dequant_i8, ka_dq, g_dq, 128, 0);
        double dq_ms = (now_ms() - t_dq) / ITERS;

        double t_gm = now_ms();
        for (int i = 0; i < ITERS; i++) kfd_dispatch(ks->k_gemm_i8, ka_gm, g_gm, 128, 24576);
        double gm_ms = (now_ms() - t_gm) / ITERS;

        double comb_ms = dq_ms + gm_ms;
        double tot_ms = had_ms + dq_ms + gm_ms;
        printf("    BENCH %-28s  ref=%.3f ms (%.1f TF) | NEW: had=%.3f + dq=%.3f + gemm=%.3f (%.1f TOPS) | dq+gm=%.3f (%.1f TOPS) | tot=%.3f ms (%.1f TOPS, %.2fx)\n",
               label, ref_ms, ops / (ref_ms * 1e9),
               had_ms, dq_ms, gm_ms, ops / (gm_ms * 1e9),
               comb_ms, ops / (comb_ms * 1e9),
               tot_ms, ops / (tot_ms * 1e9), ref_ms / tot_ms);
    }
    return fail;
}

static int run_moe_test(const Kernels *ks, const char *label,
                        uint32_t U, uint32_t cnt_per_exp, uint32_t K_gu, uint32_t N_gu,
                        int do_bench) {
    // Mixed PAIR1 rates (32 and 48) with w16_18 (win_mode=2) and pair_major (bit0=1)
    uint32_t topk = 6;
    uint32_t total_rows = U * cnt_per_exp;
    uint32_t B_tok = (total_rows + topk - 1u) / topk;
    uint32_t n_bm = (cnt_per_exp + 63u) / 64u;
    uint32_t n_chunks_ref = U * n_bm; // Baseline moe_gu/dn takes cnt <= 64 per chunk

    void *d_x_in    = alloc_vram((size_t)B_tok * K_gu * 4);
    void *d_topk_w  = alloc_vram((size_t)B_tok * topk * 4);
    void *d_mid_ref = alloc_vram((size_t)B_tok * topk * N_gu * 4);
    void *d_dn_ref  = alloc_vram((size_t)B_tok * topk * K_gu * 4);
    void *d_mid_i8  = alloc_vram((size_t)B_tok * topk * N_gu * 4);
    void *d_gate_tmp = alloc_vram((size_t)total_rows * N_gu * 4);
    void *d_dn_i8   = alloc_vram((size_t)B_tok * topk * K_gu * 4);

    // Scratch INT8 buffers (reused across gate -> up -> down!)
    size_t max_w_bytes = (size_t)U * N_gu * K_gu;
    size_t max_wsc_bytes = (size_t)U * ((K_gu > N_gu ? K_gu : N_gu) / 128) * (K_gu > N_gu ? K_gu : N_gu) * 4;
    void *d_wi8 = alloc_vram(max_w_bytes);
    void *d_wsc = alloc_vram(max_wsc_bytes);
    void *d_xi8_g = alloc_vram((size_t)total_rows * K_gu);
    void *d_xsc_g = alloc_vram((size_t)(K_gu / 128) * total_rows * 4);
    void *d_xi8_u = alloc_vram((size_t)total_rows * K_gu);
    void *d_xsc_u = alloc_vram((size_t)(K_gu / 128) * total_rows * 4);
    void *d_xi8_d = alloc_vram((size_t)total_rows * N_gu);
    void *d_xsc_d = alloc_vram((size_t)(N_gu / 128) * total_rows * 4);

    // Realistic RMS-normalized activation scale ~ 1/sqrt(K) so SwiGLU gate is O(1)
    fill_rand_f32((float *)d_x_in, (size_t)B_tok * K_gu, 0.04f);
    fill_rand_f32((float *)d_topk_w, (size_t)B_tok * topk, 0.25f);

    uint64_t *g_ptrs = (uint64_t *)alloc_gtt(U * 8);
    uint64_t *u_ptrs = (uint64_t *)alloc_gtt(U * 8);
    uint64_t *d_ptrs = (uint64_t *)alloc_gtt(U * 8);
    uint64_t *g_suh  = (uint64_t *)alloc_gtt(U * 8);
    uint64_t *g_svh  = (uint64_t *)alloc_gtt(U * 8);
    uint64_t *u_suh  = (uint64_t *)alloc_gtt(U * 8);
    uint64_t *u_svh  = (uint64_t *)alloc_gtt(U * 8);
    uint64_t *d_suh  = (uint64_t *)alloc_gtt(U * 8);
    uint64_t *d_svh  = (uint64_t *)alloc_gtt(U * 8);
    uint32_t *g_n    = (uint32_t *)alloc_gtt(U * 4);
    uint32_t *u_n    = (uint32_t *)alloc_gtt(U * 4);
    uint32_t *d_n    = (uint32_t *)alloc_gtt(U * 4);
    uint32_t *u_cnt  = (uint32_t *)alloc_gtt(U * 4);
    uint32_t *u_off  = (uint32_t *)alloc_gtt(U * 4);

    // Ref chunked arrays (cnt <= 64)
    uint64_t *rg_ptrs = (uint64_t *)alloc_gtt(n_chunks_ref * 8);
    uint64_t *ru_ptrs = (uint64_t *)alloc_gtt(n_chunks_ref * 8);
    uint64_t *rd_ptrs = (uint64_t *)alloc_gtt(n_chunks_ref * 8);
    uint64_t *rg_suh  = (uint64_t *)alloc_gtt(n_chunks_ref * 8);
    uint64_t *rg_svh  = (uint64_t *)alloc_gtt(n_chunks_ref * 8);
    uint64_t *ru_suh  = (uint64_t *)alloc_gtt(n_chunks_ref * 8);
    uint64_t *ru_svh  = (uint64_t *)alloc_gtt(n_chunks_ref * 8);
    uint64_t *rd_suh  = (uint64_t *)alloc_gtt(n_chunks_ref * 8);
    uint64_t *rd_svh  = (uint64_t *)alloc_gtt(n_chunks_ref * 8);
    uint32_t *rg_n    = (uint32_t *)alloc_gtt(n_chunks_ref * 4);
    uint32_t *ru_n    = (uint32_t *)alloc_gtt(n_chunks_ref * 4);
    uint32_t *rd_n    = (uint32_t *)alloc_gtt(n_chunks_ref * 4);
    uint32_t *r_cnt   = (uint32_t *)alloc_gtt(n_chunks_ref * 4);
    uint32_t *r_off   = (uint32_t *)alloc_gtt(n_chunks_ref * 4);

    uint32_t *tok_list  = (uint32_t *)alloc_gtt(total_rows * 4);
    uint32_t *slot_list = (uint32_t *)alloc_gtt(total_rows * 4);
    uint32_t *row_exp   = (uint32_t *)alloc_gtt(total_rows * 4);

    uint32_t rc_idx = 0;
    for (uint32_t e = 0; e < U; e++) {
        uint32_t nr = (e & 1u) ? 48u : 32u;
        size_t t_sz = (size_t)(K_gu / 16) * (N_gu / 16) * nr * 2;
        void *gt = alloc_vram(t_sz); fill_rand_u16((uint16_t *)gt, t_sz / 2);
        void *ut = alloc_vram(t_sz); fill_rand_u16((uint16_t *)ut, t_sz / 2);
        void *dt = alloc_vram(t_sz); fill_rand_u16((uint16_t *)dt, t_sz / 2);
        void *gs = alloc_vram(K_gu * 2); fill_rand_sign_fp16((uint16_t *)gs, K_gu);
        void *gv = alloc_vram(N_gu * 2); fill_rand_sign_fp16((uint16_t *)gv, N_gu);
        void *us = alloc_vram(K_gu * 2); fill_rand_sign_fp16((uint16_t *)us, K_gu);
        void *uv = alloc_vram(N_gu * 2); fill_rand_sign_fp16((uint16_t *)uv, N_gu);
        void *ds = alloc_vram(N_gu * 2); fill_rand_sign_fp16((uint16_t *)ds, N_gu);
        void *dv = alloc_vram(K_gu * 2); fill_rand_sign_fp16((uint16_t *)dv, K_gu);

        g_ptrs[e] = (uint64_t)gt; u_ptrs[e] = (uint64_t)ut; d_ptrs[e] = (uint64_t)dt;
        g_suh[e] = (uint64_t)gs; g_svh[e] = (uint64_t)gv;
        u_suh[e] = (uint64_t)us; u_svh[e] = (uint64_t)uv;
        d_suh[e] = (uint64_t)ds; d_svh[e] = (uint64_t)dv;
        g_n[e] = nr; u_n[e] = nr; d_n[e] = nr;
        u_cnt[e] = cnt_per_exp;
        u_off[e] = e * cnt_per_exp;

        for (uint32_t c = 0; c < n_bm; c++) {
            uint32_t rem = cnt_per_exp - c * 64u;
            rg_ptrs[rc_idx] = g_ptrs[e]; ru_ptrs[rc_idx] = u_ptrs[e]; rd_ptrs[rc_idx] = d_ptrs[e];
            rg_suh[rc_idx] = g_suh[e]; rg_svh[rc_idx] = g_svh[e];
            ru_suh[rc_idx] = u_suh[e]; ru_svh[rc_idx] = u_svh[e];
            rd_suh[rc_idx] = d_suh[e]; rd_svh[rc_idx] = d_svh[e];
            rg_n[rc_idx] = nr; ru_n[rc_idx] = nr; rd_n[rc_idx] = nr;
            r_cnt[rc_idx] = (rem > 64u) ? 64u : rem;
            r_off[rc_idx] = e * cnt_per_exp + c * 64u;
            rc_idx++;
        }
    }
    for (uint32_t r = 0; r < total_rows; r++) {
        tok_list[r] = r / topk;
        slot_list[r] = r % topk;
        row_exp[r] = r / cnt_per_exp;
    }
    pf_hdp_flush();

    // Baseline FP16 WMMA MoE GU + DN
    KaMoeGuPf *ka_rgu = (KaMoeGuPf *)alloc_gtt(sizeof(KaMoeGuPf));
    ka_rgu->out_f32 = (uint64_t)d_mid_ref;
    ka_rgu->x_f32 = (uint64_t)d_x_in;
    ka_rgu->gate_ptrs = (uint64_t)rg_ptrs;
    ka_rgu->up_ptrs = (uint64_t)ru_ptrs;
    ka_rgu->gate_suh_ptrs = (uint64_t)rg_suh;
    ka_rgu->gate_svh_ptrs = (uint64_t)rg_svh;
    ka_rgu->up_suh_ptrs = (uint64_t)ru_suh;
    ka_rgu->up_svh_ptrs = (uint64_t)ru_svh;
    ka_rgu->gate_n = (uint64_t)rg_n;
    ka_rgu->up_n = (uint64_t)ru_n;
    ka_rgu->uniq_cnt = (uint64_t)r_cnt;
    ka_rgu->uniq_off = (uint64_t)r_off;
    ka_rgu->tok_list = (uint64_t)tok_list;
    ka_rgu->slot_list = (uint64_t)slot_list;
    ka_rgu->pair1_table = (uint64_t)ks->d_pair1_tbl;
    ka_rgu->K = K_gu; ka_rgu->N = N_gu; ka_rgu->topk = topk;
    ka_rgu->flags = 1u | (2u << 1); // pair_major + w16_18
    ka_rgu->swiglu_limit_bits = f32_bits(10.0f);

    KaMoeDnPf *ka_rdn = (KaMoeDnPf *)alloc_gtt(sizeof(KaMoeDnPf));
    ka_rdn->dn_slot_f32 = (uint64_t)d_dn_ref;
    ka_rdn->exp_in_f32 = (uint64_t)d_mid_ref;
    ka_rdn->topk_w = (uint64_t)d_topk_w;
    ka_rdn->dn_ptrs = (uint64_t)rd_ptrs;
    ka_rdn->dn_suh_ptrs = (uint64_t)rd_suh;
    ka_rdn->dn_svh_ptrs = (uint64_t)rd_svh;
    ka_rdn->dn_n = (uint64_t)rd_n;
    ka_rdn->uniq_cnt = (uint64_t)r_cnt;
    ka_rdn->uniq_off = (uint64_t)r_off;
    ka_rdn->tok_list = (uint64_t)tok_list;
    ka_rdn->slot_list = (uint64_t)slot_list;
    ka_rdn->pair1_table = (uint64_t)ks->d_pair1_tbl;
    ka_rdn->K = N_gu; ka_rdn->N = K_gu; ka_rdn->topk = topk;
    ka_rdn->flags = 1u | (2u << 1);

    uint32_t g_rgu = n_chunks_ref * (N_gu / 128) * 256u;
    uint32_t g_rdn = n_chunks_ref * (K_gu / 128) * 256u;
    check_rc(kfd_dispatch(ks->k_moe_gu, ka_rgu, g_rgu, 256, 16384), "ref_moe_gu");
    check_rc(kfd_dispatch(ks->k_moe_dn, ka_rdn, g_rdn, 256, 16384), "ref_moe_dn");

    // New INT8 Decode-Once MoE Pipeline:
    //   Step A (Gate): had_q8(gate_suh) + dequant(gate) + gemm(plain -> gate_tmp)
    //   Step B (Up+SwiGLU): had_q8(up_suh) + dequant(up) + gemm(ep_mode=2, gate_tmp -> mid_i8)
    //   Step C (Down): had_q8(dn_suh, slot_list) + dequant(dn) + gemm(ep_mode=1, topk_w -> dn_i8)
    KaHad128Q8 *ka_hg = (KaHad128Q8 *)alloc_gtt(sizeof(KaHad128Q8));
    ka_hg->x_i8 = (uint64_t)d_xi8_g; ka_hg->x_scale = (uint64_t)d_xsc_g;
    ka_hg->x_f32 = (uint64_t)d_x_in; ka_hg->suh_fp16 = (uint64_t)g_suh;
    ka_hg->tok_list = (uint64_t)tok_list; ka_hg->row_exp = (uint64_t)row_exp;
    ka_hg->B = total_rows; ka_hg->K = K_gu; ka_hg->G = 1; ka_hg->flags = 1u;

    KaHad128Q8 *ka_hu = (KaHad128Q8 *)alloc_gtt(sizeof(KaHad128Q8));
    ka_hu->x_i8 = (uint64_t)d_xi8_u; ka_hu->x_scale = (uint64_t)d_xsc_u;
    ka_hu->x_f32 = (uint64_t)d_x_in; ka_hu->suh_fp16 = (uint64_t)u_suh;
    ka_hu->tok_list = (uint64_t)tok_list; ka_hu->row_exp = (uint64_t)row_exp;
    ka_hu->B = total_rows; ka_hu->K = K_gu; ka_hu->G = 1; ka_hu->flags = 1u;

    KaHad128Q8 *ka_hd = (KaHad128Q8 *)alloc_gtt(sizeof(KaHad128Q8));
    ka_hd->x_i8 = (uint64_t)d_xi8_d; ka_hd->x_scale = (uint64_t)d_xsc_d;
    ka_hd->x_f32 = (uint64_t)d_mid_i8; ka_hd->suh_fp16 = (uint64_t)d_suh;
    ka_hd->tok_list = (uint64_t)tok_list; ka_hd->slot_list = (uint64_t)slot_list;
    ka_hd->row_exp = (uint64_t)row_exp;
    ka_hd->B = total_rows; ka_hd->K = N_gu; ka_hd->G = 1; ka_hd->topk = topk; ka_hd->flags = 1u;

    uint32_t dq_flags = 1u | (2u << 1) | (1u << 3); // pair_major + w16_18 + ptr_array
    KaStqDequantI8 *ka_dqg = (KaStqDequantI8 *)alloc_gtt(sizeof(KaStqDequantI8));
    ka_dqg->w_i8 = (uint64_t)d_wi8; ka_dqg->w_scale = (uint64_t)d_wsc;
    ka_dqg->trellis = (uint64_t)g_ptrs; ka_dqg->pair1_table = (uint64_t)ks->d_pair1_tbl;
    ka_dqg->n_arr = (uint64_t)g_n; ka_dqg->N = N_gu; ka_dqg->K = K_gu;
    ka_dqg->G = 1; ka_dqg->U = U; ka_dqg->fmt = 2; ka_dqg->flags = dq_flags;

    KaStqDequantI8 *ka_dqu = (KaStqDequantI8 *)alloc_gtt(sizeof(KaStqDequantI8));
    *ka_dqu = *ka_dqg; ka_dqu->trellis = (uint64_t)u_ptrs; ka_dqu->n_arr = (uint64_t)u_n;

    KaStqDequantI8 *ka_dqd = (KaStqDequantI8 *)alloc_gtt(sizeof(KaStqDequantI8));
    *ka_dqd = *ka_dqg; ka_dqd->trellis = (uint64_t)d_ptrs; ka_dqd->n_arr = (uint64_t)d_n;
    ka_dqd->N = K_gu; ka_dqd->K = N_gu;

    KaWmmaI8Gemm *ka_gmg = (KaWmmaI8Gemm *)alloc_gtt(sizeof(KaWmmaI8Gemm));
    ka_gmg->y_f32 = (uint64_t)d_gate_tmp;
    ka_gmg->w_i8 = (uint64_t)d_wi8; ka_gmg->w_scale = (uint64_t)d_wsc;
    ka_gmg->x_i8 = (uint64_t)d_xi8_g; ka_gmg->x_scale = (uint64_t)d_xsc_g;
    ka_gmg->svh_fp16 = (uint64_t)g_svh;
    ka_gmg->uniq_cnt = (uint64_t)u_cnt; ka_gmg->uniq_off = (uint64_t)u_off;
    ka_gmg->N = N_gu; ka_gmg->K = K_gu; ka_gmg->M = total_rows;
    uint32_t n_bm_i8 = (cnt_per_exp + 63u) / 64u;
    ka_gmg->G = 1; ka_gmg->U = U; ka_gmg->max_bm = n_bm_i8;
    ka_gmg->flags = 1u; // moe_batch + ep_mode=0 (compact gate_tmp)

    KaWmmaI8Gemm *ka_gmu = (KaWmmaI8Gemm *)alloc_gtt(sizeof(KaWmmaI8Gemm));
    *ka_gmu = *ka_gmg;
    ka_gmu->y_f32 = (uint64_t)d_mid_i8;
    ka_gmu->x_i8 = (uint64_t)d_xi8_u; ka_gmu->x_scale = (uint64_t)d_xsc_u;
    ka_gmu->svh_fp16 = (uint64_t)u_svh;
    ka_gmu->aux_f32 = (uint64_t)d_gate_tmp;
    ka_gmu->tok_list = (uint64_t)tok_list; ka_gmu->slot_list = (uint64_t)slot_list;
    ka_gmu->topk = topk;
    ka_gmu->flags = 1u | (2u << 1); // moe_batch + ep_mode=2 (fused clamped SwiGLU + scatter!)
    ka_gmu->fparam0 = f32_bits(10.0f);

    KaWmmaI8Gemm *ka_gmd = (KaWmmaI8Gemm *)alloc_gtt(sizeof(KaWmmaI8Gemm));
    ka_gmd->y_f32 = (uint64_t)d_dn_i8;
    ka_gmd->w_i8 = (uint64_t)d_wi8; ka_gmd->w_scale = (uint64_t)d_wsc;
    ka_gmd->x_i8 = (uint64_t)d_xi8_d; ka_gmd->x_scale = (uint64_t)d_xsc_d;
    ka_gmd->svh_fp16 = (uint64_t)d_svh;
    ka_gmd->aux_f32 = (uint64_t)d_topk_w;
    ka_gmd->uniq_cnt = (uint64_t)u_cnt; ka_gmd->uniq_off = (uint64_t)u_off;
    ka_gmd->tok_list = (uint64_t)tok_list; ka_gmd->slot_list = (uint64_t)slot_list;
    ka_gmd->N = K_gu; ka_gmd->K = N_gu; ka_gmd->M = total_rows;
    ka_gmd->G = 1; ka_gmd->U = U; ka_gmd->max_bm = n_bm_i8; ka_gmd->topk = topk;
    ka_gmd->flags = 1u | (1u << 1); // moe_batch + ep_mode=1 (weighted scatter!)

    uint32_t g_hgu = ((total_rows * (K_gu / 128) + 3u) / 4u) * 128u;
    uint32_t g_hdn = ((total_rows * (N_gu / 128) + 3u) / 4u) * 128u;
    uint32_t g_dqgu = ((U * (K_gu / 128) * (N_gu / 16) + 3u) / 4u) * 128u;
    uint32_t g_dqdn = ((U * (N_gu / 128) * (K_gu / 16) + 3u) / 4u) * 128u;
    uint32_t g_gmgu = U * (N_gu / 128) * n_bm_i8 * 128u;
    uint32_t g_gmdn = U * (K_gu / 128) * n_bm_i8 * 128u;

    check_rc(kfd_dispatch(ks->k_had_q8, ka_hg, g_hgu, 128, 0), "moe_hg");
    check_rc(kfd_dispatch(ks->k_dequant_i8, ka_dqg, g_dqgu, 128, 0), "moe_dqg");
    check_rc(kfd_dispatch(ks->k_gemm_i8, ka_gmg, g_gmgu, 128, 24576), "moe_gmg");
    check_rc(kfd_dispatch(ks->k_had_q8, ka_hu, g_hgu, 128, 0), "moe_hu");
    check_rc(kfd_dispatch(ks->k_dequant_i8, ka_dqu, g_dqgu, 128, 0), "moe_dqu");
    check_rc(kfd_dispatch(ks->k_gemm_i8, ka_gmu, g_gmgu, 128, 24576), "moe_gmu");
    check_rc(kfd_dispatch(ks->k_had_q8, ka_hd, g_hdn, 128, 0), "moe_hd");
    check_rc(kfd_dispatch(ks->k_dequant_i8, ka_dqd, g_dqdn, 128, 0), "moe_dqd");
    check_rc(kfd_dispatch(ks->k_gemm_i8, ka_gmd, g_gmdn, 128, 24576), "moe_gmd");
    pf_hdp_flush();

    char nm[96];
    snprintf(nm, sizeof(nm), "%s [gate+up+SwiGLU]", label);
    int fail = report_parity(nm, (const float *)d_mid_i8, (const float *)d_mid_ref,
                             (size_t)total_rows * N_gu, 0.018, 0.9998);
    snprintf(nm, sizeof(nm), "%s [down+topk_w]", label);
    fail |= report_parity(nm, (const float *)d_dn_i8, (const float *)d_dn_ref,
                          (size_t)total_rows * K_gu, 0.020, 0.9997);

    if (do_bench) {
        const int WARM = 2, ITERS = 8;
        double ops_gu = 2.0 * 2.0 * (double)total_rows * (double)N_gu * (double)K_gu;
        double ops_dn = 2.0 * (double)total_rows * (double)K_gu * (double)N_gu;

        for (int i = 0; i < WARM; i++) {
            kfd_dispatch(ks->k_moe_gu, ka_rgu, g_rgu, 256, 16384);
            kfd_dispatch(ks->k_moe_dn, ka_rdn, g_rdn, 256, 16384);
        }
        double t0 = now_ms();
        for (int i = 0; i < ITERS; i++) kfd_dispatch(ks->k_moe_gu, ka_rgu, g_rgu, 256, 16384);
        double ref_gu_ms = (now_ms() - t0) / ITERS;

        t0 = now_ms();
        for (int i = 0; i < ITERS; i++) kfd_dispatch(ks->k_moe_dn, ka_rdn, g_rdn, 256, 16384);
        double ref_dn_ms = (now_ms() - t0) / ITERS;

        for (int i = 0; i < WARM; i++) {
            kfd_dispatch(ks->k_had_q8, ka_hg, g_hgu, 128, 0);
            kfd_dispatch(ks->k_dequant_i8, ka_dqg, g_dqgu, 128, 0);
            kfd_dispatch(ks->k_gemm_i8, ka_gmg, g_gmgu, 128, 24576);
            kfd_dispatch(ks->k_had_q8, ka_hu, g_hgu, 128, 0);
            kfd_dispatch(ks->k_dequant_i8, ka_dqu, g_dqgu, 128, 0);
            kfd_dispatch(ks->k_gemm_i8, ka_gmu, g_gmgu, 128, 24576);
            kfd_dispatch(ks->k_had_q8, ka_hd, g_hdn, 128, 0);
            kfd_dispatch(ks->k_dequant_i8, ka_dqd, g_dqdn, 128, 0);
            kfd_dispatch(ks->k_gemm_i8, ka_gmd, g_gmdn, 128, 24576);
        }

        // Measure GU breakdown
        t0 = now_ms();
        for (int i = 0; i < ITERS; i++) {
            kfd_dispatch(ks->k_had_q8, ka_hg, g_hgu, 128, 0);
            kfd_dispatch(ks->k_had_q8, ka_hu, g_hgu, 128, 0);
        }
        double gu_had_ms = (now_ms() - t0) / ITERS;

        t0 = now_ms();
        for (int i = 0; i < ITERS; i++) {
            kfd_dispatch(ks->k_dequant_i8, ka_dqg, g_dqgu, 128, 0);
            kfd_dispatch(ks->k_dequant_i8, ka_dqu, g_dqgu, 128, 0);
        }
        double gu_dq_ms = (now_ms() - t0) / ITERS;

        t0 = now_ms();
        for (int i = 0; i < ITERS; i++) {
            kfd_dispatch(ks->k_gemm_i8, ka_gmg, g_gmgu, 128, 24576);
            kfd_dispatch(ks->k_gemm_i8, ka_gmu, g_gmgu, 128, 24576);
        }
        double gu_gm_ms = (now_ms() - t0) / ITERS;
        double gu_comb_ms = gu_dq_ms + gu_gm_ms;
        double gu_tot_ms = gu_had_ms + gu_dq_ms + gu_gm_ms;

        // Measure DN breakdown
        t0 = now_ms();
        for (int i = 0; i < ITERS; i++) kfd_dispatch(ks->k_had_q8, ka_hd, g_hdn, 128, 0);
        double dn_had_ms = (now_ms() - t0) / ITERS;

        t0 = now_ms();
        for (int i = 0; i < ITERS; i++) kfd_dispatch(ks->k_dequant_i8, ka_dqd, g_dqdn, 128, 0);
        double dn_dq_ms = (now_ms() - t0) / ITERS;

        t0 = now_ms();
        for (int i = 0; i < ITERS; i++) kfd_dispatch(ks->k_gemm_i8, ka_gmd, g_gmdn, 128, 24576);
        double dn_gm_ms = (now_ms() - t0) / ITERS;
        double dn_comb_ms = dn_dq_ms + dn_gm_ms;
        double dn_tot_ms = dn_had_ms + dn_dq_ms + dn_gm_ms;

        printf("    BENCH %-28s  ref=%.3f ms (%.1f TF) | NEW: had=%.3f + dq=%.3f + gemm=%.3f (%.1f TOPS) | dq+gm=%.3f (%.1f TOPS) | tot=%.3f ms (%.1f TOPS, %.2fx)\n",
               "MoE GU (8x128, 2304x5120)", ref_gu_ms, ops_gu / (ref_gu_ms * 1e9),
               gu_had_ms, gu_dq_ms, gu_gm_ms, ops_gu / (gu_gm_ms * 1e9),
               gu_comb_ms, ops_gu / (gu_comb_ms * 1e9),
               gu_tot_ms, ops_gu / (gu_tot_ms * 1e9), ref_gu_ms / gu_tot_ms);
        printf("    BENCH %-28s  ref=%.3f ms (%.1f TF) | NEW: had=%.3f + dq=%.3f + gemm=%.3f (%.1f TOPS) | dq+gm=%.3f (%.1f TOPS) | tot=%.3f ms (%.1f TOPS, %.2fx)\n",
               "MoE DN (8x128, 5120x2304)", ref_dn_ms, ops_dn / (ref_dn_ms * 1e9),
               dn_had_ms, dn_dq_ms, dn_gm_ms, ops_dn / (dn_gm_ms * 1e9),
               dn_comb_ms, ops_dn / (dn_comb_ms * 1e9),
               dn_tot_ms, ops_dn / (dn_tot_ms * 1e9), ref_dn_ms / dn_tot_ms);
    }
    return fail;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = (argc > 1) ? argv[1] : "build/gfx1201";
    printf("=== DeepSeek-V4.1 Decode-Once INT8 WMMA Prefill Test (%s) ===\n", ARCH_NAME);
    if (kfd_init() != 0) {
        fprintf(stderr, "ERROR: kfd_init failed\n");
        return 1;
    }

    char path[512];
    Kernels ks;
    snprintf(path, sizeof(path), "%s/k_dsv41_had128_suh_batch.bin", dir); ks.k_had_fp16 = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_stq_spec1_n64_wmma_pf.bin",  dir); ks.k_spec1_n64 = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_stq_spec1_n96_wmma_pf.bin",  dir); ks.k_spec1_n96 = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_stq_pair1_wmma_moe_gu.bin",  dir); ks.k_moe_gu = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_stq_pair1_wmma_moe_dn.bin",  dir); ks.k_moe_dn = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_dsv41_had128_q8_batch.bin",  dir); ks.k_had_q8 = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_stq_dequant_i8.bin",         dir); ks.k_dequant_i8 = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_dsv41_wmma_i8_gemm.bin",     dir); ks.k_gemm_i8 = load_blob(path);

    ks.d_pair1_tbl = alloc_gtt(sizeof(PAIR1_GPU_TBL));
    memcpy(ks.d_pair1_tbl, PAIR1_GPU_TBL, sizeof(PAIR1_GPU_TBL));

    int fails = 0;

    printf("\n[1] Parity edge-case checks (tail M=77, pack, pair_major, SPEC1 n=96, G=8):\n");
    fails |= run_trunk_test(&ks, "SPEC1 n=64 pack M=77 (tail)",      1, 77, 512, 512, 0, 0, 0);
    fails |= run_trunk_test(&ks, "SPEC1 n=96 pair_major M=77 G=8",   8, 77, 256, 512, 1, 1, 0);

    printf("\n[2] Real DeepSeek-V4.1 Trunk shapes (Parity + TOPS Benchmark):\n");
    fails |= run_trunk_test(&ks, "wq_b     (M=384, N=32768, K=1280)", 1, 384, 32768, 1280, 0, 1, 1);
    fails |= run_trunk_test(&ks, "wo_a     (G=8, M=384, 1024x4096)",  8, 384, 1024,  4096, 0, 1, 1);
    fails |= run_trunk_test(&ks, "wo_b     (M=384, N=5120, K=8192)",  1, 384, 5120,  8192, 0, 1, 1);
    fails |= run_trunk_test(&ks, "shexp_w1 (M=384, N=2304, K=5120)",  1, 384, 2304,  5120, 0, 1, 1);

    printf("\n[3] Real DeepSeek-V4.1 MoE shapes (U=8 experts, M=128/exp, PAIR1 n=32/48, w16_18):\n");
    fails |= run_moe_test(&ks, "MoE U=8 cnt=128 (2304x5120)", 8, 128, 5120, 2304, 1);

    printf("\n[4] Long-Prefill Amortization Check (M=1024 Trunk, single dequant_i8 reuse):\n");
    fails |= run_trunk_test(&ks, "wo_b     (M=1024, N=5120, K=8192)", 1, 1024, 5120, 8192, 0, 1, 1);
    fails |= run_trunk_test(&ks, "shexp_w1 (M=1024, N=2304, K=5120)", 1, 1024, 2304, 5120, 0, 1, 1);

    printf("\n=== SUMMARY (%s): %s ===\n", ARCH_NAME, fails ? "FAILED" : "ALL PASSED!");
    kfd_fini();
    return fails ? 1 : 0;
}
