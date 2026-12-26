// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// test_dsv41_pf_kernels.c - Live Hardware Verification & Roofline Benchmark
// for DeepSeek-V4.1-Flash Batched Prefill + FP16 WMMA STQ GEMM Kernels
// on RDNA4 (gfx1201) and RDNA3.5 (gfx1151).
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
#define ORACLE_MAGIC           0x50463431u
#define MAX_TENSORS            96

// GPU-ready PAIR1 table {mult, (32-rot)&31, mask0, mask1} for n = 24..64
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

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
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
    if (!va) {
        fprintf(stderr, "ERROR: kfd_alloc EXEC failed for %s\n", path);
        exit(2);
    }
    memset(va, 0, alloc_sz);
    if ((long)fread(va, 1, (size_t)sz, f) != sz) exit(2);
    fclose(f);
    return va;
}

static void *alloc_gtt(size_t bytes) {
    uint64_t sz = ((uint64_t)bytes + 4095u) & ~4095ULL;
    if (sz == 0) sz = 4096;
    void *p = kfd_alloc(sz, KFD_ALLOC_GTT_COHERENT);
    if (!p) {
        fprintf(stderr, "ERROR: kfd_alloc GTT (%zu B) failed\n", bytes);
        exit(2);
    }
    memset(p, 0, sz);
    return p;
}

static void *alloc_vram(size_t bytes) {
    uint64_t sz = ((uint64_t)bytes + 4095u) & ~4095ULL;
    if (sz == 0) sz = 4096;
    void *p = kfd_alloc(sz, KFD_ALLOC_VRAM_PUBLIC);
    if (!p) {
        fprintf(stderr, "ERROR: kfd_alloc VRAM (%zu B) failed\n", bytes);
        exit(2);
    }
    memset(p, 0, sz);
    return p;
}

static void check_rc(int64_t rc, const char *name) {
    if (rc != 0) {
        fprintf(stderr, "FAIL: kfd_dispatch(%s) rc=%lld\n", name, (long long)rc);
        exit(3);
    }
}

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = ldexpf((float)m, -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int report_f32(const char *name, const float *got, const float *ref,
                      uint32_t n, double tol_abs, double tol_rel) {
    double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    uint32_t worst = 0;
    int nans = 0;
    for (uint32_t i = 0; i < n; i++) {
        float g = got[i], r = ref[i];
        if (isnan(g) || isinf(g) || isnan(r) || isinf(r)) {
            nans++;
            continue;
        }
        double a = fabs((double)g - (double)r);
        sum_sq_err += a * a;
        sum_sq_ref += (double)r * (double)r;
        if (a > max_abs) {
            max_abs = a;
            worst = i;
        }
    }
    double rel_l2 = (sum_sq_ref > 0.0) ? sqrt(sum_sq_err / sum_sq_ref) : sqrt(sum_sq_err);
    int ok = (nans == 0) && (max_abs <= tol_abs || rel_l2 <= tol_rel);
    printf("  [%s] %-38s max_abs=%.3e rel_l2=%.3e (idx=%u got=%.5g ref=%.5g nan=%d)\n",
           ok ? "PASS" : "FAIL", name, max_abs, rel_l2, worst, got[worst], ref[worst], nans);
    return ok ? 0 : 1;
}

static int report_fp16_vs_f32(const char *name, const uint16_t *got_h, const float *ref,
                              uint32_t n, double tol_abs) {
    float *tmp = (float *)malloc((size_t)n * 4);
    for (uint32_t i = 0; i < n; i++) tmp[i] = fp16_to_f32(got_h[i]);
    int rc = report_f32(name, tmp, ref, n, tol_abs, 1e-3);
    free(tmp);
    return rc;
}

typedef struct {
    uint32_t n_tensors;
    uint8_t *data[MAX_TENSORS];
    uint64_t sizes[MAX_TENSORS];
} Oracle;

static Oracle load_oracle(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: open %s: %s\n", path, strerror(errno));
        exit(2);
    }
    uint32_t hdr[8];
    if (fread(hdr, 4, 8, f) != 8 || hdr[0] != ORACLE_MAGIC) {
        fprintf(stderr, "ERROR: bad oracle header\n");
        exit(2);
    }
    Oracle o;
    memset(&o, 0, sizeof(o));
    o.n_tensors = hdr[2];
    if (o.n_tensors > MAX_TENSORS) exit(2);
    if (fread(o.sizes, 8, o.n_tensors, f) != o.n_tensors) exit(2);
    for (uint32_t i = 0; i < o.n_tensors; i++) {
        o.data[i] = (uint8_t *)malloc((size_t)o.sizes[i]);
        if (fread(o.data[i], 1, (size_t)o.sizes[i], f) != o.sizes[i]) exit(2);
    }
    fclose(f);
    return o;
}

static void *upload_tensor(const Oracle *o, uint32_t idx) {
    void *p = alloc_gtt((size_t)o->sizes[idx]);
    memcpy(p, o->data[idx], (size_t)o->sizes[idx]);
    return p;
}

// Kernarg structs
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
    uint64_t ptr[10];
    uint32_t B, D, param0, mode, submode, flags, fparam0, fparam1, param1;
    uint32_t reserved[3];
} KaGlue;

static uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}

static void bench_spec1_shape(void *k_had, void *k_spec1, void *k_glue,
                              uint32_t K, uint32_t N, uint32_t B, uint32_t split_k) {
    uint32_t it = K / 16, ot = N / 16;
    size_t t_bytes = (size_t)it * ot * 96 * 2;
    void *d_x = alloc_vram((size_t)B * K * 4);
    void *d_xh = alloc_vram((size_t)B * K * 2);
    void *d_suh = alloc_vram((size_t)K * 2);
    void *d_svh = alloc_vram((size_t)N * 2);
    void *d_t = alloc_vram(t_bytes);
    void *d_part = alloc_vram((size_t)split_k * B * N * 4);
    void *d_y = alloc_vram((size_t)B * N * 4);

    // Deterministic non-zero init
    uint16_t *t16 = (uint16_t *)d_t;
    for (size_t i = 0; i < t_bytes / 2; i++) t16[i] = (uint16_t)(i * 2654435761u >> 16);
    float *xf = (float *)d_x;
    for (size_t i = 0; i < (size_t)B * K; i++) xf[i] = 0.05f * (float)((int)(i % 13) - 6);
    uint16_t *sh = (uint16_t *)d_suh;
    for (uint32_t i = 0; i < K; i++) sh[i] = 0x3C00u; // 1.0f
    uint16_t *sv = (uint16_t *)d_svh;
    for (uint32_t i = 0; i < N; i++) sv[i] = 0x3C00u;

    KaHad128 *kh = (KaHad128 *)alloc_gtt(sizeof(KaHad128));
    kh->out_fp16 = (uint64_t)d_xh;
    kh->x_f32 = (uint64_t)d_x;
    kh->suh_fp16 = (uint64_t)d_suh;
    kh->B = B;
    kh->K = K;
    kh->G = 1;

    KaSpec1Pf *ks = (KaSpec1Pf *)alloc_gtt(sizeof(KaSpec1Pf));
    ks->y_f32 = (uint64_t)(split_k > 1 ? d_part : d_y);
    ks->trellis = (uint64_t)d_t;
    ks->x_h_fp16 = (uint64_t)d_xh;
    ks->svh_fp16 = (uint64_t)d_svh;
    ks->N = N;
    ks->K = K;
    ks->B = B;
    ks->G = 1;
    ks->split_k = split_k;
    ks->split_out_stride = B * N * 4;

    KaGlue *kg = (KaGlue *)alloc_gtt(sizeof(KaGlue));
    kg->ptr[0] = (uint64_t)d_y;
    kg->ptr[1] = (uint64_t)d_part;
    kg->B = B;
    kg->D = N;
    kg->param0 = split_k;
    kg->mode = 5;
    kg->submode = 3;

    uint32_t had_blks = B * (K / 128);
    uint32_t had_grid = ((had_blks + 3u) / 4u) * 128u;
    uint32_t n_btiles = (B + 63u) / 64u;
    uint32_t gemm_grid = split_k * n_btiles * (N / 128u) * 256u;
    uint32_t red_grid = (((B * N / 4u) + 255u) / 256u) * 256u;

    pf_hdp_flush();
    // Warmup
    for (int i = 0; i < 10; i++) {
        check_rc(kfd_dispatch(k_had, kh, had_grid, 128, 0), "bench_had");
        check_rc(kfd_dispatch(k_spec1, ks, gemm_grid, 256, 8192), "bench_spec1");
        if (split_k > 1) check_rc(kfd_dispatch(k_glue, kg, red_grid, 256, 256), "bench_red");
    }

    const int ITERS = 50;
    double t0 = now_us();
    for (int i = 0; i < ITERS; i++) {
        check_rc(kfd_dispatch(k_spec1, ks, gemm_grid, 256, 8192), "bench_spec1");
    }
    double gemm_us = (now_us() - t0) / ITERS;

    double t1 = now_us();
    for (int i = 0; i < ITERS; i++) {
        check_rc(kfd_dispatch(k_had, kh, had_grid, 128, 0), "bench_had");
        check_rc(kfd_dispatch(k_spec1, ks, gemm_grid, 256, 8192), "bench_spec1");
        if (split_k > 1) check_rc(kfd_dispatch(k_glue, kg, red_grid, 256, 256), "bench_red");
    }
    double e2e_us = (now_us() - t1) / ITERS;

    double flops = 2.0 * (double)B * (double)K * (double)N;
    double tflops_gemm = (flops / (gemm_us * 1e-6)) * 1e-12;
    double tflops_e2e = (flops / (e2e_us * 1e-6)) * 1e-12;
    double gbps_gemm = ((double)t_bytes / (gemm_us * 1e-6)) * 1e-9;
    printf("  [BENCH] SPEC1 n=96 %ux%u B=%2u sk=%u | GEMM: %7.1f us (%5.2f TFLOP/s, %6.1f GB/s) | E2E(+H128): %7.1f us (%5.2f TFLOP/s)\n",
           K, N, B, split_k, gemm_us, tflops_gemm, gbps_gemm, e2e_us, tflops_e2e);
}

static void bench_pair1_moe_shape(void *k_gu, void *k_dn, void *k_glue,
                                  uint32_t B, uint32_t n_uniq, uint32_t rate_n) {
    const uint32_t K = 5120, I = 2304, TOPK = 6;
    const uint32_t total_assign = B * TOPK;
    // Allocate a pool of 32 distinct experts (cycled across n_uniq to fit easily in GTT)
    const uint32_t POOL = (n_uniq < 32u) ? n_uniq : 32u;
    size_t gu_sz = (size_t)(K / 16) * (I / 16) * rate_n * 2;
    size_t dn_sz = (size_t)(I / 16) * (K / 16) * rate_n * 2;
    uint8_t *d_gpool = (uint8_t *)alloc_vram((size_t)POOL * gu_sz);
    uint8_t *d_upool = (uint8_t *)alloc_vram((size_t)POOL * gu_sz);
    uint8_t *d_dpool = (uint8_t *)alloc_vram((size_t)POOL * dn_sz);
    uint16_t *d_gsuh = (uint16_t *)alloc_vram((size_t)K * 2);
    uint16_t *d_gsvh = (uint16_t *)alloc_vram((size_t)I * 2);
    uint16_t *d_dsuh = (uint16_t *)alloc_vram((size_t)I * 2);
    uint16_t *d_dsvh = (uint16_t *)alloc_vram((size_t)K * 2);
    for (uint32_t i = 0; i < K; i++) { d_gsuh[i] = 0x3C00u; d_dsvh[i] = 0x3C00u; }
    for (uint32_t i = 0; i < I; i++) { d_gsvh[i] = 0x3C00u; d_dsuh[i] = 0x3C00u; }

    void *d_tbl = alloc_vram(sizeof(PAIR1_GPU_TBL));
    memcpy(d_tbl, PAIR1_GPU_TBL, sizeof(PAIR1_GPU_TBL));

    void *d_x = alloc_vram((size_t)B * K * 4);
    void *d_mid = alloc_vram((size_t)B * TOPK * I * 4);
    void *d_dnslot = alloc_vram((size_t)B * TOPK * K * 4);
    void *d_out = alloc_vram((size_t)B * K * 4);
    float *d_tw = (float *)alloc_vram((size_t)B * TOPK * 4);
    for (uint32_t i = 0; i < total_assign; i++) d_tw[i] = 0.25f;

    uint64_t *gptrs = (uint64_t *)alloc_vram(n_uniq * 8);
    uint64_t *uptrs = (uint64_t *)alloc_vram(n_uniq * 8);
    uint64_t *dptrs = (uint64_t *)alloc_vram(n_uniq * 8);
    uint64_t *gsuhp = (uint64_t *)alloc_vram(n_uniq * 8);
    uint64_t *gsvhp = (uint64_t *)alloc_vram(n_uniq * 8);
    uint64_t *dsuhp = (uint64_t *)alloc_vram(n_uniq * 8);
    uint64_t *dsvhp = (uint64_t *)alloc_vram(n_uniq * 8);
    uint32_t *rates = (uint32_t *)alloc_vram(n_uniq * 4);
    uint32_t *cnts  = (uint32_t *)alloc_vram(n_uniq * 4);
    uint32_t *offs  = (uint32_t *)alloc_vram(n_uniq * 4);
    uint32_t *tlist = (uint32_t *)alloc_vram(total_assign * 4);
    uint32_t *slist = (uint32_t *)alloc_vram(total_assign * 4);

    // Distribute B*6 assignments evenly across n_uniq experts
    uint32_t cur = 0;
    for (uint32_t u = 0; u < n_uniq; u++) {
        uint32_t p = u % POOL;
        gptrs[u] = (uint64_t)(d_gpool + (size_t)p * gu_sz);
        uptrs[u] = (uint64_t)(d_upool + (size_t)p * gu_sz);
        dptrs[u] = (uint64_t)(d_dpool + (size_t)p * dn_sz);
        gsuhp[u] = (uint64_t)d_gsuh; gsvhp[u] = (uint64_t)d_gsvh;
        dsuhp[u] = (uint64_t)d_dsuh; dsvhp[u] = (uint64_t)d_dsvh;
        rates[u] = rate_n;
        uint32_t c = (total_assign / n_uniq) + ((u < (total_assign % n_uniq)) ? 1u : 0u);
        cnts[u] = c;
        offs[u] = cur;
        for (uint32_t j = 0; j < c; j++) {
            uint32_t a = cur + j;
            tlist[a] = a / TOPK;
            slist[a] = a % TOPK;
        }
        cur += c;
    }

    KaMoeGuPf *kgu = (KaMoeGuPf *)alloc_gtt(sizeof(KaMoeGuPf));
    kgu->out_f32 = (uint64_t)d_mid; kgu->x_f32 = (uint64_t)d_x;
    kgu->gate_ptrs = (uint64_t)gptrs; kgu->up_ptrs = (uint64_t)uptrs;
    kgu->gate_suh_ptrs = (uint64_t)gsuhp; kgu->gate_svh_ptrs = (uint64_t)gsvhp;
    kgu->up_suh_ptrs = (uint64_t)gsuhp; kgu->up_svh_ptrs = (uint64_t)gsvhp;
    kgu->gate_n = (uint64_t)rates; kgu->up_n = (uint64_t)rates;
    kgu->uniq_cnt = (uint64_t)cnts; kgu->uniq_off = (uint64_t)offs;
    kgu->tok_list = (uint64_t)tlist; kgu->slot_list = (uint64_t)slist;
    kgu->pair1_table = (uint64_t)d_tbl;
    kgu->K = K; kgu->N = I; kgu->topk = TOPK;
    kgu->flags = 1u | (2u << 1);
    kgu->swiglu_limit_bits = f32_bits(10.0f);

    KaMoeDnPf *kdn = (KaMoeDnPf *)alloc_gtt(sizeof(KaMoeDnPf));
    kdn->dn_slot_f32 = (uint64_t)d_dnslot; kdn->exp_in_f32 = (uint64_t)d_mid;
    kdn->topk_w = (uint64_t)d_tw; kdn->dn_ptrs = (uint64_t)dptrs;
    kdn->dn_suh_ptrs = (uint64_t)dsuhp; kdn->dn_svh_ptrs = (uint64_t)dsvhp;
    kdn->dn_n = (uint64_t)rates; kdn->uniq_cnt = (uint64_t)cnts;
    kdn->uniq_off = (uint64_t)offs; kdn->tok_list = (uint64_t)tlist;
    kdn->slot_list = (uint64_t)slist; kdn->pair1_table = (uint64_t)d_tbl;
    kdn->K = I; kdn->N = K; kdn->topk = TOPK;
    kdn->flags = 1u | (2u << 1);

    KaGlue *kg = (KaGlue *)alloc_gtt(sizeof(KaGlue));
    kg->ptr[0] = (uint64_t)d_out; kg->ptr[1] = (uint64_t)d_dnslot;
    kg->ptr[2] = 0; kg->ptr[3] = 0;
    kg->B = B; kg->D = K; kg->param0 = TOPK; kg->mode = 5; kg->submode = 2;

    pf_hdp_flush();
    for (int i = 0; i < 3; i++) {
        check_rc(kfd_dispatch(k_gu, kgu, n_uniq * (I / 128) * 256, 256, 16384), "b_moe_gu");
        check_rc(kfd_dispatch(k_dn, kdn, n_uniq * (K / 128) * 256, 256, 16384), "b_moe_dn");
        check_rc(kfd_dispatch(k_glue, kg, B * 256, 256, 256), "b_moe_red");
    }
    const int ITERS = 10;
    double t0 = now_us();
    for (int i = 0; i < ITERS; i++) {
        check_rc(kfd_dispatch(k_gu, kgu, n_uniq * (I / 128) * 256, 256, 16384), "b_moe_gu");
    }
    double gu_us = (now_us() - t0) / ITERS;
    double t1 = now_us();
    for (int i = 0; i < ITERS; i++) {
        check_rc(kfd_dispatch(k_dn, kdn, n_uniq * (K / 128) * 256, 256, 16384), "b_moe_dn");
        check_rc(kfd_dispatch(k_glue, kg, B * 256, 256, 256), "b_moe_red");
    }
    double dn_us = (now_us() - t1) / ITERS;
    double tot_us = gu_us + dn_us;
    double flops = 3.0 * 2.0 * (double)total_assign * (double)K * (double)I;
    double w_bytes = (double)n_uniq * (2.0 * (double)gu_sz + (double)dn_sz);
    printf("  [BENCH] PAIR1 MoE n=%u B=%2u U=%3u (%.1f tok/exp) | GU: %6.1f us, DN+red: %6.1f us, TOT: %6.1f us (%5.2f TFLOP/s, %6.1f GB/s)\n",
           rate_n, B, n_uniq, (double)total_assign / (double)n_uniq, gu_us, dn_us, tot_us,
           (flops / (tot_us * 1e-6)) * 1e-12, (w_bytes / (tot_us * 1e-6)) * 1e-9);
}

int main(int argc, char **argv) {
    const char *oracle_path = (argc > 1) ? argv[1] : "build/oracle_pf.bin";
    const char *bin_dir = (argc > 2) ? argv[2] :
#ifdef DSV41_ARCH_GFX1201
        "build/gfx1201";
#else
        "build/gfx1151";
#endif

    printf("=== DeepSeek-V4.1 Prefill + FP16 WMMA STQ Test (%s) ===\n", ARCH_NAME);
    if (kfd_init() != 0) {
        fprintf(stderr, "ERROR: kfd_init failed\n");
        return 1;
    }

    Oracle o = load_oracle(oracle_path);
    char path[512];
    snprintf(path, sizeof(path), "%s/k_dsv41_had128_suh_batch.bin", bin_dir);
    void *k_had = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_stq_spec1_n96_wmma_pf.bin", bin_dir);
    void *k_spec1 = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_stq_pair1_wmma_moe_gu.bin", bin_dir);
    void *k_moe_gu = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_stq_pair1_wmma_moe_dn.bin", bin_dir);
    void *k_moe_dn = load_blob(path);
    snprintf(path, sizeof(path), "%s/k_dsv41_pf_glue.bin", bin_dir);
    void *k_glue = load_blob(path);

    int fails = 0;

    // ------------------------------------------------------------------
    // 1. k_dsv41_had128_suh_batch (G=1 & G=8)
    // ------------------------------------------------------------------
    {
        void *dx1 = upload_tensor(&o, 0), *dsuh1 = upload_tensor(&o, 1);
        void *dout1 = alloc_gtt(16 * 512 * 2);
        KaHad128 *ka = (KaHad128 *)alloc_gtt(sizeof(KaHad128));
        ka->out_fp16 = (uint64_t)dout1;
        ka->x_f32 = (uint64_t)dx1;
        ka->suh_fp16 = (uint64_t)dsuh1;
        ka->B = 16; ka->K = 512; ka->G = 1;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_had, ka, ((16 * 4 + 3) / 4) * 128, 128, 0), "had128_g1");
        fails += report_fp16_vs_f32("had128_suh_batch G=1 B=16 K=512",
                                    (const uint16_t *)dout1, (const float *)o.data[2], 16 * 512, 2e-3);

        void *dx8 = upload_tensor(&o, 3), *dsuh8 = upload_tensor(&o, 4);
        void *dout8 = alloc_gtt(8 * 16 * 256 * 2);
        ka->out_fp16 = (uint64_t)dout8;
        ka->x_f32 = (uint64_t)dx8;
        ka->suh_fp16 = (uint64_t)dsuh8;
        ka->B = 16; ka->K = 256; ka->G = 8;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_had, ka, ((8 * 16 * 2 + 3) / 4) * 128, 128, 0), "had128_g8");
        fails += report_fp16_vs_f32("had128_suh_batch G=8 B=16 K=256",
                                    (const uint16_t *)dout8, (const float *)o.data[5], 8 * 16 * 256, 2e-3);
    }

    // ------------------------------------------------------------------
    // 2. k_stq_spec1_n96_wmma_pf (B=17 pack, B=33 pm, B=64 sk=2, G=8 wo_a)
    // ------------------------------------------------------------------
    {
        void *dt_pack = upload_tensor(&o, 6), *dt_pm = upload_tensor(&o, 7);
        void *dsuh = upload_tensor(&o, 8), *dsvh = upload_tensor(&o, 9);
        KaHad128 *kh = (KaHad128 *)alloc_gtt(sizeof(KaHad128));
        KaSpec1Pf *ks = (KaSpec1Pf *)alloc_gtt(sizeof(KaSpec1Pf));
        KaGlue *kg = (KaGlue *)alloc_gtt(sizeof(KaGlue));

        // 2a: B=17 pack
        void *dx17 = upload_tensor(&o, 10), *dxh17 = alloc_gtt(17 * 512 * 2), *dy17 = alloc_gtt(17 * 256 * 4);
        memset(kh, 0, sizeof(*kh));
        kh->out_fp16 = (uint64_t)dxh17; kh->x_f32 = (uint64_t)dx17; kh->suh_fp16 = (uint64_t)dsuh;
        kh->B = 17; kh->K = 512; kh->G = 1;
        memset(ks, 0, sizeof(*ks));
        ks->y_f32 = (uint64_t)dy17; ks->trellis = (uint64_t)dt_pack;
        ks->x_h_fp16 = (uint64_t)dxh17; ks->svh_fp16 = (uint64_t)dsvh;
        ks->N = 256; ks->K = 512; ks->B = 17; ks->G = 1; ks->split_k = 1; ks->tile_order = 0;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_had, kh, ((17 * 4 + 3) / 4) * 128, 128, 0), "had_17");
        check_rc(kfd_dispatch(k_spec1, ks, 2 * 256, 256, 8192), "spec1_17");
        fails += report_f32("spec1_n96_wmma_pf B=17 pack", (const float *)dy17, (const float *)o.data[11], 17 * 256, 5e-4, 5e-4);

        // 2b: B=33 pair_major
        void *dx33 = upload_tensor(&o, 12), *dxh33 = alloc_gtt(33 * 512 * 2), *dy33 = alloc_gtt(33 * 256 * 4);
        kh->out_fp16 = (uint64_t)dxh33; kh->x_f32 = (uint64_t)dx33; kh->B = 33;
        ks->y_f32 = (uint64_t)dy33; ks->trellis = (uint64_t)dt_pm; ks->x_h_fp16 = (uint64_t)dxh33;
        ks->B = 33; ks->tile_order = 1;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_had, kh, ((33 * 4 + 3) / 4) * 128, 128, 0), "had_33");
        check_rc(kfd_dispatch(k_spec1, ks, 2 * 256, 256, 8192), "spec1_33");
        fails += report_f32("spec1_n96_wmma_pf B=33 pair_major", (const float *)dy33, (const float *)o.data[13], 33 * 256, 5e-4, 5e-4);

        // 2c: B=64 pack split_k=2 + split_k_reduce
        void *dx64 = upload_tensor(&o, 14), *dxh64 = alloc_gtt(64 * 512 * 2);
        void *dpart = alloc_gtt(2 * 64 * 256 * 4), *dy64 = alloc_gtt(64 * 256 * 4);
        kh->out_fp16 = (uint64_t)dxh64; kh->x_f32 = (uint64_t)dx64; kh->B = 64;
        ks->y_f32 = (uint64_t)dpart; ks->trellis = (uint64_t)dt_pack; ks->x_h_fp16 = (uint64_t)dxh64;
        ks->B = 64; ks->tile_order = 0; ks->split_k = 2; ks->split_out_stride = 64 * 256 * 4;
        memset(kg, 0, sizeof(*kg));
        kg->ptr[0] = (uint64_t)dy64; kg->ptr[1] = (uint64_t)dpart;
        kg->B = 64; kg->D = 256; kg->param0 = 2; kg->mode = 5; kg->submode = 3;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_had, kh, ((64 * 4 + 3) / 4) * 128, 128, 0), "had_64");
        check_rc(kfd_dispatch(k_spec1, ks, 2 * 2 * 256, 256, 8192), "spec1_64_sk2");
        check_rc(kfd_dispatch(k_glue, kg, (((64 * 256 / 4) + 255) / 256) * 256, 256, 256), "splitk_red");
        fails += report_f32("spec1_n96_wmma_pf B=64 split_k=2", (const float *)dy64, (const float *)o.data[15], 64 * 256, 5e-4, 5e-4);

        // 2d: Grouped wo_a (G=8, B=19, K=256, N=256 -> [19, 8*256])
        void *dt_woa = upload_tensor(&o, 16), *dsuh_w = upload_tensor(&o, 17), *dsvh_w = upload_tensor(&o, 18);
        void *dx_woa = upload_tensor(&o, 19), *dxh_woa = alloc_gtt(8 * 19 * 256 * 2), *dy_woa = alloc_gtt(19 * 8 * 256 * 4);
        memset(kh, 0, sizeof(*kh));
        kh->out_fp16 = (uint64_t)dxh_woa; kh->x_f32 = (uint64_t)dx_woa; kh->suh_fp16 = (uint64_t)dsuh_w;
        kh->B = 19; kh->K = 256; kh->G = 8;
        memset(ks, 0, sizeof(*ks));
        ks->y_f32 = (uint64_t)dy_woa; ks->trellis = (uint64_t)dt_woa;
        ks->x_h_fp16 = (uint64_t)dxh_woa; ks->svh_fp16 = (uint64_t)dsvh_w;
        ks->N = 256; ks->K = 256; ks->B = 19; ks->G = 8; ks->split_k = 1;
        ks->y_row_stride = 8 * 256 * 4;
        ks->y_group_stride = 256 * 4;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_had, kh, ((8 * 19 * 2 + 3) / 4) * 128, 128, 0), "had_woa");
        check_rc(kfd_dispatch(k_spec1, ks, 8 * 2 * 256, 256, 8192), "spec1_woa");
        fails += report_f32("spec1_n96_wmma_pf G=8 B=19 wo_a", (const float *)dy_woa, (const float *)o.data[20], 19 * 8 * 256, 5e-4, 5e-4);

        // 2e: Exact B=1 vs B=64 batch-invariance check (row 0 of B=64)
        void *dy1_0 = alloc_gtt(256 * 4);
        memset(ks, 0, sizeof(*ks));
        ks->y_f32 = (uint64_t)dy1_0; ks->trellis = (uint64_t)dt_pack;
        ks->x_h_fp16 = (uint64_t)dxh64; ks->svh_fp16 = (uint64_t)dsvh;
        ks->N = 256; ks->K = 512; ks->B = 1; ks->G = 1; ks->split_k = 1; ks->tile_order = 0;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_spec1, ks, 2 * 256, 256, 8192), "spec1_b1_inv");
        fails += report_f32("spec1_n96 B=1 vs B=64(sk=2) inv", (const float *)dy1_0, (const float *)dy64, 256, 1e-5, 1e-5);
    }

    // ------------------------------------------------------------------
    // 3. Deduplicated Batched PAIR1 MoE (GU + DN + slot_reduce), n in {24,28,32,48}
    // ------------------------------------------------------------------
    {
        const uint32_t B = 20, TOPK = 6, U = 8, K = 512, I = 256;
        void *d_x = upload_tensor(&o, 21), *d_sh = upload_tensor(&o, 22), *d_tw = upload_tensor(&o, 23);
        void *d_cnt = upload_tensor(&o, 24), *d_off = upload_tensor(&o, 25);
        void *d_tl = upload_tensor(&o, 26), *d_sl = upload_tensor(&o, 27);
        void *d_rates = upload_tensor(&o, 28);
        uint8_t *d_gblob = (uint8_t *)upload_tensor(&o, 29);
        uint8_t *d_ublob = (uint8_t *)upload_tensor(&o, 30);
        uint8_t *d_dblob = (uint8_t *)upload_tensor(&o, 31);
        uint8_t *d_gsuh = (uint8_t *)upload_tensor(&o, 32), *d_gsvh = (uint8_t *)upload_tensor(&o, 33);
        uint8_t *d_usuh = (uint8_t *)upload_tensor(&o, 34), *d_usvh = (uint8_t *)upload_tensor(&o, 35);
        uint8_t *d_dsuh = (uint8_t *)upload_tensor(&o, 36), *d_dsvh = (uint8_t *)upload_tensor(&o, 37);

        void *d_tbl = alloc_gtt(sizeof(PAIR1_GPU_TBL));
        memcpy(d_tbl, PAIR1_GPU_TBL, sizeof(PAIR1_GPU_TBL));

        uint64_t *gptrs = (uint64_t *)alloc_gtt(U * 8), *uptrs = (uint64_t *)alloc_gtt(U * 8), *dptrs = (uint64_t *)alloc_gtt(U * 8);
        uint64_t *gsuhp = (uint64_t *)alloc_gtt(U * 8), *gsvhp = (uint64_t *)alloc_gtt(U * 8);
        uint64_t *usuhp = (uint64_t *)alloc_gtt(U * 8), *usvhp = (uint64_t *)alloc_gtt(U * 8);
        uint64_t *dsuhp = (uint64_t *)alloc_gtt(U * 8), *dsvhp = (uint64_t *)alloc_gtt(U * 8);

        const uint32_t *rates = (const uint32_t *)o.data[28];
        size_t g_off = 0, u_off = 0, d_off_b = 0;
        for (uint32_t u = 0; u < U; u++) {
            size_t gu_sz = (size_t)(K / 16) * (I / 16) * rates[u] * 2;
            size_t dn_sz = (size_t)(I / 16) * (K / 16) * rates[u] * 2;
            gptrs[u] = (uint64_t)(d_gblob + g_off); g_off += gu_sz;
            uptrs[u] = (uint64_t)(d_ublob + u_off); u_off += gu_sz;
            dptrs[u] = (uint64_t)(d_dblob + d_off_b); d_off_b += dn_sz;
            gsuhp[u] = (uint64_t)(d_gsuh + (size_t)u * K * 2);
            gsvhp[u] = (uint64_t)(d_gsvh + (size_t)u * I * 2);
            usuhp[u] = (uint64_t)(d_usuh + (size_t)u * K * 2);
            usvhp[u] = (uint64_t)(d_usvh + (size_t)u * I * 2);
            dsuhp[u] = (uint64_t)(d_dsuh + (size_t)u * I * 2);
            dsvhp[u] = (uint64_t)(d_dsvh + (size_t)u * K * 2);
        }

        void *d_mid = alloc_gtt((size_t)B * TOPK * I * 4);
        void *d_dnslot = alloc_gtt((size_t)B * TOPK * K * 4);
        void *d_out = alloc_gtt((size_t)B * K * 4);

        KaMoeGuPf *kgu = (KaMoeGuPf *)alloc_gtt(sizeof(KaMoeGuPf));
        kgu->out_f32 = (uint64_t)d_mid; kgu->x_f32 = (uint64_t)d_x;
        kgu->gate_ptrs = (uint64_t)gptrs; kgu->up_ptrs = (uint64_t)uptrs;
        kgu->gate_suh_ptrs = (uint64_t)gsuhp; kgu->gate_svh_ptrs = (uint64_t)gsvhp;
        kgu->up_suh_ptrs = (uint64_t)usuhp; kgu->up_svh_ptrs = (uint64_t)usvhp;
        kgu->gate_n = (uint64_t)d_rates; kgu->up_n = (uint64_t)d_rates;
        kgu->uniq_cnt = (uint64_t)d_cnt; kgu->uniq_off = (uint64_t)d_off;
        kgu->tok_list = (uint64_t)d_tl; kgu->slot_list = (uint64_t)d_sl;
        kgu->pair1_table = (uint64_t)d_tbl;
        kgu->K = K; kgu->N = I; kgu->topk = TOPK;
        kgu->flags = 1u | (2u << 1); // pair_major + w16_18
        kgu->swiglu_limit_bits = f32_bits(10.0f);

        KaMoeDnPf *kdn = (KaMoeDnPf *)alloc_gtt(sizeof(KaMoeDnPf));
        kdn->dn_slot_f32 = (uint64_t)d_dnslot; kdn->exp_in_f32 = (uint64_t)d_mid;
        kdn->topk_w = (uint64_t)d_tw; kdn->dn_ptrs = (uint64_t)dptrs;
        kdn->dn_suh_ptrs = (uint64_t)dsuhp; kdn->dn_svh_ptrs = (uint64_t)dsvhp;
        kdn->dn_n = (uint64_t)d_rates; kdn->uniq_cnt = (uint64_t)d_cnt;
        kdn->uniq_off = (uint64_t)d_off; kdn->tok_list = (uint64_t)d_tl;
        kdn->slot_list = (uint64_t)d_sl; kdn->pair1_table = (uint64_t)d_tbl;
        kdn->K = I; kdn->N = K; kdn->topk = TOPK;
        kdn->flags = 1u | (2u << 1);

        KaGlue *kg = (KaGlue *)alloc_gtt(sizeof(KaGlue));
        kg->ptr[0] = (uint64_t)d_out; kg->ptr[1] = (uint64_t)d_dnslot;
        kg->ptr[2] = (uint64_t)d_sh; kg->ptr[3] = 0; // topk_w already applied in dn
        kg->B = B; kg->D = K; kg->param0 = TOPK; kg->mode = 5; kg->submode = 2;

        pf_hdp_flush();
        check_rc(kfd_dispatch(k_moe_gu, kgu, U * (I / 128) * 256, 256, 16384), "pair1_moe_gu");
        fails += report_f32("pair1_wmma_moe_gu n={24,28,32,48}", (const float *)d_mid, (const float *)o.data[38], B * TOPK * I, 5e-4, 5e-4);

        check_rc(kfd_dispatch(k_moe_dn, kdn, U * (K / 128) * 256, 256, 16384), "pair1_moe_dn");
        fails += report_f32("pair1_wmma_moe_dn n={24,28,32,48}", (const float *)d_dnslot, (const float *)o.data[39], B * TOPK * K, 5e-4, 5e-4);

        check_rc(kfd_dispatch(k_glue, kg, B * 256, 256, 256), "moe_slot_reduce");
        fails += report_f32("pf_glue m5s2 moe_slot_reduce (+sh)", (const float *)d_out, (const float *)o.data[40], B * K, 5e-4, 5e-4);
    }

    // ------------------------------------------------------------------
    // 4. k_dsv41_pf_glue modes 0..5 at B=16, D=512, E=384
    // ------------------------------------------------------------------
    {
        const uint32_t B = 16, D = 512, E = 384;
        KaGlue *kg = (KaGlue *)alloc_gtt(sizeof(KaGlue));

        // mode 0: embed
        void *dtok = upload_tensor(&o, 41), *dembw = upload_tensor(&o, 42);
        void *dsc = upload_tensor(&o, 43), *dbi = upload_tensor(&o, 44);
        void *dx_hc = alloc_gtt(B * 4 * D * 4), *dcpre_out = alloc_gtt(B * 4 * 4);
        memset(kg, 0, sizeof(*kg));
        kg->ptr[0] = (uint64_t)dx_hc; kg->ptr[1] = (uint64_t)dcpre_out;
        kg->ptr[2] = (uint64_t)dembw; kg->ptr[3] = (uint64_t)dsc;
        kg->ptr[4] = (uint64_t)dbi; kg->ptr[5] = (uint64_t)dtok;
        kg->B = B; kg->D = D; kg->mode = 0;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_glue, kg, B * 256, 256, 256), "glue_m0_embed");
        fails += report_f32("pf_glue m0 embed_q4g64 B=16", (const float *)dx_hc, (const float *)o.data[45], B * 4 * D, 1e-5, 1e-5);

        // mode 1: hc_pre
        void *dcpre = upload_tensor(&o, 46), *dfnw = upload_tensor(&o, 47);
        void *dhcsc = upload_tensor(&o, 48), *dhcbs = upload_tensor(&o, 49), *dnw = upload_tensor(&o, 50);
        void *dh_out = alloc_gtt(B * D * 4), *dpre = alloc_gtt(B * 4 * 4);
        void *dpost = alloc_gtt(B * 4 * 4), *dcomb = alloc_gtt(B * 16 * 4);
        memset(kg, 0, sizeof(*kg));
        kg->ptr[0] = (uint64_t)dh_out; kg->ptr[1] = (uint64_t)dpre;
        kg->ptr[2] = (uint64_t)dpost; kg->ptr[3] = (uint64_t)dcomb;
        kg->ptr[4] = (uint64_t)dx_hc; kg->ptr[5] = (uint64_t)dcpre;
        kg->ptr[6] = (uint64_t)dfnw; kg->ptr[7] = (uint64_t)dhcsc;
        kg->ptr[8] = (uint64_t)dhcbs; kg->ptr[9] = (uint64_t)dnw;
        kg->B = B; kg->D = D; kg->mode = 1; kg->flags = 0;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_glue, kg, B * 256, 256, 256), "glue_m1_hc_pre");
        fails += report_f32("pf_glue m1 hc_pre out_h B=16", (const float *)dh_out, (const float *)o.data[51], B * D, 2e-4, 2e-4);
        fails += report_f32("pf_glue m1 hc_pre comb B=16", (const float *)dcomb, (const float *)o.data[54], B * 16, 1e-4, 1e-4);

        // mode 2: hc_post
        void *dsuby = upload_tensor(&o, 55), *dhc_out = alloc_gtt(B * 4 * D * 4);
        memset(kg, 0, sizeof(*kg));
        kg->ptr[0] = (uint64_t)dhc_out; kg->ptr[1] = (uint64_t)dx_hc;
        kg->ptr[2] = (uint64_t)dsuby; kg->ptr[3] = (uint64_t)dpost; kg->ptr[4] = (uint64_t)dcomb;
        kg->B = B; kg->D = D; kg->mode = 2;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_glue, kg, B * 256, 256, 256), "glue_m2_hc_post");
        fails += report_f32("pf_glue m2 hc_post B=16", (const float *)dhc_out, (const float *)o.data[56], B * 4 * D, 2e-4, 2e-4);

        // mode 3 sub 0 + sub 1: gate_logits + router_top6
        void *dgw = upload_tensor(&o, 57), *dbias = upload_tensor(&o, 58);
        void *dlogits = alloc_gtt(B * E * 4), *dtids = alloc_gtt(B * 6 * 4), *dtw_out = alloc_gtt(B * 6 * 4);
        memset(kg, 0, sizeof(*kg));
        kg->ptr[0] = (uint64_t)dlogits; kg->ptr[1] = (uint64_t)dh_out; kg->ptr[2] = (uint64_t)dgw;
        kg->B = B; kg->D = D; kg->param0 = E; kg->mode = 3; kg->submode = 0; kg->flags = 0;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_glue, kg, B * ((E + 7) / 8) * 256, 256, 256), "glue_m3s0_logits");
        fails += report_f32("pf_glue m3s0 gate_logits B=16", (const float *)dlogits, (const float *)o.data[59], B * E, 3e-4, 3e-4);

        memset(kg, 0, sizeof(*kg));
        kg->ptr[0] = (uint64_t)dtids; kg->ptr[1] = (uint64_t)dtw_out;
        kg->ptr[2] = (uint64_t)dlogits; kg->ptr[3] = (uint64_t)dbias;
        kg->B = B; kg->param0 = E; kg->mode = 3; kg->submode = 1;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_glue, kg, ((B + 7) / 8) * 256, 256, 256), "glue_m3s1_top6");
        const uint32_t *got_ids = (const uint32_t *)dtids, *ref_ids = (const uint32_t *)o.data[60];
        int id_mism = 0;
        for (uint32_t i = 0; i < B * 6; i++) if (got_ids[i] != ref_ids[i]) id_mism++;
        printf("  [%s] %-38s id_mismatches=%d/%u\n", id_mism == 0 ? "PASS" : "FAIL", "pf_glue m3s1 router_top6 ids B=16", id_mism, B * 6);
        if (id_mism) fails++;
        fails += report_f32("pf_glue m3s1 router_top6 w B=16", (const float *)dtw_out, (const float *)o.data[61], B * 6, 2e-4, 2e-4);

        // mode 4 sub 0 & sub 1: engram_dequant & engram_apply
        void *dengw = upload_tensor(&o, 62), *dengs = upload_tensor(&o, 63), *deng_out = alloc_gtt(B * 256 * 4);
        memset(kg, 0, sizeof(*kg));
        kg->ptr[0] = (uint64_t)deng_out; kg->ptr[1] = (uint64_t)dengw; kg->ptr[2] = (uint64_t)dengs;
        kg->B = B; kg->param0 = 256; kg->mode = 4; kg->submode = 0;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_glue, kg, (((B * 256 / 4) + 255) / 256) * 256, 256, 256), "glue_m4s0_engdeq");
        fails += report_f32("pf_glue m4s0 engram_dequant B=16", (const float *)deng_out, (const float *)o.data[64], B * 256, 1e-6, 1e-6);

        void *dengkv = upload_tensor(&o, 65), *dengqw = upload_tensor(&o, 66), *dengkw = upload_tensor(&o, 67);
        void *deng_app = alloc_gtt(B * 4 * D * 4);
        memset(kg, 0, sizeof(*kg));
        kg->ptr[0] = (uint64_t)deng_app; kg->ptr[1] = (uint64_t)dx_hc; kg->ptr[2] = (uint64_t)dengkv;
        kg->ptr[3] = (uint64_t)dengqw; kg->ptr[4] = (uint64_t)dengkw;
        kg->B = B; kg->D = D; kg->mode = 4; kg->submode = 1; kg->flags = 1;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_glue, kg, B * 4 * 256, 256, 256), "glue_m4s1_engapp");
        fails += report_f32("pf_glue m4s1 engram_apply B=16", (const float *)deng_app, (const float *)o.data[68], B * 4 * D, 1e-4, 1e-4);

        // mode 5 sub 0 & sub 1: swiglu_clamp & vec_add
        void *dswa = upload_tensor(&o, 69), *dswb = upload_tensor(&o, 70);
        void *dsw_out = alloc_gtt(B * D * 4), *dadd_out = alloc_gtt(B * D * 4);
        memset(kg, 0, sizeof(*kg));
        kg->ptr[0] = (uint64_t)dsw_out; kg->ptr[1] = (uint64_t)dswa; kg->ptr[2] = (uint64_t)dswb;
        kg->B = B; kg->D = D; kg->mode = 5; kg->submode = 0; kg->fparam0 = f32_bits(10.0f);
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_glue, kg, (((B * D / 4) + 255) / 256) * 256, 256, 256), "glue_m5s0_swiglu");
        fails += report_f32("pf_glue m5s0 swiglu_clamp B=16", (const float *)dsw_out, (const float *)o.data[71], B * D, 1e-4, 1e-4);

        kg->ptr[0] = (uint64_t)dadd_out; kg->submode = 1;
        pf_hdp_flush();
        check_rc(kfd_dispatch(k_glue, kg, (((B * D / 4) + 255) / 256) * 256, 256, 256), "glue_m5s1_add");
        fails += report_f32("pf_glue m5s1 vec_add B=16", (const float *)dadd_out, (const float *)o.data[72], B * D, 1e-6, 1e-6);
    }

    if (fails == 0) {
        printf("\n=== DeepSeek-V4.1 Real Shape Benchmarks (%s) ===\n", ARCH_NAME);
        // 5120x5120: sk=1 and sk=2 (fills 64 CUs on R9700!)
        bench_spec1_shape(k_had, k_spec1, k_glue, 5120, 5120, 16, 1);
        bench_spec1_shape(k_had, k_spec1, k_glue, 5120, 5120, 16, 2);
        bench_spec1_shape(k_had, k_spec1, k_glue, 5120, 5120, 32, 1);
        bench_spec1_shape(k_had, k_spec1, k_glue, 5120, 5120, 32, 2);
        bench_spec1_shape(k_had, k_spec1, k_glue, 5120, 5120, 64, 1);
        bench_spec1_shape(k_had, k_spec1, k_glue, 5120, 5120, 64, 2);
        // 5120x2304: sk=1 and sk=4 (18*4 = 72 WGs -> fills all 64 CUs!)
        bench_spec1_shape(k_had, k_spec1, k_glue, 5120, 2304, 16, 4);
        bench_spec1_shape(k_had, k_spec1, k_glue, 5120, 2304, 32, 4);
        bench_spec1_shape(k_had, k_spec1, k_glue, 5120, 2304, 64, 4);
        // Real DeepSeek-V4.1 PAIR1 MoE (5120x2304 GU + 2304x5120 DN, n=28, realistic E=384 topk=6 dedup)
        bench_pair1_moe_shape(k_moe_gu, k_moe_dn, k_glue, 16, 85, 28);
        bench_pair1_moe_shape(k_moe_gu, k_moe_dn, k_glue, 32, 152, 28);
        bench_pair1_moe_shape(k_moe_gu, k_moe_dn, k_glue, 64, 244, 28);
        bench_pair1_moe_shape(k_moe_gu, k_moe_dn, k_glue, 256, 377, 28);
        bench_pair1_moe_shape(k_moe_gu, k_moe_dn, k_glue, 512, 384, 28);
    }

    printf("\nSUMMARY (%s): %s (fails=%d)\n", ARCH_NAME, fails == 0 ? "ALL_PASS" : "FAILED", fails);
    kfd_fini();
    return fails ? 1 : 0;
}
