// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// test_csa_wmma.c - Standalone GPU Parity + Microbenchmark Harness for
// k_dsv41_csa_attn_wmma vs k_dsv41_pf_glue (mode=6) on gfx1201 & gfx1151.
//
// Tests:
//   1. Window-only (ratio=0, L0..1), out_grouped=0 & 1
//   2. Ratio-2 (L2..19, n_comp=2048, topk_k=512), out_grouped=0 & 1
//   3. Ratio-1 (L20..39, n_comp=4096, topk_k=512), out_grouped=0 & 1
//   4. CED tail (floor_pos = 4096 - 128, pos0 = 4096 - 128, n_tok = 128)
//   5. Edge cases: invalid -1 and >= n_comp topk_idx entries, all-invalid tiles,
//      non-pow2 ring_cap (ring_cap=300), small pos0=0
//   6. Microbenchmark: n_tok=384, K=640 (nw=128, Ki=512), mode6 vs WMMA
//      (+ CED n_tok=128, K=640 & window-only n_tok=384, K=128)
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
static inline void csa_hdp_flush(void) { kfd_hdp_flush(); }
static const char *ARCH_NAME = "gfx1201";
#else
static inline void csa_hdp_flush(void) {}
static const char *ARCH_NAME = "gfx1151";
#endif

#define KFD_ALLOC_GTT_COHERENT 0xA6000002ULL
#define KFD_ALLOC_GTT_CACHED   0xA4000002ULL
#define KFD_ALLOC_GTT_EXEC     0xE6000002ULL
#define KFD_ALLOC_VRAM_PUBLIC  0xB0000001ULL

#define CSA_LDS_MODE6 8256u
#define CSA_LDS_WMMA  34304u
#define CSA_WMMA_WGS_PER_TOK 2u

typedef struct {
    uint64_t ptr[10];   // +0x00..+0x4F
    uint32_t B;         // +0x50: n_tok
    uint32_t D;         // +0x54: pos0
    uint32_t param0;    // +0x58: (ring_cap << 16) | window
    uint32_t mode;      // +0x5C: 6
    uint32_t submode;   // +0x60: (ratio << 16) | topk_k
    uint32_t flags;     // +0x64: (floor_pos << 1) | out_grouped
    uint32_t fparam0;   // +0x68: scale (f32 bits)
    uint32_t fparam1;   // +0x6C
    uint32_t param1;    // +0x70: n_comp
    uint32_t rsvd[3];   // +0x74..+0x7F
} KaCsa;

_Static_assert(sizeof(KaCsa) == 128, "KaCsa must be 128 bytes");

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = f32_bits(f);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return (uint32_t)(x >> 32);
}

static float rand_uniform(float lo, float hi) {
    float t = (float)(xorshift32() & 0xFFFFFFu) / (float)0x1000000u;
    return lo + t * (hi - lo);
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

typedef struct {
    const char *name;
    uint32_t n_tok;
    uint32_t pos0;
    uint32_t ring_cap;
    uint32_t window;
    uint32_t ratio;
    uint32_t topk_k;
    uint32_t n_comp;
    uint32_t floor_pos;
    uint32_t out_grouped;
    int inject_invalid; // 0=none, 1=sparse -1/OOB, 2=full-tile -1 + sparse
} CsaCase;

static int run_parity_case(void *k_glue, void *k_wmma, const CsaCase *tc,
                           float *d_out_ref, float *d_out_got,
                           float *d_Q, uint16_t *d_win, uint16_t *d_comp,
                           int32_t *d_topk, float *d_sinks, float *d_freqs,
                           KaCsa *ka) {
    const uint32_t H = 64, D = 512;
    const size_t n_out = (size_t)tc->n_tok * H * D;

    // Populate topk_idx for this case
    if (tc->topk_k > 0) {
        for (uint32_t t = 0; t < tc->n_tok; t++) {
            for (uint32_t j = 0; j < tc->topk_k; j++) {
                int32_t val;
                if (tc->inject_invalid == 2 && ((j >= 16 && j < 48) || (j % 17 == 0))) {
                    val = (j & 1) ? -1 : (int32_t)(tc->n_comp + 5);
                } else if (tc->inject_invalid == 1 && (j % 11 == 3 || j == tc->topk_k - 1)) {
                    val = (j & 1) ? -1 : (int32_t)(tc->n_comp + (j & 7));
                } else if (tc->n_comp > 0) {
                    val = (int32_t)(xorshift32() % tc->n_comp);
                } else {
                    val = -1;
                }
                d_topk[(size_t)t * tc->topk_k + j] = val;
            }
        }
    }

    // Poison output buffers so missing stores are caught immediately
    for (size_t i = 0; i < n_out; i++) {
        d_out_ref[i] = -999.0f;
        d_out_got[i] = -777.0f;
    }

    const float scale = 1.0f / sqrtf((float)D);
    memset(ka, 0, sizeof(*ka));
    ka->ptr[1] = (uint64_t)d_Q;
    ka->ptr[2] = (uint64_t)d_win;
    ka->ptr[3] = (uint64_t)d_comp;
    ka->ptr[4] = (uint64_t)d_topk;
    ka->ptr[5] = (uint64_t)d_sinks;
    ka->ptr[6] = (uint64_t)d_freqs;
    ka->B = tc->n_tok;
    ka->D = tc->pos0;
    ka->param0 = (tc->ring_cap << 16) | (tc->window & 0xFFFFu);
    ka->mode = 6;
    ka->submode = (tc->ratio << 16) | (tc->topk_k & 0xFFFFu);
    ka->flags = (tc->floor_pos << 1) | (tc->out_grouped & 1u);
    ka->fparam0 = f32_bits(scale);
    ka->param1 = tc->n_comp;

    // Reference: k_dsv41_pf_glue mode=6
    ka->ptr[0] = (uint64_t)d_out_ref;
    csa_hdp_flush();
    check_rc(kfd_dispatch(k_glue, ka, tc->n_tok * 8u * 256u, 256u, CSA_LDS_MODE6), "mode6");

    // Candidate: k_dsv41_csa_attn_wmma
    ka->ptr[0] = (uint64_t)d_out_got;
    csa_hdp_flush();
    check_rc(kfd_dispatch(k_wmma, ka, tc->n_tok * CSA_WMMA_WGS_PER_TOK * 256u, 256u, CSA_LDS_WMMA), "wmma");

    double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    size_t worst = 0;
    int nans = 0;
    for (size_t i = 0; i < n_out; i++) {
        float g = d_out_got[i], r = d_out_ref[i];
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
    int ok = (nans == 0) && (max_abs < 2e-3);
    printf("  [%s] %-42s max_abs=%.3e rel_l2=%.3e (idx=%zu got=%.5g ref=%.5g nan=%d)\n",
           ok ? "PASS" : "FAIL", tc->name, max_abs, rel_l2, worst,
           d_out_got[worst], d_out_ref[worst], nans);
    return ok ? 0 : 1;
}

static void run_bench(const char *label, void *k_glue, void *k_wmma,
                      uint32_t n_tok, uint32_t pos0, uint32_t ratio,
                      uint32_t topk_k, uint32_t n_comp, uint32_t floor_pos,
                      void *d_out, void *d_Q, void *d_win, void *d_comp,
                      int32_t *d_topk, void *d_sinks, void *d_freqs, KaCsa *ka) {
    const uint32_t D = 512;
    if (topk_k > 0 && n_comp > 0) {
        for (uint32_t t = 0; t < n_tok; t++) {
            for (uint32_t j = 0; j < topk_k; j++) {
                d_topk[(size_t)t * topk_k + j] = (int32_t)((t * 7u + j * 3u) % n_comp);
            }
        }
    }

    memset(ka, 0, sizeof(*ka));
    ka->ptr[0] = (uint64_t)d_out;
    ka->ptr[1] = (uint64_t)d_Q;
    ka->ptr[2] = (uint64_t)d_win;
    ka->ptr[3] = (uint64_t)d_comp;
    ka->ptr[4] = (uint64_t)d_topk;
    ka->ptr[5] = (uint64_t)d_sinks;
    ka->ptr[6] = (uint64_t)d_freqs;
    ka->B = n_tok;
    ka->D = pos0;
    ka->param0 = (512u << 16) | 128u;
    ka->mode = 6;
    ka->submode = (ratio << 16) | topk_k;
    ka->flags = (floor_pos << 1) | 1u; // out_grouped = 1 (production path!)
    ka->fparam0 = f32_bits(1.0f / sqrtf((float)D));
    ka->param1 = n_comp;
    csa_hdp_flush();

    const int warmup = 10;
    const int iters = 20;

    for (int i = 0; i < warmup; i++)
        check_rc(kfd_dispatch(k_glue, ka, n_tok * 8u * 256u, 256u, CSA_LDS_MODE6), "bench_m6_w");
    double t0 = now_ms();
    for (int i = 0; i < iters; i++)
        check_rc(kfd_dispatch(k_glue, ka, n_tok * 8u * 256u, 256u, CSA_LDS_MODE6), "bench_m6");
    double ms_m6 = (now_ms() - t0) / (double)iters;

    for (int i = 0; i < warmup; i++)
        check_rc(kfd_dispatch(k_wmma, ka, n_tok * CSA_WMMA_WGS_PER_TOK * 256u, 256u, CSA_LDS_WMMA), "bench_wmma_w");
    double t1 = now_ms();
    for (int i = 0; i < iters; i++)
        check_rc(kfd_dispatch(k_wmma, ka, n_tok * CSA_WMMA_WGS_PER_TOK * 256u, 256u, CSA_LDS_WMMA), "bench_wmma");
    double ms_wmma = (now_ms() - t1) / (double)iters;

    double k_eff = (ratio == 0) ? 128.0 : (128.0 + (double)topk_k);
    double tflops = (double)n_tok * 64.0 * k_eff * 512.0 * 4.0 * 1e-12; // QK^T + PV
    printf("  %-34s mode6=%7.3f ms  wmma=%7.3f ms  speedup=%5.2fx  (wmma=%5.1f TF/s)\n",
           label, ms_m6, ms_wmma, ms_m6 / ms_wmma, tflops / (ms_wmma * 1e-3));
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : ".";
    char p_glue[512], p_wmma[512];
    snprintf(p_glue, sizeof(p_glue), "%s/k_dsv41_pf_glue.bin", dir);
    snprintf(p_wmma, sizeof(p_wmma), "%s/k_dsv41_csa_attn_wmma.bin", dir);

    if (kfd_init() != 0) {
        fprintf(stderr, "ERROR: kfd_init failed\n");
        return 1;
    }

    void *k_glue = load_blob(p_glue);
    void *k_wmma = load_blob(p_wmma);

    printf("=== DeepSeek-V4.1 BF16 WMMA CSA Parity Suite (%s) ===\n", ARCH_NAME);

    const uint32_t MAX_TOK = 384;
    const uint32_t H = 64, D = 512, MAX_RING = 512, MAX_COMP = 4096, MAX_TOPK = 512;

    float    *d_out_ref = (float *)alloc_gtt((size_t)MAX_TOK * H * D * 4);
    float    *d_out_got = (float *)alloc_gtt((size_t)MAX_TOK * H * D * 4);
    float    *d_Q       = (float *)alloc_gtt((size_t)MAX_TOK * H * D * 4);
    uint16_t *d_win     = (uint16_t *)alloc_gtt((size_t)MAX_RING * D * 2);
    uint16_t *d_comp    = (uint16_t *)alloc_gtt((size_t)MAX_COMP * D * 2);
    int32_t  *d_topk    = (int32_t *)alloc_gtt((size_t)MAX_TOK * MAX_TOPK * 4);
    float    *d_sinks   = (float *)alloc_gtt((size_t)H * 4);
    float    *d_freqs   = (float *)alloc_gtt(32u * 4u);
    KaCsa    *ka        = (KaCsa *)alloc_gtt(sizeof(KaCsa));

    // Realistic RMS-scaled Q, KV, sinks, and RoPE frequencies
    for (size_t i = 0; i < (size_t)MAX_TOK * H * D; i++)
        d_Q[i] = rand_uniform(-0.8f, 0.8f);
    for (size_t i = 0; i < (size_t)MAX_RING * D; i++)
        d_win[i] = f32_to_bf16_rne(rand_uniform(-0.8f, 0.8f));
    for (size_t i = 0; i < (size_t)MAX_COMP * D; i++)
        d_comp[i] = f32_to_bf16_rne(rand_uniform(-0.8f, 0.8f));
    for (uint32_t h = 0; h < H; h++)
        d_sinks[h] = rand_uniform(-3.0f, 3.0f);
    for (uint32_t p = 0; p < 32; p++)
        d_freqs[p] = powf(10000.0f, -2.0f * (float)p / 64.0f);

    const CsaCase cases[] = {
        { "L0..1 window-only ratio=0 flat",       32,  256, 512, 128, 0,   0,    0,    0, 0, 0 },
        { "L0..1 window-only ratio=0 grouped",    32,  256, 512, 128, 0,   0,    0,    0, 1, 0 },
        { "L0..1 pos0=0 ramp-up flat",            24,    0, 512, 128, 0,   0,    0,    0, 0, 0 },
        { "L2..19 ratio=2 n_comp=2048 flat",      32, 3584, 512, 128, 2, 512, 2048,    0, 0, 0 },
        { "L2..19 ratio=2 n_comp=2048 grouped",   32, 3584, 512, 128, 2, 512, 2048,    0, 1, 0 },
        { "L20..39 ratio=1 n_comp=4096 flat",     32, 3584, 512, 128, 1, 512, 4096,    0, 0, 0 },
        { "L20..39 ratio=1 n_comp=4096 grouped",  32, 3584, 512, 128, 1, 512, 4096,    0, 1, 0 },
        { "CED tail floor=3968 n_tok=128 flat",  128, 3968, 512, 128, 1, 512, 4096, 3968, 0, 0 },
        { "CED tail floor=3968 n_tok=128 grp",   128, 3968, 512, 128, 1, 512, 4096, 3968, 1, 0 },
        { "Invalid -1 & OOB topk_idx (sparse)",   32, 2048, 512, 128, 1, 512, 2048,    0, 1, 1 },
        { "Invalid -1 full-16-key empty tiles",   16, 2048, 512, 128, 2, 256, 1024,    0, 0, 2 },
        { "Non-pow2 ring_cap=300 ratio=2 grp",    24,  700, 300, 128, 2, 128, 1024,    0, 1, 1 },
    };

    int fails = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        fails += run_parity_case(k_glue, k_wmma, &cases[i],
                                 d_out_ref, d_out_got, d_Q, d_win, d_comp,
                                 d_topk, d_sinks, d_freqs, ka);
    }

    if (fails == 0) {
        printf("\n=== DeepSeek-V4.1 CSA Microbenchmark (%s, VRAM-resident) ===\n", ARCH_NAME);
        void    *v_out   = alloc_vram((size_t)MAX_TOK * H * D * 4);
        void    *v_Q     = alloc_vram((size_t)MAX_TOK * H * D * 4);
        void    *v_win   = alloc_vram((size_t)MAX_RING * D * 2);
        void    *v_comp  = alloc_vram((size_t)MAX_COMP * D * 2);
        int32_t *v_topk  = (int32_t *)alloc_vram((size_t)MAX_TOK * MAX_TOPK * 4);
        void    *v_sinks = alloc_vram((size_t)H * 4);
        void    *v_freqs = alloc_vram(32u * 4u);

        memcpy(v_Q,     d_Q,     (size_t)MAX_TOK * H * D * 4);
        memcpy(v_win,   d_win,   (size_t)MAX_RING * D * 2);
        memcpy(v_comp,  d_comp,  (size_t)MAX_COMP * D * 2);
        memcpy(v_sinks, d_sinks, (size_t)H * 4);
        memcpy(v_freqs, d_freqs, 32u * 4u);

        run_bench("n_tok=384 K=640 (ratio=1, full)", k_glue, k_wmma,
                  384, 3584, 1, 512, 4096, 0,
                  v_out, v_Q, v_win, v_comp, v_topk, v_sinks, v_freqs, ka);
        run_bench("n_tok=384 K=640 (ratio=2, L2..19)", k_glue, k_wmma,
                  384, 3584, 2, 512, 2048, 0,
                  v_out, v_Q, v_win, v_comp, v_topk, v_sinks, v_freqs, ka);
        run_bench("n_tok=384 K=128 (window, L0..1)", k_glue, k_wmma,
                  384, 3584, 0, 0, 0, 0,
                  v_out, v_Q, v_win, v_comp, v_topk, v_sinks, v_freqs, ka);
        run_bench("n_tok=128 K=640 (CED tail)", k_glue, k_wmma,
                  128, 3968, 1, 512, 4096, 3968,
                  v_out, v_Q, v_win, v_comp, v_topk, v_sinks, v_freqs, ka);
    }

    printf("\nSUMMARY (%s): %s (fails=%d)\n", ARCH_NAME, fails == 0 ? "ALL_PASS" : "FAILED", fails);
    kfd_fini();
    return fails ? 1 : 0;
}
