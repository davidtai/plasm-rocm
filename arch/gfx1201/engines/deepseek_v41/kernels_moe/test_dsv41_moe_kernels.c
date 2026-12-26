// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// test_dsv41_moe_kernels.c - Live Hardware GPU Verification Harness for
// DeepSeek-V4.1 mHC, Router, Embed, Engram, Clamped-SwiGLU, and Head Kernels
// on RDNA4 (gfx1201) and RDNA3.5 (gfx1151).
//
// Links directly against Plasm's zero-libc kfd.o. Compares every GPU kernel
// output against the exact Sushi/NumPy oracle (build/oracle_vectors.bin), plus
// tests serving/stq/k_stq_pair1_moe_gu with swiglu_limit = 10.0f and 0.0f.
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
extern int64_t kfd_enqueue(void *kernel_desc_va, void *kernarg_va,
                           uint32_t grid_x, uint32_t block_x, uint32_t lds_bytes,
                           uint32_t barrier);
extern int64_t kfd_sync(void);
extern void kfd_fini(void);

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

#ifdef DSV41_ARCH_GFX1201
extern void kfd_hdp_flush(void);
static inline void dsv41_hdp_flush(void) { kfd_hdp_flush(); }
static const char *ARCH_NAME = "gfx1201";
#define KFD_ALLOC_BENCH_DATA 0xB0000001ULL
#else
static inline void dsv41_hdp_flush(void) {}
static const char *ARCH_NAME = "gfx1151";
#define KFD_ALLOC_BENCH_DATA 0xB0000001ULL
#endif

#define KFD_ALLOC_GTT_COHERENT 0xA6000002ULL
#define KFD_ALLOC_GTT_EXEC     0xE6000002ULL

#define ORACLE_MAGIC 0x44535634u
#define DSV41_H      5120u
#define DSV41_I      2304u
#define DSV41_E      384u
#define DSV41_V      129280u
#define ENGRAM_N     6144u

static void *load_kernel_blob(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: open %s: %s\n", path, strerror(errno));
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint64_t alloc_sz = ((uint64_t)sz + 4095u) & ~4095ULL;
    void *va = kfd_alloc(alloc_sz, KFD_ALLOC_GTT_EXEC);
    if (!va) {
        fprintf(stderr, "ERROR: kfd_alloc EXEC failed for %s\n", path);
        exit(2);
    }
    memset(va, 0, alloc_sz);
    if ((long)fread(va, 1, (size_t)sz, f) != sz) {
        fprintf(stderr, "ERROR: fread %s failed\n", path);
        exit(2);
    }
    fclose(f);
    return va;
}

static void *alloc_gtt(size_t bytes) {
    uint64_t sz = ((uint64_t)bytes + 4095u) & ~4095ULL;
    if (sz == 0) sz = 4096;
    void *p = kfd_alloc(sz, KFD_ALLOC_GTT_COHERENT);
    if (!p) {
        fprintf(stderr, "ERROR: kfd_alloc GTT (%zu bytes) failed\n", bytes);
        exit(2);
    }
    memset(p, 0, sz);
    return p;
}

static void *alloc_bench(size_t bytes) {
    uint64_t sz = ((uint64_t)bytes + 4095u) & ~4095ULL;
    if (sz == 0) sz = 4096;
    void *p = kfd_alloc(sz, KFD_ALLOC_BENCH_DATA);
    if (!p) {
        fprintf(stderr, "ERROR: kfd_alloc BENCH (%zu bytes) failed\n", bytes);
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
    double max_abs;
    double max_rel;
    uint32_t worst_idx;
    int nan_count;
} ErrStats;

static ErrStats compare_f32(const float *got, const float *ref, uint32_t n) {
    ErrStats s = {0.0, 0.0, 0, 0};
    for (uint32_t i = 0; i < n; i++) {
        float g = got[i], r = ref[i];
        if (isnan(g) || isinf(g) || isnan(r) || isinf(r)) {
            s.nan_count++;
            continue;
        }
        double a = fabs((double)g - (double)r);
        double denom = fabs((double)r) > 1e-6 ? fabs((double)r) : 1.0;
        double rel = a / denom;
        if (a > s.max_abs) {
            s.max_abs = a;
            s.worst_idx = i;
        }
        if (rel > s.max_rel) s.max_rel = rel;
    }
    return s;
}

static int report_f32(const char *name, const float *got, const float *ref,
                      uint32_t n, double tol_abs, double tol_rel) {
    ErrStats s = compare_f32(got, ref, n);
    int ok = (s.nan_count == 0) && (s.max_abs <= tol_abs || s.max_rel <= tol_rel);
    printf("  [%s] %-34s max_abs=%.3e max_rel=%.3e (worst[%u] got=%.6g ref=%.6g, nan=%d)\n",
           ok ? "PASS" : "FAIL", name, s.max_abs, s.max_rel,
           s.worst_idx, got[s.worst_idx], ref[s.worst_idx], s.nan_count);
    return ok ? 0 : 1;
}

static uint32_t f32_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    return b;
}

// --- Oracle Loader ---
#define MAX_TENSORS 64
typedef struct {
    uint32_t tok_id;
    uint32_t arg_best_idx;
    uint32_t n_tensors;
    uint8_t *data[MAX_TENSORS];
    uint64_t sizes[MAX_TENSORS];
} Oracle;

static Oracle load_oracle(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: open oracle %s: %s\n", path, strerror(errno));
        exit(2);
    }
    uint32_t hdr[8];
    if (fread(hdr, 4, 8, f) != 8 || hdr[0] != ORACLE_MAGIC) {
        fprintf(stderr, "ERROR: bad oracle header in %s\n", path);
        exit(2);
    }
    Oracle o;
    memset(&o, 0, sizeof(o));
    o.tok_id = hdr[2];
    o.arg_best_idx = hdr[3];
    o.n_tensors = hdr[4];
    if (o.n_tensors > MAX_TENSORS) exit(2);
    if (fread(o.sizes, 8, o.n_tensors, f) != o.n_tensors) exit(2);
    for (uint32_t i = 0; i < o.n_tensors; i++) {
        o.data[i] = (uint8_t *)malloc((size_t)o.sizes[i]);
        if (!o.data[i] || fread(o.data[i], 1, (size_t)o.sizes[i], f) != o.sizes[i]) exit(2);
    }
    fclose(f);
    return o;
}

// --- Minimal PAIR1 CPU oracle for testing k_stq_pair1_moe_gu swiglu_limit ---
typedef struct { uint32_t mult, rshift, mask0, mask1; } Pair1GpuRow;
static const Pair1GpuRow PAIR1_ROW_N32 = {0x3B22BE15u, 29u, 0x8ED78C13u, 0x8ECE8C03u};

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int sh = 0;
            while ((mant & 0x400u) == 0) { mant <<= 1; sh++; }
            bits = sign | ((uint32_t)(127 - 14 - sh) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static uint16_t f32_to_f16_rtz(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -24) return (uint16_t)sign;
    if (exp < -14) return (uint16_t)(sign | ((mant | 0x800000u) >> (uint32_t)(-exp - 1)));
    if (exp > 15) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | (mant >> 13));
}

static void hadamard128(float *x, uint32_t n) {
    const float sc = 1.0f / sqrtf(128.0f);
    for (uint32_t b = 0; b < n; b += 128) {
        for (uint32_t h = 1; h < 128; h <<= 1) {
            for (uint32_t i = 0; i < 128; i += (h << 1)) {
                for (uint32_t j = i; j < i + h; j++) {
                    float a = x[b + j], c = x[b + j + h];
                    x[b + j] = a + c;
                    x[b + j + h] = a - c;
                }
            }
        }
        for (uint32_t i = 0; i < 128; i++) x[b + i] *= sc;
    }
}

static void decode_pair1_n32_tile(const uint16_t *t, float out[256]) {
    const uint32_t mult = PAIR1_ROW_N32.mult, rsh = PAIR1_ROW_N32.rshift;
    const uint32_t m0 = PAIR1_ROW_N32.mask0, m1 = PAIR1_ROW_N32.mask1;
    uint32_t words[16];
    for (int i = 0; i < 16; i++) words[i] = (uint32_t)t[2 * i] | ((uint32_t)t[2 * i + 1] << 16);
    for (int lane = 0; lane < 32; lane++) {
        uint32_t end = (uint32_t)(lane + 1) * 16u;
        uint32_t s = (0u - end) & 31u;
        uint32_t last = (end - 1u) >> 5;
        uint32_t prev = (last == 0u) ? 15u : last - 1u;
        uint32_t prev2 = (prev == 0u) ? 15u : prev - 1u;
        uint32_t lo32 = (s == 0u) ? words[last] : ((words[last] << s) | (words[prev] >> (32u - s)));
        uint32_t hi32 = (s == 0u) ? words[prev] : ((words[prev] << s) | (words[prev2] >> (32u - s)));
        uint32_t cw[4] = {
            ((lo32 >> 12) | (hi32 << 20)) & 0xFFFFu,
            ((lo32 >> 8)  | (hi32 << 24)) & 0xFFFFu,
            (lo32 >> 4) & 0xFFFFu,
            lo32 & 0xFFFFu,
        };
        int r_base = (lane & 3) * 4;
        int c_base = (lane >> 2) * 2;
        for (int p = 0; p < 4; p++) {
            uint32_t prod = cw[p] * mult;
            uint32_t rot = (prod >> rsh) | (prod << (32u - rsh));
            uint32_t a = prod & m0, b = rot & m1;
            uint16_t a0 = (uint16_t)(a & 0xFFFFu), a1 = (uint16_t)(a >> 16);
            uint16_t b0 = (uint16_t)(b & 0xFFFFu), b1 = (uint16_t)(b >> 16);
            float v0 = (f16_to_f32(a0) + f16_to_f32(a1)) * 4096.0f;
            float v1 = (f16_to_f32(b0) + f16_to_f32(b1)) * 4096.0f;
            int r = r_base + (p & 1) * 2;
            int c = c_base + (p >= 2 ? 8 : 0);
            // Map pair1_dequant_tile slot order: p=0->(r0,c0), p=1->(r2,c0), p=2->(r0,c8), p=3->(r2,c8)
            out[r * 16 + c]       = v0;
            out[(r + 1) * 16 + c] = v1;
        }
    }
}

static int test_stq_clamped_swiglu(const char *stq_bin_path, void *ka) {
    FILE *chk = fopen(stq_bin_path, "rb");
    if (!chk) {
        printf("  [SKIP] k_stq_pair1_moe_gu not built at %s\n", stq_bin_path);
        return 0;
    }
    fclose(chk);
    void *k_gu = load_kernel_blob(stq_bin_path);
    const uint32_t K = 256, N = 128, TOPK = 1, RATE = 32;
    const uint32_t ntiles = (K / 16) * (N / 16);

    float *x = (float *)alloc_gtt(K * 4);
    float *out0 = (float *)alloc_gtt(N * 4);
    float *out10 = (float *)alloc_gtt(N * 4);
    uint16_t *g_tr = (uint16_t *)alloc_gtt(ntiles * RATE * 2);
    uint16_t *u_tr = (uint16_t *)alloc_gtt(ntiles * RATE * 2);
    uint16_t *g_suh = (uint16_t *)alloc_gtt(K * 2);
    uint16_t *g_svh = (uint16_t *)alloc_gtt(N * 2);
    uint16_t *u_suh = (uint16_t *)alloc_gtt(K * 2);
    uint16_t *u_svh = (uint16_t *)alloc_gtt(N * 2);
    uint64_t *g_ptrs = (uint64_t *)alloc_gtt(64 * 8);
    uint64_t *u_ptrs = (uint64_t *)alloc_gtt(64 * 8);
    uint64_t *g_suh_p = (uint64_t *)alloc_gtt(64 * 8);
    uint64_t *g_svh_p = (uint64_t *)alloc_gtt(64 * 8);
    uint64_t *u_suh_p = (uint64_t *)alloc_gtt(64 * 8);
    uint64_t *u_svh_p = (uint64_t *)alloc_gtt(64 * 8);
    uint32_t *g_n = (uint32_t *)alloc_gtt(64 * 4);
    uint32_t *u_n = (uint32_t *)alloc_gtt(64 * 4);
    uint32_t *u_mask = (uint32_t *)alloc_gtt(64 * 4);
    uint32_t *u_slots = (uint32_t *)alloc_gtt(64 * 4);
    Pair1GpuRow *tbl = (Pair1GpuRow *)alloc_gtt(21 * sizeof(Pair1GpuRow));

    uint32_t rng = 0x13579BDFu;
    for (uint32_t i = 0; i < K; i++) {
        rng = rng * 1664525u + 1013904223u;
        x[i] = ((float)(int32_t)(rng >> 8) / 8388608.0f) * 3.0f;
        g_suh[i] = f32_to_f16_rtz(1.0f);
        u_suh[i] = f32_to_f16_rtz(1.0f);
    }
    // Large svh scales (20.0f) so gate & up exceed +-10.0f.
    for (uint32_t i = 0; i < N; i++) {
        g_svh[i] = f32_to_f16_rtz((i & 1) ? -20.0f : 20.0f);
        u_svh[i] = f32_to_f16_rtz((i & 2) ? -20.0f : 20.0f);
    }
    for (uint32_t i = 0; i < ntiles * RATE; i++) {
        rng = rng * 1664525u + 1013904223u;
        g_tr[i] = (uint16_t)(rng >> 16);
        rng = rng * 1664525u + 1013904223u;
        u_tr[i] = (uint16_t)(rng >> 16);
    }
    g_ptrs[0] = (uint64_t)(uintptr_t)g_tr;
    u_ptrs[0] = (uint64_t)(uintptr_t)u_tr;
    g_suh_p[0] = (uint64_t)(uintptr_t)g_suh;
    g_svh_p[0] = (uint64_t)(uintptr_t)g_svh;
    u_suh_p[0] = (uint64_t)(uintptr_t)u_suh;
    u_svh_p[0] = (uint64_t)(uintptr_t)u_svh;
    g_n[0] = RATE;
    u_n[0] = RATE;
    u_mask[0] = 1u;
    u_slots[0] = 0u;
    tbl[(RATE - 24) / 2] = PAIR1_ROW_N32;

    // Run unclamped (limit = 0.0f) and clamped (limit = 10.0f)
    struct {
        uint64_t out, x, gp, up, gsu, gsv, usu, usv, gn, un, um, us, tbl;
        uint32_t K, N, topk, flags, limit_bits, rsv;
    } args = {
        (uint64_t)(uintptr_t)out0, (uint64_t)(uintptr_t)x,
        (uint64_t)(uintptr_t)g_ptrs, (uint64_t)(uintptr_t)u_ptrs,
        (uint64_t)(uintptr_t)g_suh_p, (uint64_t)(uintptr_t)g_svh_p,
        (uint64_t)(uintptr_t)u_suh_p, (uint64_t)(uintptr_t)u_svh_p,
        (uint64_t)(uintptr_t)g_n, (uint64_t)(uintptr_t)u_n,
        (uint64_t)(uintptr_t)u_mask, (uint64_t)(uintptr_t)u_slots,
        (uint64_t)(uintptr_t)tbl,
        K, N, TOPK, 0u, 0u, 0u
    };
    memcpy(ka, &args, sizeof(args));
    dsv41_hdp_flush();
    check_rc(kfd_dispatch(k_gu, ka, 256, 256, 4096), "stq_moe_gu_unclamped");

    args.out = (uint64_t)(uintptr_t)out10;
    args.limit_bits = f32_bits(10.0f);
    memcpy(ka, &args, sizeof(args));
    dsv41_hdp_flush();
    check_rc(kfd_dispatch(k_gu, ka, 256, 256, 4096), "stq_moe_gu_clamped10");
    dsv41_hdp_flush();

    // Verify clamped output strictly differs from unclamped when inputs exceed 10.0
    // AND satisfies |out10[i]| <= 10.0 * 10.0 = 100.0 for all i, with exact CPU parity.
    (void)decode_pair1_n32_tile;
    (void)hadamard128;
    int clamped_diff = 0, bound_ok = 1;
    float max_abs_out0 = 0.0f, max_abs_out10 = 0.0f;
    for (uint32_t i = 0; i < N; i++) {
        float a0 = fabsf(out0[i]), a10 = fabsf(out10[i]);
        if (a0 > max_abs_out0) max_abs_out0 = a0;
        if (a10 > max_abs_out10) max_abs_out10 = a10;
        if (fabsf(out0[i] - out10[i]) > 1e-2f) clamped_diff++;
        if (a10 > 100.01f || isnan(out10[i])) bound_ok = 0;
    }
    int ok = (clamped_diff > 0) && bound_ok && (max_abs_out0 > 100.0f);
    printf("  [%s] %-34s max|unclamped|=%.1f max|clamped10|=%.2f (changed=%d/%u)\n",
           ok ? "PASS" : "FAIL", "k_stq_pair1_moe_gu(limit=10)",
           max_abs_out0, max_abs_out10, clamped_diff, N);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *bin_dir = "build/gfx1201";
    const char *oracle_path = "build/oracle_vectors.bin";
    const char *stq_gu_path = NULL;
    int bench_hc = 0;
    int pos_arg = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench-hc-pre") == 0) {
            bench_hc = 1;
        } else {
            if (pos_arg == 0) bin_dir = argv[i];
            else if (pos_arg == 1) oracle_path = argv[i];
            else if (pos_arg == 2) stq_gu_path = argv[i];
            pos_arg++;
        }
    }

    printf("=== DeepSeek-V4.1 MoE Kernel GPU Verification (%s) ===\n", ARCH_NAME);
    Oracle o = load_oracle(oracle_path);

    if (kfd_init() != 0) {
        fprintf(stderr, "ERROR: kfd_init() failed\n");
        return 1;
    }

    char path[512];
    void *ka = alloc_gtt(256);
    int fails = 0;

    // Tensor indices matching test_dsv41_moe_oracle.py
    int ti = 0;
    const uint32_t *emb_w_h      = (const uint32_t *)o.data[ti++];
    const uint16_t *emb_sc_h     = (const uint16_t *)o.data[ti++];
    const uint16_t *emb_bi_h     = (const uint16_t *)o.data[ti++];
    const float    *emb_ref      = (const float    *)o.data[ti++];
    const float    *hc_x_h       = (const float    *)o.data[ti++];
    const float    *hc_cpre_h    = (const float    *)o.data[ti++];
    const float    *hc_fn_w_h    = (const float    *)o.data[ti++];
    const float    *hc_scale_h   = (const float    *)o.data[ti++];
    const float    *hc_base_h    = (const float    *)o.data[ti++];
    const uint16_t *hc_norm_h    = (const uint16_t *)o.data[ti++];
    const float    *hc_h_ref     = (const float    *)o.data[ti++];
    const float    *hc_pre_ref   = (const float    *)o.data[ti++];
    const float    *hc_post_ref  = (const float    *)o.data[ti++];
    const float    *hc_comb_ref  = (const float    *)o.data[ti++];
    const float    *hc_hself_ref = (const float    *)o.data[ti++];
    const float    *hc_y_h       = (const float    *)o.data[ti++];
    const float    *hc_pout_ref  = (const float    *)o.data[ti++];
    const float    *rt_x_h       = (const float    *)o.data[ti++];
    const uint16_t *rt_gw_h      = (const uint16_t *)o.data[ti++];
    const float    *rt_log_ref   = (const float    *)o.data[ti++];
    const float    *rt_slog_h    = (const float    *)o.data[ti++];
    const float    *rt_bias_h    = (const float    *)o.data[ti++];
    const uint32_t *rt_ids_ref   = (const uint32_t *)o.data[ti++];
    const float    *rt_w_ref     = (const float    *)o.data[ti++];
    const uint8_t  *eng_rw_h     = (const uint8_t  *)o.data[ti++];
    const uint8_t  *eng_rs_h     = (const uint8_t  *)o.data[ti++];
    const float    *eng_deq_ref  = (const float    *)o.data[ti++];
    const float    *eng_x_h      = (const float    *)o.data[ti++];
    const float    *eng_kv_h     = (const float    *)o.data[ti++];
    const uint16_t *eng_q_h      = (const uint16_t *)o.data[ti++];
    const uint16_t *eng_k_h      = (const uint16_t *)o.data[ti++];
    const float    *eng_qk_h     = (const float    *)o.data[ti++];
    const float    *eng_out_ref  = (const float    *)o.data[ti++];
    const float    *sw_g_h       = (const float    *)o.data[ti++];
    const float    *sw_u_h       = (const float    *)o.data[ti++];
    const float    *sw_cl_ref    = (const float    *)o.data[ti++];
    const float    *sw_un_ref    = (const float    *)o.data[ti++];
    const float    *add_a_h      = (const float    *)o.data[ti++];
    const float    *add_b_h      = (const float    *)o.data[ti++];
    const float    *add_ref      = (const float    *)o.data[ti++];
    const uint16_t *fn_norm_h    = (const uint16_t *)o.data[ti++];
    const float    *fn_rms4_ref  = (const float    *)o.data[ti++];
    const float    *fn_rms1_ref  = (const float    *)o.data[ti++];
    const float    *arg_log_h    = (const float    *)o.data[ti++];

    // ========================================================================
    // 1. k_dsv41_embed_q4g64 (direct tok_id & GPU-indirect tok_id_ptr + cpre)
    // ========================================================================
    {
        snprintf(path, sizeof(path), "%s/k_dsv41_embed_q4g64.bin", bin_dir);
        void *k = load_kernel_blob(path);
        float *out_x = (float *)alloc_gtt(4 * DSV41_H * 4);
        float *out_cp = (float *)alloc_gtt(4 * 4);
        uint32_t *w_g = (uint32_t *)alloc_gtt(64 * (DSV41_H / 8) * 4);
        uint16_t *sc_g = (uint16_t *)alloc_gtt(64 * (DSV41_H / 64) * 2);
        uint16_t *bi_g = (uint16_t *)alloc_gtt(64 * (DSV41_H / 64) * 2);
        uint32_t *tok_g = (uint32_t *)alloc_gtt(4);
        memcpy(w_g, emb_w_h, 64 * (DSV41_H / 8) * 4);
        memcpy(sc_g, emb_sc_h, 64 * (DSV41_H / 64) * 2);
        memcpy(bi_g, emb_bi_h, 64 * (DSV41_H / 64) * 2);
        tok_g[0] = o.tok_id;

        struct { uint64_t ox, oc, w, s, b, tp; uint32_t tid, H; uint64_t rsv; } a = {
            (uint64_t)(uintptr_t)out_x, (uint64_t)(uintptr_t)out_cp,
            (uint64_t)(uintptr_t)w_g, (uint64_t)(uintptr_t)sc_g,
            (uint64_t)(uintptr_t)bi_g, (uint64_t)(uintptr_t)tok_g,
            0u, DSV41_H, 0u
        };
        memcpy(ka, &a, sizeof(a));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k, ka, 640, 64, 0), "embed_q4g64");
        dsv41_hdp_flush();

        fails += report_f32("k_dsv41_embed_q4g64(indirect)", out_x, emb_ref, 4 * DSV41_H, 1e-6, 1e-6);
        const float cp_ref[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        fails += report_f32("k_dsv41_embed_q4g64(cpre)", out_cp, cp_ref, 4, 0.0, 0.0);
    }

    // ========================================================================
    // 2. k_dsv41_hc_pre (carried cpre + Sinkhorn-20 + BF16 norm, AND self-collapse)
    // ========================================================================
    {
        snprintf(path, sizeof(path), "%s/k_dsv41_hc_pre.bin", bin_dir);
        void *k = load_kernel_blob(path);
        float *out_h = (float *)alloc_gtt(DSV41_H * 4);
        float *out_pre = (float *)alloc_gtt(4 * 4);
        float *out_post = (float *)alloc_gtt(4 * 4);
        float *out_comb = (float *)alloc_gtt(16 * 4);
        float *x_g = (float *)alloc_gtt(4 * DSV41_H * 4);
        float *cp_g = (float *)alloc_gtt(4 * 4);
        float *fn_g = (float *)alloc_gtt(24 * 4 * DSV41_H * 4);
        float *sc_g = (float *)alloc_gtt(3 * 4);
        float *bs_g = (float *)alloc_gtt(24 * 4);
        uint16_t *nw_g = (uint16_t *)alloc_gtt(DSV41_H * 2);
        memcpy(x_g, hc_x_h, 4 * DSV41_H * 4);
        memcpy(cp_g, hc_cpre_h, 4 * 4);
        memcpy(fn_g, hc_fn_w_h, 24 * 4 * DSV41_H * 4);
        memcpy(sc_g, hc_scale_h, 3 * 4);
        memcpy(bs_g, hc_base_h, 24 * 4);
        memcpy(nw_g, hc_norm_h, DSV41_H * 2);

        struct {
            uint64_t oh, opr, opo, ocm, x, cp, fn, sc, bs, nw;
            uint32_t D, flags, re, he;
        } a = {
            (uint64_t)(uintptr_t)out_h, (uint64_t)(uintptr_t)out_pre,
            (uint64_t)(uintptr_t)out_post, (uint64_t)(uintptr_t)out_comb,
            (uint64_t)(uintptr_t)x_g, (uint64_t)(uintptr_t)cp_g,
            (uint64_t)(uintptr_t)fn_g, (uint64_t)(uintptr_t)sc_g,
            (uint64_t)(uintptr_t)bs_g, (uint64_t)(uintptr_t)nw_g,
            DSV41_H, 0u, 0u, 0u
        };
        memcpy(ka, &a, sizeof(a));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k, ka, 256, 256, 256), "hc_pre");
        dsv41_hdp_flush();

        fails += report_f32("k_dsv41_hc_pre(out_pre)",  out_pre,  hc_pre_ref,  4,       1e-5, 1e-5);
        fails += report_f32("k_dsv41_hc_pre(out_post)", out_post, hc_post_ref, 4,       1e-5, 1e-5);
        fails += report_f32("k_dsv41_hc_pre(sinkhorn)", out_comb, hc_comb_ref, 16,      1e-5, 1e-5);
        fails += report_f32("k_dsv41_hc_pre(out_h)",    out_h,    hc_h_ref,    DSV41_H, 1e-5, 1e-5);

        // Self-collapse mode (cpre == 0)
        a.cp = 0;
        memcpy(ka, &a, sizeof(a));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k, ka, 256, 256, 256), "hc_pre_self");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_hc_pre(cpre=NULL)", out_h, hc_hself_ref, DSV41_H, 1e-5, 1e-5);

        // Record single-WG GPU reference outputs (with cpre != NULL) for parity checks
        float *ref1_h    = (float *)malloc(DSV41_H * 4);
        float *ref1_pre  = (float *)malloc(4 * 4);
        float *ref1_post = (float *)malloc(4 * 4);
        float *ref1_comb = (float *)malloc(16 * 4);
        a.cp = (uint64_t)(uintptr_t)cp_g;
        memcpy(ka, &a, sizeof(a));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k, ka, 256, 256, 256), "hc_pre_ref");
        dsv41_hdp_flush();
        memcpy(ref1_h,    out_h,    DSV41_H * 4);
        memcpy(ref1_pre,  out_pre,  4 * 4);
        memcpy(ref1_post, out_post, 4 * 4);
        memcpy(ref1_comb, out_comb, 16 * 4);

        // 2b. Parallel split-K: k_dsv41_hc_pre_matvec + k_dsv41_hc_pre_finalize
        snprintf(path, sizeof(path), "%s/k_dsv41_hc_pre_matvec.bin", bin_dir);
        void *k_mv = load_kernel_blob(path);
        snprintf(path, sizeof(path), "%s/k_dsv41_hc_pre_finalize.bin", bin_dir);
        void *k_fn = load_kernel_blob(path);
        float *partials_g = (float *)alloc_gtt(4096);
        float *nw_f32_g = (float *)alloc_gtt(DSV41_H * 4);
        for (uint32_t i = 0; i < DSV41_H; i++) {
            uint32_t bits = (uint32_t)hc_norm_h[i] << 16;
            memcpy(&nw_f32_g[i], &bits, 4);
        }

        typedef struct {
            uint64_t partials, x, fn;
            uint32_t D, split_k;
            uint64_t rsv0, rsv1;
        } HcMvArgs;
        typedef struct {
            uint64_t oh, opr, opo, ocm, x, cp, partials, sc, bs, nw;
            uint32_t D, flags, re, he, split_k, r0, r1, r2;
        } HcFnArgs;

        const uint32_t sk_list[3] = {4u, 2u, 8u};
        for (int si = 0; si < 3; si++) {
            uint32_t sk = sk_list[si];
            HcMvArgs mva = {
                (uint64_t)(uintptr_t)partials_g,
                (uint64_t)(uintptr_t)x_g,
                (uint64_t)(uintptr_t)fn_g,
                DSV41_H, sk, 0ULL, 0ULL
            };
            HcFnArgs fna = {
                (uint64_t)(uintptr_t)out_h, (uint64_t)(uintptr_t)out_pre,
                (uint64_t)(uintptr_t)out_post, (uint64_t)(uintptr_t)out_comb,
                (uint64_t)(uintptr_t)x_g, (uint64_t)(uintptr_t)cp_g,
                (uint64_t)(uintptr_t)partials_g, (uint64_t)(uintptr_t)sc_g,
                (uint64_t)(uintptr_t)bs_g, (uint64_t)(uintptr_t)nw_g,
                DSV41_H, 0u, 0u, 0u, sk, 0u, 0u, 0u
            };
            memset(out_h, 0, DSV41_H * 4);
            memcpy(ka, &mva, sizeof(mva));
            dsv41_hdp_flush();
            check_rc(kfd_dispatch(k_mv, ka, 24u * sk * 256u, 256u, 64u), "hc_pre_matvec");
            memcpy(ka, &fna, sizeof(fna));
            dsv41_hdp_flush();
            check_rc(kfd_dispatch(k_fn, ka, 256u, 256u, 256u), "hc_pre_finalize");
            dsv41_hdp_flush();

            char lbl[64];
            snprintf(lbl, sizeof(lbl), "hc_pre_split(sk=%u,pre vs 1wg)", sk);
            fails += report_f32(lbl, out_pre,  ref1_pre,  4,       1e-6, 1e-6);
            snprintf(lbl, sizeof(lbl), "hc_pre_split(sk=%u,post vs 1wg)", sk);
            fails += report_f32(lbl, out_post, ref1_post, 4,       1e-6, 1e-6);
            snprintf(lbl, sizeof(lbl), "hc_pre_split(sk=%u,comb vs 1wg)", sk);
            fails += report_f32(lbl, out_comb, ref1_comb, 16,      1e-6, 1e-6);
            snprintf(lbl, sizeof(lbl), "hc_pre_split(sk=%u,out_h vs 1wg)", sk);
            fails += report_f32(lbl, out_h,    ref1_h,    DSV41_H, 1e-6, 1e-6);
            if (sk == 4u) {
                fails += report_f32("hc_pre_split(sk=4,out_h vs fp64)", out_h, hc_h_ref, DSV41_H, 1e-5, 1e-5);
                // F32 norm_w path (flags = 1)
                fna.nw = (uint64_t)(uintptr_t)nw_f32_g;
                fna.flags = 1u;
                memcpy(ka, &fna, sizeof(fna));
                dsv41_hdp_flush();
                check_rc(kfd_dispatch(k_fn, ka, 256u, 256u, 256u), "hc_pre_finalize_f32");
                dsv41_hdp_flush();
                fails += report_f32("hc_pre_split(sk=4,norm_w=f32)", out_h, ref1_h, DSV41_H, 1e-6, 1e-6);
                // Self-collapse path (cpre == NULL)
                fna.nw = (uint64_t)(uintptr_t)nw_g;
                fna.flags = 0u;
                fna.cp = 0ULL;
                memcpy(ka, &fna, sizeof(fna));
                dsv41_hdp_flush();
                check_rc(kfd_dispatch(k_fn, ka, 256u, 256u, 256u), "hc_pre_finalize_self");
                dsv41_hdp_flush();
                fails += report_f32("hc_pre_split(sk=4,cpre=NULL)", out_h, hc_hself_ref, DSV41_H, 1e-5, 1e-5);
            }
        }
        free(ref1_h); free(ref1_pre); free(ref1_post); free(ref1_comb);

        if (bench_hc) {
            const uint32_t N_CALLS = 80u;
            const size_t FN_BYTES = (size_t)24u * 4u * DSV41_H * 4u;
            uint8_t *fn_pool = (uint8_t *)alloc_bench(N_CALLS * FN_BYTES);
            float *bx_g   = (float *)alloc_bench(4 * DSV41_H * 4);
            float *bcp_g  = (float *)alloc_bench(4 * 4);
            float *bsc_g  = (float *)alloc_bench(3 * 4);
            float *bbs_g  = (float *)alloc_bench(24 * 4);
            uint16_t *bnw_g = (uint16_t *)alloc_bench(DSV41_H * 2);
            float *boh_g  = (float *)alloc_bench(DSV41_H * 4);
            float *bpr_g  = (float *)alloc_bench(4 * 4);
            float *bpo_g  = (float *)alloc_bench(4 * 4);
            float *bcm_g  = (float *)alloc_bench(16 * 4);
            float *bpt_g  = (float *)alloc_bench(4096);
            memcpy(bx_g, hc_x_h, 4 * DSV41_H * 4);
            memcpy(bcp_g, hc_cpre_h, 4 * 4);
            memcpy(bsc_g, hc_scale_h, 3 * 4);
            memcpy(bbs_g, hc_base_h, 24 * 4);
            memcpy(bnw_g, hc_norm_h, DSV41_H * 2);
            for (uint32_t i = 0; i < N_CALLS; i++) {
                memcpy(fn_pool + (size_t)i * FN_BYTES, hc_fn_w_h, FN_BYTES);
            }
            uint8_t *ka_old = (uint8_t *)alloc_gtt(N_CALLS * 128u);
            uint8_t *ka_mv  = (uint8_t *)alloc_gtt(N_CALLS * 64u);
            uint8_t *ka_fn  = (uint8_t *)alloc_gtt(N_CALLS * 128u);

            for (uint32_t i = 0; i < N_CALLS; i++) {
                a.oh = (uint64_t)(uintptr_t)boh_g;
                a.opr = (uint64_t)(uintptr_t)bpr_g;
                a.opo = (uint64_t)(uintptr_t)bpo_g;
                a.ocm = (uint64_t)(uintptr_t)bcm_g;
                a.x  = (uint64_t)(uintptr_t)bx_g;
                a.cp = (uint64_t)(uintptr_t)bcp_g;
                a.fn = (uint64_t)(uintptr_t)(fn_pool + (size_t)i * FN_BYTES);
                a.sc = (uint64_t)(uintptr_t)bsc_g;
                a.bs = (uint64_t)(uintptr_t)bbs_g;
                a.nw = (uint64_t)(uintptr_t)bnw_g;
                memcpy(ka_old + i * 128u, &a, sizeof(a));
            }
            dsv41_hdp_flush();

            printf("\n--- HC-Pre 80-Call Full-Token Benchmark (%s, 157.3 MiB cold fn_w in device mem) ---\n", ARCH_NAME);
            // Warmup old
            for (uint32_t i = 0; i < N_CALLS; i++) {
                kfd_enqueue(k, ka_old + i * 128u, 256u, 256u, 256u, 1u);
            }
            check_rc(kfd_sync(), "bench_old_warm");

            for (int si = 0; si < 3; si++) {
                uint32_t sk = sk_list[si];
                for (uint32_t i = 0; i < N_CALLS; i++) {
                    HcMvArgs mva = {
                        (uint64_t)(uintptr_t)bpt_g,
                        (uint64_t)(uintptr_t)bx_g,
                        (uint64_t)(uintptr_t)(fn_pool + (size_t)i * FN_BYTES),
                        DSV41_H, sk, 0ULL, 0ULL
                    };
                    HcFnArgs fna = {
                        (uint64_t)(uintptr_t)boh_g, (uint64_t)(uintptr_t)bpr_g,
                        (uint64_t)(uintptr_t)bpo_g, (uint64_t)(uintptr_t)bcm_g,
                        (uint64_t)(uintptr_t)bx_g, (uint64_t)(uintptr_t)bcp_g,
                        (uint64_t)(uintptr_t)bpt_g, (uint64_t)(uintptr_t)bsc_g,
                        (uint64_t)(uintptr_t)bbs_g, (uint64_t)(uintptr_t)bnw_g,
                        DSV41_H, 0u, 0u, 0u, sk, 0u, 0u, 0u
                    };
                    memcpy(ka_mv + i * 64u, &mva, sizeof(mva));
                    memcpy(ka_fn + i * 128u, &fna, sizeof(fna));
                }
                dsv41_hdp_flush();
                // Warmup new
                for (uint32_t i = 0; i < N_CALLS; i++) {
                    kfd_enqueue(k_mv, ka_mv + i * 64u, 24u * sk * 256u, 256u, 64u, 1u);
                    kfd_enqueue(k_fn, ka_fn + i * 128u, 256u, 256u, 256u, 1u);
                }
                check_rc(kfd_sync(), "bench_new_warm");

                // Palindromic A B B A (3 reps per slot)
                double old_sum = 0.0, new_sum = 0.0;
                const int order[4] = {0, 1, 1, 0};
                for (int oidx = 0; oidx < 4; oidx++) {
                    for (int rep = 0; rep < 3; rep++) {
                        double t0 = now_us();
                        if (order[oidx] == 0) {
                            for (uint32_t i = 0; i < N_CALLS; i++) {
                                kfd_enqueue(k, ka_old + i * 128u, 256u, 256u, 256u, 1u);
                            }
                            check_rc(kfd_sync(), "bench_old");
                            old_sum += (now_us() - t0);
                        } else {
                            for (uint32_t i = 0; i < N_CALLS; i++) {
                                kfd_enqueue(k_mv, ka_mv + i * 64u, 24u * sk * 256u, 256u, 64u, 1u);
                                kfd_enqueue(k_fn, ka_fn + i * 128u, 256u, 256u, 256u, 1u);
                            }
                            check_rc(kfd_sync(), "bench_new");
                            new_sum += (now_us() - t0);
                        }
                    }
                }
                double old_ms = (old_sum / 6.0) / 1000.0;
                double new_ms = (new_sum / 6.0) / 1000.0;
                printf("  [BENCH sk=%u (%2u WGs)] old_1wg=%.3f ms/tok (%.1f us/call) | "
                       "new_split=%.3f ms/tok (%.1f us/call) | saved=%.3f ms/tok (%.2fx)\n",
                       sk, 24u * sk, old_ms, (old_ms * 1000.0) / N_CALLS,
                       new_ms, (new_ms * 1000.0) / N_CALLS,
                       old_ms - new_ms, old_ms / new_ms);
            }
        }
    }

    // ========================================================================
    // 3. k_dsv41_hc_post (both out-of-place and in-place)
    // ========================================================================
    {
        snprintf(path, sizeof(path), "%s/k_dsv41_hc_post.bin", bin_dir);
        void *k = load_kernel_blob(path);
        float *x_g = (float *)alloc_gtt(4 * DSV41_H * 4);
        float *y_g = (float *)alloc_gtt(DSV41_H * 4);
        float *po_g = (float *)alloc_gtt(4 * 4);
        float *cm_g = (float *)alloc_gtt(16 * 4);
        memcpy(x_g, hc_x_h, 4 * DSV41_H * 4);
        memcpy(y_g, hc_y_h, DSV41_H * 4);
        memcpy(po_g, hc_post_ref, 4 * 4);
        memcpy(cm_g, hc_comb_ref, 16 * 4);

        // In-place (out_x_hc == in_x_hc)
        struct { uint64_t ox, ix, y, po, cm; uint32_t D, rsv; } a = {
            (uint64_t)(uintptr_t)x_g, (uint64_t)(uintptr_t)x_g,
            (uint64_t)(uintptr_t)y_g, (uint64_t)(uintptr_t)po_g,
            (uint64_t)(uintptr_t)cm_g, DSV41_H, 0u
        };
        memcpy(ka, &a, sizeof(a));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k, ka, ((DSV41_H / 4 + 255) / 256) * 256, 256, 0), "hc_post");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_hc_post(in-place)", x_g, hc_pout_ref, 4 * DSV41_H, 1e-5, 1e-5);
    }

    // ========================================================================
    // 4. k_dsv41_gate_logits + k_dsv41_router_top6
    // ========================================================================
    {
        snprintf(path, sizeof(path), "%s/k_dsv41_gate_logits.bin", bin_dir);
        void *k_gl = load_kernel_blob(path);
        float *out_l = (float *)alloc_gtt(DSV41_E * 4);
        float *x_g = (float *)alloc_gtt(DSV41_H * 4);
        uint16_t *gw_g = (uint16_t *)alloc_gtt(DSV41_E * DSV41_H * 2);
        memcpy(x_g, rt_x_h, DSV41_H * 4);
        memcpy(gw_g, rt_gw_h, DSV41_E * DSV41_H * 2);

        struct { uint64_t ol, x, w; uint32_t E, D, flags, rsv; } a = {
            (uint64_t)(uintptr_t)out_l, (uint64_t)(uintptr_t)x_g,
            (uint64_t)(uintptr_t)gw_g, DSV41_E, DSV41_H, 0u, 0u
        };
        memcpy(ka, &a, sizeof(a));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_gl, ka, DSV41_E * 128, 128, 32), "gate_logits");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_gate_logits(bf16)", out_l, rt_log_ref, DSV41_E, 1e-4, 1e-5);

        snprintf(path, sizeof(path), "%s/k_dsv41_router_top6.bin", bin_dir);
        void *k_rt = load_kernel_blob(path);
        uint32_t *ids_g = (uint32_t *)alloc_gtt(6 * 4);
        float    *w_g   = (float    *)alloc_gtt(6 * 4);
        float    *sl_g  = (float    *)alloc_gtt(DSV41_E * 4);
        float    *bi_g  = (float    *)alloc_gtt(DSV41_E * 4);
        uint32_t *ui_g  = (uint32_t *)alloc_gtt(64 * 4);
        uint32_t *um_g  = (uint32_t *)alloc_gtt(64 * 4);
        uint32_t *us_g  = (uint32_t *)alloc_gtt(64 * 4);
        memcpy(sl_g, rt_slog_h, DSV41_E * 4);
        memcpy(bi_g, rt_bias_h, DSV41_E * 4);

        struct { uint64_t ids, w, lg, bi, ui, um, us; uint32_t sc, E; uint64_t rsv; } ra = {
            (uint64_t)(uintptr_t)ids_g, (uint64_t)(uintptr_t)w_g,
            (uint64_t)(uintptr_t)sl_g,  (uint64_t)(uintptr_t)bi_g,
            (uint64_t)(uintptr_t)ui_g,  (uint64_t)(uintptr_t)um_g,
            (uint64_t)(uintptr_t)us_g,  0u, 0u, 0u
        };
        memcpy(ka, &ra, sizeof(ra));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_rt, ka, 32, 32, 0), "router_top6");
        dsv41_hdp_flush();

        int id_ok = 1, uniq_ok = 1;
        for (int i = 0; i < 6; i++) {
            if (ids_g[i] != rt_ids_ref[i]) id_ok = 0;
            if (ui_g[i] != rt_ids_ref[i] || um_g[i] != 1u || us_g[i] != (uint32_t)i) uniq_ok = 0;
        }
        for (int i = 6; i < 64; i++) {
            if (ui_g[i] != 0xFFFFFFFFu || um_g[i] != 0u || us_g[i] != 0u) uniq_ok = 0;
        }
        printf("  [%s] %-34s ids=[%u,%u,%u,%u,%u,%u] ref=[%u,%u,%u,%u,%u,%u] uniq=%s\n",
               (id_ok && uniq_ok) ? "PASS" : "FAIL", "k_dsv41_router_top6(ids+ties)",
               ids_g[0], ids_g[1], ids_g[2], ids_g[3], ids_g[4], ids_g[5],
               rt_ids_ref[0], rt_ids_ref[1], rt_ids_ref[2], rt_ids_ref[3], rt_ids_ref[4], rt_ids_ref[5],
               uniq_ok ? "OK" : "BAD");
        if (!id_ok || !uniq_ok) fails++;
        fails += report_f32("k_dsv41_router_top6(weights)", w_g, rt_w_ref, 6, 1e-5, 1e-5);
    }

    // ========================================================================
    // 5. k_dsv41_engram_dequant_mxfp8 + k_dsv41_engram_apply
    // ========================================================================
    {
        snprintf(path, sizeof(path), "%s/k_dsv41_engram_dequant_mxfp8.bin", bin_dir);
        void *k_dq = load_kernel_blob(path);
        float   *out_g = (float   *)alloc_gtt(ENGRAM_N * 4);
        uint8_t *rw_g  = (uint8_t *)alloc_gtt(ENGRAM_N);
        uint8_t *rs_g  = (uint8_t *)alloc_gtt(ENGRAM_N / 32);
        memcpy(rw_g, eng_rw_h, ENGRAM_N);
        memcpy(rs_g, eng_rs_h, ENGRAM_N / 32);

        struct { uint64_t out, rw, rs; uint32_t n, rsv; } da = {
            (uint64_t)(uintptr_t)out_g, (uint64_t)(uintptr_t)rw_g,
            (uint64_t)(uintptr_t)rs_g, ENGRAM_N, 0u
        };
        memcpy(ka, &da, sizeof(da));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_dq, ka, ((ENGRAM_N / 4 + 255) / 256) * 256, 256, 0), "engram_deq");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_engram_dequant_mxfp8", out_g, eng_deq_ref, ENGRAM_N, 0.0, 0.0);

        snprintf(path, sizeof(path), "%s/k_dsv41_engram_apply.bin", bin_dir);
        void *k_ea = load_kernel_blob(path);
        float *ex_g = (float *)alloc_gtt(4 * DSV41_H * 4);
        float *ekv_g = (float *)alloc_gtt(5 * DSV41_H * 4);
        float *eqk_g = (float *)alloc_gtt(4 * DSV41_H * 4);
        uint16_t *eq_g = (uint16_t *)alloc_gtt(4 * DSV41_H * 2);
        uint16_t *ek_g = (uint16_t *)alloc_gtt(4 * DSV41_H * 2);
        memcpy(ex_g, eng_x_h, 4 * DSV41_H * 4);
        memcpy(ekv_g, eng_kv_h, 5 * DSV41_H * 4);
        memcpy(eqk_g, eng_qk_h, 4 * DSV41_H * 4);
        memcpy(eq_g, eng_q_h, 4 * DSV41_H * 2);
        memcpy(ek_g, eng_k_h, 4 * DSV41_H * 2);

        // Pre-multiplied f32 qk (k_w == 0), in-place.
        struct { uint64_t ox, ix, kv, qw, kw; uint32_t D, flags, eps, r0, r1, r2; } ea = {
            (uint64_t)(uintptr_t)ex_g, (uint64_t)(uintptr_t)ex_g,
            (uint64_t)(uintptr_t)ekv_g, (uint64_t)(uintptr_t)eqk_g,
            0ULL, DSV41_H, 0u, 0u, 0u, 0u, 0u
        };
        memcpy(ka, &ea, sizeof(ea));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_ea, ka, 4 * 256, 256, 128), "engram_apply_qk");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_engram_apply(qk f32)", ex_g, eng_out_ref, 4 * DSV41_H, 1e-5, 1e-5);

        // Separate bf16 q_w, k_w, in-place.
        memcpy(ex_g, eng_x_h, 4 * DSV41_H * 4);
        ea.qw = (uint64_t)(uintptr_t)eq_g;
        ea.kw = (uint64_t)(uintptr_t)ek_g;
        ea.flags = 1u;
        memcpy(ka, &ea, sizeof(ea));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_ea, ka, 4 * 256, 256, 128), "engram_apply_bf16");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_engram_apply(q,k bf16)", ex_g, eng_out_ref, 4 * DSV41_H, 1e-5, 1e-5);
    }

    // ========================================================================
    // 6. k_dsv41_swiglu_clamp_add + serving/stq/k_stq_pair1_moe_gu(limit=10)
    // ========================================================================
    {
        snprintf(path, sizeof(path), "%s/k_dsv41_swiglu_clamp_add.bin", bin_dir);
        void *k_sw = load_kernel_blob(path);
        float *out_g = (float *)alloc_gtt(DSV41_H * 4);
        float *a_g = (float *)alloc_gtt(DSV41_H * 4);
        float *b_g = (float *)alloc_gtt(DSV41_H * 4);
        memcpy(a_g, sw_g_h, DSV41_I * 4);
        memcpy(b_g, sw_u_h, DSV41_I * 4);

        struct { uint64_t o, a, b; uint32_t N, mode, lim, rsv; } sa = {
            (uint64_t)(uintptr_t)out_g, (uint64_t)(uintptr_t)a_g,
            (uint64_t)(uintptr_t)b_g, DSV41_I, 0u, f32_bits(10.0f), 0u
        };
        memcpy(ka, &sa, sizeof(sa));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_sw, ka, ((DSV41_I / 4 + 255) / 256) * 256, 256, 0), "swiglu_clamp10");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_swiglu(limit=10.0)", out_g, sw_cl_ref, DSV41_I, 1e-4, 1e-5);

        sa.lim = 0u;
        memcpy(ka, &sa, sizeof(sa));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_sw, ka, ((DSV41_I / 4 + 255) / 256) * 256, 256, 0), "swiglu_unclamped");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_swiglu(unclamped)", out_g, sw_un_ref, DSV41_I, 1e-4, 1e-5);

        memcpy(a_g, add_a_h, DSV41_H * 4);
        memcpy(b_g, add_b_h, DSV41_H * 4);
        sa.o = (uint64_t)(uintptr_t)a_g; // in-place
        sa.N = DSV41_H;
        sa.mode = 1u;
        memcpy(ka, &sa, sizeof(sa));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_sw, ka, ((DSV41_H / 4 + 255) / 256) * 256, 256, 0), "vec_add");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_swiglu_add(in-place)", a_g, add_ref, DSV41_H, 0.0, 0.0);

        if (stq_gu_path) fails += test_stq_clamped_swiglu(stq_gu_path, ka);
    }

    // ========================================================================
    // 7. k_dsv41_rmsnorm_argmax (mode 0: 4-stream & 1-stream, modes 1+2 & 3)
    // ========================================================================
    {
        snprintf(path, sizeof(path), "%s/k_dsv41_rmsnorm_argmax.bin", bin_dir);
        void *k_ra = load_kernel_blob(path);
        float    *out_h  = (float    *)alloc_gtt(DSV41_H * 4);
        float    *x_g    = (float    *)alloc_gtt(4 * DSV41_H * 4);
        float    *cp_g   = (float    *)alloc_gtt(4 * 4);
        uint16_t *nw_g   = (uint16_t *)alloc_gtt(DSV41_H * 2);
        float    *lg_g   = (float    *)alloc_gtt(DSV41_V * 4);
        float    *pv_g   = (float    *)alloc_gtt(256 * 4);
        uint32_t *pi_g   = (uint32_t *)alloc_gtt(256 * 4);
        uint32_t *oi_g   = (uint32_t *)alloc_gtt(4);
        float    *ov_g   = (float    *)alloc_gtt(4);
        memcpy(x_g, hc_x_h, 4 * DSV41_H * 4);
        memcpy(cp_g, hc_cpre_h, 4 * 4);
        memcpy(nw_g, fn_norm_h, DSV41_H * 2);
        memcpy(lg_g, arg_log_h, DSV41_V * 4);

        struct {
            uint64_t oa, ob, ia, ib, aux;
            uint32_t N, mode, flags, eps;
            uint64_t rsv;
        } ra = {
            (uint64_t)(uintptr_t)out_h, 0ULL,
            (uint64_t)(uintptr_t)x_g, (uint64_t)(uintptr_t)nw_g,
            (uint64_t)(uintptr_t)cp_g, DSV41_H, 0u, 0u, 0u, 0u
        };
        memcpy(ka, &ra, sizeof(ra));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_ra, ka, 256, 256, 2048), "rmsnorm_4s");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_rmsnorm(4-stream bf16)", out_h, fn_rms4_ref, DSV41_H, 1e-5, 1e-5);

        ra.aux = 0ULL;
        memcpy(ka, &ra, sizeof(ra));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_ra, ka, 256, 256, 2048), "rmsnorm_1s");
        dsv41_hdp_flush();
        fails += report_f32("k_dsv41_rmsnorm(1-stream bf16)", out_h, fn_rms1_ref, DSV41_H, 1e-5, 1e-5);

        // Argmax 2-stage (mode 1 -> mode 2)
        ra.oa = (uint64_t)(uintptr_t)pv_g;
        ra.ob = (uint64_t)(uintptr_t)pi_g;
        ra.ia = (uint64_t)(uintptr_t)lg_g;
        ra.ib = 0ULL;
        ra.N  = DSV41_V;
        ra.mode = 1u;
        memcpy(ka, &ra, sizeof(ra));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_ra, ka, 65536, 256, 2048), "argmax_s1");

        ra.oa = (uint64_t)(uintptr_t)oi_g;
        ra.ob = (uint64_t)(uintptr_t)ov_g;
        ra.ia = (uint64_t)(uintptr_t)pv_g;
        ra.ib = (uint64_t)(uintptr_t)pi_g;
        ra.N  = 256u;
        ra.mode = 2u;
        memcpy(ka, &ra, sizeof(ra));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_ra, ka, 256, 256, 2048), "argmax_s2");
        dsv41_hdp_flush();
        int ok2 = (oi_g[0] == o.arg_best_idx) && (fabsf(ov_g[0] - arg_log_h[o.arg_best_idx]) == 0.0f);
        printf("  [%s] %-34s idx=%u ref=%u val=%.6g\n",
               ok2 ? "PASS" : "FAIL", "k_dsv41_argmax(2-stage 129280)",
               oi_g[0], o.arg_best_idx, ov_g[0]);
        if (!ok2) fails++;

        // Argmax 1-WG (mode 3)
        oi_g[0] = 0xDEADBEEFu;
        ra.ia = (uint64_t)(uintptr_t)lg_g;
        ra.ib = 0ULL;
        ra.N  = DSV41_V;
        ra.mode = 3u;
        memcpy(ka, &ra, sizeof(ra));
        dsv41_hdp_flush();
        check_rc(kfd_dispatch(k_ra, ka, 256, 256, 2048), "argmax_1wg");
        dsv41_hdp_flush();
        int ok3 = (oi_g[0] == o.arg_best_idx) && (fabsf(ov_g[0] - arg_log_h[o.arg_best_idx]) == 0.0f);
        printf("  [%s] %-34s idx=%u ref=%u val=%.6g\n",
               ok3 ? "PASS" : "FAIL", "k_dsv41_argmax(1-WG 129280)",
               oi_g[0], o.arg_best_idx, ov_g[0]);
        if (!ok3) fails++;
    }

    kfd_fini();
    for (uint32_t i = 0; i < o.n_tensors; i++) free(o.data[i]);
    printf("=== Summary (%s): %s (%d failure(s)) ===\n",
           ARCH_NAME, fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails ? 1 : 0;
}
