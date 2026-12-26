// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// arch/gfx1201/engines/deepseek_v41/kernels_dspark/test_dsv41_dspark_kernels.c
// Live Hardware KFD Parity Harness for DeepSeek-V4.1 DSpark MTP Kernels
// (k_dsv41_dspark_glue, k_dsv41_dspark_attn, k_dsv41_dspark_markov)
// on BOTH RDNA4 (gfx1201) and RDNA3.5 (gfx1151). Zero ROCm, zero HIP.
// ============================================================================

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int64_t kfd_init(void);
extern void *kfd_alloc(uint64_t size, uint64_t flags);
extern int64_t kfd_enqueue(void *kernel_desc_va, void *kernarg_va,
                           uint32_t grid_x, uint32_t block_x, uint32_t lds_bytes,
                           uint32_t barrier);
extern int64_t kfd_sync(void);
extern void kfd_fini(void);

#ifdef DSV41_ARCH_GFX1201
extern void kfd_hdp_flush(void);
static inline void ds_hdp_flush(void) { kfd_hdp_flush(); }
#else
static inline void ds_hdp_flush(void) {}
#endif

#define KFD_ALLOC_GTT_COHERENT 0xA6000002ULL
#define KFD_ALLOC_GTT_EXEC     0xE6000002ULL

#define HIDDEN      5120u
#define HEAD_DIM    512u
#define N_HEADS     64u
#define MARKOV_RANK 256u
#define VOCAB       129280u
#define DSPARK_E    128u
#define DSPARK_TOPK 3u
#define B_BLK       5u
#define RING_CAP    512u
#define RMS_EPS_U32 0x1E3CE508u
#define ATTN_SC_U32 0x3D3504F3u
#define RSCALE_U32  0x3FC00000u

static void *load_kbin(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: open %s: %s\n", path, strerror(errno)); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t asz = ((size_t)sz + 4095u) & ~4095u;
    void *va = kfd_alloc(asz, KFD_ALLOC_GTT_EXEC);
    if (!va) { fprintf(stderr, "FAIL: kfd_alloc exec %s\n", path); exit(2); }
    memset(va, 0, asz);
    if (fread(va, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "FAIL: read %s\n", path); exit(2); }
    fclose(f);
    return va;
}

static void read_bin(const char *dir, const char *name, void *dst, size_t n) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "FAIL: open %s\n", p); exit(3); }
    if (fread(dst, 1, n, f) != n) { fprintf(stderr, "FAIL: read %s (%zuB)\n", p, n); exit(3); }
    fclose(f);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int check_f32(const char *label, const float *got, const float *ref, size_t n, float tol) {
    float max_err = 0.0f;
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        float e = fabsf(got[i] - ref[i]);
        if (isnan(e) || e > max_err) max_err = e;
        if (isnan(e) || e > tol) bad++;
    }
    printf("[%s] %-26s max_abs=%.6g (tol=%.1e, bad=%zu/%zu)\n",
           bad == 0 ? "PASS" : "FAIL", label, (double)max_err, (double)tol, bad, n);
    return bad == 0 ? 0 : 1;
}

static void put_u64(uint8_t *k, size_t off, uint64_t v) { memcpy(k + off, &v, 8); }
static void put_u32(uint8_t *k, size_t off, uint32_t v) { memcpy(k + off, &v, 4); }

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <kbin_dir> <golden_dir>\n", argv[0]);
        return 1;
    }
    const char *kdir = argv[1];
    const char *gdir = argv[2];

    if (kfd_init() < 0) { fprintf(stderr, "FAIL: kfd_init\n"); return 2; }

    char p_glue[512], p_attn[512], p_mk[512];
    snprintf(p_glue, sizeof(p_glue), "%s/k_dsv41_dspark_glue.bin", kdir);
    snprintf(p_attn, sizeof(p_attn), "%s/k_dsv41_dspark_attn.bin", kdir);
    snprintf(p_mk,   sizeof(p_mk),   "%s/k_dsv41_dspark_markov.bin", kdir);
    void *k_glue = load_kbin(p_glue);
    void *k_attn = load_kbin(p_attn);
    void *k_mk   = load_kbin(p_mk);

    // 192 MiB coherent GTT arena for all buffers + kernargs
    size_t cap = 192u * 1024u * 1024u;
    uint8_t *arena = (uint8_t *)kfd_alloc(cap, KFD_ALLOC_GTT_COHERENT);
    if (!arena) { fprintf(stderr, "FAIL: kfd_alloc arena\n"); return 2; }
    memset(arena, 0, cap);
    size_t off = 0;
#define ALLOC(sz) ({ size_t _a = ((sz) + 255u) & ~255u; void *_p = arena + off; off += _a; _p; })

    uint8_t *ka_pool = (uint8_t *)ALLOC(64 * 256);
    size_t ka_idx = 0;
#define KARG() ({ uint8_t *_k = ka_pool + (ka_idx++ * 256); memset(_k, 0, 256); _k; })

    int fails = 0;
    float *freqs = (float *)ALLOC(32 * 4);
    read_bin(gdir, "freqs_plain.bin", freqs, 32 * 4);

    // --- Test 1: Glue Mode 0 (target capture) ---
    {
        float *xhc = (float *)ALLOC(B_BLK * 4 * HIDDEN * 4);
        float *dst = (float *)ALLOC(B_BLK * 3 * HIDDEN * 4);
        float *ref = (float *)malloc(B_BLK * 3 * HIDDEN * 4);
        read_bin(gdir, "g0_xhc.bin", xhc, B_BLK * 4 * HIDDEN * 4);
        read_bin(gdir, "g0_ref.bin", ref, B_BLK * 3 * HIDDEN * 4);
        ds_hdp_flush();
        for (uint32_t slot = 0; slot < 3; slot++) {
            uint8_t *ka = KARG();
            put_u64(ka, 0x00, (uint64_t)(uintptr_t)dst);
            put_u64(ka, 0x08, (uint64_t)(uintptr_t)xhc);
            put_u32(ka, 0x40, B_BLK);
            put_u32(ka, 0x44, HIDDEN);
            put_u32(ka, 0x48, slot);
            put_u32(ka, 0x50, 0);
            kfd_enqueue(k_glue, ka, B_BLK * 5 * 256, 256, 256, 1);
        }
        kfd_sync();
        fails += check_f32("glue_mode0_target_mean", dst, ref, B_BLK * 3 * HIDDEN, 1e-5f);
        free(ref);
    }

    // --- Test 2: Glue Mode 1 (single-stream F32 + 4-stream collapse BF16 + hout) ---
    {
        float *in1 = (float *)ALLOC(B_BLK * HIDDEN * 4);
        float *w1  = (float *)ALLOC(HIDDEN * 4);
        float *out1 = (float *)ALLOC(B_BLK * HIDDEN * 4);
        float *ref1 = (float *)malloc(B_BLK * HIDDEN * 4);
        read_bin(gdir, "g1a_in.bin", in1, B_BLK * HIDDEN * 4);
        read_bin(gdir, "g1a_w.bin", w1, HIDDEN * 4);
        read_bin(gdir, "g1a_ref.bin", ref1, B_BLK * HIDDEN * 4);
        uint8_t *ka = KARG();
        put_u64(ka, 0x00, (uint64_t)(uintptr_t)out1);
        put_u64(ka, 0x10, (uint64_t)(uintptr_t)in1);
        put_u64(ka, 0x18, (uint64_t)(uintptr_t)w1);
        put_u32(ka, 0x40, B_BLK);
        put_u32(ka, 0x44, HIDDEN);
        put_u32(ka, 0x50, 1);
        put_u32(ka, 0x54, 1);
        put_u32(ka, 0x58, RMS_EPS_U32);
        kfd_enqueue(k_glue, ka, B_BLK * 256, 256, 256, 1);

        float *xhc = (float *)ALLOC(B_BLK * 4 * HIDDEN * 4);
        float *cpre = (float *)ALLOC(B_BLK * 4 * 4);
        uint16_t *wb = (uint16_t *)ALLOC(HIDDEN * 2);
        float *onorm = (float *)ALLOC(B_BLK * HIDDEN * 4);
        float *ohout = (float *)ALLOC(B_BLK * HIDDEN * 4);
        float *rn = (float *)malloc(B_BLK * HIDDEN * 4);
        float *rh = (float *)malloc(B_BLK * HIDDEN * 4);
        read_bin(gdir, "g0_xhc.bin", xhc, B_BLK * 4 * HIDDEN * 4);
        read_bin(gdir, "g1b_cpre.bin", cpre, B_BLK * 4 * 4);
        read_bin(gdir, "g1b_w.bin", wb, HIDDEN * 2);
        read_bin(gdir, "g1b_ref_norm.bin", rn, B_BLK * HIDDEN * 4);
        read_bin(gdir, "g1b_ref_hout.bin", rh, B_BLK * HIDDEN * 4);
        ds_hdp_flush();
        ka = KARG();
        put_u64(ka, 0x00, (uint64_t)(uintptr_t)onorm);
        put_u64(ka, 0x08, (uint64_t)(uintptr_t)ohout);
        put_u64(ka, 0x10, (uint64_t)(uintptr_t)xhc);
        put_u64(ka, 0x18, (uint64_t)(uintptr_t)wb);
        put_u64(ka, 0x20, (uint64_t)(uintptr_t)cpre);
        put_u32(ka, 0x40, B_BLK);
        put_u32(ka, 0x44, HIDDEN);
        put_u32(ka, 0x50, 1);
        put_u32(ka, 0x54, 0);
        put_u32(ka, 0x58, RMS_EPS_U32);
        kfd_enqueue(k_glue, ka, B_BLK * 256, 256, 256, 1);
        kfd_sync();
        fails += check_f32("glue_mode1a_rms_f32", out1, ref1, B_BLK * HIDDEN, 1e-4f);
        fails += check_f32("glue_mode1b_collapse_hout", ohout, rh, B_BLK * HIDDEN, 1e-5f);
        fails += check_f32("glue_mode1b_collapse_norm", onorm, rn, B_BLK * HIDDEN, 1e-4f);
        free(ref1); free(rn); free(rh);
    }

    // --- Test 3: Glue Mode 2 (KV norm + plain RoPE + BF16 flat & ring wrap) ---
    {
        float *kvin = (float *)ALLOC(B_BLK * HEAD_DIM * 4);
        float *kvw  = (float *)ALLOC(HEAD_DIM * 4);
        uint16_t *oflat = (uint16_t *)ALLOC(B_BLK * HEAD_DIM * 2);
        uint16_t *oring = (uint16_t *)ALLOC(RING_CAP * HEAD_DIM * 2);
        memset(oring, 0, RING_CAP * HEAD_DIM * 2);
        read_bin(gdir, "g2_kvin.bin", kvin, B_BLK * HEAD_DIM * 4);
        read_bin(gdir, "g2_kvw.bin", kvw, HEAD_DIM * 4);
        ds_hdp_flush();

        uint8_t *ka = KARG();
        put_u64(ka, 0x00, (uint64_t)(uintptr_t)oflat);
        put_u64(ka, 0x08, (uint64_t)(uintptr_t)kvin);
        put_u64(ka, 0x10, (uint64_t)(uintptr_t)kvw);
        put_u64(ka, 0x18, (uint64_t)(uintptr_t)freqs);
        put_u32(ka, 0x40, B_BLK);
        put_u32(ka, 0x44, HEAD_DIM);
        put_u32(ka, 0x48, 510);
        put_u32(ka, 0x4C, 0);
        put_u32(ka, 0x50, 2);
        put_u32(ka, 0x58, RMS_EPS_U32);
        kfd_enqueue(k_glue, ka, B_BLK * 256, 256, 256, 1);

        ka = KARG();
        put_u64(ka, 0x00, (uint64_t)(uintptr_t)oring);
        put_u64(ka, 0x08, (uint64_t)(uintptr_t)kvin);
        put_u64(ka, 0x10, (uint64_t)(uintptr_t)kvw);
        put_u64(ka, 0x18, (uint64_t)(uintptr_t)freqs);
        put_u32(ka, 0x40, B_BLK);
        put_u32(ka, 0x44, HEAD_DIM);
        put_u32(ka, 0x48, 510);
        put_u32(ka, 0x4C, RING_CAP);
        put_u32(ka, 0x50, 2);
        put_u32(ka, 0x58, RMS_EPS_U32);
        kfd_enqueue(k_glue, ka, B_BLK * 256, 256, 256, 1);
        kfd_sync();

        float *gflat = (float *)malloc(B_BLK * HEAD_DIM * 4);
        float *gring = (float *)malloc(RING_CAP * HEAD_DIM * 4);
        float *rflat = (float *)malloc(B_BLK * HEAD_DIM * 4);
        float *rring = (float *)malloc(RING_CAP * HEAD_DIM * 4);
        read_bin(gdir, "g2_ref_flat.bin", rflat, B_BLK * HEAD_DIM * 4);
        read_bin(gdir, "g2_ref_ring.bin", rring, RING_CAP * HEAD_DIM * 4);
        for (size_t i = 0; i < B_BLK * HEAD_DIM; i++) gflat[i] = bf16_to_f32(oflat[i]);
        for (size_t i = 0; i < RING_CAP * HEAD_DIM; i++) gring[i] = bf16_to_f32(oring[i]);
        fails += check_f32("glue_mode2_kv_flat", gflat, rflat, B_BLK * HEAD_DIM, 2e-2f);
        fails += check_f32("glue_mode2_kv_ring_wrap", gring, rring, RING_CAP * HEAD_DIM, 2e-2f);
        free(gflat); free(gring); free(rflat); free(rring);
    }

    // --- Test 4: Glue Mode 3 (DSpark Router Top-3, E=128) + Mode 4 (Copy) ---
    {
        float *lg = (float *)ALLOC(B_BLK * DSPARK_E * 4);
        float *bi = (float *)ALLOC(DSPARK_E * 4);
        uint32_t *oids = (uint32_t *)ALLOC(B_BLK * DSPARK_TOPK * 4);
        float *ow = (float *)ALLOC(B_BLK * DSPARK_TOPK * 4);
        float *cp_dst = (float *)ALLOC(HEAD_DIM * 4);
        uint32_t *rids = (uint32_t *)malloc(B_BLK * DSPARK_TOPK * 4);
        float *rw = (float *)malloc(B_BLK * DSPARK_TOPK * 4);
        read_bin(gdir, "g3_logits.bin", lg, B_BLK * DSPARK_E * 4);
        read_bin(gdir, "g3_bias.bin", bi, DSPARK_E * 4);
        read_bin(gdir, "g3_ref_ids.bin", rids, B_BLK * DSPARK_TOPK * 4);
        read_bin(gdir, "g3_ref_w.bin", rw, B_BLK * DSPARK_TOPK * 4);
        ds_hdp_flush();

        uint8_t *ka = KARG();
        put_u64(ka, 0x00, (uint64_t)(uintptr_t)oids);
        put_u64(ka, 0x08, (uint64_t)(uintptr_t)ow);
        put_u64(ka, 0x10, (uint64_t)(uintptr_t)lg);
        put_u64(ka, 0x18, (uint64_t)(uintptr_t)bi);
        put_u32(ka, 0x40, B_BLK);
        put_u32(ka, 0x44, DSPARK_E);
        put_u32(ka, 0x50, 3);
        put_u32(ka, 0x58, RSCALE_U32);
        kfd_enqueue(k_glue, ka, 256, 256, 256, 1);

        ka = KARG();
        put_u64(ka, 0x00, (uint64_t)(uintptr_t)cp_dst);
        put_u64(ka, 0x08, (uint64_t)(uintptr_t)lg);
        put_u32(ka, 0x44, HEAD_DIM);
        put_u32(ka, 0x50, 4);
        kfd_enqueue(k_glue, ka, 256, 256, 256, 1);
        kfd_sync();

        int id_bad = memcmp(oids, rids, B_BLK * DSPARK_TOPK * 4) != 0;
        printf("[%s] %-26s exact_ids=%s\n", id_bad ? "FAIL" : "PASS",
               "glue_mode3_router_ids", id_bad ? "MISMATCH" : "EXACT");
        fails += id_bad;
        fails += check_f32("glue_mode3_router_w", ow, rw, B_BLK * DSPARK_TOPK, 1e-5f);
        fails += check_f32("glue_mode4_copy512", cp_dst, lg, HEAD_DIM, 0.0f);
        free(rids); free(rw);
    }

    // --- Test 5: k_dsv41_dspark_attn (flat + grouped) ---
    {
        float *Q = (float *)ALLOC(B_BLK * N_HEADS * HEAD_DIM * 4);
        uint16_t *wring = (uint16_t *)ALLOC(RING_CAP * HEAD_DIM * 2);
        uint16_t *bkv   = (uint16_t *)ALLOC(B_BLK * HEAD_DIM * 2);
        float *sinks = (float *)ALLOC(N_HEADS * 4);
        float *oflat = (float *)ALLOC(B_BLK * N_HEADS * HEAD_DIM * 4);
        float *ogrp  = (float *)ALLOC(B_BLK * N_HEADS * HEAD_DIM * 4);
        float *rflat = (float *)malloc(B_BLK * N_HEADS * HEAD_DIM * 4);
        float *rgrp  = (float *)malloc(B_BLK * N_HEADS * HEAD_DIM * 4);
        read_bin(gdir, "attn_q.bin", Q, B_BLK * N_HEADS * HEAD_DIM * 4);
        read_bin(gdir, "attn_win_ring.bin", wring, RING_CAP * HEAD_DIM * 2);
        read_bin(gdir, "attn_blk_kv.bin", bkv, B_BLK * HEAD_DIM * 2);
        read_bin(gdir, "attn_sinks.bin", sinks, N_HEADS * 4);
        read_bin(gdir, "attn_ref_flat.bin", rflat, B_BLK * N_HEADS * HEAD_DIM * 4);
        read_bin(gdir, "attn_ref_grp.bin", rgrp, B_BLK * N_HEADS * HEAD_DIM * 4);
        ds_hdp_flush();

        for (uint32_t grp = 0; grp < 2; grp++) {
            uint8_t *ka = KARG();
            put_u64(ka, 0x00, (uint64_t)(uintptr_t)(grp ? ogrp : oflat));
            put_u64(ka, 0x08, (uint64_t)(uintptr_t)Q);
            put_u64(ka, 0x10, (uint64_t)(uintptr_t)wring);
            put_u64(ka, 0x18, (uint64_t)(uintptr_t)bkv);
            put_u64(ka, 0x20, (uint64_t)(uintptr_t)sinks);
            put_u64(ka, 0x28, (uint64_t)(uintptr_t)freqs);
            put_u32(ka, 0x30, 140);
            put_u32(ka, 0x34, B_BLK);
            put_u32(ka, 0x38, 128);
            put_u32(ka, 0x3C, RING_CAP);
            put_u32(ka, 0x40, 20);
            put_u32(ka, 0x44, grp);
            put_u32(ka, 0x48, ATTN_SC_U32);
            kfd_enqueue(k_attn, ka, B_BLK * N_HEADS * 128, 128, 8256, 1);
        }
        kfd_sync();
        fails += check_f32("dspark_attn_flat", oflat, rflat, B_BLK * N_HEADS * HEAD_DIM, 1e-4f);
        fails += check_f32("dspark_attn_grouped", ogrp, rgrp, B_BLK * N_HEADS * HEAD_DIM, 1e-4f);
        free(rflat); free(rgrp);
    }

    // --- Test 6: k_dsv41_dspark_markov (5-step GPU-chained Markov + conf + argmax) ---
    {
        float *logits = (float *)ALLOC((size_t)B_BLK * VOCAB * 4);
        uint16_t *memb = (uint16_t *)ALLOC((size_t)VOCAB * MARKOV_RANK * 2);
        uint16_t *mhd  = (uint16_t *)ALLOC((size_t)VOCAB * MARKOV_RANK * 2);
        float *hout = (float *)ALLOC(B_BLK * HIDDEN * 4);
        float *cw   = (float *)ALLOC((HIDDEN + MARKOV_RANK) * 4);
        uint32_t *prev = (uint32_t *)ALLOC(64);
        float *pval = (float *)ALLOC(1024 * 4);
        uint32_t *pidx = (uint32_t *)ALLOC(1024 * 4);
        uint32_t *picks = (uint32_t *)ALLOC(64);
        float *conf = (float *)ALLOC(64);
        uint32_t *rpicks = (uint32_t *)malloc(B_BLK * 4);
        float *rconf = (float *)malloc(B_BLK * 4);

        read_bin(gdir, "mk_logits.bin", logits, (size_t)B_BLK * VOCAB * 4);
        read_bin(gdir, "mk_embed.bin", memb, (size_t)VOCAB * MARKOV_RANK * 2);
        read_bin(gdir, "mk_head.bin", mhd, (size_t)VOCAB * MARKOV_RANK * 2);
        read_bin(gdir, "mk_hout.bin", hout, B_BLK * HIDDEN * 4);
        read_bin(gdir, "mk_cw.bin", cw, (HIDDEN + MARKOV_RANK) * 4);
        read_bin(gdir, "mk_ref_picks.bin", rpicks, B_BLK * 4);
        read_bin(gdir, "mk_ref_conf.bin", rconf, B_BLK * 4);
        prev[0] = 42;
        ds_hdp_flush();

        uint32_t n_wg = (VOCAB + 255u) / 256u;
        for (uint32_t k = 0; k < B_BLK; k++) {
            uint8_t *ka = KARG();
            put_u64(ka, 0x00, (uint64_t)(uintptr_t)logits);
            put_u64(ka, 0x08, (uint64_t)(uintptr_t)mhd);
            put_u64(ka, 0x10, (uint64_t)(uintptr_t)memb);
            put_u64(ka, 0x18, (uint64_t)(uintptr_t)prev);
            put_u64(ka, 0x20, (uint64_t)(uintptr_t)hout);
            put_u64(ka, 0x28, (uint64_t)(uintptr_t)cw);
            put_u64(ka, 0x30, (uint64_t)(uintptr_t)pval);
            put_u64(ka, 0x38, (uint64_t)(uintptr_t)pidx);
            put_u64(ka, 0x40, (uint64_t)(uintptr_t)picks);
            put_u64(ka, 0x48, (uint64_t)(uintptr_t)conf);
            put_u32(ka, 0x50, VOCAB);
            put_u32(ka, 0x54, HIDDEN);
            put_u32(ka, 0x58, k);
            put_u32(ka, 0x5C, 0);
            kfd_enqueue(k_mk, ka, n_wg * 256, 256, 256, 1);

            ka = KARG();
            put_u64(ka, 0x18, (uint64_t)(uintptr_t)prev);
            put_u64(ka, 0x30, (uint64_t)(uintptr_t)pval);
            put_u64(ka, 0x38, (uint64_t)(uintptr_t)pidx);
            put_u64(ka, 0x40, (uint64_t)(uintptr_t)picks);
            put_u32(ka, 0x50, n_wg);
            put_u32(ka, 0x58, k);
            put_u32(ka, 0x5C, 1);
            kfd_enqueue(k_mk, ka, 256, 256, 256, 1);
        }
        kfd_sync();

        int pbad = memcmp(picks, rpicks, B_BLK * 4) != 0;
        printf("[%s] %-26s picks=[%u,%u,%u,%u,%u] ref=[%u,%u,%u,%u,%u]\n",
               pbad ? "FAIL" : "PASS", "dspark_markov_5step_picks",
               picks[0], picks[1], picks[2], picks[3], picks[4],
               rpicks[0], rpicks[1], rpicks[2], rpicks[3], rpicks[4]);
        fails += pbad;
        fails += check_f32("dspark_markov_5step_conf", conf, rconf, B_BLK, 1e-3f);
        free(rpicks); free(rconf);
    }

    kfd_fini();
    printf("\nDSPARK KERNEL PARITY: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
