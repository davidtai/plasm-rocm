// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// arch/gfx1201/engines/deepseek_v41/kernels_attn/test_dsv41_attn_kernels.c
// Live Hardware KFD Verification Harness for DeepSeek-V4.1-Flash Attention &
// Sparse Indexer Kernels on RDNA4 (gfx1201) and RDNA3.5 (gfx1151).
//
// Links directly against Plasm's zero-libc kfd.o. Zero ROCm, zero HIP.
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
#define KFD_ALLOC_BENCH_DATA 0xB0000001ULL
#else
static inline void dsv41_hdp_flush(void) {}
#define KFD_ALLOC_BENCH_DATA 0xB0000001ULL
#endif

#define KFD_ALLOC_GTT_COHERENT 0xA6000002ULL
#define KFD_ALLOC_GTT_EXEC     0xE6000002ULL

#define N_HEADS      64u
#define HEAD_DIM     512u
#define Q_LORA       1280u
#define O_GROUPS     8u
#define O_LORA       1024u
#define GROUP_IN     4096u
#define WINDOW       128u
#define IDX_HEADS    32u
#define IDX_HEAD_DIM 128u
#define IDX_TOPK     512u
#define CAND_BLOCKS  2048u
#define CAND_BS      8u
#define RMS_EPS_U32  0x1E3CE508u
#define ATTN_SC_U32  0x3D3504F3u
#define IDX_WSC_U32  0x3C800000u

typedef struct {
    void *k_qk;
    void *k_idx;
    void *k_attn;
    void *k_olora;
    uint8_t *kernarg;
    uint8_t *gtt;
    size_t gtt_cap;
    size_t gtt_off;
} GpuCtx;

static void *load_kernel_bin(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: open %s: %s\n", path, strerror(errno)); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 260) { fprintf(stderr, "FAIL: %s too small (%ld)\n", path, sz); exit(2); }
    size_t alloc_sz = ((size_t)sz + 4096u + 4095u) & ~4095u;
    void *va = kfd_alloc(alloc_sz, KFD_ALLOC_GTT_EXEC);
    if (!va) { fprintf(stderr, "FAIL: kfd_alloc exec for %s\n", path); exit(2); }
    memset(va, 0, alloc_sz);
    if (fread(va, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "FAIL: read %s\n", path); exit(2);
    }
    fclose(f);
    return va;
}

static void check_dispatch(int64_t rc, const char *label) {
    if (rc != 0) {
        fprintf(stderr, "FAIL: kfd_dispatch(%s) rc=%lld\n", label, (long long)rc);
        exit(3);
    }
}

static void *arena_alloc(GpuCtx *ctx, size_t bytes) {
    size_t aligned = (bytes + 255u) & ~255u;
    if (ctx->gtt_off + aligned > ctx->gtt_cap) {
        fprintf(stderr, "FAIL: GTT arena exhausted (need %zu, cap %zu)\n",
                ctx->gtt_off + aligned, ctx->gtt_cap);
        exit(4);
    }
    void *p = ctx->gtt + ctx->gtt_off;
    ctx->gtt_off += aligned;
    return p;
}

static void read_bin(const char *dir, const char *name, void *dst, size_t bytes) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "FAIL: open %s\n", p); exit(5); }
    if (fread(dst, 1, bytes, f) != bytes) { fprintf(stderr, "FAIL: read %s (%zuB)\n", p, bytes); exit(5); }
    fclose(f);
}

static void write_bin(const char *dir, const char *name, const void *src, size_t bytes) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "wb");
    if (!f) { fprintf(stderr, "FAIL: create %s\n", p); exit(5); }
    if (fwrite(src, 1, bytes, f) != bytes) { fprintf(stderr, "FAIL: write %s\n", p); exit(5); }
    fclose(f);
}

static void run_t1_qlora(GpuCtx *ctx, const char *dir) {
    ctx->gtt_off = 0;
    float *qr_in  = (float *)arena_alloc(ctx, 4u * Q_LORA * 4u);
    float *q_norm = (float *)arena_alloc(ctx, Q_LORA * 4u);
    float *qr_out = (float *)arena_alloc(ctx, 4u * Q_LORA * 4u);
    read_bin(dir, "t1_qr_in.bin", qr_in, 4u * Q_LORA * 4u);
    read_bin(dir, "t1_q_norm.bin", q_norm, Q_LORA * 4u);

    uint32_t *ka = (uint32_t *)ctx->kernarg;
    memset(ka, 0, 128);
    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)qr_out;
    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)qr_in;
    *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)q_norm;
    ka[27] = 4u;          // n_tok
    ka[30] = 2u;          // mode = 2 (q_lora RMSNorm)
    ka[31] = RMS_EPS_U32; // eps = 1e-20f
    check_dispatch(kfd_dispatch(ctx->k_qk, ka, 4u * 256u, 256u, 64u), "t1_qlora");
    write_bin(dir, "t1_qr_gpu.bin", qr_out, 4u * Q_LORA * 4u);
}

static void run_t2_l0(GpuCtx *ctx, const char *dir, const char *tag, uint32_t pos, float *freqs_plain) {
    ctx->gtt_off = 0;
    float *q_in     = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);
    float *q_out    = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);
    float *kv_in    = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *kv_norm  = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *sinks    = (float *)arena_alloc(ctx, N_HEADS * 4u);
    uint16_t *ring  = (uint16_t *)arena_alloc(ctx, WINDOW * HEAD_DIM * 2u);
    float *attn_out = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);

    char fn[128];
    snprintf(fn, sizeof(fn), "%s_q_in.bin", tag);      read_bin(dir, fn, q_in, N_HEADS * HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_kv_in.bin", tag);     read_bin(dir, fn, kv_in, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_kv_norm.bin", tag);   read_bin(dir, fn, kv_norm, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_sinks.bin", tag);     read_bin(dir, fn, sinks, N_HEADS * 4u);
    snprintf(fn, sizeof(fn), "%s_ring_init.bin", tag); read_bin(dir, fn, ring, WINDOW * HEAD_DIM * 2u);

    uint32_t *ka = (uint32_t *)ctx->kernarg;
    memset(ka, 0, 128);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)q_out;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)q_in;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)kv_in;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)kv_norm;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)ring;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)freqs_plain;
    ka[26] = pos;
    ka[27] = 1u;
    ka[28] = WINDOW;
    ka[29] = 0u; // ratio=0
    ka[30] = 0u; // mode=0
    ka[31] = RMS_EPS_U32;
    check_dispatch(kfd_dispatch(ctx->k_qk, ka, 65u * 256u, 256u, 64u), tag);

    memset(ka, 0, 96);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)attn_out;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)q_out;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)ring;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)sinks;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)freqs_plain;
    ka[14] = pos;
    ka[15] = 1u;
    ka[16] = WINDOW;
    ka[17] = WINDOW;
    ka[18] = 0u; // n_comp
    ka[19] = 0u; // topk_k
    ka[20] = 0u; // ratio
    ka[21] = 0u; // floor
    ka[22] = 0u; // out_grouped
    ka[23] = ATTN_SC_U32;
    check_dispatch(kfd_dispatch(ctx->k_attn, ka, N_HEADS * 128u, 128u, 8256u), tag);

    snprintf(fn, sizeof(fn), "%s_q_gpu.bin", tag);    write_bin(dir, fn, q_out, N_HEADS * HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_ring_gpu.bin", tag); write_bin(dir, fn, ring, WINDOW * HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_attn_gpu.bin", tag); write_bin(dir, fn, attn_out, N_HEADS * HEAD_DIM * 4u);
}

static void run_t3_l2(GpuCtx *ctx, const char *dir, const char *tag, uint32_t pos, float *freqs_yarn) {
    ctx->gtt_off = 0;
    uint32_t seen = (pos + 1u) / 2u;
    uint32_t is_odd = pos & 1u;

    float *q_in       = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);
    float *q_out      = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);
    float *kv_in      = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *kv_norm    = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *ckv_in     = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *cgate_in   = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *cnorm      = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *pend_kv    = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *pend_gate  = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *latent_out = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *iq_in      = (float *)arena_alloc(ctx, IDX_HEADS * IDX_HEAD_DIM * 4u);
    float *iq_out     = (float *)arena_alloc(ctx, IDX_HEADS * IDX_HEAD_DIM * 4u);
    float *ik_in      = (float *)arena_alloc(ctx, IDX_HEAD_DIM * 4u);
    float *ik_norm    = (float *)arena_alloc(ctx, IDX_HEAD_DIM * 4u);
    float *idx_w      = (float *)arena_alloc(ctx, IDX_HEADS * 4u);
    float *sinks      = (float *)arena_alloc(ctx, N_HEADS * 4u);
    uint16_t *ring    = (uint16_t *)arena_alloc(ctx, WINDOW * HEAD_DIM * 2u);
    uint16_t *comp    = (uint16_t *)arena_alloc(ctx, seen * HEAD_DIM * 2u);
    uint16_t *idx_k   = (uint16_t *)arena_alloc(ctx, seen * IDX_HEAD_DIM * 2u);
    float *scores     = (float *)arena_alloc(ctx, seen * 4u);
    int32_t *topk     = (int32_t *)arena_alloc(ctx, IDX_TOPK * 4u);
    float *attn_out   = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);

    char fn[128];
    snprintf(fn, sizeof(fn), "%s_q_in.bin", tag);         read_bin(dir, fn, q_in, N_HEADS * HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_kv_in.bin", tag);        read_bin(dir, fn, kv_in, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_kv_norm.bin", tag);      read_bin(dir, fn, kv_norm, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_comp_kv_in.bin", tag);   read_bin(dir, fn, ckv_in, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_comp_gate_in.bin", tag); read_bin(dir, fn, cgate_in, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_comp_norm.bin", tag);    read_bin(dir, fn, cnorm, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_pend_kv.bin", tag);      read_bin(dir, fn, pend_kv, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_pend_gate.bin", tag);    read_bin(dir, fn, pend_gate, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_idx_q_in.bin", tag);     read_bin(dir, fn, iq_in, IDX_HEADS * IDX_HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_idx_k_in.bin", tag);     read_bin(dir, fn, ik_in, IDX_HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_idx_k_norm.bin", tag);   read_bin(dir, fn, ik_norm, IDX_HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_idx_w.bin", tag);        read_bin(dir, fn, idx_w, IDX_HEADS * 4u);
    snprintf(fn, sizeof(fn), "%s_sinks.bin", tag);        read_bin(dir, fn, sinks, N_HEADS * 4u);
    snprintf(fn, sizeof(fn), "%s_ring_init.bin", tag);    read_bin(dir, fn, ring, WINDOW * HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_comp_init.bin", tag);    read_bin(dir, fn, comp, seen * HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_idx_k_init.bin", tag);   read_bin(dir, fn, idx_k, seen * IDX_HEAD_DIM * 2u);
    memset(latent_out, 0, HEAD_DIM * 4u);

    uint32_t *ka = (uint32_t *)ctx->kernarg;
    // 1. Q + KV + ratio=2 compression
    memset(ka, 0, 128);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)q_out;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)q_in;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)kv_in;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)kv_norm;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)ring;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)freqs_yarn;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)ckv_in;
    *(uint64_t *)(ka + 14) = (uint64_t)(uintptr_t)cgate_in;
    *(uint64_t *)(ka + 16) = (uint64_t)(uintptr_t)cnorm;
    *(uint64_t *)(ka + 18) = (uint64_t)(uintptr_t)pend_kv;
    *(uint64_t *)(ka + 20) = (uint64_t)(uintptr_t)pend_gate;
    *(uint64_t *)(ka + 22) = (uint64_t)(uintptr_t)latent_out;
    *(uint64_t *)(ka + 24) = (uint64_t)(uintptr_t)comp;
    ka[26] = pos;
    ka[27] = 1u;
    ka[28] = WINDOW;
    ka[29] = 2u; // compress_ratio = 2
    ka[30] = 0u; // mode = 0
    ka[31] = RMS_EPS_U32;
    check_dispatch(kfd_dispatch(ctx->k_qk, ka, 66u * 256u, 256u, 64u), "t3_qk_comp");

    // 2. Indexer Q + Indexer K (owner emits 1 row when pos is odd)
    memset(ka, 0, 128);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)iq_out;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)iq_in;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)ik_in;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)ik_norm;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)idx_k;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)freqs_yarn;
    ka[26] = pos;
    ka[27] = 1u;
    ka[29] = 2u;
    ka[30] = 1u; // mode = 1
    ka[31] = RMS_EPS_U32;
    check_dispatch(kfd_dispatch(ctx->k_qk, ka, (32u + is_odd) * 64u, 64u, 64u), "t3_idx_qk");

    // 3. Direct indexer score + radix top-512
    memset(ka, 0, 96);
    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)scores;
    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)iq_out;
    *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)idx_k;
    *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)idx_w;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)topk;
    ka[14] = seen;
    ka[15] = seen;
    ka[16] = IDX_TOPK;
    ka[17] = 0u; // mode = 0 (direct score)
    ka[18] = 0u;
    ka[19] = IDX_WSC_U32;
    uint32_t sc_wgs = (seen + 255u) / 256u;
    check_dispatch(kfd_dispatch(ctx->k_idx, ka, sc_wgs * 256u, 256u, 16384u), "t3_idx_score");

    ka[17] = 2u; // mode = 2 (radix top-K)
    check_dispatch(kfd_dispatch(ctx->k_idx, ka, 256u, 256u, 16384u), "t3_idx_topk");

    // 4. CSA attention
    memset(ka, 0, 96);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)attn_out;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)q_out;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)ring;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)comp;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)topk;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)sinks;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)freqs_yarn;
    ka[14] = pos;
    ka[15] = 1u;
    ka[16] = WINDOW;
    ka[17] = WINDOW;
    ka[18] = seen;
    ka[19] = IDX_TOPK;
    ka[20] = 2u; // ratio = 2
    ka[21] = 0u;
    ka[22] = 0u;
    ka[23] = ATTN_SC_U32;
    check_dispatch(kfd_dispatch(ctx->k_attn, ka, N_HEADS * 128u, 128u, 8256u), "t3_attn");

    snprintf(fn, sizeof(fn), "%s_q_gpu.bin", tag);      write_bin(dir, fn, q_out, N_HEADS * HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_ring_gpu.bin", tag);   write_bin(dir, fn, ring, WINDOW * HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_latent_gpu.bin", tag); write_bin(dir, fn, latent_out, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_comp_gpu.bin", tag);   write_bin(dir, fn, comp, seen * HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_idx_k_gpu.bin", tag);  write_bin(dir, fn, idx_k, seen * IDX_HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_idx_q_gpu.bin", tag);  write_bin(dir, fn, iq_out, IDX_HEADS * IDX_HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_scores_gpu.bin", tag); write_bin(dir, fn, scores, seen * 4u);
    snprintf(fn, sizeof(fn), "%s_topk_gpu.bin", tag);   write_bin(dir, fn, topk, IDX_TOPK * 4u);
    snprintf(fn, sizeof(fn), "%s_attn_gpu.bin", tag);   write_bin(dir, fn, attn_out, N_HEADS * HEAD_DIM * 4u);
}

static void run_t4_t5_l20_l24(GpuCtx *ctx, const char *dir, const char *tag, uint32_t pos, float *freqs_yarn, int run_l24) {
    ctx->gtt_off = 0;
    uint32_t seen = pos + 1u;
    uint32_t n_blocks = (seen + CAND_BS - 1u) / CAND_BS;

    float *q_in       = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);
    float *q_out      = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);
    float *kv_in      = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *kv_norm    = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *ckv_in     = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *cnorm      = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *latent_out = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *iq_in      = (float *)arena_alloc(ctx, IDX_HEADS * IDX_HEAD_DIM * 4u);
    float *iq_out     = (float *)arena_alloc(ctx, IDX_HEADS * IDX_HEAD_DIM * 4u);
    float *ik_in      = (float *)arena_alloc(ctx, IDX_HEAD_DIM * 4u);
    float *ik_norm    = (float *)arena_alloc(ctx, IDX_HEAD_DIM * 4u);
    float *idx_w      = (float *)arena_alloc(ctx, IDX_HEADS * 4u);
    float *sinks      = (float *)arena_alloc(ctx, N_HEADS * 4u);
    uint16_t *ring    = (uint16_t *)arena_alloc(ctx, WINDOW * HEAD_DIM * 2u);
    uint16_t *comp    = (uint16_t *)arena_alloc(ctx, (size_t)seen * HEAD_DIM * 2u);
    uint16_t *idx_k   = (uint16_t *)arena_alloc(ctx, (size_t)seen * IDX_HEAD_DIM * 2u);
    float *scores     = (float *)arena_alloc(ctx, (size_t)seen * 4u);
    float *bmax       = (float *)arena_alloc(ctx, (size_t)n_blocks * 4u);
    int32_t *cand_out = (int32_t *)arena_alloc(ctx, CAND_BLOCKS * 4u);
    int32_t *topk     = (int32_t *)arena_alloc(ctx, IDX_TOPK * 4u);
    float *attn_out   = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);

    char fn[128];
    snprintf(fn, sizeof(fn), "%s_q_in.bin", tag);       read_bin(dir, fn, q_in, N_HEADS * HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_kv_in.bin", tag);      read_bin(dir, fn, kv_in, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_kv_norm.bin", tag);    read_bin(dir, fn, kv_norm, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_comp_kv_in.bin", tag); read_bin(dir, fn, ckv_in, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_comp_norm.bin", tag);  read_bin(dir, fn, cnorm, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_idx_q_in.bin", tag);   read_bin(dir, fn, iq_in, IDX_HEADS * IDX_HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_idx_k_in.bin", tag);   read_bin(dir, fn, ik_in, IDX_HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_idx_k_norm.bin", tag); read_bin(dir, fn, ik_norm, IDX_HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_idx_w.bin", tag);      read_bin(dir, fn, idx_w, IDX_HEADS * 4u);
    snprintf(fn, sizeof(fn), "%s_sinks.bin", tag);      read_bin(dir, fn, sinks, N_HEADS * 4u);
    snprintf(fn, sizeof(fn), "%s_ring_init.bin", tag);  read_bin(dir, fn, ring, WINDOW * HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_comp_init.bin", tag);  read_bin(dir, fn, comp, (size_t)seen * HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_idx_k_init.bin", tag); read_bin(dir, fn, idx_k, (size_t)seen * IDX_HEAD_DIM * 2u);

    uint32_t *ka = (uint32_t *)ctx->kernarg;
    // 1. L20 Q + KV + ratio=1 compression
    memset(ka, 0, 128);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)q_out;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)q_in;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)kv_in;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)kv_norm;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)ring;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)freqs_yarn;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)ckv_in;
    *(uint64_t *)(ka + 16) = (uint64_t)(uintptr_t)cnorm;
    *(uint64_t *)(ka + 22) = (uint64_t)(uintptr_t)latent_out;
    *(uint64_t *)(ka + 24) = (uint64_t)(uintptr_t)comp;
    ka[26] = pos;
    ka[27] = 1u;
    ka[28] = WINDOW;
    ka[29] = 1u; // ratio = 1
    ka[30] = 0u;
    ka[31] = RMS_EPS_U32;
    check_dispatch(kfd_dispatch(ctx->k_qk, ka, 66u * 256u, 256u, 64u), "t4_l20_qk");

    // 2. L20 Indexer Q + K
    memset(ka, 0, 128);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)iq_out;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)iq_in;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)ik_in;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)ik_norm;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)idx_k;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)freqs_yarn;
    ka[26] = pos;
    ka[27] = 1u;
    ka[29] = 1u;
    ka[30] = 1u;
    ka[31] = RMS_EPS_U32;
    check_dispatch(kfd_dispatch(ctx->k_qk, ka, 33u * 64u, 64u, 64u), "t4_l20_idx_qk");

    // 3. L20 direct score + fused block_max_pin
    memset(ka, 0, 96);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)scores;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)iq_out;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)idx_k;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)idx_w;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)bmax;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)topk;
    ka[14] = seen;
    ka[15] = seen;
    ka[16] = IDX_TOPK;
    ka[17] = 0u;
    ka[18] = 0u;
    ka[19] = IDX_WSC_U32;
    check_dispatch(kfd_dispatch(ctx->k_idx, ka, ((seen + 255u) / 256u) * 256u, 256u, 16384u), "t4_l20_score");

    // 4. L20 top-512 keys
    ka[17] = 2u;
    check_dispatch(kfd_dispatch(ctx->k_idx, ka, 256u, 256u, 16384u), "t4_l20_topk");

    // 5. L20 top-2048 candidate blocks (input = bmax, flags = 1 drop -INF)
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)bmax;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)cand_out;
    ka[15] = n_blocks;
    ka[16] = CAND_BLOCKS;
    ka[17] = 2u;
    ka[18] = 1u; // drop -INF
    check_dispatch(kfd_dispatch(ctx->k_idx, ka, 256u, 256u, 16384u), "t4_l20_cand");

    // 6. L20 CSA attention
    memset(ka, 0, 96);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)attn_out;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)q_out;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)ring;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)comp;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)topk;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)sinks;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)freqs_yarn;
    ka[14] = pos;
    ka[15] = 1u;
    ka[16] = WINDOW;
    ka[17] = WINDOW;
    ka[18] = seen;
    ka[19] = IDX_TOPK;
    ka[20] = 1u;
    ka[21] = 0u;
    ka[22] = 0u;
    ka[23] = ATTN_SC_U32;
    check_dispatch(kfd_dispatch(ctx->k_attn, ka, N_HEADS * 128u, 128u, 8256u), "t4_l20_attn");

    snprintf(fn, sizeof(fn), "%s_latent_gpu.bin", tag); write_bin(dir, fn, latent_out, HEAD_DIM * 4u);
    snprintf(fn, sizeof(fn), "%s_comp_gpu.bin", tag);   write_bin(dir, fn, comp, (size_t)seen * HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_idx_k_gpu.bin", tag);  write_bin(dir, fn, idx_k, (size_t)seen * IDX_HEAD_DIM * 2u);
    snprintf(fn, sizeof(fn), "%s_scores_gpu.bin", tag); write_bin(dir, fn, scores, (size_t)seen * 4u);
    snprintf(fn, sizeof(fn), "%s_bmax_gpu.bin", tag);   write_bin(dir, fn, bmax, (size_t)n_blocks * 4u);
    snprintf(fn, sizeof(fn), "%s_cand_gpu.bin", tag);   write_bin(dir, fn, cand_out, CAND_BLOCKS * 4u);
    snprintf(fn, sizeof(fn), "%s_topk_gpu.bin", tag);   write_bin(dir, fn, topk, IDX_TOPK * 4u);
    snprintf(fn, sizeof(fn), "%s_attn_gpu.bin", tag);   write_bin(dir, fn, attn_out, N_HEADS * HEAD_DIM * 4u);

    if (run_l24) {
        // Test 5: L24 candidate-block gather over L20's idx_k + cand_out + comp.
        uint32_t n_gslots = CAND_BLOCKS * CAND_BS; // 16384
        float *l24_q_in    = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);
        float *l24_q_out   = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);
        float *l24_iq_in   = (float *)arena_alloc(ctx, IDX_HEADS * IDX_HEAD_DIM * 4u);
        float *l24_iq_out  = (float *)arena_alloc(ctx, IDX_HEADS * IDX_HEAD_DIM * 4u);
        float *l24_iw      = (float *)arena_alloc(ctx, IDX_HEADS * 4u);
        float *l24_sinks   = (float *)arena_alloc(ctx, N_HEADS * 4u);
        uint16_t *l24_ring = (uint16_t *)arena_alloc(ctx, WINDOW * HEAD_DIM * 2u);
        float *l24_gsc     = (float *)arena_alloc(ctx, (size_t)n_gslots * 4u);
        int32_t *l24_topk  = (int32_t *)arena_alloc(ctx, IDX_TOPK * 4u);
        float *l24_attn    = (float *)arena_alloc(ctx, N_HEADS * HEAD_DIM * 4u);

        read_bin(dir, "t5_l24_q_in.bin", l24_q_in, N_HEADS * HEAD_DIM * 4u);
        read_bin(dir, "t5_l24_idx_q_in.bin", l24_iq_in, IDX_HEADS * IDX_HEAD_DIM * 4u);
        read_bin(dir, "t5_l24_idx_w.bin", l24_iw, IDX_HEADS * 4u);
        read_bin(dir, "t5_l24_sinks.bin", l24_sinks, N_HEADS * 4u);
        read_bin(dir, "t5_l24_ring.bin", l24_ring, WINDOW * HEAD_DIM * 2u);

        // Q tail-RoPE only (64 WGs, no KV/comp overwrite)
        memset(ka, 0, 128);
        *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)l24_q_out;
        *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)l24_q_in;
        *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)freqs_yarn;
        ka[26] = pos; ka[27] = 1u; ka[28] = WINDOW; ka[29] = 0u; ka[30] = 0u; ka[31] = RMS_EPS_U32;
        check_dispatch(kfd_dispatch(ctx->k_qk, ka, 64u * 256u, 256u, 64u), "t5_l24_q");

        // Indexer Q tail-RoPE (32 WGs, no idx_k)
        memset(ka, 0, 128);
        *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)l24_iq_out;
        *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)l24_iq_in;
        *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)freqs_yarn;
        ka[26] = pos; ka[27] = 1u; ka[29] = 1u; ka[30] = 1u; ka[31] = RMS_EPS_U32;
        check_dispatch(kfd_dispatch(ctx->k_qk, ka, 32u * 64u, 64u, 64u), "t5_l24_iq");

        // Gather score (mode=1) over cand_out (2048 blocks -> 16384 slots)
        memset(ka, 0, 96);
        *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)l24_gsc;
        *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)l24_iq_out;
        *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)idx_k;
        *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)l24_iw;
        *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)cand_out;
        *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)l24_topk;
        ka[14] = seen;
        ka[15] = n_gslots;
        ka[16] = IDX_TOPK;
        ka[17] = 1u; // mode = 1 (gather score)
        ka[18] = 3u; // flags = 3 (drop -INF + remap via cand_out)
        ka[19] = IDX_WSC_U32;
        check_dispatch(kfd_dispatch(ctx->k_idx, ka, (n_gslots / 256u) * 256u, 256u, 16384u), "t5_l24_gather");

        // Radix top-512 with remap (mode=2, flags=3)
        ka[17] = 2u;
        check_dispatch(kfd_dispatch(ctx->k_idx, ka, 256u, 256u, 16384u), "t5_l24_topk");

        // CSA attention
        memset(ka, 0, 96);
        *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)l24_attn;
        *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)l24_q_out;
        *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)l24_ring;
        *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)comp;
        *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)l24_topk;
        *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)l24_sinks;
        *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)freqs_yarn;
        ka[14] = pos; ka[15] = 1u; ka[16] = WINDOW; ka[17] = WINDOW;
        ka[18] = seen; ka[19] = IDX_TOPK; ka[20] = 1u; ka[21] = 0u; ka[22] = 0u;
        ka[23] = ATTN_SC_U32;
        check_dispatch(kfd_dispatch(ctx->k_attn, ka, N_HEADS * 128u, 128u, 8256u), "t5_l24_attn");

        write_bin(dir, "t5_l24_gscores_gpu.bin", l24_gsc, (size_t)n_gslots * 4u);
        write_bin(dir, "t5_l24_topk_gpu.bin", l24_topk, IDX_TOPK * 4u);
        write_bin(dir, "t5_l24_attn_gpu.bin", l24_attn, N_HEADS * HEAD_DIM * 4u);
    }
}

static void run_t6_ties(GpuCtx *ctx, const char *dir) {
    ctx->gtt_off = 0;
    float *sc = (float *)arena_alloc(ctx, 4096u * 4u);
    int32_t *out = (int32_t *)arena_alloc(ctx, IDX_TOPK * 4u);
    read_bin(dir, "t6_tie_scores.bin", sc, 4096u * 4u);

    uint32_t *ka = (uint32_t *)ctx->kernarg;
    memset(ka, 0, 96);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)sc;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)out;
    ka[14] = 4096u;
    ka[15] = 4096u;
    ka[16] = IDX_TOPK;
    ka[17] = 2u; // radix top-K
    ka[18] = 0u;
    check_dispatch(kfd_dispatch(ctx->k_idx, ka, 256u, 256u, 16384u), "t6_ties");
    write_bin(dir, "t6_tie_gpu.bin", out, IDX_TOPK * 4u);
}

static void run_t7_prefill_olora(GpuCtx *ctx, const char *dir, float *freqs_yarn) {
    ctx->gtt_off = 0;
    uint32_t n_tok = 4u, pos0 = 2046u, seen_end = (pos0 + n_tok) / 2u;

    float *q_in       = (float *)arena_alloc(ctx, n_tok * N_HEADS * HEAD_DIM * 4u);
    float *q_out      = (float *)arena_alloc(ctx, n_tok * N_HEADS * HEAD_DIM * 4u);
    float *kv_in      = (float *)arena_alloc(ctx, n_tok * HEAD_DIM * 4u);
    float *kv_norm    = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *ckv_in     = (float *)arena_alloc(ctx, n_tok * HEAD_DIM * 4u);
    float *cgate_in   = (float *)arena_alloc(ctx, n_tok * HEAD_DIM * 4u);
    float *cnorm      = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *pend_kv    = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *pend_gate  = (float *)arena_alloc(ctx, HEAD_DIM * 4u);
    float *latents    = (float *)arena_alloc(ctx, 2u * HEAD_DIM * 4u);
    float *sinks      = (float *)arena_alloc(ctx, N_HEADS * 4u);
    uint16_t *ring    = (uint16_t *)arena_alloc(ctx, WINDOW * HEAD_DIM * 2u);
    uint16_t *comp    = (uint16_t *)arena_alloc(ctx, seen_end * HEAD_DIM * 2u);
    int32_t *topk     = (int32_t *)arena_alloc(ctx, n_tok * IDX_TOPK * 4u);
    float *attn_flat  = (float *)arena_alloc(ctx, n_tok * N_HEADS * HEAD_DIM * 4u);
    float *attn_grp   = (float *)arena_alloc(ctx, n_tok * N_HEADS * HEAD_DIM * 4u);
    float *w_oa       = (float *)arena_alloc(ctx, (size_t)O_GROUPS * O_LORA * GROUP_IN * 4u);
    float *olora_gin  = (float *)arena_alloc(ctx, n_tok * O_GROUPS * O_LORA * 4u);
    float *olora_m0   = (float *)arena_alloc(ctx, n_tok * N_HEADS * HEAD_DIM * 4u);
    float *olora_m1   = (float *)arena_alloc(ctx, n_tok * O_GROUPS * O_LORA * 4u);
    float *olora_m2   = (float *)arena_alloc(ctx, n_tok * O_GROUPS * O_LORA * 4u);

    read_bin(dir, "t7_q_in.bin", q_in, n_tok * N_HEADS * HEAD_DIM * 4u);
    read_bin(dir, "t7_kv_in.bin", kv_in, n_tok * HEAD_DIM * 4u);
    read_bin(dir, "t7_kv_norm.bin", kv_norm, HEAD_DIM * 4u);
    read_bin(dir, "t7_comp_kv_in.bin", ckv_in, n_tok * HEAD_DIM * 4u);
    read_bin(dir, "t7_comp_gate_in.bin", cgate_in, n_tok * HEAD_DIM * 4u);
    read_bin(dir, "t7_comp_norm.bin", cnorm, HEAD_DIM * 4u);
    read_bin(dir, "t7_sinks.bin", sinks, N_HEADS * 4u);
    read_bin(dir, "t7_ring_init.bin", ring, WINDOW * HEAD_DIM * 2u);
    read_bin(dir, "t7_comp_init.bin", comp, seen_end * HEAD_DIM * 2u);
    read_bin(dir, "t7_topk.bin", topk, n_tok * IDX_TOPK * 4u);
    read_bin(dir, "t7_w_oa.bin", w_oa, (size_t)O_GROUPS * O_LORA * GROUP_IN * 4u);
    read_bin(dir, "t7_olora_grp_in.bin", olora_gin, n_tok * O_GROUPS * O_LORA * 4u);
    memset(pend_kv, 0, HEAD_DIM * 4u);
    memset(pend_gate, 0, HEAD_DIM * 4u);

    uint32_t *ka = (uint32_t *)ctx->kernarg;
    // 1. Batched Q + KV + sequential ratio=2 compression (4 tokens -> 2 groups)
    memset(ka, 0, 128);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)q_out;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)q_in;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)kv_in;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)kv_norm;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)ring;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)freqs_yarn;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)ckv_in;
    *(uint64_t *)(ka + 14) = (uint64_t)(uintptr_t)cgate_in;
    *(uint64_t *)(ka + 16) = (uint64_t)(uintptr_t)cnorm;
    *(uint64_t *)(ka + 18) = (uint64_t)(uintptr_t)pend_kv;
    *(uint64_t *)(ka + 20) = (uint64_t)(uintptr_t)pend_gate;
    *(uint64_t *)(ka + 22) = (uint64_t)(uintptr_t)latents;
    *(uint64_t *)(ka + 24) = (uint64_t)(uintptr_t)comp;
    ka[26] = pos0; ka[27] = n_tok; ka[28] = WINDOW; ka[29] = 2u; ka[30] = 0u; ka[31] = RMS_EPS_U32;
    check_dispatch(kfd_dispatch(ctx->k_qk, ka, (65u * n_tok + 1u) * 256u, 256u, 64u), "t7_qk");

    // 2. CSA attention flat (out_grouped=0) and grouped (out_grouped=1)
    memset(ka, 0, 96);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)attn_flat;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)q_out;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)ring;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)comp;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)topk;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)sinks;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)freqs_yarn;
    ka[14] = pos0; ka[15] = n_tok; ka[16] = WINDOW; ka[17] = WINDOW;
    ka[18] = seen_end; ka[19] = IDX_TOPK; ka[20] = 2u; ka[21] = 0u; ka[22] = 0u;
    ka[23] = ATTN_SC_U32;
    check_dispatch(kfd_dispatch(ctx->k_attn, ka, n_tok * N_HEADS * 128u, 128u, 8256u), "t7_attn_flat");

    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)attn_grp;
    ka[22] = 1u;
    check_dispatch(kfd_dispatch(ctx->k_attn, ka, n_tok * N_HEADS * 128u, 128u, 8256u), "t7_attn_grp");

    // 3. Grouped o_lora: Mode 0 repack, Mode 1 interleave, Mode 2 dense contraction
    memset(ka, 0, 64);
    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)olora_m0;
    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)attn_flat;
    ka[6] = n_tok; ka[7] = 0u; ka[9] = O_GROUPS; ka[10] = GROUP_IN; ka[11] = O_LORA;
    check_dispatch(kfd_dispatch(ctx->k_olora, ka, n_tok * O_GROUPS * 256u, 256u, 0u), "t7_olora_m0");

    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)olora_m1;
    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)olora_gin;
    ka[7] = 1u;
    check_dispatch(kfd_dispatch(ctx->k_olora, ka, n_tok * O_GROUPS * 256u, 256u, 0u), "t7_olora_m1");

    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)olora_m2;
    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)attn_grp;
    *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)w_oa;
    ka[7] = 2u; ka[8] = 1u; // src_grouped = 1
    check_dispatch(kfd_dispatch(ctx->k_olora, ka, n_tok * O_GROUPS * (O_LORA / 8u) * 256u, 256u, 0u), "t7_olora_m2");

    write_bin(dir, "t7_q_gpu.bin", q_out, n_tok * N_HEADS * HEAD_DIM * 4u);
    write_bin(dir, "t7_latents_gpu.bin", latents, 2u * HEAD_DIM * 4u);
    write_bin(dir, "t7_attn_flat_gpu.bin", attn_flat, n_tok * N_HEADS * HEAD_DIM * 4u);
    write_bin(dir, "t7_attn_grp_gpu.bin", attn_grp, n_tok * N_HEADS * HEAD_DIM * 4u);
    write_bin(dir, "t7_olora_m0_gpu.bin", olora_m0, n_tok * N_HEADS * HEAD_DIM * 4u);
    write_bin(dir, "t7_olora_m1_gpu.bin", olora_m1, n_tok * O_GROUPS * O_LORA * 4u);
    write_bin(dir, "t7_olora_m2_gpu.bin", olora_m2, n_tok * O_GROUPS * O_LORA * 4u);
}

static void *bmem_alloc(uint8_t *base, size_t *off, size_t n) {
    size_t a = (n + 255u) & ~255u;
    void *p = base + *off;
    *off += a;
    return p;
}

static void run_bench_idx(GpuCtx *ctx, const char *dir, const char *orig_idx_path) {
    void *k_orig = load_kernel_bin(orig_idx_path);
    uint32_t seen = 20001u;
    uint32_t n_blocks = (seen + CAND_BS - 1u) / CAND_BS;
    uint32_t n_gslots = CAND_BLOCKS * CAND_BS;

    size_t bcap = 32ULL << 20;
    uint8_t *bmem = (uint8_t *)kfd_alloc(bcap, KFD_ALLOC_BENCH_DATA);
    if (!bmem) { fprintf(stderr, "FAIL: kfd_alloc bench mem failed\n"); exit(4); }
    size_t boff = 0;

    float *iq      = (float *)bmem_alloc(bmem, &boff, IDX_HEADS * IDX_HEAD_DIM * 4u);
    float *iw      = (float *)bmem_alloc(bmem, &boff, IDX_HEADS * 4u);
    uint16_t *ik   = (uint16_t *)bmem_alloc(bmem, &boff, (size_t)seen * IDX_HEAD_DIM * 2u);
    float *scores  = (float *)bmem_alloc(bmem, &boff, (size_t)seen * 4u);
    float *bmax    = (float *)bmem_alloc(bmem, &boff, (size_t)n_blocks * 4u);
    int32_t *cand  = (int32_t *)bmem_alloc(bmem, &boff, CAND_BLOCKS * 4u);
    ctx->gtt_off = 0;
    uint32_t *ka_m0 = (uint32_t *)arena_alloc(ctx, 128u);
    uint32_t *ka_m1 = (uint32_t *)arena_alloc(ctx, 128u);

    read_bin(dir, "t4b_l20_pos20000_idx_q_ref.bin", iq, IDX_HEADS * IDX_HEAD_DIM * 4u);
    read_bin(dir, "t4b_l20_pos20000_idx_w.bin", iw, IDX_HEADS * 4u);
    read_bin(dir, "t4b_l20_pos20000_idx_k_ref.bin", ik, (size_t)seen * IDX_HEAD_DIM * 2u);
    read_bin(dir, "t4b_l20_pos20000_cand_ref.bin", cand, CAND_BLOCKS * 4u);
    dsv41_hdp_flush();

    memset(ka_m0, 0, 96);
    *(uint64_t *)(ka_m0 + 0)  = (uint64_t)(uintptr_t)scores;
    *(uint64_t *)(ka_m0 + 2)  = (uint64_t)(uintptr_t)iq;
    *(uint64_t *)(ka_m0 + 4)  = (uint64_t)(uintptr_t)ik;
    *(uint64_t *)(ka_m0 + 6)  = (uint64_t)(uintptr_t)iw;
    *(uint64_t *)(ka_m0 + 10) = (uint64_t)(uintptr_t)bmax;
    ka_m0[14] = seen; ka_m0[15] = seen; ka_m0[17] = 0u; ka_m0[19] = IDX_WSC_U32;

    memset(ka_m1, 0, 96);
    *(uint64_t *)(ka_m1 + 0) = (uint64_t)(uintptr_t)scores;
    *(uint64_t *)(ka_m1 + 2) = (uint64_t)(uintptr_t)iq;
    *(uint64_t *)(ka_m1 + 4) = (uint64_t)(uintptr_t)ik;
    *(uint64_t *)(ka_m1 + 6) = (uint64_t)(uintptr_t)iw;
    *(uint64_t *)(ka_m1 + 8) = (uint64_t)(uintptr_t)cand;
    ka_m1[14] = seen; ka_m1[15] = n_gslots; ka_m1[17] = 1u; ka_m1[19] = IDX_WSC_U32;

    const int ITERS = 64;
    const int order[4] = {0, 1, 1, 0};
    const uint32_t grids[2] = {((seen + 255u) / 256u) * 256u, (n_gslots / 256u) * 256u};
    void *kas[2] = {ka_m0, ka_m1};
    const char *names[2] = {"mode0(seen=20001,+bmax)", "mode1(gather=16384)"};

    printf("\n--- Indexer Score Benchmark (ABBA, %d back-to-back calls) ---\n", ITERS);
    for (int m = 0; m < 2; m++) {
        for (int i = 0; i < 64; i++) kfd_enqueue(k_orig, kas[m], grids[m], 256u, 16512u, 1u);
        check_dispatch(kfd_sync(), "idx_warm_orig");
        for (int i = 0; i < 64; i++) kfd_enqueue(ctx->k_idx, kas[m], grids[m], 256u, 16384u, 1u);
        check_dispatch(kfd_sync(), "idx_warm_opt");

        double orig_sum = 0.0, opt_sum = 0.0;
        for (int oi = 0; oi < 4; oi++) {
            for (int r = 0; r < 3; r++) {
                double t0 = now_us();
                if (order[oi] == 0) {
                    for (int i = 0; i < ITERS; i++)
                        kfd_enqueue(k_orig, kas[m], grids[m], 256u, 16512u, 1u);
                    check_dispatch(kfd_sync(), "idx_orig");
                    orig_sum += (now_us() - t0) / ITERS;
                } else {
                    for (int i = 0; i < ITERS; i++)
                        kfd_enqueue(ctx->k_idx, kas[m], grids[m], 256u, 16384u, 1u);
                    check_dispatch(kfd_sync(), "idx_opt");
                    opt_sum += (now_us() - t0) / ITERS;
                }
            }
        }
        double orig_us = orig_sum / 6.0;
        double opt_us  = opt_sum / 6.0;
        printf("  [BENCH %-24s] orig(16512B)=%.2f us | opt(16384B)=%.2f us | speedup=%.2fx\n",
               names[m], orig_us, opt_us, orig_us / opt_us);
    }
}

int main(int argc, char **argv) {
    const char *kdir = "build/gfx1201";
    const char *dir = NULL;
    const char *bench_idx_orig = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kdir") == 0 && i + 1 < argc) kdir = argv[++i];
        else if (strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) dir = argv[++i];
        else if (strcmp(argv[i], "--bench-idx") == 0 && i + 1 < argc) bench_idx_orig = argv[++i];
    }
    if (!dir) {
        fprintf(stderr, "Usage: %s --kdir <dir> --oracle-dir <dir>\n", argv[0]);
        return 1;
    }

    int64_t rc = kfd_init();
    if (rc != 0) { fprintf(stderr, "FAIL: kfd_init rc=%lld\n", (long long)rc); return 1; }

    GpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    char p[512];
    snprintf(p, sizeof(p), "%s/k_dsv41_qk_rope_kv_store.bin", kdir); ctx.k_qk    = load_kernel_bin(p);
    snprintf(p, sizeof(p), "%s/k_dsv41_index_score_topk.bin", kdir); ctx.k_idx   = load_kernel_bin(p);
    snprintf(p, sizeof(p), "%s/k_dsv41_csa_attn.bin", kdir);         ctx.k_attn  = load_kernel_bin(p);
    snprintf(p, sizeof(p), "%s/k_dsv41_grouped_olora.bin", kdir);    ctx.k_olora = load_kernel_bin(p);

    ctx.kernarg = (uint8_t *)kfd_alloc(4096, KFD_ALLOC_GTT_COHERENT);
    ctx.gtt_cap = 256ULL << 20;
    ctx.gtt     = (uint8_t *)kfd_alloc(ctx.gtt_cap, KFD_ALLOC_GTT_COHERENT);
    float *freqs_plain = (float *)kfd_alloc(4096, KFD_ALLOC_GTT_COHERENT);
    float *freqs_yarn  = (float *)kfd_alloc(4096, KFD_ALLOC_GTT_COHERENT);
    if (!ctx.kernarg || !ctx.gtt || !freqs_plain || !freqs_yarn) {
        fprintf(stderr, "FAIL: kfd_alloc failed\n");
        return 2;
    }
    read_bin(dir, "freqs_plain.bin", freqs_plain, 32u * 4u);
    read_bin(dir, "freqs_yarn.bin", freqs_yarn, 32u * 4u);

    run_t1_qlora(&ctx, dir);
    run_t2_l0(&ctx, dir, "t2a_pos16", 16u, freqs_plain);
    run_t2_l0(&ctx, dir, "t2b_pos200", 200u, freqs_plain);
    run_t3_l2(&ctx, dir, "t3a_pos17", 17u, freqs_yarn);
    run_t3_l2(&ctx, dir, "t3b_pos200", 200u, freqs_yarn);
    run_t3_l2(&ctx, dir, "t3c_pos2047", 2047u, freqs_yarn);
    run_t4_t5_l20_l24(&ctx, dir, "t4a_l20_pos2048", 2048u, freqs_yarn, 0);
    run_t4_t5_l20_l24(&ctx, dir, "t4b_l20_pos20000", 20000u, freqs_yarn, 1);
    run_t6_ties(&ctx, dir);
    run_t7_prefill_olora(&ctx, dir, freqs_yarn);

    printf("GPU_EXEC_ALL_OK: executed all 7 DeepSeek-V4.1 attention suites into %s\n", dir);
    if (bench_idx_orig) run_bench_idx(&ctx, dir, bench_idx_orig);
    kfd_fini();
    return 0;
}
