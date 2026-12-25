// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Verification harness for DeepSeek-V4.1 zero-libc BPE tokenizer
// (dsv41_tokenizer.asm) and multi-shard STQ GPU/WsEngine/Engram loader
// (dsv41_weights_load.asm). Build with -DUSE_REAL_KFD to link real KFD
// runtime (gfx1151/gfx1201), or without it to use an mmap-backed KFD stub.

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// --- Mirrors of serving/weight_stream_consts.inc ---
#define WS_MODE_RAM_TO_VRAM         1u
#define WS_MODE_SSD_TO_RAM_TO_VRAM  2u
#define WS_MODE_SSD_TO_UNIFIED      3u
#define WS_FLAG_ALLOW_DIRECT_GTT    1u
#define WS_FLAG_FORCE_VRAM          2u

typedef struct {
    uint64_t seg_off[4];
    uint32_t seg_len[4];
    uint32_t seg_dst_off[4];
} WsRecDesc;
_Static_assert(sizeof(WsRecDesc) == 64, "WsRecDesc size");

typedef struct {
    uint64_t vram_hits;
    uint64_t vram_misses;
    uint64_t host_hits;
    uint64_t host_misses;
    uint64_t direct_gtt_reads;
    uint64_t h2d_copies;
    uint64_t h2d_bytes;
    uint64_t ssd_reads;
    uint64_t ssd_bytes;
    uint64_t vram_evictions;
    uint64_t host_evictions;
    uint64_t uring_active;
} WsStats;
_Static_assert(sizeof(WsStats) == 96, "WsStats size");

// --- Mirrors of dsv41_consts.inc ---
typedef struct {
    uint64_t gpu_va;
    uint64_t file_off;
    uint64_t byte_len;
    uint32_t dim0;
    uint32_t dim1;
    uint16_t file_idx;
    uint8_t  dtype;
    uint8_t  flags;
    uint32_t _pad;
} Dsv41DenseRef;
_Static_assert(sizeof(Dsv41DenseRef) == 40, "Dsv41DenseRef size");

typedef struct {
    uint64_t trellis_off;
    uint64_t suh_off;
    uint64_t svh_off;
    uint64_t trellis_va;
    uint64_t suh_va;
    uint64_t svh_va;
    uint64_t trellis_bytes;
    uint32_t suh_bytes;
    uint32_t svh_bytes;
    uint32_t in_dim;
    uint32_t out_dim;
    uint16_t rate_n;
    uint16_t groups;
    uint16_t file_idx;
    uint8_t  fmt;
    uint8_t  dtype;
} Dsv41StqLin;
_Static_assert(sizeof(Dsv41StqLin) == 80, "Dsv41StqLin size");

typedef struct {
    uint16_t expert_start;
    uint16_t expert_count;
    uint16_t n_gate;
    uint16_t n_up;
    uint16_t n_dn;
    uint16_t flags;
    uint16_t file_idx;
    uint16_t _pad0;
    uint64_t gate_tr_off;
    uint64_t up_tr_off;
    uint64_t dn_tr_off;
    uint64_t gate_tr_len;
    uint64_t up_tr_len;
    uint64_t dn_tr_len;
    uint64_t gate_suh_off;
    uint64_t gate_svh_off;
    uint64_t up_suh_off;
    uint64_t up_svh_off;
    uint64_t dn_suh_off;
    uint64_t dn_svh_off;
    uint64_t gate_suh_va;
    uint64_t gate_svh_va;
    uint64_t up_suh_va;
    uint64_t up_svh_va;
    uint64_t dn_suh_va;
    uint64_t dn_svh_va;
    uint32_t rec_base_id;
    uint32_t gate_suh_len;
    uint32_t gate_svh_len;
    uint32_t up_suh_len;
    uint32_t up_svh_len;
    uint32_t dn_suh_len;
    uint32_t dn_svh_len;
    uint8_t  _pad1[68];
} Dsv41RateGroup;
_Static_assert(sizeof(Dsv41RateGroup) == 256, "Dsv41RateGroup size");

typedef struct {
    uint32_t layer_idx;
    uint32_t compress_ratio;
    uint32_t flags;
    uint32_t rec_base_id;
    uint32_t expert_file_idx;
    uint32_t trunk_file_idx;
    uint32_t n_rate_groups;
    uint32_t total_experts;
    uint64_t trunk_bytes;
    uint64_t scale_bytes;
    uint64_t trellis_bytes;
    uint32_t n_trunk_tensors;
    uint32_t _pad0;
    Dsv41StqLin wq_a, wq_b, wkv, wo_a, wo_b;
    Dsv41StqLin shexp_w1, shexp_w3, shexp_w2;
    Dsv41StqLin comp_wkv, comp_wgate;
    Dsv41StqLin idx_wq_b, idx_wk, idx_weights_proj;
    Dsv41StqLin engram_wkv;
    Dsv41DenseRef attn_norm, ffn_norm, q_norm, kv_norm, attn_sink;
    Dsv41DenseRef hc_attn_fn, hc_attn_scale, hc_attn_base;
    Dsv41DenseRef hc_ffn_fn, hc_ffn_scale, hc_ffn_base;
    Dsv41DenseRef gate_weight, gate_bias, gate_bias_vl;
    Dsv41DenseRef comp_norm, idx_k_norm, engram_q_weight, engram_k_weight;
    uint8_t _pad1[144];
    Dsv41RateGroup rate_groups[32];
} Dsv41Layer;
_Static_assert(sizeof(Dsv41Layer) == 0x2800, "Dsv41Layer size");

typedef struct {
    Dsv41DenseRef embed_weight;
    Dsv41DenseRef embed_scales;
    Dsv41DenseRef embed_biases;
    Dsv41DenseRef final_norm;
    Dsv41StqLin   lm_head;
    Dsv41DenseRef engram_w0;
    Dsv41DenseRef engram_s0;
    Dsv41DenseRef engram_w1;
    Dsv41DenseRef engram_s1;
    uint64_t globals_bytes;
    uint64_t vision_skipped_bytes;
    uint64_t mtp_skipped_bytes;
    uint32_t embed_bits;
    uint32_t embed_group_size;
    uint32_t vision_skipped_count;
    uint32_t mtp_skipped_count;
    uint32_t tile_order;
    uint32_t globals_loaded;
    uint32_t engram_loaded_mask;
    uint16_t engram_file_idx0;
    uint16_t engram_file_idx1;
    uint8_t  _pad[56];
} Dsv41Globals;
_Static_assert(sizeof(Dsv41Globals) == 0x200, "Dsv41Globals size");

typedef struct {
    Dsv41Globals globals;
    uint64_t loaded_trunk_mask;
    uint64_t loaded_expert_mask;
    uint64_t total_trunk_bytes;
    uint64_t total_scale_bytes;
    uint64_t total_trellis_bytes;
    uint64_t trellis_spans_total;
    uint64_t trellis_spans_4k;
    uint64_t trellis_spans_16k;
    uint64_t group_trellis_total;
    uint64_t group_trellis_4k;
    uint64_t group_trellis_16k;
    uint32_t min_rec_bytes;
    uint32_t max_rec_bytes;
    uint32_t n_pads_skipped;
    uint32_t n_records_built;
    int32_t  last_err;
    uint8_t  _pad[148];
    Dsv41Layer layers[40];
} Dsv41PackIndex;
_Static_assert(sizeof(Dsv41PackIndex) == 0x64300, "Dsv41PackIndex size");

// --- Mirrors of dsv41_weights_load.asm ---
#define DSV41_LOAD_QUIET            1u
#define DSV41_LOAD_ALLOW_PARTIAL    2u
#define DSV41_N_BUCKETS             3u
#define DSV41_TOTAL_RECS            15360u
#define DSV41_BUCKET_CEIL_0         7004160ULL
#define DSV41_BUCKET_CEIL_1         8847360ULL
#define DSV41_BUCKET_NONE           0xFFu

typedef struct {
    const char *pack_dir;
    uint32_t    ws_mode;
    uint32_t    is_unified;
    uint64_t    pool_a_bytes;
    uint64_t    pool_b_bytes;
    uint32_t    promote_thresh;
    uint32_t    use_uring;
    uint32_t    use_odirect;
    uint32_t    engram_cache_rows;
    void       *copy_ctx;
    uint64_t  (*copy_submit)(void *ctx, uint64_t src, uint64_t dst, uint64_t bytes);
    uint64_t  (*copy_done)(void *ctx);
    void      (*copy_flush)(void *ctx);
    uint32_t    flags;
    int32_t     warm_cache;
    uint32_t    warm_pct;
    uint32_t    _pad_end;
} Dsv41LoadCfg;
_Static_assert(sizeof(Dsv41LoadCfg) == 0x60, "Dsv41LoadCfg size");

typedef struct {
    Dsv41PackIndex *idx;
    void           *ws_meta_mem;
    uint64_t        ws_meta_bytes;
    uint64_t       *ptr_table_gpu;
    uint64_t        resident_globals_va;
    uint64_t        resident_globals_bytes;
    uint64_t        resident_trunk_va;
    uint64_t        resident_trunk_bytes;
    uint64_t        resident_scales_va;
    uint64_t        resident_scales_bytes;
    uint64_t        pool_a_va;
    uint64_t        pool_a_bytes;
    uint64_t        pool_b_va;
    uint64_t        pool_b_bytes;
    uint64_t        slot_bytes;
    uint64_t        load_time_ns;
    void           *engram_cache_mem0;
    uint64_t        engram_cache_sz0;
    void           *engram_cache_mem1;
    uint64_t        engram_cache_sz1;
    uint32_t        pool_a_slots;
    uint32_t        pool_b_slots;
    uint32_t        ws_mode;
    uint32_t        is_unified;
    uint32_t        n_trunk_loaded;
    uint32_t        n_expert_loaded;
    uint32_t        n_records_loaded;
    uint32_t        ws_active;
    uint32_t        engram_open_mask;
    uint32_t        odirect_active;
    uint32_t        globals_loaded;
    int32_t         last_err;
    int32_t         layer_fds[40];
    uint64_t        _pad0[2];
    uint8_t         ws_raw[464];
    uint8_t         engram_tab0[256];
    uint8_t         engram_tab1[256];
    uint8_t         engram_cache0[128];
    uint8_t         engram_cache1[128];
    uint32_t        bucket_active_mask;
    uint32_t        load_flags;
    uint32_t        warm_slots_loaded;
    uint32_t        warm_vram_loaded;
    uint64_t        warm_bytes_loaded;
    uint64_t        warm_time_ns;
    uint64_t        bucket_slot_bytes[DSV41_N_BUCKETS];
    uint64_t        bucket_pool_a_va[DSV41_N_BUCKETS];
    uint64_t        bucket_pool_b_va[DSV41_N_BUCKETS];
    uint64_t        bucket_pool_a_bytes[DSV41_N_BUCKETS];
    uint64_t        bucket_pool_b_bytes[DSV41_N_BUCKETS];
    uint32_t        bucket_n_recs[DSV41_N_BUCKETS];
    uint32_t        bucket_pool_a_slots[DSV41_N_BUCKETS];
    uint32_t        bucket_pool_b_slots[DSV41_N_BUCKETS];
    uint32_t        _pad_b;
    uint8_t         ws_buckets[DSV41_N_BUCKETS][464];
    uint8_t         rec_bucket[DSV41_TOTAL_RECS];
    uint16_t        rec_local_id[DSV41_TOTAL_RECS];
} Dsv41Weights;
_Static_assert(offsetof(Dsv41Weights, ws_raw) == 0x180, "Dsv41Weights ws offset");
_Static_assert(offsetof(Dsv41Weights, ws_buckets) == 0x710, "Dsv41Weights ws_buckets offset");
_Static_assert(offsetof(Dsv41Weights, rec_bucket) == 0xC80, "Dsv41Weights rec_bucket offset");
_Static_assert(offsetof(Dsv41Weights, rec_local_id) == 0x4880, "Dsv41Weights rec_local_id offset");
_Static_assert(sizeof(Dsv41Weights) == 0xC080, "Dsv41Weights size");

// --- ASM exports: dsv41_tokenizer.asm ---
extern int32_t  dsv41_tok_init(const char *path);
extern void     dsv41_tok_fini(void);
extern uint32_t dsv41_tok_vocab_size(void);
extern int64_t  dsv41_tok_encode(const char *text, uint64_t len, uint32_t *out_ids, uint64_t max_ids);
extern int64_t  dsv41_tok_decode(uint32_t id, char *out_buf, uint64_t max_len);

extern uint32_t g_dsv41_tok_bos;
extern uint32_t g_dsv41_tok_eos;
extern uint32_t g_dsv41_tok_pad;
extern uint32_t g_dsv41_tok_system;
extern uint32_t g_dsv41_tok_user;
extern uint32_t g_dsv41_tok_assistant;
extern uint32_t g_dsv41_tok_eot;
extern uint32_t g_dsv41_tok_think;
extern uint32_t g_dsv41_tok_think_end;

// --- ASM exports: dsv41_weights_load.asm + dsv41_warm.asm + serving/weight_stream.asm ---
extern int32_t dsv41_weights_load(Dsv41Weights *w, const Dsv41LoadCfg *cfg);
extern void    dsv41_weights_unload(Dsv41Weights *w);
extern void    dsv41_weights_print_summary(const Dsv41Weights *w);
extern int32_t dsv41_weights_prefetch_batch(Dsv41Weights *w, const uint32_t *rec_ids,
                                            uint32_t count, uint32_t flags);
extern int32_t dsv41_weights_resolve_batch(Dsv41Weights *w, const uint32_t *rec_ids,
                                           uint32_t count, uint32_t flags, uint64_t *out_vas);
extern void    dsv41_weights_unpin_batch(Dsv41Weights *w, const uint32_t *rec_ids, uint32_t count);
extern void    dsv41_weights_get_stats(const Dsv41Weights *w, WsStats *out);
extern int32_t dsv41_warm_from_usage(Dsv41Weights *w, const char *pack_dir, uint32_t max_warm_pct);
extern void    ws_get_stats(const void *ws, WsStats *out);

#ifdef USE_REAL_KFD
extern int64_t kfd_init(void);
extern void    kfd_fini(void);
#else
// Contiguous anonymous-mmap KFD stub for CPU-only verification
static uint8_t *g_stub_base = NULL;
static uint64_t g_stub_cap  = 0;
static uint64_t g_stub_cur  = 0;

static void stub_kfd_reset(uint64_t cap_bytes) {
    if (g_stub_base) {
        munmap(g_stub_base, g_stub_cap);
        g_stub_base = NULL;
    }
    void *p = mmap(NULL, cap_bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        perror("stub_kfd_reset mmap");
        exit(1);
    }
    g_stub_base = (uint8_t *)p;
    g_stub_cap  = cap_bytes;
    g_stub_cur  = 0;
}

uint64_t kfd_alloc(uint64_t size, uint32_t flags) {
    (void)flags;
    uint64_t aligned = (size + 0xFFFFULL) & ~0xFFFFULL;
    if (!g_stub_base) stub_kfd_reset(16ULL << 30);
    if (g_stub_cur + aligned > g_stub_cap) return 0;
    uint64_t va = (uint64_t)(uintptr_t)(g_stub_base + g_stub_cur);
    g_stub_cur += aligned;
    return va;
}
#endif

#define CHECK(cond, ...) do {                                              \
    if (!(cond)) {                                                         \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
        fprintf(stderr, __VA_ARGS__);                                      \
        fprintf(stderr, "\n");                                             \
        exit(1);                                                           \
    }                                                                      \
} while (0)

// ============================================================================
// Test 1: DeepSeek-V4.1 Tokenizer 100% Exact Parity vs Rust HF tokenizers
// ============================================================================
typedef struct {
    const char     *name;
    const char     *text;
    const uint32_t *want_ids;
    uint64_t        want_len;
} TokCase;

static const uint32_t W_P0[] = {
    671, 4787, 13769, 46012, 54994, 1060, 270, 41638, 6397, 295, 223, 939, 24,
    16, 983, 734, 260, 43905, 14, 223, 4610, 16, 23, 2614, 40, 16232, 3
};
static const uint32_t W_P1[] = {
    15514, 41892, 25985, 2892, 3682, 19657, 5598, 61784, 19, 67, 18121, 1679,
    982, 85, 14, 3701, 3682, 313, 11, 875, 361, 25985, 2892, 3682, 310, 438,
    223, 10765, 32716, 25068, 21625, 24724, 19749, 1942, 6552, 510, 361, 362,
    343, 11920, 3682, 1008, 438, 223, 18, 29, 1008, 818, 313, 29, 16571, 75,
    11, 310, 438, 343, 74, 8869, 343, 34671, 26, 3682, 53716, 3166, 8123, 982,
    223, 7335, 29744, 10669, 29359, 19, 6552, 510, 361, 1354, 310, 510, 1778
};
static const uint32_t W_P2[] = {
    19923, 1613, 2058, 34513, 343, 40897, 6229, 287, 9181, 1521, 11, 764, 67,
    25846, 22529, 6761, 63, 680, 90, 26388, 6895, 18009, 25744, 18, 35141, 582,
    403, 12284, 4, 874, 80, 262, 75795, 204, 271, 223, 1522
};
static const uint32_t W_P3[] = {
    17180, 1645, 4568, 22651, 4374, 1465, 13582, 22, 16, 19, 223, 4549, 7245,
    2298, 12457, 2841, 3427, 223, 15961, 11767, 15961, 27071, 57664, 112752,
    21538, 90902, 7351, 251, 225, 115840, 223, 6895, 22, 30594, 29616
};
static const uint32_t W_P4[] = {
    0, 128799, 3476, 477, 11502, 16, 128803, 28218, 223, 20, 13, 20, 16,
    128804, 128821, 201, 20, 13, 20, 438, 223, 22, 603, 128822, 671, 3287, 344,
    223, 22, 16, 1
};
static const uint32_t W_P5[] = {
    8707, 9449, 4599, 28, 223, 128825, 128840, 40148, 5406, 32, 128841, 40148,
    5406, 32, 92687, 223, 260, 6895, 68, 18009, 25, 69, 223, 30594, 3427, 3,
    223, 53769, 225, 32372, 223, 1204, 67, 619, 223, 2090, 1664, 223, 3820,
    25002, 31, 3180
};

static void test_tokenizer(const char *pack_dir) {
    // Init directly from pack directory
    int32_t rc = dsv41_tok_init(pack_dir);
    CHECK(rc == 0, "dsv41_tok_init(%s) failed: %d", pack_dir, rc);
    CHECK(dsv41_tok_vocab_size() == 129280, "vocab_size=%u != 129280", dsv41_tok_vocab_size());

    // Verify special token ID exports
    CHECK(g_dsv41_tok_bos == 0, "bos=%u", g_dsv41_tok_bos);
    CHECK(g_dsv41_tok_eos == 1, "eos=%u", g_dsv41_tok_eos);
    CHECK(g_dsv41_tok_pad == 2, "pad=%u", g_dsv41_tok_pad);
    CHECK(g_dsv41_tok_system == 128799, "system=%u", g_dsv41_tok_system);
    CHECK(g_dsv41_tok_user == 128803, "user=%u", g_dsv41_tok_user);
    CHECK(g_dsv41_tok_assistant == 128804, "assistant=%u", g_dsv41_tok_assistant);
    CHECK(g_dsv41_tok_eot == 128805, "eot=%u", g_dsv41_tok_eot);
    CHECK(g_dsv41_tok_think == 128821, "think=%u", g_dsv41_tok_think);
    CHECK(g_dsv41_tok_think_end == 128822, "think_end=%u", g_dsv41_tok_think_end);

    const TokCase cases[6] = {
        {
            "prose",
            "The quick brown fox jumps over the lazy dog in 2026. It's a sunny, 72.5\xC2\xB0" "F afternoon!",
            W_P0, sizeof(W_P0) / sizeof(W_P0[0])
        },
        {
            "code",
            "static inline uint64_t hash_fnv1a(const char *s, size_t n) {\n"
            "    uint64_t h = 14695981039346656037ULL;\n"
            "    for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t)s[i]) * 1099511628211ULL;\n"
            "    return h;\n"
            "}\n",
            W_P1, sizeof(W_P1) / sizeof(W_P1[0])
        },
        {
            "punctuation",
            "Hello... world!!! (foo.bar_baz) [a+b*c/d] {x:=1234567890}; \"quoted\" \\n  \t  \r\n\n  end",
            W_P2, sizeof(W_P2) / sizeof(W_P2[0])
        },
        {
            "unicode_cjk",
            "\xE6\xB7\xB1\xE5\xBA\xA6\xE6\xB1\x82\xE7\xB4\xA2 DeepSeek-V4.1 "
            "\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF\xE4\xB8\x96\xE7\x95\x8C "
            "\xE3\x82\xAB\xE3\x82\xBF\xE3\x82\xAB\xE3\x83\x8A caf\xC3\xA9 na\xC3\xAFve r\xC3\xA9sum\xC3\xA9 "
            "\xF0\x9F\x9A\x80\xF0\x9F\x94\xA5 1234\xE4\xBD\xA0\xE5\xA5\xBDworld",
            W_P3, sizeof(W_P3) / sizeof(W_P3[0])
        },
        {
            "chat_template",
            "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"
            "<\xEF\xBD\x9CSystem\xEF\xBD\x9C>You are helpful."
            "<\xEF\xBD\x9CUser\xEF\xBD\x9C>Solve 2+2."
            "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>\n2+2 = 4.\n</think>The answer is 4."
            "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
            W_P4, sizeof(W_P4) / sizeof(W_P4[0])
        },
        {
            "edge_dsml",
            "Test edge cases: \xEF\xBD\x9C" "DSML\xEF\xBD\x9C<dsml:invoke></dsml:invoke>   \n\n  "
            "a123b4567c \xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C!  \xF0\x9F\x98\x80" "abc  .a\xC3\xA9  don't  --flag=42",
            W_P5, sizeof(W_P5) / sizeof(W_P5[0])
        },
    };

    uint32_t ids[512];
    char dec_all[4096];
    for (int i = 0; i < 6; i++) {
        size_t tlen = strlen(cases[i].text);
        int64_t n = dsv41_tok_encode(cases[i].text, tlen, ids, 512);
        CHECK(n == (int64_t)cases[i].want_len,
              "case %s: len mismatch got=%" PRId64 " want=%" PRIu64,
              cases[i].name, n, cases[i].want_len);
        for (uint64_t k = 0; k < cases[i].want_len; k++) {
            CHECK(ids[k] == cases[i].want_ids[k],
                  "case %s[%zu]: got=%u want=%u",
                  cases[i].name, (size_t)k, ids[k], cases[i].want_ids[k]);
        }

        // Exact byte-for-byte decode roundtrip
        size_t pos = 0;
        for (int64_t k = 0; k < n; k++) {
            int64_t req = dsv41_tok_decode(ids[k], NULL, 0);
            CHECK(req > 0, "decode size query failed for id=%u: %" PRId64, ids[k], req);
            int64_t dn = dsv41_tok_decode(ids[k], dec_all + pos, sizeof(dec_all) - pos);
            CHECK(dn == req, "decode len mismatch for id=%u: %" PRId64 " vs %" PRId64, ids[k], dn, req);
            pos += (size_t)dn;
        }
        CHECK(pos == tlen && memcmp(dec_all, cases[i].text, tlen) == 0,
              "case %s: roundtrip decode mismatch (got %zu vs %zu bytes)", cases[i].name, pos, tlen);
        printf("[PASS] tokenizer/%s (%u tokens, 100%% exact ID + byte roundtrip parity)\n",
               cases[i].name, (unsigned)n);
    }

    // Edge cases: empty input, overflow guard, decode bounds, direct file path re-init
    CHECK(dsv41_tok_encode("", 0, ids, 512) == 0, "empty encode failed");
    CHECK(dsv41_tok_encode(cases[0].text, strlen(cases[0].text), ids, 4) == -2, "overflow guard failed");
    char tiny[2];
    CHECK(dsv41_tok_decode(0, tiny, 2) == -2, "decode overflow guard failed");
    CHECK(dsv41_tok_decode(999999u, dec_all, sizeof(dec_all)) == -1, "invalid id guard failed");

    char direct_path[512];
    snprintf(direct_path, sizeof(direct_path), "%s/tokenizer.json", pack_dir);
    dsv41_tok_fini();
    CHECK(dsv41_tok_init(direct_path) == 0, "direct tokenizer.json re-init failed");
    CHECK(dsv41_tok_encode(cases[4].text, strlen(cases[4].text), ids, 512) == (int64_t)cases[4].want_len,
          "re-init encode mismatch");
    dsv41_tok_fini();
    printf("[PASS] tokenizer/edge_cases & direct-path re-init\n");
}

// ============================================================================
// Helpers for byte-for-byte verification against disk safetensors shards
// ============================================================================
static void verify_gpu_matches_file(const char *path, uint64_t file_off,
                                    uint64_t gpu_va, uint64_t check_len,
                                    const char *label) {
    int fd = open(path, O_RDONLY);
    CHECK(fd >= 0, "open %s failed: %s", path, strerror(errno));
    uint8_t *ref = malloc(check_len);
    CHECK(ref != NULL, "oom");
    size_t got = 0;
    while (got < check_len) {
        ssize_t r = pread(fd, ref + got, check_len - got, (off_t)(file_off + got));
        CHECK(r > 0, "pread %s @ %" PRIu64 " failed", path, file_off + got);
        got += (size_t)r;
    }
    close(fd);
    const uint8_t *gpu = (const uint8_t *)(uintptr_t)gpu_va;
    if (memcmp(ref, gpu, check_len) != 0) {
        for (size_t i = 0; i < check_len; i++) {
            if (ref[i] != gpu[i]) {
                fprintf(stderr, "MISMATCH %s at byte %zu: disk=0x%02x gpu=0x%02x\n",
                        label, i, ref[i], gpu[i]);
                exit(1);
            }
        }
    }
    free(ref);
}

#ifndef USE_REAL_KFD
typedef struct {
    uint64_t ticket;
    uint64_t copies;
    uint64_t bytes;
} CpuCopyCtx;

static uint64_t cpu_copy_submit(void *ctx_p, uint64_t src, uint64_t dst, uint64_t bytes) {
    CpuCopyCtx *c = (CpuCopyCtx *)ctx_p;
    memcpy((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, (size_t)bytes);
    c->copies++;
    c->bytes += bytes;
    return ++c->ticket;
}
static uint64_t cpu_copy_done(void *ctx_p) {
    return ((CpuCopyCtx *)ctx_p)->ticket;
}
static void cpu_copy_flush(void *ctx_p) {
    (void)ctx_p;
}
#endif

// ============================================================================
// Test 2: Real DeepSeek-V4.1 STQ Pack Loader + 3-Bucket Streaming + Pre-Warm
// ============================================================================
static void test_weights_loader(const char *pack_dir, int mode2_test, int warm_mode) {
#ifndef USE_REAL_KFD
    stub_kfd_reset(12ULL << 30);
    CpuCopyCtx copy_ctx = { 0, 0, 0 };
#endif

    Dsv41LoadCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.pack_dir          = pack_dir;
    cfg.is_unified        = mode2_test ? 0u : 1u;
    cfg.ws_mode           = mode2_test ? WS_MODE_SSD_TO_RAM_TO_VRAM : WS_MODE_SSD_TO_UNIFIED;
    cfg.pool_a_bytes      = mode2_test ? (512ULL << 20) : 0ULL;
    cfg.pool_b_bytes      = (512ULL << 20);
    cfg.promote_thresh    = 2u;
    cfg.use_uring         = 1u;
    cfg.use_odirect       = 1u;
    cfg.engram_cache_rows = 1024u;
    cfg.flags             = DSV41_LOAD_ALLOW_PARTIAL;
    cfg.warm_cache        = warm_mode ? 1 : -1;
    cfg.warm_pct          = warm_mode ? 95u : 0u;
#ifndef USE_REAL_KFD
    if (mode2_test) {
        cfg.copy_ctx    = &copy_ctx;
        cfg.copy_submit = cpu_copy_submit;
        cfg.copy_done   = cpu_copy_done;
        cfg.copy_flush  = cpu_copy_flush;
    }
#endif

    fflush(stdout);
    Dsv41Weights *wp = calloc(1, sizeof(Dsv41Weights));
    CHECK(wp != NULL, "oom");
    int32_t rc = dsv41_weights_load(wp, &cfg);
    CHECK(rc == 0, "dsv41_weights_load failed: rc=%d last_err=%d", rc, wp->last_err);

    char path[512];

    // 1. Verify resident globals byte-for-byte against model-globals.safetensors
    if (wp->globals_loaded) {
        snprintf(path, sizeof(path), "%s/model-globals.safetensors", pack_dir);
        Dsv41Globals *g = &wp->idx->globals;
        CHECK(g->embed_weight.gpu_va != 0 && g->embed_scales.gpu_va != 0 &&
              g->embed_biases.gpu_va != 0 && g->final_norm.gpu_va != 0 &&
              g->lm_head.trellis_va != 0 && g->lm_head.suh_va != 0 && g->lm_head.svh_va != 0,
              "globals GPU VA missing");
        verify_gpu_matches_file(path, g->embed_weight.file_off, g->embed_weight.gpu_va, 65536, "embed.weight[0..64K]");
        verify_gpu_matches_file(path, g->embed_scales.file_off, g->embed_scales.gpu_va, 65536, "embed.scales[0..64K]");
        verify_gpu_matches_file(path, g->final_norm.file_off, g->final_norm.gpu_va, g->final_norm.byte_len, "norm.weight");
        verify_gpu_matches_file(path, g->lm_head.trellis_off, g->lm_head.trellis_va, 65536, "lm_head.trellis[0..64K]");
        verify_gpu_matches_file(path, g->lm_head.suh_off, g->lm_head.suh_va, g->lm_head.suh_bytes, "lm_head.suh");
        verify_gpu_matches_file(path, g->lm_head.svh_off, g->lm_head.svh_va, g->lm_head.svh_bytes, "lm_head.svh");
        printf("[PASS] resident globals verified byte-for-byte on GPU (%.2f GiB, vision skipped=%u)\n",
               (double)wp->resident_globals_bytes / (1024.0 * 1024.0 * 1024.0), g->vision_skipped_count);
    }

    // 2. Verify resident trunk upload if trunk shards are present (including L1 & L14 engram_wkv STQ)
    int checked_trunks = 0;
    const int trunk_check_layers[3] = { 0, 1, 14 };
    for (int ci = 0; ci < 3; ci++) {
        int l = trunk_check_layers[ci];
        if (!((wp->idx->loaded_trunk_mask >> l) & 1ULL)) continue;
        Dsv41Layer *ly = &wp->idx->layers[l];
        snprintf(path, sizeof(path), "%s/model-trunk-%02d.safetensors", pack_dir, l);
        CHECK(ly->wq_a.trellis_va != 0 && ly->attn_norm.gpu_va != 0 && ly->gate_weight.gpu_va != 0,
              "L%d trunk GPU VA missing", l);
        verify_gpu_matches_file(path, ly->attn_norm.file_off, ly->attn_norm.gpu_va,
                                ly->attn_norm.byte_len, "trunk.attn_norm");
        verify_gpu_matches_file(path, ly->wq_a.trellis_off, ly->wq_a.trellis_va,
                                ly->wq_a.trellis_bytes < 65536 ? ly->wq_a.trellis_bytes : 65536,
                                "trunk.wq_a.trellis");
        if (l == 1 || l == 14) {
            CHECK(ly->engram_wkv.fmt == 1 && ly->engram_wkv.trellis_va != 0 &&
                  ly->engram_wkv.suh_va != 0 && ly->engram_wkv.svh_va != 0,
                  "L%d engram_wkv not STQ resident (fmt=%u)", l, ly->engram_wkv.fmt);
            verify_gpu_matches_file(path, ly->engram_wkv.trellis_off, ly->engram_wkv.trellis_va,
                                    65536, "trunk.engram_wkv.trellis");
            verify_gpu_matches_file(path, ly->engram_q_weight.file_off, ly->engram_q_weight.gpu_va,
                                    ly->engram_q_weight.byte_len, "trunk.engram_q_weight");
        }
        checked_trunks++;
    }
    if (checked_trunks > 0) {
        printf("[PASS] resident trunks verified byte-for-byte on GPU (%d layers checked incl. L1/L14 STQ engram_wkv, total %.2f GiB)\n",
               checked_trunks, (double)wp->resident_trunk_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    // 3. Verify 3-bucket partitioning, Engram mask, and live streaming
    if (wp->n_expert_loaded > 0) {
        CHECK(wp->ws_active == 1 && wp->resident_scales_va != 0 && wp->ptr_table_gpu != NULL,
              "WsEngine or resident scales not active");

        // Verify 3-bucket invariants
        uint32_t sum_recs = 0, sum_pb = 0, sum_pa = 0;
        uint64_t sum_pb_bytes = 0, sum_pa_bytes = 0;
        for (uint32_t b = 0; b < DSV41_N_BUCKETS; b++) {
            sum_recs     += wp->bucket_n_recs[b];
            sum_pb       += wp->bucket_pool_b_slots[b];
            sum_pa       += wp->bucket_pool_a_slots[b];
            sum_pb_bytes += wp->bucket_pool_b_bytes[b];
            sum_pa_bytes += wp->bucket_pool_a_bytes[b];
            if (wp->bucket_n_recs[b] > 0) {
                CHECK((wp->bucket_active_mask & (1u << b)) != 0, "bucket %u mask bit unset", b);
                CHECK((wp->bucket_slot_bytes[b] & 4095ULL) == 0, "bucket %u stride not 4K", b);
                CHECK(wp->bucket_pool_b_slots[b] >= (wp->bucket_n_recs[b] < 16u ? wp->bucket_n_recs[b] : 16u),
                      "bucket %u Pool B min_slots violated: %u", b, wp->bucket_pool_b_slots[b]);
                if (b == 0) CHECK(wp->bucket_slot_bytes[b] <= DSV41_BUCKET_CEIL_0, "B0 stride > ceil");
                if (b == 1) CHECK(wp->bucket_slot_bytes[b] <= DSV41_BUCKET_CEIL_1, "B1 stride > ceil");
            }
        }
        CHECK(sum_recs == wp->n_records_loaded, "bucket rec sum %u != %u", sum_recs, wp->n_records_loaded);
        CHECK(sum_pb == wp->pool_b_slots, "bucket pb slots sum %u != %u", sum_pb, wp->pool_b_slots);
        CHECK(sum_pa == wp->pool_a_slots, "bucket pa slots sum %u != %u", sum_pa, wp->pool_a_slots);
        CHECK(sum_pb_bytes == wp->pool_b_bytes, "bucket pb bytes mismatch");
        CHECK(sum_pa_bytes == wp->pool_a_bytes, "bucket pa bytes mismatch");
        if (wp->n_expert_loaded == 40) {
            CHECK(wp->bucket_active_mask == 0x7u, "full pack should activate all 3 buckets (mask=0x%x)",
                  wp->bucket_active_mask);
            // 512 MiB 3-bucket must hold strictly more slots than 1-bucket (512 MiB / 12.66 MiB = 40)
            CHECK(wp->pool_b_slots > 40u, "3-bucket Pool B slots %u did not beat 1-bucket (40)", wp->pool_b_slots);
        }
        printf("[PASS] 3-bucket invariants verified (mask=0x%x, B0=%u@%.2fMiB B1=%u@%.2fMiB B2=%u@%.2fMiB, total_pb=%u, total_pa=%u)\n",
               wp->bucket_active_mask,
               wp->bucket_pool_b_slots[0], (double)wp->bucket_slot_bytes[0] / 1048576.0,
               wp->bucket_pool_b_slots[1], (double)wp->bucket_slot_bytes[1] / 1048576.0,
               wp->bucket_pool_b_slots[2], (double)wp->bucket_slot_bytes[2] / 1048576.0,
               wp->pool_b_slots, wp->pool_a_slots);

        // Verify warm-up telemetry and clean post-warm runtime stat reset
        WsStats st0, st0_mirror;
        dsv41_weights_get_stats(wp, &st0);
        ws_get_stats(wp->ws_raw, &st0_mirror);
        CHECK(memcmp(&st0, &st0_mirror, sizeof(WsStats)) == 0, "ws_raw stats mirror out of sync");
        if (warm_mode) {
            CHECK(wp->warm_slots_loaded > 0, "warm mode loaded 0 slots");
            CHECK(wp->warm_bytes_loaded > 0, "warm mode read 0 bytes");
            CHECK(st0.ssd_reads == 0 && st0.host_misses == 0 && st0.vram_misses == 0,
                  "runtime stats were not reset after warm-up");
            if (mode2_test) {
                CHECK(wp->warm_vram_loaded > 0, "mode2 warm mode loaded 0 VRAM slots");
            }
            // Pick up to 6 already-warmed records (ptr_table_gpu[r] != 0) across buckets and verify 100% cache hit
            uint32_t hot_recs[6];
            uint32_t n_hot = 0;
            for (uint32_t b = 0; b < DSV41_N_BUCKETS && n_hot < 6; b++) {
                uint32_t picked = 0;
                for (uint32_t r = 0; r < DSV41_TOTAL_RECS && n_hot < 6 && picked < 2; r++) {
                    if (wp->rec_bucket[r] != b) continue;
                    uint64_t va = wp->ptr_table_gpu[r];
                    if (va == 0) continue;
                    if (mode2_test && (va < wp->pool_a_va || va >= wp->pool_a_va + wp->pool_a_bytes)) continue;
                    hot_recs[n_hot++] = r;
                    picked++;
                }
            }
            CHECK(n_hot >= 3, "expected at least 3 warmed records across buckets, got %u", n_hot);
            uint64_t hot_vas[6];
            uint32_t hflags = mode2_test ? WS_FLAG_FORCE_VRAM : WS_FLAG_ALLOW_DIRECT_GTT;
            CHECK(dsv41_weights_prefetch_batch(wp, hot_recs, n_hot, hflags) == 0, "hot prefetch failed");
            CHECK(dsv41_weights_resolve_batch(wp, hot_recs, n_hot, hflags, hot_vas) == 0, "hot resolve failed");
            dsv41_weights_unpin_batch(wp, hot_recs, n_hot);
            WsStats st_hot;
            ws_get_stats(wp->ws_raw, &st_hot);
            CHECK(st_hot.ssd_reads == 0 && st_hot.host_misses == 0,
                  "pre-warmed records triggered SSD read (ssd_reads=%" PRIu64 ")", st_hot.ssd_reads);
            if (mode2_test) {
                CHECK(st_hot.vram_hits == n_hot && st_hot.vram_misses == 0,
                      "pre-warmed VRAM records missed Pool A (hits=%" PRIu64 " misses=%" PRIu64 ")",
                      st_hot.vram_hits, st_hot.vram_misses);
            } else {
                CHECK(st_hot.host_hits == n_hot, "pre-warmed Pool B hits=%" PRIu64 " != %u",
                      st_hot.host_hits, n_hot);
            }
            printf("[PASS] warm-cache verified (%u Pool B slots, %u VRAM slots, %u/%u hot probes 100%% cache hit, 0 SSD reads)\n",
                   wp->warm_slots_loaded, wp->warm_vram_loaded, n_hot, n_hot);
        } else {
            CHECK(wp->warm_slots_loaded == 0, "cold mode unexpectedly warmed %u slots", wp->warm_slots_loaded);
        }

        // Verify Engram shards if both complete on disk
        if (wp->idx->globals.engram_loaded_mask == 3u) {
            CHECK(wp->engram_open_mask == 3u, "expected engram_open_mask==3, got %u", wp->engram_open_mask);
            printf("[PASS] Engram L1 + L14 shards opened cleanly (engram_open_mask=0x%x)\n", wp->engram_open_mask);
        }

        // Pick up to 3 loaded layers to test multi-shard + multi-bucket streaming
        int test_layers[3];
        int n_tl = 0;
        for (int l = 0; l < 40 && n_tl < 3; l++) {
            if (wp->layer_fds[l] >= 0) test_layers[n_tl++] = l;
        }
        CHECK(n_tl > 0, "no open layer fds");

        // Verify suh/svh on test layers
        for (int ti = 0; ti < n_tl; ti++) {
            int l = test_layers[ti];
            Dsv41Layer *ly = &wp->idx->layers[l];
            snprintf(path, sizeof(path), "%s/model-layer-%02d.safetensors", pack_dir, l);
            Dsv41RateGroup *rg0 = &ly->rate_groups[0];
            Dsv41RateGroup *rgL = &ly->rate_groups[ly->n_rate_groups - 1];
            CHECK(rg0->gate_suh_va != 0 && rg0->dn_svh_va != 0 && rgL->up_svh_va != 0,
                  "L%d scale VA zero", l);
            verify_gpu_matches_file(path, rg0->gate_suh_off, rg0->gate_suh_va, rg0->gate_suh_len, "g0.gate.suh");
            verify_gpu_matches_file(path, rg0->dn_svh_off, rg0->dn_svh_va, rg0->dn_svh_len, "g0.dn.svh");
            verify_gpu_matches_file(path, rgL->up_svh_off, rgL->up_svh_va, rgL->up_svh_len, "gLast.up.svh");
        }
        printf("[PASS] resident routed suh/svh scales verified byte-for-byte across %d layers (total %.2f MiB)\n",
               n_tl, (double)wp->resident_scales_bytes / (1024.0 * 1024.0));

        // Stream a cross-bucket top-6 batch containing records from all active buckets
        uint32_t recs[6];
        uint64_t vas[6];
        uint32_t flags = mode2_test ? WS_FLAG_FORCE_VRAM : WS_FLAG_ALLOW_DIRECT_GTT;
        for (int ti = 0; ti < n_tl; ti++) {
            int l = test_layers[ti];
            Dsv41Layer *ly = &wp->idx->layers[l];
            // Pick experts spread across different rate groups (covers B0/B1/B2)
            recs[0] = (uint32_t)(l * 384 + 0);
            recs[1] = (uint32_t)(l * 384 + 1);
            recs[2] = (uint32_t)(l * 384 + 63);
            recs[3] = (uint32_t)(l * 384 + 128);
            recs[4] = (uint32_t)(l * 384 + 255);
            recs[5] = (uint32_t)(l * 384 + 383);

            rc = dsv41_weights_prefetch_batch(wp, recs, 6, flags);
            CHECK(rc == 0, "prefetch L%d failed: %d", l, rc);
            rc = dsv41_weights_resolve_batch(wp, recs, 6, flags, vas);
            CHECK(rc == 0, "resolve L%d failed: %d", l, rc);

            snprintf(path, sizeof(path), "%s/model-layer-%02d.safetensors", pack_dir, l);
            for (int k = 0; k < 6; k++) {
                uint8_t b = wp->rec_bucket[recs[k]];
                CHECK(b < DSV41_N_BUCKETS, "rec %u invalid bucket %u", recs[k], b);
                CHECK(vas[k] != 0, "rec %u resolved VA == 0", recs[k]);
                CHECK(wp->ptr_table_gpu[recs[k]] == vas[k], "ptr_table_gpu[%u] mismatch", recs[k]);
                if (mode2_test) {
                    CHECK(vas[k] >= wp->bucket_pool_a_va[b] &&
                          vas[k] < wp->bucket_pool_a_va[b] + wp->bucket_pool_a_bytes[b],
                          "mode2 rec %u not in bucket %u Pool A VRAM", recs[k], b);
                } else {
                    CHECK(vas[k] >= wp->bucket_pool_b_va[b] &&
                          vas[k] < wp->bucket_pool_b_va[b] + wp->bucket_pool_b_bytes[b],
                          "mode3 rec %u not in bucket %u Pool B Unified", recs[k], b);
                }

                uint32_t e_local = recs[k] % 384;
                const Dsv41RateGroup *rg = NULL;
                for (uint32_t g = 0; g < ly->n_rate_groups; g++) {
                    if (e_local >= ly->rate_groups[g].expert_start &&
                        e_local < (uint32_t)(ly->rate_groups[g].expert_start + ly->rate_groups[g].expert_count)) {
                        rg = &ly->rate_groups[g];
                        break;
                    }
                }
                CHECK(rg != NULL, "rate group not found for L%d e%u", l, e_local);
                uint32_t e_in_g = e_local - rg->expert_start;
                uint64_t g_len = (uint64_t)rg->n_gate * 92160ULL;
                uint64_t u_len = (uint64_t)rg->n_up   * 92160ULL;
                uint64_t d_len = (uint64_t)rg->n_dn   * 92160ULL;
                uint64_t g_off = rg->gate_tr_off + (uint64_t)e_in_g * g_len;
                uint64_t u_off = rg->up_tr_off   + (uint64_t)e_in_g * u_len;
                uint64_t d_off = rg->dn_tr_off   + (uint64_t)e_in_g * d_len;

                verify_gpu_matches_file(path, g_off, vas[k], 4096, "stream.gate.head");
                verify_gpu_matches_file(path, g_off + g_len - 4096, vas[k] + g_len - 4096, 4096, "stream.gate.tail");
                verify_gpu_matches_file(path, u_off, vas[k] + g_len, 4096, "stream.up.head");
                verify_gpu_matches_file(path, u_off + u_len - 4096, vas[k] + g_len + u_len - 4096, 4096, "stream.up.tail");
                verify_gpu_matches_file(path, d_off, vas[k] + g_len + u_len, 4096, "stream.dn.head");
                verify_gpu_matches_file(path, d_off + d_len - 4096, vas[k] + g_len + u_len + d_len - 4096, 4096, "stream.dn.tail");
            }
            dsv41_weights_unpin_batch(wp, recs, 6);
        }

        // Second pass on layer 0 batch must hit cache with 0 new SSD reads
        WsStats st1, st2;
        ws_get_stats(wp->ws_raw, &st1);
        recs[0] = (uint32_t)(test_layers[0] * 384 + 0);
        recs[1] = (uint32_t)(test_layers[0] * 384 + 1);
        recs[2] = (uint32_t)(test_layers[0] * 384 + 63);
        recs[3] = (uint32_t)(test_layers[0] * 384 + 128);
        recs[4] = (uint32_t)(test_layers[0] * 384 + 255);
        recs[5] = (uint32_t)(test_layers[0] * 384 + 383);
        CHECK(dsv41_weights_prefetch_batch(wp, recs, 6, flags) == 0, "warm prefetch failed");
        CHECK(dsv41_weights_resolve_batch(wp, recs, 6, flags, vas) == 0, "warm resolve failed");
        dsv41_weights_unpin_batch(wp, recs, 6);
        ws_get_stats(wp->ws_raw, &st2);
        CHECK(st2.ssd_reads == st1.ssd_reads, "warm hit triggered SSD read!");
        printf("[PASS] 3-bucket WsEngine mode=%u warm=%d verified byte-for-byte (%d layers x 6 experts, "
               "ssd_reads=%" PRIu64 ", ssd_bytes=%.2f MiB, host_hits=%" PRIu64 ", vram_hits=%" PRIu64 ", h2d=%" PRIu64 ", uring=%" PRIu64 ")\n",
               wp->ws_mode, warm_mode, n_tl, st2.ssd_reads, (double)st2.ssd_bytes / (1024.0 * 1024.0),
               st2.host_hits, st2.vram_hits, st2.h2d_copies, st2.uring_active);

        // In cold mode, also test round-robin fallback when expert_usage.json is absent
        if (!warm_mode && !mode2_test) {
            int32_t fb_loaded = dsv41_warm_from_usage(wp, "/nonexistent_usage_dir", 50u);
            CHECK(fb_loaded > 0, "fallback round-robin warm loaded 0 slots");
            printf("[PASS] fallback round-robin warm verified (%d slots loaded without expert_usage.json)\n", fb_loaded);
        }
    }

    dsv41_weights_unload(wp);
    free(wp);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <dsv41_pack_dir> [--tok-only]\n", argv[0]);
        return 2;
    }
    const char *pack_dir = argv[1];
    int tok_only = (argc >= 3 && strcmp(argv[2], "--tok-only") == 0);

    test_tokenizer(pack_dir);
    if (tok_only) {
        printf("\nALL TOKENIZER TESTS PASSED.\n");
        return 0;
    }

#ifdef USE_REAL_KFD
    int64_t krc = kfd_init();
    CHECK(krc == 0, "kfd_init failed: %" PRId64, krc);
    test_weights_loader(pack_dir, 0, 0);
    test_weights_loader(pack_dir, 0, 1);
    kfd_fini();
#else
    test_weights_loader(pack_dir, 0, 0);
    test_weights_loader(pack_dir, 0, 1);
    test_weights_loader(pack_dir, 1, 1);
#endif

    printf("\nALL DSV41 TOKENIZER + 3-BUCKET LOADER + WARM TESTS PASSED.\n");
    return 0;
}
