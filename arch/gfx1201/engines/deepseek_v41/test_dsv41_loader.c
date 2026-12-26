// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Standalone CPU & real-pack verification harness for DeepSeek-V4.1 STQ loader
// (stq_safetensors.asm) and SSD Engram reader (engram_io.asm).

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// Mirror of serving/weight_stream_consts.inc: WsRecDesc (64 B)
typedef struct {
    uint64_t seg_off[4];
    uint32_t seg_len[4];
    uint32_t seg_dst_off[4];
} WsRecDesc;
_Static_assert(sizeof(WsRecDesc) == 64, "WsRecDesc size mismatch");

// Mirrors of dsv41_consts.inc structures
typedef struct {
    uint64_t file_off;
    uint64_t byte_len;
    uint64_t shape[5];
    uint8_t  ndim;
    uint8_t  dtype;
    uint16_t file_idx;
    uint16_t rate_n;
    uint16_t flags;
} StTensorRef;
_Static_assert(sizeof(StTensorRef) == 64, "StTensorRef size mismatch");

typedef struct {
    uint64_t header_len;
    uint64_t data_start;
    uint64_t file_size;
    uint32_t n_tensors;
    uint32_t n_pads;
    uint32_t tile_order;
    uint32_t meta_flags;
    uint32_t meta_k_x100;
    uint32_t meta_window;
    uint16_t file_idx;
    uint8_t  _pad[14];
} StShardInfo;
_Static_assert(sizeof(StShardInfo) == 64, "StShardInfo size mismatch");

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
_Static_assert(sizeof(Dsv41DenseRef) == 40, "Dsv41DenseRef size mismatch");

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
_Static_assert(sizeof(Dsv41StqLin) == 80, "Dsv41StqLin size mismatch");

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
_Static_assert(sizeof(Dsv41RateGroup) == 256, "Dsv41RateGroup size mismatch");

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
_Static_assert(offsetof(Dsv41Layer, rate_groups) == 0x800, "Dsv41Layer rate_groups offset");
_Static_assert(sizeof(Dsv41Layer) == 0x2800, "Dsv41Layer size mismatch");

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
_Static_assert(sizeof(Dsv41Globals) == 0x200, "Dsv41Globals size mismatch");

typedef struct {
    uint32_t loaded_mtp_trunk_mask;
    uint32_t loaded_mtp_expert_mask;
    uint64_t total_mtp_trunk_bytes;
    uint64_t total_mtp_expert_bytes;
    Dsv41StqLin   main_proj;
    Dsv41DenseRef main_norm;
    Dsv41DenseRef final_norm;
    Dsv41DenseRef markov_embed;
    Dsv41DenseRef markov_head;
    Dsv41DenseRef conf_proj;
    uint64_t mtp_expert_gate_tr_va[3];
    uint64_t mtp_expert_up_tr_va[3];
    uint64_t mtp_expert_dn_tr_va[3];
    uint8_t  _pad_ds[136];
    Dsv41Layer stages[3];
} Dsv41DsparkIndex;
_Static_assert(sizeof(Dsv41DsparkIndex) == 0x7A00, "Dsv41DsparkIndex size mismatch");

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
    Dsv41DsparkIndex dspark;
} Dsv41PackIndex;
_Static_assert(offsetof(Dsv41PackIndex, layers) == 0x300, "Dsv41PackIndex layers offset");
_Static_assert(offsetof(Dsv41PackIndex, dspark) == 0x64300, "Dsv41PackIndex dspark offset");
_Static_assert(sizeof(Dsv41PackIndex) == 0x6BD00, "Dsv41PackIndex size mismatch");

typedef struct {
    uint32_t n_layers;
    uint32_t max_ngram;
    uint32_t heads;
    uint32_t pad;
    uint64_t mult[2][4];
    uint64_t primes[2][24];
    uint64_t recip[2][24];
    uint64_t offsets[2][24];
    uint8_t  rshift[2][24];
} EngramHash;
_Static_assert(sizeof(EngramHash) == 0x500, "EngramHash size mismatch");

typedef struct {
    uint32_t *keys;
    uint32_t *ages;
    uint8_t  *w;
    uint8_t  *s;
    uint64_t *filter;
    uint64_t  filter_mask;
    uint64_t  filter_gen_words;
    uint64_t  filter_bits_set;
    uint64_t  hits;
    uint64_t  misses;
    uint64_t  evictions;
    uint64_t  admit_rejects;
    uint32_t  nsets;
    uint32_t  nsets_mask;
    uint32_t  wl;
    uint32_t  sl;
    uint32_t  tick;
    uint32_t  active_gen;
    uint64_t  cap_rows;
} EngramRowCache;
_Static_assert(sizeof(EngramRowCache) == 0x80, "EngramRowCache size mismatch");

typedef struct {
    const char     *path;
    uint64_t        rows;
    uint64_t        w_off;
    uint64_t        s_off;
    EngramRowCache *cache;
    uint32_t        w_row;
    uint32_t        sdim;
    uint32_t        use_uring;
    uint32_t        use_odirect;
    uint64_t        _pad;
} EngramTableCfg;
_Static_assert(sizeof(EngramTableCfg) == 0x40, "EngramTableCfg size mismatch");

typedef struct {
    int32_t         fd;
    uint32_t        odirect;
    uint64_t        rows;
    uint64_t        w_off;
    uint64_t        s_off;
    uint32_t        w_row;
    uint32_t        sdim;
    EngramRowCache *cache;
    uint8_t        *bounce_buf;
    uint64_t        bounce_sz;
    uint64_t        ssd_reads;
    uint64_t        ssd_bytes;
    uint32_t        uring_active;
    int32_t         uring_fd;
    uint32_t        uring_sq_entries;
    uint32_t        uring_cq_entries;
    void           *uring_sq_ring;
    uint64_t        uring_sq_ring_sz;
    void           *uring_cq_ring;
    uint64_t        uring_cq_ring_sz;
    void           *uring_sqes;
    uint64_t        uring_sqes_sz;
    void           *uring_sq_head;
    void           *uring_sq_tail;
    uint32_t        uring_sq_mask;
    uint32_t        uring_cq_mask;
    void           *uring_sq_array;
    void           *uring_cq_head;
    void           *uring_cq_tail;
    void           *uring_cqes;
    uint64_t        file_size;
    uint8_t         _pad[48];
} EngramTable;
_Static_assert(sizeof(EngramTable) == 0x100, "EngramTable size mismatch");

typedef int32_t (*StShardCallback)(void *ctx, const char *key, uint64_t key_len,
                                   const StTensorRef *ref, const StShardInfo *info);

// ASM exports: stq_safetensors.asm
extern int32_t st_parse_shard_header(const char *path, uint16_t file_idx,
                                     StShardCallback cb, void *cb_ctx,
                                     StShardInfo *out_info);
extern void    dsv41_pack_init(Dsv41PackIndex *idx);
extern int32_t dsv41_index_shard(Dsv41PackIndex *idx, const char *path,
                                 uint16_t file_idx, uint32_t shard_kind);
extern int32_t dsv41_finalize_pack(Dsv41PackIndex *idx, WsRecDesc *out_descs,
                                   uint16_t *out_file_idx, uint32_t *out_rec_flags);
extern int32_t dsv41_scan_pack_dir(Dsv41PackIndex *idx, const char *dir_path,
                                   WsRecDesc *out_descs, uint16_t *out_file_idx,
                                   uint32_t *out_rec_flags);

// ASM exports: engram_io.asm
extern int32_t  engram_unpack_token_map(uint32_t *out_map, const uint8_t *packed,
                                        uint64_t packed_len, uint32_t vocab);
extern int32_t  engram_hash_init(EngramHash *h, uint32_t pad_comp, uint32_t comp_vocab,
                                 uint64_t vocab_sz, uint64_t rows0, uint64_t rows1);
extern void     engram_hash_rows(const EngramHash *h, const uint32_t *hist, uint64_t hist_len,
                                 const uint32_t *ids, uint64_t ids_len, uint32_t *out);
extern uint64_t engram_cache_meta_size(uint64_t cap_rows, uint32_t wl, uint32_t sl);
extern int32_t  engram_cache_init(EngramRowCache *rc, void *mem, uint64_t mem_bytes,
                                  uint64_t cap_rows, uint32_t wl, uint32_t sl);
extern uint32_t engram_cache_lookup(EngramRowCache *rc, const uint32_t *ids, uint32_t count,
                                    uint8_t *out_w, uint8_t *out_s, uint32_t *out_missed);
extern void     engram_cache_insert(EngramRowCache *rc, const uint32_t *ids,
                                    const uint32_t *miss_idx, uint32_t n_miss,
                                    const uint8_t *in_w, const uint8_t *in_s);
extern int32_t  engram_table_open(EngramTable *tab, const EngramTableCfg *cfg);
extern void     engram_table_close(EngramTable *tab);
extern int32_t  engram_table_read_rows(EngramTable *tab, const uint32_t *row_ids,
                                       uint32_t count, uint8_t *out_w, uint8_t *out_s);
extern int32_t  engram_table_submit_async(EngramTable *tab, const uint32_t *row_ids,
                                          uint32_t n_rows, void *dst_w, void *dst_s);
extern int32_t  engram_table_reap_async(EngramTable *tab);

#define CHECK(cond, ...) do {                                              \
    if (!(cond)) {                                                         \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
        fprintf(stderr, __VA_ARGS__);                                      \
        fprintf(stderr, "\n");                                             \
        exit(1);                                                           \
    }                                                                      \
} while (0)

static const char *dt_name(uint8_t dt) {
    switch (dt) {
    case 1: return "U8";
    case 2: return "I8";
    case 3: return "U16";
    case 4: return "U32";
    case 5: return "F16";
    case 6: return "BF16";
    case 7: return "F32";
    case 8: return "F8_E4M3";
    case 9: return "F8_E8M0";
    default: return "UNKNOWN";
    }
}

static int32_t dump_cb(void *ctx, const char *key, uint64_t key_len,
                       const StTensorRef *ref, const StShardInfo *info) {
    (void)ctx;
    (void)info;
    printf("%.*s\t%s\t%u\t", (int)key_len, key, dt_name(ref->dtype), (unsigned)ref->ndim);
    for (uint8_t i = 0; i < ref->ndim; i++) {
        printf("%s%" PRIu64, i ? "," : "", ref->shape[i]);
    }
    printf("\t%" PRIu64 "\t%" PRIu64 "\t%u\n", ref->file_off, ref->byte_len, (unsigned)ref->rate_n);
    return 0;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static void write_file_exact(const char *path, const void *buf, size_t len) {
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    CHECK(fd >= 0, "open %s failed: %s", path, strerror(errno));
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t w = write(fd, p, rem);
        CHECK(w > 0, "write %s failed", path);
        p += w;
        rem -= (size_t)w;
    }
    close(fd);
}

// ============================================================================
// Test 1: Synthetic safetensors parser & refusal tests
// ============================================================================
static void test_synthetic_safetensors(void) {
    // 1a. Reject pack-order .trellis routed expert
    const char *p_bad1 = "/tmp/test_dsv41_pack_order.safetensors";
    const char *hdr1 = "{\"__metadata__\":{\"format\":\"stq\",\"tile_order\":\"pair_major\"},"
                       "\"model.layers.0.mlp.switch_mlp.gate_proj.g0.trellis\":"
                       "{\"dtype\":\"U16\",\"shape\":[1,320,144,24],\"data_offsets\":[0,2211840]}}";
    uint64_t hl1 = strlen(hdr1);
    uint8_t *buf1 = calloc(1, 8 + hl1 + 64);
    memcpy(buf1, &hl1, 8);
    memcpy(buf1 + 8, hdr1, hl1);
    write_file_exact(p_bad1, buf1, 8 + hl1 + 64);
    free(buf1);

    Dsv41PackIndex *idx = calloc(1, sizeof(Dsv41PackIndex));
    CHECK(idx != NULL, "oom");
    dsv41_pack_init(idx);
    int32_t rc = dsv41_index_shard(idx, p_bad1, 0, 2);
    CHECK(rc == -5, "expected DSV41_ERR_TILE_ORDER (-5) for pack-order trellis, got %d", rc);
    unlink(p_bad1);

    // 1b. Reject invalid tile_order metadata string
    const char *p_bad2 = "/tmp/test_dsv41_bad_meta.safetensors";
    const char *hdr2 = "{\"__metadata__\":{\"tile_order\":\"bogus\"},"
                       "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[5120],\"data_offsets\":[0,10240]}}";
    uint64_t hl2 = strlen(hdr2);
    uint8_t *buf2 = calloc(1, 8 + hl2 + 64);
    memcpy(buf2, &hl2, 8);
    memcpy(buf2 + 8, hdr2, hl2);
    write_file_exact(p_bad2, buf2, 8 + hl2 + 64);
    free(buf2);

    StShardInfo sinfo;
    rc = st_parse_shard_header(p_bad2, 0, NULL, NULL, &sinfo);
    CHECK(rc == -5, "expected DSV41_ERR_TILE_ORDER (-5) for bogus tile_order, got %d", rc);
    unlink(p_bad2);

    // 1c. Skip __pad__.* keys cleanly
    const char *p_ok = "/tmp/test_dsv41_pad.safetensors";
    const char *hdr3 = "{\"__metadata__\":{\"format\":\"stq\",\"codebook\":\"spec1\",\"k\":\"6\",\"window\":\"15\"},"
                       "\"__pad__.test.0\":{\"dtype\":\"U8\",\"shape\":[16],\"data_offsets\":[0,16]},"
                       "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[5120],\"data_offsets\":[16,10256]}}";
    uint64_t hl3 = strlen(hdr3);
    uint8_t *buf3 = calloc(1, 8 + hl3 + 10256);
    memcpy(buf3, &hl3, 8);
    memcpy(buf3 + 8, hdr3, hl3);
    write_file_exact(p_ok, buf3, 8 + hl3 + 10256);
    free(buf3);

    rc = st_parse_shard_header(p_ok, 80, NULL, NULL, &sinfo);
    CHECK(rc == 0, "valid shard failed: %d", rc);
    CHECK(sinfo.n_tensors == 1 && sinfo.n_pads == 1, "got n_tensors=%u n_pads=%u",
          sinfo.n_tensors, sinfo.n_pads);
    CHECK(sinfo.meta_k_x100 == 600 && sinfo.meta_window == 15, "meta k=%u w=%u",
          sinfo.meta_k_x100, sinfo.meta_window);
    unlink(p_ok);
    free(idx);
    printf("[PASS] test_synthetic_safetensors\n");
}

// ============================================================================
// Test 2: Engram 4-gram hash exact parity against Sushi dsv41_engram.zig
// ============================================================================
static void test_engram_hash_golden(void) {
    EngramHash h;
    int32_t rc = engram_hash_init(&h, 2, 99092, 16000000, 384006168, 384016682);
    CHECK(rc == 0, "engram_hash_init failed: %d", rc);

    const uint64_t want_mult[2][4] = {
        { 76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL },
        { 67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL },
    };
    for (int l = 0; l < 2; l++) {
        for (int k = 0; k < 4; k++) {
            CHECK(h.mult[l][k] == want_mult[l][k],
                  "mult[%d][%d] mismatch: got %" PRIu64 ", want %" PRIu64,
                  l, k, h.mult[l][k], want_mult[l][k]);
        }
    }

    const uint64_t want_p0[8] = {
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183
    };
    const uint64_t want_p1_tail[8] = {
        16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889
    };
    const uint64_t want_off1[5] = { 0, 16000477, 32000964, 48001463, 64001970 };
    for (int i = 0; i < 8; i++) {
        CHECK(h.primes[0][i] == want_p0[i], "primes[0][%d] mismatch", i);
        CHECK(h.primes[1][16 + i] == want_p1_tail[i], "primes[1][%d] mismatch", 16 + i);
    }
    for (int i = 0; i < 5; i++) {
        CHECK(h.offsets[1][i] == want_off1[i], "offsets[1][%d] mismatch", i);
    }

    // Mismatched row count must fail with DSV41_ERR_ROWS (-10)
    EngramHash bad_h;
    rc = engram_hash_init(&bad_h, 2, 99092, 16000000, 384006168, 384016683);
    CHECK(rc == -10, "expected DSV41_ERR_ROWS (-10), got %d", rc);

    // Golden row IDs for prompt [3, 99091, 2, 77, 77, 1024] + decode [5]
    const uint32_t prompt[6] = { 3, 99091, 2, 77, 77, 1024 };
    uint32_t pre[6 * 2 * 24];
    engram_hash_rows(&h, NULL, 0, prompt, 6, pre);

    const uint32_t want_pre0[24] = {
        7010988, 29651738, 47710115, 48176674, 72877570, 81111450, 101228567, 120693201,
        143450283, 146576661, 168605081, 191902092, 196072724, 214158605, 233287660, 246388310,
        261549600, 286523983, 293659617, 313227845, 320939872, 340508126, 357771274, 372619255
    };
    const uint32_t want_pre5_l1[24] = {
        11344931, 28156158, 45201617, 61942444, 78326219, 85383927, 106445668, 125242217,
        129707946, 158452422, 167536917, 177080926, 202551179, 221735906, 238090062, 254314270,
        259798390, 277434364, 301936998, 307898224, 335252679, 339837629, 352557585, 368186488
    };
    const uint32_t want_dec0[24] = {
        14359625, 17064925, 34766379, 48382691, 68824895, 91643820, 111054239, 121732398,
        132594636, 146910113, 174982973, 181797503, 206306954, 210573457, 224988242, 243323351,
        267856496, 279543941, 298892988, 316569280, 333687525, 351365567, 362014820, 382511691
    };
    CHECK(memcmp(pre, want_pre0, sizeof(want_pre0)) == 0, "pre[0..24] mismatch");
    CHECK(memcmp(&pre[(5 * 2 + 1) * 24], want_pre5_l1, sizeof(want_pre5_l1)) == 0, "pre5_l1 mismatch");

    uint32_t dec[2 * 24];
    const uint32_t tok5[1] = { 5 };
    engram_hash_rows(&h, prompt, 6, tok5, 1, dec);
    CHECK(memcmp(dec, want_dec0, sizeof(want_dec0)) == 0, "dec[0..24] mismatch");

    // Chunk-boundary invariance
    uint32_t split[6 * 2 * 24];
    engram_hash_rows(&h, NULL, 0, prompt, 2, split);
    engram_hash_rows(&h, prompt, 2, prompt + 2, 4, split + 2 * 48);
    CHECK(memcmp(pre, split, sizeof(pre)) == 0, "split-chunk invariance failed");

    // DEAD token (0xFFFFFFFF) blocking
    const uint32_t dead_ids[3] = { 3, 0xFFFFFFFFu, 77 };
    uint32_t got_dead[3 * 48], ref_dead[48];
    engram_hash_rows(&h, NULL, 0, dead_ids, 3, got_dead);
    const uint32_t pad_only[1] = { 2 };
    engram_hash_rows(&h, NULL, 0, pad_only, 1, ref_dead);
    CHECK(memcmp(got_dead + 48, ref_dead, sizeof(ref_dead)) == 0, "DEAD token row mismatch");
    const uint32_t two_pads[2] = { 2, 2 };
    const uint32_t tok77[1] = { 77 };
    engram_hash_rows(&h, two_pads, 2, tok77, 1, ref_dead);
    CHECK(memcmp(got_dead + 96, ref_dead, sizeof(ref_dead)) == 0, "post-DEAD lookback mismatch");

    // Token map unpacker synthetic check: bitmask 0b0101 (t=0->0, t=1->ref(0), t=2->1, t=3->ref(1))
    uint8_t packed_map[1 + 8];
    packed_map[0] = 0x05;
    uint32_t refs[2] = { 0, 1 };
    memcpy(packed_map + 1, refs, 8);
    uint32_t unpacked[4];
    int32_t comp_n = engram_unpack_token_map(unpacked, packed_map, sizeof(packed_map), 4);
    CHECK(comp_n == 2, "expected comp_n=2, got %d", comp_n);
    CHECK(unpacked[0] == 0 && unpacked[1] == 0 && unpacked[2] == 1 && unpacked[3] == 1,
          "unpacked map mismatch");

    printf("[PASS] test_engram_hash_golden (all multipliers, primes, offsets, 4-grams, DEAD, unpacker exact)\n");
}

// ============================================================================
// Test 3: Engram 8-way RowCache + Doorkeeper + O_DIRECT io_uring & pread64
// ============================================================================
static uint8_t synth_w_byte(uint32_t row, uint32_t col) {
    return (uint8_t)((row * 131u + col * 17u + 0x5Au) & 0xFFu);
}
static uint8_t synth_s_byte(uint32_t row, uint32_t col) {
    return (uint8_t)((row * 37u + col * 29u + 0xC3u) & 0xFFu);
}

static void test_engram_cache_and_io(void) {
    // 3a. 8-way RowCache with 1 set (8 slots) to exercise cold fill, doorkeeper, and LFU-LRU eviction
    uint64_t arena_sz = engram_cache_meta_size(8, 256, 8);
    void *arena = calloc(1, arena_sz);
    CHECK(arena != NULL, "oom");
    EngramRowCache rc;
    int32_t ret = engram_cache_init(&rc, arena, arena_sz, 8, 256, 8);
    CHECK(ret == 0 && rc.nsets == 1 && rc.cap_rows == 8, "cache_init failed: %d", ret);

    uint32_t ids8[8] = { 10, 20, 30, 40, 50, 60, 70, 80 };
    uint8_t w8[8 * 256], s8[8 * 8];
    uint32_t missed[8];
    for (int i = 0; i < 8; i++) {
        for (int c = 0; c < 256; c++) w8[i * 256 + c] = synth_w_byte(ids8[i], (uint32_t)c);
        for (int c = 0; c < 8; c++)   s8[i * 8 + c]   = synth_s_byte(ids8[i], (uint32_t)c);
    }
    uint32_t nm = engram_cache_lookup(&rc, ids8, 8, w8, s8, missed);
    CHECK(nm == 8, "expected 8 cold misses, got %u", nm);
    engram_cache_insert(&rc, ids8, missed, nm, w8, s8);

    // Hit all 8 rows (and bump id=10 extra times so LFU protects it)
    uint8_t rw8[8 * 256], rs8[8 * 8];
    nm = engram_cache_lookup(&rc, ids8, 8, rw8, rs8, missed);
    CHECK(nm == 0, "expected 0 misses on warm set, got %u", nm);
    CHECK(memcmp(w8, rw8, sizeof(w8)) == 0 && memcmp(s8, rs8, sizeof(s8)) == 0, "warm data mismatch");
    uint32_t hot = 10;
    for (int t = 0; t < 5; t++) {
        nm = engram_cache_lookup(&rc, &hot, 1, rw8, rs8, missed);
        CHECK(nm == 0, "hot hit failed");
    }

    // 9th key (id=999): 1st sighting must be rejected by doorkeeper; 2nd sighting evicts cold victim
    uint32_t k9 = 999;
    uint8_t w9[256], s9[8];
    for (int c = 0; c < 256; c++) w9[c] = synth_w_byte(k9, (uint32_t)c);
    for (int c = 0; c < 8; c++)   s9[c] = synth_s_byte(k9, (uint32_t)c);
    uint32_t m1[1] = { 0 };
    engram_cache_insert(&rc, &k9, m1, 1, w9, s9);
    CHECK(rc.admit_rejects == 1 && rc.evictions == 0,
          "doorkeeper 1st sighting failed: rejects=%" PRIu64 " evict=%" PRIu64,
          rc.admit_rejects, rc.evictions);
    engram_cache_insert(&rc, &k9, m1, 1, w9, s9);
    CHECK(rc.evictions == 1, "doorkeeper 2nd sighting should evict, got %" PRIu64, rc.evictions);
    // id=10 (hot LFU) must still be resident, and k9 must hit
    nm = engram_cache_lookup(&rc, &hot, 1, rw8, rs8, missed);
    CHECK(nm == 0, "LFU-protected hot key was evicted!");
    nm = engram_cache_lookup(&rc, &k9, 1, rw8, rs8, missed);
    CHECK(nm == 0 && memcmp(rw8, w9, 256) == 0 && memcmp(rs8, s9, 8) == 0, "admitted k9 miss/data");
    free(arena);

    // 3b. Synthetic Engram safetensors shard on disk -> O_DIRECT + io_uring & pread64 + RowCache
    const char *spath = "/tmp/test_dsv41_engram_synth.safetensors";
    const uint32_t NROWS = 1024;
    const uint64_t W_BYTES = (uint64_t)NROWS * 256;
    const uint64_t S_BYTES = (uint64_t)NROWS * 8;
    char hdr[512];
    int hlen0 = snprintf(hdr, sizeof(hdr),
        "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[%u,256],\"data_offsets\":[0,%" PRIu64 "]},"
        "\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[%u,8],\"data_offsets\":[%" PRIu64 ",%" PRIu64 "]}}",
        NROWS, W_BYTES, NROWS, W_BYTES, W_BYTES + S_BYTES);
    // Pad header with spaces so 8 + hlen = 4096 (realistic page-aligned data_start)
    uint64_t hdr_len = 4096 - 8;
    uint64_t total_sz = (8 + hdr_len + W_BYTES + S_BYTES + 4095) & ~4095ULL;
    uint8_t *filebuf = calloc(1, total_sz);
    CHECK(filebuf != NULL, "oom");
    memcpy(filebuf, &hdr_len, 8);
    memset(filebuf + 8, ' ', hdr_len);
    memcpy(filebuf + 8, hdr, (size_t)hlen0);
    uint8_t *wp = filebuf + 8 + hdr_len;
    uint8_t *sp = wp + W_BYTES;
    for (uint32_t r = 0; r < NROWS; r++) {
        for (uint32_t c = 0; c < 256; c++) wp[r * 256 + c] = synth_w_byte(r, c);
        for (uint32_t c = 0; c < 8; c++)   sp[r * 8 + c]   = synth_s_byte(r, c);
    }
    write_file_exact(spath, filebuf, total_sz);
    free(filebuf);

    // Parse synthetic Engram shard with stq_safetensors.asm
    Dsv41PackIndex *idx = calloc(1, sizeof(Dsv41PackIndex));
    dsv41_pack_init(idx);
    CHECK(dsv41_index_shard(idx, spath, 81, 3) == 0, "index synthetic engram shard failed");
    CHECK(idx->globals.engram_loaded_mask == 1, "engram_loaded_mask mismatch");
    CHECK(idx->globals.engram_w0.file_off == 4096 && idx->globals.engram_w0.byte_len == W_BYTES,
          "engram_w0 offset/len mismatch");
    CHECK(idx->globals.engram_s0.file_off == 4096 + W_BYTES && idx->globals.engram_s0.byte_len == S_BYTES,
          "engram_s0 offset/len mismatch");

    // Batch of 100 row requests with 20 duplicates and 80 unique rows (>64 tests multi-wave + dedup)
    uint32_t batch[100];
    for (int i = 0; i < 40; i++)  batch[i] = (uint32_t)((i * 11 + 3) % NROWS);
    for (int i = 40; i < 60; i++) batch[i] = batch[i - 40]; // 20 in-wave duplicates
    for (int i = 60; i < 100; i++) batch[i] = (uint32_t)(((i - 20) * 11 + 3) % NROWS);

    uint8_t out_w[100 * 256], out_s[100 * 8];
    for (int mode = 0; mode < 2; mode++) {
        uint64_t csz = engram_cache_meta_size(256, 256, 8);
        void *cmem = calloc(1, csz);
        EngramRowCache cache;
        CHECK(engram_cache_init(&cache, cmem, csz, 256, 256, 8) == 0, "cache init failed");

        EngramTableCfg cfg = {
            .path = spath,
            .rows = NROWS,
            .w_off = idx->globals.engram_w0.file_off,
            .s_off = idx->globals.engram_s0.file_off,
            .cache = &cache,
            .w_row = 256,
            .sdim = 8,
            .use_uring = (mode == 0) ? 1u : 0u,
            .use_odirect = 1u,
        };
        EngramTable tab;
        int32_t orc = engram_table_open(&tab, &cfg);
        CHECK(orc == 0, "engram_table_open mode=%d failed: %d (fd=%d od=%u)", mode, orc, tab.fd, tab.odirect);

        memset(out_w, 0, sizeof(out_w));
        memset(out_s, 0, sizeof(out_s));
        int32_t rrc = engram_table_read_rows(&tab, batch, 100, out_w, out_s);
        CHECK(rrc == 0, "engram_table_read_rows cold mode=%d failed: %d", mode, rrc);
        for (int i = 0; i < 100; i++) {
            for (uint32_t c = 0; c < 256; c++) {
                CHECK(out_w[i * 256 + c] == synth_w_byte(batch[i], c),
                      "mode=%d cold w mismatch at pos=%d row=%u col=%u", mode, i, batch[i], c);
            }
            for (uint32_t c = 0; c < 8; c++) {
                CHECK(out_s[i * 8 + c] == synth_s_byte(batch[i], c),
                      "mode=%d cold s mismatch at pos=%d row=%u col=%u", mode, i, batch[i], c);
            }
        }
        uint64_t cold_reads = tab.ssd_reads;
        CHECK(cold_reads == 160, "expected 80 unique rows * 2 = 160 SSD reads (dedup), got %" PRIu64, cold_reads);

        // Second identical read must hit RowCache with 0 new SSD reads
        memset(out_w, 0, sizeof(out_w));
        memset(out_s, 0, sizeof(out_s));
        CHECK(engram_table_read_rows(&tab, batch, 100, out_w, out_s) == 0, "warm read failed");
        CHECK(tab.ssd_reads == cold_reads, "warm read triggered SSD I/O!");
        for (int i = 0; i < 100; i++) {
            for (uint32_t c = 0; c < 256; c++) {
                CHECK(out_w[i * 256 + c] == synth_w_byte(batch[i], c), "warm w mismatch");
            }
            for (uint32_t c = 0; c < 8; c++) {
                CHECK(out_s[i * 8 + c] == synth_s_byte(batch[i], c), "warm s mismatch");
            }
        }
        printf("[PASS] test_engram_cache_and_io mode=%s (odirect=%u uring=%u ssd_reads=%" PRIu64 " cache_hits=%" PRIu64 ")\n",
               mode == 0 ? "io_uring" : "pread64", tab.odirect, tab.uring_active, tab.ssd_reads, cache.hits);
        engram_table_close(&tab);
        free(cmem);
    }

    // 3c. Async submit+reap parity test vs synchronous engram_table_read_rows (io_uring & pread64)
    uint8_t ref_w[100 * 256], ref_s[100 * 8];
    uint8_t async_w[100 * 256], async_s[100 * 8];
    {
        EngramTableCfg ref_cfg = {
            .path = spath, .rows = NROWS,
            .w_off = idx->globals.engram_w0.file_off,
            .s_off = idx->globals.engram_s0.file_off,
            .cache = NULL, .w_row = 256, .sdim = 8,
            .use_uring = 1u, .use_odirect = 1u,
        };
        EngramTable rtab;
        CHECK(engram_table_open(&rtab, &ref_cfg) == 0, "async ref open failed");
        CHECK(engram_table_read_rows(&rtab, batch, 100, ref_w, ref_s) == 0, "async ref read failed");
        engram_table_close(&rtab);
    }

    for (int mode = 0; mode < 2; mode++) {
        uint64_t csz = engram_cache_meta_size(256, 256, 8);
        void *cmem = calloc(1, csz);
        EngramRowCache cache;
        CHECK(engram_cache_init(&cache, cmem, csz, 256, 256, 8) == 0, "async cache init failed");

        EngramTableCfg cfg = {
            .path = spath, .rows = NROWS,
            .w_off = idx->globals.engram_w0.file_off,
            .s_off = idx->globals.engram_s0.file_off,
            .cache = &cache, .w_row = 256, .sdim = 8,
            .use_uring = (mode == 0) ? 1u : 0u,
            .use_odirect = 1u,
        };
        EngramTable tab;
        CHECK(engram_table_open(&tab, &cfg) == 0, "async table open mode=%d failed", mode);

        // Cold single-wave 24-row decode batch (standard decode size)
        memset(async_w, 0, sizeof(async_w));
        memset(async_s, 0, sizeof(async_s));
        int32_t pend24 = engram_table_submit_async(&tab, batch, 24, async_w, async_s);
        CHECK(pend24 > 0, "async submit 24-row expected pending > 0, got %d", pend24);
        CHECK(engram_table_reap_async(&tab) == 0, "async reap 24-row failed");
        CHECK(memcmp(async_w, ref_w, 24 * 256) == 0 && memcmp(async_s, ref_s, 24 * 8) == 0,
              "async 24-row bit-exact parity mismatch mode=%d", mode);

        // Cold + partial-hit multi-wave 100-row batch (80 unique rows > 64)
        memset(async_w, 0, sizeof(async_w));
        memset(async_s, 0, sizeof(async_s));
        int32_t pend100 = engram_table_submit_async(&tab, batch, 100, async_w, async_s);
        CHECK(pend100 > 0, "async submit 100-row expected pending > 0, got %d", pend100);
        CHECK(engram_table_reap_async(&tab) == 0, "async reap 100-row failed");
        CHECK(memcmp(async_w, ref_w, sizeof(ref_w)) == 0 && memcmp(async_s, ref_s, sizeof(ref_s)) == 0,
              "async 100-row bit-exact parity mismatch mode=%d", mode);

        // Warm 100% cache hit: submit returns 0 immediately, reap is a no-op, 0 new SSD reads
        uint64_t reads_before = tab.ssd_reads;
        memset(async_w, 0, sizeof(async_w));
        memset(async_s, 0, sizeof(async_s));
        int32_t pend_warm = engram_table_submit_async(&tab, batch, 100, async_w, async_s);
        CHECK(pend_warm == 0, "async warm submit expected 0 pending, got %d", pend_warm);
        CHECK(engram_table_reap_async(&tab) == 0, "async warm reap failed");
        CHECK(tab.ssd_reads == reads_before, "async warm triggered SSD I/O");
        CHECK(memcmp(async_w, ref_w, sizeof(ref_w)) == 0 && memcmp(async_s, ref_s, sizeof(ref_s)) == 0,
              "async warm bit-exact parity mismatch mode=%d", mode);

        printf("[PASS] test_engram_async_parity mode=%s (uring=%u pend24=%d pend100=%d ssd_reads=%" PRIu64 ")\n",
               mode == 0 ? "io_uring" : "pread64", tab.uring_active, pend24, pend100, tab.ssd_reads);
        engram_table_close(&tab);
        free(cmem);
    }

    unlink(spath);
    free(idx);
}

// ============================================================================
// Test 4: Real DeepSeek-V4.1 STQ pack scan & memory budget breakdown
// ============================================================================
static void test_real_pack(const char *pack_dir) {
    Dsv41PackIndex *idx = calloc(1, sizeof(Dsv41PackIndex));
    WsRecDesc *descs = calloc(15360, sizeof(WsRecDesc));
    uint16_t *fidx = calloc(15360, sizeof(uint16_t));
    uint32_t *rflags = calloc(15360, sizeof(uint32_t));
    CHECK(idx && descs && fidx && rflags, "oom");

    int32_t rc = dsv41_scan_pack_dir(idx, pack_dir, descs, fidx, rflags);
    CHECK(rc == 0, "dsv41_scan_pack_dir(%s) failed: %d (last_err=%d)", pack_dir, rc, idx->last_err);

    int n_trunk = 0, n_exp = 0;
    for (int l = 0; l < 40; l++) {
        if ((idx->loaded_trunk_mask >> l) & 1ULL) n_trunk++;
        if ((idx->loaded_expert_mask >> l) & 1ULL) n_exp++;
    }

    printf("\n=== DeepSeek-V4.1 STQ Pack Scan: %s ===\n", pack_dir);
    printf("  globals_loaded     : %u (embed=%u-bit g%u, lm_head rate_n=%u [%ux%u])\n",
           idx->globals.globals_loaded, idx->globals.embed_bits, idx->globals.embed_group_size,
           idx->globals.lm_head.rate_n, idx->globals.lm_head.in_dim, idx->globals.lm_head.out_dim);
    printf("  trunk_shards       : %d / 40 (mask=0x%010" PRIx64 ")\n", n_trunk, idx->loaded_trunk_mask);
    printf("  expert_shards      : %d / 40 (mask=0x%010" PRIx64 ")\n", n_exp, idx->loaded_expert_mask);
    printf("  engram_shards      : mask=0x%x (L1 rows=%u, L14 rows=%u)\n",
           idx->globals.engram_loaded_mask, idx->globals.engram_w0.dim0, idx->globals.engram_w1.dim0);
    printf("  dspark_mtp_shards  : trunk_mask=0x%x (%.2f MiB), expert_mask=0x%x (%.2f GiB)\n",
           idx->dspark.loaded_mtp_trunk_mask,
           (double)idx->dspark.total_mtp_trunk_bytes / (1024.0 * 1024.0),
           idx->dspark.loaded_mtp_expert_mask,
           (double)idx->dspark.total_mtp_expert_bytes / (1024.0 * 1024.0 * 1024.0));
    if (idx->dspark.loaded_mtp_trunk_mask == 7 && idx->dspark.loaded_mtp_expert_mask == 7) {
        CHECK(idx->dspark.main_proj.in_dim == 15360 && idx->dspark.main_proj.out_dim == 5120 &&
              idx->dspark.main_proj.rate_n == 64, "bad dspark main_proj");
        CHECK(idx->dspark.markov_embed.dim0 == 129280 && idx->dspark.markov_embed.dim1 == 256,
              "bad dspark markov_embed");
        CHECK(idx->dspark.markov_head.dim0 == 129280 && idx->dspark.markov_head.dim1 == 256,
              "bad dspark markov_head");
        for (int s = 0; s < 3; s++) {
            Dsv41RateGroup *rg = &idx->dspark.stages[s].rate_groups[0];
            CHECK(rg->expert_count == 128 && rg->n_gate == 32 && rg->n_up == 32 && rg->n_dn == 32,
                  "bad dspark stage %d rate group", s);
            CHECK(rg->gate_tr_len == 377487360ULL && rg->up_tr_len == 377487360ULL &&
                  rg->dn_tr_len == 377487360ULL, "bad dspark stage %d trellis len", s);
        }
    }
    printf("  __pad__ skipped    : %u\n", idx->n_pads_skipped);
    printf("  vision skipped     : %u tensors (%.2f MiB)\n",
           idx->globals.vision_skipped_count, (double)idx->globals.vision_skipped_bytes / (1024.0 * 1024.0));
    printf("  WsRecDesc built    : %u / 15360\n", idx->n_records_built);

    // Collect all built per-expert record sizes for median calculation
    uint32_t *rec_sizes = malloc(15360 * sizeof(uint32_t));
    uint32_t nr = 0;
    for (int l = 0; l < 40; l++) {
        if (!((idx->loaded_expert_mask >> l) & 1ULL)) continue;
        Dsv41Layer *ly = &idx->layers[l];
        CHECK(ly->total_experts == 384, "L%d total_experts=%u != 384", l, ly->total_experts);
        for (int e = 0; e < 384; e++) {
            uint32_t rid = (uint32_t)(l * 384 + e);
            WsRecDesc *d = &descs[rid];
            CHECK(fidx[rid] == (uint16_t)l, "rec %u file_idx=%u != %d", rid, fidx[rid], l);
            CHECK(d->seg_len[0] > 0 && d->seg_len[1] > 0 && d->seg_len[2] > 0 && d->seg_len[3] == 0,
                  "rec %u bad seg_len", rid);
            CHECK(d->seg_dst_off[0] == 0 && d->seg_dst_off[1] == d->seg_len[0] &&
                  d->seg_dst_off[2] == d->seg_len[0] + d->seg_len[1], "rec %u bad dst_off", rid);
            rec_sizes[nr++] = d->seg_len[0] + d->seg_len[1] + d->seg_len[2];
        }
    }
    uint32_t med_rec = 0;
    if (nr > 0) {
        qsort(rec_sizes, nr, sizeof(uint32_t), cmp_u32);
        med_rec = rec_sizes[nr / 2];
    }

    printf("\n--- Memory Budget Breakdown (loaded shards) ---\n");
    printf("  Resident globals (text) : %" PRIu64 " B (%.2f MiB)\n",
           idx->globals.globals_bytes, (double)idx->globals.globals_bytes / (1024.0 * 1024.0));
    printf("  Resident trunk total    : %" PRIu64 " B (%.2f MiB, globals + %d trunk layers)\n",
           idx->total_trunk_bytes, (double)idx->total_trunk_bytes / (1024.0 * 1024.0), n_trunk);
    printf("  Resident suh+svh scales : %" PRIu64 " B (%.2f MiB across %d layers, avg %.2f MiB/layer)\n",
           idx->total_scale_bytes, (double)idx->total_scale_bytes / (1024.0 * 1024.0),
           n_exp, n_exp ? (double)idx->total_scale_bytes / (1024.0 * 1024.0 * n_exp) : 0.0);
    printf("  Streamed trellis_pm     : %" PRIu64 " B (%.3f GiB across %d layers, avg %.3f GiB/layer)\n",
           idx->total_trellis_bytes, (double)idx->total_trellis_bytes / (1024.0 * 1024.0 * 1024.0),
           n_exp, n_exp ? (double)idx->total_trellis_bytes / (1024.0 * 1024.0 * 1024.0 * n_exp) : 0.0);
    if (nr > 0) {
        printf("  Per-expert record bytes : min=%u (%.2f MiB), median=%u (%.2f MiB), max=%u (%.2f MiB)\n",
               idx->min_rec_bytes, (double)idx->min_rec_bytes / (1024.0 * 1024.0),
               med_rec, (double)med_rec / (1024.0 * 1024.0),
               idx->max_rec_bytes, (double)idx->max_rec_bytes / (1024.0 * 1024.0));
        printf("  Group trellis_pm align  : %" PRIu64 "/%" PRIu64 " (%.2f%%) 4K, %" PRIu64 "/%" PRIu64 " (%.2f%%) 16K\n",
               idx->group_trellis_4k, idx->group_trellis_total,
               100.0 * (double)idx->group_trellis_4k / (double)idx->group_trellis_total,
               idx->group_trellis_16k, idx->group_trellis_total,
               100.0 * (double)idx->group_trellis_16k / (double)idx->group_trellis_total);
        printf("  Expert span alignment   : %" PRIu64 "/%" PRIu64 " (%.2f%%) 4K, %" PRIu64 "/%" PRIu64 " (%.2f%%) 16K\n",
               idx->trellis_spans_4k, idx->trellis_spans_total,
               100.0 * (double)idx->trellis_spans_4k / (double)idx->trellis_spans_total,
               idx->trellis_spans_16k, idx->trellis_spans_total,
               100.0 * (double)idx->trellis_spans_16k / (double)idx->trellis_spans_total);
    }

    // Print per-layer rate group summary for first few loaded layers
    int shown = 0;
    for (int l = 0; l < 40 && shown < 5; l++) {
        if (!((idx->loaded_expert_mask >> l) & 1ULL)) continue;
        Dsv41Layer *ly = &idx->layers[l];
        printf("  Layer %02d (%u groups, trellis=%.2f MiB, suh+svh=%.2f MiB):",
               l, ly->n_rate_groups, (double)ly->trellis_bytes / (1024.0 * 1024.0),
               (double)ly->scale_bytes / (1024.0 * 1024.0));
        for (uint32_t g = 0; g < ly->n_rate_groups; g++) {
            Dsv41RateGroup *rg = &ly->rate_groups[g];
            printf(" g%u[%u:(%u,%u,%u)]", g, rg->expert_count, rg->n_gate, rg->n_up, rg->n_dn);
        }
        printf("\n");
        shown++;
    }

    // If real Engram shard 00047 is present and has rows 0..15 + scales, verify live O_DIRECT read
    if (idx->globals.engram_loaded_mask & 1) {
        char epath[512];
        snprintf(epath, sizeof(epath), "%s/engram-model-00047-of-00048.safetensors", pack_dir);
        struct stat st;
        if (stat(epath, &st) == 0 && (uint64_t)st.st_size >= idx->globals.engram_s0.file_off + 128) {
            EngramTableCfg ecfg = {
                .path = epath,
                .rows = idx->globals.engram_w0.dim0,
                .w_off = idx->globals.engram_w0.file_off,
                .s_off = idx->globals.engram_s0.file_off,
                .cache = NULL,
                .w_row = 256,
                .sdim = 8,
                .use_uring = 1,
                .use_odirect = 1,
            };
            EngramTable etab;
            CHECK(engram_table_open(&etab, &ecfg) == 0, "open real engram-00047 failed");
            uint32_t rids[4] = { 0, 1, 7, 15 };
            uint8_t ew[4 * 256], es[4 * 8], refw[256], refs[8];
            CHECK(engram_table_read_rows(&etab, rids, 4, ew, es) == 0, "read real engram-00047 failed");
            int rfd = open(epath, O_RDONLY);
            CHECK(rfd >= 0, "open ref fd failed");
            for (int i = 0; i < 4; i++) {
                CHECK(pread(rfd, refw, 256, (off_t)(ecfg.w_off + (uint64_t)rids[i] * 256)) == 256, "ref pread w");
                CHECK(pread(rfd, refs, 8, (off_t)(ecfg.s_off + (uint64_t)rids[i] * 8)) == 8, "ref pread s");
                CHECK(memcmp(&ew[i * 256], refw, 256) == 0 && memcmp(&es[i * 8], refs, 8) == 0,
                      "real engram row %u mismatch!", rids[i]);
            }
            close(rfd);
            engram_table_close(&etab);
            printf("[PASS] real engram-model-00047 O_DIRECT+io_uring read verified bit-for-bit!\n");
        }
    }

    free(rec_sizes);
    free(rflags);
    free(fidx);
    free(descs);
    free(idx);
    printf("[PASS] test_real_pack\n");
}

static void test_real_token_map(const char *path) {
    struct stat st;
    CHECK(stat(path, &st) == 0 && st.st_size > 0, "stat %s failed", path);
    uint8_t *raw = malloc((size_t)st.st_size);
    uint32_t *map = malloc(129280 * sizeof(uint32_t));
    CHECK(raw && map, "oom");
    int fd = open(path, O_RDONLY);
    CHECK(fd >= 0, "open %s failed", path);
    ssize_t rd = read(fd, raw, (size_t)st.st_size);
    close(fd);
    CHECK(rd == st.st_size, "short read on %s", path);

    int32_t comp_n = engram_unpack_token_map(map, raw, (uint64_t)st.st_size, 129280);
    CHECK(comp_n == 99092, "expected 99092 compressed ids, got %d", comp_n);
    const uint32_t the_ids[6] = { 1805, 671, 270, 455, 20852, 6367 };
    for (int i = 0; i < 6; i++) {
        CHECK(map[the_ids[i]] == 237, "map[%u]=%u != 237", the_ids[i], map[the_ids[i]]);
    }
    CHECK(map[2] == 2 && map[129279] == 99091, "pad/tail token map mismatch");
    free(map);
    free(raw);
    printf("[PASS] test_real_token_map (%s: 129280 -> 99092 verified)\n", path);
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--dump-shard") == 0) {
        StShardInfo info;
        int32_t rc = st_parse_shard_header(argv[2], 0, dump_cb, NULL, &info);
        if (rc != 0) {
            fprintf(stderr, "st_parse_shard_header(%s) failed: %d\n", argv[2], rc);
            return 1;
        }
        return 0;
    }

    test_synthetic_safetensors();
    test_engram_hash_golden();
    test_engram_cache_and_io();

    const char *tmap = getenv("DSV41_TOKEN_MAP_BIN");
    if (tmap && tmap[0]) {
        test_real_token_map(tmap);
    }

    const char *pack_dir = (argc >= 2) ? argv[1] : getenv("DSV41_PACK_DIR");
    if (pack_dir && pack_dir[0]) {
        test_real_pack(pack_dir);
    }
    return 0;
}
