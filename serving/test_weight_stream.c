/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 *
 * serving/test_weight_stream.c
 * Exhaustive CPU + real Linux io_uring / O_DIRECT tests for serving/weight_stream.asm:
 *   1. Mode 1 (WS_MODE_RAM_TO_VRAM): System RAM (Pool B) -> GPU VRAM (Pool A)
 *      - LFU-2 admission + zero-copy direct GTT fallback on cold 1-shot misses
 *      - FORCE_VRAM promotion + LRU eviction under VRAM pressure
 *      - Pin safety: pinned VRAM slots are never evicted; unpinned slots are
 *      - Deduplicated rec_ids inside one batch
 *   2. Mode 2 (WS_MODE_SSD_TO_RAM_TO_VRAM): SSD -> System RAM (Pool B) -> GPU VRAM (Pool A)
 *      - Real Linux io_uring batched reads (and pread64 fallback)
 *      - O_DIRECT 4 KiB-aligned 1-segment packed bank reads
 *      - 2-segment zero-repack GGUF-style reads (seg0=gu, seg1=dn)
 *      - Async H2D copy queue with delayed completion + Pool B source pin safety
 *      - Byte-for-byte integrity across Pool B and Pool A after heavy thrashing
 *   3. Mode 3 (WS_MODE_SSD_TO_UNIFIED): SSD -> Unified RAM (Pool B, Pool A bypassed)
 *      - Real io_uring + O_DIRECT streaming into unified pool
 *      - Zero H2D copies, Pool A disabled, exact ptr_table updates, LRU eviction
 */
#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define WS_MODE_RAM_TO_VRAM         1u
#define WS_MODE_SSD_TO_RAM_TO_VRAM  2u
#define WS_MODE_SSD_TO_UNIFIED      3u

#define WS_SLOT_EMPTY               0u
#define WS_SLOT_LOADING             1u
#define WS_SLOT_READY               2u

#define WS_FLAG_ALLOW_DIRECT_GTT    1u
#define WS_FLAG_FORCE_VRAM          2u
#define WS_FLAG_NO_PROMOTE          4u

#define WS_CFG_ODIRECT              1u

#define WS_REC_HOST_PERMANENT       1u
#define WS_REC_ODIRECT_ALIGNED      2u
#define WS_REC_FILE_IDX_SHIFT       16u
#define WS_NONE                     0xFFFFFFFFu

typedef struct {
    uint64_t seg_off[4];
    uint32_t seg_len[4];
    uint32_t seg_dst_off[4];
} WsRecDesc;

typedef struct {
    uint64_t live_va;
    uint32_t host_slot;
    uint32_t vram_slot;
    uint32_t hits;
    uint32_t batch_pins;
    uint32_t flags;
    uint32_t total_bytes;
} WsRecState;

typedef struct {
    uint32_t rec_id;
    uint32_t state;
    uint32_t pin_cnt;
    uint32_t lru_prev;
    uint32_t lru_next;
    uint32_t io_pending;
    uint64_t ticket;
} WsSlot;

typedef struct {
    WsSlot  *slots;
    uint64_t arena_cpu;
    uint64_t arena_gpu;
    uint64_t slot_bytes;
    uint32_t num_slots;
    uint32_t free_next;
    uint32_t lru_head;
    uint32_t lru_tail;
    uint32_t ready_cnt;
    uint32_t loading_cnt;
    uint64_t evictions;
} WsPool;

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

typedef struct {
    uint32_t mode;
    uint32_t n_records;
    uint32_t promote_thresh;
    int32_t  ssd_fd;
    uint64_t slot_bytes;
    uint64_t host_arena_cpu;
    uint64_t host_arena_gpu;
    uint32_t n_host_slots;
    uint32_t n_vram_slots;
    uint64_t vram_arena_gpu;
    void    *meta_mem;
    uint64_t meta_bytes;
    uint64_t *ptr_table_gpu;
    void    *copy_ctx;
    uint64_t (*copy_submit)(void *ctx, uint64_t src_va, uint64_t dst_va, uint64_t bytes);
    uint64_t (*copy_done)(void *ctx);
    void     (*copy_flush)(void *ctx);
    uint32_t use_uring;
    uint32_t num_files;
    const int32_t *file_fds;
    uint32_t cfg_flags;
    uint32_t _pad_end;
    uint64_t _reserved;
} WsConfig;

typedef struct {
    uint32_t    mode, n_records, promote_thresh;
    int32_t     ssd_fd;
    uint64_t    slot_bytes;
    WsRecDesc  *descs;
    WsRecState *recs;
    uint64_t   *ptr_table;
    void       *copy_ctx;
    void       *copy_submit, *copy_done, *copy_flush;
    WsPool      pool_host;
    WsPool      pool_vram;
    WsStats     stats;
    int32_t     uring_fd;
    uint32_t    uring_sq_entries, uring_cq_entries, uring_inflight;
    void       *uring_sq_ring;
    uint64_t    uring_sq_ring_sz;
    void       *uring_sqes;
    uint64_t    uring_sqes_sz;
    uint32_t   *uring_sq_head, *uring_sq_tail;
    uint32_t    uring_sq_mask, uring_cq_mask;
    uint32_t   *uring_sq_array;
    uint32_t   *uring_cq_head, *uring_cq_tail;
    void       *uring_cqes;
    void       *uring_cq_ring;
    uint64_t    uring_cq_ring_sz;
    uint32_t    uring_pending_sq;
    uint32_t    num_files;
    const int32_t *file_fds;
    uint32_t    cfg_flags;
    uint32_t    odirect;
    void       *bounce_buf;
    uint64_t    bounce_sz;
} WsEngine;

_Static_assert(sizeof(WsRecDesc) == 64, "WsRecDesc");
_Static_assert(sizeof(WsRecState) == 32, "WsRecState");
_Static_assert(sizeof(WsSlot) == 32, "WsSlot");
_Static_assert(sizeof(WsPool) == 64, "WsPool");
_Static_assert(sizeof(WsStats) == 96, "WsStats");
_Static_assert(sizeof(WsConfig) == 144, "WsConfig");
_Static_assert(sizeof(WsEngine) == 464, "WsEngine");

extern uint64_t ws_meta_size(uint32_t n_records, uint32_t n_host_slots, uint32_t n_vram_slots);
extern int32_t  ws_init(WsEngine *ws, const WsConfig *cfg);
extern void     ws_destroy(WsEngine *ws);
extern int32_t  ws_set_rec(WsEngine *ws, uint32_t rec_id, const WsRecDesc *desc);
extern int32_t  ws_set_rec_file(WsEngine *ws, uint32_t rec_id, uint32_t file_idx);
extern int32_t  ws_preload_host(WsEngine *ws, uint32_t rec_id, uint32_t host_slot);
extern uint32_t ws_poll(WsEngine *ws);
extern int32_t  ws_prefetch_batch(WsEngine *ws, const uint32_t *rec_ids, uint32_t count, uint32_t flags);
extern int32_t  ws_wait_batch(WsEngine *ws, const uint32_t *rec_ids, uint32_t count, uint32_t flags, uint64_t *out_vas);
extern void     ws_unpin_batch(WsEngine *ws, const uint32_t *rec_ids, uint32_t count);
extern void     ws_get_stats(const WsEngine *ws, WsStats *out);

/* --- Mock async GPU copy queue (Pool B GTT -> Pool A VRAM) --- */
typedef struct {
    uint64_t src, dst, bytes, ticket;
} CopyJob;

typedef struct {
    CopyJob  jobs[256];
    uint32_t head, tail;
    uint64_t next_ticket;
    uint64_t done_ticket;
    uint32_t flushes;
    int      defer_until_flush;
    uint64_t last_bytes;
    uint64_t total_bytes_submitted;
    uint64_t submitted_sizes[64];
    uint32_t submitted_count;
} MockCopyQ;

static uint64_t mock_copy_submit(void *ctx, uint64_t src_va, uint64_t dst_va, uint64_t bytes) {
    MockCopyQ *q = (MockCopyQ *)ctx;
    uint32_t next_tail = (q->tail + 1u) & 255u;
    if (next_tail == q->head) return 0;
    uint64_t t = ++q->next_ticket;
    q->last_bytes = bytes;
    q->total_bytes_submitted += bytes;
    if (q->submitted_count < 64u) q->submitted_sizes[q->submitted_count++] = bytes;
    q->jobs[q->tail] = (CopyJob){src_va, dst_va, bytes, t};
    q->tail = next_tail;
    if (!q->defer_until_flush) {
        memcpy((void *)(uintptr_t)dst_va, (const void *)(uintptr_t)src_va, bytes);
        q->done_ticket = t;
        q->head = q->tail;
    }
    return t;
}

static void mock_copy_flush(void *ctx) {
    MockCopyQ *q = (MockCopyQ *)ctx;
    q->flushes++;
    while (q->head != q->tail) {
        CopyJob *j = &q->jobs[q->head];
        memcpy((void *)(uintptr_t)j->dst, (const void *)(uintptr_t)j->src, j->bytes);
        q->done_ticket = j->ticket;
        q->head = (q->head + 1u) & 255u;
    }
}

static uint64_t mock_copy_done(void *ctx) {
    MockCopyQ *q = (MockCopyQ *)ctx;
    return q->done_ticket;
}

static uint8_t pattern_byte(uint32_t rec_id, uint32_t off) {
    return (uint8_t)(((rec_id * 131u) ^ (off * 17u) ^ (off >> 7)) & 0xFFu);
}

static void fill_pattern(uint8_t *buf, uint32_t rec_id, uint32_t len) {
    for (uint32_t i = 0; i < len; i++) buf[i] = pattern_byte(rec_id, i);
}

static void verify_pattern(const uint8_t *buf, uint32_t rec_id, uint32_t len) {
    for (uint32_t i = 0; i < len; i++) {
        uint8_t exp = pattern_byte(rec_id, i);
        if (buf[i] != exp) {
            fprintf(stderr, "MISMATCH rec=%u off=%u got=0x%02x exp=0x%02x\n", rec_id, i, buf[i], exp);
            abort();
        }
    }
}

/* ============================================================================
 * Test 1: Mode 1 (WS_MODE_RAM_TO_VRAM) - System RAM (Pool B) -> GPU VRAM (Pool A)
 * ============================================================================ */
static void test_mode1_ram_to_vram(void) {
    const uint32_t N_REC = 16, N_HOST = 16, N_VRAM = 4;
    const uint64_t SLOT_B = 4096;
    uint8_t *host_arena = aligned_alloc(4096, N_HOST * SLOT_B);
    uint8_t *vram_arena = aligned_alloc(4096, N_VRAM * SLOT_B);
    uint64_t ptr_tbl[16] = {0};
    uint64_t meta_sz = ws_meta_size(N_REC, N_HOST, N_VRAM);
    void *meta = calloc(1, meta_sz);
    MockCopyQ cq = { .defer_until_flush = 1 };

    WsConfig cfg = {
        .mode = WS_MODE_RAM_TO_VRAM,
        .n_records = N_REC,
        .promote_thresh = 2,
        .ssd_fd = -1,
        .slot_bytes = SLOT_B,
        .host_arena_cpu = (uint64_t)(uintptr_t)host_arena,
        .host_arena_gpu = (uint64_t)(uintptr_t)host_arena,
        .n_host_slots = N_HOST,
        .n_vram_slots = N_VRAM,
        .vram_arena_gpu = (uint64_t)(uintptr_t)vram_arena,
        .meta_mem = meta,
        .meta_bytes = meta_sz,
        .ptr_table_gpu = ptr_tbl,
        .copy_ctx = &cq,
        .copy_submit = mock_copy_submit,
        .copy_done = mock_copy_done,
        .copy_flush = mock_copy_flush,
        .use_uring = 0,
    };

    WsEngine ws;
    assert(ws_init(&ws, &cfg) == 0);

    /* Preload all 16 records into System RAM (Pool B) */
    for (uint32_t r = 0; r < N_REC; r++) {
        WsRecDesc d = { .seg_off = {0}, .seg_len = {(uint32_t)SLOT_B}, .seg_dst_off = {0} };
        assert(ws_set_rec(&ws, r, &d) == 0);
        fill_pattern(host_arena + r * SLOT_B, r, (uint32_t)SLOT_B);
        assert(ws_preload_host(&ws, r, r) == 0);
        assert(ptr_tbl[r] == (uint64_t)(uintptr_t)(host_arena + r * SLOT_B));
    }

    /* 1st touch with ALLOW_DIRECT_GTT (hits=1 < promote_thresh=2): served directly from Pool B GTT. */
    uint32_t b1[3] = { 0, 1, 0 }; /* duplicate 0 tests dedup */
    uint64_t vas[4] = {0};
    assert(ws_prefetch_batch(&ws, b1, 3, WS_FLAG_ALLOW_DIRECT_GTT) == 0);
    assert(ws_wait_batch(&ws, b1, 3, WS_FLAG_ALLOW_DIRECT_GTT, vas) == 0);
    assert(vas[0] == (uint64_t)(uintptr_t)(host_arena + 0 * SLOT_B));
    assert(vas[1] == (uint64_t)(uintptr_t)(host_arena + 1 * SLOT_B));
    assert(vas[2] == vas[0]);
    WsStats st;
    ws_get_stats(&ws, &st);
    assert(st.direct_gtt_reads == 2);
    assert(st.h2d_copies == 0);
    ws_unpin_batch(&ws, b1, 3);
    assert(ws.recs[0].batch_pins == 0 && ws.pool_host.slots[0].pin_cnt == 0);

    /* 2nd touch of 0,1 (hits==2 == promote_thresh): promotes Pool B -> Pool A VRAM. */
    uint32_t b2[2] = { 0, 1 };
    assert(ws_prefetch_batch(&ws, b2, 2, WS_FLAG_ALLOW_DIRECT_GTT) == 0);
    assert(ws_wait_batch(&ws, b2, 2, WS_FLAG_ALLOW_DIRECT_GTT, vas) == 0);
    assert(vas[0] >= (uint64_t)(uintptr_t)vram_arena && vas[0] < (uint64_t)(uintptr_t)(vram_arena + N_VRAM * SLOT_B));
    assert(vas[1] >= (uint64_t)(uintptr_t)vram_arena && vas[1] < (uint64_t)(uintptr_t)(vram_arena + N_VRAM * SLOT_B));
    assert(ptr_tbl[0] == vas[0] && ptr_tbl[1] == vas[1]);
    verify_pattern((const uint8_t *)(uintptr_t)vas[0], 0, (uint32_t)SLOT_B);
    verify_pattern((const uint8_t *)(uintptr_t)vas[1], 1, (uint32_t)SLOT_B);
    /* Pool B source slots must have pin_cnt == 0 now that H2D finished */
    assert(ws.pool_host.slots[0].pin_cnt == 0 && ws.pool_host.slots[1].pin_cnt == 0);
    ws_unpin_batch(&ws, b2, 2);

    /* Fill remaining 2 VRAM slots + force 6 evictions with FORCE_VRAM while keeping rec 0 pinned */
    uint32_t pin0[1] = { 0 };
    assert(ws_prefetch_batch(&ws, pin0, 1, WS_FLAG_FORCE_VRAM) == 0);
    assert(ws_wait_batch(&ws, pin0, 1, WS_FLAG_FORCE_VRAM, vas) == 0);
    uint64_t rec0_vram = vas[0];

    for (uint32_t r = 2; r < 10; r++) {
        uint32_t one[1] = { r };
        assert(ws_prefetch_batch(&ws, one, 1, WS_FLAG_FORCE_VRAM) == 0);
        assert(ws_wait_batch(&ws, one, 1, WS_FLAG_FORCE_VRAM, vas) == 0);
        verify_pattern((const uint8_t *)(uintptr_t)vas[0], r, (uint32_t)SLOT_B);
        /* Pinned rec 0 must never be evicted from Pool A */
        assert(ws.recs[0].live_va == rec0_vram);
        ws_unpin_batch(&ws, one, 1);
    }
    ws_unpin_batch(&ws, pin0, 1);

    ws_get_stats(&ws, &st);
    assert(st.vram_hits >= 1);
    assert(st.vram_evictions == 6);
    assert(st.host_evictions == 0);
    assert(st.ssd_reads == 0);

    ws_destroy(&ws);
    free(meta);
    free(vram_arena);
    free(host_arena);
    printf("PASS: test_mode1_ram_to_vram (hits=%lu evict=%lu h2d=%lu direct_gtt=%lu)\n",
           st.vram_hits, st.vram_evictions, st.h2d_copies, st.direct_gtt_reads);
}

/* ============================================================================
 * Test 2: Mode 2 (WS_MODE_SSD_TO_RAM_TO_VRAM) - SSD -> Pool B -> Pool A
 * Tests both io_uring + O_DIRECT (1-seg packed) and 2-seg GGUF + pread64 fallback
 * ============================================================================ */
static void run_mode2(int use_uring, int n_segs) {
    const uint32_t N_REC = 24, N_HOST = 6, N_VRAM = 3;
    const uint64_t SLOT_B = 16384; /* 4 x 4096 B for 1..4 segment tests */
    char tmpl[] = "/tmp/ws_test_m2_XXXXXX";
    int fd_w = mkstemp(tmpl);
    assert(fd_w >= 0);

    uint8_t *file_buf = aligned_alloc(4096, N_REC * SLOT_B);
    memset(file_buf, 0, N_REC * SLOT_B);
    WsRecDesc descs[24];
    memset(descs, 0, sizeof(descs));
    uint32_t seg_sz = (uint32_t)(SLOT_B / (uint64_t)n_segs);
    for (uint32_t r = 0; r < N_REC; r++) {
        uint8_t rec_data[16384];
        fill_pattern(rec_data, r + 100u, (uint32_t)SLOT_B);
        for (int s = 0; s < n_segs; s++) {
            uint64_t foff = (uint64_t)((uint32_t)s * N_REC + r) * (uint64_t)seg_sz;
            uint32_t doff = (uint32_t)s * seg_sz;
            memcpy(file_buf + foff, rec_data + doff, seg_sz);
            descs[r].seg_off[s] = foff;
            descs[r].seg_len[s] = seg_sz;
            descs[r].seg_dst_off[s] = doff;
        }
    }
    ssize_t wr = write(fd_w, file_buf, N_REC * SLOT_B);
    assert(wr == (ssize_t)(N_REC * SLOT_B));
    close(fd_w);
    free(file_buf);

    int open_flags = O_RDONLY | O_DIRECT;
    int fd = open(tmpl, open_flags);
    if (fd < 0) fd = open(tmpl, O_RDONLY); /* fallback if tmpfs disallows O_DIRECT */
    assert(fd >= 0);

    uint8_t *host_arena = aligned_alloc(4096, N_HOST * SLOT_B);
    uint8_t *vram_arena = aligned_alloc(4096, N_VRAM * SLOT_B);
    uint64_t ptr_tbl[24] = {0};
    uint64_t meta_sz = ws_meta_size(N_REC, N_HOST, N_VRAM);
    void *meta = calloc(1, meta_sz);
    MockCopyQ cq = { .defer_until_flush = 1 };

    WsConfig cfg = {
        .mode = WS_MODE_SSD_TO_RAM_TO_VRAM,
        .n_records = N_REC,
        .promote_thresh = 2,
        .ssd_fd = fd,
        .slot_bytes = SLOT_B,
        .host_arena_cpu = (uint64_t)(uintptr_t)host_arena,
        .host_arena_gpu = (uint64_t)(uintptr_t)host_arena,
        .n_host_slots = N_HOST,
        .n_vram_slots = N_VRAM,
        .vram_arena_gpu = (uint64_t)(uintptr_t)vram_arena,
        .meta_mem = meta,
        .meta_bytes = meta_sz,
        .ptr_table_gpu = ptr_tbl,
        .copy_ctx = &cq,
        .copy_submit = mock_copy_submit,
        .copy_done = mock_copy_done,
        .copy_flush = mock_copy_flush,
        .use_uring = (uint32_t)use_uring,
    };

    WsEngine ws;
    assert(ws_init(&ws, &cfg) == 0);
    for (uint32_t r = 0; r < N_REC; r++) assert(ws_set_rec(&ws, r, &descs[r]) == 0);

    /* Stream 24 records in batches of 3 with FORCE_VRAM -> exercises SSD -> Pool B -> Pool A + evictions in both pools */
    for (uint32_t base = 0; base < N_REC; base += 3) {
        uint32_t batch[3] = { base, base + 1, base + 2 };
        uint64_t vas[3] = {0};
        assert(ws_prefetch_batch(&ws, batch, 3, WS_FLAG_FORCE_VRAM) == 0);
        assert(ws_wait_batch(&ws, batch, 3, WS_FLAG_FORCE_VRAM, vas) == 0);
        for (uint32_t i = 0; i < 3; i++) {
            assert(vas[i] >= (uint64_t)(uintptr_t)vram_arena &&
                   vas[i] < (uint64_t)(uintptr_t)(vram_arena + N_VRAM * SLOT_B));
            assert(ptr_tbl[batch[i]] == vas[i]);
            verify_pattern((const uint8_t *)(uintptr_t)vas[i], batch[i] + 100u, (uint32_t)SLOT_B);
        }
        ws_unpin_batch(&ws, batch, 3);
    }

    /* Re-read last 3 records -> must be 100% Pool A VRAM hits (0 SSD reads, 0 H2D copies) */
    WsStats st_before, st_after;
    ws_get_stats(&ws, &st_before);
    uint32_t tail[3] = { N_REC - 3, N_REC - 2, N_REC - 1 };
    uint64_t vas[3] = {0};
    assert(ws_prefetch_batch(&ws, tail, 3, WS_FLAG_FORCE_VRAM) == 0);
    assert(ws_wait_batch(&ws, tail, 3, WS_FLAG_FORCE_VRAM, vas) == 0);
    for (uint32_t i = 0; i < 3; i++) {
        verify_pattern((const uint8_t *)(uintptr_t)vas[i], tail[i] + 100u, (uint32_t)SLOT_B);
    }
    ws_unpin_batch(&ws, tail, 3);
    ws_get_stats(&ws, &st_after);
    assert(st_after.vram_hits == st_before.vram_hits + 3);
    assert(st_after.ssd_reads == st_before.ssd_reads);
    assert(st_after.h2d_copies == st_before.h2d_copies);
    assert(st_after.host_evictions == N_REC - N_HOST);
    assert(st_after.vram_evictions == N_REC - N_VRAM);

    /* Ensure zero leaked pins across both pools */
    for (uint32_t s = 0; s < N_HOST; s++) assert(ws.pool_host.slots[s].pin_cnt == 0);
    for (uint32_t s = 0; s < N_VRAM; s++) assert(ws.pool_vram.slots[s].pin_cnt == 0);

    ws_destroy(&ws);
    close(fd);
    unlink(tmpl);
    free(meta);
    free(vram_arena);
    free(host_arena);
    printf("PASS: test_mode2 (uring=%lu n_segs=%d ssd_reads=%lu h2d=%lu host_ev=%lu vram_ev=%lu)\n",
           st_after.uring_active, n_segs, st_after.ssd_reads, st_after.h2d_copies,
           st_after.host_evictions, st_after.vram_evictions);
}

/* ============================================================================
 * Test 3: Mode 3 (WS_MODE_SSD_TO_UNIFIED) - SSD -> Unified RAM (Pool A bypassed)
 * ============================================================================ */
static void test_mode3_ssd_to_unified(void) {
    const uint32_t N_REC = 20, N_UNIFIED = 5;
    const uint64_t SLOT_B = 4096;
    char tmpl[] = "/tmp/ws_test_m3_XXXXXX";
    int fd_w = mkstemp(tmpl);
    assert(fd_w >= 0);

    uint8_t *file_buf = aligned_alloc(4096, N_REC * SLOT_B);
    for (uint32_t r = 0; r < N_REC; r++) fill_pattern(file_buf + r * SLOT_B, r + 500u, (uint32_t)SLOT_B);
    assert(write(fd_w, file_buf, N_REC * SLOT_B) == (ssize_t)(N_REC * SLOT_B));
    close(fd_w);
    free(file_buf);

    int fd = open(tmpl, O_RDONLY | O_DIRECT);
    if (fd < 0) fd = open(tmpl, O_RDONLY);
    assert(fd >= 0);

    uint8_t *unified_arena = aligned_alloc(4096, N_UNIFIED * SLOT_B);
    uint64_t ptr_tbl[20] = {0};
    uint64_t meta_sz = ws_meta_size(N_REC, N_UNIFIED, 0);
    void *meta = calloc(1, meta_sz);

    WsConfig cfg = {
        .mode = WS_MODE_SSD_TO_UNIFIED,
        .n_records = N_REC,
        .promote_thresh = 2,
        .ssd_fd = fd,
        .slot_bytes = SLOT_B,
        .host_arena_cpu = (uint64_t)(uintptr_t)unified_arena,
        .host_arena_gpu = (uint64_t)(uintptr_t)unified_arena,
        .n_host_slots = N_UNIFIED,
        .n_vram_slots = 4, /* intentionally non-zero: must be ignored/bypassed in unified mode */
        .vram_arena_gpu = 0,
        .meta_mem = meta,
        .meta_bytes = meta_sz,
        .ptr_table_gpu = ptr_tbl,
        .copy_ctx = NULL,
        .copy_submit = NULL,
        .copy_done = NULL,
        .copy_flush = NULL,
        .use_uring = 1,
    };

    WsEngine ws;
    assert(ws_init(&ws, &cfg) == 0);
    assert(ws.pool_vram.num_slots == 0);
    for (uint32_t r = 0; r < N_REC; r++) {
        WsRecDesc d = { .seg_off = {r * SLOT_B}, .seg_len = {(uint32_t)SLOT_B}, .seg_dst_off = {0} };
        assert(ws_set_rec(&ws, r, &d) == 0);
    }

    for (uint32_t base = 0; base < N_REC; base += 4) {
        uint32_t batch[4] = { base, base + 1, base + 2, base + 3 };
        uint64_t vas[4] = {0};
        assert(ws_prefetch_batch(&ws, batch, 4, WS_FLAG_FORCE_VRAM) == 0);
        assert(ws_wait_batch(&ws, batch, 4, WS_FLAG_FORCE_VRAM, vas) == 0);
        for (uint32_t i = 0; i < 4; i++) {
            assert(vas[i] >= (uint64_t)(uintptr_t)unified_arena &&
                   vas[i] < (uint64_t)(uintptr_t)(unified_arena + N_UNIFIED * SLOT_B));
            assert(ptr_tbl[batch[i]] == vas[i]);
            verify_pattern((const uint8_t *)(uintptr_t)vas[i], batch[i] + 500u, (uint32_t)SLOT_B);
        }
        ws_unpin_batch(&ws, batch, 4);
    }

    WsStats st;
    ws_get_stats(&ws, &st);
    assert(st.h2d_copies == 0);
    assert(st.vram_hits == 0 && st.vram_misses == 0);
    assert(st.host_misses == N_REC);
    assert(st.host_evictions == N_REC - N_UNIFIED);
    for (uint32_t s = 0; s < N_UNIFIED; s++) assert(ws.pool_host.slots[s].pin_cnt == 0);

    ws_destroy(&ws);
    close(fd);
    unlink(tmpl);
    free(meta);
    free(unified_arena);
    printf("PASS: test_mode3_ssd_to_unified (uring=%lu ssd_reads=%lu unified_ev=%lu)\n",
           st.uring_active, st.ssd_reads, st.host_evictions);
}

/* ============================================================================
 * Test 4: Multi-shard streaming across 4 separate shard files (io_uring & pread64)
 * ============================================================================ */
static void test_multishard_streaming(int use_uring) {
    const uint32_t N_SHARDS = 4, REC_PER_SHARD = 6, N_REC = N_SHARDS * REC_PER_SHARD;
    const uint32_t N_HOST = 6, N_VRAM = 4;
    const uint64_t SLOT_B = 8192;
    char paths[4][64];
    int32_t fds[4];
    WsRecDesc descs[24];
    memset(descs, 0, sizeof(descs));

    for (uint32_t s = 0; s < N_SHARDS; s++) {
        snprintf(paths[s], sizeof(paths[s]), "/tmp/ws_shard_%u_XXXXXX", s);
        int fd_w = mkstemp(paths[s]);
        assert(fd_w >= 0);
        uint8_t *buf = aligned_alloc(4096, REC_PER_SHARD * SLOT_B);
        assert(buf != NULL);
        memset(buf, 0, REC_PER_SHARD * SLOT_B);
        for (uint32_t k = 0; k < REC_PER_SHARD; k++) {
            uint32_t r = k * N_SHARDS + s;
            uint8_t rec_data[8192];
            fill_pattern(rec_data, r + 1000u, (uint32_t)SLOT_B);
            if ((s & 1u) == 0u) {
                /* 1-segment contiguous record */
                uint64_t foff = (uint64_t)k * SLOT_B;
                memcpy(buf + foff, rec_data, SLOT_B);
                descs[r].seg_off[0] = foff;
                descs[r].seg_len[0] = (uint32_t)SLOT_B;
                descs[r].seg_dst_off[0] = 0;
            } else {
                /* 2-segment split record (first half + second half separated in shard) */
                uint64_t foff0 = (uint64_t)k * 4096u;
                uint64_t foff1 = (uint64_t)(REC_PER_SHARD + k) * 4096u;
                memcpy(buf + foff0, rec_data, 4096u);
                memcpy(buf + foff1, rec_data + 4096u, 4096u);
                descs[r].seg_off[0] = foff0;
                descs[r].seg_len[0] = 4096u;
                descs[r].seg_dst_off[0] = 0;
                descs[r].seg_off[1] = foff1;
                descs[r].seg_len[1] = 4096u;
                descs[r].seg_dst_off[1] = 4096u;
            }
        }
        assert(write(fd_w, buf, REC_PER_SHARD * SLOT_B) == (ssize_t)(REC_PER_SHARD * SLOT_B));
        close(fd_w);
        free(buf);
        fds[s] = open(paths[s], O_RDONLY);
        assert(fds[s] >= 0);
    }

    uint8_t *host_arena = aligned_alloc(4096, N_HOST * SLOT_B);
    uint8_t *vram_arena = aligned_alloc(4096, N_VRAM * SLOT_B);
    uint64_t ptr_tbl[24] = {0};
    uint64_t meta_sz = ws_meta_size(N_REC, N_HOST, N_VRAM);
    void *meta = calloc(1, meta_sz);
    MockCopyQ cq = { .defer_until_flush = 1 };

    WsConfig cfg = {
        .mode = WS_MODE_SSD_TO_RAM_TO_VRAM,
        .n_records = N_REC,
        .promote_thresh = 2,
        .ssd_fd = -1, /* force resolution through file_fds[] */
        .slot_bytes = SLOT_B,
        .host_arena_cpu = (uint64_t)(uintptr_t)host_arena,
        .host_arena_gpu = (uint64_t)(uintptr_t)host_arena,
        .n_host_slots = N_HOST,
        .n_vram_slots = N_VRAM,
        .vram_arena_gpu = (uint64_t)(uintptr_t)vram_arena,
        .meta_mem = meta,
        .meta_bytes = meta_sz,
        .ptr_table_gpu = ptr_tbl,
        .copy_ctx = &cq,
        .copy_submit = mock_copy_submit,
        .copy_done = mock_copy_done,
        .copy_flush = mock_copy_flush,
        .use_uring = (uint32_t)use_uring,
        .num_files = N_SHARDS,
        .file_fds = fds,
    };

    WsEngine ws;
    assert(ws_init(&ws, &cfg) == 0);
    assert(ws_set_rec_file(&ws, N_REC, 0) == -1);
    assert(ws_set_rec_file(&ws, 0, 0x10000u) == -1);
    for (uint32_t r = 0; r < N_REC; r++) {
        assert(ws_set_rec(&ws, r, &descs[r]) == 0);
        assert(ws_set_rec_file(&ws, r, r % N_SHARDS) == 0);
        assert((ws.recs[r].flags >> WS_REC_FILE_IDX_SHIFT) == (r % N_SHARDS));
    }

    for (uint32_t base = 0; base < N_REC; base += 4) {
        uint32_t batch[4] = { base, base + 1, base + 2, base + 3 };
        uint64_t vas[4] = {0};
        assert(ws_prefetch_batch(&ws, batch, 4, WS_FLAG_FORCE_VRAM) == 0);
        assert(ws_wait_batch(&ws, batch, 4, WS_FLAG_FORCE_VRAM, vas) == 0);
        for (uint32_t i = 0; i < 4; i++) {
            assert(vas[i] >= (uint64_t)(uintptr_t)vram_arena &&
                   vas[i] < (uint64_t)(uintptr_t)(vram_arena + N_VRAM * SLOT_B));
            assert(ptr_tbl[batch[i]] == vas[i]);
            verify_pattern((const uint8_t *)(uintptr_t)vas[i], batch[i] + 1000u, (uint32_t)SLOT_B);
        }
        ws_unpin_batch(&ws, batch, 4);
    }

    WsStats st;
    ws_get_stats(&ws, &st);
    assert(st.host_misses == N_REC);
    assert(st.h2d_copies == N_REC);
    assert(st.ssd_reads == 12u * 1u + 12u * 2u);
    assert(st.host_evictions == N_REC - N_HOST);
    assert(st.vram_evictions == N_REC - N_VRAM);
    for (uint32_t s = 0; s < N_HOST; s++) assert(ws.pool_host.slots[s].pin_cnt == 0);
    for (uint32_t s = 0; s < N_VRAM; s++) assert(ws.pool_vram.slots[s].pin_cnt == 0);

    ws_destroy(&ws);
    for (uint32_t s = 0; s < N_SHARDS; s++) {
        close(fds[s]);
        unlink(paths[s]);
    }
    free(meta);
    free(vram_arena);
    free(host_arena);
    printf("PASS: test_multishard_streaming (uring=%lu shards=%u ssd_reads=%lu h2d=%lu)\n",
           st.uring_active, N_SHARDS, st.ssd_reads, st.h2d_copies);
}

/* ============================================================================
 * Test 5: Variable per-record byte lengths in a 256 KiB-slot pool (STQ rates)
 * Verifies exact total_bytes H2D copy length (16B-aligned, clamped to slot_bytes)
 * ============================================================================ */
static void test_variable_record_sizes(void) {
    const uint32_t N_REC = 7, N_HOST = 4, N_VRAM = 4;
    const uint64_t SLOT_B = 256u * 1024u;
    const uint32_t rec_sizes[7] = {
        48u * 1024u,          /* g0-like: 48 KiB (1 seg) */
        96u * 1024u,          /* g2-like: 96 KiB (2 segs: 64K + 32K) */
        192u * 1024u,         /* g5-like: 192 KiB (2 segs: 128K + 64K) */
        48u * 1024u + 3u,     /* non-16B tail -> rounds up to 48K + 16B */
        96u * 1024u + 1u,     /* non-16B tail -> rounds up to 96K + 16B */
        192u * 1024u,         /* 192 KiB (1 seg) */
        256u * 1024u,         /* full slot boundary: 256 KiB */
    };

    char tmpl[] = "/tmp/ws_varsz_XXXXXX";
    int fd_w = mkstemp(tmpl);
    assert(fd_w >= 0);

    uint64_t cur_off = 0;
    WsRecDesc descs[7];
    memset(descs, 0, sizeof(descs));
    uint8_t *rec_buf = malloc(SLOT_B);
    assert(rec_buf != NULL);

    for (uint32_t r = 0; r < N_REC; r++) {
        uint32_t sz = rec_sizes[r];
        fill_pattern(rec_buf, r + 2000u, sz);
        assert(write(fd_w, rec_buf, sz) == (ssize_t)sz);
        if (r == 1 || r == 2) {
            uint32_t s0 = (r == 1) ? (64u * 1024u) : (128u * 1024u);
            uint32_t s1 = sz - s0;
            descs[r].seg_off[0] = cur_off;
            descs[r].seg_len[0] = s0;
            descs[r].seg_dst_off[0] = 0;
            descs[r].seg_off[1] = cur_off + s0;
            descs[r].seg_len[1] = s1;
            descs[r].seg_dst_off[1] = s0;
        } else {
            descs[r].seg_off[0] = cur_off;
            descs[r].seg_len[0] = sz;
            descs[r].seg_dst_off[0] = 0;
        }
        cur_off += sz;
    }
    free(rec_buf);
    close(fd_w);

    int fd = open(tmpl, O_RDONLY);
    assert(fd >= 0);

    uint8_t *host_arena = aligned_alloc(4096, N_HOST * SLOT_B);
    uint8_t *vram_arena = aligned_alloc(4096, N_VRAM * SLOT_B);
    assert(host_arena != NULL && vram_arena != NULL);
    memset(host_arena, 0x5A, N_HOST * SLOT_B);
    memset(vram_arena, 0xA5, N_VRAM * SLOT_B);

    uint64_t meta_sz = ws_meta_size(N_REC, N_HOST, N_VRAM);
    void *meta = calloc(1, meta_sz);
    MockCopyQ cq = { .defer_until_flush = 1 };

    WsConfig cfg = {
        .mode = WS_MODE_SSD_TO_RAM_TO_VRAM,
        .n_records = N_REC,
        .promote_thresh = 1,
        .ssd_fd = fd,
        .slot_bytes = SLOT_B,
        .host_arena_cpu = (uint64_t)(uintptr_t)host_arena,
        .host_arena_gpu = (uint64_t)(uintptr_t)host_arena,
        .n_host_slots = N_HOST,
        .n_vram_slots = N_VRAM,
        .vram_arena_gpu = (uint64_t)(uintptr_t)vram_arena,
        .meta_mem = meta,
        .meta_bytes = meta_sz,
        .ptr_table_gpu = NULL,
        .copy_ctx = &cq,
        .copy_submit = mock_copy_submit,
        .copy_done = mock_copy_done,
        .copy_flush = mock_copy_flush,
        .use_uring = 1,
    };

    WsEngine ws;
    assert(ws_init(&ws, &cfg) == 0);
    for (uint32_t r = 0; r < N_REC; r++) {
        assert(ws_set_rec(&ws, r, &descs[r]) == 0);
        assert(ws.recs[r].total_bytes == rec_sizes[r]);
    }

    uint64_t expected_total_h2d = 0;
    for (uint32_t r = 0; r < N_REC; r++) {
        uint32_t one[1] = { r };
        uint64_t vas[1] = {0};
        /* Fill VRAM slots with sentinel before each single promotion to verify tail untouched */
        if (r < N_VRAM) {
            memset(vram_arena + r * SLOT_B, 0xA5, SLOT_B);
        }
        assert(ws_prefetch_batch(&ws, one, 1, WS_FLAG_FORCE_VRAM) == 0);
        assert(ws_wait_batch(&ws, one, 1, WS_FLAG_FORCE_VRAM, vas) == 0);
        uint64_t exp_copy = ((uint64_t)rec_sizes[r] + 15u) & ~15ULL;
        if (exp_copy > SLOT_B) exp_copy = SLOT_B;
        assert(cq.last_bytes == exp_copy);
        expected_total_h2d += exp_copy;

        const uint8_t *slot_ptr = (const uint8_t *)(uintptr_t)vas[0];
        verify_pattern(slot_ptr, r + 2000u, rec_sizes[r]);
        if (r < N_VRAM && exp_copy < SLOT_B) {
            for (uint64_t off = exp_copy; off < SLOT_B; off++) {
                assert(slot_ptr[off] == 0xA5);
            }
        }
        ws_unpin_batch(&ws, one, 1);
    }

    WsStats st;
    ws_get_stats(&ws, &st);
    assert(st.h2d_copies == N_REC);
    assert(st.h2d_bytes == expected_total_h2d);
    assert(cq.total_bytes_submitted == expected_total_h2d);
    assert(st.h2d_bytes < (uint64_t)N_REC * SLOT_B);

    ws_destroy(&ws);
    close(fd);
    unlink(tmpl);
    free(meta);
    free(vram_arena);
    free(host_arena);
    printf("PASS: test_variable_record_sizes (h2d_bytes=%lu vs full_slots=%lu)\n",
           st.h2d_bytes, (uint64_t)N_REC * SLOT_B);
}

/* ============================================================================
 * Test 6: Real Linux O_DIRECT - 4 KiB-aligned zero-copy + unaligned bounce path
 * ============================================================================ */
static int create_odirect_file(char *path_out, size_t cap, const uint8_t *data, size_t len) {
    static const char *dirs[] = { "/var/tmp", "." };
    for (size_t d = 0; d < 2; d++) {
        snprintf(path_out, cap, "%s/ws_odirect_XXXXXX", dirs[d]);
        int fd_w = mkstemp(path_out);
        if (fd_w < 0) continue;
        ssize_t wr = write(fd_w, data, len);
        close(fd_w);
        if (wr != (ssize_t)len) {
            unlink(path_out);
            continue;
        }
        int fd = open(path_out, O_RDONLY | O_DIRECT);
        if (fd >= 0) return fd;
        unlink(path_out);
    }
    return -1;
}

static void verify_slice(const uint8_t *got, const uint8_t *exp, size_t len, const char *tag) {
    for (size_t i = 0; i < len; i++) {
        if (got[i] != exp[i]) {
            fprintf(stderr, "O_DIRECT MISMATCH (%s) off=%zu got=0x%02x exp=0x%02x\n",
                    tag, i, got[i], exp[i]);
            abort();
        }
    }
}

static void test_odirect_aligned_and_bounce(int use_uring) {
    /* Non-4KiB-multiple file size (65536 + 1337 B) also tests EOF tail in bounce path */
    const size_t FILE_SZ = 65536u + 1337u;
    const uint64_t SLOT_B = 16384u;
    const uint32_t N_HOST = 4, N_VRAM = 2;

    uint8_t *src = malloc(FILE_SZ);
    assert(src != NULL);
    fill_pattern(src, 777u, (uint32_t)FILE_SZ);

    char path[128];
    int fd = create_odirect_file(path, sizeof(path), src, FILE_SZ);
    assert(fd >= 0); /* Require real kernel O_DIRECT support on /var/tmp or cwd */

    uint8_t *host_arena = aligned_alloc(4096, N_HOST * SLOT_B);
    uint8_t *vram_arena = aligned_alloc(4096, N_VRAM * SLOT_B);
    assert(host_arena != NULL && vram_arena != NULL);

    /* --- Phase A: 4 KiB-aligned segments -> zero-copy O_DIRECT (no bounce allocated) --- */
    {
        const uint32_t N_REC = 4;
        uint64_t meta_sz = ws_meta_size(N_REC, N_HOST, N_VRAM);
        void *meta = calloc(1, meta_sz);
        MockCopyQ cq = { .defer_until_flush = 1 };

        WsConfig cfg = {
            .mode = WS_MODE_SSD_TO_RAM_TO_VRAM,
            .n_records = N_REC,
            .promote_thresh = 1,
            .ssd_fd = fd,
            .slot_bytes = SLOT_B,
            .host_arena_cpu = (uint64_t)(uintptr_t)host_arena,
            .host_arena_gpu = (uint64_t)(uintptr_t)host_arena,
            .n_host_slots = N_HOST,
            .n_vram_slots = N_VRAM,
            .vram_arena_gpu = (uint64_t)(uintptr_t)vram_arena,
            .meta_mem = meta,
            .meta_bytes = meta_sz,
            .copy_ctx = &cq,
            .copy_submit = mock_copy_submit,
            .copy_done = mock_copy_done,
            .copy_flush = mock_copy_flush,
            .use_uring = (uint32_t)use_uring,
            .cfg_flags = WS_CFG_ODIRECT,
        };

        WsEngine ws;
        assert(ws_init(&ws, &cfg) == 0);
        assert(ws.odirect == 1);

        const uint64_t offs[4] = { 0u, 8192u, 24576u, 40960u };
        const uint32_t lens[4] = { 8192u, 16384u, 8192u, 16384u };
        for (uint32_t r = 0; r < N_REC; r++) {
            WsRecDesc d = { .seg_off = {offs[r]}, .seg_len = {lens[r]}, .seg_dst_off = {0} };
            assert(ws_set_rec(&ws, r, &d) == 0);
        }

        uint32_t b0[2] = { 0, 1 };
        uint32_t b1[2] = { 2, 3 };
        uint64_t vas[2] = {0};
        assert(ws_prefetch_batch(&ws, b0, 2, WS_FLAG_FORCE_VRAM) == 0);
        assert(ws_wait_batch(&ws, b0, 2, WS_FLAG_FORCE_VRAM, vas) == 0);
        verify_slice((const uint8_t *)(uintptr_t)vas[0], src + offs[0], lens[0], "aligned0");
        verify_slice((const uint8_t *)(uintptr_t)vas[1], src + offs[1], lens[1], "aligned1");
        ws_unpin_batch(&ws, b0, 2);

        assert(ws_prefetch_batch(&ws, b1, 2, WS_FLAG_FORCE_VRAM) == 0);
        assert(ws_wait_batch(&ws, b1, 2, WS_FLAG_FORCE_VRAM, vas) == 0);
        verify_slice((const uint8_t *)(uintptr_t)vas[0], src + offs[2], lens[2], "aligned2");
        verify_slice((const uint8_t *)(uintptr_t)vas[1], src + offs[3], lens[3], "aligned3");
        ws_unpin_batch(&ws, b1, 2);

        /* Zero-copy proof: bounce buffer was never allocated for aligned O_DIRECT reads */
        assert(ws.bounce_buf == NULL);
        assert(ws.bounce_sz == 0);
        ws_destroy(&ws);
        free(meta);
    }

    /* --- Phase B: Unaligned segments -> bounce path (auto-detected via F_GETFL, cfg_flags=0) --- */
    {
        const uint32_t N_REC = 4;
        uint64_t meta_sz = ws_meta_size(N_REC, N_HOST, 0);
        void *meta = calloc(1, meta_sz);

        WsConfig cfg = {
            .mode = WS_MODE_SSD_TO_UNIFIED,
            .n_records = N_REC,
            .promote_thresh = 1,
            .ssd_fd = fd,
            .slot_bytes = SLOT_B,
            .host_arena_cpu = (uint64_t)(uintptr_t)host_arena,
            .host_arena_gpu = (uint64_t)(uintptr_t)host_arena,
            .n_host_slots = N_HOST,
            .n_vram_slots = 0,
            .meta_mem = meta,
            .meta_bytes = meta_sz,
            .use_uring = (uint32_t)use_uring,
            .cfg_flags = 0, /* verify automatic F_GETFL O_DIRECT detection */
        };

        WsEngine ws;
        assert(ws_init(&ws, &cfg) == 0);
        assert(ws.odirect == 1);

        WsRecDesc descs[4];
        memset(descs, 0, sizeof(descs));
        /* rec 0: unaligned offset + unaligned length across 4 KiB boundary */
        descs[0].seg_off[0] = 137u;
        descs[0].seg_len[0] = 5003u;
        descs[0].seg_dst_off[0] = 0u;
        /* rec 1: 4K-aligned offset, unaligned length */
        descs[1].seg_off[0] = 8192u;
        descs[1].seg_len[0] = 4100u;
        descs[1].seg_dst_off[0] = 0u;
        /* rec 2: 4K-aligned offset & length, unaligned dst_off (64 B) */
        descs[2].seg_off[0] = 16384u;
        descs[2].seg_len[0] = 8192u;
        descs[2].seg_dst_off[0] = 64u;
        /* rec 3: mixed 2-seg (seg0 aligned 4K + seg1 unaligned tail reaching exact EOF) */
        descs[3].seg_off[0] = 24576u;
        descs[3].seg_len[0] = 4096u;
        descs[3].seg_dst_off[0] = 0u;
        descs[3].seg_off[1] = 65536u + 337u;
        descs[3].seg_len[1] = 1000u;
        descs[3].seg_dst_off[1] = 4096u;

        for (uint32_t r = 0; r < N_REC; r++) assert(ws_set_rec(&ws, r, &descs[r]) == 0);

        uint32_t all[4] = { 0, 1, 2, 3 };
        uint64_t vas[4] = {0};
        assert(ws_prefetch_batch(&ws, all, 4, WS_FLAG_NO_PROMOTE) == 0);
        assert(ws_wait_batch(&ws, all, 4, WS_FLAG_NO_PROMOTE, vas) == 0);

        verify_slice((const uint8_t *)(uintptr_t)vas[0], src + 137u, 5003u, "unaligned_off_len");
        verify_slice((const uint8_t *)(uintptr_t)vas[1], src + 8192u, 4100u, "unaligned_len");
        verify_slice((const uint8_t *)(uintptr_t)(vas[2] + 64u), src + 16384u, 8192u, "unaligned_dst");
        verify_slice((const uint8_t *)(uintptr_t)vas[3], src + 24576u, 4096u, "mixed_seg0");
        verify_slice((const uint8_t *)(uintptr_t)(vas[3] + 4096u), src + 65536u + 337u, 1000u, "mixed_eof_seg1");
        ws_unpin_batch(&ws, all, 4);

        assert(ws.bounce_buf != NULL);
        assert(ws.bounce_sz == SLOT_B + 8192u);
        for (uint32_t s = 0; s < N_HOST; s++) assert(ws.pool_host.slots[s].pin_cnt == 0);

        ws_destroy(&ws);
        assert(ws.bounce_buf == NULL && ws.bounce_sz == 0);
        free(meta);
    }

    close(fd);
    unlink(path);
    free(vram_arena);
    free(host_arena);
    free(src);
    printf("PASS: test_odirect_aligned_and_bounce (use_uring=%d)\n", use_uring);
}

/* ============================================================================
 * Test 7: Non-blocking async H2D promotion under WS_FLAG_ALLOW_DIRECT_GTT
 * Proves ws_wait_batch returns Pool B GTT VA immediately without spinning on
 * an uncompleted H2D ticket, keeps Pool B pinned for BOTH compute and H2D,
 * and swaps live_va cleanly to Pool A VRAM once the ticket completes.
 * ============================================================================ */
typedef struct {
    CopyJob  jobs[64];
    uint32_t head, tail;
    uint64_t next_ticket;
    uint64_t done_ticket;
    uint32_t flushes;
    uint32_t done_polls;
} ManualAsyncCopyQ;

static uint64_t manual_copy_submit(void *ctx, uint64_t src_va, uint64_t dst_va, uint64_t bytes) {
    ManualAsyncCopyQ *q = (ManualAsyncCopyQ *)ctx;
    uint32_t nt = (q->tail + 1u) & 63u;
    if (nt == q->head) return 0;
    uint64_t t = ++q->next_ticket;
    q->jobs[q->tail] = (CopyJob){src_va, dst_va, bytes, t};
    q->tail = nt;
    return t; /* intentionally NOT completed yet */
}

static uint64_t manual_copy_done(void *ctx) {
    ManualAsyncCopyQ *q = (ManualAsyncCopyQ *)ctx;
    q->done_polls++;
    return q->done_ticket;
}

static void manual_copy_flush(void *ctx) {
    ManualAsyncCopyQ *q = (ManualAsyncCopyQ *)ctx;
    q->flushes++; /* doorbell only: GPU copy stays in flight */
}

static void manual_copy_complete_all(ManualAsyncCopyQ *q) {
    while (q->head != q->tail) {
        CopyJob *j = &q->jobs[q->head];
        memcpy((void *)(uintptr_t)j->dst, (const void *)(uintptr_t)j->src, j->bytes);
        q->done_ticket = j->ticket;
        q->head = (q->head + 1u) & 63u;
    }
}

static void test_async_direct_gtt_no_stall(void) {
    const uint32_t N_REC = 8, N_HOST = 8, N_VRAM = 4;
    const uint64_t SLOT_B = 4096;
    uint8_t *host_arena = aligned_alloc(4096, N_HOST * SLOT_B);
    uint8_t *vram_arena = aligned_alloc(4096, N_VRAM * SLOT_B);
    uint64_t ptr_tbl[8] = {0};
    uint64_t meta_sz = ws_meta_size(N_REC, N_HOST, N_VRAM);
    void *meta = calloc(1, meta_sz);
    ManualAsyncCopyQ cq = {0};

    WsConfig cfg = {
        .mode = WS_MODE_RAM_TO_VRAM,
        .n_records = N_REC,
        .promote_thresh = 1, /* trigger H2D on very first touch */
        .ssd_fd = -1,
        .slot_bytes = SLOT_B,
        .host_arena_cpu = (uint64_t)(uintptr_t)host_arena,
        .host_arena_gpu = (uint64_t)(uintptr_t)host_arena,
        .n_host_slots = N_HOST,
        .n_vram_slots = N_VRAM,
        .vram_arena_gpu = (uint64_t)(uintptr_t)vram_arena,
        .meta_mem = meta,
        .meta_bytes = meta_sz,
        .ptr_table_gpu = ptr_tbl,
        .copy_ctx = &cq,
        .copy_submit = manual_copy_submit,
        .copy_done = manual_copy_done,
        .copy_flush = manual_copy_flush,
        .use_uring = 0,
    };

    WsEngine ws;
    assert(ws_init(&ws, &cfg) == 0);
    for (uint32_t r = 0; r < N_REC; r++) {
        WsRecDesc d = { .seg_off = {0}, .seg_len = {(uint32_t)SLOT_B}, .seg_dst_off = {0} };
        assert(ws_set_rec(&ws, r, &d) == 0);
        fill_pattern(host_arena + r * SLOT_B, r + 300u, (uint32_t)SLOT_B);
        assert(ws_preload_host(&ws, r, r) == 0);
    }

    /* Prefetch + wait with ALLOW_DIRECT_GTT while H2D ticket stays UNCOMPLETED:
     * must return Pool B GTT VAs immediately (zero spin!). */
    uint32_t b0[2] = { 0, 1 };
    uint64_t vas[2] = {0};
    assert(ws_prefetch_batch(&ws, b0, 2, WS_FLAG_ALLOW_DIRECT_GTT) == 0);
    assert(cq.next_ticket == 2 && cq.done_ticket == 0);
    assert(ws.pool_vram.loading_cnt == 2);
    /* Pool B slots must have pin_cnt == 2 (1 compute pin + 1 H2D source pin) */
    assert(ws.pool_host.slots[0].pin_cnt == 2 && ws.pool_host.slots[1].pin_cnt == 2);

    uint32_t polls_before = cq.done_polls;
    assert(ws_wait_batch(&ws, b0, 2, WS_FLAG_ALLOW_DIRECT_GTT, vas) == 0);
    /* At most 2 non-blocking polls inside ws_wait_batch (Phase 1 + Phase 3, zero spin-wait!) */
    assert(cq.done_polls <= polls_before + 2u);
    assert(vas[0] == (uint64_t)(uintptr_t)(host_arena + 0 * SLOT_B));
    assert(vas[1] == (uint64_t)(uintptr_t)(host_arena + 1 * SLOT_B));
    verify_pattern((const uint8_t *)(uintptr_t)vas[0], 300u, (uint32_t)SLOT_B);
    verify_pattern((const uint8_t *)(uintptr_t)vas[1], 301u, (uint32_t)SLOT_B);

    /* Now complete H2D while compute batch is STILL active (before ws_unpin_batch):
     * ws_poll must retire both Pool A slots, swap live_va -> Pool A VRAM, and leave
     * Pool B pin_cnt == 1 (compute pin still held!). */
    manual_copy_complete_all(&cq);
    assert(ws_poll(&ws) == 2u);
    assert(ws.pool_vram.loading_cnt == 0 && ws.pool_vram.ready_cnt == 2);
    assert(ws.pool_vram.arena_cpu == 0);
    assert(ws.pool_host.slots[0].pin_cnt == 1 && ws.pool_host.slots[1].pin_cnt == 1);
    assert(ws.recs[0].live_va >= (uint64_t)(uintptr_t)vram_arena &&
           ws.recs[0].live_va < (uint64_t)(uintptr_t)(vram_arena + N_VRAM * SLOT_B));
    assert(ptr_tbl[0] == ws.recs[0].live_va && ptr_tbl[1] == ws.recs[1].live_va);
    verify_pattern((const uint8_t *)(uintptr_t)ws.recs[0].live_va, 300u, (uint32_t)SLOT_B);
    verify_pattern((const uint8_t *)(uintptr_t)ws.recs[1].live_va, 301u, (uint32_t)SLOT_B);

    /* Unpin compute batch -> drops Pool B compute pins cleanly to 0, zero leaked pins */
    ws_unpin_batch(&ws, b0, 2);
    assert(ws.pool_host.slots[0].pin_cnt == 0 && ws.pool_host.slots[1].pin_cnt == 0);
    assert(ws.pool_vram.slots[0].pin_cnt == 0 && ws.pool_vram.slots[1].pin_cnt == 0);

    /* Next touch hits Pool A VRAM directly with 0 new H2D copies */
    assert(ws_prefetch_batch(&ws, b0, 2, WS_FLAG_ALLOW_DIRECT_GTT) == 0);
    assert(ws_wait_batch(&ws, b0, 2, WS_FLAG_ALLOW_DIRECT_GTT, vas) == 0);
    assert(vas[0] >= (uint64_t)(uintptr_t)vram_arena &&
           vas[0] < (uint64_t)(uintptr_t)(vram_arena + N_VRAM * SLOT_B));
    assert(vas[1] >= (uint64_t)(uintptr_t)vram_arena &&
           vas[1] < (uint64_t)(uintptr_t)(vram_arena + N_VRAM * SLOT_B));
    ws_unpin_batch(&ws, b0, 2);
    for (uint32_t s = 0; s < N_HOST; s++) assert(ws.pool_host.slots[s].pin_cnt == 0);
    for (uint32_t s = 0; s < N_VRAM; s++) assert(ws.pool_vram.slots[s].pin_cnt == 0);

    /* Also test second batch touching an already-LOADING Pool A record under ALLOW_DIRECT_GTT */
    uint32_t b2[1] = { 2 };
    uint64_t va2[1] = {0};
    assert(ws_prefetch_batch(&ws, b2, 1, WS_FLAG_ALLOW_DIRECT_GTT) == 0);
    assert(ws_wait_batch(&ws, b2, 1, WS_FLAG_ALLOW_DIRECT_GTT, va2) == 0);
    assert(va2[0] == (uint64_t)(uintptr_t)(host_arena + 2 * SLOT_B));
    ws_unpin_batch(&ws, b2, 1);
    assert(ws.pool_host.slots[2].pin_cnt == 1); /* H2D src pin still held */
    assert(ws_prefetch_batch(&ws, b2, 1, WS_FLAG_ALLOW_DIRECT_GTT) == 0);
    assert(ws_wait_batch(&ws, b2, 1, WS_FLAG_ALLOW_DIRECT_GTT, va2) == 0);
    assert(va2[0] == (uint64_t)(uintptr_t)(host_arena + 2 * SLOT_B));
    ws_unpin_batch(&ws, b2, 1);
    manual_copy_complete_all(&cq);
    assert(ws_poll(&ws) == 1u);
    assert(ws.pool_vram.loading_cnt == 0 && ws.pool_vram.arena_cpu == 0);
    for (uint32_t s = 0; s < N_HOST; s++) assert(ws.pool_host.slots[s].pin_cnt == 0);
    for (uint32_t s = 0; s < N_VRAM; s++) assert(ws.pool_vram.slots[s].pin_cnt == 0);

    ws_destroy(&ws);
    free(meta);
    free(vram_arena);
    free(host_arena);
    printf("PASS: test_async_direct_gtt_no_stall (zero-spin Pool B fallback + O(inflight) Pool A promote)\n");
}

int main(void) {
    test_mode1_ram_to_vram();
    run_mode2(1, 1); /* 1-seg packed O_DIRECT bank */
    run_mode2(1, 2); /* 2-seg Inkling-2 GGUF */
    run_mode2(1, 4); /* 4-seg Muse dense layer / Qwen4 3-seg GGUF */
    run_mode2(0, 4); /* pread64 fallback */
    test_mode3_ssd_to_unified();
    test_multishard_streaming(1);
    test_multishard_streaming(0);
    test_variable_record_sizes();
    test_odirect_aligned_and_bounce(1);
    test_odirect_aligned_and_bounce(0);
    test_async_direct_gtt_no_stall();
    printf("ALL WEIGHT STREAM TESTS PASSED!\n");
    return 0;
}
