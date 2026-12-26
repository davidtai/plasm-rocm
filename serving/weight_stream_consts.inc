; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; serving/weight_stream_consts.inc
; Shared Constants & NASM 2.16+ Structure Definitions for the 2-Pool Weight
; Streaming Engine (serving/weight_stream.asm).
;
; Supports all three streaming topologies through one 2-pool state machine:
;   1. WS_MODE_RAM_TO_VRAM        : System RAM (Pool B, GTT) -> GPU VRAM (Pool A)
;   2. WS_MODE_SSD_TO_RAM_TO_VRAM : SSD -> System RAM (Pool B) -> GPU VRAM (Pool A)
;   3. WS_MODE_SSD_TO_UNIFIED     : SSD -> Unified RAM (Pool B; Pool A bypassed)
;
; ABI: x86-64 System V, zero libc dependencies.
; ============================================================================

%ifndef WEIGHT_STREAM_CONSTS_INC
%define WEIGHT_STREAM_CONSTS_INC

; --- Streaming modes ---
%define WS_MODE_OFF                 0
%define WS_MODE_RAM_TO_VRAM         1   ; Pool B preloaded in GTT -> Pool A VRAM
%define WS_MODE_SSD_TO_RAM_TO_VRAM  2   ; SSD -> Pool B (GTT) -> Pool A (VRAM)
%define WS_MODE_SSD_TO_UNIFIED      3   ; SSD -> Pool B (Unified RAM; Pool A bypassed)

; --- Explicit closed slot state enum (Pool A and Pool B) ---
%define WS_SLOT_EMPTY               0
%define WS_SLOT_LOADING             1   ; SSD read (Pool B) or H2D copy (Pool A) in flight
%define WS_SLOT_READY               2   ; Valid bytes resident; evictable iff pin_cnt == 0

; --- Prefetch / batch flags ---
%define WS_FLAG_ALLOW_DIRECT_GTT    1   ; Cold Pool A miss may read Pool B GTT VA directly
%define WS_FLAG_FORCE_VRAM          2   ; Always promote into Pool A (prefill / batch / dense)
%define WS_FLAG_NO_PROMOTE          4   ; Only ensure Pool B residency (do not promote to Pool A)

; --- Config flags (WsConfig.cfg_flags) ---
%define WS_CFG_ODIRECT              1   ; Enable O_DIRECT alignment handling (zero-copy aligned, bounce unaligned)
%define WS_CFG_ODIRECT_BOUNCE       2   ; Always bounce O_DIRECT through MAP_ANONYMOUS (for VM_PFNMAP GTT)

; --- Record flags (WsRecState.flags) ---
%define WS_REC_HOST_PERMANENT       1   ; Preloaded in Pool B; never evict from Pool B
%define WS_REC_ODIRECT_ALIGNED      2   ; File offset and length are 4096-byte aligned
%define WS_REC_FILE_IDX_SHIFT       16  ; Upper 16 bits of WsRecState.flags hold u16 file_idx
%define WS_REC_FILE_IDX_MASK        0xFFFF0000

; --- Sentinels ---
%define WS_NONE                     0xFFFFFFFF

; --- Linux x86-64 syscall numbers ---
%define WS_SYS_pread64              17
%define WS_SYS_mmap                 9
%define WS_SYS_munmap               11
%define WS_SYS_close                3
%define WS_SYS_fcntl                72
%define WS_SYS_io_uring_setup       425
%define WS_SYS_io_uring_enter       426

; --- io_uring / fcntl / mmap constants (Linux ABI) ---
%define IORING_OFF_SQ_RING          0
%define IORING_OFF_CQ_RING          0x8000000
%define IORING_OFF_SQES             0x10000000
%define IORING_OP_READ              22
%define IORING_ENTER_GETEVENTS      1
%define WS_PROT_READ                1
%define WS_PROT_WRITE               2
%define WS_MAP_SHARED               1
%define WS_MAP_PRIVATE              2
%define WS_MAP_ANONYMOUS            0x20
%define WS_MAP_POPULATE             0x8000
%define WS_F_GETFL                  3
%define WS_O_DIRECT                 0x4000
%define WS_PAGE_SIZE                4096
%define WS_PAGE_MASK                4095
%define WS_BOUNCE_PAD               8192
%define WS_URING_ENTRIES            256
%define WS_URING_SQE_SIZE           64
%define WS_URING_CQE_SIZE           16

; ============================================================================
; WsRecDesc (64 bytes, 1 cache line) - per-record file layout (1..4 segments)
; Supports zero-repack GGUF streaming (Qwen4: 3 segs gate/up/dn; Inkling-2:
; 2 segs gu/dn; Muse: 4 segs qkvg/o/gu/dn) and contiguous O_DIRECT banks (1 seg).
; ============================================================================
struc WsRecDesc
    .seg_off:           resq 4      ; +0x00 file byte offsets [0..3]
    .seg_len:           resd 4      ; +0x20 byte lengths [0..3] (0 = unused)
    .seg_dst_off:       resd 4      ; +0x30 destination byte offsets inside slot [0..3]
endstruc                            ; 64 bytes

; ============================================================================
; WsRecState (32 bytes) - per-record runtime mapping (owned by weight_stream)
; ============================================================================
struc WsRecState
    .live_va:           resq 1      ; +0x00 current GPU VA (VRAM > Host/Unified > 0)
    .host_slot:         resd 1      ; +0x08 Pool B slot index or WS_NONE
    .vram_slot:         resd 1      ; +0x0C Pool A slot index or WS_NONE
    .hits:              resd 1      ; +0x10 access counter (LFU admission)
    .batch_pins:        resd 1      ; +0x14 active compute pins held on this record
    .flags:             resd 1      ; +0x18 WS_REC_* flags (PERMANENT, ODIRECT_ALIGNED)
    .total_bytes:       resd 1      ; +0x1C total contiguous span inside slot (for H2D copy)
endstruc

; ============================================================================
; WsSlot (32 bytes) - slot metadata for either Pool A (VRAM) or Pool B (Host)
; ============================================================================
struc WsSlot
    .rec_id:            resd 1      ; +0x00 owning record id or WS_NONE
    .state:             resd 1      ; +0x04 WS_SLOT_EMPTY / LOADING / READY
    .pin_cnt:           resd 1      ; +0x08 active pins (SSD I/O + H2D src/dst + compute)
    .lru_prev:          resd 1      ; +0x0C intrusive LRU prev (towards MRU head)
    .lru_next:          resd 1      ; +0x10 intrusive LRU next (towards LRU tail)
    .io_pending:        resd 1      ; +0x14 remaining SSD segments in flight (Pool B)
    .ticket:            resq 1      ; +0x18 H2D copy completion ticket (Pool A)
endstruc

; ============================================================================
; WsPool (64 bytes) - manages one slot pool (Pool A or Pool B)
; ============================================================================
struc WsPool
    .slots:             resq 1      ; +0x00 WsSlot* array [num_slots]
    .arena_cpu:         resq 1      ; +0x08 CPU VA base (Pool B) or 0 (Pool A VRAM)
    .arena_gpu:         resq 1      ; +0x10 GPU VA base (flat 64-bit KFD VA)
    .slot_bytes:        resq 1      ; +0x18 stride per slot in bytes (4096-aligned)
    .num_slots:         resd 1      ; +0x20 total slots in this pool (0 = disabled)
    .free_next:         resd 1      ; +0x24 bump index for never-used slots (0..num_slots)
    .lru_head:          resd 1      ; +0x28 MRU head or WS_NONE
    .lru_tail:          resd 1      ; +0x2C LRU tail or WS_NONE
    .ready_cnt:         resd 1      ; +0x30 number of READY slots
    .loading_cnt:       resd 1      ; +0x34 number of LOADING slots
    .evictions:         resq 1      ; +0x38 total evictions from this pool
endstruc

; ============================================================================
; WsStats (96 bytes) - telemetry snapshot returned by ws_get_stats
; ============================================================================
struc WsStats
    .vram_hits:         resq 1      ; +0x00 Pool A hits
    .vram_misses:       resq 1      ; +0x08 Pool A misses
    .host_hits:         resq 1      ; +0x10 Pool B hits
    .host_misses:       resq 1      ; +0x18 Pool B misses (SSD reads triggered)
    .direct_gtt_reads:  resq 1      ; +0x20 Pool A misses served zero-copy from Pool B GTT
    .h2d_copies:        resq 1      ; +0x28 Pool B -> Pool A promotions submitted
    .h2d_bytes:         resq 1      ; +0x30 total bytes copied Pool B -> Pool A
    .ssd_reads:         resq 1      ; +0x38 total SSD segment reads submitted
    .ssd_bytes:         resq 1      ; +0x40 total bytes read from SSD
    .vram_evictions:    resq 1      ; +0x48 Pool A evictions
    .host_evictions:    resq 1      ; +0x50 Pool B evictions
    .uring_active:      resq 1      ; +0x58 1 if io_uring active, 0 if pread64 fallback
endstruc

; ============================================================================
; WsConfig (144 bytes) - passed to ws_init
; Copy backend callbacks (System V ABI, optional when mode == SSD_TO_UNIFIED):
;   u64 copy_submit(void *ctx, u64 src_gpu_va, u64 dst_gpu_va, u64 bytes)
;       Returns monotonic ticket > 0, or 0 on backpressure.
;   u64 copy_done(void *ctx)
;       Returns highest completed ticket (in-order completion).
;   void copy_flush(void *ctx)
;       Optional doorbell / flush call after queuing a batch (may be NULL).
; ============================================================================
struc WsConfig
    .mode:              resd 1      ; +0x00 WS_MODE_*
    .n_records:         resd 1      ; +0x04 total records (e.g. n_layers * n_experts)
    .promote_thresh:    resd 1      ; +0x08 Pool B hits before promoting to Pool A (default 2)
    .ssd_fd:            resd 1      ; +0x0C open file descriptor for SSD (-1 if none)
    .slot_bytes:        resq 1      ; +0x10 byte stride per slot (4096-aligned)
    .host_arena_cpu:    resq 1      ; +0x18 Pool B CPU VA (pinned GTT / unified RAM)
    .host_arena_gpu:    resq 1      ; +0x20 Pool B GPU VA (same or KFD GPU VA)
    .n_host_slots:      resd 1      ; +0x28 Pool B slot count
    .n_vram_slots:      resd 1      ; +0x2C Pool A slot count (0 in unified mode)
    .vram_arena_gpu:    resq 1      ; +0x30 Pool A GPU VA (0 in unified mode)
    .meta_mem:          resq 1      ; +0x38 caller-provided zeroed metadata arena
    .meta_bytes:        resq 1      ; +0x40 size of meta_mem (must >= ws_meta_size)
    .ptr_table_gpu:     resq 1      ; +0x48 optional u64[n_records] GPU-visible pointer table
    .copy_ctx:          resq 1      ; +0x50 opaque context for copy callbacks
    .copy_submit:       resq 1      ; +0x58 fn(ctx, src_va, dst_va, bytes) -> ticket
    .copy_done:         resq 1      ; +0x60 fn(ctx) -> completed_ticket
    .copy_flush:        resq 1      ; +0x68 optional fn(ctx) to ring copy queue doorbell
    .use_uring:         resd 1      ; +0x70 1 = try io_uring, 0 = force pread64
    .num_files:         resd 1      ; +0x74 optional shard fd count (0 = single ssd_fd)
    .file_fds:          resq 1      ; +0x78 optional const i32* [num_files] (0 = single ssd_fd)
    .cfg_flags:         resd 1      ; +0x80 WS_CFG_* flags (e.g. WS_CFG_ODIRECT)
    ._pad_end:          resd 1      ; +0x84
    ._reserved:         resq 1      ; +0x88 -> total 0x90 = 144 bytes
endstruc

; ============================================================================
; WsEngine (464 bytes) - single owner of all 2-pool streaming state
; ============================================================================
struc WsEngine
    .mode:              resd 1      ; +0x00
    .n_records:         resd 1      ; +0x04
    .promote_thresh:    resd 1      ; +0x08
    .ssd_fd:            resd 1      ; +0x0C
    .slot_bytes:        resq 1      ; +0x10
    .descs:             resq 1      ; +0x18 WsRecDesc* [n_records]
    .recs:              resq 1      ; +0x20 WsRecState* [n_records]
    .ptr_table:         resq 1      ; +0x28 optional u64* [n_records]
    .copy_ctx:          resq 1      ; +0x30
    .copy_submit:       resq 1      ; +0x38
    .copy_done:         resq 1      ; +0x40
    .copy_flush:        resq 1      ; +0x48
    .pool_host:         resb WsPool_size ; +0x50 (64 B -> 0x90)
    .pool_vram:         resb WsPool_size ; +0x90 (64 B -> 0xD0)
    .stats:             resb WsStats_size ; +0xD0 (96 B -> 0x130)
    ; io_uring state (+0x130 .. +0x1AB)
    .uring_fd:          resd 1      ; +0x130 io_uring fd (-1 if disabled)
    .uring_sq_entries:  resd 1      ; +0x134
    .uring_cq_entries:  resd 1      ; +0x138
    .uring_inflight:    resd 1      ; +0x13C submitted SQEs awaiting CQE
    .uring_sq_ring:     resq 1      ; +0x140 mmap base of SQ ring
    .uring_sq_ring_sz:  resq 1      ; +0x148
    .uring_sqes:        resq 1      ; +0x150 mmap base of SQE array
    .uring_sqes_sz:     resq 1      ; +0x158
    .uring_sq_head:     resq 1      ; +0x160 ptr to u32 sq_head
    .uring_sq_tail:     resq 1      ; +0x168 ptr to u32 sq_tail
    .uring_sq_mask:     resd 1      ; +0x170
    .uring_cq_mask:     resd 1      ; +0x174
    .uring_sq_array:    resq 1      ; +0x178 ptr to u32 sq_array
    .uring_cq_head:     resq 1      ; +0x180 ptr to u32 cq_head
    .uring_cq_tail:     resq 1      ; +0x188 ptr to u32 cq_tail
    .uring_cqes:        resq 1      ; +0x190 ptr to io_uring_cqe array
    .uring_cq_ring:     resq 1      ; +0x198 separate CQ ring mmap (if not single_mmap)
    .uring_cq_ring_sz:  resq 1      ; +0x1A0
    .uring_pending_sq:  resd 1      ; +0x1A8 SQEs queued locally awaiting enter()
    .num_files:         resd 1      ; +0x1AC optional shard fd count
    .file_fds:          resq 1      ; +0x1B0 optional const i32* [num_files]
    .cfg_flags:         resd 1      ; +0x1B8 WS_CFG_* flags
    .odirect:           resd 1      ; +0x1BC 1 if O_DIRECT active (flag or F_GETFL)
    .bounce_buf:        resq 1      ; +0x1C0 4 KiB-aligned mmap bounce buffer (lazy)
    .bounce_sz:         resq 1      ; +0x1C8 size of bounce_buf (slot_bytes + 8192)
endstruc                            ; total 0x1D0 = 464 bytes

%endif
