// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// See LICENSE in the repository root.

// ============================================================================
// arch/gfx1201/runtime/test_kfd_mgpu2.c - Hardware Verification & Benchmark
// for Dual-R9700 Zero-Libc KFD Multi-GPU Runtime (kfd_mgpu2.asm)
//
// Build on Linux x86-64:
//   nasm -Iarch/gfx1201/runtime -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 arch/gfx1201/runtime/kfd_mgpu2.asm -o kfd_mgpu2.o
//   gcc -O2 -Wall -Wextra -Werror arch/gfx1201/runtime/test_kfd_mgpu2.c kfd_mgpu2.o -o test_kfd_mgpu2
//
// Run on tea-rack-wg under GPU lock:
//   flock /tmp/mtplx-gpu-exclusive.lock ./test_kfd_mgpu2
// ============================================================================

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// kfd_mgpu2.asm ABI
extern int64_t kfd_init(void);
extern int64_t kfd_mgpu2_init(uint32_t want_gpus);
extern int64_t kfd_set_device(uint32_t dev_idx);
extern uint32_t kfd_get_device(void);
extern uint32_t kfd_get_num_devices(void);
extern int64_t kfd_get_node_info(uint32_t dev_idx, uint32_t *out_node,
                                 uint32_t *out_gpu_id, uint32_t *out_minor,
                                 uint32_t *out_loc_id);
extern void *kfd_alloc(uint64_t size, uint64_t flags);
extern void *kfd_alloc_shared(uint64_t size, uint64_t flags);
extern int64_t kfd_enqueue(void *kernel_desc_va, void *kernarg_va,
                           uint32_t grid_x, uint32_t block_x,
                           uint32_t lds_bytes, uint32_t barrier_flag);
extern void kfd_kick(void);
extern int64_t kfd_sync(void);
extern int64_t kfd_dispatch(void *kernel_desc_va, void *kernarg_va,
                            uint32_t grid_x, uint32_t block_x,
                            uint32_t lds_bytes);
extern void kfd_hdp_flush(void);
extern int64_t kfd_cache_flush(void);
extern int64_t kfd_drain(void);
extern void kfd_get_device_info(uint32_t *out_fd_kfd, uint32_t *out_gpu_id);
extern void kfd_fini(void);

extern uint64_t kfd_hdp_ptr;
extern uint32_t kfd_large_bar;

// KFD allocation flag presets (matching kfd_consts.inc & dsv41_prefill.asm)
#define KFD_MEM_VRAM           0x00000001ULL
#define KFD_MEM_GTT            0x00000002ULL
#define KFD_MEM_USERPTR        0x00000004ULL
#define KFD_MEM_UNCACHED       0x02000000ULL
#define KFD_MEM_COHERENT       0x04000000ULL
#define KFD_MEM_NO_SUBSTITUTE  0x10000000ULL
#define KFD_MEM_PUBLIC         0x20000000ULL
#define KFD_MEM_EXECUTABLE     0x40000000ULL
#define KFD_MEM_WRITABLE       0x80000000ULL

#define KFD_ALLOC_GTT_COHERENT (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED)
#define KFD_ALLOC_GTT_CACHED   (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT)
#define KFD_ALLOC_GTT_EXEC     (KFD_ALLOC_GTT_COHERENT | KFD_MEM_EXECUTABLE)
#define KFD_ALLOC_VRAM         (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_NO_SUBSTITUTE)
#define KFD_ALLOC_USERPTR      (KFD_MEM_USERPTR | KFD_MEM_WRITABLE | KFD_MEM_COHERENT)

// ----------------------------------------------------------------------------
// Embedded RDNA4 (gfx1201) kernel 1: k_copy_add_u32
//   Kernarg (24 B): { u64 src_va, u64 dst_va, u32 n_u32, u32 add_val }
//   Operation: for gid = wg_id * 256 + tid < n_u32: dst[gid] = src[gid] + add_val
//   Assembled with nasm + toolchain/isa/rdna4_gfx12.inc (256 B desc + 88 B code).
// ----------------------------------------------------------------------------
static const uint8_t K_COPY_ADD_U32_BLOB[344] = {
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0f, 0xe0, 0x84, 0x00, 0x00, 0x00, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x75, 0x00, 0x82, 0xbe, 0x00, 0x41, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8, 0x00, 0x22, 0x00, 0xf4,
    0x10, 0x00, 0x00, 0xf8, 0x00, 0x00, 0xc7, 0xbf, 0x02, 0x88, 0x02, 0x84, 0x02, 0x00, 0x02, 0x4a,
    0x08, 0x02, 0x98, 0x7c, 0x6a, 0x20, 0x8a, 0xbe, 0x0a, 0x00, 0xa5, 0xbf, 0x82, 0x02, 0x04, 0x30,
    0x04, 0x00, 0x05, 0xee, 0x03, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xbf,
    0x09, 0x06, 0x06, 0x4a, 0x06, 0x80, 0x06, 0xee, 0x00, 0x00, 0x80, 0x01, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x00, 0xc1, 0xbf, 0x00, 0x00, 0xb0, 0xbf,
};

// ----------------------------------------------------------------------------
// Embedded RDNA4 (gfx1201) kernel 2: serving/k_stream_copy.asm
//   4x-unrolled pipelined global_load_b128 + global_store_b128 for PCIe BW.
//   Kernarg (16 B): { u64 jobs_ptr, u32 n_jobs, u32 wgs_shift }
//   Job (32 B):     { u64 src_va, u64 dst_va, u32 n_vec4, u32 _pad[3] }
// ----------------------------------------------------------------------------
static const uint8_t K_STREAM_COPY_BLOB[580] = {
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x0f, 0xe0, 0x84, 0x00, 0x00, 0x00, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x75, 0x00, 0x82, 0xbe, 0x00, 0x41, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8, 0x00, 0x00, 0xc7, 0xbf,
    0x02, 0x07, 0x08, 0x85, 0x08, 0x06, 0x09, 0xbf, 0x48, 0x00, 0xa2, 0xbf, 0x81, 0x07, 0x09, 0x84,
    0x09, 0x81, 0x8a, 0x80, 0x02, 0x0a, 0x0b, 0x8b, 0x08, 0x85, 0x0c, 0x84, 0x04, 0x0c, 0x04, 0x80,
    0x05, 0x80, 0x05, 0x82, 0x02, 0x43, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8, 0x02, 0x04, 0x00, 0xf4,
    0x10, 0x00, 0x00, 0xf8, 0x00, 0x00, 0xc7, 0xbf, 0x09, 0x88, 0x11, 0x84, 0x0b, 0x88, 0x12, 0x84,
    0x12, 0x00, 0x02, 0x4a, 0x11, 0x84, 0x13, 0x84, 0x11, 0x82, 0x14, 0x84, 0x80, 0x00, 0x95, 0xbe,
    0x15, 0x14, 0x16, 0x80, 0x10, 0x16, 0x0a, 0xbf, 0x23, 0x00, 0xa2, 0xbf, 0x84, 0x02, 0x04, 0x30,
    0x13, 0x04, 0x06, 0x4a, 0x13, 0x06, 0x28, 0x4a, 0x13, 0x28, 0x2a, 0x4a, 0x0c, 0xc0, 0x05, 0xee,
    0x04, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x0c, 0xc0, 0x05, 0xee, 0x08, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x0c, 0xc0, 0x05, 0xee, 0x0c, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00,
    0x0c, 0xc0, 0x05, 0xee, 0x10, 0x00, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00, 0x03, 0x00, 0xc0, 0xbf,
    0x0e, 0x40, 0x07, 0xee, 0x00, 0x00, 0x00, 0x02, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0xc0, 0xbf,
    0x0e, 0x40, 0x07, 0xee, 0x00, 0x00, 0x00, 0x04, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0xc0, 0xbf,
    0x0e, 0x40, 0x07, 0xee, 0x00, 0x00, 0x00, 0x06, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xbf,
    0x0e, 0x40, 0x07, 0xee, 0x00, 0x00, 0x00, 0x08, 0x15, 0x00, 0x00, 0x00, 0x14, 0x02, 0x02, 0x4a,
    0x16, 0x00, 0x95, 0xbe, 0xda, 0xff, 0xa0, 0xbf, 0x15, 0x10, 0x09, 0xbf, 0x0f, 0x00, 0xa2, 0xbf,
    0x10, 0x02, 0x98, 0x7c, 0x6a, 0x20, 0x97, 0xbe, 0x08, 0x00, 0xa5, 0xbf, 0x84, 0x02, 0x04, 0x30,
    0x0c, 0xc0, 0x05, 0xee, 0x04, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xbf,
    0x0e, 0x40, 0x07, 0xee, 0x00, 0x00, 0x00, 0x02, 0x02, 0x00, 0x00, 0x00, 0x17, 0x00, 0xfe, 0xbe,
    0x11, 0x02, 0x02, 0x4a, 0x15, 0x11, 0x15, 0x80, 0xef, 0xff, 0xa0, 0xbf, 0x00, 0x00, 0xc1, 0xbf,
    0x00, 0x00, 0xb0, 0xbf,
};

typedef struct {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t n_u32;
    uint32_t add_val;
} CopyAddArgs;

typedef struct {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t n_vec4;
    uint32_t _pad[3];
} WsCopyJob;

typedef struct {
    uint64_t jobs_ptr;
    uint32_t n_jobs;
    uint32_t wgs_shift;
} StreamCopyArgs;

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static uint64_t read_sysfs_u64(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned long long v = 0;
    if (fscanf(f, "%llu", &v) != 1) v = 0;
    fclose(f);
    return (uint64_t)v;
}

static void print_gpu_mem(const char *tag, uint32_t minor0, uint32_t minor1) {
    uint32_t minors[2] = { minor0, minor1 };
    for (int d = 0; d < 2; d++) {
        char p_vram[128], p_gtt[128];
        snprintf(p_vram, sizeof(p_vram), "/sys/class/drm/renderD%u/device/mem_info_vram_used", minors[d]);
        snprintf(p_gtt,  sizeof(p_gtt),  "/sys/class/drm/renderD%u/device/mem_info_gtt_used",  minors[d]);
        uint64_t vu = read_sysfs_u64(p_vram);
        uint64_t gu = read_sysfs_u64(p_gtt);
        printf("[GPU %d %s | renderD%u] VRAM_used=%.2f GiB, GTT_used=%.2f GiB\n",
               d, tag, minors[d],
               (double)vu / (1024.0 * 1024.0 * 1024.0),
               (double)gu / (1024.0 * 1024.0 * 1024.0));
    }
}

static void print_meminfo(const char *tag) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return;
    char line[256];
    unsigned long total_kb = 0, free_kb = 0, avail_kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemTotal:", 9) == 0) sscanf(line + 9, "%lu", &total_kb);
        else if (strncmp(line, "MemFree:", 8) == 0) sscanf(line + 8, "%lu", &free_kb);
        else if (strncmp(line, "MemAvailable:", 13) == 0) sscanf(line + 13, "%lu", &avail_kb);
    }
    fclose(f);
    printf("[MEM %s] Total=%.2f GiB, Free=%.2f GiB, Available=%.2f GiB\n",
           tag,
           (double)total_kb / (1024.0 * 1024.0),
           (double)free_kb / (1024.0 * 1024.0),
           (double)avail_kb / (1024.0 * 1024.0));
}

static uint32_t pat_u32(uint32_t idx, uint32_t seed) {
    return (seed ^ (idx * 0x9E3779B1u)) + (idx << 3);
}

static void die(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    kfd_fini();
    exit(1);
}

int main(void) {
    printf("================================================================\n");
    printf("  test_kfd_mgpu2: Dual-R9700 Zero-Libc KFD Runtime Verification\n");
    printf("================================================================\n");
    print_meminfo("before_init");

    // ------------------------------------------------------------------------
    // 1. Dual-GPU Init & Device Discovery Verification
    // ------------------------------------------------------------------------
    int64_t n = kfd_mgpu2_init(2);
    if (n != 2) {
        fprintf(stderr, "FAIL: kfd_mgpu2_init(2) returned %" PRId64 " (expected 2)\n", n);
        return 1;
    }
    if (kfd_get_num_devices() != 2 || kfd_get_device() != 0) {
        die("unexpected initial n_devs or cur_dev");
    }

    uint32_t dev_minors[2] = { 0, 0 };
    for (uint32_t d = 0; d < 2; d++) {
        uint32_t node = 0, gpu_id = 0, minor = 0, loc_id = 0;
        if (kfd_get_node_info(d, &node, &gpu_id, &minor, &loc_id) != 0) {
            die("kfd_get_node_info failed");
        }
        dev_minors[d] = minor;
        int64_t prev = kfd_set_device(d);
        if (prev < 0 || kfd_get_device() != d) die("kfd_set_device failed");
        uint32_t fd_kfd = 0, cur_gid = 0;
        kfd_get_device_info(&fd_kfd, &cur_gid);
        if (cur_gid != gpu_id) die("kfd_get_device_info gpu_id mismatch");
        printf("[DEV %u] kfd_node=%u gpu_id=%u renderD%u location_id=%u (bus %02x:%02x.%u) "
               "large_bar=%u hdp_ptr=0x%016" PRIx64 " fd_kfd=%u\n",
               d, node, gpu_id, minor, loc_id,
               (loc_id >> 8) & 0xFFu, (loc_id >> 3) & 0x1Fu, loc_id & 0x7u,
               kfd_large_bar, kfd_hdp_ptr, fd_kfd);
    }
    if (kfd_set_device(2) != -1) die("kfd_set_device(2) should fail with -1");
    if (kfd_set_device(0) != 1 || kfd_get_device() != 0) die("kfd_set_device(0) failed");

    // ------------------------------------------------------------------------
    // 2. Full Dual-GPU Memory Map Allocation
    //    - 24 GiB VRAM on Card 0
    //    - 27 GiB VRAM on Card 1
    //    - 30 GiB shared GTT_CACHED mapped to BOTH GPUs
    //    - 4 MiB shared GTT_COHERENT hop buffer mapped to BOTH GPUs
    //    - 320 MiB USERPTR slab on Card 0 (+ 4 MiB shared USERPTR on BOTH)
    // ------------------------------------------------------------------------
    const uint64_t SZ_24G   = 24ULL << 30;
    const uint64_t SZ_27G   = 27ULL << 30;
    const uint64_t SZ_30G   = 30ULL << 30;
    const uint64_t SZ_4M    = 4ULL << 20;
    const uint64_t SZ_320M  = 320ULL << 20;

    printf("\n--- [2] Dual-GPU Memory Map Allocation ---\n");
    kfd_set_device(0);
    void *vram0 = kfd_alloc(SZ_24G, KFD_ALLOC_VRAM);
    if (!vram0) die("Card 0: 24 GiB VRAM alloc failed");
    printf("  Card 0 VRAM (24 GiB)          : %p .. 0x%016" PRIx64 "\n",
           vram0, (uint64_t)(uintptr_t)vram0 + SZ_24G);

    kfd_set_device(1);
    void *vram1 = kfd_alloc(SZ_27G, KFD_ALLOC_VRAM);
    if (!vram1) die("Card 1: 27 GiB VRAM alloc failed");
    printf("  Card 1 VRAM (27 GiB)          : %p .. 0x%016" PRIx64 "\n",
           vram1, (uint64_t)(uintptr_t)vram1 + SZ_27G);

    void *gtt_30g = kfd_alloc_shared(SZ_30G, KFD_ALLOC_GTT_CACHED);
    if (!gtt_30g) die("Shared 30 GiB GTT_CACHED alloc failed");
    printf("  Shared GTT_CACHED (30 GiB)    : %p .. 0x%016" PRIx64 "\n",
           gtt_30g, (uint64_t)(uintptr_t)gtt_30g + SZ_30G);

    void *hop_buf = kfd_alloc_shared(SZ_4M, KFD_ALLOC_GTT_COHERENT);
    if (!hop_buf) die("Shared 4 MiB GTT_COHERENT hop alloc failed");
    memset(hop_buf, 0, SZ_4M);
    printf("  Shared GTT_COHERENT (4 MiB)   : %p .. 0x%016" PRIx64 "\n",
           hop_buf, (uint64_t)(uintptr_t)hop_buf + SZ_4M);

    kfd_set_device(0);
    void *userptr_320m = kfd_alloc(SZ_320M, KFD_ALLOC_USERPTR);
    if (!userptr_320m) die("Card 0: 320 MiB USERPTR alloc failed");
    printf("  Card 0 USERPTR (320 MiB)      : %p .. 0x%016" PRIx64 "\n",
           userptr_320m, (uint64_t)(uintptr_t)userptr_320m + SZ_320M);

    void *userptr_sh4m = kfd_alloc_shared(SZ_4M, KFD_ALLOC_USERPTR);
    if (!userptr_sh4m) die("Shared 4 MiB USERPTR alloc failed");
    printf("  Shared USERPTR (4 MiB)        : %p .. 0x%016" PRIx64 "\n",
           userptr_sh4m, (uint64_t)(uintptr_t)userptr_sh4m + SZ_4M);

    // Verify disjoint VA layout invariants
    uint64_t va_v0 = (uint64_t)(uintptr_t)vram0;
    uint64_t va_v1 = (uint64_t)(uintptr_t)vram1;
    uint64_t va_g30 = (uint64_t)(uintptr_t)gtt_30g;
    if (!(va_v0 >= 0x1000000000ULL && va_v0 < 0x2000000000ULL))
        die("Card 0 VRAM VA outside [0x10_0000_0000, 0x20_0000_0000)");
    if (!(va_v1 >= 0x2000000000ULL && va_v1 < 0x3000000000ULL))
        die("Card 1 VRAM VA outside [0x20_0000_0000, 0x30_0000_0000)");
    if (!(va_g30 >= 0x3000000000ULL && va_g30 < 0x8000000000ULL))
        die("Shared GTT VA outside [0x30_0000_0000, 0x80_0000_0000)");

    // Load both RDNA4 kernels into ONE shared executable GTT buffer (visible to BOTH GPUs!)
    void *code_copy_add = kfd_alloc_shared(4096, KFD_ALLOC_GTT_EXEC);
    void *code_stream   = kfd_alloc_shared(4096, KFD_ALLOC_GTT_EXEC);
    if (!code_copy_add || !code_stream) die("Shared GTT_EXEC kernel alloc failed");
    memset(code_copy_add, 0, 4096);
    memset(code_stream, 0, 4096);
    memcpy(code_copy_add, K_COPY_ADD_U32_BLOB, sizeof(K_COPY_ADD_U32_BLOB));
    memcpy(code_stream, K_STREAM_COPY_BLOB, sizeof(K_STREAM_COPY_BLOB));
    printf("  Shared Kernels (GTT_EXEC)     : k_copy_add=%p, k_stream_copy=%p\n",
           code_copy_add, code_stream);

    print_meminfo("after_allocs");
    print_gpu_mem("after_allocs", dev_minors[0], dev_minors[1]);

    // Carve sub-buffers inside the 4 MiB coherent shared hop buffer
    uint8_t *hop_base = (uint8_t *)hop_buf;
    const uint32_t HOP_BYTES = 40 * 1024;           // 40 KiB
    const uint32_t HOP_N_U32 = HOP_BYTES / 4;       // 10,240 u32s (40 WGs x 256 threads)
    uint32_t *hop_src = (uint32_t *)(hop_base + 0x000000);
    uint32_t *hop_a   = (uint32_t *)(hop_base + 0x010000);
    uint32_t *hop_b   = (uint32_t *)(hop_base + 0x020000);
    uint32_t *hop_c   = (uint32_t *)(hop_base + 0x030000);
    uint32_t *ver0    = (uint32_t *)(hop_base + 0x040000);
    uint32_t *ver1    = (uint32_t *)(hop_base + 0x060000);
    CopyAddArgs *ka0  = (CopyAddArgs *)(hop_base + 0x100000);
    CopyAddArgs *ka1  = (CopyAddArgs *)(hop_base + 0x101000);
    StreamCopyArgs *ska0 = (StreamCopyArgs *)(hop_base + 0x102000);
    StreamCopyArgs *ska1 = (StreamCopyArgs *)(hop_base + 0x103000);
    WsCopyJob *job0      = (WsCopyJob *)(hop_base + 0x104000);
    WsCopyJob *job1      = (WsCopyJob *)(hop_base + 0x105000);

    // ------------------------------------------------------------------------
    // 3. Cross-Card 40 KiB Coherent Hop & USERPTR Verification
    // ------------------------------------------------------------------------
    printf("\n--- [3] Cross-Card 40 KiB Coherent Hop & USERPTR Verification ---\n");
    for (uint32_t i = 0; i < HOP_N_U32; i++) {
        hop_src[i] = pat_u32(i, 0xCAFEBABEu);
        hop_a[i] = 0xDEADBEEFu;
        hop_b[i] = 0xDEADBEEFu;
        hop_c[i] = 0xDEADBEEFu;
    }

    // Step 3a: Card 0 writes hop_src -> hop_a (+0)
    kfd_set_device(0);
    ka0->src_va = (uint64_t)(uintptr_t)hop_src;
    ka0->dst_va = (uint64_t)(uintptr_t)hop_a;
    ka0->n_u32  = HOP_N_U32;
    ka0->add_val = 0;
    if (kfd_enqueue(code_copy_add, ka0, HOP_N_U32, 256, 0, 2) != 0) die("Card 0 hop enqueue failed");
    kfd_kick();
    if (kfd_sync() != 0) die("Card 0 hop sync failed");

    // Step 3b: Card 1 reads hop_a, adds 1, writes hop_b
    kfd_set_device(1);
    ka1->src_va = (uint64_t)(uintptr_t)hop_a;
    ka1->dst_va = (uint64_t)(uintptr_t)hop_b;
    ka1->n_u32  = HOP_N_U32;
    ka1->add_val = 1;
    if (kfd_enqueue(code_copy_add, ka1, HOP_N_U32, 256, 0, 2) != 0) die("Card 1 hop enqueue failed");
    kfd_kick();
    if (kfd_sync() != 0) die("Card 1 hop sync failed");

    for (uint32_t i = 0; i < HOP_N_U32; i++) {
        uint32_t exp = hop_src[i] + 1u;
        if (hop_b[i] != exp) {
            fprintf(stderr, "FAIL: Card0->Card1 hop mismatch at %u: got 0x%08x exp 0x%08x\n",
                    i, hop_b[i], exp);
            die("hop Card0->Card1 mismatch");
        }
    }

    // Step 3c: Switch back to Card 0, read hop_b, add 2, write hop_c
    kfd_set_device(0);
    ka0->src_va = (uint64_t)(uintptr_t)hop_b;
    ka0->dst_va = (uint64_t)(uintptr_t)hop_c;
    ka0->n_u32  = HOP_N_U32;
    ka0->add_val = 2;
    if (kfd_dispatch(code_copy_add, ka0, HOP_N_U32, 256, 0) != 0) die("Card 0 return hop failed");

    for (uint32_t i = 0; i < HOP_N_U32; i++) {
        uint32_t exp = hop_src[i] + 3u;
        if (hop_c[i] != exp) {
            fprintf(stderr, "FAIL: Card1->Card0 hop mismatch at %u: got 0x%08x exp 0x%08x\n",
                    i, hop_c[i], exp);
            die("hop Card1->Card0 mismatch");
        }
    }
    printf("  [PASS] 40 KiB Card0 -> hop_a -> Card1 (+1) -> hop_b -> Card0 (+2) -> hop_c: %u/%u u32s exact!\n",
           HOP_N_U32, HOP_N_U32);

    // Step 3d: Verify 320 MiB USERPTR on Card 0 (at offset 0 and offset 319 MiB)
    uint32_t *up0_lo = (uint32_t *)((uint8_t *)userptr_320m);
    uint32_t *up0_hi = (uint32_t *)((uint8_t *)userptr_320m + (319ULL << 20));
    for (uint32_t i = 0; i < 4096; i++) {
        up0_lo[i] = pat_u32(i, 0x11112222u);
        up0_hi[i] = pat_u32(i, 0x33334444u);
    }
    kfd_set_device(0);
    ka0->src_va = (uint64_t)(uintptr_t)up0_hi;
    ka0->dst_va = (uint64_t)(uintptr_t)ver0;
    ka0->n_u32  = 4096;
    ka0->add_val = 7;
    if (kfd_dispatch(code_copy_add, ka0, 4096, 256, 0) != 0) die("Card 0 USERPTR dispatch failed");
    for (uint32_t i = 0; i < 4096; i++) {
        if (ver0[i] != up0_hi[i] + 7u) die("Card 0 320 MiB USERPTR mismatch");
    }

    // Step 3e: Verify 4 MiB shared USERPTR read/write from BOTH Card 0 and Card 1
    uint32_t *ups_in  = (uint32_t *)((uint8_t *)userptr_sh4m);
    uint32_t *ups_mid = (uint32_t *)((uint8_t *)userptr_sh4m + 0x10000);
    uint32_t *ups_out = (uint32_t *)((uint8_t *)userptr_sh4m + 0x20000);
    for (uint32_t i = 0; i < 4096; i++) ups_in[i] = pat_u32(i, 0x55AA1234u);
    kfd_set_device(0);
    ka0->src_va = (uint64_t)(uintptr_t)ups_in;
    ka0->dst_va = (uint64_t)(uintptr_t)ups_mid;
    ka0->n_u32  = 4096;
    ka0->add_val = 10;
    if (kfd_dispatch(code_copy_add, ka0, 4096, 256, 0) != 0) die("Shared USERPTR Card 0 failed");
    kfd_set_device(1);
    ka1->src_va = (uint64_t)(uintptr_t)ups_mid;
    ka1->dst_va = (uint64_t)(uintptr_t)ups_out;
    ka1->n_u32  = 4096;
    ka1->add_val = 20;
    if (kfd_dispatch(code_copy_add, ka1, 4096, 256, 0) != 0) die("Shared USERPTR Card 1 failed");
    for (uint32_t i = 0; i < 4096; i++) {
        if (ups_out[i] != ups_in[i] + 30u) die("Shared USERPTR Card0->Card1 mismatch");
    }
    printf("  [PASS] 320 MiB Card0 USERPTR (offset 319 MiB) & 4 MiB Shared USERPTR (Card0->Card1): exact!\n");

    // ------------------------------------------------------------------------
    // 4. 30 GiB Shared GTT_CACHED Verification (offset 0 & offset 29 GiB on BOTH cards)
    //    Also round-trips through high offsets of 24 GiB VRAM (Card 0) and 27 GiB VRAM (Card 1)!
    // ------------------------------------------------------------------------
    printf("\n--- [4] 30 GiB Shared GTT_CACHED + 24G/27G VRAM Verification ---\n");
    const uint32_t CHK_N = 16384; // 64 KiB
    const uint64_t OFF_29G = 29ULL << 30;
    const uint64_t OFF_V0_HI = 23ULL << 30;
    const uint64_t OFF_V1_HI = 26ULL << 30;

    uint32_t *gtt_off0   = (uint32_t *)((uint8_t *)gtt_30g);
    uint32_t *gtt_off29g = (uint32_t *)((uint8_t *)gtt_30g + OFF_29G);
    for (uint32_t i = 0; i < CHK_N; i++) {
        gtt_off0[i]   = pat_u32(i, 0x0000F00Du);
        gtt_off29g[i] = pat_u32(i, 0x2929BEEFu);
    }

    const uint64_t gtt_offsets[2] = { 0ULL, OFF_29G };
    const char *off_names[2] = { "0 GiB", "29 GiB" };
    for (int oi = 0; oi < 2; oi++) {
        uint64_t gva = (uint64_t)(uintptr_t)gtt_30g + gtt_offsets[oi];
        uint32_t *ref = (uint32_t *)((uint8_t *)gtt_30g + gtt_offsets[oi]);

        // Card 0: GTT_CACHED[off] -> Card 0 VRAM[23 GiB] (+100) -> ver0 (+5)
        kfd_set_device(0);
        ka0->src_va = gva;
        ka0->dst_va = va_v0 + OFF_V0_HI;
        ka0->n_u32  = CHK_N;
        ka0->add_val = 100;
        if (kfd_enqueue(code_copy_add, ka0, CHK_N, 256, 0, 3) != 0) die("Card 0 GTT->VRAM enqueue failed");
        if (kfd_sync() != 0) die("Card 0 GTT->VRAM sync failed");

        ka0->src_va = va_v0 + OFF_V0_HI;
        ka0->dst_va = (uint64_t)(uintptr_t)ver0;
        ka0->n_u32  = CHK_N;
        ka0->add_val = 5;
        if (kfd_enqueue(code_copy_add, ka0, CHK_N, 256, 0, 1) != 0) die("Card 0 VRAM->ver0 enqueue failed");
        if (kfd_sync() != 0) die("Card 0 VRAM->ver0 sync failed");

        // Card 1: GTT_CACHED[off] -> Card 1 VRAM[26 GiB] (+200) -> ver1 (+9)
        kfd_set_device(1);
        ka1->src_va = gva;
        ka1->dst_va = va_v1 + OFF_V1_HI;
        ka1->n_u32  = CHK_N;
        ka1->add_val = 200;
        if (kfd_enqueue(code_copy_add, ka1, CHK_N, 256, 0, 3) != 0) die("Card 1 GTT->VRAM enqueue failed");
        if (kfd_sync() != 0) die("Card 1 GTT->VRAM sync failed");

        ka1->src_va = va_v1 + OFF_V1_HI;
        ka1->dst_va = (uint64_t)(uintptr_t)ver1;
        ka1->n_u32  = CHK_N;
        ka1->add_val = 9;
        if (kfd_enqueue(code_copy_add, ka1, CHK_N, 256, 0, 1) != 0) die("Card 1 VRAM->ver1 enqueue failed");
        if (kfd_sync() != 0) die("Card 1 VRAM->ver1 sync failed");

        for (uint32_t i = 0; i < CHK_N; i++) {
            if (ver0[i] != ref[i] + 105u) {
                fprintf(stderr, "FAIL: Card 0 GTT_CACHED[%s] mismatch at %u: got 0x%08x exp 0x%08x\n",
                        off_names[oi], i, ver0[i], ref[i] + 105u);
                die("Card 0 GTT_CACHED mismatch");
            }
            if (ver1[i] != ref[i] + 209u) {
                fprintf(stderr, "FAIL: Card 1 GTT_CACHED[%s] mismatch at %u: got 0x%08x exp 0x%08x\n",
                        off_names[oi], i, ver1[i], ref[i] + 209u);
                die("Card 1 GTT_CACHED mismatch");
            }
        }
        printf("  [PASS] 30 GiB Shared GTT_CACHED @ %s: Card0 (->VRAM@23G) & Card1 (->VRAM@26G) %u/%u exact!\n",
               off_names[oi], CHK_N, CHK_N);
    }

    // ------------------------------------------------------------------------
    // 5a. Benchmark: 1,000 Back-to-Back 40 KiB Cross-Card Round Trips
    //     Card 0 (hop_b -> hop_a, +1) -> Card 1 (hop_a -> hop_b, +1)
    // ------------------------------------------------------------------------
    printf("\n--- [5a] 1,000 Back-to-Back 40 KiB Cross-Card Round-Trip Benchmark ---\n");
    const int WARMUP_RT = 50;
    const int BENCH_RT  = 1000;
    double *hop_lat = (double *)malloc((size_t)(BENCH_RT * 2) * sizeof(double));
    if (!hop_lat) die("malloc hop_lat failed");

    const uint32_t barriers[2] = { 3u, 1u };
    const char *bar_names[2]   = { "GL2_ONLY (barrier=3)", "BAR/UC (barrier=1)" };

    for (int bi = 0; bi < 2; bi++) {
        uint32_t bar = barriers[bi];
        for (uint32_t i = 0; i < HOP_N_U32; i++) {
            hop_b[i] = pat_u32(i, 0x77770000u + (uint32_t)bi);
            hop_a[i] = 0;
        }
        ka0->src_va = (uint64_t)(uintptr_t)hop_b;
        ka0->dst_va = (uint64_t)(uintptr_t)hop_a;
        ka0->n_u32  = HOP_N_U32;
        ka0->add_val = 1;

        ka1->src_va = (uint64_t)(uintptr_t)hop_a;
        ka1->dst_va = (uint64_t)(uintptr_t)hop_b;
        ka1->n_u32  = HOP_N_U32;
        ka1->add_val = 1;

        // Warmup
        for (int it = 0; it < WARMUP_RT; it++) {
            kfd_set_device(0);
            if (kfd_enqueue(code_copy_add, ka0, HOP_N_U32, 256, 0, bar) != 0) die("warmup c0 enqueue");
            if (kfd_sync() != 0) die("warmup c0 sync");
            kfd_set_device(1);
            if (kfd_enqueue(code_copy_add, ka1, HOP_N_U32, 256, 0, bar) != 0) die("warmup c1 enqueue");
            if (kfd_sync() != 0) die("warmup c1 sync");
        }

        // Timed 1,000 round trips (= 2,000 cross-card hops)
        double sum_c0 = 0.0, sum_c1 = 0.0;
        double t_all_0 = now_us();
        for (int it = 0; it < BENCH_RT; it++) {
            double t0 = now_us();
            kfd_set_device(0);
            if (kfd_enqueue(code_copy_add, ka0, HOP_N_U32, 256, 0, bar) != 0) die("bench c0 enqueue");
            if (kfd_sync() != 0) die("bench c0 sync");
            double t1 = now_us();

            kfd_set_device(1);
            if (kfd_enqueue(code_copy_add, ka1, HOP_N_U32, 256, 0, bar) != 0) die("bench c1 enqueue");
            if (kfd_sync() != 0) die("bench c1 sync");
            double t2 = now_us();

            double d0 = t1 - t0;
            double d1 = t2 - t1;
            sum_c0 += d0;
            sum_c1 += d1;
            hop_lat[2 * it + 0] = d0;
            hop_lat[2 * it + 1] = d1;
        }
        double t_all_1 = now_us();

        // Exact bit-for-bit verification after (WARMUP_RT + BENCH_RT) * 2 hops!
        uint32_t expected_delta = (uint32_t)((WARMUP_RT + BENCH_RT) * 2);
        for (uint32_t i = 0; i < HOP_N_U32; i++) {
            uint32_t exp = pat_u32(i, 0x77770000u + (uint32_t)bi) + expected_delta;
            if (hop_b[i] != exp) {
                fprintf(stderr, "FAIL: %s mismatch at %u after %u hops: got 0x%08x exp 0x%08x\n",
                        bar_names[bi], i, expected_delta, hop_b[i], exp);
                die("1000-RT hop verification failed");
            }
        }

        double total_us = t_all_1 - t_all_0;
        double rt_us = total_us / (double)BENCH_RT;
        double avg_hop_us = total_us / (double)(BENCH_RT * 2);
        qsort(hop_lat, (size_t)(BENCH_RT * 2), sizeof(double), cmp_double);
        double p50 = hop_lat[BENCH_RT];
        double p99 = hop_lat[(int)(BENCH_RT * 2 * 0.99)];
        double mn  = hop_lat[0];
        double mx  = hop_lat[BENCH_RT * 2 - 1];
        printf("  [%s] 1000 RTs (2000 hops, 40 KiB, exact +%u):\n"
               "      RT=%.2f us | hop avg=%.2f us (Card0=%.2f us, Card1=%.2f us) | "
               "min=%.2f, p50=%.2f, p99=%.2f, max=%.2f us\n",
               bar_names[bi], expected_delta, rt_us, avg_hop_us,
               sum_c0 / (double)BENCH_RT, sum_c1 / (double)BENCH_RT,
               mn, p50, p99, mx);
    }
    free(hop_lat);

    // ------------------------------------------------------------------------
    // 5b. PCIe Read Bandwidth Benchmark: Shared GTT_CACHED -> Card 0 vs Card 1 VRAM
    // ------------------------------------------------------------------------
    printf("\n--- [5b] PCIe Read Bandwidth Benchmark (256 MiB Shared GTT_CACHED -> VRAM) ---\n");
    const uint64_t BW_BYTES = 256ULL << 20;
    const uint32_t BW_VEC4  = (uint32_t)(BW_BYTES >> 4);
    const uint32_t WGS_SHIFT = 6; // 64 WGs x 256 threads = 16,384 threads
    const uint32_t GRID_X = (1u << WGS_SHIFT) * 256u;
    const int BW_WARM = 3;
    const int BW_ITER = 10;

    // Pre-fault the 256 MiB window in gtt_30g (at offset 1 GiB) with known data
    const uint64_t BW_GTT_OFF = 1ULL << 30;
    uint8_t *bw_src_cpu = (uint8_t *)gtt_30g + BW_GTT_OFF;
    memset(bw_src_cpu, 0x5A, BW_BYTES);
    ((uint32_t *)bw_src_cpu)[0] = 0x12345678u;
    ((uint32_t *)bw_src_cpu)[(BW_BYTES / 4) - 1] = 0x87654321u;

    for (uint32_t d = 0; d < 2; d++) {
        kfd_set_device(d);
        WsCopyJob *job = (d == 0) ? job0 : job1;
        StreamCopyArgs *ska = (d == 0) ? ska0 : ska1;
        uint64_t dst_vram = (d == 0) ? va_v0 : va_v1;

        job->src_va = (uint64_t)(uintptr_t)bw_src_cpu;
        job->dst_va = dst_vram;
        job->n_vec4 = BW_VEC4;
        job->_pad[0] = job->_pad[1] = job->_pad[2] = 0;

        ska->jobs_ptr  = (uint64_t)(uintptr_t)job;
        ska->n_jobs    = 1;
        ska->wgs_shift = WGS_SHIFT;

        for (int it = 0; it < BW_WARM; it++) {
            if (kfd_enqueue(code_stream, ska, GRID_X, 256, 0, 3) != 0) die("bw warmup enqueue");
            if (kfd_sync() != 0) die("bw warmup sync");
        }

        double best_gbps = 0.0;
        double sum_us = 0.0;
        for (int it = 0; it < BW_ITER; it++) {
            double t0 = now_us();
            if (kfd_enqueue(code_stream, ska, GRID_X, 256, 0, 3) != 0) die("bw bench enqueue");
            if (kfd_sync() != 0) die("bw bench sync");
            double dt_us = now_us() - t0;
            sum_us += dt_us;
            double gbps = ((double)BW_BYTES / 1e9) / (dt_us * 1e-6);
            if (gbps > best_gbps) best_gbps = gbps;
        }
        double avg_us = sum_us / (double)BW_ITER;
        double avg_gbps = ((double)BW_BYTES / 1e9) / (avg_us * 1e-6);

        // Spot-check first & last word copied into VRAM via k_copy_add_u32
        CopyAddArgs *ka = (d == 0) ? ka0 : ka1;
        ka->src_va = dst_vram;
        ka->dst_va = (uint64_t)(uintptr_t)ver0;
        ka->n_u32  = 256;
        ka->add_val = 0;
        if (kfd_dispatch(code_copy_add, ka, 256, 256, 0) != 0) die("bw verify lo failed");
        if (ver0[0] != 0x12345678u) die("bw verify first u32 mismatch");

        ka->src_va = dst_vram + BW_BYTES - 1024;
        ka->dst_va = (uint64_t)(uintptr_t)ver1;
        ka->n_u32  = 256;
        ka->add_val = 0;
        if (kfd_dispatch(code_copy_add, ka, 256, 256, 0) != 0) die("bw verify hi failed");
        if (ver1[255] != 0x87654321u) die("bw verify last u32 mismatch");

        uint32_t node = 0, loc = 0;
        kfd_get_node_info(d, &node, NULL, NULL, &loc);
        printf("  [Card %u | node=%u | bus %02x:%02x.%u] 256 MiB GTT_CACHED->VRAM: "
               "avg=%.2f GB/s (%.2f ms), peak=%.2f GB/s [verified]\n",
               d, node, (loc >> 8) & 0xFFu, (loc >> 3) & 0x1Fu, loc & 0x7u,
               avg_gbps, avg_us / 1e3, best_gbps);
    }

    // ------------------------------------------------------------------------
    // 6. Clean Teardown & Single-GPU kfd_init() Re-Init Sanity Check
    // ------------------------------------------------------------------------
    printf("\n--- [6] Teardown & Single-GPU ABI Compatibility Check ---\n");
    kfd_fini();
    if (kfd_get_num_devices() != 0) die("kfd_fini did not reset n_devs");
    print_meminfo("after_fini");
    print_gpu_mem("after_fini", dev_minors[0], dev_minors[1]);

    int64_t rc_single = kfd_init();
    if (rc_single != 0) {
        fprintf(stderr, "FAIL: single-GPU kfd_init() after kfd_fini() returned %" PRId64 "\n", rc_single);
        return 1;
    }
    if (kfd_get_num_devices() != 1 || kfd_get_device() != 0) die("kfd_init() wrong dev count");
    uint32_t snode = 0, sgid = 0;
    kfd_get_node_info(0, &snode, &sgid, NULL, NULL);
    printf("  [PASS] kfd_init() single-GPU compat: n_devs=1, dev0=node %u (gpu_id=%u)\n", snode, sgid);
    kfd_fini();

    printf("\nALL TESTS PASSED!\n");
    return 0;
}
