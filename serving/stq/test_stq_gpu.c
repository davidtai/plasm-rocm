// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// serving/stq/test_stq_gpu.c - Live Hardware Bit-Exact Parity & Bandwidth
// Harness for STQ Kernels on RDNA4 (gfx1201) and RDNA3.5 (gfx1151).
//
// Links directly against Plasm's zero-libc kfd.o (arch/gfx1201/runtime/kfd.asm
// or arch/gfx1151/runtime/kfd.asm). Zero ROCm, zero HIP.
// ============================================================================

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// --- Plasm KFD Runtime ABI (arch/gfx1201/runtime/kfd.asm & arch/gfx1151/runtime/kfd.asm) ---
extern int64_t kfd_init(void);
extern void *kfd_alloc(uint64_t size, uint64_t flags);
extern int64_t kfd_dispatch(void *kernel_desc_va, void *kernarg_va,
                            uint32_t grid_x, uint32_t block_x, uint32_t lds_bytes);
extern int64_t kfd_enqueue(void *kernel_desc_va, void *kernarg_va,
                           uint32_t grid_x, uint32_t block_x, uint32_t lds_bytes,
                           uint32_t barrier_flag);
extern void kfd_kick(void);
extern int64_t kfd_sync(void);
extern void kfd_fini(void);

#ifdef STQ_ARCH_GFX1201
extern void kfd_hdp_flush(void);
static inline void stq_hdp_flush(void) { kfd_hdp_flush(); }
#else
static inline void stq_hdp_flush(void) {}
#endif

#define KFD_ALLOC_GTT_COHERENT 0xA6000002ULL
#define KFD_ALLOC_GTT_EXEC     0xE6000002ULL
#define KFD_ALLOC_VRAM_PUBLIC  0xB0000001ULL

// --- Pinned STQ Tables (verified against Sushi codebook_tables.zig) ---
typedef struct {
    uint32_t mult;
    uint32_t rshift; // (32 - rot) & 31
    uint32_t mask0;
    uint32_t mask1;
} Pair1GpuRow;

static const Pair1GpuRow PAIR1_GPU_TABLE[21] = {
    {0x58F41BF3u, 29u, 0x8ED78C13u, 0x8EEE8C03u}, // n=24
    {0x58F41BF3u, 29u, 0x8ED78C13u, 0x8EEE8C03u}, // n=26
    {0x7AA2BE15u, 29u, 0x8ED78C13u, 0x8ECE8C03u}, // n=28
    {0x7B229E11u, 29u, 0x8ED78C13u, 0x8ECE8C03u}, // n=30
    {0x3B22BE15u, 29u, 0x8ED78C13u, 0x8ECE8C03u}, // n=32
    {0x46C63E17u, 13u, 0x8F9A8E6Eu, 0x8E258FFEu}, // n=34
    {0x46C63E17u, 13u, 0x8F9A8E6Eu, 0x8E258FFEu}, // n=36
    {0x46C63E17u, 13u, 0x8E6E8F9Au, 0x8E258FFEu}, // n=38
    {0x46C63E17u, 13u, 0x8F9A8E6Eu, 0x8E258FFEu}, // n=40
    {0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu}, // n=42
    {0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu}, // n=44
    {0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu}, // n=46
    {0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu}, // n=48
    {0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu}, // n=50
    {0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu}, // n=52
    {0xF75D60FFu, 13u, 0x8E6E8F9Au, 0x8E258FFEu}, // n=54
    {0x82439F67u, 13u, 0x8E6E8F9Au, 0x8E258FAEu}, // n=56
    {0xE2C7FC0Du, 13u, 0x8F408FB0u, 0x8F918F89u}, // n=58
    {0xE2C7FC0Du, 13u, 0x8F408FA0u, 0x8F118FC9u}, // n=60
    {0xE2C7FC0Du, 13u, 0x8F408FA0u, 0x8F118FC9u}, // n=62
    {0xE2C7FC0Du, 13u, 0x8F408FA0u, 0x8F118FC9u}, // n=64
};

typedef struct {
    uint32_t mult;
    uint32_t mask;
} Spec1Row;

static const Spec1Row SPEC1_W15_TABLE[57] = {
    {0x84D1CF89u, 0x8FE08947u}, {0x84C1CF49u, 0x8FE48A47u}, {0x84D1CFE9u, 0x8FE08A47u},
    {0x84D1CFC9u, 0x8FF08B67u}, {0x84C1CF49u, 0x8FE08B47u}, {0x84C1CF99u, 0x8FA08B66u},
    {0x862C1D37u, 0x8FF28C50u}, {0x84641FB7u, 0x8FA08C40u}, {0x846C1FA7u, 0x8FE08C80u},
    {0x844C1FD7u, 0x8FFE8C98u}, {0x846C1FA7u, 0x8FFE8D10u}, {0x845C1F77u, 0x8FFA8E10u},
    {0x843C1FA7u, 0x8FFE8E40u}, {0x843C1FA7u, 0x8FFE8E40u}, {0x842C1FC7u, 0x8FFF8F00u},
    {0x843C1FB7u, 0x8FFE8F10u}, {0x84181FB5u, 0x8FE08F80u}, {0x84081F75u, 0x8FFA8F72u},
    {0x84081F75u, 0x8FD68FD0u}, {0x84241F27u, 0x8FFC8FC0u}, {0x84081F73u, 0x8FE08F80u},
    {0x84081F75u, 0x8FBE8FF0u}, {0x3FED4CEFu, 0x8FE08FE0u}, {0x3FED4CEFu, 0x8FC18FF2u},
    {0x3FED4CEFu, 0x8FF08FF0u}, {0x3FED4CEFu, 0x8FE28FF0u}, {0x3FED4CEFu, 0x8FE08FE0u},
    {0x80081B7Bu, 0x8FF08FC8u}, {0x80081B7Bu, 0x8FF48FC0u}, {0x400036CBu, 0x8F448FFFu},
    {0x400036CBu, 0x8FE48FFFu}, {0x400036CBu, 0x8F448FF9u}, {0x8000387Bu, 0x8FE08FF7u},
    {0x8000387Bu, 0x8FC08FEEu}, {0x80003779u, 0x8FE88FFEu}, {0x80003779u, 0x8FC88FFCu},
    {0x80003779u, 0x8FCA8FFCu}, {0x80003779u, 0x8FCC8FFEu}, {0x80003879u, 0x8FFC8FEFu},
    {0x50003851u, 0x8FF98FFFu}, {0xD0003751u, 0x8FF98FFFu}, {0x50003851u, 0x8FF98FF6u},
    {0xD0003931u, 0x8FF98FFFu}, {0xD0003931u, 0x8FF98FFAu}, {0xD0003931u, 0x8FF48FFAu},
    {0x300031B1u, 0x8FFB8FFCu}, {0x300031B1u, 0x8FFA8FFEu}, {0x300031B1u, 0x8FFB8FFCu},
    {0xC00031F1u, 0x8FFE8FFAu}, {0x400031F1u, 0x8FFE8FFEu}, {0x400031F1u, 0x8FFE8FFEu},
    {0x40003931u, 0x8FFC8FFCu}, {0x40003931u, 0x8FFC8FFCu}, {0x40003931u, 0x8FF88FFEu},
    {0x40003931u, 0x8FF88FFCu}, {0x80003811u, 0x8FFC8FFCu}, {0x80003811u, 0x8FFC8FFCu},
};

static const Spec1Row SPEC1_W16_TABLE[57] = {
    {0x84851707u, 0x8FFE8AD0u}, {0x7B7F1635u, 0x8FFE8BD0u}, {0x79A0E3C5u, 0x8FFE8AC0u},
    {0x899D2319u, 0x8FFE8BD8u}, {0x862D1C19u, 0x8FEE8C30u}, {0x862D1D37u, 0x8FEE8C30u},
    {0x862D1D37u, 0x8FFE8C10u}, {0x842F1F37u, 0x8FFC8D10u}, {0x840F1F67u, 0x8FFC8D10u},
    {0x844F1F77u, 0x8FFE8D40u}, {0x840D1F37u, 0x8FFE8E10u}, {0x84091F33u, 0x8FE88E00u},
    {0x844D1F77u, 0x8FE08E00u}, {0x843C1FA7u, 0x8FFE8E40u}, {0x844C1F7Fu, 0x8FFC8F02u},
    {0x841C1FB9u, 0x8FE88F04u}, {0x842C1FC7u, 0x8FFE8FD0u}, {0x83FC1FA3u, 0x8FFE8FD0u},
    {0x83FC1FA3u, 0x8FFE8FC1u}, {0x83FC1FA3u, 0x8FFE8FD0u}, {0x83FC1FA3u, 0x8FEE8FC0u},
    {0x84061F77u, 0x8FD08F80u}, {0x84081F6Fu, 0x8FFE8FC0u}, {0x84081F25u, 0x8FFE8FE0u},
    {0x83F81F6Fu, 0x8FF48FC0u}, {0x83F81F6Fu, 0x8FF68FE0u}, {0x83F81F6Fu, 0x8FEE8FE0u},
    {0x7E2BEFF9u, 0x8FE18FE6u}, {0x84081F91u, 0x8FFE8FD4u}, {0x80081E93u, 0x8FEA8FF0u},
    {0x84081FB7u, 0x8FF28FFDu}, {0x84069F27u, 0x8FE48FD0u}, {0x80040719u, 0x8FF08FF8u},
    {0xD0001BCFu, 0x8FFA8FFCu}, {0xD0001BCFu, 0x8FF68FFCu}, {0xB0001BEFu, 0x8FDE8FF6u},
    {0x80001B61u, 0x8FFE8FFDu}, {0x80001B9Fu, 0x8FFE8FF0u}, {0x80001BCFu, 0x8FDE8FFCu},
    {0x8000189Fu, 0x8FEE8FE0u}, {0xC0001B27u, 0x8FF88FF4u}, {0xD0001A91u, 0x8FFE8FF0u},
    {0xB0001BEFu, 0x8FFE8FE4u}, {0xD0001871u, 0x8FDC8FF8u}, {0xD0001871u, 0x8FFE8FF8u},
    {0xD0001871u, 0x8FFC8FFFu}, {0xD0001871u, 0x8FFC8FFFu}, {0xB00018EFu, 0x8FF48FFCu},
    {0x30001867u, 0x8FFE8FFEu}, {0xB00018EFu, 0x8FFA8FF8u}, {0xB00018EFu, 0x8FFE8FF8u},
    {0xB00018EFu, 0x8FFE8FF9u}, {0xB00018EFu, 0x8FFC8FF8u}, {0xB00018EFu, 0x8FFE8FF8u},
    {0x40001809u, 0x8FFE8FFCu}, {0xB00018BFu, 0x8FFE8FFCu}, {0x80001871u, 0x8FFC8FFAu},
};

// --- Exact IEEE-754 binary16 conversions (bit-exact with Sushi / IEEE RNE) ---
static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                shift++;
            }
            mant &= 0x3FFu;
            uint32_t fexp = (uint32_t)(127 - 14 - shift);
            bits = sign | (fexp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static uint16_t f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 128) {
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u | (mant >> 13));
    }
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp >= -14) {
        uint32_t he = (uint32_t)(exp + 15);
        uint32_t hm = mant >> 13;
        uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
            hm++;
            if (hm == 0x400u) {
                hm = 0;
                he++;
                if (he >= 31) return (uint16_t)(sign | 0x7C00u);
            }
        }
        return (uint16_t)(sign | (he << 10) | hm);
    }
    if (exp < -25) return (uint16_t)sign;
    uint32_t full = 0x800000u | mant;
    int shift = -14 - exp + 13; // 14..24
    uint32_t hm = full >> shift;
    uint32_t half_bit = 1u << (shift - 1);
    uint32_t rem = full & ((1u << shift) - 1u);
    if (rem > half_bit || (rem == half_bit && (hm & 1u))) hm++;
    return (uint16_t)(sign | hm);
}

static uint16_t f32_to_f16_rtz(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 128) return (uint16_t)(sign | (mant ? (0x7E00u | (mant >> 13)) : 0x7C00u));
    if (exp > 15) return (uint16_t)(sign | 0x7BFFu);
    if (exp >= -14) return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | (mant >> 13));
    if (exp < -24) return (uint16_t)sign;
    uint32_t full = 0x800000u | mant;
    return (uint16_t)(sign | (full >> (-14 - exp + 13)));
}

static uint16_t half_sum_scaled(uint32_t halves) {
    float lo = f16_to_f32((uint16_t)(halves & 0xFFFFu));
    float hi = f16_to_f32((uint16_t)(halves >> 16));
    uint16_t s = f32_to_f16(lo + hi);
    return f32_to_f16(f16_to_f32(s) * 4096.0f);
}

static void decode_pair_cpu(uint32_t cw, const Pair1GpuRow *r, uint16_t *w0, uint16_t *w1) {
    uint32_t p = cw * r->mult;
    uint32_t rot = (32u - r->rshift) & 31u;
    uint32_t rp = rot ? ((p << rot) | (p >> (32u - rot))) : p;
    *w0 = half_sum_scaled(p & r->mask0);
    *w1 = half_sum_scaled(rp & r->mask1);
}

static uint16_t decode_spec1_cpu(uint32_t cw, uint32_t mult, uint32_t mask) {
    return half_sum_scaled((cw * mult) & mask);
}

static int TENSOR_PERM[256];
static void init_tensor_perm(void) {
    for (int t = 0; t < 32; t++) {
        int row0 = (t % 4) * 2;
        int col0 = t / 4;
        int base = t * 8;
        TENSOR_PERM[base + 0] = row0 * 16 + col0;
        TENSOR_PERM[base + 1] = (row0 + 1) * 16 + col0;
        TENSOR_PERM[base + 2] = (row0 + 8) * 16 + col0;
        TENSOR_PERM[base + 3] = (row0 + 9) * 16 + col0;
        TENSOR_PERM[base + 4] = row0 * 16 + col0 + 8;
        TENSOR_PERM[base + 5] = (row0 + 1) * 16 + col0 + 8;
        TENSOR_PERM[base + 6] = (row0 + 8) * 16 + col0 + 8;
        TENSOR_PERM[base + 7] = (row0 + 9) * 16 + col0 + 8;
    }
}

static void decode_tile_pair1_cpu(const uint16_t *tile_u16, uint32_t n, uint32_t win_mask, uint16_t out[256]) {
    uint32_t W = n / 2;
    const Pair1GpuRow *row = &PAIR1_GPU_TABLE[(n - 24) / 2];
    uint32_t words[64];
    for (uint32_t i = 0; i < W; i++)
        words[i] = (uint32_t)tile_u16[2 * i] | ((uint32_t)tile_u16[2 * i + 1] << 16);
    for (uint32_t j = 0; j < 128; j++) {
        uint32_t end = ((2u * j + 2u) * n) >> 4;
        uint32_t last = (end - 1u) >> 5;
        uint32_t prev = (last == 0u) ? (W - 1u) : (last - 1u);
        uint32_t shift = (32u * (last + 1u) - end) & 31u;
        uint64_t merged = ((uint64_t)words[prev] << 32) | (uint64_t)words[last];
        uint32_t cw = (uint32_t)(merged >> shift) & win_mask;
        uint16_t w0, w1;
        decode_pair_cpu(cw, row, &w0, &w1);
        out[TENSOR_PERM[2 * j]] = w0;
        out[TENSOR_PERM[2 * j + 1]] = w1;
    }
}

static void decode_tile_spec1_cpu(const uint16_t *tile_u16, uint32_t n, uint32_t mult,
                                  uint32_t mask, uint32_t win_mask, uint16_t out[256]) {
    uint32_t W = n / 2;
    uint32_t words[64];
    for (uint32_t i = 0; i < W; i++)
        words[i] = (uint32_t)tile_u16[2 * i] | ((uint32_t)tile_u16[2 * i + 1] << 16);
    for (uint32_t t = 0; t < 256; t++) {
        uint32_t end = ((t + 1u) * n) >> 4;
        uint32_t last = (end - 1u) >> 5;
        uint32_t prev = (last == 0u) ? (W - 1u) : (last - 1u);
        uint32_t shift = (32u * (last + 1u) - end) & 31u;
        uint64_t merged = ((uint64_t)words[prev] << 32) | (uint64_t)words[last];
        uint32_t cw = (uint32_t)(merged >> shift) & win_mask;
        out[TENSOR_PERM[t]] = decode_spec1_cpu(cw, mult, mask);
    }
}

static void hadamard128_cpu(float *v, uint32_t dim) {
    const float sc = 0.08838834764831845f;
    for (uint32_t base = 0; base < dim; base += 128) {
        float tmp[128];
        memcpy(tmp, v + base, sizeof(tmp));
        for (uint32_t step = 1; step < 128; step <<= 1) {
            for (uint32_t i = 0; i < 128; i += step * 2) {
                for (uint32_t j = 0; j < step; j++) {
                    float a = tmp[i + j];
                    float b = tmp[i + j + step];
                    tmp[i + j] = a + b;
                    tmp[i + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0; i < 128; i++) v[base + i] = tmp[i] * sc;
    }
}

static void pack_to_pair_major(uint16_t *dst, const uint16_t *src, uint32_t it, uint32_t ot, uint32_t n) {
    for (uint32_t pair = 0; pair < ot / 2; pair++) {
        for (uint32_t tk = 0; tk < it; tk++) {
            for (uint32_t o = 0; o < 2; o++) {
                const uint16_t *s = src + ((size_t)(tk * ot + pair * 2 + o)) * n;
                uint16_t *d = dst + ((size_t)((pair * it + tk) * 2 + o)) * n;
                memcpy(d, s, (size_t)n * 2);
            }
        }
    }
}

// Inject 16 arbitrary 16-bit (or 18-bit) codewords into one tile at non-overlapping ends (l = 0,2,...,30; j = 7).
static void set_tile_bits(uint32_t *words, uint32_t W, uint32_t end, uint32_t cw, uint32_t width) {
    uint32_t total = W * 32u;
    for (uint32_t b = 0; b < width; b++) {
        uint32_t pos = (end - 1u - b + total) % total;
        uint32_t wi = pos >> 5;
        uint32_t bi = 31u - (pos & 31u);
        uint32_t bit = (cw >> b) & 1u;
        if (bit) words[wi] |= (1u << bi);
        else     words[wi] &= ~(1u << bi);
    }
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *load_kernel_bin_opt(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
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
    if ((long)fread(va, 1, (size_t)sz, f) != sz) {
        fprintf(stderr, "ERROR: fread failed for %s\n", path);
        exit(2);
    }
    fclose(f);
    return va;
}

static void *load_kernel_bin(const char *path) {
    void *va = load_kernel_bin_opt(path);
    if (!va) {
        fprintf(stderr, "ERROR: cannot open kernel %s: %s\n", path, strerror(errno));
        exit(2);
    }
    return va;
}

typedef struct {
    void *k_pair1_deq;
    void *k_spec1_deq;
    void *k_moe_gu;
    void *k_moe_dn;
    void *k_spec1_gemv;
    void *k_spec1_n64_fast;
    void *k_spec1_n96_fast;
    void *k_split_reduce;
    void *k_build_head_2bit;
    void *k_head_screen_2bit;
    void *k_head_pick_toph;
    void *k_head_verify_n96;
    void *kernarg;
    Pair1GpuRow *pair1_tbl_gpu;
    uint8_t *gtt_scratch;
    uint8_t *vram_scratch;
    size_t gtt_cap;
    size_t vram_cap;
} GpuCtx;

static void check_dispatch(int64_t rc, const char *name) {
    if (rc != 0) {
        fprintf(stderr, "FAIL: kfd_dispatch(%s) returned %lld\n", name, (long long)rc);
        exit(3);
    }
}

// ============================================================================
// Test 1: Exhaustive PAIR1 65,536-codeword x ALL 21 rates (n=24..64) bit-exact
// ============================================================================
static void test_pair1_exhaustive(GpuCtx *ctx) {
    const uint32_t IT = 64, OT = 64; // 4096 tiles * 16 slots/tile = 65,536 codewords
    const uint32_t ntiles = IT * OT;
    uint16_t *t_pack = (uint16_t *)malloc((size_t)ntiles * 64 * 2);
    uint16_t *t_pm   = (uint16_t *)malloc((size_t)ntiles * 64 * 2);
    uint16_t *want   = (uint16_t *)malloc((size_t)IT * 16 * OT * 16 * 2);
    uint32_t rng = 0x13579BDFu;
    int total_cases = 0;

    for (uint32_t n = 24; n <= 64; n += 2) {
        uint32_t W = n / 2;
        for (uint32_t ti = 0; ti < ntiles; ti++) {
            uint32_t words[32];
            for (uint32_t w = 0; w < W; w++) words[w] = xorshift32(&rng);
            for (uint32_t s = 0; s < 16; s++) {
                uint32_t lane = s * 2;
                uint32_t end = (lane + 1u) * W;
                uint32_t cw = ti * 16u + s;
                set_tile_bits(words, W, end, cw, 16u);
            }
            uint16_t *dst = t_pack + (size_t)ti * n;
            for (uint32_t w = 0; w < W; w++) {
                dst[2 * w]     = (uint16_t)(words[w] & 0xFFFFu);
                dst[2 * w + 1] = (uint16_t)(words[w] >> 16);
            }
        }
        // CPU ground truth
        for (uint32_t tk = 0; tk < IT; tk++) {
            for (uint32_t tn = 0; tn < OT; tn++) {
                uint16_t tile_w[256];
                decode_tile_pair1_cpu(t_pack + (size_t)(tk * OT + tn) * n, n, 0xFFFFu, tile_w);
                for (uint32_t r = 0; r < 16; r++)
                    memcpy(want + (size_t)(tk * 16 + r) * (OT * 16) + tn * 16, tile_w + r * 16, 32);
            }
        }
        pack_to_pair_major(t_pm, t_pack, IT, OT, n);

        for (uint32_t order = 0; order <= 1; order++) {
            uint16_t *gpu_out = (uint16_t *)ctx->gtt_scratch;
            uint16_t *gpu_tr  = (uint16_t *)(ctx->gtt_scratch + (4u << 20));
            memcpy(gpu_tr, order ? t_pm : t_pack, (size_t)ntiles * n * 2);
            memset(gpu_out, 0xA5, (size_t)IT * 16 * OT * 16 * 2);

            const Pair1GpuRow *row = &PAIR1_GPU_TABLE[(n - 24) / 2];
            uint32_t *ka = (uint32_t *)ctx->kernarg;
            memset(ka, 0, 64);
            *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)gpu_out;
            *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)gpu_tr;
            ka[4] = IT;
            ka[5] = OT;
            ka[6] = n;
            ka[7] = order;
            ka[8] = row->mult;
            ka[9] = row->rshift;
            ka[10] = row->mask0;
            ka[11] = row->mask1;
            ka[12] = 0xFFFFu;

            check_dispatch(kfd_dispatch(ctx->k_pair1_deq, ka, ntiles * 32u, 32u, 0), "pair1_deq");
            size_t total_vals = (size_t)IT * 16 * OT * 16;
            size_t bad = 0;
            for (size_t i = 0; i < total_vals; i++) {
                if (gpu_out[i] != want[i]) {
                    if (bad < 5)
                        fprintf(stderr, "PAIR1 MISMATCH n=%u order=%u idx=%zu got=0x%04x want=0x%04x\n",
                                n, order, i, gpu_out[i], want[i]);
                    bad++;
                }
            }
            if (bad) {
                fprintf(stderr, "FAIL PAIR1 n=%u order=%u bad=%zu/%zu\n", n, order, bad, total_vals);
                exit(4);
            }
            total_cases++;
        }
    }

    // Also test W18 (all 262,144 18-bit codewords covered across 4 chunks of 4096 tiles) at n=48 and n=64.
    const uint32_t w18_rates[2] = {48u, 64u};
    for (int ri = 0; ri < 2; ri++) {
        uint32_t n = w18_rates[ri];
        uint32_t W = n / 2;
        for (uint32_t chunk = 0; chunk < 4; chunk++) {
            for (uint32_t ti = 0; ti < ntiles; ti++) {
                uint32_t words[32];
                for (uint32_t w = 0; w < W; w++) words[w] = xorshift32(&rng);
                for (uint32_t s = 0; s < 16; s++) {
                    uint32_t lane = s * 2;
                    uint32_t end = (lane + 1u) * W;
                    uint32_t cw = chunk * 65536u + ti * 16u + s;
                    set_tile_bits(words, W, end, cw, 18u);
                }
                uint16_t *dst = t_pack + (size_t)ti * n;
                for (uint32_t w = 0; w < W; w++) {
                    dst[2 * w]     = (uint16_t)(words[w] & 0xFFFFu);
                    dst[2 * w + 1] = (uint16_t)(words[w] >> 16);
                }
            }
            for (uint32_t tk = 0; tk < IT; tk++) {
                for (uint32_t tn = 0; tn < OT; tn++) {
                    uint16_t tile_w[256];
                    decode_tile_pair1_cpu(t_pack + (size_t)(tk * OT + tn) * n, n, 0x3FFFFu, tile_w);
                    for (uint32_t r = 0; r < 16; r++)
                        memcpy(want + (size_t)(tk * 16 + r) * (OT * 16) + tn * 16, tile_w + r * 16, 32);
                }
            }
            uint16_t *gpu_out = (uint16_t *)ctx->gtt_scratch;
            uint16_t *gpu_tr  = (uint16_t *)(ctx->gtt_scratch + (4u << 20));
            memcpy(gpu_tr, t_pack, (size_t)ntiles * n * 2);
            const Pair1GpuRow *row = &PAIR1_GPU_TABLE[(n - 24) / 2];
            uint32_t *ka = (uint32_t *)ctx->kernarg;
            memset(ka, 0, 64);
            *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)gpu_out;
            *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)gpu_tr;
            ka[4] = IT; ka[5] = OT; ka[6] = n; ka[7] = 0;
            ka[8] = row->mult; ka[9] = row->rshift; ka[10] = row->mask0; ka[11] = row->mask1;
            ka[12] = 0x3FFFFu;
            check_dispatch(kfd_dispatch(ctx->k_pair1_deq, ka, ntiles * 32u, 32u, 0), "pair1_deq_w18");
            if (memcmp(gpu_out, want, (size_t)IT * 16 * OT * 16 * 2) != 0) {
                fprintf(stderr, "FAIL PAIR1 w18 n=%u chunk=%u\n", n, chunk);
                exit(4);
            }
        }
    }

    printf("PASS PAIR1_DEQUANT: 0-bit mismatch across ALL 65,536 w16 codewords x 21 rates (n=24..64) x pack+pair_major (%d runs) + ALL 262,144 w18 codewords (n=48,64)\n",
           total_cases);
    free(t_pack);
    free(t_pm);
    free(want);
}

// ============================================================================
// Test 2: Exhaustive SPEC1 65,536-codeword x representative rates (n=16..128)
// ============================================================================
static void test_spec1_exhaustive(GpuCtx *ctx) {
    const uint32_t IT = 64, OT = 64;
    const uint32_t ntiles = IT * OT;
    const uint32_t rates[7] = {16u, 24u, 32u, 48u, 64u, 96u, 128u};
    uint16_t *t_pack = (uint16_t *)malloc((size_t)ntiles * 128 * 2);
    uint16_t *t_pm   = (uint16_t *)malloc((size_t)ntiles * 128 * 2);
    uint16_t *want   = (uint16_t *)malloc((size_t)IT * 16 * OT * 16 * 2);
    uint32_t rng = 0x2468ACE1u;
    int total_cases = 0;

    for (int ri = 0; ri < 7; ri++) {
        uint32_t n = rates[ri];
        uint32_t W = n / 2;
        for (uint32_t ti = 0; ti < ntiles; ti++) {
            uint32_t words[64];
            for (uint32_t w = 0; w < W; w++) words[w] = xorshift32(&rng);
            for (uint32_t s = 0; s < 16; s++) {
                uint32_t lane = s * 2;
                uint32_t end = (lane + 1u) * W;
                uint32_t cw = ti * 16u + s;
                set_tile_bits(words, W, end, cw, 16u);
            }
            uint16_t *dst = t_pack + (size_t)ti * n;
            for (uint32_t w = 0; w < W; w++) {
                dst[2 * w]     = (uint16_t)(words[w] & 0xFFFFu);
                dst[2 * w + 1] = (uint16_t)(words[w] >> 16);
            }
        }
        pack_to_pair_major(t_pm, t_pack, IT, OT, n);

        for (int tbl = 0; tbl < 2; tbl++) {
            const Spec1Row *row = tbl ? &SPEC1_W16_TABLE[(n - 16) / 2] : &SPEC1_W15_TABLE[(n - 16) / 2];
            uint32_t win_mask = tbl ? 0xFFFFu : 0x7FFFu;
            for (uint32_t tk = 0; tk < IT; tk++) {
                for (uint32_t tn = 0; tn < OT; tn++) {
                    uint16_t tile_w[256];
                    decode_tile_spec1_cpu(t_pack + (size_t)(tk * OT + tn) * n, n, row->mult, row->mask, win_mask, tile_w);
                    for (uint32_t r = 0; r < 16; r++)
                        memcpy(want + (size_t)(tk * 16 + r) * (OT * 16) + tn * 16, tile_w + r * 16, 32);
                }
            }
            for (uint32_t order = 0; order <= 1; order++) {
                uint16_t *gpu_out = (uint16_t *)ctx->gtt_scratch;
                uint16_t *gpu_tr  = (uint16_t *)(ctx->gtt_scratch + (4u << 20));
                memcpy(gpu_tr, order ? t_pm : t_pack, (size_t)ntiles * n * 2);
                memset(gpu_out, 0x5A, (size_t)IT * 16 * OT * 16 * 2);

                uint32_t *ka = (uint32_t *)ctx->kernarg;
                memset(ka, 0, 64);
                *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)gpu_out;
                *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)gpu_tr;
                ka[4] = IT; ka[5] = OT; ka[6] = n; ka[7] = order;
                ka[8] = row->mult; ka[9] = row->mask; ka[10] = win_mask;

                check_dispatch(kfd_dispatch(ctx->k_spec1_deq, ka, ntiles * 32u, 32u, 0), "spec1_deq");
                size_t total_vals = (size_t)IT * 16 * OT * 16;
                size_t bad = 0;
                for (size_t i = 0; i < total_vals; i++) {
                    if (gpu_out[i] != want[i]) {
                        if (bad < 5)
                            fprintf(stderr, "SPEC1 MISMATCH tbl=%d n=%u order=%u idx=%zu got=0x%04x want=0x%04x\n",
                                    tbl, n, order, i, gpu_out[i], want[i]);
                        bad++;
                    }
                }
                if (bad) {
                    fprintf(stderr, "FAIL SPEC1 tbl=%d n=%u order=%u bad=%zu\n", tbl, n, order, bad);
                    exit(4);
                }
                total_cases++;
            }
        }
    }

    printf("PASS SPEC1_DEQUANT: 0-bit mismatch across ALL 65,536 (w16) + 32,768 (w15) codewords x 7 rates (n=16,24,32,48,64,96,128) x pack+pair_major (%d runs)\n",
           total_cases);
    free(t_pack);
    free(t_pm);
    free(want);
}

// --- CPU reference for fused matvec: y[b, :] = H128(fp16(H128(x[b]*suh)) @ W) * svh ---
static void matvec_stq_cpu(const float *x, const uint16_t *trellis_pack, const uint16_t *suh,
                           const uint16_t *svh, uint32_t B, uint32_t K, uint32_t N, uint32_t n,
                           int is_pair1, uint32_t mult, uint32_t mask, uint32_t win_mask, float *y) {
    uint32_t IT = K / 16, OT = N / 16;
    float *W = (float *)malloc((size_t)K * N * sizeof(float));
    for (uint32_t tk = 0; tk < IT; tk++) {
        for (uint32_t tn = 0; tn < OT; tn++) {
            uint16_t tw[256];
            if (is_pair1) decode_tile_pair1_cpu(trellis_pack + (size_t)(tk * OT + tn) * n, n, win_mask, tw);
            else          decode_tile_spec1_cpu(trellis_pack + (size_t)(tk * OT + tn) * n, n, mult, mask, win_mask, tw);
            for (uint32_t r = 0; r < 16; r++)
                for (uint32_t c = 0; c < 16; c++)
                    W[(size_t)(tk * 16 + r) * N + (tn * 16 + c)] = f16_to_f32(tw[r * 16 + c]);
        }
    }
    float *xh = (float *)malloc(K * sizeof(float));
    float *inner = (float *)malloc(N * sizeof(float));
    for (uint32_t b = 0; b < B; b++) {
        for (uint32_t k = 0; k < K; k++) xh[k] = x[(size_t)b * K + k] * f16_to_f32(suh[k]);
        hadamard128_cpu(xh, K);
        for (uint32_t k = 0; k < K; k++) xh[k] = f16_to_f32(f32_to_f16_rtz(xh[k]));
        for (uint32_t j = 0; j < N; j++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) acc += (double)xh[k] * (double)W[(size_t)k * N + j];
            inner[j] = (float)acc;
        }
        hadamard128_cpu(inner, N);
        for (uint32_t j = 0; j < N; j++) y[(size_t)b * N + j] = inner[j] * f16_to_f32(svh[j]);
    }
    free(W);
    free(xh);
    free(inner);
}

// ============================================================================
// Test 3 & 4: Mixed-Rate + Mixed-Pool (VRAM + GTT) MoE GU and MoE DN Parity
// ============================================================================
static void test_moe_gu_and_dn(GpuCtx *ctx) {
    const uint32_t B = 4, TOPK = 4, K_GU = 512, N_GU = 256;
    const uint32_t U = 7; // 7 unique experts with 7 different rates (g0..g6)
    const uint32_t g_rates[7] = {24u, 32u, 36u, 44u, 48u, 56u, 64u};
    const uint32_t u_rates[7] = {36u, 24u, 48u, 64u, 32u, 40u, 58u};
    const uint32_t d_rates[7] = {64u, 48u, 36u, 32u, 24u, 44u, 56u};
    uint32_t rng = 0xCAFEBABEu;

    // Routing: each token picks 4 experts out of 0..6 (with sharing across tokens).
    const uint32_t route[4][4] = {
        {0, 1, 2, 3},
        {1, 2, 4, 5},
        {0, 3, 5, 6},
        {2, 4, 5, 6},
    };
    uint32_t masks[64] = {0}, slots[64] = {0};
    for (uint32_t b = 0; b < B; b++) {
        for (uint32_t s = 0; s < TOPK; s++) {
            uint32_t u = route[b][s];
            masks[u] |= (1u << b);
            slots[u] |= (s << (b * 4u));
        }
    }

    float x_host[4 * 512];
    float topk_w_host[4 * 4];
    for (size_t i = 0; i < B * K_GU; i++) x_host[i] = ((int32_t)(xorshift32(&rng) & 0xFFFFu) - 32768) / 32768.0f * 0.5f;
    for (size_t i = 0; i < B * TOPK; i++) topk_w_host[i] = 0.1f + 0.2f * (float)(i % 4);

    // Host copies of pack-order weights for CPU oracle
    uint16_t *gate_pack[7], *up_pack[7], *dn_pack[7];
    uint16_t *g_suh[7], *g_svh[7], *u_suh[7], *u_svh[7], *d_suh[7], *d_svh[7];
    uint32_t it_gu = K_GU / 16, ot_gu = N_GU / 16;
    uint32_t it_dn = N_GU / 16, ot_dn = K_GU / 16;

    for (uint32_t u = 0; u < U; u++) {
        gate_pack[u] = (uint16_t *)malloc((size_t)it_gu * ot_gu * g_rates[u] * 2);
        up_pack[u]   = (uint16_t *)malloc((size_t)it_gu * ot_gu * u_rates[u] * 2);
        dn_pack[u]   = (uint16_t *)malloc((size_t)it_dn * ot_dn * d_rates[u] * 2);
        for (size_t i = 0; i < (size_t)it_gu * ot_gu * g_rates[u]; i++) gate_pack[u][i] = (uint16_t)xorshift32(&rng);
        for (size_t i = 0; i < (size_t)it_gu * ot_gu * u_rates[u]; i++) up_pack[u][i]   = (uint16_t)xorshift32(&rng);
        for (size_t i = 0; i < (size_t)it_dn * ot_dn * d_rates[u]; i++) dn_pack[u][i]   = (uint16_t)xorshift32(&rng);
        g_suh[u] = (uint16_t *)malloc(K_GU * 2); g_svh[u] = (uint16_t *)malloc(N_GU * 2);
        u_suh[u] = (uint16_t *)malloc(K_GU * 2); u_svh[u] = (uint16_t *)malloc(N_GU * 2);
        d_suh[u] = (uint16_t *)malloc(N_GU * 2); d_svh[u] = (uint16_t *)malloc(K_GU * 2);
        for (uint32_t i = 0; i < K_GU; i++) {
            g_suh[u][i] = (xorshift32(&rng) & 1) ? 0x3C00u : 0xBC00u;
            u_suh[u][i] = (xorshift32(&rng) & 1) ? 0x3C00u : 0xBC00u;
            d_svh[u][i] = f32_to_f16(((int32_t)(xorshift32(&rng) & 1023) - 512) / 512.0f);
        }
        for (uint32_t i = 0; i < N_GU; i++) {
            g_svh[u][i] = f32_to_f16(((int32_t)(xorshift32(&rng) & 1023) - 512) / 512.0f);
            u_svh[u][i] = f32_to_f16(((int32_t)(xorshift32(&rng) & 1023) - 512) / 512.0f);
            d_suh[u][i] = (xorshift32(&rng) & 1) ? 0x3C00u : 0xBC00u;
        }
    }

    // Test pack & pair_major, w16 & w16_18.
    for (uint32_t order = 0; order <= 1; order++) {
        for (uint32_t win_mode = 0; win_mode <= 2; win_mode += 2) { // 0=w16, 2=w16_18
            // Lay out experts across Pool A VRAM (even u) and Pool B GTT zero-copy (odd u).
            uint8_t *gtt_cur  = ctx->gtt_scratch;
            uint8_t *vram_cur = ctx->vram_scratch;
            #define ALIGN256(p) ((uint8_t *)(((uintptr_t)(p) + 255u) & ~(uintptr_t)255u))

            float *out_gu_gpu = (float *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + B * TOPK * N_GU * 4);
            float *out_dn_gpu = (float *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 2 * B * K_GU * 4);
            float *x_gpu      = (float *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + B * K_GU * 4);
            float *tw_gpu     = (float *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + B * TOPK * 4);
            memcpy(x_gpu, x_host, sizeof(x_host));
            memcpy(tw_gpu, topk_w_host, sizeof(topk_w_host));

            uint64_t *gate_ptrs = (uint64_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 8);
            uint64_t *up_ptrs   = (uint64_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 8);
            uint64_t *gsuh_ptrs = (uint64_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 8);
            uint64_t *gsvh_ptrs = (uint64_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 8);
            uint64_t *usuh_ptrs = (uint64_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 8);
            uint64_t *usvh_ptrs = (uint64_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 8);
            uint64_t *dn_ptrs   = (uint64_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 8);
            uint64_t *dsuh_ptrs = (uint64_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 8);
            uint64_t *dsvh_ptrs = (uint64_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 8);
            uint32_t *gn_gpu    = (uint32_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 4);
            uint32_t *un_gpu    = (uint32_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 4);
            uint32_t *dn_gpu    = (uint32_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 4);
            uint32_t *um_gpu    = (uint32_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 4);
            uint32_t *us_gpu    = (uint32_t *)gtt_cur; gtt_cur = ALIGN256(gtt_cur + 64 * 4);

            memset(gate_ptrs, 0, 64 * 8); memset(up_ptrs, 0, 64 * 8); memset(dn_ptrs, 0, 64 * 8);
            memcpy(um_gpu, masks, 64 * 4); memcpy(us_gpu, slots, 64 * 4);

            for (uint32_t u = 0; u < U; u++) {
                int in_vram = ((u & 1u) == 0u);
                uint8_t **pool = in_vram ? &vram_cur : &gtt_cur;

                size_t gsz = (size_t)it_gu * ot_gu * g_rates[u] * 2;
                size_t usz = (size_t)it_gu * ot_gu * u_rates[u] * 2;
                size_t dsz = (size_t)it_dn * ot_dn * d_rates[u] * 2;

                uint16_t *g_dst = (uint16_t *)(*pool); *pool = ALIGN256(*pool + gsz);
                uint16_t *u_dst = (uint16_t *)(*pool); *pool = ALIGN256(*pool + usz);
                uint16_t *d_dst = (uint16_t *)(*pool); *pool = ALIGN256(*pool + dsz);
                if (order == 0) {
                    memcpy(g_dst, gate_pack[u], gsz);
                    memcpy(u_dst, up_pack[u], usz);
                    memcpy(d_dst, dn_pack[u], dsz);
                } else {
                    pack_to_pair_major(g_dst, gate_pack[u], it_gu, ot_gu, g_rates[u]);
                    pack_to_pair_major(u_dst, up_pack[u], it_gu, ot_gu, u_rates[u]);
                    pack_to_pair_major(d_dst, dn_pack[u], it_dn, ot_dn, d_rates[u]);
                }

                uint16_t *gs_dst = (uint16_t *)(*pool); *pool = ALIGN256(*pool + K_GU * 2); memcpy(gs_dst, g_suh[u], K_GU * 2);
                uint16_t *gv_dst = (uint16_t *)(*pool); *pool = ALIGN256(*pool + N_GU * 2); memcpy(gv_dst, g_svh[u], N_GU * 2);
                uint16_t *us_dst = (uint16_t *)(*pool); *pool = ALIGN256(*pool + K_GU * 2); memcpy(us_dst, u_suh[u], K_GU * 2);
                uint16_t *uv_dst = (uint16_t *)(*pool); *pool = ALIGN256(*pool + N_GU * 2); memcpy(uv_dst, u_svh[u], N_GU * 2);
                uint16_t *ds_dst = (uint16_t *)(*pool); *pool = ALIGN256(*pool + N_GU * 2); memcpy(ds_dst, d_suh[u], N_GU * 2);
                uint16_t *dv_dst = (uint16_t *)(*pool); *pool = ALIGN256(*pool + K_GU * 2); memcpy(dv_dst, d_svh[u], K_GU * 2);

                gate_ptrs[u] = (uint64_t)(uintptr_t)g_dst;
                up_ptrs[u]   = (uint64_t)(uintptr_t)u_dst;
                gsuh_ptrs[u] = (uint64_t)(uintptr_t)gs_dst;
                gsvh_ptrs[u] = (uint64_t)(uintptr_t)gv_dst;
                usuh_ptrs[u] = (uint64_t)(uintptr_t)us_dst;
                usvh_ptrs[u] = (uint64_t)(uintptr_t)uv_dst;
                dn_ptrs[u]   = (uint64_t)(uintptr_t)d_dst;
                dsuh_ptrs[u] = (uint64_t)(uintptr_t)ds_dst;
                dsvh_ptrs[u] = (uint64_t)(uintptr_t)dv_dst;
                gn_gpu[u] = g_rates[u];
                un_gpu[u] = u_rates[u];
                dn_gpu[u] = d_rates[u];
            }
            stq_hdp_flush();

            // Dispatch k_stq_pair1_moe_gu
            memset(out_gu_gpu, 0, B * TOPK * N_GU * 4);
            uint32_t *ka = (uint32_t *)ctx->kernarg;
            memset(ka, 0, 128);
            *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)out_gu_gpu;
            *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)x_gpu;
            *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)gate_ptrs;
            *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)up_ptrs;
            *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)gsuh_ptrs;
            *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)gsvh_ptrs;
            *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)usuh_ptrs;
            *(uint64_t *)(ka + 14) = (uint64_t)(uintptr_t)usvh_ptrs;
            *(uint64_t *)(ka + 16) = (uint64_t)(uintptr_t)gn_gpu;
            *(uint64_t *)(ka + 18) = (uint64_t)(uintptr_t)un_gpu;
            *(uint64_t *)(ka + 20) = (uint64_t)(uintptr_t)um_gpu;
            *(uint64_t *)(ka + 22) = (uint64_t)(uintptr_t)us_gpu;
            *(uint64_t *)(ka + 24) = (uint64_t)(uintptr_t)ctx->pair1_tbl_gpu;
            ka[26] = K_GU;
            ka[27] = N_GU;
            ka[28] = TOPK;
            ka[29] = (order & 1u) | ((win_mode & 3u) << 1);

            check_dispatch(kfd_dispatch(ctx->k_moe_gu, ka, 16u * (N_GU / 128u) * 256u, 256u, 4096u), "moe_gu");

            // CPU oracle for GU
            float want_gu[4 * 4 * 256];
            memset(want_gu, 0, sizeof(want_gu));
            for (uint32_t b = 0; b < B; b++) {
                for (uint32_t s = 0; s < TOPK; s++) {
                    uint32_t u = route[b][s];
                    uint32_t gwm = (win_mode == 2 && g_rates[u] >= 48u) ? 0x3FFFFu : 0xFFFFu;
                    uint32_t uwm = (win_mode == 2 && u_rates[u] >= 48u) ? 0x3FFFFu : 0xFFFFu;
                    float g_out[256], u_out[256];
                    matvec_stq_cpu(x_host + b * K_GU, gate_pack[u], g_suh[u], g_svh[u], 1, K_GU, N_GU, g_rates[u], 1, 0, 0, gwm, g_out);
                    matvec_stq_cpu(x_host + b * K_GU, up_pack[u],   u_suh[u], u_svh[u], 1, K_GU, N_GU, u_rates[u], 1, 0, 0, uwm, u_out);
                    for (uint32_t j = 0; j < N_GU; j++) {
                        double silu_g = (double)g_out[j] / (1.0 + exp(-(double)g_out[j]));
                        want_gu[(b * TOPK + s) * N_GU + j] = (float)(silu_g * (double)u_out[j]);
                    }
                }
            }
            float max_err_gu = 0.0f;
            for (size_t i = 0; i < B * TOPK * N_GU; i++) {
                float e = fabsf(out_gu_gpu[i] - want_gu[i]);
                if (e > max_err_gu) max_err_gu = e;
            }
            if (!(max_err_gu < 5e-3f)) {
                fprintf(stderr, "FAIL MOE_GU order=%u win_mode=%u max_abs_err=%.6g\n", order, win_mode, max_err_gu);
                exit(4);
            }

            // Dispatch k_stq_pair1_moe_dn (split_u = 1 and split_u = 2)
            for (uint32_t split_u = 1; split_u <= 2; split_u++) {
                memset(out_dn_gpu, 0, split_u * B * K_GU * 4);
                memset(ka, 0, 128);
                *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)out_dn_gpu;
                *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)out_gu_gpu;
                *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)tw_gpu;
                *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)dn_ptrs;
                *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)dsuh_ptrs;
                *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)dsvh_ptrs;
                *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)dn_gpu;
                *(uint64_t *)(ka + 14) = (uint64_t)(uintptr_t)um_gpu;
                *(uint64_t *)(ka + 16) = (uint64_t)(uintptr_t)us_gpu;
                *(uint64_t *)(ka + 18) = (uint64_t)(uintptr_t)ctx->pair1_tbl_gpu;
                ka[20] = N_GU;
                ka[21] = K_GU;
                ka[22] = B;
                ka[23] = TOPK;
                ka[24] = split_u;
                ka[25] = (order & 1u) | ((win_mode & 3u) << 1);
                ka[26] = 64u;

                check_dispatch(kfd_dispatch(ctx->k_moe_dn, ka, split_u * (K_GU / 128u) * 256u, 256u, 4096u), "moe_dn");

                // CPU oracle for DN (using GPU's GU output so we isolate DN error)
                float want_dn[4 * 512];
                memset(want_dn, 0, sizeof(want_dn));
                for (uint32_t b = 0; b < B; b++) {
                    for (uint32_t s = 0; s < TOPK; s++) {
                        uint32_t u = route[b][s];
                        uint32_t dwm = (win_mode == 2 && d_rates[u] >= 48u) ? 0x3FFFFu : 0xFFFFu;
                        float d_out[512];
                        matvec_stq_cpu(out_gu_gpu + (b * TOPK + s) * N_GU, dn_pack[u], d_suh[u], d_svh[u],
                                       1, N_GU, K_GU, d_rates[u], 1, 0, 0, dwm, d_out);
                        float w = topk_w_host[b * TOPK + s];
                        for (uint32_t j = 0; j < K_GU; j++) want_dn[b * K_GU + j] += d_out[j] * w;
                    }
                }
                float max_err_dn = 0.0f;
                for (size_t i = 0; i < B * K_GU; i++) {
                    float got = out_dn_gpu[i];
                    if (split_u == 2) got += out_dn_gpu[B * K_GU + i];
                    float e = fabsf(got - want_dn[i]);
                    if (e > max_err_dn) max_err_dn = e;
                }
                if (!(max_err_dn < 5e-3f)) {
                    fprintf(stderr, "FAIL MOE_DN order=%u win=%u split_u=%u max_abs_err=%.6g\n",
                            order, win_mode, split_u, max_err_dn);
                    exit(4);
                }
                if (split_u == 1)
                    printf("PASS MOE_GU+DN (mixed 7 rates + mixed VRAM/GTT, order=%s, win=%s): gu_max_err=%.2e, dn_max_err=%.2e\n",
                           order ? "pair_major" : "pack", win_mode ? "w16_18" : "w16", max_err_gu, max_err_dn);
            }
        }
    }

    for (uint32_t u = 0; u < U; u++) {
        free(gate_pack[u]); free(up_pack[u]); free(dn_pack[u]);
        free(g_suh[u]); free(g_svh[u]); free(u_suh[u]); free(u_svh[u]); free(d_suh[u]); free(d_svh[u]);
    }
}

// ============================================================================
// Test 5: Dense SPEC1 GEMV Parity (n=16,32,48,64,96,128; B=1,4,8; split_k=1,2)
// ============================================================================
static void test_spec1_gemv(GpuCtx *ctx) {
    const uint32_t K = 512, N = 256;
    const uint32_t rates[6] = {16u, 32u, 48u, 64u, 96u, 128u};
    const uint32_t batches[3] = {1u, 4u, 8u};
    uint32_t rng = 0xDEADBEEFu;

    uint16_t *t_pack = (uint16_t *)malloc((size_t)(K / 16) * (N / 16) * 128 * 2);
    uint16_t *t_pm   = (uint16_t *)malloc((size_t)(K / 16) * (N / 16) * 128 * 2);
    uint16_t suh[512], svh[256];
    float x_host[8 * 512], want[8 * 256];
    for (uint32_t i = 0; i < K; i++) suh[i] = (xorshift32(&rng) & 1) ? 0x3C00u : 0xBC00u;
    for (uint32_t i = 0; i < N; i++) svh[i] = f32_to_f16(((int32_t)(xorshift32(&rng) & 1023) - 512) / 512.0f);
    for (size_t i = 0; i < 8 * K; i++) x_host[i] = ((int32_t)(xorshift32(&rng) & 0xFFFFu) - 32768) / 32768.0f * 0.5f;

    float worst_err = 0.0f;
    int cases = 0;
    for (int ri = 0; ri < 6; ri++) {
        uint32_t n = rates[ri];
        size_t n_u16 = (size_t)(K / 16) * (N / 16) * n;
        for (size_t i = 0; i < n_u16; i++) t_pack[i] = (uint16_t)xorshift32(&rng);
        pack_to_pair_major(t_pm, t_pack, K / 16, N / 16, n);

        int tbl = (ri & 1); // alternate spec1-w15 and spec1-w16
        const Spec1Row *row = tbl ? &SPEC1_W16_TABLE[(n - 16) / 2] : &SPEC1_W15_TABLE[(n - 16) / 2];
        uint32_t win_mask = tbl ? 0xFFFFu : 0x7FFFu;
        matvec_stq_cpu(x_host, t_pack, suh, svh, 8, K, N, n, 0, row->mult, row->mask, win_mask, want);

        for (uint32_t order = 0; order <= 1; order++) {
            for (int bi = 0; bi < 3; bi++) {
                uint32_t B = batches[bi];
                for (uint32_t split_k = 1; split_k <= 2; split_k++) {
                    uint8_t *g = ctx->gtt_scratch;
                    float *y_gpu    = (float *)g;    g += 65536;
                    float *x_gpu    = (float *)g;    g += 65536;
                    uint16_t *s_gpu = (uint16_t *)g; g += 4096;
                    uint16_t *v_gpu = (uint16_t *)g; g += 4096;
                    uint16_t *tr    = (uint16_t *)ctx->vram_scratch;
                    memcpy(x_gpu, x_host, B * K * 4);
                    memcpy(s_gpu, suh, K * 2);
                    memcpy(v_gpu, svh, N * 2);
                    memcpy(tr, order ? t_pm : t_pack, n_u16 * 2);
                    stq_hdp_flush();

                    uint32_t split_stride = B * N * 4u;
                    memset(y_gpu, 0, split_k * split_stride);
                    uint32_t *ka = (uint32_t *)ctx->kernarg;
                    memset(ka, 0, 96);
                    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)y_gpu;
                    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)tr;
                    *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x_gpu;
                    *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)s_gpu;
                    *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)v_gpu;
                    ka[10] = N; ka[11] = K; ka[12] = N * 4u; ka[13] = B;
                    ka[14] = n; ka[15] = row->mult; ka[16] = row->mask; ka[17] = win_mask;
                    ka[18] = order; ka[19] = split_k; ka[20] = split_stride;

                    check_dispatch(kfd_dispatch(ctx->k_spec1_gemv, ka, split_k * (N / 128u) * 256u, 256u, 4096u), "spec1_gemv");
                    float max_e = 0.0f;
                    for (size_t i = 0; i < B * N; i++) {
                        float got = y_gpu[i];
                        if (split_k == 2) got += y_gpu[B * N + i];
                        float e = fabsf(got - want[i]);
                        if (e > max_e) max_e = e;
                    }
                    if (!(max_e < 5e-3f)) {
                        fprintf(stderr, "FAIL SPEC1_GEMV n=%u order=%u B=%u sk=%u max_err=%.6g\n",
                                n, order, B, split_k, max_e);
                        exit(4);
                    }
                    if (max_e > worst_err) worst_err = max_e;
                    cases++;
                }
            }
        }
    }
    printf("PASS SPEC1_GEMV: %d configs (n=16,32,48,64,96,128 x w15/w16 x pack/pm x B=1,4,8 x sk=1,2), worst_abs_err=%.2e\n",
           cases, worst_err);
    free(t_pack);
    free(t_pm);
}

// ============================================================================
// Test 5: k_stq_spec1_n96_fast + k_stq_split_reduce (single + grouped wo_a)
// ============================================================================
static void test_spec1_n96_fast_and_grouped(GpuCtx *ctx) {
    const uint32_t K = 640, N = 256, n = 96; // K/128 = 5 (tests uneven split_k)
    const uint32_t IT = K / 16, OT = N / 16;
    const size_t tr_bytes = (size_t)IT * OT * n * 2;
    uint16_t *t_pack = (uint16_t *)malloc(tr_bytes);
    uint16_t *t_pm   = (uint16_t *)malloc(tr_bytes);
    uint32_t rng = 0x98765432u;
    for (size_t i = 0; i < (size_t)IT * OT * n; i++) t_pack[i] = (uint16_t)(xorshift32(&rng) & 0xFFFFu);
    pack_to_pair_major(t_pm, t_pack, IT, OT, n);

    float x_host[8 * 640];
    uint16_t suh_h[640], svh_h[256];
    for (uint32_t i = 0; i < 8 * K; i++) x_host[i] = ((int32_t)(xorshift32(&rng) % 2001u) - 1000) * 0.0005f;
    for (uint32_t i = 0; i < K; i++) suh_h[i] = (xorshift32(&rng) & 1u) ? 0x3C00u : 0xBC00u;
    for (uint32_t i = 0; i < N; i++) svh_h[i] = f32_to_f16(((int32_t)(xorshift32(&rng) % 1001u) - 500) * 0.002f);

    uint8_t *g = ctx->gtt_scratch;
    float *y_ref  = (float *)g; g += 256u << 10;
    float *y_part = (float *)g; g += 512u << 10;
    float *y_out  = (float *)g; g += 256u << 10;
    float *x_gpu  = (float *)g; g += 256u << 10;
    uint16_t *suh_gpu = (uint16_t *)g; g += 4096;
    uint16_t *svh_gpu = (uint16_t *)g; g += 4096;
    uint16_t *tr_gpu  = (uint16_t *)g;
    memcpy(x_gpu, x_host, sizeof(x_host));
    memcpy(suh_gpu, suh_h, sizeof(suh_h));
    memcpy(svh_gpu, svh_h, sizeof(svh_h));

    const uint32_t batches[3] = {1u, 4u, 8u};
    const uint32_t splits[4]  = {1u, 2u, 3u, 5u}; // includes uneven splits for K_blocks=5
    float worst_vs_ref = 0.0f;
    int cases = 0;

    for (uint32_t w16 = 0; w16 <= 1; w16++) {
        const Spec1Row *row = w16 ? &SPEC1_W16_TABLE[(n - 16) / 2] : &SPEC1_W15_TABLE[(n - 16) / 2];
        uint32_t win_mask = w16 ? 0xFFFFu : 0x7FFFu;
        for (uint32_t order = 0; order <= 1; order++) {
            memcpy(tr_gpu, order ? t_pm : t_pack, tr_bytes);
            for (int bi = 0; bi < 3; bi++) {
                uint32_t B = batches[bi];
                // Reference via k_stq_spec1_gemv (split_k=1)
                uint32_t *ka = (uint32_t *)ctx->kernarg;
                memset(ka, 0, 112);
                *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)y_ref;
                *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)tr_gpu;
                *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x_gpu;
                *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)suh_gpu;
                *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)svh_gpu;
                ka[10] = N; ka[11] = K; ka[12] = N * 4u; ka[13] = B;
                ka[14] = n; ka[15] = row->mult; ka[16] = row->mask; ka[17] = win_mask;
                ka[18] = order; ka[19] = 1u; ka[20] = 0u;
                check_dispatch(kfd_dispatch(ctx->k_spec1_gemv, ka, (N / 128u) * 256u, 256u, 4096u), "ref_spec1_gemv");

                for (int si = 0; si < 4; si++) {
                    uint32_t sk = splits[si];
                    uint32_t sp_stride = B * N * 4u;
                    memset(ka, 0, 112);
                    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)(sk == 1u ? y_out : y_part);
                    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)tr_gpu;
                    *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x_gpu;
                    *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)suh_gpu;
                    *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)svh_gpu;
                    ka[10] = N; ka[11] = K; ka[12] = N * 4u; ka[13] = B;
                    ka[14] = n; ka[15] = row->mult; ka[16] = row->mask; ka[17] = win_mask;
                    ka[18] = order; ka[19] = sk; ka[20] = sp_stride; ka[21] = 1u;
                    check_dispatch(kfd_dispatch(ctx->k_spec1_n96_fast, ka, sk * (N / 128u) * 256u, 256u, 4096u),
                                   "spec1_n96_fast");
                    if (sk > 1u) {
                        uint32_t *kr = (uint32_t *)ctx->kernarg;
                        memset(kr, 0, 40);
                        *(uint64_t *)(kr + 0) = (uint64_t)(uintptr_t)y_out;
                        *(uint64_t *)(kr + 2) = (uint64_t)(uintptr_t)y_part;
                        kr[4] = B * N; kr[5] = sk; kr[6] = sp_stride; kr[7] = 0u;
                        uint32_t rgrid = ((B * N + 1023u) / 1024u) * 256u;
                        check_dispatch(kfd_dispatch(ctx->k_split_reduce, kr, rgrid, 256u, 0), "split_reduce");
                    }
                    float max_e = 0.0f;
                    for (uint32_t i = 0; i < B * N; i++) {
                        float e = fabsf(y_out[i] - y_ref[i]);
                        if (e > max_e) max_e = e;
                    }
                    float tol = (sk == 1u) ? 1e-5f : 5e-5f;
                    if (!(max_e < tol)) {
                        fprintf(stderr, "FAIL SPEC1_N96_FAST w16=%u order=%u B=%u sk=%u max_err=%.6g\n",
                                w16, order, B, sk, max_e);
                        exit(4);
                    }
                    if (max_e > worst_vs_ref) worst_vs_ref = max_e;
                    cases++;
                }
            }
        }
    }

    // Grouped wo_a test: 8 independent groups (N_g=128, K_g=256), contiguous + ptr_table, sk=1,2
    const uint32_t G = 8, GK = 256, GN = 128;
    const size_t gtr_bytes = (size_t)(GK / 16) * (GN / 16) * n * 2;
    const Spec1Row *srow = &SPEC1_W15_TABLE[(n - 16) / 2];
    uint8_t *gg = ctx->gtt_scratch;
    float *gx    = (float *)gg; gg += 65536;
    float *gy    = (float *)gg; gg += 65536;
    float *gyp   = (float *)gg; gg += 262144;
    float *gyref = (float *)gg; gg += 65536;
    uint16_t *gsuh = (uint16_t *)gg; gg += 8192;
    uint16_t *gsvh = (uint16_t *)gg; gg += 8192;
    uint64_t *pt_tr  = (uint64_t *)gg; gg += 256;
    uint64_t *pt_suh = (uint64_t *)gg; gg += 256;
    uint64_t *pt_svh = (uint64_t *)gg; gg += 256;
    uint8_t *gtr = gg;

    for (uint32_t i = 0; i < 4 * G * GK; i++) gx[i] = ((int32_t)(xorshift32(&rng) % 2001u) - 1000) * 0.0005f;
    for (uint32_t i = 0; i < G * GK; i++) gsuh[i] = (xorshift32(&rng) & 1u) ? 0x3C00u : 0xBC00u;
    for (uint32_t i = 0; i < G * GN; i++) gsvh[i] = f32_to_f16(((int32_t)(xorshift32(&rng) % 1001u) - 500) * 0.002f);
    for (uint32_t grp = 0; grp < G; grp++) {
        uint16_t *dst = (uint16_t *)(gtr + grp * gtr_bytes);
        for (size_t i = 0; i < gtr_bytes / 2; i++) dst[i] = (uint16_t)(xorshift32(&rng) & 0xFFFFu);
        pt_tr[grp]  = (uint64_t)(uintptr_t)dst;
        pt_suh[grp] = (uint64_t)(uintptr_t)(gsuh + grp * GK);
        pt_svh[grp] = (uint64_t)(uintptr_t)(gsvh + grp * GN);
    }

    float worst_grp = 0.0f;
    for (uint32_t B = 1; B <= 4; B += 3) {
        // Serial reference via 8 calls to k_stq_spec1_n96_fast (n_groups=1)
        for (uint32_t grp = 0; grp < G; grp++) {
            uint32_t *ka = (uint32_t *)ctx->kernarg;
            memset(ka, 0, 112);
            *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)(gyref + grp * GN);
            *(uint64_t *)(ka + 2) = pt_tr[grp];
            *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)(gx + grp * GK);
            *(uint64_t *)(ka + 6) = pt_suh[grp];
            *(uint64_t *)(ka + 8) = pt_svh[grp];
            ka[10] = GN; ka[11] = GK; ka[12] = G * GN * 4u; ka[13] = B;
            ka[14] = n; ka[15] = srow->mult; ka[16] = srow->mask; ka[17] = 0x7FFFu;
            ka[18] = 1u; ka[19] = 1u; ka[20] = 0u; ka[21] = 1u;
            ka[26] = G * GK * 4u; // x_tok_stride
            check_dispatch(kfd_dispatch(ctx->k_spec1_n96_fast, ka, (GN / 128u) * 256u, 256u, 4096u), "grp_ref");
        }
        for (uint32_t ptr_mode = 0; ptr_mode <= 1; ptr_mode++) {
            for (uint32_t sk = 1; sk <= 2; sk++) {
                uint32_t sp_stride = B * G * GN * 4u;
                uint32_t *ka = (uint32_t *)ctx->kernarg;
                memset(ka, 0, 112);
                *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)(sk == 1u ? gy : gyp);
                *(uint64_t *)(ka + 2) = ptr_mode ? (uint64_t)(uintptr_t)pt_tr  : (uint64_t)(uintptr_t)gtr;
                *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)gx;
                *(uint64_t *)(ka + 6) = ptr_mode ? (uint64_t)(uintptr_t)pt_suh : (uint64_t)(uintptr_t)gsuh;
                *(uint64_t *)(ka + 8) = ptr_mode ? (uint64_t)(uintptr_t)pt_svh : (uint64_t)(uintptr_t)gsvh;
                ka[10] = GN; ka[11] = GK; ka[12] = G * GN * 4u; ka[13] = B;
                ka[14] = n; ka[15] = srow->mult; ka[16] = srow->mask; ka[17] = 0x7FFFu;
                ka[18] = 1u | (ptr_mode << 1);
                ka[19] = sk; ka[20] = sp_stride; ka[21] = G;
                check_dispatch(kfd_dispatch(ctx->k_spec1_n96_fast, ka, G * sk * (GN / 128u) * 256u, 256u, 4096u),
                               "spec1_n96_grouped");
                if (sk > 1u) {
                    uint32_t *kr = (uint32_t *)ctx->kernarg;
                    memset(kr, 0, 40);
                    *(uint64_t *)(kr + 0) = (uint64_t)(uintptr_t)gy;
                    *(uint64_t *)(kr + 2) = (uint64_t)(uintptr_t)gyp;
                    kr[4] = B * G * GN; kr[5] = sk; kr[6] = sp_stride; kr[7] = 0u;
                    check_dispatch(kfd_dispatch(ctx->k_split_reduce, kr, ((B * G * GN + 1023u) / 1024u) * 256u, 256u, 0),
                                   "grp_reduce");
                }
                float max_e = 0.0f;
                for (uint32_t i = 0; i < B * G * GN; i++) {
                    float e = fabsf(gy[i] - gyref[i]);
                    if (e > max_e) max_e = e;
                }
                if (!(max_e < 1e-5f)) {
                    fprintf(stderr, "FAIL SPEC1_N96_GROUPED B=%u ptr=%u sk=%u max_err=%.6g\n", B, ptr_mode, sk, max_e);
                    exit(4);
                }
                if (max_e > worst_grp) worst_grp = max_e;
                cases++;
            }
        }
    }

    printf("PASS SPEC1_N96_FAST + GROUPED + SPLIT_REDUCE: %d configs, worst_vs_ref=%.2e, worst_grp=%.2e\n",
           cases, worst_vs_ref, worst_grp);
    free(t_pack);
    free(t_pm);
}

// ============================================================================
// Test 5b: k_stq_spec1_n64_fast (when built alongside Makefile kernels)
// ============================================================================
static void test_spec1_n64_fast(GpuCtx *ctx) {
    if (!ctx->k_spec1_n64_fast) return;
    const uint32_t K = 640, N = 256, n = 64;
    const uint32_t IT = K / 16, OT = N / 16;
    const size_t tr_bytes = (size_t)IT * OT * n * 2;
    uint16_t *t_pack = (uint16_t *)malloc(tr_bytes);
    uint16_t *t_pm   = (uint16_t *)malloc(tr_bytes);
    uint32_t rng = 0x64646464u;
    for (size_t i = 0; i < (size_t)IT * OT * n; i++) t_pack[i] = (uint16_t)(xorshift32(&rng) & 0xFFFFu);
    pack_to_pair_major(t_pm, t_pack, IT, OT, n);

    float x_host[8 * 640];
    uint16_t suh_h[640], svh_h[256];
    for (uint32_t i = 0; i < 8 * K; i++) x_host[i] = ((int32_t)(xorshift32(&rng) % 2001u) - 1000) * 0.0005f;
    for (uint32_t i = 0; i < K; i++) suh_h[i] = (xorshift32(&rng) & 1u) ? 0x3C00u : 0xBC00u;
    for (uint32_t i = 0; i < N; i++) svh_h[i] = f32_to_f16(((int32_t)(xorshift32(&rng) % 1001u) - 500) * 0.002f);

    uint8_t *g = ctx->gtt_scratch;
    float *y_ref  = (float *)g; g += 256u << 10;
    float *y_part = (float *)g; g += 512u << 10;
    float *y_out  = (float *)g; g += 256u << 10;
    float *x_gpu  = (float *)g; g += 256u << 10;
    uint16_t *suh_gpu = (uint16_t *)g; g += 4096;
    uint16_t *svh_gpu = (uint16_t *)g; g += 4096;
    uint16_t *tr_gpu  = (uint16_t *)g;
    memcpy(x_gpu, x_host, sizeof(x_host));
    memcpy(suh_gpu, suh_h, sizeof(suh_h));
    memcpy(svh_gpu, svh_h, sizeof(svh_h));

    const uint32_t batches[3] = {1u, 4u, 8u};
    const uint32_t splits[4]  = {1u, 2u, 3u, 5u};
    float worst_vs_ref = 0.0f;
    int cases = 0;
    for (uint32_t w16 = 0; w16 <= 1; w16++) {
        const Spec1Row *row = w16 ? &SPEC1_W16_TABLE[(n - 16) / 2] : &SPEC1_W15_TABLE[(n - 16) / 2];
        uint32_t win_mask = w16 ? 0xFFFFu : 0x7FFFu;
        for (uint32_t order = 0; order <= 1; order++) {
            memcpy(tr_gpu, order ? t_pm : t_pack, tr_bytes);
            for (int bi = 0; bi < 3; bi++) {
                uint32_t B = batches[bi];
                uint32_t *ka = (uint32_t *)ctx->kernarg;
                memset(ka, 0, 112);
                *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)y_ref;
                *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)tr_gpu;
                *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x_gpu;
                *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)suh_gpu;
                *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)svh_gpu;
                ka[10] = N; ka[11] = K; ka[12] = N * 4u; ka[13] = B;
                ka[14] = n; ka[15] = row->mult; ka[16] = row->mask; ka[17] = win_mask;
                ka[18] = order; ka[19] = 1u; ka[20] = 0u;
                check_dispatch(kfd_dispatch(ctx->k_spec1_gemv, ka, (N / 128u) * 256u, 256u, 4096u), "ref64_spec1_gemv");

                for (int si = 0; si < 4; si++) {
                    uint32_t sk = splits[si];
                    uint32_t sp_stride = B * N * 4u;
                    memset(ka, 0, 112);
                    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)(sk == 1u ? y_out : y_part);
                    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)tr_gpu;
                    *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x_gpu;
                    *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)suh_gpu;
                    *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)svh_gpu;
                    ka[10] = N; ka[11] = K; ka[12] = N * 4u; ka[13] = B;
                    ka[14] = n; ka[15] = row->mult; ka[16] = row->mask; ka[17] = win_mask;
                    ka[18] = order; ka[19] = sk; ka[20] = sp_stride; ka[21] = 1u;
                    check_dispatch(kfd_dispatch(ctx->k_spec1_n64_fast, ka, sk * (N / 128u) * 256u, 256u, 4096u),
                                   "spec1_n64_fast");
                    if (sk > 1u) {
                        uint32_t *kr = (uint32_t *)ctx->kernarg;
                        memset(kr, 0, 40);
                        *(uint64_t *)(kr + 0) = (uint64_t)(uintptr_t)y_out;
                        *(uint64_t *)(kr + 2) = (uint64_t)(uintptr_t)y_part;
                        kr[4] = B * N; kr[5] = sk; kr[6] = sp_stride; kr[7] = 0u;
                        uint32_t rgrid = ((B * N + 1023u) / 1024u) * 256u;
                        check_dispatch(kfd_dispatch(ctx->k_split_reduce, kr, rgrid, 256u, 0), "split_reduce_64");
                    }
                    float max_e = 0.0f;
                    for (uint32_t i = 0; i < B * N; i++) {
                        float e = fabsf(y_out[i] - y_ref[i]);
                        if (e > max_e) max_e = e;
                    }
                    float tol = (sk == 1u) ? 1e-5f : 5e-5f;
                    if (!(max_e < tol)) {
                        fprintf(stderr, "FAIL SPEC1_N64_FAST w16=%u order=%u B=%u sk=%u max_err=%.6g\n",
                                w16, order, B, sk, max_e);
                        exit(4);
                    }
                    if (max_e > worst_vs_ref) worst_vs_ref = max_e;
                    cases++;
                }
            }
        }
    }
    printf("PASS SPEC1_N64_FAST: %d configs (w15/w16 x pack/pm x B=1,4,8 x sk=1,2,3,5), worst_vs_ref=%.2e\n",
           cases, worst_vs_ref);
    free(t_pack);
    free(t_pm);
}

// ============================================================================
// Test 6: PAIR1 MoE B=1 Single-Token Fast Paths (ALL even rates 24..64)
// ============================================================================
static void test_pair1_fast_b1(GpuCtx *ctx) {
    const uint32_t K = 384, N = 256, B = 1, TOPK = 6, U = 6;
    const uint32_t rate_sets[2][6] = {
        {24u, 26u, 28u, 30u, 32u, 48u},
        {34u, 36u, 40u, 44u, 56u, 64u},
    };
    uint32_t rng = 0x51A2B3C4u;

    float worst_gu = 0.0f, worst_dn = 0.0f;
    for (int set_i = 0; set_i < 2; set_i++) {
        const uint32_t *rates = rate_sets[set_i];
        uint16_t *g_pack[6], *u_pack[6], *d_pack[6];
        uint16_t *g_suh[6], *g_svh[6], *u_suh[6], *u_svh[6], *d_suh[6], *d_svh[6];
        float x_host[384], tw_host[6];
        for (uint32_t i = 0; i < K; i++) x_host[i] = ((int32_t)(xorshift32(&rng) % 2001u) - 1000) * 0.0005f;
        for (uint32_t u = 0; u < U; u++) {
            tw_host[u] = 0.1f + 0.05f * (float)u;
            size_t sz = (size_t)(K / 16) * (N / 16) * rates[u] * 2;
            g_pack[u] = (uint16_t *)malloc(sz);
            u_pack[u] = (uint16_t *)malloc(sz);
            d_pack[u] = (uint16_t *)malloc(sz);
            for (size_t i = 0; i < sz / 2; i++) {
                g_pack[u][i] = (uint16_t)(xorshift32(&rng) & 0xFFFFu);
                u_pack[u][i] = (uint16_t)(xorshift32(&rng) & 0xFFFFu);
                d_pack[u][i] = (uint16_t)(xorshift32(&rng) & 0xFFFFu);
            }
            g_suh[u] = (uint16_t *)malloc(K * 2); g_svh[u] = (uint16_t *)malloc(N * 2);
            u_suh[u] = (uint16_t *)malloc(K * 2); u_svh[u] = (uint16_t *)malloc(N * 2);
            d_suh[u] = (uint16_t *)malloc(N * 2); d_svh[u] = (uint16_t *)malloc(K * 2);
            for (uint32_t i = 0; i < K; i++) {
                g_suh[u][i] = (xorshift32(&rng) & 1u) ? 0x3C00u : 0xBC00u;
                u_suh[u][i] = (xorshift32(&rng) & 1u) ? 0x3C00u : 0xBC00u;
                d_svh[u][i] = f32_to_f16(((int32_t)(xorshift32(&rng) % 1001u) - 500) * 0.002f);
            }
            for (uint32_t i = 0; i < N; i++) {
                g_svh[u][i] = f32_to_f16(((int32_t)(xorshift32(&rng) % 1001u) - 500) * 0.002f);
                u_svh[u][i] = f32_to_f16(((int32_t)(xorshift32(&rng) % 1001u) - 500) * 0.002f);
                d_suh[u][i] = (xorshift32(&rng) & 1u) ? 0x3C00u : 0xBC00u;
            }
        }

        for (uint32_t order = 0; order <= 1; order++) {
            for (uint32_t win_mode = 0; win_mode <= 2; win_mode += 2) { // w16 and w16_18
                uint8_t *g = ctx->gtt_scratch;
                float *out_gu = (float *)g; g += 65536;
                float *out_dn_part = (float *)g; g += 65536;
                float *out_dn = (float *)g; g += 65536;
                float *x_gpu  = (float *)g; g += 4096;
                float *tw_gpu = (float *)g; g += 4096;
                uint64_t *gp = (uint64_t *)g; g += 512;
                uint64_t *up = (uint64_t *)g; g += 512;
                uint64_t *dp = (uint64_t *)g; g += 512;
                uint64_t *gsp = (uint64_t *)g; g += 512;
                uint64_t *gvp = (uint64_t *)g; g += 512;
                uint64_t *usp = (uint64_t *)g; g += 512;
                uint64_t *uvp = (uint64_t *)g; g += 512;
                uint64_t *dsp = (uint64_t *)g; g += 512;
                uint64_t *dvp = (uint64_t *)g; g += 512;
                uint32_t *narr = (uint32_t *)g; g += 256;
                uint32_t *marr = (uint32_t *)g; g += 256;
                uint32_t *sarr = (uint32_t *)g; g += 256;
                memset(gp, 0, 512); memset(up, 0, 512); memset(dp, 0, 512);
                memset(marr, 0, 256); memset(sarr, 0, 256);
                memcpy(x_gpu, x_host, sizeof(x_host));
                memcpy(tw_gpu, tw_host, sizeof(tw_host));

                for (uint32_t u = 0; u < U; u++) {
                    size_t sz = (size_t)(K / 16) * (N / 16) * rates[u] * 2;
                    marr[u] = 1u; sarr[u] = u; narr[u] = rates[u];
                    gp[u] = (uint64_t)(uintptr_t)g;
                    if (order) pack_to_pair_major((uint16_t *)g, g_pack[u], K / 16, N / 16, rates[u]);
                    else memcpy(g, g_pack[u], sz);
                    g += (sz + 255u) & ~255u;
                    up[u] = (uint64_t)(uintptr_t)g;
                    if (order) pack_to_pair_major((uint16_t *)g, u_pack[u], K / 16, N / 16, rates[u]);
                    else memcpy(g, u_pack[u], sz);
                    g += (sz + 255u) & ~255u;
                    dp[u] = (uint64_t)(uintptr_t)g;
                    if (order) pack_to_pair_major((uint16_t *)g, d_pack[u], N / 16, K / 16, rates[u]);
                    else memcpy(g, d_pack[u], sz);
                    g += (sz + 255u) & ~255u;
                    gsp[u] = (uint64_t)(uintptr_t)g; memcpy(g, g_suh[u], K * 2); g += 1024;
                    gvp[u] = (uint64_t)(uintptr_t)g; memcpy(g, g_svh[u], N * 2); g += 1024;
                    usp[u] = (uint64_t)(uintptr_t)g; memcpy(g, u_suh[u], K * 2); g += 1024;
                    uvp[u] = (uint64_t)(uintptr_t)g; memcpy(g, u_svh[u], N * 2); g += 1024;
                    dsp[u] = (uint64_t)(uintptr_t)g; memcpy(g, d_suh[u], N * 2); g += 1024;
                    dvp[u] = (uint64_t)(uintptr_t)g; memcpy(g, d_svh[u], K * 2); g += 1024;
                }

                uint32_t *ka = (uint32_t *)ctx->kernarg;
                memset(ka, 0, 128);
                *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)out_gu;
                *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)x_gpu;
                *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)gp;
                *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)up;
                *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)gsp;
                *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)gvp;
                *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)usp;
                *(uint64_t *)(ka + 14) = (uint64_t)(uintptr_t)uvp;
                *(uint64_t *)(ka + 16) = (uint64_t)(uintptr_t)narr;
                *(uint64_t *)(ka + 18) = (uint64_t)(uintptr_t)narr;
                *(uint64_t *)(ka + 20) = (uint64_t)(uintptr_t)marr;
                *(uint64_t *)(ka + 22) = (uint64_t)(uintptr_t)sarr;
                *(uint64_t *)(ka + 24) = (uint64_t)(uintptr_t)ctx->pair1_tbl_gpu;
                ka[26] = K; ka[27] = N; ka[28] = TOPK; ka[29] = order | (win_mode << 1);
                check_dispatch(kfd_dispatch(ctx->k_moe_gu, ka, U * (N / 128u) * 256u, 256u, 4096u), "b1_moe_gu");

                float want_gu[6 * 256], want_dn[384];
                memset(want_dn, 0, sizeof(want_dn));
                for (uint32_t u = 0; u < U; u++) {
                    uint32_t wm = (win_mode == 2 && rates[u] >= 48u) ? 0x3FFFFu : 0xFFFFu;
                    float go[256], uo[256];
                    matvec_stq_cpu(x_host, g_pack[u], g_suh[u], g_svh[u], 1, K, N, rates[u], 1, 0, 0, wm, go);
                    matvec_stq_cpu(x_host, u_pack[u], u_suh[u], u_svh[u], 1, K, N, rates[u], 1, 0, 0, wm, uo);
                    for (uint32_t j = 0; j < N; j++) {
                        double sg = (double)go[j] / (1.0 + exp(-(double)go[j]));
                        want_gu[u * N + j] = (float)(sg * (double)uo[j]);
                        float e = fabsf(out_gu[u * N + j] - want_gu[u * N + j]);
                        if (e > worst_gu) worst_gu = e;
                    }
                    float d_out[384];
                    matvec_stq_cpu(out_gu + u * N, d_pack[u], d_suh[u], d_svh[u], 1, N, K, rates[u], 1, 0, 0, wm, d_out);
                    for (uint32_t j = 0; j < K; j++) want_dn[j] += d_out[j] * tw_host[u];
                }
                if (!(worst_gu < 5e-3f)) {
                    fprintf(stderr, "FAIL PAIR1_FAST_B1 set=%d GU order=%u wm=%u err=%.6g\n",
                            set_i, order, win_mode, worst_gu);
                    exit(4);
                }

                // Down with split_u = 6 + k_stq_split_reduce
                uint32_t split_u = 6u;
                memset(ka, 0, 128);
                *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)out_dn_part;
                *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)out_gu;
                *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)tw_gpu;
                *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)dp;
                *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)dsp;
                *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)dvp;
                *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)narr;
                *(uint64_t *)(ka + 14) = (uint64_t)(uintptr_t)marr;
                *(uint64_t *)(ka + 16) = (uint64_t)(uintptr_t)sarr;
                *(uint64_t *)(ka + 18) = (uint64_t)(uintptr_t)ctx->pair1_tbl_gpu;
                ka[20] = N; ka[21] = K; ka[22] = B; ka[23] = TOPK;
                ka[24] = split_u; ka[25] = order | (win_mode << 1); ka[26] = U;
                check_dispatch(kfd_dispatch(ctx->k_moe_dn, ka, split_u * (K / 128u) * 256u, 256u, 4096u), "b1_moe_dn");

                uint32_t *kr = (uint32_t *)ctx->kernarg;
                memset(kr, 0, 40);
                *(uint64_t *)(kr + 0) = (uint64_t)(uintptr_t)out_dn;
                *(uint64_t *)(kr + 2) = (uint64_t)(uintptr_t)out_dn_part;
                kr[4] = K; kr[5] = split_u; kr[6] = K * 4u; kr[7] = 0u;
                check_dispatch(kfd_dispatch(ctx->k_split_reduce, kr, ((K + 1023u) / 1024u) * 256u, 256u, 0), "b1_dn_red");

                for (uint32_t j = 0; j < K; j++) {
                    float e = fabsf(out_dn[j] - want_dn[j]);
                    if (e > worst_dn) worst_dn = e;
                }
                if (!(worst_dn < 5e-3f)) {
                    fprintf(stderr, "FAIL PAIR1_FAST_B1 set=%d DN order=%u wm=%u err=%.6g\n",
                            set_i, order, win_mode, worst_dn);
                    exit(4);
                }
            }
        }
        for (uint32_t u = 0; u < U; u++) {
            free(g_pack[u]); free(u_pack[u]); free(d_pack[u]);
            free(g_suh[u]); free(g_svh[u]); free(u_suh[u]); free(u_svh[u]); free(d_suh[u]); free(d_svh[u]);
        }
    }
    printf("PASS PAIR1_FAST_B1 (n=24..64 widened fast path x pack/pm x w16/w16_18): worst_gu=%.2e, worst_dn=%.2e\n",
           worst_gu, worst_dn);
}

// ============================================================================
// Test 6b: Deterministic Lowest-Index Tie-Breaking in LM Head Pipeline
// ============================================================================
static void test_lm_head_tie_breaking(GpuCtx *ctx) {
    uint8_t *g = ctx->gtt_scratch;
    // 1. k_stq_head_pick_toph Mode 1 (exact argmax): ties must select lowest in_idx
    float    *in_val  = (float    *)g; g += 4096;
    uint32_t *in_idx  = (uint32_t *)g; g += 4096;
    uint32_t *out_id  = (uint32_t *)g; g += 4096;
    float    *out_vl  = (float    *)g; g += 4096;
    for (uint32_t i = 0; i < 64u; i++) {
        in_val[i] = 1.0f;
        in_idx[i] = 1000u + i;
    }
    // Four tied maxima at lanes 7, 19, 35, 63 with out-of-order row indices
    in_val[7]  = 3.5f; in_idx[7]  = 900u;
    in_val[19] = 3.5f; in_idx[19] = 42u;
    in_val[35] = 3.5f; in_idx[35] = 500u;
    in_val[63] = 3.5f; in_idx[63] = 17u;

    uint32_t *ka = (uint32_t *)ctx->kernarg;
    memset(ka, 0, 48);
    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)out_id;
    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)out_vl;
    *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)in_val;
    *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)in_idx;
    ka[8] = 64u; ka[9] = 1u; ka[10] = 1u; ka[11] = 1u;
    check_dispatch(kfd_dispatch(ctx->k_head_pick_toph, ka, 32u, 32u, 8192u), "tie_pick_m1");
    if (out_id[0] != 17u || out_vl[0] != 3.5f) {
        fprintf(stderr, "FAIL TIE_PICK_M1: got id=%u val=%.6g, want id=17 val=3.5\n", out_id[0], out_vl[0]);
        exit(4);
    }

    // Mode 0 (top-H chunks): all chunks tied at 2.0f -> must return chunks 0, 1, 2, 3 in order
    for (uint32_t i = 0; i < 64u; i++) { in_val[i] = 2.0f; in_idx[i] = i; }
    memset(ka, 0, 48);
    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)out_id;
    *(uint64_t *)(ka + 2) = 0ULL;
    *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)in_val;
    *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)in_idx;
    ka[8] = 64u; ka[9] = 4u; ka[10] = 1u; ka[11] = 0u;
    check_dispatch(kfd_dispatch(ctx->k_head_pick_toph, ka, 32u, 32u, 8192u), "tie_pick_m0");
    for (uint32_t h = 0; h < 4u; h++) {
        if (out_id[h] != h) {
            fprintf(stderr, "FAIL TIE_PICK_M0: hot[%u]=%u, want %u\n", h, out_id[h], h);
            exit(4);
        }
    }

    // 2. k_stq_head_screen_2bit: identical rows within each chunk -> must pick lowest row (0, 128)
    uint8_t *w2 = g; g += 16384;
    float   *xv = (float *)g; g += 4096;
    memset(w2, 0, 2u * 4352u);
    for (uint32_t c = 0; c < 2u; c++) {
        uint8_t *gb = w2 + c * 4352u;
        // All 128 row scales = +1.0 (0x3C00) for both halves
        uint16_t *sc0 = (uint16_t *)(gb + 0);
        uint16_t *sc1 = (uint16_t *)(gb + 2048u + 256u - 256u); // half 1 scales at +2048
        for (uint32_t r = 0; r < 128u; r++) { sc0[r] = 0x3C00u; sc1[r] = 0x3C00u; }
        // Make every row have code=3 (0xFF), and rows 5 & 97 in chunk 0 have scale +2.0 (0x4000)
        memset(gb + 256u,  0xFF, 2048u);
        memset(gb + 2304u, 0xFF, 2048u);
        if (c == 0u) {
            sc0[5] = 0x4000u; sc1[5] = 0x4000u;
            sc0[97] = 0x4000u; sc1[97] = 0x4000u;
        }
    }
    for (uint32_t i = 0; i < 128u; i++) xv[i] = 1.0f;
    memset(ka, 0, 48);
    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)out_vl;
    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)out_id;
    *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)w2;
    *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)xv;
    ka[8] = 256u; ka[9] = 128u; ka[10] = 1u;
    check_dispatch(kfd_dispatch(ctx->k_head_screen_2bit, ka, 2u * 128u, 128u, 2048u), "tie_screen_2bit");
    if (out_id[0] != 5u || out_id[1] != 128u) {
        fprintf(stderr, "FAIL TIE_SCREEN_2BIT: got [%u, %u], want [5, 128]\n", out_id[0], out_id[1]);
        exit(4);
    }

    // 3. k_stq_head_verify_n96: all-zero trellis -> all rows tie at 0.0f -> must pick lowest row (0, 128)
    uint32_t *hot_c = (uint32_t *)g; g += 256;
    uint16_t *suh   = (uint16_t *)g; g += 1024;
    uint16_t *svh   = (uint16_t *)g; g += 1024;
    uint16_t *tr    = (uint16_t *)g;
    hot_c[0] = 0u; hot_c[1] = 1u;
    for (uint32_t i = 0; i < 256u; i++) { suh[i] = 0x3C00u; svh[i] = 0x3C00u; xv[i] = 1.0f; }
    memset(tr, 0, (size_t)(256u / 16u) * (256u / 16u) * 96u * 2u);
    const Spec1Row *srow = &SPEC1_W15_TABLE[(96u - 16u) / 2u];
    memset(ka, 0, 96);
    *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)out_vl;
    *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)out_id;
    *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)hot_c;
    *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)tr;
    *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)xv;
    *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)suh;
    *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)svh;
    ka[14] = 256u; ka[15] = 256u; ka[16] = 2u; ka[17] = 1u;
    ka[18] = srow->mult; ka[19] = srow->mask; ka[20] = 0x7FFFu; ka[21] = 1u;
    check_dispatch(kfd_dispatch(ctx->k_head_verify_n96, ka, 2u * 256u, 256u, 4096u), "tie_verify_n96");
    if (out_id[0] != 0u || out_id[1] != 128u) {
        fprintf(stderr, "FAIL TIE_VERIFY_N96: got [%u, %u], want [0, 128]\n", out_id[0], out_id[1]);
        exit(4);
    }
    printf("PASS LM_HEAD_TIE_BREAKING (screen_2bit, pick_toph m0/m1, verify_n96 deterministic lowest-index)\n");
}

// ============================================================================
// Test 7 & Bench: 2-Bit LM Head Screen + Exact SPEC1 n=96 Verify (129280x5120)
// ============================================================================
static void test_and_bench_lm_head(GpuCtx *ctx, int do_bench) {
    const uint32_t N = 129280u, K = 5120u, n = 96u;
    const uint32_t n_chunks = N / 128u; // 1010
    const uint32_t n_groups = K / 128u; // 40
    const size_t tr_bytes   = (size_t)(K / 16u) * (N / 16u) * n * 2u; // 496,435,200 B (473.4 MiB)
    const size_t w2_bytes   = (size_t)n_chunks * n_groups * 4352u;    // 175,820,800 B (167.7 MiB)
    const Spec1Row *srow    = &SPEC1_W15_TABLE[(n - 16u) / 2u];

    uint8_t *tr_vram = (uint8_t *)kfd_alloc((tr_bytes + 4095u) & ~4095ULL, KFD_ALLOC_VRAM_PUBLIC);
    uint8_t *w2_vram = (uint8_t *)kfd_alloc((w2_bytes + 4095u) & ~4095ULL, KFD_ALLOC_VRAM_PUBLIC);
    uint8_t *meta    = (uint8_t *)kfd_alloc(8ULL << 20, KFD_ALLOC_VRAM_PUBLIC);
    if (!tr_vram || !w2_vram || !meta) {
        fprintf(stderr, "WARN: 129280x5120 lm_head VRAM alloc failed, skipping full-size lm_head test\n");
        return;
    }

    // Fast deterministic fill for 473.4 MiB trellis + suh/svh (realistic unit-norm weights)
    uint64_t *tp = (uint64_t *)tr_vram;
    for (size_t i = 0; i < tr_bytes / 8u; i++) {
        tp[i] = 0xD1B54A32D192ED03ULL ^ (i * 0x9E3779B97F4A7C15ULL) ^ (i >> 7);
    }
    uint16_t *suh_v = (uint16_t *)(meta + 0);
    uint16_t *svh_v = (uint16_t *)(meta + 32768u);
    float    *x_v   = (float    *)(meta + 512u * 1024u);
    float    *y_full= (float    *)(meta + 1024u * 1024u); // 517 KB per token
    float    *pval  = (float    *)(meta + 4096u * 1024u);
    uint32_t *pidx  = (uint32_t *)(meta + 4608u * 1024u);
    uint32_t *hot_c = (uint32_t *)(meta + 5120u * 1024u);
    float    *vval  = (float    *)(meta + 5248u * 1024u);
    uint32_t *vidx  = (uint32_t *)(meta + 5376u * 1024u);
    uint32_t *am_id = (uint32_t *)(meta + 5504u * 1024u);
    float    *am_vl = (float    *)(meta + 5568u * 1024u);

    uint32_t rng = 0x20261225u;
    for (uint32_t i = 0; i < K; i++) suh_v[i] = (xorshift32(&rng) & 1u) ? 0x3C00u : 0xBC00u;
    for (uint32_t i = 0; i < N; i++) {
        // Realistic varying row scales (0.015 .. 0.045)
        float s = 0.015f + (float)(xorshift32(&rng) % 1000u) * 0.00003f;
        svh_v[i] = f32_to_f16((xorshift32(&rng) & 1u) ? s : -s);
    }
    stq_hdp_flush();

    // 1. Build 2-bit shadow on GPU and measure build time.
    uint32_t *ka = (uint32_t *)ctx->kernarg;
    memset(ka, 0, 64);
    *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)w2_vram;
    *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)tr_vram;
    *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)suh_v;
    *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)svh_v;
    ka[8] = N; ka[9] = K; ka[10] = srow->mult; ka[11] = srow->mask; ka[12] = 0x7FFFu; ka[13] = 1u; // pair_major

    double tb0 = now_sec();
    check_dispatch(kfd_dispatch(ctx->k_build_head_2bit, ka, n_chunks * n_groups * 256u, 256u, 32768u),
                   "build_head_2bit");
    double dt_build_ms = (now_sec() - tb0) * 1e3;

    // 2. Verify 100/100 exact argmax match vs full k_stq_spec1_n96_fast across 100 vectors.
    //    50 random unit-variance vectors + 50 realistic peaked vectors (aligned with random target rows
    //    plus Gaussian noise, simulating real LLM hidden states where the top logit leads by ~3-8 sigma).
    uint32_t *ka_full   = (uint32_t *)((uint8_t *)ctx->kernarg + 0);
    uint32_t *ka_scr    = (uint32_t *)((uint8_t *)ctx->kernarg + 256);
    uint32_t *ka_pick   = (uint32_t *)((uint8_t *)ctx->kernarg + 512);
    uint32_t *ka_vfy    = (uint32_t *)((uint8_t *)ctx->kernarg + 768);
    uint32_t *ka_argmax = (uint32_t *)((uint8_t *)ctx->kernarg + 1024);

    const uint32_t H = 64u; // 64 hot chunks = 8,192 exact vocab rows verified
    uint32_t exact_matches = 0;
    float worst_val_diff = 0.0f;

    // Decode a few rows of W_2bit on CPU to synthesize realistic peaked hidden states for half the trials
    for (uint32_t trial = 0; trial < 100u; trial++) {
        if (trial < 50u) {
            // Pure random Gaussian-like x
            for (uint32_t i = 0; i < K; i++) {
                float u1 = ((float)(xorshift32(&rng) & 0xFFFFu) - 32768.0f) * (1.0f / 32768.0f);
                float u2 = ((float)(xorshift32(&rng) & 0xFFFFu) - 32768.0f) * (1.0f / 32768.0f);
                x_v[i] = (u1 + u2) * 0.5f;
            }
        } else {
            // Realistic peaked hidden state: align with a random target row's 2-bit direction + noise
            uint32_t tgt_row = xorshift32(&rng) % N;
            uint32_t tgt_c   = tgt_row / 128u;
            uint32_t tgt_r   = tgt_row % 128u;
            for (uint32_t g = 0; g < n_groups; g++) {
                const uint8_t *gb = w2_vram + ((size_t)tgt_c * n_groups + g) * 4352u;
                for (uint32_t half = 0; half < 2u; half++) {
                    const uint32_t *cw = (const uint32_t *)(gb + (half ? 2304u : 256u) + tgt_r * 16u);
                    for (uint32_t w = 0; w < 4u; w++) {
                        uint32_t word = cw[w];
                        for (uint32_t q = 0; q < 4u; q++) {
                            uint32_t sh = q * 2u;
                            for (uint32_t b = 0; b < 4u; b++) {
                                uint32_t code = (word >> (b * 8u + sh)) & 3u;
                                float sig = ((float)code - 1.5f) * 0.12f;
                                float noise = ((float)(xorshift32(&rng) & 0xFFFFu) - 32768.0f) * (1.0f / 32768.0f);
                                x_v[g * 128u + half * 64u + w * 16u + q * 4u + b] = sig + noise;
                            }
                        }
                    }
                }
            }
        }
        stq_hdp_flush();

        // Full exact logits via k_stq_spec1_n96_fast
        memset(ka_full, 0, 112);
        *(uint64_t *)(ka_full + 0) = (uint64_t)(uintptr_t)y_full;
        *(uint64_t *)(ka_full + 2) = (uint64_t)(uintptr_t)tr_vram;
        *(uint64_t *)(ka_full + 4) = (uint64_t)(uintptr_t)x_v;
        *(uint64_t *)(ka_full + 6) = (uint64_t)(uintptr_t)suh_v;
        *(uint64_t *)(ka_full + 8) = (uint64_t)(uintptr_t)svh_v;
        ka_full[10] = N; ka_full[11] = K; ka_full[12] = N * 4u; ka_full[13] = 1u;
        ka_full[14] = n; ka_full[15] = srow->mult; ka_full[16] = srow->mask; ka_full[17] = 0x7FFFu;
        ka_full[18] = 1u; ka_full[19] = 1u; ka_full[20] = 0u; ka_full[21] = 1u;
        check_dispatch(kfd_dispatch(ctx->k_spec1_n96_fast, ka_full, n_chunks * 256u, 256u, 4096u), "lmh_full");

        float full_best = -1e30f;
        uint32_t full_arg = 0;
        for (uint32_t r = 0; r < N; r++) {
            if (y_full[r] > full_best) { full_best = y_full[r]; full_arg = r; }
        }

        // Screen -> Pick top-H -> Verify exact n=96 -> Argmax
        memset(ka_scr, 0, 48);
        *(uint64_t *)(ka_scr + 0) = (uint64_t)(uintptr_t)pval;
        *(uint64_t *)(ka_scr + 2) = (uint64_t)(uintptr_t)pidx;
        *(uint64_t *)(ka_scr + 4) = (uint64_t)(uintptr_t)w2_vram;
        *(uint64_t *)(ka_scr + 6) = (uint64_t)(uintptr_t)x_v;
        ka_scr[8] = N; ka_scr[9] = K; ka_scr[10] = 1u;

        memset(ka_pick, 0, 48);
        *(uint64_t *)(ka_pick + 0) = (uint64_t)(uintptr_t)hot_c;
        *(uint64_t *)(ka_pick + 2) = 0ULL;
        *(uint64_t *)(ka_pick + 4) = (uint64_t)(uintptr_t)pval;
        *(uint64_t *)(ka_pick + 6) = (uint64_t)(uintptr_t)pidx;
        ka_pick[8] = n_chunks; ka_pick[9] = H; ka_pick[10] = 1u; ka_pick[11] = 0u;

        memset(ka_vfy, 0, 96);
        *(uint64_t *)(ka_vfy + 0)  = (uint64_t)(uintptr_t)vval;
        *(uint64_t *)(ka_vfy + 2)  = (uint64_t)(uintptr_t)vidx;
        *(uint64_t *)(ka_vfy + 4)  = (uint64_t)(uintptr_t)hot_c;
        *(uint64_t *)(ka_vfy + 6)  = (uint64_t)(uintptr_t)tr_vram;
        *(uint64_t *)(ka_vfy + 8)  = (uint64_t)(uintptr_t)x_v;
        *(uint64_t *)(ka_vfy + 10) = (uint64_t)(uintptr_t)suh_v;
        *(uint64_t *)(ka_vfy + 12) = (uint64_t)(uintptr_t)svh_v;
        ka_vfy[14] = N; ka_vfy[15] = K; ka_vfy[16] = H; ka_vfy[17] = 1u;
        ka_vfy[18] = srow->mult; ka_vfy[19] = srow->mask; ka_vfy[20] = 0x7FFFu; ka_vfy[21] = 1u;

        memset(ka_argmax, 0, 48);
        *(uint64_t *)(ka_argmax + 0) = (uint64_t)(uintptr_t)am_id;
        *(uint64_t *)(ka_argmax + 2) = (uint64_t)(uintptr_t)am_vl;
        *(uint64_t *)(ka_argmax + 4) = (uint64_t)(uintptr_t)vval;
        *(uint64_t *)(ka_argmax + 6) = (uint64_t)(uintptr_t)vidx;
        ka_argmax[8] = H; ka_argmax[9] = 1u; ka_argmax[10] = 1u; ka_argmax[11] = 1u;

        kfd_enqueue(ctx->k_head_screen_2bit, ka_scr,    n_chunks * 128u, 128u, 2048u, 3u);
        kfd_enqueue(ctx->k_head_pick_toph,   ka_pick,   32u,             32u,  8192u, 1u);
        kfd_enqueue(ctx->k_head_verify_n96,  ka_vfy,    H * 256u,        256u, 4096u, 1u);
        kfd_enqueue(ctx->k_head_pick_toph,   ka_argmax, 32u,             32u,  8192u, 1u);
        kfd_kick(); kfd_sync();

        if (am_id[0] == full_arg) exact_matches++;
        float vd = fabsf(am_vl[0] - y_full[am_id[0]]);
        if (vd > worst_val_diff) worst_val_diff = vd;
    }

    printf("PASS LM_HEAD_2BIT_SCREEN (129280x5120, H=%u=%u rows): build=%.2f ms, exact_argmax=%u/100, verify_val_diff=%.2e\n",
           H, H * 128u, dt_build_ms, exact_matches, worst_val_diff);
    if (exact_matches < 100u || !(worst_val_diff < 1e-5f)) {
        fprintf(stderr, "FAIL LM_HEAD_2BIT_SCREEN: matches=%u/100 val_diff=%.6g\n", exact_matches, worst_val_diff);
        exit(4);
    }

    if (!do_bench) return;

    // 3. Benchmark Full 129280x5120 SPEC1 n=96 vs 2-Bit Screen + Verify (H=32 and H=64).
    printf("\n=== LM Head 129280x5120 SPEC1 n=96 (473.4 MiB) vs 2-Bit Screen + Verify (167.7 MiB) ===\n");
    const uint32_t ITERS = 16u;
    for (uint32_t i = 0; i < 4; i++)
        kfd_enqueue(ctx->k_spec1_n96_fast, ka_full, n_chunks * 256u, 256u, 4096u, 1u);
    kfd_kick(); kfd_sync();
    double t0 = now_sec();
    for (uint32_t i = 0; i < ITERS; i++)
        kfd_enqueue(ctx->k_spec1_n96_fast, ka_full, n_chunks * 256u, 256u, 4096u, 1u);
    kfd_kick(); kfd_sync();
    double dt_full = (now_sec() - t0) / ITERS;
    printf("  Full SPEC1 n=96 (129280x5120, B=1):           %7.1f us (%5.1f GB/s)\n",
           dt_full * 1e6, ((double)tr_bytes + (N + K) * 2.0) / dt_full / 1e9);

    const uint32_t hs[2] = {32u, 64u};
    for (int hi = 0; hi < 2; hi++) {
        uint32_t cur_h = hs[hi];
        ka_pick[9] = cur_h;
        ka_vfy[16] = cur_h;
        ka_argmax[8] = cur_h;

        // Time screen alone
        for (uint32_t i = 0; i < 4; i++)
            kfd_enqueue(ctx->k_head_screen_2bit, ka_scr, n_chunks * 128u, 128u, 2048u, 1u);
        kfd_kick(); kfd_sync();
        t0 = now_sec();
        for (uint32_t i = 0; i < ITERS; i++)
            kfd_enqueue(ctx->k_head_screen_2bit, ka_scr, n_chunks * 128u, 128u, 2048u, 1u);
        kfd_kick(); kfd_sync();
        double dt_scr = (now_sec() - t0) / ITERS;

        // Time verify alone
        for (uint32_t i = 0; i < 4; i++)
            kfd_enqueue(ctx->k_head_verify_n96, ka_vfy, cur_h * 256u, 256u, 4096u, 1u);
        kfd_kick(); kfd_sync();
        t0 = now_sec();
        for (uint32_t i = 0; i < ITERS; i++)
            kfd_enqueue(ctx->k_head_verify_n96, ka_vfy, cur_h * 256u, 256u, 4096u, 1u);
        kfd_kick(); kfd_sync();
        double dt_vfy = (now_sec() - t0) / ITERS;

        // Time full 4-stage pipeline end-to-end
        for (uint32_t i = 0; i < 4; i++) {
            kfd_enqueue(ctx->k_head_screen_2bit, ka_scr,    n_chunks * 128u, 128u, 2048u, 1u);
            kfd_enqueue(ctx->k_head_pick_toph,   ka_pick,   32u,             32u,  8192u, 1u);
            kfd_enqueue(ctx->k_head_verify_n96,  ka_vfy,    cur_h * 256u,    256u, 4096u, 1u);
            kfd_enqueue(ctx->k_head_pick_toph,   ka_argmax, 32u,             32u,  8192u, 1u);
        }
        kfd_kick(); kfd_sync();
        t0 = now_sec();
        for (uint32_t i = 0; i < ITERS; i++) {
            kfd_enqueue(ctx->k_head_screen_2bit, ka_scr,    n_chunks * 128u, 128u, 2048u, 1u);
            kfd_enqueue(ctx->k_head_pick_toph,   ka_pick,   32u,             32u,  8192u, 1u);
            kfd_enqueue(ctx->k_head_verify_n96,  ka_vfy,    cur_h * 256u,    256u, 4096u, 1u);
            kfd_enqueue(ctx->k_head_pick_toph,   ka_argmax, 32u,             32u,  8192u, 1u);
        }
        kfd_kick(); kfd_sync();
        double dt_e2e = (now_sec() - t0) / ITERS;
        printf("  2-Bit Screen + Verify (H=%2u, %4u rows, B=1): %7.1f us (screen=%6.1f us, %5.1f GB/s | verify_only=%5.1f us | verify+pick=%5.1f us | %.2fx vs full)\n",
               cur_h, cur_h * 128u, dt_e2e * 1e6, dt_scr * 1e6, (double)w2_bytes / dt_scr / 1e9,
               dt_vfy * 1e6, (dt_e2e - dt_scr) * 1e6, dt_full / dt_e2e);
    }
}

// ============================================================================
// Benchmark: Real DeepSeek-V4.1-Flash Production Shapes (Cold VRAM Bank)
// ============================================================================
static void bench_deepseek_v41_shapes(GpuCtx *ctx) {
    const size_t BANK_BYTES = 512ULL << 20;
    uint8_t *vram_bank = (uint8_t *)kfd_alloc(BANK_BYTES, KFD_ALLOC_VRAM_PUBLIC);
    if (!vram_bank) {
        fprintf(stderr, "WARN: 512 MiB VRAM bank alloc failed, skipping DeepSeek-V4.1 shape bench\n");
        return;
    }
    uint64_t *vp = (uint64_t *)vram_bank;
    for (size_t i = 0; i < BANK_BYTES / 8; i++) vp[i] = 0x5A3C96F112345678ULL ^ (i * 0x9E3779B97F4A7C15ULL);
    stq_hdp_flush();

    uint8_t *vram_meta = (uint8_t *)kfd_alloc(16ULL << 20, KFD_ALLOC_VRAM_PUBLIC);
    float *x_gpu       = (float *)(vram_meta + 0);
    float *mid_gpu     = (float *)(vram_meta + (4u << 20));
    float *part_gpu    = (float *)(vram_meta + (8u << 20));
    float *out_gpu     = (float *)(vram_meta + (12u << 20));
    float *tw_gpu      = (float *)(vram_meta + (14u << 20));
    Pair1GpuRow *tbl_vram = (Pair1GpuRow *)(vram_meta + (14u << 20) + 4096u);
    for (uint32_t i = 0; i < 8 * 8192; i++) x_gpu[i] = 0.01f;
    for (uint32_t i = 0; i < 8 * 8; i++) tw_gpu[i] = 0.1666f;
    memcpy(tbl_vram, PAIR1_GPU_TABLE, sizeof(PAIR1_GPU_TABLE));

    const uint32_t NSETS = 32;
    uint8_t *sets_vram = (uint8_t *)kfd_alloc(NSETS * 8192ULL, KFD_ALLOC_VRAM_PUBLIC);
    uint8_t *sets_ka   = (uint8_t *)kfd_alloc(NSETS * 1024ULL, KFD_ALLOC_GTT_COHERENT);

    // --- Part A: SPEC1 n=96 (spec1-w15) Real DeepSeek-V4.1 Trunk Projections ---
    printf("\n=== DeepSeek-V4.1 SPEC1 n=96 (pair_major, cold 512 MiB VRAM bank, B=1) ===\n");
    const Spec1Row *srow = &SPEC1_W15_TABLE[(96u - 16u) / 2u];
    typedef struct { const char *name; uint32_t N; uint32_t K; uint32_t sk; } TrunkCase;
    const TrunkCase cases[] = {
        {"q_a       1280x5120 (sk=1)", 1280u, 5120u, 1u},
        {"q_a       1280x5120 (sk=8)", 1280u, 5120u, 8u},
        {"wo_b      5120x8192 (sk=1)", 5120u, 8192u, 1u},
        {"wo_b      5120x8192 (sk=4)", 5120u, 8192u, 4u},
        {"wo_b      5120x8192 (sk=8)", 5120u, 8192u, 8u},
        {"shexp_w1  2304x5120 (sk=1)", 2304u, 5120u, 1u},
        {"shexp_w1  2304x5120 (sk=5)", 2304u, 5120u, 5u},
        {"shexp_w1  2304x5120 (sk=8)", 2304u, 5120u, 8u},
        {"shexp_w2  5120x2304 (sk=1)", 5120u, 2304u, 1u},
        {"shexp_w2  5120x2304 (sk=3)", 5120u, 2304u, 3u},
        {"shexp_w2  5120x2304 (sk=6)", 5120u, 2304u, 6u},
    };
    const uint32_t ITERS = 32;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint32_t N = cases[ci].N, K = cases[ci].K, sk = cases[ci].sk;
        size_t wbytes = (size_t)(K / 16u) * (N / 16u) * 96u * 2u;
        size_t stride = (wbytes + (K + N) * 2u + 4095u) & ~4095ULL;
        uint32_t recs = (uint32_t)(BANK_BYTES / stride);
        if (recs == 0) recs = 1;

        for (uint32_t si = 0; si < NSETS; si++) {
            uint8_t *rp = vram_bank + (size_t)(si % recs) * stride;
            uint32_t *ka = (uint32_t *)(sets_ka + si * 1024ULL);
            memset(ka, 0, 112);
            *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)(sk == 1u ? out_gpu : part_gpu);
            *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)rp;
            *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x_gpu;
            *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)(rp + wbytes);
            *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)(rp + wbytes + K * 2u);
            ka[10] = N; ka[11] = K; ka[12] = N * 4u; ka[13] = 1u;
            ka[14] = 96u; ka[15] = srow->mult; ka[16] = srow->mask; ka[17] = 0x7FFFu;
            ka[18] = 1u; ka[19] = sk; ka[20] = N * 4u; ka[21] = 1u;

            uint32_t *kr = (uint32_t *)(sets_ka + si * 1024ULL + 256);
            memset(kr, 0, 40);
            *(uint64_t *)(kr + 0) = (uint64_t)(uintptr_t)out_gpu;
            *(uint64_t *)(kr + 2) = (uint64_t)(uintptr_t)part_gpu;
            kr[4] = N; kr[5] = sk; kr[6] = N * 4u; kr[7] = 0u;
        }
        uint32_t grid = sk * (N / 128u) * 256u;
        uint32_t rgrid = ((N + 1023u) / 1024u) * 256u;
        for (uint32_t i = 0; i < 6; i++) {
            kfd_enqueue(ctx->k_spec1_n96_fast, sets_ka + (i % NSETS) * 1024ULL, grid, 256u, 4096u, i == 0 ? 3u : 1u);
            if (sk > 1u) kfd_enqueue(ctx->k_split_reduce, sets_ka + (i % NSETS) * 1024ULL + 256, rgrid, 256u, 0u, 1u);
        }
        kfd_kick(); kfd_sync();
        double t0 = now_sec();
        for (uint32_t i = 0; i < ITERS; i++) {
            kfd_enqueue(ctx->k_spec1_n96_fast, sets_ka + (i % NSETS) * 1024ULL, grid, 256u, 4096u, 1u);
            if (sk > 1u) kfd_enqueue(ctx->k_split_reduce, sets_ka + (i % NSETS) * 1024ULL + 256, rgrid, 256u, 0u, 1u);
        }
        kfd_kick(); kfd_sync();
        double dt = (now_sec() - t0) / ITERS;
        printf("  %-28s: %6.1f us (%5.1f GB/s | %.2f MiB)\n",
               cases[ci].name, dt * 1e6, ((double)wbytes + (K + N) * 2.0) / dt / 1e9, (double)wbytes / (1024.0 * 1024.0));
    }

    // Grouped wo_a: 8 x (1024 x 4096) = 24.0 MiB total (serial 8 launches vs 1 grouped launch).
    {
        const uint32_t G = 8u, GN = 1024u, GK = 4096u;
        size_t gw = (size_t)(GK / 16u) * (GN / 16u) * 96u * 2u; // 3.0 MiB per group -> 24 MiB total
        size_t tot_w = gw * G;
        size_t stride = (tot_w + G * (GK + GN) * 2u + 4095u) & ~4095ULL;
        uint32_t recs = (uint32_t)(BANK_BYTES / stride);
        if (recs == 0) recs = 1;

        // 8 serial launches (sk=1)
        for (uint32_t si = 0; si < NSETS; si++) {
            uint8_t *rp = vram_bank + (size_t)(si % recs) * stride;
            for (uint32_t grp = 0; grp < G; grp++) {
                uint32_t *ka = (uint32_t *)(sets_ka + si * 1024ULL + grp * 128ULL);
                memset(ka, 0, 112);
                *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)(out_gpu + grp * GN);
                *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)(rp + grp * gw);
                *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)(x_gpu + grp * GK);
                *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)(rp + tot_w + grp * GK * 2u);
                *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)(rp + tot_w + G * GK * 2u + grp * GN * 2u);
                ka[10] = GN; ka[11] = GK; ka[12] = G * GN * 4u; ka[13] = 1u;
                ka[14] = 96u; ka[15] = srow->mult; ka[16] = srow->mask; ka[17] = 0x7FFFu;
                ka[18] = 1u; ka[19] = 1u; ka[20] = 0u; ka[21] = 1u;
            }
        }
        uint32_t sgrid = (GN / 128u) * 256u;
        for (uint32_t i = 0; i < 4; i++)
            for (uint32_t grp = 0; grp < G; grp++)
                kfd_enqueue(ctx->k_spec1_n96_fast, sets_ka + (i % NSETS) * 1024ULL + grp * 128ULL, sgrid, 256u, 4096u, 1u);
        kfd_kick(); kfd_sync();
        double t0 = now_sec();
        for (uint32_t i = 0; i < ITERS; i++)
            for (uint32_t grp = 0; grp < G; grp++)
                kfd_enqueue(ctx->k_spec1_n96_fast, sets_ka + (i % NSETS) * 1024ULL + grp * 128ULL, sgrid, 256u, 4096u, 1u);
        kfd_kick(); kfd_sync();
        double dt_ser = (now_sec() - t0) / ITERS;
        printf("  %-28s: %6.1f us (%5.1f GB/s | %.2f MiB)\n",
               "wo_a 8x1024x4096 (8 serial)", dt_ser * 1e6,
               ((double)tot_w + G * (GK + GN) * 2.0) / dt_ser / 1e9, (double)tot_w / (1024.0 * 1024.0));

        // 1 grouped launch (sk = 1, 2, 4)
        const uint32_t gsks[3] = {1u, 2u, 4u};
        for (int gi = 0; gi < 3; gi++) {
            uint32_t sk = gsks[gi];
            for (uint32_t si = 0; si < NSETS; si++) {
                uint8_t *rp = vram_bank + (size_t)(si % recs) * stride;
                uint32_t *ka = (uint32_t *)(sets_ka + si * 1024ULL);
                memset(ka, 0, 112);
                *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)(sk == 1u ? out_gpu : part_gpu);
                *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)rp;
                *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x_gpu;
                *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)(rp + tot_w);
                *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)(rp + tot_w + G * GK * 2u);
                ka[10] = GN; ka[11] = GK; ka[12] = G * GN * 4u; ka[13] = 1u;
                ka[14] = 96u; ka[15] = srow->mult; ka[16] = srow->mask; ka[17] = 0x7FFFu;
                ka[18] = 1u; ka[19] = sk; ka[20] = G * GN * 4u; ka[21] = G;
                uint32_t *kr = (uint32_t *)(sets_ka + si * 1024ULL + 256);
                memset(kr, 0, 40);
                *(uint64_t *)(kr + 0) = (uint64_t)(uintptr_t)out_gpu;
                *(uint64_t *)(kr + 2) = (uint64_t)(uintptr_t)part_gpu;
                kr[4] = G * GN; kr[5] = sk; kr[6] = G * GN * 4u; kr[7] = 0u;
            }
            uint32_t ggrid = G * sk * (GN / 128u) * 256u;
            uint32_t rgrid = ((G * GN + 1023u) / 1024u) * 256u;
            for (uint32_t i = 0; i < 4; i++) {
                kfd_enqueue(ctx->k_spec1_n96_fast, sets_ka + (i % NSETS) * 1024ULL, ggrid, 256u, 4096u, 1u);
                if (sk > 1u) kfd_enqueue(ctx->k_split_reduce, sets_ka + (i % NSETS) * 1024ULL + 256, rgrid, 256u, 0u, 1u);
            }
            kfd_kick(); kfd_sync();
            t0 = now_sec();
            for (uint32_t i = 0; i < ITERS; i++) {
                kfd_enqueue(ctx->k_spec1_n96_fast, sets_ka + (i % NSETS) * 1024ULL, ggrid, 256u, 4096u, 1u);
                if (sk > 1u) kfd_enqueue(ctx->k_split_reduce, sets_ka + (i % NSETS) * 1024ULL + 256, rgrid, 256u, 0u, 1u);
            }
            kfd_kick(); kfd_sync();
            double dt_grp = (now_sec() - t0) / ITERS;
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "wo_a 8x1024x4096 (grp sk=%u)", sk);
            printf("  %-28s: %6.1f us (%5.1f GB/s | %.2fx vs serial)\n",
                   lbl, dt_grp * 1e6, ((double)tot_w + G * (GK + GN) * 2.0) / dt_grp / 1e9, dt_ser / dt_grp);
        }
    }

    // --- Part A2: SPEC1 n=64 (spec1-w15) when k_stq_spec1_n64_fast.bin is present ---
    if (ctx->k_spec1_n64_fast) {
        printf("\n=== DeepSeek-V4.1 SPEC1 n=64 (pair_major, cold 512 MiB VRAM bank, B=1) ===\n");
        const Spec1Row *srow64 = &SPEC1_W15_TABLE[(64u - 16u) / 2u];
        const TrunkCase cases64[] = {
            {"wo_b      5120x8192 (sk=4)", 5120u, 8192u, 4u},
            {"wo_b      5120x8192 (sk=8)", 5120u, 8192u, 8u},
            {"shexp_w1  2304x5120 (sk=8)", 2304u, 5120u, 8u},
            {"shexp_w2  5120x2304 (sk=6)", 5120u, 2304u, 6u},
        };
        for (size_t ci = 0; ci < sizeof(cases64) / sizeof(cases64[0]); ci++) {
            uint32_t N = cases64[ci].N, K = cases64[ci].K, sk = cases64[ci].sk;
            size_t wbytes = (size_t)(K / 16u) * (N / 16u) * 64u * 2u;
            size_t stride = (wbytes + (K + N) * 2u + 4095u) & ~4095ULL;
            uint32_t recs = (uint32_t)(BANK_BYTES / stride);
            if (recs == 0) recs = 1;
            for (uint32_t si = 0; si < NSETS; si++) {
                uint8_t *rp = vram_bank + (size_t)(si % recs) * stride;
                uint32_t *ka = (uint32_t *)(sets_ka + si * 1024ULL);
                memset(ka, 0, 112);
                *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)(sk == 1u ? out_gpu : part_gpu);
                *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)rp;
                *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x_gpu;
                *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)(rp + wbytes);
                *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)(rp + wbytes + K * 2u);
                ka[10] = N; ka[11] = K; ka[12] = N * 4u; ka[13] = 1u;
                ka[14] = 64u; ka[15] = srow64->mult; ka[16] = srow64->mask; ka[17] = 0x7FFFu;
                ka[18] = 1u; ka[19] = sk; ka[20] = N * 4u; ka[21] = 1u;
                uint32_t *kr = (uint32_t *)(sets_ka + si * 1024ULL + 256);
                memset(kr, 0, 40);
                *(uint64_t *)(kr + 0) = (uint64_t)(uintptr_t)out_gpu;
                *(uint64_t *)(kr + 2) = (uint64_t)(uintptr_t)part_gpu;
                kr[4] = N; kr[5] = sk; kr[6] = N * 4u; kr[7] = 0u;
            }
            uint32_t grid = sk * (N / 128u) * 256u;
            uint32_t rgrid = ((N + 1023u) / 1024u) * 256u;
            for (uint32_t i = 0; i < 6; i++) {
                kfd_enqueue(ctx->k_spec1_n64_fast, sets_ka + (i % NSETS) * 1024ULL, grid, 256u, 4096u, i == 0 ? 3u : 1u);
                if (sk > 1u) kfd_enqueue(ctx->k_split_reduce, sets_ka + (i % NSETS) * 1024ULL + 256, rgrid, 256u, 0u, 1u);
            }
            kfd_kick(); kfd_sync();
            double t0 = now_sec();
            for (uint32_t i = 0; i < ITERS; i++) {
                kfd_enqueue(ctx->k_spec1_n64_fast, sets_ka + (i % NSETS) * 1024ULL, grid, 256u, 4096u, 1u);
                if (sk > 1u) kfd_enqueue(ctx->k_split_reduce, sets_ka + (i % NSETS) * 1024ULL + 256, rgrid, 256u, 0u, 1u);
            }
            kfd_kick(); kfd_sync();
            double dt = (now_sec() - t0) / ITERS;
            printf("  %-28s: %6.1f us (%5.1f GB/s | %.2f MiB)\n",
                   cases64[ci].name, dt * 1e6, ((double)wbytes + (K + N) * 2.0) / dt / 1e9, (double)wbytes / (1024.0 * 1024.0));
        }
    }

    // --- Part B: PAIR1 MoE 5120x2304 top6 (pair_major, w16_18, B=1 and B=4) ---
    printf("\n=== DeepSeek-V4.1 PAIR1 MoE 5120x2304 top6 (pair_major, w16_18, cold 512 MiB VRAM bank) ===\n");
    const uint32_t MK = 5120u, MN = 2304u, TOPK = 6u;
    typedef struct { const char *name; uint32_t ng; uint32_t nu; uint32_t nd; } MoeRateSet;
    const MoeRateSet rsets[4] = {
        {"n=(24,24,28)", 24u, 24u, 28u},
        {"n=(32,32,40)", 32u, 32u, 40u},
        {"n=(32,32,48)", 32u, 32u, 48u},
        {"n=(36,36,44)", 36u, 36u, 44u},
    };
    const uint32_t batches[2] = {1u, 4u};
    for (int ri = 0; ri < 4; ri++) {
        uint32_t ng = rsets[ri].ng, nu = rsets[ri].nu, nd = rsets[ri].nd;
        size_t gb = (size_t)(MK / 16u) * (MN / 16u) * ng * 2u;
        size_t ub = (size_t)(MK / 16u) * (MN / 16u) * nu * 2u;
        size_t db = (size_t)(MN / 16u) * (MK / 16u) * nd * 2u;
        size_t skb = MK * 2u, snb = MN * 2u;
        size_t rec_stride = (gb + ub + db + 4 * (skb + snb) + 4095u) & ~4095ULL;
        uint32_t max_recs = (uint32_t)(BANK_BYTES / rec_stride);

        for (int bi = 0; bi < 2; bi++) {
            uint32_t B = batches[bi];
            uint32_t U = (B == 1u) ? 6u : 22u; // realistic top-6 dedup across B=4 tokens
            uint32_t split_u = (B == 1u) ? 6u : 4u;
            uint32_t masks[64] = {0}, slots[64] = {0};
            if (B == 1u) {
                for (uint32_t u = 0; u < 6u; u++) { masks[u] = 1u; slots[u] = u; }
            } else {
                for (uint32_t b = 0; b < B; b++) {
                    for (uint32_t s = 0; s < TOPK; s++) {
                        uint32_t u = (b * 5u + s) % U;
                        masks[u] |= (1u << b);
                        slots[u] |= (s << (b * 4u));
                    }
                }
            }

            for (uint32_t si = 0; si < NSETS; si++) {
                uint8_t *sb = sets_vram + si * 8192ULL;
                uint64_t *g_ptrs  = (uint64_t *)(sb + 0);
                uint64_t *u_ptrs  = (uint64_t *)(sb + 512);
                uint64_t *d_ptrs  = (uint64_t *)(sb + 1024);
                uint64_t *gs_ptrs = (uint64_t *)(sb + 1536);
                uint64_t *gv_ptrs = (uint64_t *)(sb + 2048);
                uint64_t *us_ptrs = (uint64_t *)(sb + 2560);
                uint64_t *uv_ptrs = (uint64_t *)(sb + 3072);
                uint64_t *ds_ptrs = (uint64_t *)(sb + 3584);
                uint64_t *dv_ptrs = (uint64_t *)(sb + 4096);
                uint32_t *gn_arr  = (uint32_t *)(sb + 4608);
                uint32_t *un_arr  = (uint32_t *)(sb + 4864);
                uint32_t *dn_arr  = (uint32_t *)(sb + 5120);
                uint32_t *m_arr   = (uint32_t *)(sb + 5376);
                uint32_t *s_arr   = (uint32_t *)(sb + 5632);
                uint32_t *ka_gu   = (uint32_t *)(sets_ka + si * 1024ULL + 0);
                uint32_t *ka_dn   = (uint32_t *)(sets_ka + si * 1024ULL + 256);
                uint32_t *ka_red  = (uint32_t *)(sets_ka + si * 1024ULL + 512);

                memset(g_ptrs, 0, 512); memset(u_ptrs, 0, 512); memset(d_ptrs, 0, 512);
                memcpy(m_arr, masks, 256); memcpy(s_arr, slots, 256);
                for (uint32_t u = 0; u < U; u++) {
                    uint32_t rec = (si * U + u) % max_recs;
                    uint8_t *rp = vram_bank + (size_t)rec * rec_stride;
                    g_ptrs[u] = (uint64_t)(uintptr_t)(rp);
                    u_ptrs[u] = (uint64_t)(uintptr_t)(rp + gb);
                    d_ptrs[u] = (uint64_t)(uintptr_t)(rp + gb + ub);
                    uint8_t *hp = rp + gb + ub + db;
                    gs_ptrs[u] = (uint64_t)(uintptr_t)(hp);
                    gv_ptrs[u] = (uint64_t)(uintptr_t)(hp + skb);
                    us_ptrs[u] = (uint64_t)(uintptr_t)(hp + skb + snb);
                    uv_ptrs[u] = (uint64_t)(uintptr_t)(hp + 2 * skb + snb);
                    ds_ptrs[u] = (uint64_t)(uintptr_t)(hp + 2 * skb + 2 * snb);
                    dv_ptrs[u] = (uint64_t)(uintptr_t)(hp + 2 * skb + 3 * snb);
                    gn_arr[u] = ng; un_arr[u] = nu; dn_arr[u] = nd;
                }
                memset(ka_gu, 0, 128);
                *(uint64_t *)(ka_gu + 0)  = (uint64_t)(uintptr_t)mid_gpu;
                *(uint64_t *)(ka_gu + 2)  = (uint64_t)(uintptr_t)x_gpu;
                *(uint64_t *)(ka_gu + 4)  = (uint64_t)(uintptr_t)g_ptrs;
                *(uint64_t *)(ka_gu + 6)  = (uint64_t)(uintptr_t)u_ptrs;
                *(uint64_t *)(ka_gu + 8)  = (uint64_t)(uintptr_t)gs_ptrs;
                *(uint64_t *)(ka_gu + 10) = (uint64_t)(uintptr_t)gv_ptrs;
                *(uint64_t *)(ka_gu + 12) = (uint64_t)(uintptr_t)us_ptrs;
                *(uint64_t *)(ka_gu + 14) = (uint64_t)(uintptr_t)uv_ptrs;
                *(uint64_t *)(ka_gu + 16) = (uint64_t)(uintptr_t)gn_arr;
                *(uint64_t *)(ka_gu + 18) = (uint64_t)(uintptr_t)un_arr;
                *(uint64_t *)(ka_gu + 20) = (uint64_t)(uintptr_t)m_arr;
                *(uint64_t *)(ka_gu + 22) = (uint64_t)(uintptr_t)s_arr;
                *(uint64_t *)(ka_gu + 24) = (uint64_t)(uintptr_t)tbl_vram;
                ka_gu[26] = MK; ka_gu[27] = MN; ka_gu[28] = TOPK; ka_gu[29] = 1u | (2u << 1); // pair_major + w16_18

                memset(ka_dn, 0, 128);
                *(uint64_t *)(ka_dn + 0)  = (uint64_t)(uintptr_t)part_gpu;
                *(uint64_t *)(ka_dn + 2)  = (uint64_t)(uintptr_t)mid_gpu;
                *(uint64_t *)(ka_dn + 4)  = (uint64_t)(uintptr_t)tw_gpu;
                *(uint64_t *)(ka_dn + 6)  = (uint64_t)(uintptr_t)d_ptrs;
                *(uint64_t *)(ka_dn + 8)  = (uint64_t)(uintptr_t)ds_ptrs;
                *(uint64_t *)(ka_dn + 10) = (uint64_t)(uintptr_t)dv_ptrs;
                *(uint64_t *)(ka_dn + 12) = (uint64_t)(uintptr_t)dn_arr;
                *(uint64_t *)(ka_dn + 14) = (uint64_t)(uintptr_t)m_arr;
                *(uint64_t *)(ka_dn + 16) = (uint64_t)(uintptr_t)s_arr;
                *(uint64_t *)(ka_dn + 18) = (uint64_t)(uintptr_t)tbl_vram;
                ka_dn[20] = MN; ka_dn[21] = MK; ka_dn[22] = B; ka_dn[23] = TOPK;
                ka_dn[24] = split_u; ka_dn[25] = 1u | (2u << 1); ka_dn[26] = U;

                memset(ka_red, 0, 40);
                *(uint64_t *)(ka_red + 0) = (uint64_t)(uintptr_t)out_gpu;
                *(uint64_t *)(ka_red + 2) = (uint64_t)(uintptr_t)part_gpu;
                ka_red[4] = B * MK; ka_red[5] = split_u; ka_red[6] = B * MK * 4u; ka_red[7] = 0u;
            }
            stq_hdp_flush();

            uint32_t gu_grid = U * (MN / 128u) * 256u;
            uint32_t dn_grid = split_u * (MK / 128u) * 256u;
            uint32_t rgrid   = ((B * MK + 1023u) / 1024u) * 256u;

            for (uint32_t i = 0; i < 6; i++)
                kfd_enqueue(ctx->k_moe_gu, sets_ka + (i % NSETS) * 1024ULL, gu_grid, 256u, 4096u, i == 0 ? 3u : 1u);
            kfd_kick(); kfd_sync();
            double t0 = now_sec();
            for (uint32_t i = 0; i < ITERS; i++)
                kfd_enqueue(ctx->k_moe_gu, sets_ka + (i % NSETS) * 1024ULL, gu_grid, 256u, 4096u, 1u);
            kfd_kick(); kfd_sync();
            double dt_gu = (now_sec() - t0) / ITERS;

            for (uint32_t i = 0; i < 6; i++) {
                kfd_enqueue(ctx->k_moe_dn, sets_ka + (i % NSETS) * 1024ULL + 256, dn_grid, 256u, 4096u, 1u);
                kfd_enqueue(ctx->k_split_reduce, sets_ka + (i % NSETS) * 1024ULL + 512, rgrid, 256u, 0u, 1u);
            }
            kfd_kick(); kfd_sync();
            t0 = now_sec();
            for (uint32_t i = 0; i < ITERS; i++) {
                kfd_enqueue(ctx->k_moe_dn, sets_ka + (i % NSETS) * 1024ULL + 256, dn_grid, 256u, 4096u, 1u);
                kfd_enqueue(ctx->k_split_reduce, sets_ka + (i % NSETS) * 1024ULL + 512, rgrid, 256u, 0u, 1u);
            }
            kfd_kick(); kfd_sync();
            double dt_dn = (now_sec() - t0) / ITERS;

            double gu_bytes = (double)U * ((double)(gb + ub) + 2.0 * (skb + snb));
            double dn_bytes = (double)U * ((double)db + skb + snb);
            printf("  %s B=%u (U=%2u, su=%u): GU=%6.1f us (%5.1f GB/s) | DN+red=%6.1f us (%5.1f GB/s) | GU+DN=%6.1f us (%5.1f GB/s)\n",
                   rsets[ri].name, B, U, split_u,
                   dt_gu * 1e6, gu_bytes / dt_gu / 1e9,
                   dt_dn * 1e6, dn_bytes / dt_dn / 1e9,
                   (dt_gu + dt_dn) * 1e6, (gu_bytes + dn_bytes) / (dt_gu + dt_dn) / 1e9);
        }
    }
}

// ============================================================================
// Benchmark: Effective Memory Bandwidth (GB/s) for MoE GU+DN and SPEC1 GEMV
// Rotates across a 256 MiB VRAM bank to exceed L2/MALL capacity.
// ============================================================================
static void bench_bandwidth(GpuCtx *ctx) {
    const uint32_t K = 2048, N = 512, TOPK = 8;
    const uint32_t bench_rates[2] = {36u, 64u};
    const uint32_t batches[2] = {1u, 4u};
    const uint32_t orders[2] = {1u, 0u}; // pair_major first, then pack

    // Allocate 256 MiB VRAM pool for cold-DRAM rotating expert banks
    const size_t BANK_BYTES = 256ULL << 20;
    uint8_t *vram_bank = (uint8_t *)kfd_alloc(BANK_BYTES, KFD_ALLOC_VRAM_PUBLIC);
    if (!vram_bank) {
        fprintf(stderr, "WARN: 256 MiB VRAM bank alloc failed, skipping cold-DRAM bench\n");
        return;
    }
    // Fill with non-zero pattern (fast 8B stride)
    uint64_t *vp = (uint64_t *)vram_bank;
    for (size_t i = 0; i < BANK_BYTES / 8; i++) vp[i] = 0x5A3C96F112345678ULL ^ (i * 0x9E3779B97F4A7C15ULL);
    stq_hdp_flush();

    uint8_t *vram_meta = (uint8_t *)kfd_alloc(4ULL << 20, KFD_ALLOC_VRAM_PUBLIC);
    float *x_gpu       = (float *)(vram_meta + 0);
    float *mid_gpu     = (float *)(vram_meta + (1u << 20));
    float *out_gpu     = (float *)(vram_meta + (2u << 20));
    float *tw_gpu      = (float *)(vram_meta + (3u << 20));
    Pair1GpuRow *tbl_vram = (Pair1GpuRow *)(vram_meta + (3u << 20) + 4096u);
    for (uint32_t i = 0; i < 8 * K; i++) x_gpu[i] = 0.01f;
    for (uint32_t i = 0; i < 8 * TOPK; i++) tw_gpu[i] = 0.125f;
    memcpy(tbl_vram, PAIR1_GPU_TABLE, sizeof(PAIR1_GPU_TABLE));

    // 32 rotating kernarg + pointer-table sets in VRAM (kernargs in GTT coherent for PM4 fetch,
    // pointer tables + activations + pair1_table in VRAM).
    const uint32_t NSETS = 32;
    uint8_t *sets_vram = (uint8_t *)kfd_alloc(NSETS * 8192ULL, KFD_ALLOC_VRAM_PUBLIC);
    uint8_t *sets_ka   = (uint8_t *)kfd_alloc(NSETS * 1024ULL, KFD_ALLOC_GTT_COHERENT);

    printf("\n=== Sustained Cold-VRAM Bandwidth Benchmark (256 MiB rotating bank, 2048x512 MoE top8) ===\n");
    for (int oi = 0; oi < 2; oi++) {
        uint32_t order = orders[oi];
        for (int ri = 0; ri < 2; ri++) {
            uint32_t n = bench_rates[ri];
            size_t gu_exp_bytes = (size_t)(K / 16) * (N / 16) * n * 2; // per matrix (gate or up)
            size_t dn_exp_bytes = (size_t)(N / 16) * (K / 16) * n * 2;
            size_t suh_k_bytes  = K * 2;
            size_t svh_n_bytes  = N * 2;
            // Aligned per-expert record in VRAM: gate + up + dn + suh/svh
            size_t rec_stride = (gu_exp_bytes * 2 + dn_exp_bytes + 16384u + 4095u) & ~4095ULL;
            uint32_t max_recs = (uint32_t)(BANK_BYTES / rec_stride);

            for (int bi = 0; bi < 2; bi++) {
                uint32_t B = batches[bi];
                // Unique active experts: B=1 -> 8 unique; B=4 -> 28 unique (realistic top-8 dedup)
                uint32_t U = (B == 1) ? 8u : 28u;
                uint32_t split_u = 4u;
                uint32_t masks[64] = {0}, slots[64] = {0};
                if (B == 1) {
                    for (uint32_t u = 0; u < 8; u++) { masks[u] = 1u; slots[u] = u; }
                } else {
                    // 4 tokens x 8 slots = 32 slots mapped onto 28 unique experts (4 shared)
                    for (uint32_t b = 0; b < B; b++) {
                        for (uint32_t s = 0; s < TOPK; s++) {
                            uint32_t u = (b * 7u + s) % U;
                            masks[u] |= (1u << b);
                            slots[u] |= (s << (b * 4u));
                        }
                    }
                }

                // Populate NSETS rotating sets pointing to distinct VRAM experts
                for (uint32_t si = 0; si < NSETS; si++) {
                    uint8_t *sb = sets_vram + si * 8192ULL;
                    uint64_t *g_ptrs  = (uint64_t *)(sb + 0);
                    uint64_t *u_ptrs  = (uint64_t *)(sb + 512);
                    uint64_t *d_ptrs  = (uint64_t *)(sb + 1024);
                    uint64_t *gs_ptrs = (uint64_t *)(sb + 1536);
                    uint64_t *gv_ptrs = (uint64_t *)(sb + 2048);
                    uint64_t *us_ptrs = (uint64_t *)(sb + 2560);
                    uint64_t *uv_ptrs = (uint64_t *)(sb + 3072);
                    uint64_t *ds_ptrs = (uint64_t *)(sb + 3584);
                    uint64_t *dv_ptrs = (uint64_t *)(sb + 4096);
                    uint32_t *n_arr   = (uint32_t *)(sb + 4608);
                    uint32_t *m_arr   = (uint32_t *)(sb + 4864);
                    uint32_t *s_arr   = (uint32_t *)(sb + 5120);
                    uint32_t *ka_gu   = (uint32_t *)(sets_ka + si * 1024ULL + 0);
                    uint32_t *ka_dn   = (uint32_t *)(sets_ka + si * 1024ULL + 256);

                    memset(g_ptrs, 0, 512); memset(u_ptrs, 0, 512); memset(d_ptrs, 0, 512);
                    memcpy(m_arr, masks, 256); memcpy(s_arr, slots, 256);

                    for (uint32_t u = 0; u < U; u++) {
                        uint32_t rec = (si * U + u) % max_recs;
                        uint8_t *rp = vram_bank + (size_t)rec * rec_stride;
                        g_ptrs[u]  = (uint64_t)(uintptr_t)(rp);
                        u_ptrs[u]  = (uint64_t)(uintptr_t)(rp + gu_exp_bytes);
                        d_ptrs[u]  = (uint64_t)(uintptr_t)(rp + gu_exp_bytes * 2);
                        uint8_t *hp = rp + gu_exp_bytes * 2 + dn_exp_bytes;
                        gs_ptrs[u] = (uint64_t)(uintptr_t)(hp);
                        gv_ptrs[u] = (uint64_t)(uintptr_t)(hp + suh_k_bytes);
                        us_ptrs[u] = (uint64_t)(uintptr_t)(hp + suh_k_bytes + svh_n_bytes);
                        uv_ptrs[u] = (uint64_t)(uintptr_t)(hp + suh_k_bytes * 2 + svh_n_bytes);
                        ds_ptrs[u] = (uint64_t)(uintptr_t)(hp + suh_k_bytes * 2 + svh_n_bytes * 2);
                        dv_ptrs[u] = (uint64_t)(uintptr_t)(hp + suh_k_bytes * 2 + svh_n_bytes * 3);
                        n_arr[u] = n;
                    }

                    memset(ka_gu, 0, 128);
                    *(uint64_t *)(ka_gu + 0)  = (uint64_t)(uintptr_t)mid_gpu;
                    *(uint64_t *)(ka_gu + 2)  = (uint64_t)(uintptr_t)x_gpu;
                    *(uint64_t *)(ka_gu + 4)  = (uint64_t)(uintptr_t)g_ptrs;
                    *(uint64_t *)(ka_gu + 6)  = (uint64_t)(uintptr_t)u_ptrs;
                    *(uint64_t *)(ka_gu + 8)  = (uint64_t)(uintptr_t)gs_ptrs;
                    *(uint64_t *)(ka_gu + 10) = (uint64_t)(uintptr_t)gv_ptrs;
                    *(uint64_t *)(ka_gu + 12) = (uint64_t)(uintptr_t)us_ptrs;
                    *(uint64_t *)(ka_gu + 14) = (uint64_t)(uintptr_t)uv_ptrs;
                    *(uint64_t *)(ka_gu + 16) = (uint64_t)(uintptr_t)n_arr;
                    *(uint64_t *)(ka_gu + 18) = (uint64_t)(uintptr_t)n_arr;
                    *(uint64_t *)(ka_gu + 20) = (uint64_t)(uintptr_t)m_arr;
                    *(uint64_t *)(ka_gu + 22) = (uint64_t)(uintptr_t)s_arr;
                    *(uint64_t *)(ka_gu + 24) = (uint64_t)(uintptr_t)tbl_vram;
                    ka_gu[26] = K; ka_gu[27] = N; ka_gu[28] = TOPK; ka_gu[29] = order;

                    memset(ka_dn, 0, 128);
                    *(uint64_t *)(ka_dn + 0)  = (uint64_t)(uintptr_t)out_gpu;
                    *(uint64_t *)(ka_dn + 2)  = (uint64_t)(uintptr_t)mid_gpu;
                    *(uint64_t *)(ka_dn + 4)  = (uint64_t)(uintptr_t)tw_gpu;
                    *(uint64_t *)(ka_dn + 6)  = (uint64_t)(uintptr_t)d_ptrs;
                    *(uint64_t *)(ka_dn + 8)  = (uint64_t)(uintptr_t)ds_ptrs;
                    *(uint64_t *)(ka_dn + 10) = (uint64_t)(uintptr_t)dv_ptrs;
                    *(uint64_t *)(ka_dn + 12) = (uint64_t)(uintptr_t)n_arr;
                    *(uint64_t *)(ka_dn + 14) = (uint64_t)(uintptr_t)m_arr;
                    *(uint64_t *)(ka_dn + 16) = (uint64_t)(uintptr_t)s_arr;
                    *(uint64_t *)(ka_dn + 18) = (uint64_t)(uintptr_t)tbl_vram;
                    ka_dn[20] = N; ka_dn[21] = K; ka_dn[22] = B; ka_dn[23] = TOPK;
                    ka_dn[24] = split_u; ka_dn[25] = order; ka_dn[26] = U;
                }
                stq_hdp_flush();

                // Warmup + timed 64 back-to-back dispatches rotating across 256 MiB.
                const uint32_t ITERS = 64;
                uint32_t gu_grid = U * (N / 128u) * 256u;
                uint32_t dn_grid = split_u * (K / 128u) * 256u;

                for (uint32_t i = 0; i < 8; i++) {
                    kfd_enqueue(ctx->k_moe_gu, sets_ka + (i % NSETS) * 1024ULL + 0, gu_grid, 256u, 4096u, i == 0 ? 3u : 1u);
                }
                kfd_kick(); kfd_sync();

                double t0 = now_sec();
                for (uint32_t i = 0; i < ITERS; i++) {
                    kfd_enqueue(ctx->k_moe_gu, sets_ka + (i % NSETS) * 1024ULL + 0, gu_grid, 256u, 4096u, 1u);
                }
                kfd_kick(); kfd_sync();
                double dt_gu = (now_sec() - t0) / ITERS;

                for (uint32_t i = 0; i < 8; i++) {
                    kfd_enqueue(ctx->k_moe_dn, sets_ka + (i % NSETS) * 1024ULL + 256, dn_grid, 256u, 4096u, 1u);
                }
                kfd_kick(); kfd_sync();

                t0 = now_sec();
                for (uint32_t i = 0; i < ITERS; i++) {
                    kfd_enqueue(ctx->k_moe_dn, sets_ka + (i % NSETS) * 1024ULL + 256, dn_grid, 256u, 4096u, 1u);
                }
                kfd_kick(); kfd_sync();
                double dt_dn = (now_sec() - t0) / ITERS;

                double gu_bytes = (double)U * (2.0 * gu_exp_bytes + 2.0 * (suh_k_bytes + svh_n_bytes));
                double dn_bytes = (double)U * (1.0 * dn_exp_bytes + suh_k_bytes + svh_n_bytes);
                double gu_gbps  = gu_bytes / dt_gu / 1e9;
                double dn_gbps  = dn_bytes / dt_dn / 1e9;
                double tot_gbps = (gu_bytes + dn_bytes) / (dt_gu + dt_dn) / 1e9;
                printf("  %-10s n=%2u (%.2f bpw) B=%u (U=%2u, su=%u): GU=%6.1f us (%5.1f GB/s) | DN=%6.1f us (%5.1f GB/s) | GU+DN=%6.1f us (%5.1f GB/s)\n",
                       order ? "pair_major" : "pack", n, (double)n / 16.0, B, U, split_u,
                       dt_gu * 1e6, gu_gbps, dt_dn * 1e6, dn_gbps, (dt_gu + dt_dn) * 1e6, tot_gbps);
            }
        }
    }

    // Also benchmark SPEC1 dense GEMV (2048x2048, K=6 n=96, B=1 and B=4, pair_major, split_k=4)
    const uint32_t DK = 2048, DN = 2048, SN = 96, SK = 4;
    size_t sp_bytes = (size_t)(DK / 16) * (DN / 16) * SN * 2; // 3 MiB per matrix
    size_t sp_stride = (sp_bytes + 16384u + 4095u) & ~4095ULL;
    uint32_t sp_recs = (uint32_t)(BANK_BYTES / sp_stride);
    const Spec1Row *srow = &SPEC1_W15_TABLE[(SN - 16) / 2];
    for (int bi = 0; bi < 2; bi++) {
        uint32_t B = batches[bi];
        for (uint32_t si = 0; si < NSETS; si++) {
            uint32_t *ka = (uint32_t *)(sets_ka + si * 1024ULL + 512);
            uint8_t *rp = vram_bank + (size_t)(si % sp_recs) * sp_stride;
            memset(ka, 0, 96);
            *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)out_gpu;
            *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)rp;
            *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x_gpu;
            *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)(rp + sp_bytes);
            *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)(rp + sp_bytes + DK * 2);
            ka[10] = DN; ka[11] = DK; ka[12] = DN * 4u; ka[13] = B;
            ka[14] = SN; ka[15] = srow->mult; ka[16] = srow->mask; ka[17] = 0x7FFFu;
            ka[18] = 1u; ka[19] = SK; ka[20] = B * DN * 4u;
        }
        const uint32_t ITERS = 64;
        uint32_t grid = SK * (DN / 128u) * 256u;
        for (uint32_t i = 0; i < 8; i++)
            kfd_enqueue(ctx->k_spec1_gemv, sets_ka + (i % NSETS) * 1024ULL + 512, grid, 256u, 4096u, 1u);
        kfd_kick(); kfd_sync();
        double t0 = now_sec();
        for (uint32_t i = 0; i < ITERS; i++)
            kfd_enqueue(ctx->k_spec1_gemv, sets_ka + (i % NSETS) * 1024ULL + 512, grid, 256u, 4096u, 1u);
        kfd_kick(); kfd_sync();
        double dt = (now_sec() - t0) / ITERS;
        printf("  SPEC1_GEMV pair_major n=%u (6.00 bpw) 2048x2048 B=%u (sk=%u): %6.1f us (%5.1f GB/s)\n",
               SN, B, SK, dt * 1e6, ((double)sp_bytes + (DK + DN) * 2.0) / dt / 1e9);
    }
}

// ============================================================================
// Oracle Bridge Mode: --oracle-dir <dir> (called by test_stq_gpu.py)
// Reads binary inputs generated by stq_oracle.py, runs GPU kernels, writes outputs.
// ============================================================================
static void read_bin(const char *dir, const char *name, void *dst, size_t bytes) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", p); exit(5); }
    if (fread(dst, 1, bytes, f) != bytes) { fprintf(stderr, "read %s failed\n", p); exit(5); }
    fclose(f);
}

static void write_bin(const char *dir, const char *name, const void *src, size_t bytes) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "wb");
    if (!f) { fprintf(stderr, "open %s failed\n", p); exit(5); }
    if (fwrite(src, 1, bytes, f) != bytes) { fprintf(stderr, "write %s failed\n", p); exit(5); }
    fclose(f);
}

static void run_oracle_dir(GpuCtx *ctx, const char *dir) {
    // 1. PAIR1 dequant (IT=8, OT=8, n=36, pair_major)
    {
        uint32_t IT = 8, OT = 8, n = 36, order = 1;
        uint16_t *tr = (uint16_t *)(ctx->gtt_scratch + (1u << 20));
        uint16_t *out = (uint16_t *)ctx->gtt_scratch;
        read_bin(dir, "pair1_deq_in.bin", tr, (size_t)IT * OT * n * 2);
        const Pair1GpuRow *row = &PAIR1_GPU_TABLE[(n - 24) / 2];
        uint32_t *ka = (uint32_t *)ctx->kernarg;
        memset(ka, 0, 64);
        *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)out;
        *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)tr;
        ka[4] = IT; ka[5] = OT; ka[6] = n; ka[7] = order;
        ka[8] = row->mult; ka[9] = row->rshift; ka[10] = row->mask0; ka[11] = row->mask1;
        ka[12] = 0xFFFFu;
        check_dispatch(kfd_dispatch(ctx->k_pair1_deq, ka, IT * OT * 32u, 32u, 0), "oracle_pair1_deq");
        write_bin(dir, "pair1_deq_out.bin", out, (size_t)IT * 16 * OT * 16 * 2);
    }
    // 2. SPEC1 dequant (IT=8, OT=8, n=96, spec1-w15, pair_major)
    {
        uint32_t IT = 8, OT = 8, n = 96, order = 1;
        uint16_t *tr = (uint16_t *)(ctx->gtt_scratch + (1u << 20));
        uint16_t *out = (uint16_t *)ctx->gtt_scratch;
        read_bin(dir, "spec1_deq_in.bin", tr, (size_t)IT * OT * n * 2);
        const Spec1Row *row = &SPEC1_W15_TABLE[(n - 16) / 2];
        uint32_t *ka = (uint32_t *)ctx->kernarg;
        memset(ka, 0, 64);
        *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)out;
        *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)tr;
        ka[4] = IT; ka[5] = OT; ka[6] = n; ka[7] = order;
        ka[8] = row->mult; ka[9] = row->mask; ka[10] = 0x7FFFu;
        check_dispatch(kfd_dispatch(ctx->k_spec1_deq, ka, IT * OT * 32u, 32u, 0), "oracle_spec1_deq");
        write_bin(dir, "spec1_deq_out.bin", out, (size_t)IT * 16 * OT * 16 * 2);
    }
    // 3. SPEC1 GEMV (B=2, K=256, N=128, n=96, spec1-w15, pack)
    {
        uint32_t B = 2, K = 256, N = 128, n = 96;
        uint8_t *g = ctx->gtt_scratch;
        float *y = (float *)g; g += 65536;
        float *x = (float *)g; g += 65536;
        uint16_t *suh = (uint16_t *)g; g += 4096;
        uint16_t *svh = (uint16_t *)g; g += 4096;
        uint16_t *tr = (uint16_t *)g;
        read_bin(dir, "spec1_gemv_x.bin", x, B * K * 4);
        read_bin(dir, "spec1_gemv_suh.bin", suh, K * 2);
        read_bin(dir, "spec1_gemv_svh.bin", svh, N * 2);
        read_bin(dir, "spec1_gemv_tr.bin", tr, (size_t)(K / 16) * (N / 16) * n * 2);
        const Spec1Row *row = &SPEC1_W15_TABLE[(n - 16) / 2];
        uint32_t *ka = (uint32_t *)ctx->kernarg;
        memset(ka, 0, 96);
        *(uint64_t *)(ka + 0) = (uint64_t)(uintptr_t)y;
        *(uint64_t *)(ka + 2) = (uint64_t)(uintptr_t)tr;
        *(uint64_t *)(ka + 4) = (uint64_t)(uintptr_t)x;
        *(uint64_t *)(ka + 6) = (uint64_t)(uintptr_t)suh;
        *(uint64_t *)(ka + 8) = (uint64_t)(uintptr_t)svh;
        ka[10] = N; ka[11] = K; ka[12] = N * 4u; ka[13] = B;
        ka[14] = n; ka[15] = row->mult; ka[16] = row->mask; ka[17] = 0x7FFFu;
        ka[18] = 0u; ka[19] = 1u; ka[20] = 0u;
        check_dispatch(kfd_dispatch(ctx->k_spec1_gemv, ka, (N / 128u) * 256u, 256u, 4096u), "oracle_spec1_gemv");
        write_bin(dir, "spec1_gemv_y.bin", y, B * N * 4);
    }
    // 4. MoE GU + DN (B=2, topk=2, U=2, K=256, N=128, rates n=36 & n=64, pair_major)
    {
        uint32_t B = 2, TOPK = 2, K = 256, N = 128;
        uint32_t g_n[2] = {36u, 64u}, u_n[2] = {48u, 32u}, d_n[2] = {64u, 36u};
        uint8_t *g = ctx->gtt_scratch;
        float *out_gu = (float *)g; g += 65536;
        float *out_dn = (float *)g; g += 65536;
        float *x      = (float *)g; g += 65536;
        float *tw     = (float *)g; g += 4096;
        uint64_t *gp  = (uint64_t *)g; g += 512;
        uint64_t *up  = (uint64_t *)g; g += 512;
        uint64_t *dp  = (uint64_t *)g; g += 512;
        uint64_t *gsp = (uint64_t *)g; g += 512;
        uint64_t *gvp = (uint64_t *)g; g += 512;
        uint64_t *usp = (uint64_t *)g; g += 512;
        uint64_t *uvp = (uint64_t *)g; g += 512;
        uint64_t *dsp = (uint64_t *)g; g += 512;
        uint64_t *dvp = (uint64_t *)g; g += 512;
        uint32_t *gn  = (uint32_t *)g; g += 256;
        uint32_t *un  = (uint32_t *)g; g += 256;
        uint32_t *dn  = (uint32_t *)g; g += 256;
        uint32_t *um  = (uint32_t *)g; g += 256;
        uint32_t *us  = (uint32_t *)g; g += 256;

        memset(gp, 0, 512); memset(up, 0, 512); memset(dp, 0, 512);
        memset(um, 0, 256); memset(us, 0, 256);
        // Both tokens use expert 0 at slot 0 and expert 1 at slot 1
        um[0] = 3u; us[0] = 0x00u;
        um[1] = 3u; us[1] = 0x11u;

        read_bin(dir, "moe_x.bin", x, B * K * 4);
        read_bin(dir, "moe_tw.bin", tw, B * TOPK * 4);
        for (uint32_t u = 0; u < 2; u++) {
            char fn[64];
            size_t gsz = (size_t)(K / 16) * (N / 16) * g_n[u] * 2;
            size_t usz = (size_t)(K / 16) * (N / 16) * u_n[u] * 2;
            size_t dsz = (size_t)(N / 16) * (K / 16) * d_n[u] * 2;
            gp[u] = (uint64_t)(uintptr_t)g; snprintf(fn, sizeof(fn), "moe_g%u_tr.bin", u); read_bin(dir, fn, g, gsz); g += (gsz + 255u) & ~255u;
            up[u] = (uint64_t)(uintptr_t)g; snprintf(fn, sizeof(fn), "moe_u%u_tr.bin", u); read_bin(dir, fn, g, usz); g += (usz + 255u) & ~255u;
            dp[u] = (uint64_t)(uintptr_t)g; snprintf(fn, sizeof(fn), "moe_d%u_tr.bin", u); read_bin(dir, fn, g, dsz); g += (dsz + 255u) & ~255u;
            gsp[u] = (uint64_t)(uintptr_t)g; snprintf(fn, sizeof(fn), "moe_g%u_suh.bin", u); read_bin(dir, fn, g, K * 2); g += 1024;
            gvp[u] = (uint64_t)(uintptr_t)g; snprintf(fn, sizeof(fn), "moe_g%u_svh.bin", u); read_bin(dir, fn, g, N * 2); g += 1024;
            usp[u] = (uint64_t)(uintptr_t)g; snprintf(fn, sizeof(fn), "moe_u%u_suh.bin", u); read_bin(dir, fn, g, K * 2); g += 1024;
            uvp[u] = (uint64_t)(uintptr_t)g; snprintf(fn, sizeof(fn), "moe_u%u_svh.bin", u); read_bin(dir, fn, g, N * 2); g += 1024;
            dsp[u] = (uint64_t)(uintptr_t)g; snprintf(fn, sizeof(fn), "moe_d%u_suh.bin", u); read_bin(dir, fn, g, N * 2); g += 1024;
            dvp[u] = (uint64_t)(uintptr_t)g; snprintf(fn, sizeof(fn), "moe_d%u_svh.bin", u); read_bin(dir, fn, g, K * 2); g += 1024;
            gn[u] = g_n[u]; un[u] = u_n[u]; dn[u] = d_n[u];
        }
        uint32_t *ka = (uint32_t *)ctx->kernarg;
        memset(ka, 0, 128);
        *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)out_gu;
        *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)x;
        *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)gp;
        *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)up;
        *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)gsp;
        *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)gvp;
        *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)usp;
        *(uint64_t *)(ka + 14) = (uint64_t)(uintptr_t)uvp;
        *(uint64_t *)(ka + 16) = (uint64_t)(uintptr_t)gn;
        *(uint64_t *)(ka + 18) = (uint64_t)(uintptr_t)un;
        *(uint64_t *)(ka + 20) = (uint64_t)(uintptr_t)um;
        *(uint64_t *)(ka + 22) = (uint64_t)(uintptr_t)us;
        *(uint64_t *)(ka + 24) = (uint64_t)(uintptr_t)ctx->pair1_tbl_gpu;
        ka[26] = K; ka[27] = N; ka[28] = TOPK; ka[29] = 1u; // pair_major, w16
        check_dispatch(kfd_dispatch(ctx->k_moe_gu, ka, 2u * (N / 128u) * 256u, 256u, 4096u), "oracle_moe_gu");
        write_bin(dir, "moe_gu_out.bin", out_gu, B * TOPK * N * 4);

        memset(ka, 0, 128);
        *(uint64_t *)(ka + 0)  = (uint64_t)(uintptr_t)out_dn;
        *(uint64_t *)(ka + 2)  = (uint64_t)(uintptr_t)out_gu;
        *(uint64_t *)(ka + 4)  = (uint64_t)(uintptr_t)tw;
        *(uint64_t *)(ka + 6)  = (uint64_t)(uintptr_t)dp;
        *(uint64_t *)(ka + 8)  = (uint64_t)(uintptr_t)dsp;
        *(uint64_t *)(ka + 10) = (uint64_t)(uintptr_t)dvp;
        *(uint64_t *)(ka + 12) = (uint64_t)(uintptr_t)dn;
        *(uint64_t *)(ka + 14) = (uint64_t)(uintptr_t)um;
        *(uint64_t *)(ka + 16) = (uint64_t)(uintptr_t)us;
        *(uint64_t *)(ka + 18) = (uint64_t)(uintptr_t)ctx->pair1_tbl_gpu;
        ka[20] = N; ka[21] = K; ka[22] = B; ka[23] = TOPK;
        ka[24] = 1u; ka[25] = 1u; ka[26] = 2u;
        check_dispatch(kfd_dispatch(ctx->k_moe_dn, ka, (K / 128u) * 256u, 256u, 4096u), "oracle_moe_dn");
        write_bin(dir, "moe_dn_out.bin", out_dn, B * K * 4);
    }
    printf("PASS ORACLE_DIR_EXEC: wrote all 5 GPU outputs to %s\n", dir);
}

int main(int argc, char **argv) {
    const char *kdir = "build/gfx1201";
    const char *oracle_dir = NULL;
    int do_bench = 1;
    int bench_only = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kdir") == 0 && i + 1 < argc) kdir = argv[++i];
        else if (strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) oracle_dir = argv[++i];
        else if (strcmp(argv[i], "--no-bench") == 0) do_bench = 0;
        else if (strcmp(argv[i], "--bench-only") == 0) bench_only = 1;
    }

    init_tensor_perm();
    int64_t rc = kfd_init();
    if (rc != 0) {
        fprintf(stderr, "FAIL: kfd_init() returned %lld\n", (long long)rc);
        return 1;
    }

    GpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    char path[512];
    snprintf(path, sizeof(path), "%s/k_stq_pair1_dequant_tile.bin", kdir); ctx.k_pair1_deq = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_spec1_dequant_tile.bin", kdir); ctx.k_spec1_deq = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_pair1_moe_gu.bin", kdir);       ctx.k_moe_gu    = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_pair1_moe_dn.bin", kdir);       ctx.k_moe_dn    = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_spec1_gemv.bin", kdir);         ctx.k_spec1_gemv = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_spec1_n64_fast.bin", kdir);     ctx.k_spec1_n64_fast = load_kernel_bin_opt(path);
    snprintf(path, sizeof(path), "%s/k_stq_spec1_n96_fast.bin", kdir);     ctx.k_spec1_n96_fast = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_split_reduce.bin", kdir);       ctx.k_split_reduce = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_build_head_2bit.bin", kdir);    ctx.k_build_head_2bit = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_head_screen_2bit.bin", kdir);   ctx.k_head_screen_2bit = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_head_pick_toph.bin", kdir);     ctx.k_head_pick_toph = load_kernel_bin(path);
    snprintf(path, sizeof(path), "%s/k_stq_head_verify_n96.bin", kdir);    ctx.k_head_verify_n96 = load_kernel_bin(path);

    ctx.kernarg       = kfd_alloc(4096, KFD_ALLOC_GTT_COHERENT);
    ctx.pair1_tbl_gpu = (Pair1GpuRow *)kfd_alloc(4096, KFD_ALLOC_GTT_COHERENT);
    ctx.gtt_cap       = 16ULL << 20;
    ctx.vram_cap      = 16ULL << 20;
    ctx.gtt_scratch   = (uint8_t *)kfd_alloc(ctx.gtt_cap, KFD_ALLOC_GTT_COHERENT);
    ctx.vram_scratch  = (uint8_t *)kfd_alloc(ctx.vram_cap, KFD_ALLOC_VRAM_PUBLIC);
    if (!ctx.kernarg || !ctx.pair1_tbl_gpu || !ctx.gtt_scratch || !ctx.vram_scratch) {
        fprintf(stderr, "FAIL: kfd_alloc scratch failed\n");
        return 2;
    }
    memcpy(ctx.pair1_tbl_gpu, PAIR1_GPU_TABLE, sizeof(PAIR1_GPU_TABLE));

    if (oracle_dir) {
        run_oracle_dir(&ctx, oracle_dir);
    } else if (bench_only) {
        test_and_bench_lm_head(&ctx, 1);
        bench_bandwidth(&ctx);
        bench_deepseek_v41_shapes(&ctx);
    } else {
        test_pair1_exhaustive(&ctx);
        test_spec1_exhaustive(&ctx);
        test_moe_gu_and_dn(&ctx);
        test_spec1_gemv(&ctx);
        test_spec1_n96_fast_and_grouped(&ctx);
        test_spec1_n64_fast(&ctx);
        test_pair1_fast_b1(&ctx);
        test_lm_head_tie_breaking(&ctx);
        test_and_bench_lm_head(&ctx, do_bench);
        if (do_bench) {
            bench_bandwidth(&ctx);
            bench_deepseek_v41_shapes(&ctx);
        }
    }

    kfd_fini();
    return 0;
}
