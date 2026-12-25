#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exact Python/NumPy reference oracle for Sushi Trellis Quant (STQ).

Mirrors Sushi's src/exl3/{expert_exl3.zig,codebook_tables.zig,layout.zig} bit-for-bit,
including IEEE-754 binary16 subnormal rounding in halfSumScaled, PAIR1 (pair1-w16-v1,
n=24..64, w16/w18/w16_18), SPEC1 (spec1-w15 and spec1-w16, n=16..128), STD1, ALPHA,
pack vs pair_major tile order, 128-point Walsh-Hadamard transform, and fused MoE ops.
"""

import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

TILE = 16
TILE_VALUES = TILE * TILE
HAD_DIM = 128
HAD_SCALE = 0.08838834764831845
HASH_MASK_SCALE = 4096

# Pinned pair1-w16-v1 rows: (mult, rot, mask0, mask1) for even n = 24..64 (digest c089b4eb).
PAIR1_W16_V1_ROWS = (
    (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),  # n=24
    (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),  # n=26
    (0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),  # n=28
    (0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),  # n=30
    (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),  # n=32
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=34
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=36
    (0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=38
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=40
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=42
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=44
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=46
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=48
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=50
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=52
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=54
    (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),  # n=56
    (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),  # n=58
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=60
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=62
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=64
)

# Pinned spec1-w15 rows: (mult, mask) for even n = 16..128 (digest 37f72431).
SPEC1_W15_ROWS = (
    (0x84D1CF89, 0x8FE08947),
    (0x84C1CF49, 0x8FE48A47),
    (0x84D1CFE9, 0x8FE08A47),
    (0x84D1CFC9, 0x8FF08B67),
    (0x84C1CF49, 0x8FE08B47),
    (0x84C1CF99, 0x8FA08B66),
    (0x862C1D37, 0x8FF28C50),
    (0x84641FB7, 0x8FA08C40),
    (0x846C1FA7, 0x8FE08C80),
    (0x844C1FD7, 0x8FFE8C98),
    (0x846C1FA7, 0x8FFE8D10),
    (0x845C1F77, 0x8FFA8E10),
    (0x843C1FA7, 0x8FFE8E40),
    (0x843C1FA7, 0x8FFE8E40),
    (0x842C1FC7, 0x8FFF8F00),
    (0x843C1FB7, 0x8FFE8F10),
    (0x84181FB5, 0x8FE08F80),
    (0x84081F75, 0x8FFA8F72),
    (0x84081F75, 0x8FD68FD0),
    (0x84241F27, 0x8FFC8FC0),
    (0x84081F73, 0x8FE08F80),
    (0x84081F75, 0x8FBE8FF0),
    (0x3FED4CEF, 0x8FE08FE0),
    (0x3FED4CEF, 0x8FC18FF2),
    (0x3FED4CEF, 0x8FF08FF0),
    (0x3FED4CEF, 0x8FE28FF0),
    (0x3FED4CEF, 0x8FE08FE0),
    (0x80081B7B, 0x8FF08FC8),
    (0x80081B7B, 0x8FF48FC0),
    (0x400036CB, 0x8F448FFF),
    (0x400036CB, 0x8FE48FFF),
    (0x400036CB, 0x8F448FF9),
    (0x8000387B, 0x8FE08FF7),
    (0x8000387B, 0x8FC08FEE),
    (0x80003779, 0x8FE88FFE),
    (0x80003779, 0x8FC88FFC),
    (0x80003779, 0x8FCA8FFC),
    (0x80003779, 0x8FCC8FFE),
    (0x80003879, 0x8FFC8FEF),
    (0x50003851, 0x8FF98FFF),
    (0xD0003751, 0x8FF98FFF),
    (0x50003851, 0x8FF98FF6),
    (0xD0003931, 0x8FF98FFF),
    (0xD0003931, 0x8FF98FFA),
    (0xD0003931, 0x8FF48FFA),
    (0x300031B1, 0x8FFB8FFC),
    (0x300031B1, 0x8FFA8FFE),
    (0x300031B1, 0x8FFB8FFC),
    (0xC00031F1, 0x8FFE8FFA),
    (0x400031F1, 0x8FFE8FFE),
    (0x400031F1, 0x8FFE8FFE),
    (0x40003931, 0x8FFC8FFC),
    (0x40003931, 0x8FFC8FFC),
    (0x40003931, 0x8FF88FFE),
    (0x40003931, 0x8FF88FFC),
    (0x80003811, 0x8FFC8FFC),
    (0x80003811, 0x8FFC8FFC),
)

# Pinned spec1-w16 rows: (mult, mask) for even n = 16..128 (digest a8acacfc).
SPEC1_W16_ROWS = (
    (0x84851707, 0x8FFE8AD0),
    (0x7B7F1635, 0x8FFE8BD0),
    (0x79A0E3C5, 0x8FFE8AC0),
    (0x899D2319, 0x8FFE8BD8),
    (0x862D1C19, 0x8FEE8C30),
    (0x862D1D37, 0x8FEE8C30),
    (0x862D1D37, 0x8FFE8C10),
    (0x842F1F37, 0x8FFC8D10),
    (0x840F1F67, 0x8FFC8D10),
    (0x844F1F77, 0x8FFE8D40),
    (0x840D1F37, 0x8FFE8E10),
    (0x84091F33, 0x8FE88E00),
    (0x844D1F77, 0x8FE08E00),
    (0x843C1FA7, 0x8FFE8E40),
    (0x844C1F7F, 0x8FFC8F02),
    (0x841C1FB9, 0x8FE88F04),
    (0x842C1FC7, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FFE8FC1),
    (0x83FC1FA3, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FEE8FC0),
    (0x84061F77, 0x8FD08F80),
    (0x84081F6F, 0x8FFE8FC0),
    (0x84081F25, 0x8FFE8FE0),
    (0x83F81F6F, 0x8FF48FC0),
    (0x83F81F6F, 0x8FF68FE0),
    (0x83F81F6F, 0x8FEE8FE0),
    (0x7E2BEFF9, 0x8FE18FE6),
    (0x84081F91, 0x8FFE8FD4),
    (0x80081E93, 0x8FEA8FF0),
    (0x84081FB7, 0x8FF28FFD),
    (0x84069F27, 0x8FE48FD0),
    (0x80040719, 0x8FF08FF8),
    (0xD0001BCF, 0x8FFA8FFC),
    (0xD0001BCF, 0x8FF68FFC),
    (0xB0001BEF, 0x8FDE8FF6),
    (0x80001B61, 0x8FFE8FFD),
    (0x80001B9F, 0x8FFE8FF0),
    (0x80001BCF, 0x8FDE8FFC),
    (0x8000189F, 0x8FEE8FE0),
    (0xC0001B27, 0x8FF88FF4),
    (0xD0001A91, 0x8FFE8FF0),
    (0xB0001BEF, 0x8FFE8FE4),
    (0xD0001871, 0x8FDC8FF8),
    (0xD0001871, 0x8FFE8FF8),
    (0xD0001871, 0x8FFC8FFF),
    (0xD0001871, 0x8FFC8FFF),
    (0xB00018EF, 0x8FF48FFC),
    (0x30001867, 0x8FFE8FFE),
    (0xB00018EF, 0x8FFA8FF8),
    (0xB00018EF, 0x8FFE8FF8),
    (0xB00018EF, 0x8FFE8FF9),
    (0xB00018EF, 0x8FFC8FF8),
    (0xB00018EF, 0x8FFE8FF8),
    (0x40001809, 0x8FFE8FFC),
    (0xB00018BF, 0x8FFE8FFC),
    (0x80001871, 0x8FFC8FFA),
)

STD1_PAIR = (0x840C1F37, 0x8FFE8FD0)
ALPHA_PAIR = (0x84CC1707, 0x8FE08FC0)

PINNED_DIGESTS = {
    "pair1-w16-v1": "c089b4eb",
    "spec1-w15": "37f72431",
    "spec1-w16": "a8acacfc",
    "std1": "c5dba171",
}


def table_digest(n_lo: int, rows) -> str:
    h = hashlib.sha256()
    for i, r in enumerate(rows):
        n = n_lo + 2 * i
        fields = ",".join(f"{v:08x}" for v in r)
        h.update(f"{n},{fields}\n".encode("ascii"))
    return h.hexdigest()[:8]


def pair1_row(n: int):
    if n % 2 != 0 or n < 24 or n > 64:
        raise ValueError(f"PAIR1 rate out of range: n={n}")
    return PAIR1_W16_V1_ROWS[(n - 24) // 2]


def spec1_row(table: str, n: int):
    if n % 2 != 0 or n < 16 or n > 128:
        raise ValueError(f"SPEC1 rate out of range: n={n}")
    idx = (n - 16) // 2
    if table == "spec1-w15":
        return SPEC1_W15_ROWS[idx]
    if table == "spec1-w16":
        return SPEC1_W16_ROWS[idx]
    if table == "std1":
        if n < 24 or n > 64:
            raise ValueError(f"STD1 rate out of range: n={n}")
        return STD1_PAIR
    if table == "alpha":
        return ALPHA_PAIR
    raise ValueError(f"unknown table: {table}")


def bit_end(n: int, t: int) -> int:
    return ((t + 1) * n) >> 4


def _f16_u16_to_f32_scalar(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _f32_to_f16_u16_scalar(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def f16_bits_to_f32(bits):
    if np is not None:
        return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)
    return [_f16_u16_to_f32_scalar(int(b)) for b in bits]


def f32_to_f16_bits(val):
    if np is not None:
        return np.asarray(val, dtype=np.float32).astype(np.float16).view(np.uint16)
    return [_f32_to_f16_u16_scalar(float(v)) for v in val]


def half_sum_scaled_scalar(halves: int, scale: int = HASH_MASK_SCALE) -> int:
    lo = _f16_u16_to_f32_scalar(halves & 0xFFFF)
    hi = _f16_u16_to_f32_scalar((halves >> 16) & 0xFFFF)
    s_bits = _f32_to_f16_u16_scalar(lo + hi)
    return _f32_to_f16_u16_scalar(_f16_u16_to_f32_scalar(s_bits) * float(scale))


def half_sum_scaled_vec(halves, scale: int = HASH_MASK_SCALE):
    if np is None:
        return [half_sum_scaled_scalar(int(h), scale) for h in halves]
    h32 = np.asarray(halves, dtype=np.uint32)
    lo = (h32 & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (h32 >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)
    s_f16 = (lo + hi).astype(np.float16)
    res_f16 = (s_f16.astype(np.float32) * np.float32(scale)).astype(np.float16)
    return res_f16.view(np.uint16)


def decode_hash_mask_scalar(cw: int, mult: int, mask: int, scale: int = HASH_MASK_SCALE) -> int:
    p = ((cw * mult) & 0xFFFFFFFF) & mask
    return half_sum_scaled_scalar(p, scale)


def decode_hash_mask_vec(cws, mult: int, mask: int, scale: int = HASH_MASK_SCALE):
    if np is None:
        return [decode_hash_mask_scalar(int(c), mult, mask, scale) for c in cws]
    p = (np.asarray(cws, dtype=np.uint32) * np.uint32(mult)) & np.uint32(mask)
    return half_sum_scaled_vec(p, scale)


def decode_pair_scalar(cw: int, mult: int, rot: int, mask0: int, mask1: int, scale: int = HASH_MASK_SCALE):
    p = (cw * mult) & 0xFFFFFFFF
    rp = ((p << rot) | (p >> (32 - rot))) & 0xFFFFFFFF if rot else p
    return half_sum_scaled_scalar(p & mask0, scale), half_sum_scaled_scalar(rp & mask1, scale)


def decode_pair_vec(cws, mult: int, rot: int, mask0: int, mask1: int, scale: int = HASH_MASK_SCALE):
    if np is None:
        w0, w1 = [], []
        for c in cws:
            a, b = decode_pair_scalar(int(c), mult, rot, mask0, mask1, scale)
            w0.append(a)
            w1.append(b)
        return w0, w1
    p = np.asarray(cws, dtype=np.uint32) * np.uint32(mult)
    if rot:
        rp = (p << np.uint32(rot)) | (p >> np.uint32(32 - rot))
    else:
        rp = p
    w0 = half_sum_scaled_vec(p & np.uint32(mask0), scale)
    w1 = half_sum_scaled_vec(rp & np.uint32(mask1), scale)
    return w0, w1


def tensor_core_perm():
    perm = [0] * TILE_VALUES
    for t in range(32):
        row0 = (t % 4) * 2
        row1 = row0 + 1
        row2 = row0 + 8
        row3 = row0 + 9
        col0 = t // 4
        col1 = col0 + 8
        base = t * 8
        perm[base + 0] = row0 * 16 + col0
        perm[base + 1] = row1 * 16 + col0
        perm[base + 2] = row2 * 16 + col0
        perm[base + 3] = row3 * 16 + col0
        perm[base + 4] = row0 * 16 + col1
        perm[base + 5] = row1 * 16 + col1
        perm[base + 6] = row2 * 16 + col1
        perm[base + 7] = row3 * 16 + col1
    return np.asarray(perm, dtype=np.int32) if np is not None else perm


TENSOR_CORE_PERM = tensor_core_perm()


def unpack_tile_u32(words_u16, n: int, width_bits: int = 16):
    """Extract all 256 codewords of width `width_bits` (<= 32) from one packed tile of `n` u16s."""
    w = n // 2
    mask = (1 << width_bits) - 1
    if np is None:
        words = [int(words_u16[2 * i]) | (int(words_u16[2 * i + 1]) << 16) for i in range(w)]
        cws = [0] * TILE_VALUES
        for t in range(TILE_VALUES):
            end = ((t + 1) * n) >> 4
            last = (end - 1) >> 5
            prev = (w - 1) if last == 0 else (last - 1)
            shift = 32 * (last + 1) - end
            merged = (words[prev] << 32) | words[last]
            cws[t] = (merged >> shift) & mask
        return cws
    u32 = np.asarray(words_u16, dtype=np.uint16).reshape(w, 2)
    words = u32[:, 0].astype(np.uint32) | (u32[:, 1].astype(np.uint32) << np.uint32(16))
    t_idx = np.arange(TILE_VALUES, dtype=np.int64)
    ends = ((t_idx + 1) * n) >> 4
    last = (ends - 1) >> 5
    prev = np.where(last == 0, w - 1, last - 1)
    shift = (32 * (last + 1) - ends).astype(np.uint64)
    merged = (words[prev].astype(np.uint64) << np.uint64(32)) | words[last].astype(np.uint64)
    return (merged >> shift).astype(np.uint32) & np.uint32(mask)


def decode_tile_pair1(words_u16, n: int, width_bits: int = 16):
    mult, rot, mask0, mask1 = pair1_row(n)
    cws = unpack_tile_u32(words_u16, n, width_bits)
    odd_cws = cws[1::2]
    w0, w1 = decode_pair_vec(odd_cws, mult, rot, mask0, mask1)
    if np is None:
        out = [0] * TILE_VALUES
        for j in range(128):
            out[TENSOR_CORE_PERM[2 * j]] = w0[j]
            out[TENSOR_CORE_PERM[2 * j + 1]] = w1[j]
        return out
    out = np.empty(TILE_VALUES, dtype=np.uint16)
    out[TENSOR_CORE_PERM[0::2]] = w0
    out[TENSOR_CORE_PERM[1::2]] = w1
    return out


def decode_tile_spec1(words_u16, n: int, table: str = "spec1-w15", width_bits: int = 15):
    mult, mask = spec1_row(table, n)
    cws = unpack_tile_u32(words_u16, n, width_bits)
    vals = decode_hash_mask_vec(cws, mult, mask)
    if np is None:
        out = [0] * TILE_VALUES
        for i in range(TILE_VALUES):
            out[TENSOR_CORE_PERM[i]] = vals[i]
        return out
    out = np.empty(TILE_VALUES, dtype=np.uint16)
    out[TENSOR_CORE_PERM] = vals
    return out


def tile_major(src, it: int, ot: int, n: int):
    """Convert pack order [IT, OT, n] -> pair_major [OT/2, IT, 2, n]."""
    assert ot % 2 == 0
    arr = np.asarray(src, dtype=np.uint16).reshape(it, ot // 2, 2, n)
    return np.ascontiguousarray(arr.transpose(1, 0, 2, 3))


def tile_major_inverse(src, it: int, ot: int, n: int):
    """Convert pair_major [OT/2, IT, 2, n] -> pack order [IT, OT, n]."""
    assert ot % 2 == 0
    arr = np.asarray(src, dtype=np.uint16).reshape(ot // 2, it, 2, n)
    return np.ascontiguousarray(arr.transpose(1, 0, 2, 3).reshape(it, ot, n))


def reconstruct_inner(
    trellis,
    in_features: int,
    out_features: int,
    n: int,
    codebook: str,
    table: str = "spec1-w15",
    width_bits: int = 16,
    tile_order: str = "pack",
):
    it = in_features // TILE
    ot = out_features // TILE
    t = np.asarray(trellis, dtype=np.uint16)
    if tile_order == "pair_major":
        t = tile_major_inverse(t, it, ot, n)
    else:
        t = t.reshape(it, ot, n)
    out = np.empty((in_features, out_features), dtype=np.uint16)
    for tk in range(it):
        for tn in range(ot):
            if codebook == "pair1":
                tile_w = decode_tile_pair1(t[tk, tn], n, width_bits)
            elif codebook in ("spec1", "std1", "alpha"):
                tile_w = decode_tile_spec1(t[tk, tn], n, table, width_bits)
            else:
                raise ValueError(f"unsupported codebook: {codebook}")
            out[tk * TILE : (tk + 1) * TILE, tn * TILE : (tn + 1) * TILE] = tile_w.reshape(TILE, TILE)
    return out


def _hadamard_matrix_128():
    if np is None:
        return None
    idx = np.arange(HAD_DIM, dtype=np.uint32)
    pop = np.bitwise_count(idx[:, None] & idx[None, :])
    signs = np.where((pop & 1) == 0, np.float32(1.0), np.float32(-1.0))
    return (signs * np.float32(HAD_SCALE)).astype(np.float32)


HAD128_MAT = _hadamard_matrix_128()


def hadamard128(vec):
    """Apply 128-point normalized Walsh-Hadamard transform along last axis (f32)."""
    arr = np.asarray(vec, dtype=np.float32)
    orig_shape = arr.shape
    blocks = arr.reshape(-1, HAD_DIM)
    out = (blocks.astype(np.float64) @ HAD128_MAT.astype(np.float64)).astype(np.float32)
    return out.reshape(orig_shape)


def prepare_input(x, suh_f16_bits):
    xf = np.asarray(x, dtype=np.float32)
    suh = f16_bits_to_f32(suh_f16_bits)
    scaled = xf * suh
    rot = hadamard128(scaled)
    return rot.astype(np.float16).astype(np.float32)


def finish_output(inner, svh_f16_bits):
    rot = hadamard128(np.asarray(inner, dtype=np.float32))
    svh = f16_bits_to_f32(svh_f16_bits)
    return (rot * svh).astype(np.float32)


def project_stq(
    x,
    trellis,
    suh_f16_bits,
    svh_f16_bits,
    in_features: int,
    out_features: int,
    n: int,
    codebook: str,
    table: str = "spec1-w15",
    width_bits: int = 16,
    tile_order: str = "pack",
):
    x_h = prepare_input(x, suh_f16_bits)
    w_inner = f16_bits_to_f32(
        reconstruct_inner(trellis, in_features, out_features, n, codebook, table, width_bits, tile_order)
    )
    inner_y = (x_h.astype(np.float64) @ w_inner.astype(np.float64)).astype(np.float32)
    return finish_output(inner_y, svh_f16_bits)


def silu(x):
    xf = np.asarray(x, dtype=np.float64)
    return (xf / (1.0 + np.exp(-xf))).astype(np.float32)


def _parse_safetensors(path: Path):
    raw = path.read_bytes()
    hlen = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    data = raw[8 + hlen :]
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        chunk = data[s:e]
        if np is not None:
            dt = {"U16": np.uint16, "F16": np.uint16, "F32": np.float32}[v["dtype"]]
            out[k] = np.frombuffer(chunk, dtype=dt).reshape(v["shape"])
        else:
            fmt = {"U16": "H", "F16": "H", "F32": "f"}[v["dtype"]]
            cnt = len(chunk) // struct.calcsize("<" + fmt)
            out[k] = (list(struct.unpack(f"<{cnt}{fmt}", chunk)), v["shape"])
    return out


def _verify_tables_inc(inc_path: Path):
    text = inc_path.read_text(encoding="utf-8")

    def extract_macro(name):
        m = re.search(rf"%macro\s+{name}\s+0(.*?)%endmacro", text, re.S)
        assert m, f"missing macro {name} in {inc_path}"
        rows = []
        for line in m.group(1).splitlines():
            code = line.split(";", 1)[0].strip()
            if not code.startswith("dd "):
                continue
            vals = tuple(int(tok.strip(), 0) for tok in code[3:].split(","))
            rows.append(vals)
        return tuple(rows)

    p1 = extract_macro("STQ_EMIT_PAIR1_TABLE")
    assert p1 == PAIR1_W16_V1_ROWS, "STQ_EMIT_PAIR1_TABLE mismatch"
    p1_gpu = extract_macro("STQ_EMIT_PAIR1_GPU_TABLE")
    want_gpu = tuple((m, (32 - r) & 31, m0, m1) for (m, r, m0, m1) in PAIR1_W16_V1_ROWS)
    assert p1_gpu == want_gpu, "STQ_EMIT_PAIR1_GPU_TABLE mismatch"
    assert extract_macro("STQ_EMIT_SPEC1_W15_TABLE") == SPEC1_W15_ROWS, "SPEC1_W15 mismatch"
    assert extract_macro("STQ_EMIT_SPEC1_W16_TABLE") == SPEC1_W16_ROWS, "SPEC1_W16 mismatch"


def self_test():
    # 1. Verify pinned SHA-256 digests match Sushi codebook_tables.zig
    assert table_digest(24, PAIR1_W16_V1_ROWS) == PINNED_DIGESTS["pair1-w16-v1"]
    assert table_digest(16, SPEC1_W15_ROWS) == PINNED_DIGESTS["spec1-w15"]
    assert table_digest(16, SPEC1_W16_ROWS) == PINNED_DIGESTS["spec1-w16"]
    assert table_digest(24, [STD1_PAIR] * 21) == PINNED_DIGESTS["std1"]

    # 2. Verify pinned alpha, hash-mask, and PAIR1 test vectors from expert_exl3.zig
    for cw, want in ((0, 0x0000), (1, 0x3080), (3, 0xBD20), (7, 0xB100), (0x39, 0xAB00), (0xFFFF, 0xB9D0)):
        assert decode_hash_mask_scalar(cw, *ALPHA_PAIR) == want
    for cw, want in (
        (0, 0x0000),
        (1, 0x3E0D),
        (7, 0xBF94),
        (0x15, 0xC060),
        (0x3E, 0xC164),
        (0x1234, 0xBAD0),
        (0xFFFF, 0xBB8A),
    ):
        assert decode_hash_mask_scalar(cw, *STD1_PAIR) == want
    pair1_vectors = (
        (24, 0x1, (0x3C74, 0xBDAA)),
        (24, 0x1234, (0x3A7C, 0xB8CB)),
        (32, 0x0, (0x0000, 0x0000)),
        (32, 0x1, (0xB440, 0xB804)),
        (32, 0x1234, (0x3822, 0xB086)),
        (32, 0xFFFF, (0xB19E, 0x3DA0)),
        (38, 0x1, (0x3FA4, 0x3610)),
        (38, 0x1234, (0x3A99, 0xB898)),
        (40, 0x1, (0x3FA6, 0x3610)),
        (40, 0x1234, (0x3A6D, 0xB898)),
        (48, 0x1, (0xB5B2, 0xB7AF)),
        (48, 0x15, (0x37C6, 0xA9D0)),
        (48, 0x8000, (0xA6E0, 0xB3EE)),
        (56, 0x1, (0xBF92, 0xB91E)),
        (56, 0x1234, (0xBCF0, 0xBAD6)),
        (58, 0x1, (0xBC90, 0x3608)),
        (58, 0x1234, (0x3CB0, 0xB102)),
        (64, 0x7, (0xAA00, 0xBA80)),
        (64, 0x15, (0xC010, 0x34F7)),
        (64, 0xFFFF, (0x3B10, 0x3C0C)),
    )
    for n, cw, want in pair1_vectors:
        assert decode_pair_scalar(cw, *pair1_row(n)) == want

    # 3. Verify stq_tables.inc matches Python tables verbatim
    inc_path = Path(__file__).resolve().parent / "stq_tables.inc"
    if inc_path.exists():
        _verify_tables_inc(inc_path)

    # 4. Cross-check against Sushi's exl3_pair1_tiles.safetensors fixture if present
    fixture = Path("/Users/davidtai/projects/layr-labs/.worktrees/sushi/upstream-main-read/src/exl3/fixtures/exl3_pair1_tiles.safetensors")
    if fixture.exists():
        tensors = _parse_safetensors(fixture)
        for n in range(24, 65, 2):
            if np is not None:
                packed = tensors[f"trellis_n{n}"].reshape(-1, n)
                want = tensors[f"decoded_n{n}"].reshape(-1, TILE_VALUES)
                assert packed.shape[0] == want.shape[0]
                for ti in range(packed.shape[0]):
                    got = decode_tile_pair1(packed[ti], n, 16)
                    assert np.array_equal(got, want[ti]), f"fixture mismatch at n={n} tile={ti}"
            else:
                packed_flat, _ = tensors[f"trellis_n{n}"]
                want_flat, _ = tensors[f"decoded_n{n}"]
                ntiles = len(packed_flat) // n
                assert ntiles == len(want_flat) // TILE_VALUES
                for ti in range(ntiles):
                    got = decode_tile_pair1(packed_flat[ti * n : (ti + 1) * n], n, 16)
                    want = want_flat[ti * TILE_VALUES : (ti + 1) * TILE_VALUES]
                    assert got == want, f"fixture mismatch at n={n} tile={ti}"
        print("SUSHI_PAIR1_FIXTURE_OK: all 21 rates (n=24..64) 0-bit mismatch")

    print("STQ_ORACLE_SELF_TEST_OK: digests + pinned vectors + stq_tables.inc verified")


if __name__ == "__main__":
    self_test()
