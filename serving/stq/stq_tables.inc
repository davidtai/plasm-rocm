; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ============================================================================
; serving/stq/stq_tables.inc - Pinned Sushi Trellis Quant (STQ) Codebook Tables
;
; Extracted verbatim from Sushi (src/exl3/expert_exl3.zig & codebook_tables.zig):
;   - pair1-w16-v1 (digest c089b4eb): 21 even rates n = 24..64  (K = 1.5..4.0)
;   - spec1-w15    (digest 37f72431): 57 even rates n = 16..128 (K = 1.0..8.0)
;   - spec1-w16    (digest a8acacfc): 57 even rates n = 16..128 (K = 1.0..8.0)
;   - std1         (digest c5dba171): global hash-mask pair (0x840C1F37, 0x8FFE8FD0)
;
; Row layout for GPU table upload:
;   STQ_EMIT_PAIR1_GPU_TABLE: 21 x 16B entries {mult, (32-rot)&31, mask0, mask1}
;                             for direct s_load_b128 + v_alignbit_b32 rotl.
;   STQ_EMIT_PAIR1_TABLE:     21 x 16B entries {mult, rot, mask0, mask1}
;   STQ_EMIT_SPEC1_W15_TABLE: 57 x 8B  entries {mult, mask}
;   STQ_EMIT_SPEC1_W16_TABLE: 57 x 8B  entries {mult, mask}
; ============================================================================

%ifndef STQ_TABLES_INC
%define STQ_TABLES_INC

%define STQ_TILE                16
%define STQ_TILE_VALUES         256
%define STQ_HAD_DIM             128
%define STQ_HAD_SCALE_F32       0x3DB504F3      ; 1 / sqrt(128) = 0.08838834764831845f
%define STQ_HAD_SCALE_4096_F32  0x43B504F3      ; 4096 / sqrt(128) = 362.0386657714844f
%define STQ_SCALE_PK_F16        0x6C006C00      ; fp16x2(4096.0, 4096.0)
%define STQ_PERM_LO             0x05040100      ; v_perm_b32(r1, r0, sel) -> (r0.lo, r1.lo)
%define STQ_PERM_HI             0x07060302      ; v_perm_b32(r1, r0, sel) -> (r0.hi, r1.hi)

%define STQ_TILE_ORDER_PACK     0
%define STQ_TILE_ORDER_PM       1

%define STQ_WIN_W15_MASK        0x00007FFF
%define STQ_WIN_W16_MASK        0x0000FFFF
%define STQ_WIN_W18_MASK        0x0003FFFF

%define STQ_WIN_MODE_W16        0
%define STQ_WIN_MODE_W18        1
%define STQ_WIN_MODE_W16_18     2

%define STQ_PAIR1_N_LO          24
%define STQ_PAIR1_N_HI          64
%define STQ_PAIR1_ROWS          21
%define STQ_PAIR1_GPU_BYTES     (STQ_PAIR1_ROWS * 16)

%define STQ_SPEC1_N_LO          16
%define STQ_SPEC1_N_HI          128
%define STQ_SPEC1_ROWS          57
%define STQ_SPEC1_BYTES         (STQ_SPEC1_ROWS * 8)

%define STQ_STD1_MULT           0x840C1F37
%define STQ_STD1_MASK           0x8FFE8FD0
%define STQ_ALPHA_MULT          0x84CC1707
%define STQ_ALPHA_MASK          0x8FE08FC0

; Canonical PAIR1 rows: {mult, rot, mask0, mask1} for n = 24, 26, ..., 64
%macro STQ_EMIT_PAIR1_TABLE 0
    dd 0x58F41BF3,  3, 0x8ED78C13, 0x8EEE8C03   ; n=24
    dd 0x58F41BF3,  3, 0x8ED78C13, 0x8EEE8C03   ; n=26
    dd 0x7AA2BE15,  3, 0x8ED78C13, 0x8ECE8C03   ; n=28
    dd 0x7B229E11,  3, 0x8ED78C13, 0x8ECE8C03   ; n=30
    dd 0x3B22BE15,  3, 0x8ED78C13, 0x8ECE8C03   ; n=32
    dd 0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE   ; n=34
    dd 0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE   ; n=36
    dd 0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE   ; n=38
    dd 0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE   ; n=40
    dd 0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE   ; n=42
    dd 0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE   ; n=44
    dd 0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE   ; n=46
    dd 0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE   ; n=48
    dd 0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE   ; n=50
    dd 0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE   ; n=52
    dd 0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE   ; n=54
    dd 0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE   ; n=56
    dd 0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89   ; n=58
    dd 0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9   ; n=60
    dd 0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9   ; n=62
    dd 0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9   ; n=64
%endmacro

; GPU-ready PAIR1 rows: {mult, (32 - rot) & 31, mask0, mask1} for n = 24..64
%macro STQ_EMIT_PAIR1_GPU_TABLE 0
    dd 0x58F41BF3, 29, 0x8ED78C13, 0x8EEE8C03   ; n=24 (rot=3)
    dd 0x58F41BF3, 29, 0x8ED78C13, 0x8EEE8C03   ; n=26 (rot=3)
    dd 0x7AA2BE15, 29, 0x8ED78C13, 0x8ECE8C03   ; n=28 (rot=3)
    dd 0x7B229E11, 29, 0x8ED78C13, 0x8ECE8C03   ; n=30 (rot=3)
    dd 0x3B22BE15, 29, 0x8ED78C13, 0x8ECE8C03   ; n=32 (rot=3)
    dd 0x46C63E17, 13, 0x8F9A8E6E, 0x8E258FFE   ; n=34 (rot=19)
    dd 0x46C63E17, 13, 0x8F9A8E6E, 0x8E258FFE   ; n=36 (rot=19)
    dd 0x46C63E17, 13, 0x8E6E8F9A, 0x8E258FFE   ; n=38 (rot=19)
    dd 0x46C63E17, 13, 0x8F9A8E6E, 0x8E258FFE   ; n=40 (rot=19)
    dd 0xF75D60FF, 13, 0x8E6E8F9A, 0x8E258FFE   ; n=42 (rot=19)
    dd 0xF75D60FF, 13, 0x8E6E8F9A, 0x8E258FFE   ; n=44 (rot=19)
    dd 0xF75D60FF, 13, 0x8E6E8F9A, 0x8E258FFE   ; n=46 (rot=19)
    dd 0xF75D60FF, 13, 0x8E6E8F9A, 0x8E258FFE   ; n=48 (rot=19)
    dd 0xF75D60FF, 13, 0x8E6E8F9A, 0x8E258FFE   ; n=50 (rot=19)
    dd 0xF75D60FF, 13, 0x8E6E8F9A, 0x8E258FFE   ; n=52 (rot=19)
    dd 0xF75D60FF, 13, 0x8E6E8F9A, 0x8E258FFE   ; n=54 (rot=19)
    dd 0x82439F67, 13, 0x8E6E8F9A, 0x8E258FAE   ; n=56 (rot=19)
    dd 0xE2C7FC0D, 13, 0x8F408FB0, 0x8F918F89   ; n=58 (rot=19)
    dd 0xE2C7FC0D, 13, 0x8F408FA0, 0x8F118FC9   ; n=60 (rot=19)
    dd 0xE2C7FC0D, 13, 0x8F408FA0, 0x8F118FC9   ; n=62 (rot=19)
    dd 0xE2C7FC0D, 13, 0x8F408FA0, 0x8F118FC9   ; n=64 (rot=19)
%endmacro

; spec1-w15 rows: {mult, mask} for n = 16, 18, ..., 128 (digest 37f72431)
%macro STQ_EMIT_SPEC1_W15_TABLE 0
    dd 0x84D1CF89, 0x8FE08947   ; n=16
    dd 0x84C1CF49, 0x8FE48A47   ; n=18
    dd 0x84D1CFE9, 0x8FE08A47   ; n=20
    dd 0x84D1CFC9, 0x8FF08B67   ; n=22
    dd 0x84C1CF49, 0x8FE08B47   ; n=24
    dd 0x84C1CF99, 0x8FA08B66   ; n=26
    dd 0x862C1D37, 0x8FF28C50   ; n=28
    dd 0x84641FB7, 0x8FA08C40   ; n=30
    dd 0x846C1FA7, 0x8FE08C80   ; n=32
    dd 0x844C1FD7, 0x8FFE8C98   ; n=34
    dd 0x846C1FA7, 0x8FFE8D10   ; n=36
    dd 0x845C1F77, 0x8FFA8E10   ; n=38
    dd 0x843C1FA7, 0x8FFE8E40   ; n=40
    dd 0x843C1FA7, 0x8FFE8E40   ; n=42
    dd 0x842C1FC7, 0x8FFF8F00   ; n=44
    dd 0x843C1FB7, 0x8FFE8F10   ; n=46
    dd 0x84181FB5, 0x8FE08F80   ; n=48
    dd 0x84081F75, 0x8FFA8F72   ; n=50
    dd 0x84081F75, 0x8FD68FD0   ; n=52
    dd 0x84241F27, 0x8FFC8FC0   ; n=54
    dd 0x84081F73, 0x8FE08F80   ; n=56
    dd 0x84081F75, 0x8FBE8FF0   ; n=58
    dd 0x3FED4CEF, 0x8FE08FE0   ; n=60
    dd 0x3FED4CEF, 0x8FC18FF2   ; n=62
    dd 0x3FED4CEF, 0x8FF08FF0   ; n=64
    dd 0x3FED4CEF, 0x8FE28FF0   ; n=66
    dd 0x3FED4CEF, 0x8FE08FE0   ; n=68
    dd 0x80081B7B, 0x8FF08FC8   ; n=70
    dd 0x80081B7B, 0x8FF48FC0   ; n=72
    dd 0x400036CB, 0x8F448FFF   ; n=74
    dd 0x400036CB, 0x8FE48FFF   ; n=76
    dd 0x400036CB, 0x8F448FF9   ; n=78
    dd 0x8000387B, 0x8FE08FF7   ; n=80
    dd 0x8000387B, 0x8FC08FEE   ; n=82
    dd 0x80003779, 0x8FE88FFE   ; n=84
    dd 0x80003779, 0x8FC88FFC   ; n=86
    dd 0x80003779, 0x8FCA8FFC   ; n=88
    dd 0x80003779, 0x8FCC8FFE   ; n=90
    dd 0x80003879, 0x8FFC8FEF   ; n=92
    dd 0x50003851, 0x8FF98FFF   ; n=94
    dd 0xD0003751, 0x8FF98FFF   ; n=96
    dd 0x50003851, 0x8FF98FF6   ; n=98
    dd 0xD0003931, 0x8FF98FFF   ; n=100
    dd 0xD0003931, 0x8FF98FFA   ; n=102
    dd 0xD0003931, 0x8FF48FFA   ; n=104
    dd 0x300031B1, 0x8FFB8FFC   ; n=106
    dd 0x300031B1, 0x8FFA8FFE   ; n=108
    dd 0x300031B1, 0x8FFB8FFC   ; n=110
    dd 0xC00031F1, 0x8FFE8FFA   ; n=112
    dd 0x400031F1, 0x8FFE8FFE   ; n=114
    dd 0x400031F1, 0x8FFE8FFE   ; n=116
    dd 0x40003931, 0x8FFC8FFC   ; n=118
    dd 0x40003931, 0x8FFC8FFC   ; n=120
    dd 0x40003931, 0x8FF88FFE   ; n=122
    dd 0x40003931, 0x8FF88FFC   ; n=124
    dd 0x80003811, 0x8FFC8FFC   ; n=126
    dd 0x80003811, 0x8FFC8FFC   ; n=128
%endmacro

; spec1-w16 rows: {mult, mask} for n = 16, 18, ..., 128 (digest a8acacfc)
%macro STQ_EMIT_SPEC1_W16_TABLE 0
    dd 0x84851707, 0x8FFE8AD0   ; n=16
    dd 0x7B7F1635, 0x8FFE8BD0   ; n=18
    dd 0x79A0E3C5, 0x8FFE8AC0   ; n=20
    dd 0x899D2319, 0x8FFE8BD8   ; n=22
    dd 0x862D1C19, 0x8FEE8C30   ; n=24
    dd 0x862D1D37, 0x8FEE8C30   ; n=26
    dd 0x862D1D37, 0x8FFE8C10   ; n=28
    dd 0x842F1F37, 0x8FFC8D10   ; n=30
    dd 0x840F1F67, 0x8FFC8D10   ; n=32
    dd 0x844F1F77, 0x8FFE8D40   ; n=34
    dd 0x840D1F37, 0x8FFE8E10   ; n=36
    dd 0x84091F33, 0x8FE88E00   ; n=38
    dd 0x844D1F77, 0x8FE08E00   ; n=40
    dd 0x843C1FA7, 0x8FFE8E40   ; n=42
    dd 0x844C1F7F, 0x8FFC8F02   ; n=44
    dd 0x841C1FB9, 0x8FE88F04   ; n=46
    dd 0x842C1FC7, 0x8FFE8FD0   ; n=48
    dd 0x83FC1FA3, 0x8FFE8FD0   ; n=50
    dd 0x83FC1FA3, 0x8FFE8FC1   ; n=52
    dd 0x83FC1FA3, 0x8FFE8FD0   ; n=54
    dd 0x83FC1FA3, 0x8FEE8FC0   ; n=56
    dd 0x84061F77, 0x8FD08F80   ; n=58
    dd 0x84081F6F, 0x8FFE8FC0   ; n=60
    dd 0x84081F25, 0x8FFE8FE0   ; n=62
    dd 0x83F81F6F, 0x8FF48FC0   ; n=64
    dd 0x83F81F6F, 0x8FF68FE0   ; n=66
    dd 0x83F81F6F, 0x8FEE8FE0   ; n=68
    dd 0x7E2BEFF9, 0x8FE18FE6   ; n=70
    dd 0x84081F91, 0x8FFE8FD4   ; n=72
    dd 0x80081E93, 0x8FEA8FF0   ; n=74
    dd 0x84081FB7, 0x8FF28FFD   ; n=76
    dd 0x84069F27, 0x8FE48FD0   ; n=78
    dd 0x80040719, 0x8FF08FF8   ; n=80
    dd 0xD0001BCF, 0x8FFA8FFC   ; n=82
    dd 0xD0001BCF, 0x8FF68FFC   ; n=84
    dd 0xB0001BEF, 0x8FDE8FF6   ; n=86
    dd 0x80001B61, 0x8FFE8FFD   ; n=88
    dd 0x80001B9F, 0x8FFE8FF0   ; n=90
    dd 0x80001BCF, 0x8FDE8FFC   ; n=92
    dd 0x8000189F, 0x8FEE8FE0   ; n=94
    dd 0xC0001B27, 0x8FF88FF4   ; n=96
    dd 0xD0001A91, 0x8FFE8FF0   ; n=98
    dd 0xB0001BEF, 0x8FFE8FE4   ; n=100
    dd 0xD0001871, 0x8FDC8FF8   ; n=102
    dd 0xD0001871, 0x8FFE8FF8   ; n=104
    dd 0xD0001871, 0x8FFC8FFF   ; n=106
    dd 0xD0001871, 0x8FFC8FFF   ; n=108
    dd 0xB00018EF, 0x8FF48FFC   ; n=110
    dd 0x30001867, 0x8FFE8FFE   ; n=112
    dd 0xB00018EF, 0x8FFA8FF8   ; n=114
    dd 0xB00018EF, 0x8FFE8FF8   ; n=116
    dd 0xB00018EF, 0x8FFE8FF9   ; n=118
    dd 0xB00018EF, 0x8FFC8FF8   ; n=120
    dd 0xB00018EF, 0x8FFE8FF8   ; n=122
    dd 0x40001809, 0x8FFE8FFC   ; n=124
    dd 0xB00018BF, 0x8FFE8FFC   ; n=126
    dd 0x80001871, 0x8FFC8FFA   ; n=128
%endmacro

%endif
