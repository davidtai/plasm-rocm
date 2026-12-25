#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pack routed MoE experts (Qwen4 / Inkling-2) or dense layers (Muse-Glimmer)
from a GGUF file into a 4 KiB-aligned O_DIRECT expert bank (.experts.bin +
.experts.json) for single-read io_uring SSD streaming in plasm.

Note: serving/weight_stream.asm also supports zero-repack multi-segment reads
directly from the GGUF file; packing consolidates 2-4 tensor slices per record
into one contiguous 4 KiB-aligned SSD read for peak NVMe queue-depth throughput.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

ALIGN = 4096
GGUF_MAGIC = b"GGUF"

# (block_elements, block_bytes) for GGML tensor types used by plasm engines
GGML_TYPES: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    8: (32, 34),     # Q8_0
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    20: (256, 136),  # IQ4_NL / IQ4_XS
    23: (256, 136),  # IQ4_XS
    30: (1, 2),      # BF16
    40: (64, 36),    # NVFP4
}


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def read_gguf_tensors(path: Path) -> tuple[int, dict[str, dict]]:
    """Parse GGUF v3 header and return (data_start, {name: info})."""
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver < 2:
            raise ValueError(f"Unsupported GGUF version {ver}")

        def read_str() -> str:
            (ln,) = struct.unpack("<Q", f.read(8))
            return f.read(ln).decode("utf-8", errors="replace")

        def skip_val(vtype: int) -> None:
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in fixed:
                f.seek(fixed[vtype], os.SEEK_CUR)
            elif vtype == 8:
                read_str()
            elif vtype == 9:
                at, alen = struct.unpack("<IQ", f.read(12))
                if at in fixed:
                    f.seek(fixed[at] * alen, os.SEEK_CUR)
                else:
                    for _ in range(alen):
                        skip_val(at)
            else:
                raise ValueError(f"Unknown GGUF value type {vtype}")

        align = 32
        for _ in range(n_kv):
            k = read_str()
            (vt,) = struct.unpack("<I", f.read(4))
            if k == "general.alignment" and vt == 4:
                (align,) = struct.unpack("<I", f.read(4))
            else:
                skip_val(vt)

        tensors: dict[str, dict] = {}
        for _ in range(n_tensors):
            name = read_str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, off = struct.unpack("<IQ", f.read(12))
            if ttype in GGML_TYPES:
                be, bb = GGML_TYPES[ttype]
                nelem = 1
                for d in dims:
                    nelem *= d
                nbytes = (nelem // be) * bb
            else:
                nbytes = 0
            tensors[name] = {"dims": dims, "type": ttype, "offset": off, "nbytes": nbytes}

        data_start = align_up(f.tell(), align)
        return data_start, tensors


def build_records(model: str, data_start: int, tensors: dict[str, dict]) -> list[dict]:
    records: list[dict] = []
    if model == "qwen4":
        for layer in range(40):
            tg = tensors[f"blk.{layer}.ffn_gate_exps.weight"]
            tu = tensors[f"blk.{layer}.ffn_up_exps.weight"]
            td = tensors[f"blk.{layer}.ffn_down_exps.weight"]
            n_exp = tg["dims"][-1]
            g_stride = tg["nbytes"] // n_exp
            u_stride = tu["nbytes"] // n_exp
            d_stride = td["nbytes"] // n_exp
            for e in range(n_exp):
                records.append({
                    "layer": layer,
                    "expert": e,
                    "segs": [
                        (data_start + tg["offset"] + e * g_stride, g_stride),
                        (data_start + tu["offset"] + e * u_stride, u_stride),
                        (data_start + td["offset"] + e * d_stride, d_stride),
                    ],
                })
    elif model == "inkling2":
        for layer in range(24):
            tgu = tensors[f"blk.{layer}.ffn_gate_up_exps.weight"]
            tdn = tensors[f"blk.{layer}.ffn_down_exps.weight"]
            n_exp = tgu["dims"][-1]
            gu_stride = tgu["nbytes"] // n_exp
            dn_stride = tdn["nbytes"] // n_exp
            for e in range(n_exp):
                records.append({
                    "layer": layer,
                    "expert": e,
                    "segs": [
                        (data_start + tgu["offset"] + e * gu_stride, gu_stride),
                        (data_start + tdn["offset"] + e * dn_stride, dn_stride),
                    ],
                })
    elif model == "muse":
        for layer in range(52):
            # Muse GGUF stores attn_q/k/v/gate contiguously as qkvg, and ffn_gate/up as gu
            tq = tensors[f"blk.{layer}.attn_q.weight"]
            tk = tensors[f"blk.{layer}.attn_k.weight"]
            tv = tensors[f"blk.{layer}.attn_v.weight"]
            tg = tensors[f"blk.{layer}.attn_gate.weight"]
            to = tensors[f"blk.{layer}.attn_output.weight"]
            tfg = tensors[f"blk.{layer}.ffn_gate.weight"]
            tfu = tensors[f"blk.{layer}.ffn_up.weight"]
            tfd = tensors[f"blk.{layer}.ffn_down.weight"]
            qkvg_len = tq["nbytes"] + tk["nbytes"] + tv["nbytes"] + tg["nbytes"]
            gu_len = tfg["nbytes"] + tfu["nbytes"]
            segs = [
                (data_start + tq["offset"], qkvg_len),
                (data_start + to["offset"], to["nbytes"]),
                (data_start + tfg["offset"], gu_len),
                (data_start + tfd["offset"], tfd["nbytes"]),
            ]
            records.append({"layer": layer, "expert": 0, "segs": segs})
    else:
        raise ValueError(f"Unknown model family: {model}")
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack 4 KiB-aligned O_DIRECT weight bank for plasm-stream")
    ap.add_argument("--model", required=True, choices=["qwen4", "inkling2", "muse"])
    ap.add_argument("--gguf", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dry-run", action="store_true", help="Inspect layout & manifest without copying bytes")
    args = ap.parse_args()

    data_start, tensors = read_gguf_tensors(args.gguf)
    records = build_records(args.model, data_start, tensors)

    max_rec = 0
    for rec in records:
        pos = 0
        for _, ln in rec["segs"]:
            pos = align_up(pos, 64) + ln
        max_rec = max(max_rec, pos)
    slot_bytes = align_up(max_rec, ALIGN)
    total_bytes = len(records) * slot_bytes

    print(
        f"{args.model}: {len(records)} records, slot_bytes={slot_bytes} "
        f"({slot_bytes / 1048576:.2f} MiB), total_bank={total_bytes / (1024**3):.2f} GiB"
    )

    manifest = {
        "version": 1,
        "model": args.model,
        "source_gguf": str(args.gguf),
        "n_records": len(records),
        "slot_bytes": slot_bytes,
        "align": ALIGN,
        "records": [],
    }

    if args.dry_run:
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    zero_pad = b"\x00" * ALIGN
    with args.gguf.open("rb") as fin, args.out.open("wb") as fout:
        for idx, rec in enumerate(records):
            bank_off = idx * slot_bytes
            rel = 0
            seg_dsts = []
            for foff, ln in rec["segs"]:
                dst_off = align_up(rel, 64)
                if dst_off > rel:
                    fout.write(b"\x00" * (dst_off - rel))
                    rel = dst_off
                fin.seek(foff)
                rem = ln
                while rem > 0:
                    chunk = fin.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF at {foff}")
                    fout.write(chunk)
                    rem -= len(chunk)
                seg_dsts.append([dst_off, ln])
                rel += ln
            pad = slot_bytes - rel
            while pad > 0:
                n = min(pad, ALIGN)
                fout.write(zero_pad[:n])
                pad -= n
            manifest["records"].append({
                "id": idx,
                "layer": rec["layer"],
                "expert": rec["expert"],
                "bank_off": bank_off,
                "segs": seg_dsts,
            })

    manifest_path = args.out.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {args.out} and {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
