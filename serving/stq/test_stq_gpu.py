#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Cross-verify all 5 STQ GPU kernels against stq_oracle.py on real hardware."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import stq_oracle as oracle


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True, help="Path to test_stq_gpu binary")
    ap.add_argument("--kdir", required=True, help="Directory with assembled .bin kernels")
    args = ap.parse_args()

    oracle.self_test()
    rng = np.random.default_rng(20261225)

    with tempfile.TemporaryDirectory(prefix="stq_oracle_") as td:
        d = Path(td)

        # 1. PAIR1 dequant (IT=8, OT=8, n=36, pair_major)
        p1_pack = rng.integers(0, 65536, size=(8, 8, 36), dtype=np.uint16)
        p1_pm = oracle.tile_major(p1_pack, 8, 8, 36)
        p1_pm.tofile(d / "pair1_deq_in.bin")

        # 2. SPEC1 dequant (IT=8, OT=8, n=96, spec1-w15, pair_major)
        s1_pack = rng.integers(0, 65536, size=(8, 8, 96), dtype=np.uint16)
        s1_pm = oracle.tile_major(s1_pack, 8, 8, 96)
        s1_pm.tofile(d / "spec1_deq_in.bin")

        # 3. SPEC1 GEMV (B=2, K=256, N=128, n=96, spec1-w15, pack)
        B_g, K_g, N_g, n_g = 2, 256, 128, 96
        x_g = rng.uniform(-0.5, 0.5, size=(B_g, K_g)).astype(np.float32)
        suh_g = np.where(rng.integers(0, 2, size=K_g) == 0, np.uint16(0x3C00), np.uint16(0xBC00))
        svh_g = oracle.f32_to_f16_bits(rng.uniform(-1.0, 1.0, size=N_g).astype(np.float32))
        tr_g = rng.integers(0, 65536, size=(K_g // 16, N_g // 16, n_g), dtype=np.uint16)
        x_g.tofile(d / "spec1_gemv_x.bin")
        suh_g.tofile(d / "spec1_gemv_suh.bin")
        svh_g.tofile(d / "spec1_gemv_svh.bin")
        tr_g.tofile(d / "spec1_gemv_tr.bin")

        # 4. MoE GU + DN (B=2, topk=2, U=2, K=256, N=128, mixed rates, pair_major)
        B_m, K_m, N_m = 2, 256, 128
        g_ns, u_ns, d_ns = (36, 64), (48, 32), (64, 36)
        x_m = rng.uniform(-0.5, 0.5, size=(B_m, K_m)).astype(np.float32)
        tw_m = np.array([[0.6, 0.4], [0.3, 0.7]], dtype=np.float32)
        x_m.tofile(d / "moe_x.bin")
        tw_m.tofile(d / "moe_tw.bin")

        moe_data = []
        for u in range(2):
            gt = rng.integers(0, 65536, size=(K_m // 16, N_m // 16, g_ns[u]), dtype=np.uint16)
            ut = rng.integers(0, 65536, size=(K_m // 16, N_m // 16, u_ns[u]), dtype=np.uint16)
            dt = rng.integers(0, 65536, size=(N_m // 16, K_m // 16, d_ns[u]), dtype=np.uint16)
            g_suh = np.where(rng.integers(0, 2, size=K_m) == 0, np.uint16(0x3C00), np.uint16(0xBC00))
            g_svh = oracle.f32_to_f16_bits(rng.uniform(-1.0, 1.0, size=N_m).astype(np.float32))
            u_suh = np.where(rng.integers(0, 2, size=K_m) == 0, np.uint16(0x3C00), np.uint16(0xBC00))
            u_svh = oracle.f32_to_f16_bits(rng.uniform(-1.0, 1.0, size=N_m).astype(np.float32))
            d_suh = np.where(rng.integers(0, 2, size=N_m) == 0, np.uint16(0x3C00), np.uint16(0xBC00))
            d_svh = oracle.f32_to_f16_bits(rng.uniform(-1.0, 1.0, size=K_m).astype(np.float32))
            oracle.tile_major(gt, K_m // 16, N_m // 16, g_ns[u]).tofile(d / f"moe_g{u}_tr.bin")
            oracle.tile_major(ut, K_m // 16, N_m // 16, u_ns[u]).tofile(d / f"moe_u{u}_tr.bin")
            oracle.tile_major(dt, N_m // 16, K_m // 16, d_ns[u]).tofile(d / f"moe_d{u}_tr.bin")
            g_suh.tofile(d / f"moe_g{u}_suh.bin")
            g_svh.tofile(d / f"moe_g{u}_svh.bin")
            u_suh.tofile(d / f"moe_u{u}_suh.bin")
            u_svh.tofile(d / f"moe_u{u}_svh.bin")
            d_suh.tofile(d / f"moe_d{u}_suh.bin")
            d_svh.tofile(d / f"moe_d{u}_svh.bin")
            moe_data.append((gt, ut, dt, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh))

        # Execute all 5 GPU kernels
        subprocess.run([args.bin, "--kdir", args.kdir, "--oracle-dir", str(d)], check=True)

        # Verify 1: PAIR1 dequant bit-exact (0-bit mismatch)
        got_p1 = np.fromfile(d / "pair1_deq_out.bin", dtype=np.uint16).reshape(128, 128)
        want_p1 = oracle.reconstruct_inner(p1_pm, 128, 128, 36, "pair1", width_bits=16, tile_order="pair_major")
        assert np.array_equal(got_p1, want_p1), f"PAIR1 oracle mismatch: {(got_p1 != want_p1).sum()} diffs"

        # Verify 2: SPEC1 dequant bit-exact (0-bit mismatch)
        got_s1 = np.fromfile(d / "spec1_deq_out.bin", dtype=np.uint16).reshape(128, 128)
        want_s1 = oracle.reconstruct_inner(s1_pm, 128, 128, 96, "spec1", table="spec1-w15", width_bits=15, tile_order="pair_major")
        assert np.array_equal(got_s1, want_s1), f"SPEC1 oracle mismatch: {(got_s1 != want_s1).sum()} diffs"

        # Verify 3: SPEC1 GEMV (check relative error vs RNE stq_oracle.py; GPU packs x_h via RTZ)
        got_yg = np.fromfile(d / "spec1_gemv_y.bin", dtype=np.float32).reshape(B_g, N_g)
        want_yg = oracle.project_stq(x_g, tr_g, suh_g, svh_g, K_g, N_g, n_g, "spec1", table="spec1-w15", width_bits=15, tile_order="pack")
        err_yg = float(np.max(np.abs(got_yg - want_yg)))
        rel_yg = err_yg / max(float(np.max(np.abs(want_yg))), 1e-6)
        assert rel_yg < 5e-3, f"SPEC1 GEMV oracle rel err too large: abs={err_yg} rel={rel_yg}"

        # Verify 4: MoE GU + DN
        got_gu = np.fromfile(d / "moe_gu_out.bin", dtype=np.float32).reshape(B_m, 2, N_m)
        want_gu = np.zeros_like(got_gu)
        for u in range(2):
            gt, ut, dt, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh = moe_data[u]
            go = oracle.project_stq(x_m, gt, g_suh, g_svh, K_m, N_m, g_ns[u], "pair1", width_bits=16, tile_order="pack")
            uo = oracle.project_stq(x_m, ut, u_suh, u_svh, K_m, N_m, u_ns[u], "pair1", width_bits=16, tile_order="pack")
            want_gu[:, u, :] = oracle.silu(go) * uo
        err_gu = float(np.max(np.abs(got_gu - want_gu)))
        rel_gu = err_gu / max(float(np.max(np.abs(want_gu))), 1e-6)
        assert rel_gu < 5e-3, f"MoE GU oracle rel err too large: abs={err_gu} rel={rel_gu}"

        got_dn = np.fromfile(d / "moe_dn_out.bin", dtype=np.float32).reshape(B_m, K_m)
        want_dn = np.zeros_like(got_dn)
        for u in range(2):
            gt, ut, dt, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh = moe_data[u]
            do = oracle.project_stq(got_gu[:, u, :], dt, d_suh, d_svh, N_m, K_m, d_ns[u], "pair1", width_bits=16, tile_order="pack")
            want_dn += do * tw_m[:, u : u + 1]
        err_dn = float(np.max(np.abs(got_dn - want_dn)))
        rel_dn = err_dn / max(float(np.max(np.abs(want_dn))), 1e-6)
        assert rel_dn < 5e-3, f"MoE DN oracle rel err too large: abs={err_dn} rel={rel_dn}"

        print(
            f"PASS PYTHON_ORACLE_CROSSCHECK: pair1_deq=0-bit-err, spec1_deq=0-bit-err, "
            f"spec1_gemv_rel={rel_yg:.2e} (abs={err_yg:.2e}), "
            f"moe_gu_rel={rel_gu:.2e} (abs={err_gu:.2e}), "
            f"moe_dn_rel={rel_dn:.2e} (abs={err_dn:.2e})"
        )


if __name__ == "__main__":
    main()
