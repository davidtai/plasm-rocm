# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Greedy token parity harness for Inkling-2-Mini against llama.cpp golden outputs."""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile

DEFAULT_GOLDEN = os.path.expanduser("~/plasm-work/models/inkling2-mini/golden_llama.json")
DEFAULT_MODEL = os.path.expanduser("~/plasm-work/models/inkling2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf")
DEFAULT_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "inkling2_kfd")


def run_case(binary, model_path, name, prompt_tokens, expected_tokens, max_new):
    with tempfile.NamedTemporaryFile(prefix=f"ik2_{name}_", suffix=".bin", delete=False) as tf:
        ids_path = tf.name
        tf.write(struct.pack(f"<{len(prompt_tokens)}I", *prompt_tokens))

    try:
        cmd = [binary, "--model", model_path, "--ids-file", ids_path, str(max_new)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        if os.path.exists(ids_path):
            os.unlink(ids_path)

    if proc.returncode != 0:
        print(f"[{name}] FAIL: exit={proc.returncode}")
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        return False

    got_tokens = []
    timings = []
    for line in proc.stdout.splitlines():
        if line.startswith("T:"):
            got_tokens.append(int(line[2:].strip(), 16))
        elif line.startswith(("Prefill time", "Decoded tokens")):
            timings.append(line.strip())

    ref = expected_tokens[:max_new]
    n_cmp = min(len(ref), len(got_tokens))
    mismatches = [i for i in range(n_cmp) if got_tokens[i] != ref[i]]
    ok = (len(got_tokens) == len(ref)) and not mismatches

    status = "PASS" if ok else "FAIL"
    print(f"[{name}] {status}: prompt={len(prompt_tokens)} gen={len(got_tokens)}/{len(ref)}")
    for tline in timings:
        print(f"  {tline}")

    if not ok:
        first = mismatches[0] if mismatches else n_cmp
        lo = max(0, first - 2)
        hi = min(max(len(ref), len(got_tokens)), first + 6)
        print(f"  first mismatch at index {first}:")
        print(f"    expected[{lo}:{hi}]: {ref[lo:hi]}")
        print(f"    got     [{lo}:{hi}]: {got_tokens[lo:hi]}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Verify inkling2_kfd greedy tokens against llama.cpp.")
    ap.add_argument("--golden", default=DEFAULT_GOLDEN, help="path to golden_llama.json")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="path to Inkling-2-Mini GGUF")
    ap.add_argument("--bin", default=DEFAULT_BIN, help="path to inkling2_kfd binary")
    ap.add_argument("--cases", nargs="*", help="subset of golden cases to run (default: all)")
    ap.add_argument("--max-new", type=int, default=32, help="tokens to generate per case")
    args = ap.parse_args()

    with open(args.golden, encoding="utf-8") as f:
        golden = json.load(f)

    case_names = args.cases if args.cases else list(golden.keys())
    all_ok = True
    for name in case_names:
        if name not in golden:
            print(f"unknown case: {name}", file=sys.stderr)
            return 2
        entry = golden[name]
        ok = run_case(
            args.bin,
            args.model,
            name,
            entry["prompt_tokens"],
            entry["gen_tokens"],
            args.max_new,
        )
        all_ok = all_ok and ok

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
