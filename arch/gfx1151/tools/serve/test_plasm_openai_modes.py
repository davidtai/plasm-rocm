#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU-only unit tests for plasm_openai.py WMMA INT8 (0/1/2) and KV8 CLI/env precedence."""

import contextlib
import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
GFX1100_SERVE = HERE.parents[2] / "gfx1100" / "tools" / "serve" / "plasm_openai.py"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import plasm_openai as po


def _load_gfx1100_plasm_openai():
    spec = importlib.util.spec_from_file_location("gfx1100_plasm_openai", GFX1100_SERVE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def parse_cli(extra_args, env=None):
    return po.build_arg_parser(env=env).parse_args(["--engine", "/bin/true", "--gguf", "m.gguf", *extra_args])


class TestPlasmOpenAIModePrecedence(unittest.TestCase):
    def test_wmma_i8_defaults_and_env(self):
        a = parse_cli([], env={})
        self.assertIsNone(a.wmma_i8_mode)
        self.assertEqual(po.resolve_wmma_i8_mode(a.wmma_i8_mode, {}), 0)
        self.assertEqual(po.resolve_wmma_i8_mode(a.wmma_i8_mode, {"PLASM_WMMA_I8": "0"}), 0)
        self.assertEqual(po.resolve_wmma_i8_mode(a.wmma_i8_mode, {"PLASM_WMMA_I8": "1"}), 1)
        self.assertEqual(po.resolve_wmma_i8_mode(a.wmma_i8_mode, {"PLASM_WMMA_I8": "2"}), 2)
        self.assertEqual(po.resolve_wmma_i8_mode(a.wmma_i8_mode, {"PLASM_WMMA_I8_DECODE": "1"}), 2)
        # Explicit PLASM_WMMA_I8 overrides legacy PLASM_WMMA_I8_DECODE
        self.assertEqual(
            po.resolve_wmma_i8_mode(a.wmma_i8_mode, {"PLASM_WMMA_I8": "0", "PLASM_WMMA_I8_DECODE": "1"}),
            0,
        )
        self.assertEqual(
            po.resolve_wmma_i8_mode(a.wmma_i8_mode, {"PLASM_WMMA_I8": "1", "PLASM_WMMA_I8_DECODE": "1"}),
            1,
        )
        # Invalid PLASM_WMMA_I8 falls back to PLASM_WMMA_I8_DECODE or 0
        self.assertEqual(
            po.resolve_wmma_i8_mode(a.wmma_i8_mode, {"PLASM_WMMA_I8": "invalid", "PLASM_WMMA_I8_DECODE": "1"}),
            2,
        )
        self.assertEqual(po.resolve_wmma_i8_mode(a.wmma_i8_mode, {"PLASM_WMMA_I8": "invalid"}), 0)

    def test_wmma_i8_cli_overrides_env(self):
        a1 = parse_cli(["--wmma-i8"], env={})
        self.assertEqual(a1.wmma_i8_mode, 1)
        self.assertEqual(
            po.resolve_wmma_i8_mode(a1.wmma_i8_mode, {"PLASM_WMMA_I8": "0", "PLASM_WMMA_I8_DECODE": "1"}),
            1,
        )
        self.assertEqual(po.resolve_wmma_i8_mode(a1.wmma_i8_mode, {"PLASM_WMMA_I8": "2"}), 1)

        a2 = parse_cli(["--wmma-i8-decode"], env={})
        self.assertEqual(a2.wmma_i8_mode, 2)
        self.assertEqual(po.resolve_wmma_i8_mode(a2.wmma_i8_mode, {"PLASM_WMMA_I8": "0"}), 2)
        self.assertEqual(po.resolve_wmma_i8_mode(a2.wmma_i8_mode, {"PLASM_WMMA_I8": "1"}), 2)

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_cli(["--wmma-i8", "--wmma-i8-decode"], env={})

    def test_kv8_cli_and_env_precedence(self):
        a_none = parse_cli([], env={})
        self.assertIsNone(a_none.kv8)
        self.assertFalse(po.resolve_kv8_mode(a_none.kv8, {}))
        self.assertFalse(po.resolve_kv8_mode(a_none.kv8, {"PLASM_KV8": "0"}))
        self.assertTrue(po.resolve_kv8_mode(a_none.kv8, {"PLASM_KV8": "1"}))

        a_cli = parse_cli(["--kv8"], env={})
        self.assertTrue(a_cli.kv8)
        self.assertTrue(po.resolve_kv8_mode(a_cli.kv8, {"PLASM_KV8": "0"}))

    def test_engine_child_env_propagation(self):
        with tempfile.TemporaryDirectory() as td:
            dump_path = Path(td) / "env.json"
            fake_engine = Path(td) / "fake_engine.py"
            fake_engine.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                f"with open({str(dump_path)!r}, 'w') as f:\n"
                "    json.dump({\n"
                "        'PLASM_WMMA_I8': os.environ.get('PLASM_WMMA_I8'),\n"
                "        'PLASM_WMMA_I8_DECODE': os.environ.get('PLASM_WMMA_I8_DECODE'),\n"
                "        'PLASM_KV8': os.environ.get('PLASM_KV8'),\n"
                "    }, f)\n"
                "print('C:0000000000001000', flush=True)\n"
                "print('READY', flush=True)\n"
                "sys.stdin.read()\n"
            )
            fake_engine.chmod(fake_engine.stat().st_mode | stat.S_IXUSR)

            old_env = {k: os.environ.get(k) for k in ("PLASM_WMMA_I8", "PLASM_WMMA_I8_DECODE", "PLASM_KV8")}
            try:
                os.environ["PLASM_WMMA_I8_DECODE"] = "1"
                os.environ["PLASM_WMMA_I8"] = "2"
                os.environ["PLASM_KV8"] = "1"
                for mode, kv8 in ((0, False), (1, False), (2, True)):
                    eng = po.Engine(str(fake_engine), wmma_i8=mode, kv8=kv8)
                    try:
                        got = json.loads(dump_path.read_text())
                        self.assertEqual(got["PLASM_WMMA_I8"], str(mode))
                        self.assertIsNone(got["PLASM_WMMA_I8_DECODE"])
                        self.assertEqual(got["PLASM_KV8"], "1" if kv8 else "0")
                    finally:
                        eng.stop()
                        if eng.p and eng.p.stdout:
                            eng.p.stdout.close()
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_gfx1100_wmma_i8_cli_and_env_precedence(self):
        po1100 = _load_gfx1100_plasm_openai()
        base = ["--engine", "/bin/true", "--gguf", "m.gguf", "--udata", "u.cpp"]
        a0 = po1100.build_arg_parser().parse_args(base)
        self.assertIsNone(a0.wmma_i8_mode)
        self.assertEqual(po1100.resolve_wmma_i8_mode(a0.wmma_i8_mode, {}), 0)
        self.assertEqual(po1100.resolve_wmma_i8_mode(a0.wmma_i8_mode, {"PLASM_WMMA_I8": "1"}), 1)
        self.assertEqual(po1100.resolve_wmma_i8_mode(a0.wmma_i8_mode, {"PLASM_WMMA_I8": "2"}), 2)
        self.assertEqual(po1100.resolve_wmma_i8_mode(a0.wmma_i8_mode, {"PLASM_WMMA_I8_DECODE": "1"}), 2)
        self.assertEqual(
            po1100.resolve_wmma_i8_mode(a0.wmma_i8_mode, {"PLASM_WMMA_I8": "0", "PLASM_WMMA_I8_DECODE": "1"}),
            0,
        )

        a1 = po1100.build_arg_parser().parse_args([*base, "--wmma-i8"])
        self.assertEqual(po1100.resolve_wmma_i8_mode(a1.wmma_i8_mode, {"PLASM_WMMA_I8": "2"}), 1)
        a2 = po1100.build_arg_parser().parse_args([*base, "--wmma-i8-decode"])
        self.assertEqual(po1100.resolve_wmma_i8_mode(a2.wmma_i8_mode, {"PLASM_WMMA_I8": "1"}), 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            po1100.build_arg_parser().parse_args([*base, "--wmma-i8", "--wmma-i8-decode"])


if __name__ == "__main__":
    unittest.main()
