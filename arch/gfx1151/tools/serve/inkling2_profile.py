# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""inkling2_profile.py: Model profile (GPT-4o GGUF tokenizer, Inkling-2 chat template,
reasoning/content stream parser) for Inkling-2-Mini, loaded by plasm_openai.py.
Python stdlib only.
"""

import json
import math

EFFORT_MAP = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}

ROLE_TOKEN = {
    "user": "<|message_user|>",
    "assistant": "<|message_model|>",
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
}


def _emit_effort(reasoning_effort, bad_req_cls=ValueError):
    eff = 0.9 if reasoning_effort is None else reasoning_effort
    if isinstance(eff, bool):
        raise bad_req_cls(f"Invalid reasoning_effort: {eff}")
    if isinstance(eff, str):
        key = eff.strip()
        if key not in EFFORT_MAP:
            raise bad_req_cls(f"Unknown reasoning_effort: {eff}")
        num = EFFORT_MAP[key]
    else:
        try:
            num = float(eff)
        except (TypeError, ValueError) as exc:
            raise bad_req_cls(f"Invalid reasoning_effort: {eff}") from exc
    if not math.isfinite(num) or num < 0.0 or num > 0.99:
        raise bad_req_cls("reasoning_effort must be in [0.0, 0.99]")
    num_s = "0" if num == 0.0 else str(num)
    return f"<|message_system|><|content_text|>Thinking effort level: {num_s}<|end_message|>"


def render_inkling2_chat(messages, reasoning_effort=None, bad_req_cls=ValueError):
    """Exact port of Inkling-2-Mini chat_template.jinja for text conversations."""
    if not isinstance(messages, list) or not messages:
        raise bad_req_cls("messages must be a non-empty list")

    out = []
    effort_emitted = False

    for m in messages:
        if not isinstance(m, dict):
            raise bad_req_cls("each message must be an object")
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role not in ROLE_TOKEN:
            raise bad_req_cls(f"Unknown message role: {role!r}")

        if not effort_emitted and role != "system":
            out.append(_emit_effort(reasoning_effort, bad_req_cls=bad_req_cls))
            effort_emitted = True

        rtok = ROLE_TOKEN[role]
        name = m.get("name")
        if role in ("tool", "assistant") and name:
            rtok += str(name)

        reasoning = m.get("reasoning_content")
        if role == "assistant" and reasoning:
            out.append(f"{rtok}<|content_thinking|>{reasoning}<|end_message|>")

        content = m.get("content")
        if isinstance(content, str):
            if content or not (role == "assistant" and (m.get("tool_calls") or reasoning)):
                out.append(f"{rtok}<|content_text|>{content}<|end_message|>")
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    out.append(f"{rtok}<|content_text|>{part}<|end_message|>")
                elif isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype is None or ptype in ("text", "input_text"):
                        txt = part.get("text")
                        out.append(f"{rtok}<|content_text|>{txt if isinstance(txt, str) else ''}<|end_message|>")
                    else:
                        raise bad_req_cls(f"Unsupported content part type: {ptype!r}")
                else:
                    out.append(f"{rtok}<|content_text|>{json.dumps(part)}<|end_message|>")

        if role == "assistant":
            out.append("<|content_model_end_sampling|>")

    if not effort_emitted:
        out.append(_emit_effort(reasoning_effort, bad_req_cls=bad_req_cls))

    return "".join(out)


class Inkling2StreamParser:
    """Splits Inkling-2 token stream into (reasoning_delta, content_delta) chunks."""

    def __init__(self, tok):
        self.tok = tok
        self.id_think = tok.tok2id.get(b"<|content_thinking|>", -1)
        self.id_text = tok.tok2id.get(b"<|content_text|>", -1)
        self.id_end_msg = tok.tok2id.get(b"<|end_message|>", -1)
        self.id_end_samp = tok.tok2id.get(b"<|content_model_end_sampling|>", 200006)
        self.id_msg_model = tok.tok2id.get(b"<|message_model|>", -1)
        self.mode = "text"
        self.utf8_buf = bytearray()

    def _flush_utf8(self):
        if not self.utf8_buf:
            return ""
        n = len(self.utf8_buf)
        for cut in range(n, max(n - 4, 0), -1):
            try:
                s = bytes(self.utf8_buf[:cut]).decode("utf-8")
                del self.utf8_buf[:cut]
                return s
            except UnicodeDecodeError:
                continue
        if n >= 4:
            s = bytes(self.utf8_buf[:-3]).decode("utf-8", errors="replace")
            del self.utf8_buf[:-3]
            return s
        return ""

    def _drain_all(self):
        if not self.utf8_buf:
            return "", ""
        txt = bytes(self.utf8_buf).decode("utf-8", errors="replace")
        self.utf8_buf.clear()
        return (txt, "") if self.mode == "thinking" else ("", txt)

    def feed(self, tid):
        if tid == self.id_think:
            rem = self._drain_all()
            self.mode = "thinking"
            return rem
        if tid == self.id_text:
            rem = self._drain_all()
            self.mode = "text"
            return rem
        if tid in (self.id_end_msg, self.id_end_samp, self.id_msg_model):
            return self._drain_all()

        b = self.tok.piece[tid] if 0 <= tid < len(self.tok.piece) else b""
        if not b:
            return "", ""
        self.utf8_buf.extend(b)
        txt = self._flush_utf8()
        if not txt:
            return "", ""
        return (txt, "") if self.mode == "thinking" else ("", txt)

    def finish(self):
        return self._drain_all()
