# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""inkling2_profile.py: Model profile (GPT-4o GGUF tokenizer, Inkling-2 chat template,
reasoning/content stream parser) for Inkling-2-Mini, loaded by plasm_openai.py.
Python stdlib only.
"""

import json
import math

EFFORT_MAP = {
    "off": 0.0,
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


def _esc(val):
    return str(val).replace("<|", "< |")


def _emit_effort(reasoning_effort, bad_req_cls=ValueError):
    eff = 0.9 if reasoning_effort is None else reasoning_effort
    if isinstance(eff, bool):
        raise bad_req_cls(f"Invalid reasoning_effort: {eff}")
    if isinstance(eff, str):
        key = eff.strip().lower()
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


def resolve_inkling2_effort(body, bad_req_cls=ValueError):
    """Resolve reasoning_effort / enable_thinking / chat_template_kwargs (aligns with #179)."""
    ctk = body.get("chat_template_kwargs")
    if ctk is not None and not isinstance(ctk, dict):
        raise bad_req_cls("chat_template_kwargs must be an object")
    ctk = ctk or {}

    top_eff = body.get("reasoning_effort")
    ctk_eff = ctk.get("reasoning_effort")
    if top_eff is not None and ctk_eff is not None and top_eff != ctk_eff:
        raise bad_req_cls("conflicting reasoning_effort in top-level and chat_template_kwargs")
    eff = top_eff if top_eff is not None else ctk_eff

    top_et = body.get("enable_thinking")
    ctk_et = ctk.get("enable_thinking")
    for val in (top_et, ctk_et):
        if val is not None and not isinstance(val, bool):
            raise bad_req_cls("enable_thinking must be a boolean")
    if top_et is not None and ctk_et is not None and top_et != ctk_et:
        raise bad_req_cls("conflicting enable_thinking in top-level and chat_template_kwargs")
    et = top_et if top_et is not None else ctk_et

    if et is False:
        if eff is not None:
            # Verify eff is valid and zero; reject conflicting non-zero effort
            rendered = _emit_effort(eff, bad_req_cls=bad_req_cls)
            if "Thinking effort level: 0<" not in rendered:
                raise bad_req_cls("enable_thinking=false conflicts with non-zero reasoning_effort")
        return "off"
    if et is True and eff is not None:
        rendered = _emit_effort(eff, bad_req_cls=bad_req_cls)
        if "Thinking effort level: 0<" in rendered:
            raise bad_req_cls("enable_thinking=true conflicts with reasoning_effort=off/none/0")
    return eff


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
            rtok += _esc(name)

        emitted_any = False
        reasoning = m.get("reasoning_content") or m.get("reasoning")
        if role == "assistant" and reasoning:
            out.append(f"{rtok}<|content_thinking|>{_esc(reasoning)}<|end_message|>")
            emitted_any = True

        content = m.get("content")
        if content is None:
            if role != "assistant" or (not m.get("tool_calls") and not reasoning):
                out.append(f"{rtok}<|content_text|><|end_message|>")
                emitted_any = True
        elif isinstance(content, str):
            if content or not (role == "assistant" and (m.get("tool_calls") or reasoning)):
                out.append(f"{rtok}<|content_text|>{_esc(content)}<|end_message|>")
                emitted_any = True
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    out.append(f"{rtok}<|content_text|>{_esc(part)}<|end_message|>")
                    emitted_any = True
                elif isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype is None or ptype in ("text", "input_text", "output_text"):
                        txt = part.get("text")
                        out.append(f"{rtok}<|content_text|>{_esc(txt) if isinstance(txt, str) else ''}<|end_message|>")
                        emitted_any = True
                    else:
                        raise bad_req_cls(f"Unsupported content part type: {ptype!r}")
                else:
                    out.append(f"{rtok}<|content_text|>{_esc(json.dumps(part))}<|end_message|>")
                    emitted_any = True
        else:
            out.append(f"{rtok}<|content_text|>{_esc(json.dumps(content))}<|end_message|>")
            emitted_any = True

        if role == "assistant" and emitted_any:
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
            rem = self._drain_all()
            self.mode = "text"
            return rem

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
