; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; serving/ws_bridge.inc
; Shared Engine Bridge Constants & Helpers for serving/weight_stream.asm.
; Single definition for CLI flags, env vars, and multi-GiB KFD pool setup
; across Qwen4, Inkling-2, and Muse-Glimmer (gfx1201 + gfx1151).
; ============================================================================

%ifndef WS_BRIDGE_INC
%define WS_BRIDGE_INC

%include "weight_stream_consts.inc"

%ifndef O_DIRECT
%define O_DIRECT                    WS_O_DIRECT ; 0x4000 on Linux x86-64
%endif

; WsCliOpts (64 bytes) - parsed from CLI + /proc/self/environ
struc WsCliOpts
    .mode:              resd 1      ; +0x00 WS_MODE_OFF / 1 / 2 / 3
    .vram_gb:           resd 1      ; +0x04 Pool A VRAM budget in GiB (0 = auto/off)
    .ram_gb:            resd 1      ; +0x08 Pool B Host/Unified RAM budget in GiB (0 = auto)
    .use_ssd:           resd 1      ; +0x0C 1 if --stream-ssd / PLASM_STREAM_SSD=1
    .promote_thresh:    resd 1      ; +0x10 LFU admission threshold (default 2)
    .is_unified:        resd 1      ; +0x14 1 on APU (gfx1151), 0 on discrete GPU (gfx1201)
    .bank_path:         resq 1      ; +0x18 optional .experts.bin path (0 = use GGUF directly)
    .vram_bytes:        resq 1      ; +0x20 resolved Pool A bytes
    .ram_bytes:         resq 1      ; +0x28 resolved Pool B bytes
    .use_odirect:       resd 1      ; +0x30 1 if --stream-odirect / PLASM_STREAM_ODIRECT=1
    ._pad0:             resd 1      ; +0x34
    ._pad1:             resq 1      ; +0x38 -> 64 bytes
endstruc

%endif
