"""Pure-Python WebAssembly SIMD128 compiler for aim.gguf causal transformer decoders.

Compiles a standalone, model-agnostic WebAssembly 2.0 (v128 SIMD) module that executes
any aim.gguf causal transformer plan (Embedding -> N x TransformerBlock -> Head) with
F32, F16, Q4_0, Q8_0, Q4_K, Q5_K, and Q6_K weights, Q15_32 i32x4.dot_i16x8_s integer SIMD
dot products, NeoX RoPE, GQA KV-cache, SwiGLU, and 4-way register-tiled batched prefill.
Zero model dimensions, tensor offsets, or vocabulary sizes are hardcoded in the binary.
"""
from __future__ import annotations

import struct

import numpy as np

I32 = 0x7F
F32 = 0x7D
V128 = 0x7B
VOID = 0x40

# Linear memory control header offsets (bytes 0..255).
HDR_LAYERS = 0
HDR_DIM = 4
HDR_INNER = 8
HDR_HEADS = 12
HDR_KV_HEADS = 16
HDR_HEAD_DIM = 20
HDR_KV_DIM = 24
HDR_VOCAB = 28
HDR_MAX_SEQ = 32
HDR_EPS = 36
HDR_ATTN_SCALE = 40
HDR_EMB_PTR = 44
HDR_EMB_TYPE = 48
HDR_OUT_NORM_PTR = 52
HDR_OUT_NORM_TYPE = 56
HDR_HEAD_PTR = 60
HDR_HEAD_TYPE = 64
HDR_LAYER_TABLE = 68
HDR_FP16_LUT = 72
HDR_ROPE_COS = 76
HDR_ROPE_SIN = 80
HDR_K_CACHE = 84
HDR_V_CACHE = 88
HDR_X_BUF = 92
HDR_XB_BUF = 96
HDR_XB2_BUF = 100
HDR_Q_BUF = 104
HDR_K_BUF = 108
HDR_V_BUF = 112
HDR_ATT_BUF = 116
HDR_HB_BUF = 120
HDR_HB2_BUF = 124
HDR_LOGITS_BUF = 128
HDR_ABORT_FLAG = 132
HDR_TEMP_ROW = 136
HDR_X_SUMS = 140
HDR_TOK_BUF = 144
HDR_MAX_BATCH = 148

# Per-layer table stride: 24 x u32 = 96 bytes per layer.
LAYER_STRIDE = 96

# Canonical GGML quantization types implemented by the Wasm SIMD128 kernel:
# type_id -> (name, elements_per_block, bytes_per_block)
SUPPORTED_GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
}


def uleb(value: int) -> bytes:
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def sleb(value: int) -> bytes:
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        done = (value == 0 and (b & 0x40) == 0) or (value == -1 and (b & 0x40) != 0)
        if done:
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + uleb(len(payload)) + payload


def vec(items: list[bytes]) -> bytes:
    return uleb(len(items)) + b"".join(items)


class FuncBuilder:
    """Structured WebAssembly function body emitter with scalar and v128 SIMD helpers."""

    def __init__(self, params: list[int], results: list[int]):
        self.params = params
        self.results = results
        self.locals: list[int] = []
        self.code = bytearray()

    def local(self, valtype: int = I32) -> int:
        idx = len(self.params) + len(self.locals)
        self.locals.append(valtype)
        return idx

    def raw(self, *opcodes: int) -> None:
        self.code.extend(opcodes)

    def simd(self, subop: int, extra: bytes = b"") -> None:
        self.code.append(0xFD)
        self.code.extend(uleb(subop))
        if extra:
            self.code.extend(extra)

    def simd_mem(self, subop: int, align: int, offset: int = 0) -> None:
        self.code.append(0xFD)
        self.code.extend(uleb(subop))
        self.code.extend(uleb(align))
        self.code.extend(uleb(offset))

    def i32_const(self, v: int) -> None:
        self.code.append(0x41)
        self.code.extend(sleb(v))

    def f32_const(self, v: float) -> None:
        self.code.append(0x43)
        self.code.extend(struct.pack("<f", v))

    def get(self, idx: int) -> None:
        self.code.append(0x20)
        self.code.extend(uleb(idx))

    def set(self, idx: int) -> None:
        self.code.append(0x21)
        self.code.extend(uleb(idx))

    def tee(self, idx: int) -> None:
        self.code.append(0x22)
        self.code.extend(uleb(idx))

    def call(self, func_idx: int) -> None:
        self.code.append(0x10)
        self.code.extend(uleb(func_idx))

    def mem(self, op: int, align: int, offset: int = 0) -> None:
        self.code.append(op)
        self.code.extend(uleb(align))
        self.code.extend(uleb(offset))

    def i32_load(self, offset: int = 0) -> None:
        self.mem(0x28, 2, offset)

    def f32_load(self, offset: int = 0) -> None:
        self.mem(0x2A, 2, offset)

    def i32_load8_s(self, offset: int = 0) -> None:
        self.mem(0x2C, 0, offset)

    def i32_load8_u(self, offset: int = 0) -> None:
        self.mem(0x2D, 0, offset)

    def i32_load16_u(self, offset: int = 0) -> None:
        self.mem(0x2F, 1, offset)

    def i32_store(self, offset: int = 0) -> None:
        self.mem(0x36, 2, offset)

    def f32_store(self, offset: int = 0) -> None:
        self.mem(0x38, 2, offset)

    def hdr_i32(self, hdr_offset: int) -> None:
        self.i32_const(0)
        self.i32_load(hdr_offset)

    def hdr_f32(self, hdr_offset: int) -> None:
        self.i32_const(0)
        self.f32_load(hdr_offset)

    def zero_v(self, loc: int) -> None:
        self.i32_const(0)
        self.simd(0x11)  # i32x4.splat(0) == f32x4.splat(0.0)
        self.set(loc)

    def hsum_f32x4(self, vec_local: int) -> None:
        """Push horizontal sum of the 4 f32 lanes in vec_local onto stack."""
        self.get(vec_local)
        self.simd(0x1F, b"\x00")
        self.get(vec_local)
        self.simd(0x1F, b"\x01")
        self.raw(0x92)
        self.get(vec_local)
        self.simd(0x1F, b"\x02")
        self.get(vec_local)
        self.simd(0x1F, b"\x03")
        self.raw(0x92)
        self.raw(0x92)

    def finish(self) -> bytes:
        compacted: list[tuple[int, int]] = []
        for t in self.locals:
            if compacted and compacted[-1][1] == t:
                compacted[-1] = (compacted[-1][0] + 1, t)
            else:
                compacted.append((1, t))
        loc_bytes = uleb(len(compacted)) + b"".join(uleb(c) + bytes([t]) for c, t in compacted)
        body = loc_bytes + bytes(self.code) + b"\x0B"
        return uleb(len(body)) + body


def _build_expf() -> FuncBuilder:
    """expf(x: f32) -> f32 using Cody-Waite range reduction + degree-6 polynomial."""
    fn = FuncBuilder([F32], [F32])
    x = 0
    clamped = fn.local(F32)
    kf = fn.local(F32)
    ki = fn.local(I32)
    r = fn.local(F32)
    p = fn.local(F32)

    fn.f32_const(88.3)
    fn.f32_const(-87.3)
    fn.get(x)
    fn.raw(0x97, 0x96)
    fn.tee(clamped)

    fn.f32_const(1.4426950408889634)
    fn.raw(0x94, 0x90)
    fn.tee(kf)
    fn.raw(0xA8)
    fn.set(ki)

    fn.get(clamped)
    fn.get(kf); fn.f32_const(0.693145751953125); fn.raw(0x94, 0x93)
    fn.get(kf); fn.f32_const(1.428606765330187e-6); fn.raw(0x94, 0x93)
    fn.set(r)

    fn.f32_const(1.0 / 720.0)
    for coeff in (1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0):
        fn.get(r); fn.raw(0x94); fn.f32_const(coeff); fn.raw(0x92)
    fn.set(p)

    fn.get(ki); fn.i32_const(127); fn.raw(0x6A); fn.i32_const(23); fn.raw(0x74, 0xBE)
    fn.get(p); fn.raw(0x94)
    return fn


def _build_fp16_to_f32() -> FuncBuilder:
    """fp16_to_f32(bits_u16: i32) -> f32 via 65536-entry LUT at HDR_FP16_LUT."""
    fn = FuncBuilder([I32], [F32])
    fn.hdr_i32(HDR_FP16_LUT)
    fn.get(0)
    fn.i32_const(2)
    fn.raw(0x74, 0x6A)
    fn.f32_load(0)
    return fn


def _build_row_bytes() -> FuncBuilder:
    """row_bytes(typ: i32, count: i32) -> i32; traps on unsupported GGML types."""
    fn = FuncBuilder([I32, I32], [I32])
    typ, count = 0, 1
    fn.get(typ); fn.raw(0x45, 0x04, I32)
    fn.get(count); fn.i32_const(2); fn.raw(0x74)
    fn.raw(0x05)
    fn.get(typ); fn.i32_const(1); fn.raw(0x46, 0x04, I32)
    fn.get(count); fn.i32_const(1); fn.raw(0x74)
    fn.raw(0x05)
    fn.get(typ); fn.i32_const(2); fn.raw(0x46, 0x04, I32)
    fn.get(count); fn.i32_const(5); fn.raw(0x76); fn.i32_const(18); fn.raw(0x6C)
    fn.raw(0x05)
    fn.get(typ); fn.i32_const(8); fn.raw(0x46, 0x04, I32)
    fn.get(count); fn.i32_const(5); fn.raw(0x76); fn.i32_const(34); fn.raw(0x6C)
    fn.raw(0x05)
    fn.get(typ); fn.i32_const(12); fn.raw(0x46, 0x04, I32)
    fn.get(count); fn.i32_const(8); fn.raw(0x76); fn.i32_const(144); fn.raw(0x6C)
    fn.raw(0x05)
    fn.get(typ); fn.i32_const(13); fn.raw(0x46, 0x04, I32)
    fn.get(count); fn.i32_const(8); fn.raw(0x76); fn.i32_const(176); fn.raw(0x6C)
    fn.raw(0x05)
    fn.get(typ); fn.i32_const(14); fn.raw(0x46, 0x04, I32)
    fn.get(count); fn.i32_const(8); fn.raw(0x76); fn.i32_const(210); fn.raw(0x6C)
    fn.raw(0x05, 0x00)  # unreachable on any unsupported GGML type
    fn.raw(0x0B, 0x0B, 0x0B, 0x0B, 0x0B, 0x0B, 0x0B)
    return fn


def _build_dequant_row(fn_fp16: int) -> FuncBuilder:
    """dequant_row(src_ptr: i32, typ: i32, count: i32, dst_ptr: i32) with compact v128 SIMD loops."""
    fn = FuncBuilder([I32, I32, I32, I32], [])
    src, typ, count, dst = 0, 1, 2, 3
    i = fn.local()
    b = fn.local()
    n_blocks = fn.local()
    bp = fn.local()
    dp = fn.local()
    c = fn.local()
    j = fn.local()
    l = fn.local()
    sc0 = fn.local()
    mn0 = fn.local()
    sc1 = fn.local()
    mn1 = fn.local()
    q = fn.local()
    a_byte = fn.local()
    b_byte = fn.local()
    c_byte = fn.local()
    d = fn.local(F32)
    dmin = fn.local(F32)
    scale_f = fn.local(F32)
    min_f = fn.local(F32)

    v_raw = fn.local(V128)
    v_lo = fn.local(V128)
    v_hi = fn.local(V128)
    v_tmp = fn.local(V128)
    v_mask15 = fn.local(V128)
    v_mask3 = fn.local(V128)
    v_bias = fn.local(V128)
    v_sc0 = fn.local(V128)
    v_mn0 = fn.local(V128)
    v_sc1 = fn.local(V128)
    v_mn1 = fn.local(V128)

    # Case 0: F32
    fn.get(typ); fn.raw(0x45, 0x04, VOID)
    fn.i32_const(0); fn.set(i)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(i); fn.get(count); fn.raw(0x4E, 0x0D, 1)
    fn.get(dst); fn.get(i); fn.i32_const(2); fn.raw(0x74, 0x6A)
    fn.get(src); fn.get(i); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0)
    fn.f32_store(0)
    fn.get(i); fn.i32_const(1); fn.raw(0x6A); fn.set(i)
    fn.raw(0x0C, 0, 0x0B, 0x0B, 0x0F, 0x0B)

    # Case 1: F16
    fn.get(typ); fn.i32_const(1); fn.raw(0x46, 0x04, VOID)
    fn.i32_const(0); fn.set(i)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(i); fn.get(count); fn.raw(0x4E, 0x0D, 1)
    fn.get(dst); fn.get(i); fn.i32_const(2); fn.raw(0x74, 0x6A)
    fn.get(src); fn.get(i); fn.i32_const(1); fn.raw(0x74, 0x6A); fn.i32_load16_u(0); fn.call(fn_fp16)
    fn.f32_store(0)
    fn.get(i); fn.i32_const(1); fn.raw(0x6A); fn.set(i)
    fn.raw(0x0C, 0, 0x0B, 0x0B, 0x0F, 0x0B)

    # Case 2: Q4_0 (32 elems, 18 B)
    fn.get(typ); fn.i32_const(2); fn.raw(0x46, 0x04, VOID)
    fn.i32_const(15); fn.simd(0x10); fn.set(v_mask15)
    fn.i32_const(8); fn.simd(0x10); fn.set(v_bias)
    fn.get(count); fn.i32_const(5); fn.raw(0x76); fn.set(n_blocks)
    fn.i32_const(0); fn.set(b)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(src); fn.get(b); fn.i32_const(18); fn.raw(0x6C, 0x6A); fn.tee(bp)
    fn.i32_load16_u(0); fn.call(fn_fp16); fn.simd(0x13); fn.set(v_sc0)
    fn.get(dst); fn.get(b); fn.i32_const(7); fn.raw(0x74, 0x6A); fn.set(dp)
    for half_off in (0, 8):
        fn.get(bp); fn.simd_mem(0x02, 0, 2 + half_off); fn.tee(v_raw)
        fn.get(v_mask15); fn.simd(0x4E); fn.get(v_bias); fn.simd(0x91); fn.set(v_lo)
        fn.get(v_raw); fn.i32_const(4); fn.simd(0x8D); fn.get(v_bias); fn.simd(0x91); fn.set(v_hi)
        for ext_op, out_off in ((0xA7, half_off * 4), (0xA8, half_off * 4 + 16)):
            fn.get(dp); fn.get(v_lo); fn.simd(ext_op); fn.simd(0xFA); fn.get(v_sc0); fn.simd(0xE6)
            fn.simd_mem(0x0B, 2, out_off)
        for ext_op, out_off in ((0xA7, 64 + half_off * 4), (0xA8, 64 + half_off * 4 + 16)):
            fn.get(dp); fn.get(v_hi); fn.simd(ext_op); fn.simd(0xFA); fn.get(v_sc0); fn.simd(0xE6)
            fn.simd_mem(0x0B, 2, out_off)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B, 0x0F, 0x0B)

    # Case 8: Q8_0 (32 elems, 34 B)
    fn.get(typ); fn.i32_const(8); fn.raw(0x46, 0x04, VOID)
    fn.get(count); fn.i32_const(5); fn.raw(0x76); fn.set(n_blocks)
    fn.i32_const(0); fn.set(b)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(src); fn.get(b); fn.i32_const(34); fn.raw(0x6C, 0x6A); fn.tee(bp)
    fn.i32_load16_u(0); fn.call(fn_fp16); fn.simd(0x13); fn.set(v_sc0)
    fn.get(dst); fn.get(b); fn.i32_const(7); fn.raw(0x74, 0x6A); fn.set(dp)
    for chunk8 in (0, 8, 16, 24):
        fn.get(bp); fn.simd_mem(0x01, 0, 2 + chunk8); fn.set(v_raw)
        for ext_op, out_off in ((0xA7, chunk8 * 4), (0xA8, chunk8 * 4 + 16)):
            fn.get(dp); fn.get(v_raw); fn.simd(ext_op); fn.simd(0xFA); fn.get(v_sc0); fn.simd(0xE6)
            fn.simd_mem(0x0B, 2, out_off)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B, 0x0F, 0x0B)

    # Case 12: Q4_K (256 elems, 144 B) -> compact c=0..3 SIMD loop (zero register spills)
    fn.get(typ); fn.i32_const(12); fn.raw(0x46, 0x04, VOID)
    fn.i32_const(15); fn.simd(0x10); fn.set(v_mask15)
    fn.get(count); fn.i32_const(8); fn.raw(0x76); fn.set(n_blocks)
    fn.i32_const(0); fn.set(b)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(src); fn.get(b); fn.i32_const(144); fn.raw(0x6C, 0x6A); fn.tee(bp)
    fn.i32_load16_u(0); fn.call(fn_fp16); fn.set(d)
    fn.get(bp); fn.i32_load16_u(2); fn.call(fn_fp16); fn.set(dmin)
    fn.get(dst); fn.get(b); fn.i32_const(10); fn.raw(0x74, 0x6A); fn.set(dp)
    fn.i32_const(0); fn.set(c)
    fn.raw(0x03, VOID)
    fn.get(c); fn.i32_const(1); fn.raw(0x74); fn.set(j)
    for delta, sc_loc, mn_loc in ((0, sc0, mn0), (1, sc1, mn1)):
        fn.get(j); fn.i32_const(delta); fn.raw(0x6A); fn.tee(i)
        fn.i32_const(4); fn.raw(0x48, 0x04, VOID)
        fn.get(bp); fn.get(i); fn.raw(0x6A); fn.i32_load8_u(4); fn.i32_const(63); fn.raw(0x71); fn.set(sc_loc)
        fn.get(bp); fn.get(i); fn.raw(0x6A); fn.i32_load8_u(8); fn.i32_const(63); fn.raw(0x71); fn.set(mn_loc)
        fn.raw(0x05)
        fn.get(bp); fn.get(i); fn.i32_const(4); fn.raw(0x6B, 0x6A); fn.tee(l)
        fn.i32_load8_u(12); fn.tee(c_byte); fn.i32_const(15); fn.raw(0x71)
        fn.get(l); fn.i32_load8_u(4); fn.i32_const(6); fn.raw(0x76); fn.i32_const(4); fn.raw(0x74, 0x72); fn.set(sc_loc)
        fn.get(c_byte); fn.i32_const(4); fn.raw(0x76)
        fn.get(l); fn.i32_load8_u(8); fn.i32_const(6); fn.raw(0x76); fn.i32_const(4); fn.raw(0x74, 0x72); fn.set(mn_loc)
        fn.raw(0x0B)
    fn.get(d); fn.get(sc0); fn.raw(0xB3, 0x94); fn.simd(0x13); fn.set(v_sc0)
    fn.get(dmin); fn.get(mn0); fn.raw(0xB3, 0x94); fn.simd(0x13); fn.set(v_mn0)
    fn.get(d); fn.get(sc1); fn.raw(0xB3, 0x94); fn.simd(0x13); fn.set(v_sc1)
    fn.get(dmin); fn.get(mn1); fn.raw(0xB3, 0x94); fn.simd(0x13); fn.set(v_mn1)
    fn.get(bp); fn.get(c); fn.i32_const(5); fn.raw(0x74, 0x6A); fn.set(i)
    fn.get(dp); fn.get(c); fn.i32_const(8); fn.raw(0x74, 0x6A); fn.set(l)
    for k8 in (0, 8, 16, 24):
        fn.get(i); fn.simd_mem(0x02, 0, 16 + k8); fn.tee(v_raw)
        fn.get(v_mask15); fn.simd(0x4E); fn.set(v_lo)
        fn.get(v_raw); fn.i32_const(4); fn.simd(0x8D); fn.set(v_hi)
        for ext_op, dx in ((0xA9, 0), (0xAA, 16)):
            fn.get(l)
            fn.get(v_lo); fn.simd(ext_op); fn.simd(0xFB); fn.get(v_sc0); fn.simd(0xE6); fn.get(v_mn0); fn.simd(0xE5)
            fn.simd_mem(0x0B, 2, k8 * 4 + dx)
            fn.get(l)
            fn.get(v_hi); fn.simd(ext_op); fn.simd(0xFB); fn.get(v_sc1); fn.simd(0xE6); fn.get(v_mn1); fn.simd(0xE5)
            fn.simd_mem(0x0B, 2, 128 + k8 * 4 + dx)
    fn.get(c); fn.i32_const(1); fn.raw(0x6A); fn.tee(c); fn.i32_const(4); fn.raw(0x48, 0x0D, 0, 0x0B)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B, 0x0F, 0x0B)

    # Case 13: Q5_K (256 elems, 176 B)
    fn.get(typ); fn.i32_const(13); fn.raw(0x46, 0x04, VOID)
    fn.get(count); fn.i32_const(8); fn.raw(0x76); fn.set(n_blocks)
    fn.i32_const(0); fn.set(b)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(src); fn.get(b); fn.i32_const(176); fn.raw(0x6C, 0x6A); fn.tee(bp)
    fn.i32_load16_u(0); fn.call(fn_fp16); fn.set(d)
    fn.get(bp); fn.i32_load16_u(2); fn.call(fn_fp16); fn.set(dmin)
    fn.get(dst); fn.get(b); fn.i32_const(10); fn.raw(0x74, 0x6A); fn.set(dp)
    fn.i32_const(0); fn.set(j)
    fn.raw(0x03, VOID)
    fn.get(j); fn.i32_const(4); fn.raw(0x48, 0x04, VOID)
    fn.get(bp); fn.get(j); fn.raw(0x6A); fn.i32_load8_u(4); fn.i32_const(63); fn.raw(0x71); fn.set(sc0)
    fn.get(bp); fn.get(j); fn.raw(0x6A); fn.i32_load8_u(8); fn.i32_const(63); fn.raw(0x71); fn.set(mn0)
    fn.raw(0x05)
    fn.get(bp); fn.get(j); fn.i32_const(4); fn.raw(0x6B, 0x6A); fn.tee(i)
    fn.i32_load8_u(4); fn.set(a_byte)
    fn.get(i); fn.i32_load8_u(8); fn.set(b_byte)
    fn.get(i); fn.i32_load8_u(12); fn.set(c_byte)
    fn.get(c_byte); fn.i32_const(15); fn.raw(0x71)
    fn.get(a_byte); fn.i32_const(6); fn.raw(0x76); fn.i32_const(4); fn.raw(0x74, 0x72); fn.set(sc0)
    fn.get(c_byte); fn.i32_const(4); fn.raw(0x76)
    fn.get(b_byte); fn.i32_const(6); fn.raw(0x76); fn.i32_const(4); fn.raw(0x74, 0x72); fn.set(mn0)
    fn.raw(0x0B)
    fn.get(d); fn.get(sc0); fn.raw(0xB3, 0x94); fn.set(scale_f)
    fn.get(dmin); fn.get(mn0); fn.raw(0xB3, 0x94); fn.set(min_f)
    fn.i32_const(0); fn.set(l)
    fn.raw(0x03, VOID)
    fn.get(bp); fn.i32_const(48); fn.get(j); fn.i32_const(1); fn.raw(0x76); fn.i32_const(5); fn.raw(0x74, 0x6A)
    fn.get(l); fn.raw(0x6A, 0x6A); fn.i32_load8_u(0); fn.set(q)
    fn.get(j); fn.i32_const(1); fn.raw(0x71, 0x04, I32)
    fn.get(q); fn.i32_const(4); fn.raw(0x76)
    fn.raw(0x05)
    fn.get(q); fn.i32_const(15); fn.raw(0x71)
    fn.raw(0x0B)
    fn.get(bp); fn.get(l); fn.raw(0x6A); fn.i32_load8_u(16); fn.get(j); fn.raw(0x76)
    fn.i32_const(1); fn.raw(0x71); fn.i32_const(4); fn.raw(0x74, 0x72); fn.set(q)
    fn.get(dp); fn.get(j); fn.i32_const(5); fn.raw(0x74); fn.get(l); fn.raw(0x6A); fn.i32_const(2); fn.raw(0x74, 0x6A)
    fn.get(scale_f); fn.get(q); fn.raw(0xB3, 0x94); fn.get(min_f); fn.raw(0x93); fn.f32_store(0)
    fn.get(l); fn.i32_const(1); fn.raw(0x6A); fn.tee(l); fn.i32_const(32); fn.raw(0x48, 0x0D, 0, 0x0B)
    fn.get(j); fn.i32_const(1); fn.raw(0x6A); fn.tee(j); fn.i32_const(8); fn.raw(0x48, 0x0D, 0, 0x0B)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B, 0x0F, 0x0B)

    # Case 14: Q6_K (256 elems, 210 B) -> compact c=0..1 SIMD loop
    fn.get(typ); fn.i32_const(14); fn.raw(0x46, 0x04, VOID)
    fn.i32_const(15); fn.simd(0x10); fn.set(v_mask15)
    fn.i32_const(3); fn.simd(0x10); fn.set(v_mask3)
    fn.i32_const(32); fn.simd(0x10); fn.set(v_bias)
    fn.get(count); fn.i32_const(8); fn.raw(0x76); fn.set(n_blocks)
    fn.i32_const(0); fn.set(b)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(src); fn.get(b); fn.i32_const(210); fn.raw(0x6C, 0x6A); fn.tee(bp)
    fn.i32_load16_u(208); fn.call(fn_fp16); fn.set(d)
    fn.get(dst); fn.get(b); fn.i32_const(10); fn.raw(0x74, 0x6A); fn.set(dp)
    fn.i32_const(0); fn.set(c)
    fn.raw(0x03, VOID)
    fn.get(bp); fn.get(c); fn.i32_const(6); fn.raw(0x74, 0x6A); fn.set(i)
    fn.get(bp); fn.get(c); fn.i32_const(5); fn.raw(0x74, 0x6A); fn.set(j)
    fn.get(bp); fn.get(c); fn.i32_const(3); fn.raw(0x74, 0x6A); fn.set(a_byte)
    fn.get(dp); fn.get(c); fn.i32_const(9); fn.raw(0x74, 0x6A); fn.set(l)
    for sub in (0, 1):
        l_off = 16 * sub
        fn.get(d); fn.get(a_byte); fn.i32_load8_s(192 + 0 + sub); fn.raw(0xB2, 0x94); fn.simd(0x13); fn.set(v_sc0)
        fn.get(d); fn.get(a_byte); fn.i32_load8_s(192 + 2 + sub); fn.raw(0xB2, 0x94); fn.simd(0x13); fn.set(v_mn0)
        fn.get(d); fn.get(a_byte); fn.i32_load8_s(192 + 4 + sub); fn.raw(0xB2, 0x94); fn.simd(0x13); fn.set(v_sc1)
        fn.get(d); fn.get(a_byte); fn.i32_load8_s(192 + 6 + sub); fn.raw(0xB2, 0x94); fn.simd(0x13); fn.set(v_mn1)
        for k8 in (0, 8):
            off = l_off + k8
            fn.get(i); fn.simd_mem(0x02, 0, off); fn.set(v_lo)
            fn.get(i); fn.simd_mem(0x02, 0, 32 + off); fn.set(v_hi)
            fn.get(j); fn.simd_mem(0x02, 0, 128 + off); fn.set(v_raw)
            for q_idx, ql_loc, hi_nib, qh_shift, sc_vec in (
                (0, v_lo, False, 0, v_sc0),
                (1, v_hi, False, 2, v_mn0),
                (2, v_lo, True, 4, v_sc1),
                (3, v_hi, True, 6, v_mn1),
            ):
                fn.get(ql_loc)
                if hi_nib:
                    fn.i32_const(4); fn.simd(0x8D)
                else:
                    fn.get(v_mask15); fn.simd(0x4E)
                fn.get(v_raw)
                if qh_shift:
                    fn.i32_const(qh_shift); fn.simd(0x8D)
                fn.get(v_mask3); fn.simd(0x4E); fn.i32_const(4); fn.simd(0x8B); fn.simd(0x50)
                fn.get(v_bias); fn.simd(0x91); fn.set(v_tmp)
                out_quad = q_idx * 128 + off * 4
                for ext_op, dx in ((0xA7, 0), (0xA8, 16)):
                    fn.get(l)
                    fn.get(v_tmp); fn.simd(ext_op); fn.simd(0xFA); fn.get(sc_vec); fn.simd(0xE6)
                    fn.simd_mem(0x0B, 2, out_quad + dx)
    fn.get(c); fn.i32_const(1); fn.raw(0x6A); fn.tee(c); fn.i32_const(2); fn.raw(0x48, 0x0D, 0, 0x0B)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B, 0x0F, 0x0B)
    fn.raw(0x00)  # unreachable on any unsupported GGML type
    return fn


def _build_quantize_x_q15() -> FuncBuilder:
    """quantize_x_q15(x_ptr, count, xq_i16_ptr, xd_f32_ptr, xsum_f32_ptr) -> Q15_32 (±16384 per 32 floats)."""
    fn = FuncBuilder([I32, I32, I32, I32, I32], [])
    xp, count, qp, dp, sp = range(5)
    s = fn.local()
    n_sub = fn.local()
    xb = fn.local()
    q_sub = fn.local()
    max_abs = fn.local(F32)

    v_sum = fn.local(V128)
    v_max = fn.local(V128)
    v_tmp = fn.local(V128)
    v_inv = fn.local(V128)

    fn.get(count); fn.i32_const(5); fn.raw(0x76); fn.set(n_sub)
    fn.i32_const(0); fn.set(s)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(s); fn.get(n_sub); fn.raw(0x4E, 0x0D, 1)

    fn.get(xp); fn.get(s); fn.i32_const(7); fn.raw(0x74, 0x6A); fn.tee(xb)
    fn.simd_mem(0x00, 2, 0); fn.tee(v_sum)
    fn.simd(0xE0); fn.set(v_max)  # f32x4.abs
    for off in (16, 32, 48, 64, 80, 96, 112):
        fn.get(xb); fn.simd_mem(0x00, 2, off); fn.tee(v_tmp)
        fn.get(v_sum); fn.simd(0xE4); fn.set(v_sum)
        fn.get(v_max); fn.get(v_tmp); fn.simd(0xE0); fn.simd(0xE9); fn.set(v_max)

    fn.get(sp); fn.get(s); fn.i32_const(2); fn.raw(0x74, 0x6A)
    fn.hsum_f32x4(v_sum)
    fn.f32_store(0)

    fn.get(v_max); fn.simd(0x1F, b"\x00")
    fn.get(v_max); fn.simd(0x1F, b"\x01"); fn.raw(0x97)
    fn.get(v_max); fn.simd(0x1F, b"\x02")
    fn.get(v_max); fn.simd(0x1F, b"\x03"); fn.raw(0x97, 0x97); fn.set(max_abs)

    fn.get(qp); fn.get(s); fn.i32_const(6); fn.raw(0x74, 0x6A); fn.set(q_sub)

    fn.get(max_abs); fn.f32_const(0.0); fn.raw(0x5E, 0x04, VOID)
    fn.get(dp); fn.get(s); fn.i32_const(2); fn.raw(0x74, 0x6A)
    fn.get(max_abs); fn.f32_const(1.0 / 16384.0); fn.raw(0x94); fn.f32_store(0)

    fn.f32_const(16384.0); fn.get(max_abs); fn.raw(0x95); fn.simd(0x13); fn.set(v_inv)
    for g in (0, 1, 2, 3):
        fn.get(q_sub)
        fn.get(xb); fn.simd_mem(0x00, 2, g * 32); fn.get(v_inv); fn.simd(0xE6); fn.simd(0x6A); fn.simd(0xF8)
        fn.get(xb); fn.simd_mem(0x00, 2, g * 32 + 16); fn.get(v_inv); fn.simd(0xE6); fn.simd(0x6A); fn.simd(0xF8)
        fn.simd(0x85)  # i16x8.narrow_i32x4_s
        fn.simd_mem(0x0B, 2, g * 16)
    fn.raw(0x05)
    fn.get(dp); fn.get(s); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_const(0.0); fn.f32_store(0)
    fn.zero_v(v_tmp)
    for g in (0, 1, 2, 3):
        fn.get(q_sub); fn.get(v_tmp); fn.simd_mem(0x0B, 2, g * 16)
    fn.raw(0x0B)

    fn.get(s); fn.i32_const(1); fn.raw(0x6A); fn.set(s)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    return fn


def _build_dot_row_q15(fn_fp16: int, fn_dequant: int) -> FuncBuilder:
    """dot_row_q15(x_ptr, w_ptr, typ, count, xq_i16_ptr, xd_f32_ptr, xsum_f32_ptr) -> f32 using i32x4.dot_i16x8_s."""
    fn = FuncBuilder([I32, I32, I32, I32, I32, I32, I32], [F32])
    xp, wp, typ, count, xqp, xdp, xsp = range(7)
    b = fn.local()
    n_blocks = fn.local()
    bp = fn.local()
    qb = fn.local()
    db = fn.local()
    sb = fn.local()
    c = fn.local()
    j0 = fn.local()
    sc0 = fn.local()
    mn0 = fn.local()
    sc1 = fn.local()
    mn1 = fn.local()
    t0 = fn.local()
    t1 = fn.local()
    t2 = fn.local()
    min_total = fn.local(F32)
    d = fn.local(F32)
    dmin = fn.local(F32)

    v_total = fn.local(V128)
    v_iacc0 = fn.local(V128)
    v_iacc1 = fn.local(V128)
    v_iacc2 = fn.local(V128)
    v_iacc3 = fn.local(V128)
    v_raw = fn.local(V128)
    v_lo = fn.local(V128)
    v_hi = fn.local(V128)
    v_mask15 = fn.local(V128)
    v_mask3 = fn.local(V128)
    v_bias = fn.local(V128)

    # Fast Path 1: F32 (typ == 0)
    fn.get(typ); fn.raw(0x45, 0x04, VOID)
    fn.zero_v(v_total)
    fn.i32_const(0); fn.set(b)
    fn.get(count); fn.i32_const(2); fn.raw(0x76); fn.set(n_blocks)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(b); fn.i32_const(4); fn.raw(0x74); fn.set(t0)
    fn.get(v_total)
    fn.get(xp); fn.get(t0); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.get(wp); fn.get(t0); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.simd(0xE6); fn.simd(0xE4); fn.set(v_total)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    fn.hsum_f32x4(v_total); fn.raw(0x0F, 0x0B)

    # Fast Path 2: Q4_0 (typ == 2, 32 weights / 18 B) -> 4 x i32x4.dot_i16x8_s per 32 weights!
    fn.get(typ); fn.i32_const(2); fn.raw(0x46, 0x04, VOID)
    fn.zero_v(v_total)
    fn.i32_const(15); fn.simd(0x10); fn.set(v_mask15)
    fn.i32_const(8); fn.simd(0x10); fn.set(v_bias)
    fn.get(count); fn.i32_const(5); fn.raw(0x76); fn.set(n_blocks)
    fn.i32_const(0); fn.set(b)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(wp); fn.get(b); fn.i32_const(18); fn.raw(0x6C, 0x6A); fn.tee(bp)
    fn.i32_load16_u(0); fn.call(fn_fp16)
    fn.get(xdp); fn.get(b); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0); fn.raw(0x94); fn.set(d)
    fn.get(xqp); fn.get(b); fn.i32_const(6); fn.raw(0x74, 0x6A); fn.set(qb)
    fn.zero_v(v_iacc0)
    for half_off in (0, 8):
        fn.get(bp); fn.simd_mem(0x02, 0, 2 + half_off); fn.tee(v_raw)
        fn.get(v_mask15); fn.simd(0x4E); fn.get(v_bias); fn.simd(0x91)
        fn.get(qb); fn.simd_mem(0x00, 2, half_off * 2)
        fn.simd(0xBA); fn.get(v_iacc0); fn.simd(0xAE)
        fn.get(v_raw); fn.i32_const(4); fn.simd(0x8D); fn.get(v_bias); fn.simd(0x91)
        fn.get(qb); fn.simd_mem(0x00, 2, 32 + half_off * 2)
        fn.simd(0xBA); fn.simd(0xAE); fn.set(v_iacc0)
    fn.get(v_total); fn.get(v_iacc0); fn.simd(0xFA); fn.get(d); fn.simd(0x13); fn.simd(0xE6); fn.simd(0xE4); fn.set(v_total)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    fn.hsum_f32x4(v_total); fn.raw(0x0F, 0x0B)

    # Fast Path 3: Q8_0 (typ == 8, 32 weights / 34 B) -> 4 x i32x4.dot_i16x8_s per 32 weights!
    fn.get(typ); fn.i32_const(8); fn.raw(0x46, 0x04, VOID)
    fn.zero_v(v_total)
    fn.get(count); fn.i32_const(5); fn.raw(0x76); fn.set(n_blocks)
    fn.i32_const(0); fn.set(b)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(wp); fn.get(b); fn.i32_const(34); fn.raw(0x6C, 0x6A); fn.tee(bp)
    fn.i32_load16_u(0); fn.call(fn_fp16)
    fn.get(xdp); fn.get(b); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0); fn.raw(0x94); fn.set(d)
    fn.get(xqp); fn.get(b); fn.i32_const(6); fn.raw(0x74, 0x6A); fn.set(qb)
    fn.zero_v(v_iacc0)
    for chunk8 in (0, 8, 16, 24):
        fn.get(bp); fn.simd_mem(0x01, 0, 2 + chunk8)
        fn.get(qb); fn.simd_mem(0x00, 2, chunk8 * 2)
        fn.simd(0xBA); fn.get(v_iacc0); fn.simd(0xAE); fn.set(v_iacc0)
    fn.get(v_total); fn.get(v_iacc0); fn.simd(0xFA); fn.get(d); fn.simd(0x13); fn.simd(0xE6); fn.simd(0xE4); fn.set(v_total)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    fn.hsum_f32x4(v_total); fn.raw(0x0F, 0x0B)

    # Fast Path 4: Q4_K (typ == 12, 256 weights / 144 B) -> 32 x i32x4.dot_i16x8_s per 256 weights!
    fn.get(typ); fn.i32_const(12); fn.raw(0x46, 0x04, VOID)
    fn.zero_v(v_total)
    fn.f32_const(0.0); fn.set(min_total)
    fn.i32_const(15); fn.simd(0x10); fn.set(v_mask15)
    fn.get(count); fn.i32_const(8); fn.raw(0x76); fn.set(n_blocks)
    fn.i32_const(0); fn.set(b)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(wp); fn.get(b); fn.i32_const(144); fn.raw(0x6C, 0x6A); fn.tee(bp)
    fn.i32_load16_u(0); fn.call(fn_fp16); fn.set(d)
    fn.get(bp); fn.i32_load16_u(2); fn.call(fn_fp16); fn.set(dmin)
    fn.get(xqp); fn.get(b); fn.i32_const(9); fn.raw(0x74, 0x6A); fn.set(qb)
    fn.get(xdp); fn.get(b); fn.i32_const(5); fn.raw(0x74, 0x6A); fn.set(db)
    fn.get(xsp); fn.get(b); fn.i32_const(5); fn.raw(0x74, 0x6A); fn.set(sb)

    fn.i32_const(0); fn.set(c)
    fn.raw(0x03, VOID)
    fn.get(c); fn.i32_const(1); fn.raw(0x74); fn.set(j0)
    for delta, sc_loc, mn_loc in ((0, sc0, mn0), (1, sc1, mn1)):
        fn.get(j0); fn.i32_const(delta); fn.raw(0x6A); fn.tee(t0)
        fn.i32_const(4); fn.raw(0x48, 0x04, VOID)
        fn.get(bp); fn.get(t0); fn.raw(0x6A); fn.i32_load8_u(4); fn.i32_const(63); fn.raw(0x71); fn.set(sc_loc)
        fn.get(bp); fn.get(t0); fn.raw(0x6A); fn.i32_load8_u(8); fn.i32_const(63); fn.raw(0x71); fn.set(mn_loc)
        fn.raw(0x05)
        fn.get(bp); fn.get(t0); fn.i32_const(4); fn.raw(0x6B, 0x6A); fn.tee(t1)
        fn.i32_load8_u(12); fn.tee(t2); fn.i32_const(15); fn.raw(0x71)
        fn.get(t1); fn.i32_load8_u(4); fn.i32_const(6); fn.raw(0x76); fn.i32_const(4); fn.raw(0x74, 0x72); fn.set(sc_loc)
        fn.get(t2); fn.i32_const(4); fn.raw(0x76)
        fn.get(t1); fn.i32_load8_u(8); fn.i32_const(6); fn.raw(0x76); fn.i32_const(4); fn.raw(0x74, 0x72); fn.set(mn_loc)
        fn.raw(0x0B)

    fn.zero_v(v_iacc0); fn.zero_v(v_iacc1)
    fn.get(bp); fn.get(c); fn.i32_const(5); fn.raw(0x74, 0x6A); fn.set(t0)
    fn.get(qb); fn.get(c); fn.i32_const(7); fn.raw(0x74, 0x6A); fn.set(t1)
    for k8 in (0, 8, 16, 24):
        fn.get(t0); fn.simd_mem(0x02, 0, 16 + k8); fn.tee(v_raw)
        fn.get(v_mask15); fn.simd(0x4E)
        fn.get(t1); fn.simd_mem(0x00, 2, k8 * 2)
        fn.simd(0xBA); fn.get(v_iacc0); fn.simd(0xAE); fn.set(v_iacc0)

        fn.get(v_raw); fn.i32_const(4); fn.simd(0x8D)
        fn.get(t1); fn.simd_mem(0x00, 2, 64 + k8 * 2)
        fn.simd(0xBA); fn.get(v_iacc1); fn.simd(0xAE); fn.set(v_iacc1)

    fn.get(db); fn.get(j0); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.set(t2)
    fn.get(v_total)
    fn.get(v_iacc0); fn.simd(0xFA)
    fn.get(d); fn.get(sc0); fn.raw(0xB3, 0x94); fn.get(t2); fn.f32_load(0); fn.raw(0x94); fn.simd(0x13)
    fn.simd(0xE6); fn.simd(0xE4)
    fn.get(v_iacc1); fn.simd(0xFA)
    fn.get(d); fn.get(sc1); fn.raw(0xB3, 0x94); fn.get(t2); fn.f32_load(4); fn.raw(0x94); fn.simd(0x13)
    fn.simd(0xE6); fn.simd(0xE4); fn.set(v_total)

    fn.get(sb); fn.get(j0); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.set(t2)
    fn.get(min_total)
    fn.get(dmin)
    fn.get(mn0); fn.raw(0xB3); fn.get(t2); fn.f32_load(0); fn.raw(0x94)
    fn.get(mn1); fn.raw(0xB3); fn.get(t2); fn.f32_load(4); fn.raw(0x94, 0x92)
    fn.raw(0x94, 0x92); fn.set(min_total)

    fn.get(c); fn.i32_const(1); fn.raw(0x6A); fn.tee(c); fn.i32_const(4); fn.raw(0x48, 0x0D, 0, 0x0B)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    fn.hsum_f32x4(v_total); fn.get(min_total); fn.raw(0x93, 0x0F, 0x0B)

    # Fast Path 5: Q6_K (typ == 14, 256 weights / 210 B) -> 32 x i32x4.dot_i16x8_s per 256 weights!
    fn.get(typ); fn.i32_const(14); fn.raw(0x46, 0x04, VOID)
    fn.zero_v(v_total)
    fn.i32_const(15); fn.simd(0x10); fn.set(v_mask15)
    fn.i32_const(3); fn.simd(0x10); fn.set(v_mask3)
    fn.i32_const(32); fn.simd(0x10); fn.set(v_bias)
    fn.get(count); fn.i32_const(8); fn.raw(0x76); fn.set(n_blocks)
    fn.i32_const(0); fn.set(b)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(wp); fn.get(b); fn.i32_const(210); fn.raw(0x6C, 0x6A); fn.tee(bp)
    fn.i32_load16_u(208); fn.call(fn_fp16); fn.set(d)
    fn.get(xqp); fn.get(b); fn.i32_const(9); fn.raw(0x74, 0x6A); fn.set(qb)
    fn.get(xdp); fn.get(b); fn.i32_const(5); fn.raw(0x74, 0x6A); fn.set(db)

    fn.i32_const(0); fn.set(c)
    fn.raw(0x03, VOID)
    fn.get(bp); fn.get(c); fn.i32_const(6); fn.raw(0x74, 0x6A); fn.set(t0)  # ql_base
    fn.get(bp); fn.get(c); fn.i32_const(5); fn.raw(0x74, 0x6A); fn.set(t1)  # qh_base - 128
    fn.get(bp); fn.get(c); fn.i32_const(3); fn.raw(0x74, 0x6A); fn.set(t2)  # sc_base - 192
    fn.get(qb); fn.get(c); fn.i32_const(8); fn.raw(0x74, 0x6A); fn.set(j0)  # xq_half (256 B)
    fn.get(db); fn.get(c); fn.i32_const(4); fn.raw(0x74, 0x6A); fn.set(sb)  # xd_half (16 B = 4 floats)

    for sub in (0, 1):
        l_off = 16 * sub
        fn.zero_v(v_iacc0); fn.zero_v(v_iacc1); fn.zero_v(v_iacc2); fn.zero_v(v_iacc3)
        for k8 in (0, 8):
            off = l_off + k8
            fn.get(t0); fn.simd_mem(0x02, 0, off); fn.set(v_lo)
            fn.get(t0); fn.simd_mem(0x02, 0, 32 + off); fn.set(v_hi)
            fn.get(t1); fn.simd_mem(0x02, 0, 128 + off); fn.set(v_raw)
            for q_idx, ql_loc, hi_nib, qh_shift, acc_loc in (
                (0, v_lo, False, 0, v_iacc0),
                (1, v_hi, False, 2, v_iacc1),
                (2, v_lo, True, 4, v_iacc2),
                (3, v_hi, True, 6, v_iacc3),
            ):
                fn.get(ql_loc)
                if hi_nib:
                    fn.i32_const(4); fn.simd(0x8D)
                else:
                    fn.get(v_mask15); fn.simd(0x4E)
                fn.get(v_raw)
                if qh_shift:
                    fn.i32_const(qh_shift); fn.simd(0x8D)
                fn.get(v_mask3); fn.simd(0x4E); fn.i32_const(4); fn.simd(0x8B); fn.simd(0x50)
                fn.get(v_bias); fn.simd(0x91)
                fn.get(j0); fn.simd_mem(0x00, 2, q_idx * 64 + off * 2)
                fn.simd(0xBA); fn.get(acc_loc); fn.simd(0xAE); fn.set(acc_loc)

        fn.get(v_total)
        for q_idx, acc_loc in ((0, v_iacc0), (1, v_iacc1), (2, v_iacc2), (3, v_iacc3)):
            fn.get(acc_loc); fn.simd(0xFA)
            fn.get(d); fn.get(sb); fn.f32_load(q_idx * 4); fn.raw(0x94)
            fn.get(t2); fn.i32_load8_s(192 + 2 * q_idx + sub); fn.raw(0xB2, 0x94); fn.simd(0x13)
            fn.simd(0xE6); fn.simd(0xE4)
        fn.set(v_total)

    fn.get(c); fn.i32_const(1); fn.raw(0x6A); fn.tee(c); fn.i32_const(2); fn.raw(0x48, 0x0D, 0, 0x0B)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    fn.hsum_f32x4(v_total); fn.raw(0x0F, 0x0B)

    # Fallback for Q5_K (13) and F16 (1): dequantize into HDR_TEMP_ROW then f32x4 dot
    fn.hdr_i32(HDR_TEMP_ROW); fn.set(t2)
    fn.get(wp); fn.get(typ); fn.get(count); fn.get(t2); fn.call(fn_dequant)
    fn.zero_v(v_total)
    fn.i32_const(0); fn.set(b)
    fn.get(count); fn.i32_const(2); fn.raw(0x76); fn.set(n_blocks)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(b); fn.get(n_blocks); fn.raw(0x4E, 0x0D, 1)
    fn.get(b); fn.i32_const(4); fn.raw(0x74); fn.set(t0)
    fn.get(v_total)
    fn.get(xp); fn.get(t0); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.get(t2); fn.get(t0); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.simd(0xE6); fn.simd(0xE4); fn.set(v_total)
    fn.get(b); fn.i32_const(1); fn.raw(0x6A); fn.set(b)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    fn.hsum_f32x4(v_total)
    return fn


def _build_dot_row_export(fn_q15: int, fn_dot_q15: int) -> FuncBuilder:
    """Exported dot_row(x_ptr, w_ptr, typ, count) -> f32."""
    fn = FuncBuilder([I32, I32, I32, I32], [F32])
    xp, wp, typ, count = 0, 1, 2, 3
    xqp = fn.local()
    xdp = fn.local()
    xsp = fn.local()

    fn.hdr_i32(HDR_TEMP_ROW); fn.tee(xqp)
    fn.get(count); fn.i32_const(1); fn.raw(0x74, 0x6A); fn.tee(xdp)
    fn.get(count); fn.i32_const(5); fn.raw(0x76); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.set(xsp)

    fn.get(typ); fn.i32_const(2); fn.raw(0x46)
    fn.get(typ); fn.i32_const(8); fn.raw(0x46, 0x72)
    fn.get(typ); fn.i32_const(12); fn.raw(0x46, 0x72)
    fn.get(typ); fn.i32_const(14); fn.raw(0x46, 0x72, 0x04, VOID)
    fn.get(xp); fn.get(count); fn.get(xqp); fn.get(xdp); fn.get(xsp); fn.call(fn_q15)
    fn.raw(0x0B)

    fn.get(xp); fn.get(wp); fn.get(typ); fn.get(count); fn.get(xqp); fn.get(xdp); fn.get(xsp)
    fn.call(fn_dot_q15)
    return fn


def _build_matmul(fn_fp16: int, fn_row_bytes: int, fn_q15: int, fn_dot_q15: int) -> FuncBuilder:
    """Single-token matmul(out_ptr, x_ptr, w_ptr, w_type, in_dim, out_dim, bias_ptr, bias_type)."""
    fn = FuncBuilder([I32, I32, I32, I32, I32, I32, I32, I32], [])
    out_p, x_p, w_p, w_t, in_d, out_d, bias_p, bias_t = range(8)
    stride = fn.local()
    r = fn.local()
    xqp = fn.local()
    xdp = fn.local()
    xsp = fn.local()
    val = fn.local(F32)

    fn.hdr_i32(HDR_TEMP_ROW); fn.tee(xqp)
    fn.get(in_d); fn.i32_const(1); fn.raw(0x74, 0x6A); fn.tee(xdp)
    fn.get(in_d); fn.i32_const(5); fn.raw(0x76); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.set(xsp)

    # Quantize x ONCE to Q15_32 (±16384 i16) across all out_dim rows!
    fn.get(w_t); fn.i32_const(2); fn.raw(0x46)
    fn.get(w_t); fn.i32_const(8); fn.raw(0x46, 0x72)
    fn.get(w_t); fn.i32_const(12); fn.raw(0x46, 0x72)
    fn.get(w_t); fn.i32_const(14); fn.raw(0x46, 0x72, 0x04, VOID)
    fn.get(x_p); fn.get(in_d); fn.get(xqp); fn.get(xdp); fn.get(xsp); fn.call(fn_q15)
    fn.raw(0x0B)

    fn.get(w_t); fn.get(in_d); fn.call(fn_row_bytes); fn.set(stride)
    fn.i32_const(0); fn.set(r)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(r); fn.get(out_d); fn.raw(0x4E, 0x0D, 1)
    fn.get(r); fn.i32_const(511); fn.raw(0x71, 0x45, 0x04, VOID)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x0D, 2, 0x0B)

    fn.get(x_p)
    fn.get(w_p); fn.get(r); fn.get(stride); fn.raw(0x6C, 0x6A)
    fn.get(w_t); fn.get(in_d); fn.get(xqp); fn.get(xdp); fn.get(xsp)
    fn.call(fn_dot_q15); fn.set(val)

    fn.get(bias_p); fn.raw(0x04, VOID)
    fn.get(val)
    fn.get(bias_t); fn.raw(0x45, 0x04, F32)
    fn.get(bias_p); fn.get(r); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0)
    fn.raw(0x05)
    fn.get(bias_t); fn.i32_const(1); fn.raw(0x46, 0x04, F32)
    fn.get(bias_p); fn.get(r); fn.i32_const(1); fn.raw(0x74, 0x6A); fn.i32_load16_u(0); fn.call(fn_fp16)
    fn.raw(0x05, 0x00, 0x0B)
    fn.raw(0x0B, 0x92); fn.set(val)
    fn.raw(0x0B)

    fn.get(out_p); fn.get(r); fn.i32_const(2); fn.raw(0x74, 0x6A)
    fn.get(val); fn.f32_store(0)

    fn.get(r); fn.i32_const(1); fn.raw(0x6A); fn.set(r)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    return fn


def _build_matmul_batch(fn_fp16: int, fn_row_bytes: int, fn_dequant: int, fn_matmul: int) -> FuncBuilder:
    """4-token register-tiled batched matmul with 4x unrolled inner f32x4 FMA loop."""
    fn = FuncBuilder([I32, I32, I32, I32, I32, I32, I32, I32, I32], [])
    out_b, x_b, n_tok, w_p, w_t, in_d, out_d, bias_p, bias_t = range(9)

    stride = fn.local()
    in_bytes = fn.local()
    in_bytes64 = fn.local()
    out_bytes = fn.local()
    temp_row = fn.local()
    w_eff = fn.local()
    w_k = fn.local()
    r = fn.local()
    m = fn.local()
    k = fn.local()
    x0 = fn.local()
    x1 = fn.local()
    x2 = fn.local()
    x3 = fn.local()
    r_off = fn.local()
    bias_val = fn.local(F32)

    v_w = fn.local(V128)
    v_acc0 = fn.local(V128)
    v_acc1 = fn.local(V128)
    v_acc2 = fn.local(V128)
    v_acc3 = fn.local(V128)

    fn.get(n_tok); fn.i32_const(1); fn.raw(0x46, 0x04, VOID)
    fn.get(out_b); fn.get(x_b); fn.get(w_p); fn.get(w_t); fn.get(in_d); fn.get(out_d); fn.get(bias_p); fn.get(bias_t)
    fn.call(fn_matmul)
    fn.raw(0x0F, 0x0B)

    fn.get(w_t); fn.get(in_d); fn.call(fn_row_bytes); fn.set(stride)
    fn.get(in_d); fn.i32_const(2); fn.raw(0x74); fn.tee(in_bytes)
    fn.i32_const(-64); fn.raw(0x71); fn.set(in_bytes64)
    fn.get(out_d); fn.i32_const(2); fn.raw(0x74); fn.set(out_bytes)
    fn.hdr_i32(HDR_TEMP_ROW); fn.set(temp_row)

    fn.i32_const(0); fn.set(r)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(r); fn.get(out_d); fn.raw(0x4E, 0x0D, 1)

    fn.get(r); fn.i32_const(127); fn.raw(0x71, 0x45, 0x04, VOID)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x0D, 2, 0x0B)

    fn.f32_const(0.0); fn.set(bias_val)
    fn.get(bias_p); fn.raw(0x04, VOID)
    fn.get(bias_t); fn.raw(0x45, 0x04, F32)
    fn.get(bias_p); fn.get(r); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0)
    fn.raw(0x05)
    fn.get(bias_t); fn.i32_const(1); fn.raw(0x46, 0x04, F32)
    fn.get(bias_p); fn.get(r); fn.i32_const(1); fn.raw(0x74, 0x6A); fn.i32_load16_u(0); fn.call(fn_fp16)
    fn.raw(0x05, 0x00, 0x0B)
    fn.raw(0x0B); fn.set(bias_val)
    fn.raw(0x0B)

    fn.get(w_p); fn.get(r); fn.get(stride); fn.raw(0x6C, 0x6A); fn.set(w_eff)
    fn.get(w_t); fn.raw(0x04, VOID)
    fn.get(w_eff); fn.get(w_t); fn.get(in_d); fn.get(temp_row); fn.call(fn_dequant)
    fn.get(temp_row); fn.set(w_eff)
    fn.raw(0x0B)

    fn.get(r); fn.i32_const(2); fn.raw(0x74); fn.set(r_off)
    fn.i32_const(0); fn.set(m)

    # 4-token tiled loop with 4x unrolled k (64 bytes = 16 floats per step)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(m); fn.i32_const(4); fn.raw(0x6A); fn.get(n_tok); fn.raw(0x4A, 0x0D, 1)
    fn.get(x_b); fn.get(m); fn.get(in_bytes); fn.raw(0x6C, 0x6A); fn.tee(x0)
    fn.get(in_bytes); fn.raw(0x6A); fn.tee(x1)
    fn.get(in_bytes); fn.raw(0x6A); fn.tee(x2)
    fn.get(in_bytes); fn.raw(0x6A); fn.set(x3)

    fn.zero_v(v_acc0); fn.zero_v(v_acc1); fn.zero_v(v_acc2); fn.zero_v(v_acc3)
    fn.i32_const(0); fn.set(k)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(k); fn.get(in_bytes64); fn.raw(0x4E, 0x0D, 1)
    fn.get(w_eff); fn.get(k); fn.raw(0x6A); fn.set(w_k)
    for dk in (0, 16, 32, 48):
        fn.get(w_k); fn.simd_mem(0x00, 2, dk); fn.set(v_w)
        for acc_loc, x_loc in ((v_acc0, x0), (v_acc1, x1), (v_acc2, x2), (v_acc3, x3)):
            fn.get(acc_loc)
            fn.get(v_w)
            fn.get(x_loc); fn.get(k); fn.raw(0x6A); fn.simd_mem(0x00, 2, dk)
            fn.simd(0xE6); fn.simd(0xE4); fn.set(acc_loc)
    fn.get(k); fn.i32_const(64); fn.raw(0x6A); fn.set(k)
    fn.raw(0x0C, 0, 0x0B, 0x0B)

    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(k); fn.get(in_bytes); fn.raw(0x4E, 0x0D, 1)
    fn.get(w_eff); fn.get(k); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0); fn.set(v_w)
    for acc_loc, x_loc in ((v_acc0, x0), (v_acc1, x1), (v_acc2, x2), (v_acc3, x3)):
        fn.get(acc_loc)
        fn.get(v_w)
        fn.get(x_loc); fn.get(k); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
        fn.simd(0xE6); fn.simd(0xE4); fn.set(acc_loc)
    fn.get(k); fn.i32_const(16); fn.raw(0x6A); fn.set(k)
    fn.raw(0x0C, 0, 0x0B, 0x0B)

    for dm, acc_loc in ((0, v_acc0), (1, v_acc1), (2, v_acc2), (3, v_acc3)):
        fn.get(out_b); fn.get(m); fn.i32_const(dm); fn.raw(0x6A); fn.get(out_bytes); fn.raw(0x6C, 0x6A)
        fn.get(r_off); fn.raw(0x6A)
        fn.get(bias_val); fn.hsum_f32x4(acc_loc); fn.raw(0x92)
        fn.f32_store(0)

    fn.get(m); fn.i32_const(4); fn.raw(0x6A); fn.set(m)
    fn.raw(0x0C, 0, 0x0B, 0x0B)

    # Tail tokens: while m < n_tok
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(m); fn.get(n_tok); fn.raw(0x4E, 0x0D, 1)
    fn.get(x_b); fn.get(m); fn.get(in_bytes); fn.raw(0x6C, 0x6A); fn.set(x0)
    fn.zero_v(v_acc0)
    fn.i32_const(0); fn.set(k)
    fn.raw(0x03, VOID)
    fn.get(v_acc0)
    fn.get(w_eff); fn.get(k); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.get(x0); fn.get(k); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.simd(0xE6); fn.simd(0xE4); fn.set(v_acc0)
    fn.get(k); fn.i32_const(16); fn.raw(0x6A); fn.tee(k); fn.get(in_bytes); fn.raw(0x48, 0x0D, 0, 0x0B)

    fn.get(out_b); fn.get(m); fn.get(out_bytes); fn.raw(0x6C, 0x6A); fn.get(r_off); fn.raw(0x6A)
    fn.get(bias_val); fn.hsum_f32x4(v_acc0); fn.raw(0x92)
    fn.f32_store(0)

    fn.get(m); fn.i32_const(1); fn.raw(0x6A); fn.set(m)
    fn.raw(0x0C, 0, 0x0B, 0x0B)

    fn.get(r); fn.i32_const(1); fn.raw(0x6A); fn.set(r)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    return fn


def _build_rms_norm(fn_dequant: int) -> FuncBuilder:
    """rms_norm(out_ptr, x_ptr, w_ptr, w_type, dim, eps_f32) with f32x4 SIMD."""
    fn = FuncBuilder([I32, I32, I32, I32, I32, F32], [])
    out_p, x_p, w_p, w_t, dim, eps = range(6)
    i = fn.local()
    n4 = fn.local()
    off = fn.local()
    wp_eff = fn.local()
    scale = fn.local(F32)
    v_acc = fn.local(V128)
    v_x = fn.local(V128)
    v_s = fn.local(V128)

    fn.zero_v(v_acc)
    fn.get(dim); fn.i32_const(2); fn.raw(0x76); fn.set(n4)
    fn.i32_const(0); fn.set(i)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(i); fn.get(n4); fn.raw(0x4E, 0x0D, 1)
    fn.get(v_acc)
    fn.get(x_p); fn.get(i); fn.i32_const(4); fn.raw(0x74, 0x6A); fn.simd_mem(0x00, 2, 0); fn.tee(v_x)
    fn.get(v_x); fn.simd(0xE6); fn.simd(0xE4); fn.set(v_acc)
    fn.get(i); fn.i32_const(1); fn.raw(0x6A); fn.set(i)
    fn.raw(0x0C, 0, 0x0B, 0x0B)

    fn.f32_const(1.0)
    fn.hsum_f32x4(v_acc); fn.get(dim); fn.raw(0xB3, 0x95); fn.get(eps); fn.raw(0x92, 0x91, 0x95)
    fn.tee(scale); fn.simd(0x13); fn.set(v_s)

    fn.get(w_t); fn.raw(0x45, 0x04, I32)
    fn.get(w_p)
    fn.raw(0x05)
    fn.hdr_i32(HDR_TEMP_ROW); fn.tee(wp_eff)
    fn.get(w_p); fn.get(w_t); fn.get(dim); fn.get(wp_eff); fn.call(fn_dequant)
    fn.raw(0x0B); fn.set(wp_eff)

    fn.i32_const(0); fn.set(i)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(i); fn.get(n4); fn.raw(0x4E, 0x0D, 1)
    fn.get(i); fn.i32_const(4); fn.raw(0x74); fn.set(off)
    fn.get(out_p); fn.get(off); fn.raw(0x6A)
    fn.get(x_p); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.get(v_s); fn.simd(0xE6)
    fn.get(wp_eff); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.simd(0xE6); fn.simd_mem(0x0B, 2, 0)
    fn.get(i); fn.i32_const(1); fn.raw(0x6A); fn.set(i)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    return fn


def _build_rope_neox() -> FuncBuilder:
    """rope_neox(vec_ptr, n_heads, head_dim, pos)."""
    fn = FuncBuilder([I32, I32, I32, I32], [])
    vec_p, n_heads, head_dim, pos = range(4)
    half = fn.local()
    cos_row = fn.local()
    sin_row = fn.local()
    h = fn.local()
    k = fn.local()
    base = fn.local()
    p0 = fn.local()
    p1 = fn.local()
    x0 = fn.local(F32)
    x1 = fn.local(F32)
    c = fn.local(F32)
    s = fn.local(F32)

    fn.get(head_dim); fn.i32_const(1); fn.raw(0x76); fn.set(half)
    fn.hdr_i32(HDR_ROPE_COS); fn.get(pos); fn.get(half); fn.raw(0x6C); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.set(cos_row)
    fn.hdr_i32(HDR_ROPE_SIN); fn.get(pos); fn.get(half); fn.raw(0x6C); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.set(sin_row)

    fn.i32_const(0); fn.set(h)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(h); fn.get(n_heads); fn.raw(0x4E, 0x0D, 1)
    fn.get(vec_p); fn.get(h); fn.get(head_dim); fn.raw(0x6C); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.set(base)
    fn.i32_const(0); fn.set(k)
    fn.raw(0x03, VOID)
    fn.get(base); fn.get(k); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.tee(p0); fn.f32_load(0); fn.set(x0)
    fn.get(p0); fn.get(half); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.tee(p1); fn.f32_load(0); fn.set(x1)
    fn.get(cos_row); fn.get(k); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0); fn.set(c)
    fn.get(sin_row); fn.get(k); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0); fn.set(s)

    fn.get(p0)
    fn.get(x0); fn.get(c); fn.raw(0x94); fn.get(x1); fn.get(s); fn.raw(0x94, 0x93)
    fn.f32_store(0)

    fn.get(p1)
    fn.get(x0); fn.get(s); fn.raw(0x94); fn.get(x1); fn.get(c); fn.raw(0x94, 0x92)
    fn.f32_store(0)

    fn.get(k); fn.i32_const(1); fn.raw(0x6A); fn.tee(k); fn.get(half); fn.raw(0x48, 0x0D, 0, 0x0B)
    fn.get(h); fn.i32_const(1); fn.raw(0x6A); fn.set(h)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    return fn


def _build_vec_add() -> FuncBuilder:
    """vec_add(dst_ptr, src_ptr, count) -> dst[0..count-1] += src[0..count-1] using f32x4 SIMD."""
    fn = FuncBuilder([I32, I32, I32], [])
    dst, src, count = 0, 1, 2
    off = fn.local()
    bytes_end = fn.local()

    fn.get(count); fn.i32_const(2); fn.raw(0x74); fn.set(bytes_end)
    fn.i32_const(0); fn.set(off)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(off); fn.get(bytes_end); fn.raw(0x4E, 0x0D, 1)
    fn.get(dst); fn.get(off); fn.raw(0x6A)
    fn.get(dst); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.get(src); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.simd(0xE4)
    fn.simd_mem(0x0B, 2, 0)
    fn.get(off); fn.i32_const(16); fn.raw(0x6A); fn.set(off)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    return fn


def _build_silu_mul(fn_expf: int) -> FuncBuilder:
    """silu_mul(hb_ptr, hb2_ptr, count) -> hb[i] = (hb[i] / (1 + expf(-hb[i]))) * hb2[i]."""
    fn = FuncBuilder([I32, I32, I32], [])
    hb, hb2, count = 0, 1, 2
    i = fn.local()
    p = fn.local()
    val = fn.local(F32)

    fn.i32_const(0); fn.set(i)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(i); fn.get(count); fn.raw(0x4E, 0x0D, 1)
    fn.get(hb); fn.get(i); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.tee(p)
    fn.get(p); fn.f32_load(0); fn.tee(val)
    fn.f32_const(1.0); fn.f32_const(0.0); fn.get(val); fn.raw(0x93); fn.call(fn_expf); fn.raw(0x92, 0x95)
    fn.get(hb2); fn.get(i); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0); fn.raw(0x94)
    fn.f32_store(0)
    fn.get(i); fn.i32_const(1); fn.raw(0x6A); fn.set(i)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    return fn


def _build_attend_step(fn_expf: int, fn_rope: int) -> FuncBuilder:
    """attend_step(layer, pos, q_ptr, k_ptr, v_ptr, out_ptr) with f32x4 SIMD attention dot & V-sum."""
    fn = FuncBuilder([I32, I32, I32, I32, I32, I32], [])
    layer, pos, q_p, k_p, v_p, out_p = range(6)

    heads = fn.local()
    kv_heads = fn.local()
    head_dim = fn.local()
    kv_dim = fn.local()
    max_seq = fn.local()
    kv_mul = fn.local()
    att_buf = fn.local()
    k_layer_base = fn.local()
    v_layer_base = fn.local()
    kv_off = fn.local()
    head_bytes = fn.local()
    kv_bytes = fn.local()
    off = fn.local()
    h = fn.local()
    t = fn.local()
    q_head = fn.local()
    out_head = fn.local()
    ptr = fn.local()

    attn_scale = fn.local(F32)
    score = fn.local(F32)
    max_score = fn.local(F32)
    sum_exp = fn.local(F32)
    w_att = fn.local(F32)
    v_acc = fn.local(V128)
    v_w = fn.local(V128)

    fn.hdr_i32(HDR_HEADS); fn.set(heads)
    fn.hdr_i32(HDR_KV_HEADS); fn.set(kv_heads)
    fn.hdr_i32(HDR_HEAD_DIM); fn.tee(head_dim); fn.i32_const(2); fn.raw(0x74); fn.set(head_bytes)
    fn.hdr_i32(HDR_KV_DIM); fn.tee(kv_dim); fn.i32_const(2); fn.raw(0x74); fn.set(kv_bytes)
    fn.hdr_i32(HDR_MAX_SEQ); fn.set(max_seq)
    fn.hdr_i32(HDR_ATT_BUF); fn.set(att_buf)
    fn.hdr_f32(HDR_ATTN_SCALE); fn.set(attn_scale)
    fn.get(heads); fn.get(kv_heads); fn.raw(0x6D); fn.set(kv_mul)

    fn.get(q_p); fn.get(heads); fn.get(head_dim); fn.get(pos); fn.call(fn_rope)
    fn.get(k_p); fn.get(kv_heads); fn.get(head_dim); fn.get(pos); fn.call(fn_rope)

    fn.get(layer); fn.get(max_seq); fn.raw(0x6C); fn.get(kv_bytes); fn.raw(0x6C); fn.tee(kv_off)
    fn.hdr_i32(HDR_K_CACHE); fn.raw(0x6A); fn.set(k_layer_base)
    fn.get(kv_off); fn.hdr_i32(HDR_V_CACHE); fn.raw(0x6A); fn.set(v_layer_base)
    fn.get(pos); fn.get(kv_bytes); fn.raw(0x6C); fn.set(kv_off)

    fn.i32_const(0); fn.set(off)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(off); fn.get(kv_bytes); fn.raw(0x4E, 0x0D, 1)
    fn.get(k_layer_base); fn.get(kv_off); fn.raw(0x6A); fn.get(off); fn.raw(0x6A)
    fn.get(k_p); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0); fn.simd_mem(0x0B, 2, 0)
    fn.get(v_layer_base); fn.get(kv_off); fn.raw(0x6A); fn.get(off); fn.raw(0x6A)
    fn.get(v_p); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0); fn.simd_mem(0x0B, 2, 0)
    fn.get(off); fn.i32_const(16); fn.raw(0x6A); fn.set(off)
    fn.raw(0x0C, 0, 0x0B, 0x0B)

    fn.i32_const(0); fn.set(h)
    fn.raw(0x03, VOID)
    fn.get(q_p); fn.get(h); fn.get(head_bytes); fn.raw(0x6C, 0x6A); fn.set(q_head)
    fn.get(out_p); fn.get(h); fn.get(head_bytes); fn.raw(0x6C, 0x6A); fn.set(out_head)
    fn.get(h); fn.get(kv_mul); fn.raw(0x6D); fn.get(head_bytes); fn.raw(0x6C); fn.set(kv_off)

    fn.f32_const(-1.0e30); fn.set(max_score)
    fn.i32_const(0); fn.set(t)
    fn.raw(0x03, VOID)
    fn.get(k_layer_base); fn.get(t); fn.get(kv_bytes); fn.raw(0x6C, 0x6A); fn.get(kv_off); fn.raw(0x6A); fn.set(ptr)
    fn.zero_v(v_acc)
    fn.i32_const(0); fn.set(off)
    fn.raw(0x03, VOID)
    fn.get(v_acc)
    fn.get(q_head); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.get(ptr); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.simd(0xE6); fn.simd(0xE4); fn.set(v_acc)
    fn.get(off); fn.i32_const(16); fn.raw(0x6A); fn.tee(off); fn.get(head_bytes); fn.raw(0x48, 0x0D, 0, 0x0B)

    fn.hsum_f32x4(v_acc); fn.get(attn_scale); fn.raw(0x94); fn.tee(score)
    fn.get(max_score); fn.raw(0x97); fn.set(max_score)
    fn.get(att_buf); fn.get(t); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.get(score); fn.f32_store(0)
    fn.get(t); fn.i32_const(1); fn.raw(0x6A); fn.tee(t); fn.get(pos); fn.raw(0x4C, 0x0D, 0, 0x0B)

    fn.f32_const(0.0); fn.set(sum_exp)
    fn.i32_const(0); fn.set(t)
    fn.raw(0x03, VOID)
    fn.get(att_buf); fn.get(t); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.tee(ptr)
    fn.get(ptr); fn.f32_load(0); fn.get(max_score); fn.raw(0x93); fn.call(fn_expf); fn.tee(w_att)
    fn.f32_store(0)
    fn.get(sum_exp); fn.get(w_att); fn.raw(0x92); fn.set(sum_exp)
    fn.get(t); fn.i32_const(1); fn.raw(0x6A); fn.tee(t); fn.get(pos); fn.raw(0x4C, 0x0D, 0, 0x0B)

    fn.zero_v(v_acc)
    fn.i32_const(0); fn.set(off)
    fn.raw(0x03, VOID)
    fn.get(out_head); fn.get(off); fn.raw(0x6A); fn.get(v_acc); fn.simd_mem(0x0B, 2, 0)
    fn.get(off); fn.i32_const(16); fn.raw(0x6A); fn.tee(off); fn.get(head_bytes); fn.raw(0x48, 0x0D, 0, 0x0B)

    fn.i32_const(0); fn.set(t)
    fn.raw(0x03, VOID)
    fn.get(att_buf); fn.get(t); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0)
    fn.get(sum_exp); fn.raw(0x95); fn.simd(0x13); fn.set(v_w)
    fn.get(v_layer_base); fn.get(t); fn.get(kv_bytes); fn.raw(0x6C, 0x6A); fn.get(kv_off); fn.raw(0x6A); fn.set(ptr)
    fn.i32_const(0); fn.set(off)
    fn.raw(0x03, VOID)
    fn.get(out_head); fn.get(off); fn.raw(0x6A)
    fn.get(out_head); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0)
    fn.get(ptr); fn.get(off); fn.raw(0x6A); fn.simd_mem(0x00, 2, 0); fn.get(v_w); fn.simd(0xE6); fn.simd(0xE4)
    fn.simd_mem(0x0B, 2, 0)
    fn.get(off); fn.i32_const(16); fn.raw(0x6A); fn.tee(off); fn.get(head_bytes); fn.raw(0x48, 0x0D, 0, 0x0B)
    fn.get(t); fn.i32_const(1); fn.raw(0x6A); fn.tee(t); fn.get(pos); fn.raw(0x4C, 0x0D, 0, 0x0B)

    fn.get(h); fn.i32_const(1); fn.raw(0x6A); fn.tee(h); fn.get(heads); fn.raw(0x48, 0x0D, 0, 0x0B)
    return fn


def _build_head_and_argmax(fn_rms_norm: int, fn_matmul: int) -> FuncBuilder:
    """head_and_argmax(last_x_ptr: i32) -> i32."""
    fn = FuncBuilder([I32], [I32])
    last_x = 0
    dim = fn.local()
    vocab = fn.local()
    xb_buf = fn.local()
    logits_buf = fn.local()
    i = fn.local()
    best_id = fn.local()
    eps = fn.local(F32)
    score = fn.local(F32)
    best_val = fn.local(F32)

    fn.hdr_i32(HDR_DIM); fn.set(dim)
    fn.hdr_i32(HDR_VOCAB); fn.set(vocab)
    fn.hdr_i32(HDR_XB_BUF); fn.set(xb_buf)
    fn.hdr_i32(HDR_LOGITS_BUF); fn.set(logits_buf)
    fn.hdr_f32(HDR_EPS); fn.set(eps)

    fn.get(xb_buf); fn.get(last_x)
    fn.hdr_i32(HDR_OUT_NORM_PTR); fn.hdr_i32(HDR_OUT_NORM_TYPE); fn.get(dim); fn.get(eps)
    fn.call(fn_rms_norm)

    fn.get(logits_buf); fn.get(xb_buf)
    fn.hdr_i32(HDR_HEAD_PTR); fn.hdr_i32(HDR_HEAD_TYPE)
    fn.get(dim); fn.get(vocab); fn.i32_const(0); fn.i32_const(0)
    fn.call(fn_matmul)

    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x04, VOID); fn.i32_const(-1); fn.raw(0x0F, 0x0B)

    fn.i32_const(0); fn.set(best_id)
    fn.get(logits_buf); fn.f32_load(0); fn.set(best_val)
    fn.i32_const(1); fn.set(i)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(i); fn.get(vocab); fn.raw(0x4E, 0x0D, 1)
    fn.get(logits_buf); fn.get(i); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.f32_load(0); fn.tee(score)
    fn.get(best_val); fn.raw(0x5E, 0x04, VOID)
    fn.get(score); fn.set(best_val)
    fn.get(i); fn.set(best_id)
    fn.raw(0x0B)
    fn.get(i); fn.i32_const(1); fn.raw(0x6A); fn.set(i)
    fn.raw(0x0C, 0, 0x0B, 0x0B)
    fn.get(best_id)
    return fn


def _build_forward(
    fn_row_bytes: int,
    fn_dequant: int,
    fn_matmul: int,
    fn_rms_norm: int,
    fn_vec_add: int,
    fn_silu_mul: int,
    fn_attend: int,
    fn_head: int,
) -> FuncBuilder:
    """Exported single-token forward(token_id: i32, pos: i32, compute_logits: i32) -> i32."""
    fn = FuncBuilder([I32, I32, I32], [I32])
    token_id, pos, compute_logits = 0, 1, 2

    layers = fn.local()
    dim = fn.local()
    inner = fn.local()
    kv_dim = fn.local()
    x_buf = fn.local()
    xb_buf = fn.local()
    xb2_buf = fn.local()
    q_buf = fn.local()
    k_buf = fn.local()
    v_buf = fn.local()
    hb_buf = fn.local()
    hb2_buf = fn.local()
    layer = fn.local()
    lt = fn.local()
    eps = fn.local(F32)

    for hdr, loc in (
        (HDR_LAYERS, layers),
        (HDR_DIM, dim),
        (HDR_INNER, inner),
        (HDR_KV_DIM, kv_dim),
        (HDR_X_BUF, x_buf),
        (HDR_XB_BUF, xb_buf),
        (HDR_XB2_BUF, xb2_buf),
        (HDR_Q_BUF, q_buf),
        (HDR_K_BUF, k_buf),
        (HDR_V_BUF, v_buf),
        (HDR_HB_BUF, hb_buf),
        (HDR_HB2_BUF, hb2_buf),
    ):
        fn.hdr_i32(hdr); fn.set(loc)
    fn.hdr_f32(HDR_EPS); fn.set(eps)

    # Bounds & SIMD alignment check:
    # pos >=u max_seq || token_id >=u vocab || max_seq <= 0 || vocab <= 0
    # || dim < 4 || (dim & 3) != 0 || inner < 4 || (inner & 3) != 0
    # || head_dim < 4 || (head_dim & 3) != 0 -> return -2
    fn.get(pos); fn.hdr_i32(HDR_MAX_SEQ); fn.raw(0x4F)
    fn.get(token_id); fn.hdr_i32(HDR_VOCAB); fn.raw(0x4F, 0x72)
    fn.hdr_i32(HDR_MAX_SEQ); fn.i32_const(1); fn.raw(0x48, 0x72)
    fn.hdr_i32(HDR_VOCAB); fn.i32_const(1); fn.raw(0x48, 0x72)
    fn.get(dim); fn.i32_const(4); fn.raw(0x48, 0x72)
    fn.get(dim); fn.i32_const(3); fn.raw(0x71); fn.i32_const(0); fn.raw(0x47, 0x72)
    fn.get(inner); fn.i32_const(4); fn.raw(0x48, 0x72)
    fn.get(inner); fn.i32_const(3); fn.raw(0x71); fn.i32_const(0); fn.raw(0x47, 0x72)
    fn.hdr_i32(HDR_HEAD_DIM); fn.i32_const(4); fn.raw(0x48, 0x72)
    fn.hdr_i32(HDR_HEAD_DIM); fn.i32_const(3); fn.raw(0x71); fn.i32_const(0); fn.raw(0x47, 0x72)
    fn.raw(0x04, VOID); fn.i32_const(-2); fn.raw(0x0F, 0x0B)

    fn.hdr_i32(HDR_EMB_PTR)
    fn.get(token_id)
    fn.hdr_i32(HDR_EMB_TYPE); fn.get(dim); fn.call(fn_row_bytes)
    fn.raw(0x6C, 0x6A)
    fn.hdr_i32(HDR_EMB_TYPE); fn.get(dim); fn.get(x_buf)
    fn.call(fn_dequant)

    fn.i32_const(0); fn.set(layer)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(layer); fn.get(layers); fn.raw(0x4E, 0x0D, 1)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x04, VOID); fn.i32_const(-1); fn.raw(0x0F, 0x0B)

    fn.hdr_i32(HDR_LAYER_TABLE); fn.get(layer); fn.i32_const(LAYER_STRIDE); fn.raw(0x6C, 0x6A); fn.set(lt)

    fn.get(xb_buf); fn.get(x_buf); fn.get(lt); fn.i32_load(0); fn.get(lt); fn.i32_load(4); fn.get(dim); fn.get(eps)
    fn.call(fn_rms_norm)

    fn.get(q_buf); fn.get(xb_buf); fn.get(lt); fn.i32_load(8); fn.get(lt); fn.i32_load(12)
    fn.get(dim); fn.get(dim); fn.get(lt); fn.i32_load(16); fn.get(lt); fn.i32_load(20)
    fn.call(fn_matmul)

    fn.get(k_buf); fn.get(xb_buf); fn.get(lt); fn.i32_load(24); fn.get(lt); fn.i32_load(28)
    fn.get(dim); fn.get(kv_dim); fn.get(lt); fn.i32_load(32); fn.get(lt); fn.i32_load(36)
    fn.call(fn_matmul)

    fn.get(v_buf); fn.get(xb_buf); fn.get(lt); fn.i32_load(40); fn.get(lt); fn.i32_load(44)
    fn.get(dim); fn.get(kv_dim); fn.get(lt); fn.i32_load(48); fn.get(lt); fn.i32_load(52)
    fn.call(fn_matmul)

    fn.get(layer); fn.get(pos); fn.get(q_buf); fn.get(k_buf); fn.get(v_buf); fn.get(xb_buf)
    fn.call(fn_attend)

    fn.get(xb2_buf); fn.get(xb_buf); fn.get(lt); fn.i32_load(56); fn.get(lt); fn.i32_load(60)
    fn.get(dim); fn.get(dim); fn.i32_const(0); fn.i32_const(0)
    fn.call(fn_matmul)
    fn.get(x_buf); fn.get(xb2_buf); fn.get(dim); fn.call(fn_vec_add)

    fn.get(xb_buf); fn.get(x_buf); fn.get(lt); fn.i32_load(64); fn.get(lt); fn.i32_load(68); fn.get(dim); fn.get(eps)
    fn.call(fn_rms_norm)

    fn.get(hb_buf); fn.get(xb_buf); fn.get(lt); fn.i32_load(72); fn.get(lt); fn.i32_load(76)
    fn.get(dim); fn.get(inner); fn.i32_const(0); fn.i32_const(0)
    fn.call(fn_matmul)

    fn.get(hb2_buf); fn.get(xb_buf); fn.get(lt); fn.i32_load(80); fn.get(lt); fn.i32_load(84)
    fn.get(dim); fn.get(inner); fn.i32_const(0); fn.i32_const(0)
    fn.call(fn_matmul)

    fn.get(hb_buf); fn.get(hb2_buf); fn.get(inner); fn.call(fn_silu_mul)

    fn.get(xb2_buf); fn.get(hb_buf); fn.get(lt); fn.i32_load(88); fn.get(lt); fn.i32_load(92)
    fn.get(inner); fn.get(dim); fn.i32_const(0); fn.i32_const(0)
    fn.call(fn_matmul)
    fn.get(x_buf); fn.get(xb2_buf); fn.get(dim); fn.call(fn_vec_add)

    fn.get(layer); fn.i32_const(1); fn.raw(0x6A); fn.set(layer)
    fn.raw(0x0C, 0, 0x0B, 0x0B)

    fn.get(compute_logits); fn.raw(0x45, 0x04, VOID); fn.i32_const(0); fn.raw(0x0F, 0x0B)
    fn.get(x_buf); fn.call(fn_head)
    return fn


def _build_forward_batch(
    fn_row_bytes: int,
    fn_dequant: int,
    fn_matmul_batch: int,
    fn_rms_norm: int,
    fn_vec_add: int,
    fn_silu_mul: int,
    fn_attend: int,
    fn_head: int,
    fn_forward_single: int,
) -> FuncBuilder:
    """Exported batched prefill forward_batch(tokens_ptr, n_tokens, start_pos, compute_logits) -> i32."""
    fn = FuncBuilder([I32, I32, I32, I32], [I32])
    tok_p, n_tok, start_pos, compute_logits = 0, 1, 2, 3

    layers = fn.local()
    dim = fn.local()
    inner = fn.local()
    kv_dim = fn.local()
    dim_bytes = fn.local()
    kv_bytes = fn.local()
    emb_stride = fn.local()
    x_buf = fn.local()
    xb_buf = fn.local()
    xb2_buf = fn.local()
    q_buf = fn.local()
    k_buf = fn.local()
    v_buf = fn.local()
    hb_buf = fn.local()
    hb2_buf = fn.local()
    layer = fn.local()
    lt = fn.local()
    m = fn.local()
    max_seq = fn.local()
    max_batch = fn.local()
    vocab = fn.local()
    tok_id = fn.local()
    eps = fn.local(F32)

    fn.hdr_i32(HDR_MAX_SEQ); fn.set(max_seq)
    fn.hdr_i32(HDR_MAX_BATCH); fn.set(max_batch)
    fn.hdr_i32(HDR_VOCAB); fn.set(vocab)

    # Reject negative n_tok, HDR_MAX_BATCH <= 0, n_tok > max_batch, or start_pos > max_seq.
    fn.get(n_tok); fn.i32_const(0); fn.raw(0x48)
    fn.get(max_batch); fn.i32_const(1); fn.raw(0x48, 0x72)
    fn.get(n_tok); fn.get(max_batch); fn.raw(0x4B, 0x72)
    fn.get(start_pos); fn.i32_const(0); fn.raw(0x48, 0x72)
    fn.get(start_pos); fn.get(max_seq); fn.raw(0x4B, 0x72)
    fn.raw(0x04, VOID); fn.i32_const(-2); fn.raw(0x0F, 0x0B)

    fn.get(n_tok); fn.raw(0x45, 0x04, VOID); fn.i32_const(0); fn.raw(0x0F, 0x0B)

    # Require start_pos < max_seq and n_tok <= max_seq - start_pos (overflow-safe).
    fn.get(start_pos); fn.get(max_seq); fn.raw(0x4F)
    fn.get(n_tok); fn.get(max_seq); fn.get(start_pos); fn.raw(0x6B, 0x4B, 0x72)
    fn.raw(0x04, VOID); fn.i32_const(-2); fn.raw(0x0F, 0x0B)

    fn.get(n_tok); fn.i32_const(1); fn.raw(0x46, 0x04, VOID)
    fn.get(tok_p); fn.i32_load(0); fn.get(start_pos); fn.get(compute_logits); fn.call(fn_forward_single)
    fn.raw(0x0F, 0x0B)

    for hdr, loc in (
        (HDR_LAYERS, layers),
        (HDR_DIM, dim),
        (HDR_INNER, inner),
        (HDR_KV_DIM, kv_dim),
        (HDR_X_BUF, x_buf),
        (HDR_XB_BUF, xb_buf),
        (HDR_XB2_BUF, xb2_buf),
        (HDR_Q_BUF, q_buf),
        (HDR_K_BUF, k_buf),
        (HDR_V_BUF, v_buf),
        (HDR_HB_BUF, hb_buf),
        (HDR_HB2_BUF, hb2_buf),
    ):
        fn.hdr_i32(hdr); fn.set(loc)

    # Enforce multiple-of-4 SIMD widths on batched path as well.
    fn.get(vocab); fn.i32_const(1); fn.raw(0x48)
    fn.get(dim); fn.i32_const(4); fn.raw(0x48, 0x72)
    fn.get(dim); fn.i32_const(3); fn.raw(0x71); fn.i32_const(0); fn.raw(0x47, 0x72)
    fn.get(inner); fn.i32_const(4); fn.raw(0x48, 0x72)
    fn.get(inner); fn.i32_const(3); fn.raw(0x71); fn.i32_const(0); fn.raw(0x47, 0x72)
    fn.hdr_i32(HDR_HEAD_DIM); fn.i32_const(4); fn.raw(0x48, 0x72)
    fn.hdr_i32(HDR_HEAD_DIM); fn.i32_const(3); fn.raw(0x71); fn.i32_const(0); fn.raw(0x47, 0x72)
    fn.raw(0x04, VOID); fn.i32_const(-2); fn.raw(0x0F, 0x0B)
    fn.hdr_f32(HDR_EPS); fn.set(eps)
    fn.get(dim); fn.i32_const(2); fn.raw(0x74); fn.set(dim_bytes)
    fn.get(kv_dim); fn.i32_const(2); fn.raw(0x74); fn.set(kv_bytes)
    fn.hdr_i32(HDR_EMB_TYPE); fn.get(dim); fn.call(fn_row_bytes); fn.set(emb_stride)

    fn.i32_const(0); fn.set(m)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(m); fn.get(n_tok); fn.raw(0x4E, 0x0D, 1)
    fn.get(tok_p); fn.get(m); fn.i32_const(2); fn.raw(0x74, 0x6A); fn.i32_load(0); fn.tee(tok_id)
    fn.get(vocab); fn.raw(0x4F, 0x04, VOID); fn.i32_const(-2); fn.raw(0x0F, 0x0B)
    fn.hdr_i32(HDR_EMB_PTR)
    fn.get(tok_id)
    fn.get(emb_stride); fn.raw(0x6C, 0x6A)
    fn.hdr_i32(HDR_EMB_TYPE); fn.get(dim)
    fn.get(x_buf); fn.get(m); fn.get(dim_bytes); fn.raw(0x6C, 0x6A)
    fn.call(fn_dequant)
    fn.get(m); fn.i32_const(1); fn.raw(0x6A); fn.set(m)
    fn.raw(0x0C, 0, 0x0B, 0x0B)

    fn.i32_const(0); fn.set(layer)
    fn.raw(0x02, VOID, 0x03, VOID)
    fn.get(layer); fn.get(layers); fn.raw(0x4E, 0x0D, 1)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x04, VOID); fn.i32_const(-1); fn.raw(0x0F, 0x0B)

    fn.hdr_i32(HDR_LAYER_TABLE); fn.get(layer); fn.i32_const(LAYER_STRIDE); fn.raw(0x6C, 0x6A); fn.set(lt)

    fn.i32_const(0); fn.set(m)
    fn.raw(0x03, VOID)
    fn.get(xb_buf); fn.get(m); fn.get(dim_bytes); fn.raw(0x6C, 0x6A)
    fn.get(x_buf); fn.get(m); fn.get(dim_bytes); fn.raw(0x6C, 0x6A)
    fn.get(lt); fn.i32_load(0); fn.get(lt); fn.i32_load(4); fn.get(dim); fn.get(eps)
    fn.call(fn_rms_norm)
    fn.get(m); fn.i32_const(1); fn.raw(0x6A); fn.tee(m); fn.get(n_tok); fn.raw(0x48, 0x0D, 0, 0x0B)

    fn.get(q_buf); fn.get(xb_buf); fn.get(n_tok); fn.get(lt); fn.i32_load(8); fn.get(lt); fn.i32_load(12)
    fn.get(dim); fn.get(dim); fn.get(lt); fn.i32_load(16); fn.get(lt); fn.i32_load(20)
    fn.call(fn_matmul_batch)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x04, VOID); fn.i32_const(-1); fn.raw(0x0F, 0x0B)

    fn.get(k_buf); fn.get(xb_buf); fn.get(n_tok); fn.get(lt); fn.i32_load(24); fn.get(lt); fn.i32_load(28)
    fn.get(dim); fn.get(kv_dim); fn.get(lt); fn.i32_load(32); fn.get(lt); fn.i32_load(36)
    fn.call(fn_matmul_batch)

    fn.get(v_buf); fn.get(xb_buf); fn.get(n_tok); fn.get(lt); fn.i32_load(40); fn.get(lt); fn.i32_load(44)
    fn.get(dim); fn.get(kv_dim); fn.get(lt); fn.i32_load(48); fn.get(lt); fn.i32_load(52)
    fn.call(fn_matmul_batch)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x04, VOID); fn.i32_const(-1); fn.raw(0x0F, 0x0B)

    fn.i32_const(0); fn.set(m)
    fn.raw(0x03, VOID)
    fn.get(layer)
    fn.get(start_pos); fn.get(m); fn.raw(0x6A)
    fn.get(q_buf); fn.get(m); fn.get(dim_bytes); fn.raw(0x6C, 0x6A)
    fn.get(k_buf); fn.get(m); fn.get(kv_bytes); fn.raw(0x6C, 0x6A)
    fn.get(v_buf); fn.get(m); fn.get(kv_bytes); fn.raw(0x6C, 0x6A)
    fn.get(xb_buf); fn.get(m); fn.get(dim_bytes); fn.raw(0x6C, 0x6A)
    fn.call(fn_attend)
    fn.get(m); fn.i32_const(1); fn.raw(0x6A); fn.tee(m); fn.get(n_tok); fn.raw(0x48, 0x0D, 0, 0x0B)

    fn.get(xb2_buf); fn.get(xb_buf); fn.get(n_tok); fn.get(lt); fn.i32_load(56); fn.get(lt); fn.i32_load(60)
    fn.get(dim); fn.get(dim); fn.i32_const(0); fn.i32_const(0)
    fn.call(fn_matmul_batch)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x04, VOID); fn.i32_const(-1); fn.raw(0x0F, 0x0B)
    fn.get(x_buf); fn.get(xb2_buf); fn.get(n_tok); fn.get(dim); fn.raw(0x6C); fn.call(fn_vec_add)

    fn.i32_const(0); fn.set(m)
    fn.raw(0x03, VOID)
    fn.get(xb_buf); fn.get(m); fn.get(dim_bytes); fn.raw(0x6C, 0x6A)
    fn.get(x_buf); fn.get(m); fn.get(dim_bytes); fn.raw(0x6C, 0x6A)
    fn.get(lt); fn.i32_load(64); fn.get(lt); fn.i32_load(68); fn.get(dim); fn.get(eps)
    fn.call(fn_rms_norm)
    fn.get(m); fn.i32_const(1); fn.raw(0x6A); fn.tee(m); fn.get(n_tok); fn.raw(0x48, 0x0D, 0, 0x0B)

    fn.get(hb_buf); fn.get(xb_buf); fn.get(n_tok); fn.get(lt); fn.i32_load(72); fn.get(lt); fn.i32_load(76)
    fn.get(dim); fn.get(inner); fn.i32_const(0); fn.i32_const(0)
    fn.call(fn_matmul_batch)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x04, VOID); fn.i32_const(-1); fn.raw(0x0F, 0x0B)

    fn.get(hb2_buf); fn.get(xb_buf); fn.get(n_tok); fn.get(lt); fn.i32_load(80); fn.get(lt); fn.i32_load(84)
    fn.get(dim); fn.get(inner); fn.i32_const(0); fn.i32_const(0)
    fn.call(fn_matmul_batch)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x04, VOID); fn.i32_const(-1); fn.raw(0x0F, 0x0B)

    fn.get(hb_buf); fn.get(hb2_buf); fn.get(n_tok); fn.get(inner); fn.raw(0x6C); fn.call(fn_silu_mul)

    fn.get(xb2_buf); fn.get(hb_buf); fn.get(n_tok); fn.get(lt); fn.i32_load(88); fn.get(lt); fn.i32_load(92)
    fn.get(inner); fn.get(dim); fn.i32_const(0); fn.i32_const(0)
    fn.call(fn_matmul_batch)
    fn.hdr_i32(HDR_ABORT_FLAG); fn.raw(0x04, VOID); fn.i32_const(-1); fn.raw(0x0F, 0x0B)
    fn.get(x_buf); fn.get(xb2_buf); fn.get(n_tok); fn.get(dim); fn.raw(0x6C); fn.call(fn_vec_add)

    fn.get(layer); fn.i32_const(1); fn.raw(0x6A); fn.set(layer)
    fn.raw(0x0C, 0, 0x0B, 0x0B)

    fn.get(compute_logits); fn.raw(0x45, 0x04, VOID); fn.i32_const(0); fn.raw(0x0F, 0x0B)
    fn.get(x_buf); fn.get(n_tok); fn.i32_const(1); fn.raw(0x6B); fn.get(dim_bytes); fn.raw(0x6C, 0x6A)
    fn.call(fn_head)
    return fn


def compile_gguf_wasm() -> bytes:
    """Compile the model-agnostic aim.gguf SIMD128 transformer kernel to WebAssembly bytecode."""
    funcs: list[FuncBuilder] = []

    def add(fb: FuncBuilder) -> int:
        idx = len(funcs)
        funcs.append(fb)
        return idx

    f_expf = add(_build_expf())
    f_fp16 = add(_build_fp16_to_f32())
    f_row_bytes = add(_build_row_bytes())
    f_dequant = add(_build_dequant_row(f_fp16))
    f_q15 = add(_build_quantize_x_q15())
    f_dot_q15 = add(_build_dot_row_q15(f_fp16, f_dequant))
    f_dot_export = add(_build_dot_row_export(f_q15, f_dot_q15))
    f_matmul = add(_build_matmul(f_fp16, f_row_bytes, f_q15, f_dot_q15))
    f_matmul_batch = add(_build_matmul_batch(f_fp16, f_row_bytes, f_dequant, f_matmul))
    f_rms = add(_build_rms_norm(f_dequant))
    f_rope = add(_build_rope_neox())
    f_vec_add = add(_build_vec_add())
    f_silu_mul = add(_build_silu_mul(f_expf))
    f_attend = add(_build_attend_step(f_expf, f_rope))
    f_head = add(_build_head_and_argmax(f_rms, f_matmul))
    f_forward = add(_build_forward(f_row_bytes, f_dequant, f_matmul, f_rms, f_vec_add, f_silu_mul, f_attend, f_head))
    f_forward_batch = add(
        _build_forward_batch(
            f_row_bytes, f_dequant, f_matmul_batch, f_rms, f_vec_add, f_silu_mul, f_attend, f_head, f_forward
        )
    )

    types_sec = vec([
        b"\x60" + uleb(len(f.params)) + bytes(f.params) + uleb(len(f.results)) + bytes(f.results)
        for f in funcs
    ])
    funcs_sec = vec([uleb(i) for i in range(len(funcs))])
    # Memory: min 16 pages (1 MiB), max 65536 pages (4 GiB) so dynamic GGUF weights up to 3.8 GiB fit!
    mem_sec = vec([b"\x01" + uleb(16) + uleb(65536)])
    exports = [
        ("memory", 0x02, 0),
        ("expf", 0x00, f_expf),
        ("dequant_row", 0x00, f_dequant),
        ("dot_row", 0x00, f_dot_export),
        ("forward", 0x00, f_forward),
        ("forward_batch", 0x00, f_forward_batch),
    ]
    export_sec = vec([uleb(len(name.encode())) + name.encode() + bytes([kind]) + uleb(idx) for name, kind, idx in exports])
    code_sec = vec([f.finish() for f in funcs])

    return (
        b"\x00asm\x01\x00\x00\x00"
        + section(1, types_sec)
        + section(3, funcs_sec)
        + section(5, mem_sec)
        + section(7, export_sec)
        + section(10, code_sec)
    )


def dequantize_numpy(raw: bytes | memoryview, typ: int, count: int) -> np.ndarray:
    """Reference NumPy dequantizer matching GGML F32, F16, Q4_0, Q8_0, Q4_K, Q5_K, and Q6_K."""
    buf = np.frombuffer(raw, dtype=np.uint8)
    if typ == 0:
        return np.frombuffer(buf[: count * 4], dtype="<f4").copy()
    if typ == 1:
        return np.frombuffer(buf[: count * 2], dtype="<f2").astype(np.float32)
    if typ == 2:
        blocks = count // 32
        b = buf[: blocks * 18].reshape(blocks, 18)
        d = b[:, :2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:]
        lo = (qs & 15).astype(np.float32) - 8.0
        hi = (qs >> 4).astype(np.float32) - 8.0
        return (np.concatenate([lo, hi], axis=1) * d).reshape(count)
    if typ == 8:
        blocks = count // 32
        b = buf[: blocks * 34].reshape(blocks, 34)
        d = b[:, :2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(count)
    if typ in (12, 13):
        width = 144 if typ == 12 else 176
        blocks = count // 256
        b = buf[: blocks * width].reshape(blocks, width)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)[:, 0]
        a, m_b, c = b[:, 4:8], b[:, 8:12], b[:, 12:16]
        sc = np.concatenate([a & 63, (c & 15) | ((a >> 6) << 4)], axis=1).astype(np.float32)
        mn = np.concatenate([m_b & 63, (c >> 4) | ((m_b >> 6) << 4)], axis=1).astype(np.float32)
        qs = b[:, -128:].reshape(blocks, 4, 32)
        q = np.empty((blocks, 8, 32), dtype=np.uint8)
        q[:, 0::2, :] = qs & 15
        q[:, 1::2, :] = qs >> 4
        if typ == 13:
            qh = b[:, 16:48]
            for j in range(8):
                q[:, j, :] |= ((qh >> j) & 1) << 4
        out = (d[:, None, None] * sc[:, :, None]) * q.astype(np.float32) - (dmin[:, None, None] * mn[:, :, None])
        return out.reshape(count)
    if typ == 14:
        blocks = count // 256
        b = buf[: blocks * 210].reshape(blocks, 210)
        ql = b[:, :128].reshape(blocks, 2, 2, 32)
        qh = b[:, 128:192].reshape(blocks, 2, 32)
        sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(blocks, 16, 1)
        d = b[:, 208:210].copy().view("<f2").astype(np.float32)
        q = np.empty((blocks, 2, 4, 32), dtype=np.int16)
        q[:, :, 0, :] = (ql[:, :, 0, :] & 15) | (((qh >> 0) & 3) << 4)
        q[:, :, 1, :] = (ql[:, :, 1, :] & 15) | (((qh >> 2) & 3) << 4)
        q[:, :, 2, :] = (ql[:, :, 0, :] >> 4) | (((qh >> 4) & 3) << 4)
        q[:, :, 3, :] = (ql[:, :, 1, :] >> 4) | (((qh >> 6) & 3) << 4)
        q_signed = (q.astype(np.float32) - 32.0).reshape(blocks, 16, 16)
        return (d[:, :, None] * sc * q_signed).reshape(count)
    raise ValueError(f"Unsupported GGML type {typ}.")
