from contextlib import redirect_stdout
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest

import numpy as np

from aim_lang.net import multi
from aim_lang.tools.wasm_gguf import compile_gguf_wasm, dequantize_numpy
from aim_lang.weights import cli as gguf_cli
from aim_lang.weights.bind import bind_gguf, fetch_gguf, inspect_gguf_file, resolve_gguf_url


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _make_q4_0_matrix(rng: np.random.Generator, rows: int, cols: int) -> bytes:
    blocks = (rows * cols) // 32
    d = rng.uniform(0.01, 0.08, (blocks, 1)).astype("<f2").view(np.uint8)
    qs = rng.integers(0, 256, (blocks, 16), dtype=np.uint8)
    return np.concatenate([d, qs], axis=1).tobytes()


def _make_q4_k_matrix(rng: np.random.Generator, rows: int, cols: int) -> bytes:
    blocks = (rows * cols) // 256
    d = rng.uniform(0.005, 0.03, (blocks, 2)).astype("<f2").view(np.uint8)
    rest = rng.integers(0, 256, (blocks, 140), dtype=np.uint8)
    return np.concatenate([d, rest], axis=1).tobytes()


def _make_q6_k_matrix(rng: np.random.Generator, rows: int, cols: int) -> bytes:
    blocks = (rows * cols) // 256
    rest = rng.integers(0, 256, (blocks, 208), dtype=np.uint8)
    d = rng.uniform(0.005, 0.03, (blocks, 1)).astype("<f2").view(np.uint8)
    return np.concatenate([rest, d], axis=1).tobytes()


def build_synthetic_qwen_gguf(
    path: Path,
    *,
    tied_output: bool = False,
    arch: str = "qwen2",
    extra_str_meta: dict[str, str] | None = None,
    override_q_typ: int | None = None,
    eos_id: int = 2,
) -> dict:
    """Create a 2-layer GGUF v3 file exercising F32, Q4_0, Q4_K, and Q6_K (or custom negative cases)."""
    rng = np.random.default_rng(42)
    layers = 2
    dim = 256
    inner = 512
    heads = 4
    kv_heads = 2
    kv_dim = (dim // heads) * kv_heads
    vocab = 48

    kv_entries: list[bytes] = []

    def add_str(k: str, v: str) -> None:
        kv_entries.append(_pack_gguf_str(k) + struct.pack("<I", 8) + _pack_gguf_str(v))

    def add_u32(k: str, v: int) -> None:
        kv_entries.append(_pack_gguf_str(k) + struct.pack("<II", 4, v))

    def add_f32(k: str, v: float) -> None:
        kv_entries.append(_pack_gguf_str(k) + struct.pack("<If", 6, v))

    def add_str_arr(k: str, items: list[str]) -> None:
        body = b"".join(_pack_gguf_str(s) for s in items)
        kv_entries.append(_pack_gguf_str(k) + struct.pack("<IIQ", 9, 8, len(items)) + body)

    add_str("general.architecture", arch)
    add_u32("general.alignment", 32)
    add_u32(f"{arch}.block_count", layers)
    add_u32(f"{arch}.embedding_length", dim)
    add_u32(f"{arch}.feed_forward_length", inner)
    add_u32(f"{arch}.attention.head_count", heads)
    add_u32(f"{arch}.attention.head_count_kv", kv_heads)
    add_u32(f"{arch}.context_length", 64)
    add_f32(f"{arch}.rope.freq_base", 1000000.0)
    add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    if extra_str_meta:
        for ek, ev in extra_str_meta.items():
            add_str(ek, ev)
    add_u32("tokenizer.ggml.bos_token_id", 1)
    add_u32("tokenizer.ggml.eos_token_id", eos_id)
    add_str_arr("tokenizer.ggml.tokens", [f"tok_{i}" for i in range(vocab)])

    def make_q_or_k(typ_id: int, rows: int, cols: int) -> bytes:
        if typ_id == 6:  # Q5_0 (32 elems, 22 B)
            return rng.integers(0, 256, ((rows * cols) // 32 * 22,), dtype=np.uint8).tobytes()
        if typ_id == 30:  # BF16 (1 elem, 2 B)
            return rng.integers(0, 256, (rows * cols * 2,), dtype=np.uint8).tobytes()
        gen = _make_q4_k_matrix if typ_id == 12 else _make_q4_0_matrix
        return gen(rng, rows, cols)

    # Tensors: mix Q4_K (12), Q6_K (14), Q4_0 (2), and F32 (0).
    tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []
    tensors.append(("token_embd.weight", 12, (dim, vocab), _make_q4_k_matrix(rng, vocab, dim)))
    for i in range(layers):
        p = f"blk.{i}."
        q_typ = override_q_typ if override_q_typ is not None else (12 if i == 0 else 2)
        tensors.append((p + "attn_norm.weight", 0, (dim,), rng.uniform(0.5, 1.5, dim).astype("<f4").tobytes()))
        tensors.append((p + "attn_q.weight", q_typ, (dim, dim), make_q_or_k(q_typ, dim, dim)))
        tensors.append((p + "attn_q.bias", 0, (dim,), rng.uniform(-0.1, 0.1, dim).astype("<f4").tobytes()))
        tensors.append((p + "attn_k.weight", q_typ, (dim, kv_dim), make_q_or_k(q_typ, kv_dim, dim)))
        tensors.append((p + "attn_k.bias", 0, (kv_dim,), rng.uniform(-0.1, 0.1, kv_dim).astype("<f4").tobytes()))
        tensors.append((p + "attn_v.weight", 14, (dim, kv_dim), _make_q6_k_matrix(rng, kv_dim, dim)))
        tensors.append((p + "attn_v.bias", 0, (kv_dim,), rng.uniform(-0.1, 0.1, kv_dim).astype("<f4").tobytes()))
        tensors.append((p + "attn_output.weight", 12, (dim, dim), _make_q4_k_matrix(rng, dim, dim)))
        tensors.append((p + "ffn_norm.weight", 0, (dim,), rng.uniform(0.5, 1.5, dim).astype("<f4").tobytes()))
        tensors.append((p + "ffn_gate.weight", 12, (dim, inner), _make_q4_k_matrix(rng, inner, dim)))
        tensors.append((p + "ffn_up.weight", 2, (dim, inner), _make_q4_0_matrix(rng, inner, dim)))
        tensors.append((p + "ffn_down.weight", 14, (inner, dim), _make_q6_k_matrix(rng, dim, inner)))
    tensors.append(("output_norm.weight", 0, (dim,), rng.uniform(0.5, 1.5, dim).astype("<f4").tobytes()))
    if not tied_output:
        tensors.append(("output.weight", 14, (dim, vocab), _make_q6_k_matrix(rng, vocab, dim)))

    t_infos: list[bytes] = []
    data_chunks: list[bytes] = []
    rel_offset = 0
    for name, typ, shape, payload in tensors:
        pad = (-len(payload)) % 32
        padded = payload + b"\x00" * pad
        info = _pack_gguf_str(name) + struct.pack("<I", len(shape))
        for d in shape:
            info += struct.pack("<Q", d)
        info += struct.pack("<IQ", typ, rel_offset)
        t_infos.append(info)
        data_chunks.append(padded)
        rel_offset += len(padded)

    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries))
    prefix = header + b"".join(kv_entries) + b"".join(t_infos)
    prefix_pad = (-len(prefix)) % 32
    full_bytes = prefix + (b"\x00" * prefix_pad) + b"".join(data_chunks)
    path.write_bytes(full_bytes)
    return {name: (typ, shape, payload) for name, typ, shape, payload in tensors}


def numpy_reference_forward(cfg: dict, tensor_map: dict, token_ids: list[int]) -> list[np.ndarray]:
    """Independent FP32 NumPy reference causal transformer matching Qwen2 / aim.gguf."""
    dim = cfg["dim"]
    inner = cfg["inner"]
    heads = cfg["heads"]
    kv_heads = cfg["kv_heads"]
    head_dim = dim // heads
    kv_dim = kv_heads * head_dim
    kv_mul = heads // kv_heads
    vocab = cfg["vocab"]
    layers = cfg["layers"]
    eps = np.float32(cfg["rms_norm_eps"])
    rope_base = float(cfg["rope_base"])

    def mat(name: str, rows: int, cols: int) -> np.ndarray:
        typ, _, raw = tensor_map[name]
        return dequantize_numpy(raw, typ, rows * cols).reshape(rows, cols)

    def vec1d(name: str, length: int) -> np.ndarray:
        typ, _, raw = tensor_map[name]
        return dequantize_numpy(raw, typ, length)

    emb = mat("token_embd.weight", vocab, dim)
    out_norm = vec1d("output_norm.weight", dim)
    head_w = emb if cfg["tied_output"] else mat("output.weight", vocab, dim)

    k_cache = np.zeros((layers, len(token_ids), kv_dim), dtype=np.float32)
    v_cache = np.zeros((layers, len(token_ids), kv_dim), dtype=np.float32)

    def rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        ss = np.mean(x.astype(np.float32) ** 2)
        return (x * np.float32(1.0 / math.sqrt(float(ss) + float(eps)))) * w

    def rope(v: np.ndarray, n_h: int, pos: int) -> np.ndarray:
        out = v.copy().reshape(n_h, head_dim)
        half = head_dim // 2
        k_idx = np.arange(half, dtype=np.float64)
        angles = pos * (rope_base ** (-2.0 * k_idx / head_dim))
        c = np.cos(angles).astype(np.float32)
        s = np.sin(angles).astype(np.float32)
        x0, x1 = out[:, :half].copy(), out[:, half:].copy()
        out[:, :half] = x0 * c - x1 * s
        out[:, half:] = x0 * s + x1 * c
        return out.reshape(-1)

    all_logits: list[np.ndarray] = []
    for pos, tok in enumerate(token_ids):
        x = emb[tok].copy()
        for l in range(layers):
            p = f"blk.{l}."
            xb = rms(x, vec1d(p + "attn_norm.weight", dim))
            q = mat(p + "attn_q.weight", dim, dim) @ xb + vec1d(p + "attn_q.bias", dim)
            k = mat(p + "attn_k.weight", kv_dim, dim) @ xb + vec1d(p + "attn_k.bias", kv_dim)
            v = mat(p + "attn_v.weight", kv_dim, dim) @ xb + vec1d(p + "attn_v.bias", kv_dim)
            q = rope(q, heads, pos)
            k = rope(k, kv_heads, pos)
            k_cache[l, pos] = k
            v_cache[l, pos] = v

            att_out = np.zeros(dim, dtype=np.float32)
            scale = np.float32(1.0 / math.sqrt(head_dim))
            for h in range(heads):
                qh = q[h * head_dim : (h + 1) * head_dim]
                kvh = h // kv_mul
                kh = k_cache[l, : pos + 1, kvh * head_dim : (kvh + 1) * head_dim]
                vh = v_cache[l, : pos + 1, kvh * head_dim : (kvh + 1) * head_dim]
                scores = (kh @ qh) * scale
                scores = np.exp(scores - np.max(scores))
                weights = scores / np.sum(scores)
                att_out[h * head_dim : (h + 1) * head_dim] = weights @ vh

            x = x + (mat(p + "attn_output.weight", dim, dim) @ att_out)
            z = rms(x, vec1d(p + "ffn_norm.weight", dim))
            gate = mat(p + "ffn_gate.weight", inner, dim) @ z
            up = mat(p + "ffn_up.weight", inner, dim) @ z
            silu = (gate / (1.0 + np.exp(np.clip(-gate, -87.3, 88.3)))) * up
            x = x + (mat(p + "ffn_down.weight", dim, inner) @ silu)

        xn = rms(x, out_norm)
        all_logits.append(head_w @ xn)
    return all_logits


NODE_RUNNER = r"""
const fs = require("node:fs");
const wasmBytes = fs.readFileSync(process.argv[1]);
const ggufBytes = fs.readFileSync(process.argv[2]);
const spec = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes)).exports;
const maxSeq = 32;
const cfg = spec.cfg;
const headDim = cfg.dim / cfg.heads;
const kvDim = cfg.kv_heads * headDim;
const half = headDim >> 1;

let top = 256;
function align(n) { top = (top + 15) & ~15; const p = top; top += n; return p; }

const layerTable = align(cfg.layers * 96);
const fp16Lut = align(65536 * 4);
const ropeCos = align(maxSeq * half * 4);
const ropeSin = align(maxSeq * half * 4);
const kCache = align(cfg.layers * maxSeq * kvDim * 4);
const vCache = align(cfg.layers * maxSeq * kvDim * 4);
const maxBatch = 8;
const xBuf = align(maxBatch * cfg.dim * 4);
const xbBuf = align(maxBatch * Math.max(cfg.dim, cfg.inner) * 4);
const xb2Buf = align(maxBatch * cfg.dim * 4);
const qBuf = align(maxBatch * cfg.dim * 4);
const kBuf = align(maxBatch * kvDim * 4);
const vBuf = align(maxBatch * kvDim * 4);
const attBuf = align(maxSeq * 4);
const hbBuf = align(maxBatch * cfg.inner * 4);
const hb2Buf = align(maxBatch * cfg.inner * 4);
const logitsBuf = align(cfg.vocab * 4);
const tempRow = align(Math.max(cfg.dim, cfg.inner) * 4);
const xSums = align(Math.ceil(Math.max(cfg.dim, cfg.inner) / 32) * 4);
const tokBuf = align(maxBatch * 4);
const ggufBase = align(ggufBytes.length);

const neededPages = Math.ceil(top / 65536);
const curPages = inst.memory.buffer.byteLength / 65536;
if (neededPages > curPages) inst.memory.grow(neededPages - curPages);

const u8 = new Uint8Array(inst.memory.buffer);
const dv = new DataView(inst.memory.buffer);
u8.set(ggufBytes, ggufBase);

function halfToFloat(h) {
  const s = (h >>> 15) & 1, e = (h >>> 10) & 31, f = h & 1023;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}
for (let h = 0; h < 65536; h++) dv.setFloat32(fp16Lut + h * 4, halfToFloat(h), true);

for (let p = 0; p < maxSeq; p++) {
  for (let k = 0; k < half; k++) {
    const ang = p * Math.pow(cfg.rope_base, (-2.0 * k) / headDim);
    dv.setFloat32(ropeCos + (p * half + k) * 4, Math.cos(ang), true);
    dv.setFloat32(ropeSin + (p * half + k) * 4, Math.sin(ang), true);
  }
}

const byName = spec.tensors;
const ptrOf = name => byName[name] ? ggufBase + byName[name].offset : 0;
const typOf = name => byName[name] ? byName[name].typ : 0;

dv.setInt32(0, cfg.layers, true);
dv.setInt32(4, cfg.dim, true);
dv.setInt32(8, cfg.inner, true);
dv.setInt32(12, cfg.heads, true);
dv.setInt32(16, cfg.kv_heads, true);
dv.setInt32(20, headDim, true);
dv.setInt32(24, kvDim, true);
dv.setInt32(28, cfg.vocab, true);
dv.setInt32(32, maxSeq, true);
dv.setFloat32(36, cfg.rms_norm_eps, true);
dv.setFloat32(40, 1.0 / Math.sqrt(headDim), true);
dv.setUint32(44, ptrOf("token_embd.weight"), true);
dv.setInt32(48, typOf("token_embd.weight"), true);
dv.setUint32(52, ptrOf("output_norm.weight"), true);
dv.setInt32(56, typOf("output_norm.weight"), true);
const headName = cfg.tied_output ? "token_embd.weight" : "output.weight";
dv.setUint32(60, ptrOf(headName), true);
dv.setInt32(64, typOf(headName), true);
dv.setUint32(68, layerTable, true);
dv.setUint32(72, fp16Lut, true);
dv.setUint32(76, ropeCos, true);
dv.setUint32(80, ropeSin, true);
dv.setUint32(84, kCache, true);
dv.setUint32(88, vCache, true);
dv.setUint32(92, xBuf, true);
dv.setUint32(96, xbBuf, true);
dv.setUint32(100, xb2Buf, true);
dv.setUint32(104, qBuf, true);
dv.setUint32(108, kBuf, true);
dv.setUint32(112, vBuf, true);
dv.setUint32(116, attBuf, true);
dv.setUint32(120, hbBuf, true);
dv.setUint32(124, hb2Buf, true);
dv.setUint32(128, logitsBuf, true);
dv.setInt32(132, 0, true);
dv.setUint32(136, tempRow, true);
dv.setUint32(140, xSums, true);
dv.setUint32(144, tokBuf, true);
dv.setInt32(148, maxBatch, true);

for (let l = 0; l < cfg.layers; l++) {
  const base = layerTable + l * 96;
  const p = `blk.${l}.`;
  const roles = [
    "attn_norm.weight", "attn_q.weight", "attn_q.bias",
    "attn_k.weight", "attn_k.bias", "attn_v.weight", "attn_v.bias",
    "attn_output.weight", "ffn_norm.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
  ];
  roles.forEach((suffix, idx) => {
    dv.setUint32(base + idx * 8, ptrOf(p + suffix), true);
    dv.setInt32(base + idx * 8 + 4, typOf(p + suffix), true);
  });
}

const steps = [];
for (let pos = 0; pos < spec.tokens.length; pos++) {
  const computeLogits = pos >= spec.tokens.length - 2 ? 1 : 0;
  const best = inst.forward(spec.tokens[pos], pos, computeLogits);
  const logits = [];
  if (computeLogits) {
    for (let j = 0; j < cfg.vocab; j++) logits.push(dv.getFloat32(logitsBuf + j * 4, true));
  }
  steps.push({best, logits});
}

// Reset KV cache and run all 5 tokens (4-token tile + 1-token tail) via forward_batch!
u8.fill(0, kCache, vCache + cfg.layers * maxSeq * kvDim * 4);
for (let i = 0; i < spec.tokens.length; i++) dv.setInt32(tokBuf + i * 4, spec.tokens[i], true);
const batchBest = inst.forward_batch(tokBuf, spec.tokens.length, 0, 1);
const batchLogits = [];
for (let j = 0; j < cfg.vocab; j++) batchLogits.push(dv.getFloat32(logitsBuf + j * 4, true));

// Context limit & token bounds checks: fill layer 1 KV cache with sentinel 0x5A and verify untouched!
const layer1KStart = kCache + maxSeq * kvDim * 4;
u8.fill(0x5A, layer1KStart, layer1KStart + kvDim * 4);
const oobPos = inst.forward(spec.tokens[0], maxSeq, 1);
const oobNegPos = inst.forward(spec.tokens[0], -1, 1);
const oobTok = inst.forward(cfg.vocab, 0, 1);
const oobBatchSeq = inst.forward_batch(tokBuf, 5, maxSeq - 3, 1);
const oobBatchMax = inst.forward_batch(tokBuf, maxBatch + 1, 0, 1);
dv.setInt32(148, 0, true);
const zeroMaxBatch = inst.forward_batch(tokBuf, 2, 0, 1);
dv.setInt32(148, maxBatch, true);

dv.setInt32(20, 62, true);
const badHeadDim = inst.forward(spec.tokens[0], 0, 1);
dv.setInt32(20, headDim, true);

dv.setInt32(8, 258, true);
const badInner = inst.forward_batch(tokBuf, 2, 0, 1);
dv.setInt32(8, cfg.inner, true);

let layer1Intact = true;
for (let i = 0; i < kvDim * 4; i++) {
  if (u8[layer1KStart + i] !== 0x5A) { layer1Intact = false; break; }
}

// Unsupported quantization types (Q5_0 = 6, BF16 = 30) must trap in Wasm instead of falling through!
let q5Trapped = false;
try { inst.dequant_row(ggufBase, 6, 32, tempRow); } catch (e) { q5Trapped = e instanceof WebAssembly.RuntimeError; }
let bf16Trapped = false;
try { inst.dot_row(xBuf, ggufBase, 30, 32); } catch (e) { bf16Trapped = e instanceof WebAssembly.RuntimeError; }

// Also verify instant abort flag (-1) for full-duplex barge-in on both forward and forward_batch
dv.setInt32(132, 1, true);
const aborted = inst.forward(spec.tokens[0], 0, 1);
const abortedBatch = inst.forward_batch(tokBuf, spec.tokens.length, 0, 1);
process.stdout.write(JSON.stringify({
  steps, batchBest, batchLogits, aborted, abortedBatch,
  oobPos, oobNegPos, oobTok, oobBatchSeq, oobBatchMax,
  zeroMaxBatch, badHeadDim, badInner, layer1Intact,
  q5Trapped, bf16Trapped
}));
"""


class GGUFBindAndWasmTests(unittest.TestCase):
    def test_url_resolution_and_dynamic_fetch(self):
        self.assertEqual(
            resolve_gguf_url("Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf"),
            "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        )
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src_gguf = d / "served.gguf"
            build_synthetic_qwen_gguf(src_gguf)
            expected_sha = sha256(src_gguf.read_bytes()).hexdigest()

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    body = src_gguf.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, *args):
                    pass

            server = HTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/model.gguf"
                dest = d / "downloaded.gguf"
                report = fetch_gguf(url, dest, expected_sha256=expected_sha)
                self.assertEqual(report["gguf_sha256"], expected_sha)
                self.assertEqual(dest.read_bytes(), src_gguf.read_bytes())

                bad_dest = d / "bad.gguf"
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    fetch_gguf(url, bad_dest, expected_sha256="0" * 64)
                self.assertFalse(bad_dest.exists())
            finally:
                server.shutdown()
                server.server_close()

    def test_run_prints_blank_line_when_answer_is_empty(self):
        def run(path, *extra):
            out = io.StringIO()
            with redirect_stdout(out):
                code = gguf_cli.main(["run", str(path), "--tokens", "3,11,7", *extra])
            self.assertEqual(code, 0)
            return out.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build_synthetic_qwen_gguf(d / "a.gguf")
            bind_gguf(d / "a.gguf")
            first = json.loads(run(d / "a.aim", "--max-tokens", "1", "--json"))["next_token"]
            self.assertNotEqual(first, 2)
            self.assertEqual(run(d / "a.aim", "--max-tokens", "1"), f"tok_{first}\n")

            # Same weights, but the first generated token now ends the answer.
            build_synthetic_qwen_gguf(d / "b.gguf", eos_id=first)
            bind_gguf(d / "b.gguf")
            self.assertEqual(run(d / "b.aim"), "\n")
            data = json.loads(run(d / "b.aim", "--json"))
            self.assertEqual((data["text"], data["generated_tokens"]), ("", [first]))

    def test_generic_bind_inspect_check_and_wasm_forward_parity(self):
        for tied in (False, True):
            with self.subTest(tied_output=tied), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                gguf_path = d / "tiny_qwen.gguf"
                tensor_map = build_synthetic_qwen_gguf(gguf_path, tied_output=tied)

                info = bind_gguf(gguf_path)
                self.assertEqual(info["architecture"], "qwen2")
                self.assertEqual(info["layers"], 2)
                self.assertEqual(info["tied_output"], tied)
                self.assertEqual(info["copied_weight_bytes"], 0)

                # Verify existing sidecars without rewriting
                verify_info = bind_gguf(gguf_path, verify=True)
                self.assertTrue(verify_info["verified_existing"])

                aim_path = gguf_path.with_suffix(".aim")
                source_text = aim_path.read_text("utf-8")
                self.assertIn('domain "aim.gguf" 1', source_text)
                self.assertIn("aim.gguf.TransformerBlock(", source_text)

                # Inspect works even without opening the .gguf, and check verifies the whole .gguf
                _, inspect_report = multi.read_multi(source_text, aim_path, inspect=True)
                self.assertFalse(inspect_report["weights_verified"])
                _, full_report = multi.read_multi(source_text, aim_path, inspect=False)
                self.assertTrue(full_report["weights_verified"])

                # Compare 5-step causal KV-cache sequence between NumPy reference and Wasm SIMD128
                cfg, tensors, *_ = inspect_gguf_file(gguf_path)
                tokens = [3, 11, 7, 19, 5]
                ref_logits = numpy_reference_forward(cfg, tensor_map, tokens)

                wasm_path = d / "gguf_simd.wasm"
                wasm_path.write_bytes(compile_gguf_wasm())
                spec_path = d / "spec.json"
                spec_path.write_text(
                    json.dumps(
                        {
                            "cfg": cfg,
                            "tokens": tokens,
                            "tensors": {t.name: {"offset": t.offset, "typ": t.typ} for t in tensors},
                        }
                    ),
                    encoding="utf-8",
                )
                done = subprocess.run(
                    [shutil.which("node"), "-e", NODE_RUNNER, str(wasm_path), str(gguf_path), str(spec_path)],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=30,
                    check=True,
                )
                result = json.loads(done.stdout)
                self.assertEqual(result["aborted"], -1)
                self.assertEqual(result["abortedBatch"], -1)
                self.assertEqual(result["oobPos"], -2)
                self.assertEqual(result["oobNegPos"], -2)
                self.assertEqual(result["oobTok"], -2)
                self.assertEqual(result["oobBatchSeq"], -2)
                self.assertEqual(result["oobBatchMax"], -2)
                self.assertEqual(result["zeroMaxBatch"], -2)
                self.assertEqual(result["badHeadDim"], -2)
                self.assertEqual(result["badInner"], -2)
                self.assertTrue(result["layer1Intact"])
                self.assertTrue(result["q5Trapped"])
                self.assertTrue(result["bf16Trapped"])
                self.assertEqual(result["steps"][0]["best"], 0)  # prefill skipped logits

                for idx in (-2, -1):
                    got_logits = np.array(result["steps"][idx]["logits"], dtype=np.float32)
                    want_logits = ref_logits[idx]
                    scale = max(1.0, float(np.max(np.abs(want_logits))))
                    rel_diff = float(np.max(np.abs(got_logits - want_logits))) / scale
                    self.assertLess(rel_diff, 2e-3)
                    self.assertEqual(result["steps"][idx]["best"], int(np.argmax(want_logits)))

                batch_logits = np.array(result["batchLogits"], dtype=np.float32)
                want_final = ref_logits[-1]
                batch_rel_diff = float(np.max(np.abs(batch_logits - want_final))) / max(1.0, float(np.max(np.abs(want_final))))
                self.assertLess(batch_rel_diff, 1e-4)
                self.assertEqual(result["batchBest"], int(np.argmax(want_final)))

                # Verify CLI execution via `aim run` (.aim and built .onnx) and `aim gguf run`!
                import sys
                root_aim = Path(__file__).resolve().parents[1] / "aim.py"
                cli_run = subprocess.run(
                    [sys.executable, str(root_aim), "run", str(aim_path), "--tensor", json.dumps(tokens), "--json"],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=30,
                    check=True,
                )
                cli_payload = json.loads(cli_run.stdout)
                self.assertTrue(cli_payload["ok"])
                cli_logits = np.array(cli_payload["output"], dtype=np.float32)
                np.testing.assert_allclose(cli_logits, want_final, rtol=1e-4, atol=1e-3)

                subprocess.run(
                    [sys.executable, str(root_aim), "build", str(aim_path)],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=30,
                    check=True,
                )
                onnx_path = aim_path.with_suffix(".onnx")
                onnx_run = subprocess.run(
                    [sys.executable, str(root_aim), "run", str(onnx_path), "--tensor", json.dumps(tokens), "--json"],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=30,
                    check=True,
                )
                np.testing.assert_allclose(
                    np.array(json.loads(onnx_run.stdout)["output"], dtype=np.float32),
                    want_final,
                    rtol=1e-4,
                    atol=1e-3,
                )

                gguf_cli_run = subprocess.run(
                    [
                        sys.executable,
                        str(root_aim),
                        "gguf",
                        "run",
                        str(aim_path),
                        "--tokens",
                        ",".join(map(str, tokens)),
                        "--max-tokens",
                        "3",
                        "--json",
                    ],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=30,
                    check=True,
                )
                gguf_out = json.loads(gguf_cli_run.stdout)
                self.assertTrue(gguf_out["ok"])
                self.assertEqual(gguf_out["next_token"], int(np.argmax(want_final)))
                self.assertGreaterEqual(len(gguf_out["generated_tokens"]), 1)

    def test_refuses_truncated_download_llama_unapplied_metadata_and_unsupported_types(self):
        import sys
        root_aim = Path(__file__).resolve().parents[1] / "aim.py"

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            valid_gguf = d / "full.gguf"
            build_synthetic_qwen_gguf(valid_gguf)
            raw_full = valid_gguf.read_bytes()

            class TruncatedHandler(BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200)
                    if self.path.endswith("/with_cl.gguf"):
                        self.send_header("Content-Length", "200000")
                        self.end_headers()
                        self.wfile.write(raw_full[:5000])
                    else:
                        self.end_headers()
                        self.wfile.write(raw_full[:5000])

                def log_message(self, *args):
                    pass

            server = HTTPServer(("127.0.0.1", 0), TruncatedHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for endpoint, name in (("with_cl.gguf", "cut1.gguf"), ("no_cl.gguf", "cut2.gguf")):
                    url = f"http://127.0.0.1:{server.server_port}/{endpoint}"
                    out_file = d / name
                    proc = subprocess.run(
                        [sys.executable, str(root_aim), "gguf", "fetch", url, "-o", str(out_file)],
                        capture_output=True,
                        encoding="utf-8",
                        timeout=30,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertFalse(out_file.exists())
            finally:
                server.shutdown()
                server.server_close()

            # 1. Non-qwen2 architecture ("llama") must be refused
            llama_gguf = d / "llama.gguf"
            build_synthetic_qwen_gguf(llama_gguf, arch="llama")
            with self.assertRaisesRegex(ValueError, "qwen2"):
                bind_gguf(llama_gguf)

            # 2. Unapplied qwen2 metadata (e.g. rope.scaling.type) must be refused
            scaled_gguf = d / "scaled.gguf"
            build_synthetic_qwen_gguf(
                scaled_gguf,
                extra_str_meta={"qwen2.rope.scaling.type": "yarn"},
            )
            with self.assertRaisesRegex(ValueError, "qwen2.rope.scaling.type"):
                bind_gguf(scaled_gguf)

            # 3. Unsupported weight types Q5_0 (6) and BF16 (30) must be refused
            for bad_typ, fname in ((6, "bad_q5.gguf"), (30, "bad_bf16.gguf")):
                bad_gguf = d / fname
                build_synthetic_qwen_gguf(bad_gguf, override_q_typ=bad_typ)
                with self.assertRaisesRegex(ValueError, str(bad_typ)):
                    bind_gguf(bad_gguf)

    def test_qwen2_pre_tokenizer_special_tokens_and_tokenizer_allow_list(self):
        from aim_lang.weights.bind import (
            _gpt2_byte_maps,
            decode_gguf_tokens,
            encode_gguf_prompt,
            extract_architecture,
            validate_tokenizer_metadata,
        )
        from aim_lang.weights.gguf import Tensor

        b2u, _ = _gpt2_byte_maps()
        tokens = [b2u[b] for b in range(256)]
        tok_types = [1] * 256
        merges: list[str] = []

        def add_merge(a: str, b: str) -> int:
            merges.append(f"{a} {b}")
            merged = a + b
            tokens.append(merged)
            tok_types.append(1)
            return len(tokens) - 1

        id_dot_nl = add_merge(".", b2u[10])  # ".Ċ"
        add_merge(b2u[32], b2u[32])  # "ĠĠ"
        id_sp3 = add_merge(b2u[32] + b2u[32], b2u[32])  # "ĠĠĠ"
        id_sp_b = add_merge(b2u[32], "b")  # "Ġb"
        id_sp_x = add_merge(b2u[32], "x")  # "Ġx"
        add_merge(".", "b")
        add_merge(".b", "a")
        id_dot_bar = add_merge(".ba", "r")  # ".bar"
        id_12_unsplit = add_merge("1", "2")  # Must NOT fire because Qwen2 splits \p{N} per digit!

        def add_special(s: str, ttype: int) -> int:
            tokens.append(s)
            tok_types.append(ttype)
            return len(tokens) - 1

        id_im_start = add_special("<|im_start|>", 3)
        id_im_end = add_special("<|im_end|>", 3)
        id_tool_open = add_special("<tool_call>", 4)
        id_tool_close = add_special("</tool_call>", 4)

        meta = {
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": "qwen2",
            "tokenizer.ggml.add_bos_token": False,
            "tokenizer.ggml.eos_token_id": id_im_end,
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.merges": merges,
            "tokenizer.ggml.token_type": tok_types,
        }

        # 1. Full stop + newline becomes ".Ċ", not "." + "Ċ"
        ids_dot_nl = encode_gguf_prompt(meta, "a.\nb")
        self.assertIn(id_dot_nl, ids_dot_nl)

        # 2. Two spaces: "a  b" -> "a", " ", " b"
        ids_spaces = encode_gguf_prompt(meta, "a  b")
        self.assertEqual([tokens[i] for i in ids_spaces], ["a", b2u[32], b2u[32] + "b"])
        self.assertIn(id_sp_b, ids_spaces)

        # 3. "foo.bar" keeps ".bar" together
        ids_foobar = encode_gguf_prompt(meta, "f.bar")
        self.assertEqual(ids_foobar[-1], id_dot_bar)

        # 4. Indented code: 4 spaces before 'x' splits into 3 spaces ("ĠĠĠ") + " x" ("Ġx")
        ids_indent = encode_gguf_prompt(meta, "\n    x")
        self.assertEqual(ids_indent[-2:], [id_sp3, id_sp_x])

        # 5. Numbers split into single \p{N} digits (so "12" never merges into "12"!)
        ids_num = encode_gguf_prompt(meta, "https://a/b?x=12")
        self.assertNotIn(id_12_unsplit, ids_num)

        # 6. Both token_type=3 (<|im_start|>, <|im_end|>) and token_type=4 (<tool_call>) are matched intact,
        #    and decode_gguf_tokens strips control/EOS (<|im_end|>) while keeping <tool_call>.
        tool_prompt = "<|im_start|>a<tool_call>1</tool_call><|im_end|>"
        ids_tool = encode_gguf_prompt(meta, tool_prompt)
        self.assertIn(id_im_start, ids_tool)
        self.assertIn(id_tool_open, ids_tool)
        self.assertIn(id_tool_close, ids_tool)
        self.assertIn(id_im_end, ids_tool)
        decoded = decode_gguf_tokens(meta, [id_tool_open, tokens.index("a"), id_tool_close, id_im_end])
        self.assertEqual(decoded, "<tool_call>a</tool_call>")

        # 7. Tokenizer metadata allow-list refuses unapplied settings
        for bad_patch in (
            {"tokenizer.ggml.pre": "deepseek-r1-qwen"},
            {"tokenizer.ggml.model": "llama"},
            {"tokenizer.ggml.add_bos_token": True},
            {"tokenizer.ggml.scores": [0.0] * len(tokens)},
        ):
            with self.assertRaises(ValueError):
                validate_tokenizer_metadata({**meta, **bad_patch}, require_bpe=False)

        # 8. Missing epsilon, context_length, rope_base, eos_token_id, or non-multiple-of-4 head_dim/inner refused
        base_arch_meta = {
            "general.architecture": "qwen2",
            "qwen2.block_count": 1,
            "qwen2.embedding_length": 64,
            "qwen2.feed_forward_length": 128,
            "qwen2.attention.head_count": 4,
            "qwen2.attention.head_count_kv": 2,
            "qwen2.context_length": 64,
            "qwen2.rope.freq_base": 1000000.0,
            "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
            "tokenizer.ggml.eos_token_id": 2,
        }
        emb_t = {"token_embd.weight": Tensor("token_embd.weight", 0, (64, 16), 64, 64 * 16 * 4)}
        self.assertEqual(extract_architecture(base_arch_meta, emb_t)["eos_token_id"], 2)
        for missing_key in (
            "qwen2.context_length",
            "qwen2.rope.freq_base",
            "qwen2.attention.layer_norm_rms_epsilon",
            "tokenizer.ggml.eos_token_id",
        ):
            trimmed = dict(base_arch_meta)
            del trimmed[missing_key]
            with self.assertRaises(ValueError):
                extract_architecture(trimmed, emb_t)

        # head_dim = 64 / 32 = 2 (not multiple of 4) and inner = 130 (not multiple of 4) must be refused
        with self.assertRaises(ValueError):
            extract_architecture({**base_arch_meta, "qwen2.attention.head_count": 32}, emb_t)
        with self.assertRaises(ValueError):
            extract_architecture({**base_arch_meta, "qwen2.feed_forward_length": 130}, emb_t)

    def test_tampered_onnx_ordinary_onnx_docstring_and_chunked_fetch_json_errors(self):
        import onnx
        from onnx import TensorProto as T, helper as h
        import sys
        from aim_lang.weights.bind import load_bound_gguf

        root_aim = Path(__file__).resolve().parents[1] / "aim.py"
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            gguf_path = d / "tiny.gguf"
            build_synthetic_qwen_gguf(gguf_path)
            bind_gguf(gguf_path)
            aim_path = gguf_path.with_suffix(".aim")
            subprocess.run(
                [sys.executable, str(root_aim), "build", str(aim_path)],
                capture_output=True,
                encoding="utf-8",
                timeout=30,
                check=True,
            )
            onnx_path = aim_path.with_suffix(".onnx")

            # 1. Tamper with rope_base in built .onnx -> load_bound_gguf must reject it!
            tampered_model = onnx.load_model_from_string(onnx_path.read_bytes())
            for prop in tampered_model.metadata_props:
                if prop.key == "gguf.rope_base":
                    prop.value = "10000.0"
            tampered_path = d / "tampered.onnx"
            tampered_path.write_bytes(tampered_model.SerializeToString())
            with self.assertRaisesRegex(ValueError, "nie zgadza się"):
                load_bound_gguf(tampered_path)

            # 2. Ordinary ONNX network containing 'domain "aim.gguf" 1' in doc_string must still run normally!
            x_in = h.make_tensor_value_info("x", T.FLOAT, [1, 2])
            y_out = h.make_tensor_value_info("y", T.FLOAT, [1, 2])
            node = h.make_node("Relu", ["x"], ["y"])
            graph = h.make_graph([node], "PlainNet", [x_in], [y_out], doc_string='mentions domain "aim.gguf" 1')
            plain = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
            plain.doc_string = 'Note about aim.gguf in doc_string'
            plain_path = d / "plain.onnx"
            plain_path.write_bytes(plain.SerializeToString())
            plain_run = subprocess.run(
                [sys.executable, str(root_aim), "run", str(plain_path), "--tensor", "[[-1.5, 2.5]]", "--json"],
                capture_output=True,
                encoding="utf-8",
                timeout=30,
                check=True,
            )
            self.assertEqual(json.loads(plain_run.stdout)["output"], [[0.0, 2.5]])

            # 3. Interrupted HTTP chunked download & URL with spaces return clean JSON errors (code 2, no traceback)
            class BadChunkHandler(BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    # Claim a 0x1000-byte chunk, send only 8 bytes, then drop connection -> IncompleteRead!
                    self.wfile.write(b"1000\r\nGGUF\x03\x00\x00\x00")
                    self.wfile.flush()

                def log_message(self, *args):
                    pass

            srv = HTTPServer(("127.0.0.1", 0), BadChunkHandler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                for bad_url, out_name in (
                    (f"http://127.0.0.1:{srv.server_port}/broken_chunk.gguf", "chunk_fail.gguf"),
                    (f"http://127.0.0.1:{srv.server_port}/bad space.gguf", "space_fail.gguf"),
                ):
                    out_f = d / out_name
                    proc = subprocess.run(
                        [sys.executable, str(root_aim), "gguf", "fetch", bad_url, "-o", str(out_f), "--json"],
                        capture_output=True,
                        encoding="utf-8",
                        timeout=30,
                    )
                    self.assertEqual(proc.returncode, 2)
                    self.assertEqual(proc.stderr, "")
                    err_json = json.loads(proc.stdout)
                    self.assertFalse(err_json["ok"])
                    self.assertTrue(err_json["error"])
                    self.assertFalse(out_f.exists())
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()

