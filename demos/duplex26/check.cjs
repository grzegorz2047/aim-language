"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {resolve} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium, firefox} = require("../../site/node_modules/playwright");

if (!process.argv[2]) throw new Error("Usage: node demos/duplex26/check.cjs <path-to-duplex26.html>");
const file = pathToFileURL(resolve(process.argv[2])).href;

function packStr(s) {
  const raw = Buffer.from(s, "utf8");
  const hdr = Buffer.alloc(8);
  hdr.writeBigUInt64LE(BigInt(raw.length), 0);
  return Buffer.concat([hdr, raw]);
}

function floatToHalf(val) {
  const f32 = new Float32Array([val]);
  const bits = new Uint32Array(f32.buffer)[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xff) - 127 + 15;
  const mant = (bits >>> 13) & 0x03ff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | mant;
}

function makeF32Tensor(count, seed) {
  const buf = Buffer.alloc(count * 4);
  for (let i = 0; i < count; i++) {
    const v = 0.5 + (((i * 73 + seed) % 29) / 58.0);
    buf.writeFloatLE(v, i * 4);
  }
  return buf;
}

function makeQ40Tensor(count, seed) {
  const blocks = count / 32;
  const buf = Buffer.alloc(blocks * 18);
  const dHalf = floatToHalf(0.02);
  for (let b = 0; b < blocks; b++) {
    const base = b * 18;
    buf.writeUInt16LE(dHalf, base);
    for (let j = 0; j < 16; j++) {
      const lo = (b + j + seed) % 16;
      const hi = (b * 3 + j + seed) % 16;
      buf[base + 2 + j] = lo | (hi << 4);
    }
  }
  return buf;
}

function makeQ4KTensor(count, seed) {
  const blocks = count / 256;
  const buf = Buffer.alloc(blocks * 144);
  const dHalf = floatToHalf(0.015);
  const dmHalf = floatToHalf(0.005);
  for (let b = 0; b < blocks; b++) {
    const base = b * 144;
    buf.writeUInt16LE(dHalf, base);
    buf.writeUInt16LE(dmHalf, base + 2);
    for (let j = 0; j < 12; j++) buf[base + 4 + j] = (j * 7 + b + seed) & 0x3f;
    for (let j = 0; j < 128; j++) buf[base + 16 + j] = ((j * 13 + b + seed) & 0xff);
  }
  return buf;
}

function makeQ6KTensor(count, seed) {
  const blocks = count / 256;
  const buf = Buffer.alloc(blocks * 210);
  const dHalf = floatToHalf(0.012);
  for (let b = 0; b < blocks; b++) {
    const base = b * 210;
    for (let j = 0; j < 192; j++) buf[base + j] = (j * 11 + b + seed) & 0xff;
    for (let j = 0; j < 16; j++) buf.writeInt8(((j + b + seed) % 7) - 3, base + 192 + j);
    buf.writeUInt16LE(dHalf, base + 208);
  }
  return buf;
}

function buildSyntheticGgufBuffer() {
  // 2-layer qwen2 model (dim=256, inner=256, heads=4, kv_heads=4, vocab=16) exercising F32, Q4_0, Q4_K, and Q6_K.
  const layers = 2, dim = 256, inner = 256, heads = 4, kvHeads = 4, vocab = 16;
  const tokens = [
    " ", "Tatry", "<|im_end|>", "<|im_start|>", "user", "assistant", "system", "\n",
    "Cześć", "są", "piękne", "!", "Polska", "góry", "echo", "ok"
  ];
  const tokTypes = [1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];

  const kvs = [];
  const kvStr = (k, v) => {
    const t = Buffer.alloc(4); t.writeUInt32LE(8, 0);
    kvs.push(Buffer.concat([packStr(k), t, packStr(v)]));
  };
  const kvU32 = (k, v) => {
    const b = Buffer.alloc(8); b.writeUInt32LE(4, 0); b.writeUInt32LE(v, 4);
    kvs.push(Buffer.concat([packStr(k), b]));
  };
  const kvF32 = (k, v) => {
    const b = Buffer.alloc(8); b.writeUInt32LE(6, 0); b.writeFloatLE(v, 4);
    kvs.push(Buffer.concat([packStr(k), b]));
  };
  kvStr("general.architecture", "qwen2");
  kvU32("general.alignment", 32);
  kvU32("qwen2.block_count", layers);
  kvU32("qwen2.embedding_length", dim);
  kvU32("qwen2.feed_forward_length", inner);
  kvU32("qwen2.attention.head_count", heads);
  kvU32("qwen2.attention.head_count_kv", kvHeads);
  kvU32("qwen2.context_length", 64);
  kvF32("qwen2.rope.freq_base", 1000000.0);
  kvF32("qwen2.attention.layer_norm_rms_epsilon", 1e-6);
  kvU32("tokenizer.ggml.eos_token_id", 2);

  const strArrHdr = Buffer.alloc(16);
  strArrHdr.writeUInt32LE(9, 0);
  strArrHdr.writeUInt32LE(8, 4);
  strArrHdr.writeBigUInt64LE(BigInt(tokens.length), 8);
  kvs.push(Buffer.concat([packStr("tokenizer.ggml.tokens"), strArrHdr, ...tokens.map(packStr)]));

  const typeArrHdr = Buffer.alloc(16);
  typeArrHdr.writeUInt32LE(9, 0);
  typeArrHdr.writeUInt32LE(5, 4);
  typeArrHdr.writeBigUInt64LE(BigInt(tokTypes.length), 8);
  const typeBody = Buffer.alloc(tokTypes.length * 4);
  tokTypes.forEach((v, idx) => typeBody.writeInt32LE(v, idx * 4));
  kvs.push(Buffer.concat([packStr("tokenizer.ggml.token_type"), typeArrHdr, typeBody]));

  const tensors = [];
  const addT = (name, typ, shape, data) => tensors.push({name, typ, shape, data});
  addT("token_embd.weight", 12, [dim, vocab], makeQ4KTensor(vocab * dim, 1));
  for (let l = 0; l < layers; l++) {
    const p = `blk.${l}.`;
    addT(p + "attn_norm.weight", 0, [dim], makeF32Tensor(dim, 2 + l));
    addT(p + "attn_q.weight", 12, [dim, dim], makeQ4KTensor(dim * dim, 3 + l));
    addT(p + "attn_q.bias", 0, [dim], makeF32Tensor(dim, 4 + l));
    addT(p + "attn_k.weight", 2, [dim, dim], makeQ40Tensor(dim * dim, 5 + l));
    addT(p + "attn_k.bias", 0, [dim], makeF32Tensor(dim, 6 + l));
    addT(p + "attn_v.weight", 14, [dim, dim], makeQ6KTensor(dim * dim, 7 + l));
    addT(p + "attn_v.bias", 0, [dim], makeF32Tensor(dim, 8 + l));
    addT(p + "attn_output.weight", 12, [dim, dim], makeQ4KTensor(dim * dim, 9 + l));
    addT(p + "ffn_norm.weight", 0, [dim], makeF32Tensor(dim, 10 + l));
    addT(p + "ffn_gate.weight", 12, [dim, inner], makeQ4KTensor(dim * inner, 11 + l));
    addT(p + "ffn_up.weight", 2, [dim, inner], makeQ40Tensor(dim * inner, 12 + l));
    addT(p + "ffn_down.weight", 14, [inner, dim], makeQ6KTensor(inner * dim, 13 + l));
  }
  addT("output_norm.weight", 0, [dim], makeF32Tensor(dim, 30));
  addT("output.weight", 14, [dim, vocab], makeQ6KTensor(vocab * dim, 31));

  const infos = [];
  const payloads = [];
  let relOffset = 0;
  for (const t of tensors) {
    const pad = (32 - (t.data.length % 32)) % 32;
    const padded = pad ? Buffer.concat([t.data, Buffer.alloc(pad)]) : t.data;
    const metaBuf = Buffer.alloc(4 + t.shape.length * 8 + 12);
    metaBuf.writeUInt32LE(t.shape.length, 0);
    t.shape.forEach((d, idx) => metaBuf.writeBigUInt64LE(BigInt(d), 4 + idx * 8));
    const tailOff = 4 + t.shape.length * 8;
    metaBuf.writeUInt32LE(t.typ, tailOff);
    metaBuf.writeBigUInt64LE(BigInt(relOffset), tailOff + 4);
    infos.push(Buffer.concat([packStr(t.name), metaBuf]));
    payloads.push(padded);
    relOffset += padded.length;
  }

  const hdr = Buffer.alloc(24);
  hdr.write("GGUF", 0, "utf8");
  hdr.writeUInt32LE(3, 4);
  hdr.writeBigUInt64LE(BigInt(tensors.length), 8);
  hdr.writeBigUInt64LE(BigInt(kvs.length), 16);
  const prefix = Buffer.concat([hdr, ...kvs, ...infos]);
  const prefixPad = (32 - (prefix.length % 32)) % 32;
  return Buffer.concat([prefix, Buffer.alloc(prefixPad), ...payloads]);
}

async function check(browser) {
  const options = {};
  const chrome = "C:/Program Files/Google/Chrome/Application/chrome.exe";
  if (browser === chromium && !fs.existsSync(chromium.executablePath()) && fs.existsSync(chrome)) {
    options.executablePath = chrome;
  }
  const instance = await browser.launch(options);
  try {
    const page = await instance.newPage({viewport: {width: 1150, height: 900}});
    page.setDefaultTimeout(15000);
    await page.context().setOffline(true);
    const problems = [];
    page.on("pageerror", e => problems.push(e.message));
    page.on("request", r => {
      if (r.url() !== file && !/^(data:|blob:)/.test(r.url())) problems.push(r.url());
    });

    await page.goto(file);
    assert.equal(await page.evaluate(() => document.documentElement.dataset.ready), "128");
    assert.match(await page.locator("#wasmBadge").textContent(), /128\/128/);

    // 1. Verify audio.aim Wasm full-duplex state machine (cough rejection vs 200 ms barge-in + turn commit).
    const vadReport = await page.evaluate(() => {
      const {runAudioFrame, audioState} = window.aimDuplex;
      Object.assign(audioState, {noiseFloor: 8, phase: 0, speechMs: 0, silenceMs: 0, interrupted: 0, turnHadBargeIn: 0});
      const coughActions = [];
      for (let i = 0; i < 5; i++) coughActions.push(runAudioFrame(62, true)[0]); // 125 ms < 200 ms
      const afterCough = runAudioFrame(8, true)[0];

      const bargeActions = [];
      for (let i = 0; i < 8; i++) bargeActions.push(runAudioFrame(66, true)[0]); // 200 ms >= 200 ms -> INTERRUPT_AI (7)

      runAudioFrame(66, false);
      const breathActions = [];
      for (let i = 0; i < 6; i++) breathActions.push(runAudioFrame(6, false)[0]); // 150 ms < 250 ms breath pause
      let endAction = 0;
      for (let i = 0; i < 20; i++) endAction = runAudioFrame(6, false)[0]; // reaches 650 ms -> COMMIT_TURN (3)
      return {coughActions, afterCough, bargeActions, breathActions, endAction};
    });
    assert.deepEqual(vadReport.coughActions, [6, 6, 6, 6, 6]);
    assert.equal(vadReport.afterCough, 4);
    assert.deepEqual(vadReport.bargeActions, [6, 6, 6, 6, 6, 6, 6, 7]);
    assert.deepEqual(vadReport.breathActions, [1, 1, 1, 1, 1, 1]);
    assert.equal(vadReport.endAction, 3);

    // 2. Verify turn.aim Wasm UTF-8 echo prefix trimming (trim_prefix) and pure echo rejection (overlap).
    const echoReport = await page.evaluate(() => {
      const {runTurnGate} = window.aimDuplex;
      const tts = "Gdy twój głos zabrzmi, przerywam w mniej niż ćwierć sekundy.";
      const glued = runTurnGate("gdy twój głos No mówię coś innego, poleć Tatry", tts);
      const prefixEcho = runTurnGate("Gdy twój głos zabrzmi, przerywam", tts);
      const garbledEcho = runTurnGate("chyba przerywam w mniej niż ćwierć sekundy", tts);
      const cleanSpeech = runTurnGate("Ile to jest siedem razy osiem?", "");
      return {glued, prefixEcho, garbledEcho, cleanSpeech};
    });
    assert.equal(echoReport.glued.action, 1);
    assert.equal(echoReport.glued.cleaned, "No mówię coś innego, poleć Tatry");
    assert.equal(echoReport.prefixEcho.action, 0);
    assert.equal(echoReport.prefixEcho.cleaned, "");
    assert.equal(echoReport.garbledEcho.action, 0);
    assert.ok(echoReport.garbledEcho.overlapPct >= 62);
    assert.equal(echoReport.cleanSpeech.action, 1);
    assert.equal(echoReport.cleanSpeech.cleaned, "Ile to jest siedem razy osiem?");

    // 3. Verify dynamic zero-hardcoding GGUF v3 import + live aim.gguf SIMD128 generation in Web Worker.
    const ggufBuffer = buildSyntheticGgufBuffer();
    await page.locator("#ggufFile").setInputFiles({
      name: "synthetic_qwen2_pl.gguf",
      mimeType: "application/octet-stream",
      buffer: ggufBuffer
    });
    await page.locator('#modelBadge[data-state="ok"]').waitFor();
    assert.match(await page.locator("#modelBadge").textContent(), /qwen2 · 2 warstw · 27 tensorów/);

    const aimCode = await page.locator("#dynamicAimSource").textContent();
    assert.match(aimCode, /opset 17 ir 8 multi/);
    assert.match(aimCode, /domain "aim\.gguf" 1/);
    assert.match(aimCode, /aim\.gguf\.TransformerBlock\(/);
    assert.match(aimCode, /aim\.gguf\.Head\(/);

    await page.fill("#chatInput", "Cześć");
    await page.click("#sendBtn");
    await page.waitForFunction(() => /^Wygenerowano \d+ tok/.test(document.getElementById("genStats").textContent));
    assert.ok((await page.locator(".msg.ai").count()) >= 1);

    // 4. Verify responsive layout across desktop, tablet, and narrow mobile widths.
    for (const width of [1150, 770, 390, 320]) {
      await page.setViewportSize({width, height: 900});
      assert.ok(
        await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
        "Viewport overflow at width " + width
      );
    }

    assert.deepEqual(problems, []);
    console.log(browser.name(), "128/128 startup probes, audio.aim VAD, turn.aim echo filter, dynamic aim.gguf SIMD128 worker, 4 widths, offline OK");
  } finally {
    await instance.close();
  }
}

(async () => {
  await check(chromium);
  await check(firefox);
})().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
