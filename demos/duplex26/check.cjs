"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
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

function makeNoEosHeadF32(dim, vocab) {
  // Guarantees at least 16 normal word tokens (rows 3..34) have strictly positive logits > logit[2] === 0,
  // so top-16 sampling never terminates early on <|im_end|> (token 2) during barge-in abort tests.
  const buf = Buffer.alloc(vocab * dim * 4);
  for (let k = 0; k < 16; k++) {
    const posRow = 3 + k;
    const negRow = 19 + k;
    for (let i = 0; i < dim; i++) {
      const w = 8.0 * Math.cos((i + 1) * (k + 1) * 0.41) + (i % 16 === k ? 12.0 : 0.0);
      buf.writeFloatLE(w, (posRow * dim + i) * 4);
      buf.writeFloatLE(-w, (negRow * dim + i) * 4);
    }
  }
  for (const r of [0, 1, 35]) {
    if (r < vocab) {
      for (let i = 0; i < dim; i++) buf.writeFloatLE(-5.0, (r * dim + i) * 4);
    }
  }
  // Row 2 (<|im_end|>) remains 0.0 -> strictly below the 16 positive paired rows.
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
    for (let j = 0; j < 128; j++) buf[base + 16 + j] = (j * 13 + b + seed) & 0xff;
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

function buildSyntheticGgufBuffer(opts = {}) {
  const arch = opts.arch || "qwen2";
  const layers = opts.layers || 2;
  const dim = opts.dim || 256;
  const inner = opts.inner || 256;
  const heads = opts.heads || 4;
  const kvHeads = opts.kvHeads || 4;
  const contextLen = opts.contextLength || 160;
  const badKType = opts.badKType || null;
  const suppressEos = opts.suppressEos !== false;

  const tokens = [
    " ", "Tatry", "<|im_end|>", "<|im_start|>", "user", "assistant", "system", "\n",
    "Cześć", "są", "piękne", "!", "Polska", "góry", "echo", "ok",
    "kawa", "herbata", "rozmowa", "głos", "szlak", "dolina", "szczyt", "śnieg",
    "wiatr", "słońce", "potok", "las", "schronisko", "widok", "droga", "czas",
    "dzień", "dobry", "tak", "nie"
  ];
  const vocab = tokens.length; // 36 tokens
  const tokTypes = tokens.map((_, idx) => (idx === 2 || idx === 3 ? 3 : 1));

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
  kvStr("general.architecture", arch);
  kvU32("general.alignment", 32);
  kvU32(arch + ".block_count", layers);
  kvU32(arch + ".embedding_length", dim);
  kvU32(arch + ".feed_forward_length", inner);
  kvU32(arch + ".attention.head_count", heads);
  kvU32(arch + ".attention.head_count_kv", kvHeads);
  kvU32(arch + ".context_length", contextLen);
  kvF32(arch + ".rope.freq_base", 1000000.0);
  kvF32(arch + ".attention.layer_norm_rms_epsilon", 1e-6);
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
    if (l === 0 && badKType !== null) {
      addT(p + "attn_k.weight", badKType, [dim, dim], Buffer.alloc((dim * dim / 32) * 22));
    } else {
      addT(p + "attn_k.weight", 2, [dim, dim], makeQ40Tensor(dim * dim, 5 + l));
    }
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
  if (suppressEos) {
    addT("output.weight", 0, [dim, vocab], makeNoEosHeadF32(dim, vocab));
  } else {
    addT("output.weight", 14, [dim, vocab], makeQ6KTensor(vocab * dim, 31));
  }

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

function startFixtureServer(fixtures) {
  return new Promise((resolveServer, rejectServer) => {
    const srv = http.createServer((req, res) => {
      res.setHeader("Access-Control-Allow-Origin", "*");
      res.setHeader("Cache-Control", "no-store");
      if (req.url === "/truncated.gguf") {
        const full = fixtures.valid;
        const cut = Math.floor(full.length * 0.55);
        res.writeHead(200, {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(full.length)
        });
        res.write(full.subarray(0, cut), () => {
          setTimeout(() => req.socket.destroy(), 15);
        });
        return;
      }
      const map = {
        "/valid_qwen2.gguf": fixtures.valid,
        "/bad_llama.gguf": fixtures.badLlama,
        "/bad_q5_0.gguf": fixtures.badQ50
      };
      const body = map[req.url];
      if (!body) {
        res.writeHead(404);
        res.end("not found");
        return;
      }
      res.writeHead(200, {
        "Content-Type": "application/octet-stream",
        "Content-Length": String(body.length)
      });
      res.end(body);
    });
    srv.on("error", rejectServer);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      resolveServer({server: srv, baseUrl: `http://127.0.0.1:${addr.port}`});
    });
  });
}

async function check(browser, baseUrl, fixtures) {
  const options = {};
  const chrome = "C:/Program Files/Google/Chrome/Application/chrome.exe";
  if (browser === chromium && !fs.existsSync(chromium.executablePath()) && fs.existsSync(chrome)) {
    options.executablePath = chrome;
  }
  const instance = await browser.launch(options);
  try {
    const context = await instance.newContext({viewport: {width: 1150, height: 900}});
    await context.addInitScript(() => {
      const rig = {
        rms: 0.01,
        sr: null,
        results: [],
        emitInterim(index, transcript) {
          if (!this.sr || !this.sr.onresult) return;
          this.results[index] = Object.assign([{transcript}], {isFinal: false});
          this.sr.onresult({resultIndex: index, results: this.results});
        },
        emitFinal(index, transcript) {
          if (!this.sr || !this.sr.onresult) return;
          this.results[index] = Object.assign([{transcript}], {isFinal: true});
          this.sr.onresult({resultIndex: index, results: this.results});
        }
      };
      window.__micTestRig = rig;
      if (!navigator.mediaDevices) navigator.mediaDevices = {};
      navigator.mediaDevices.getUserMedia = async () => ({
        getTracks: () => [{stop() {}}]
      });
      window.AudioContext = class MockAudioContext {
        createMediaStreamSource() {
          return {connect() {}};
        }
        createAnalyser() {
          return {
            fftSize: 512,
            getFloatTimeDomainData(arr) {
              arr.fill(rig.rms);
            }
          };
        }
        async close() {}
      };
      window.SpeechRecognition = class MockSpeechRecognition {
        constructor() {
          this.lang = "pl-PL";
          this.continuous = false;
          this.interimResults = false;
          this.onresult = null;
          this.onend = null;
          rig.sr = this;
          rig.results = [];
        }
        start() {}
        stop() {}
      };
    });

    const page = await context.newPage();
    page.setDefaultTimeout(20000);
    await context.setOffline(true);

    const problems = [];
    page.on("pageerror", e => problems.push("pageerror: " + e.message));
    page.on("request", r => {
      const u = r.url();
      if (u !== file && !u.startsWith(baseUrl + "/") && !/^(data:|blob:)/.test(u)) {
        problems.push("unexpected request: " + u);
      }
    });

    // 1. Offline startup Wasm verification, preset sanity, and visible microphone privacy disclosure.
    await page.goto(file);
    assert.equal(await page.evaluate(() => document.documentElement.dataset.ready), "128");
    assert.match(await page.locator("#wasmBadge").textContent(), /128\/128/);

    assert.equal(await page.locator("#micPrivacyNote").isVisible(), true);
    const privacyText = await page.locator("#micPrivacyNote").textContent();
    assert.match(privacyText, /WebAssembly/);
    assert.match(privacyText, /Web Speech API/);

    const presetValues = await page.locator("#presetSelect option").evaluateAll(opts => opts.map(o => o.value));
    assert.ok(!presetValues.some(v => v.includes("0.5b-instruct-q4_k_m")), "0.5B Q4_K_M (with Q5_0) must not be offered");
    assert.ok(presetValues.some(v => v.includes("0.5b-instruct-q8_0")), "0.5B Q8_0 preset must be present");

    // 2. Verify audio.aim Wasm full-duplex VAD state machine (cough rejection vs 200 ms barge-in + turn commit).
    const vadReport = await page.evaluate(() => {
      const {runAudioFrame, audioState} = window.aimDuplex;
      Object.assign(audioState, {noiseFloor: 8, phase: 0, speechMs: 0, silenceMs: 0, interrupted: 0, turnHadBargeIn: 0});
      const coughActions = [];
      for (let i = 0; i < 5; i++) coughActions.push(runAudioFrame(62, true)[0]);
      const afterCough = runAudioFrame(8, true)[0];

      const bargeActions = [];
      for (let i = 0; i < 8; i++) bargeActions.push(runAudioFrame(66, true)[0]);

      runAudioFrame(66, false);
      const breathActions = [];
      for (let i = 0; i < 6; i++) breathActions.push(runAudioFrame(6, false)[0]);
      let endAction = 0;
      for (let i = 0; i < 20; i++) endAction = runAudioFrame(6, false)[0];
      return {coughActions, afterCough, bargeActions, breathActions, endAction};
    });
    assert.deepEqual(vadReport.coughActions, [6, 6, 6, 6, 6]);
    assert.equal(vadReport.afterCough, 4);
    assert.deepEqual(vadReport.bargeActions, [6, 6, 6, 6, 6, 6, 6, 7]);
    assert.deepEqual(vadReport.breathActions, [1, 1, 1, 1, 1, 1]);
    assert.equal(vadReport.endAction, 3);

    // 3. Verify turn.aim Wasm gate on short Polish replies ("kawę", "herbatę poproszę", "stop", "7"),
    //    glued echo + barge-in, pure echo rejection, and untruncated >320-byte Polish UTF-8 input.
    const longPolish = (
      "Rozbudowana wypowiedź po polsku z pełnymi znakami diakrytycznymi ąćęłńóśźż ĄĆĘŁŃÓŚŹŻ: " +
      "chciałbym dokładnie omówić architekturę strumieniowego dekodera transformera działającego " +
      "w czystym WebAssembly SIMD128 bez kart graficznych i bez utraty ani jednego znaku na końcu zdania, " +
      "nawet kiedy wiadomość przekracza trzysta pięćdziesiąt bajtów UTF-8!"
    );
    assert.ok(Buffer.byteLength(longPolish, "utf8") > 340);

    const echoReport = await page.evaluate(longMsg => {
      const {runTurnGate} = window.aimDuplex;
      const tts = "Gdy twój głos zabrzmi, przerywam w mniej niż ćwierć sekundy.";
      const coffeeTts = "Kawę czy herbatę podać?";
      return {
        glued: runTurnGate("gdy twój głos No mówię coś innego, poleć Tatry", tts, {fromMic: true, aiSpeaking: true, hadBargeIn: true}),
        prefixEcho: runTurnGate("Gdy twój głos zabrzmi, przerywam", tts, {fromMic: true, aiSpeaking: true, hadBargeIn: false}),
        garbledEcho: runTurnGate("chyba przerywam w mniej niż ćwierć sekundy", tts, {fromMic: true, aiSpeaking: true, hadBargeIn: false}),
        postTtsKawe: runTurnGate("kawę", coffeeTts, {fromMic: true, aiSpeaking: false, hadBargeIn: false}),
        bargeKawe: runTurnGate("kawę", coffeeTts, {fromMic: true, aiSpeaking: true, hadBargeIn: true}),
        bargeKawePoprosze: runTurnGate("kawę poproszę", coffeeTts, {fromMic: true, aiSpeaking: true, hadBargeIn: true}),
        bargeHerbate: runTurnGate("herbatę poproszę", coffeeTts, {fromMic: true, aiSpeaking: true, hadBargeIn: true}),
        bargeStop: runTurnGate("stop", "Stopniowo omawiamy kolejne kroki.", {fromMic: true, aiSpeaking: true, hadBargeIn: true}),
        spokenDigit7: runTurnGate("7", "Podaj cyfrę, np. 7.", {fromMic: true, aiSpeaking: false, hadBargeIn: false}),
        typedDigit7DuringTts: runTurnGate("7", "7 razy 8 to 56.", {fromMic: false, aiSpeaking: true, hadBargeIn: false}),
        longUntruncated: runTurnGate(longMsg, "", {fromMic: false, aiSpeaking: false, hadBargeIn: false}),
        longAfterGluedPrefix: runTurnGate("gdy twój głos " + longMsg, tts, {fromMic: true, aiSpeaking: true, hadBargeIn: true})
      };
    }, longPolish);

    assert.equal(echoReport.glued.action, 1);
    assert.equal(echoReport.glued.cleaned, "No mówię coś innego, poleć Tatry");
    assert.equal(echoReport.prefixEcho.action, 0);
    assert.equal(echoReport.garbledEcho.action, 0);
    assert.ok(echoReport.garbledEcho.overlapPct >= 62);
    assert.equal(echoReport.postTtsKawe.action, 1);
    assert.equal(echoReport.postTtsKawe.cleaned, "kawę");
    assert.equal(echoReport.bargeKawe.action, 1);
    assert.equal(echoReport.bargeKawe.cleaned, "kawę");
    assert.equal(echoReport.bargeKawePoprosze.action, 1);
    assert.equal(echoReport.bargeKawePoprosze.cleaned, "kawę poproszę");
    assert.equal(echoReport.bargeHerbate.action, 1);
    assert.equal(echoReport.bargeHerbate.cleaned, "herbatę poproszę");
    assert.equal(echoReport.bargeStop.action, 1);
    assert.equal(echoReport.bargeStop.cleaned, "stop");
    assert.equal(echoReport.spokenDigit7.action, 1);
    assert.equal(echoReport.spokenDigit7.cleaned, "7");
    assert.equal(echoReport.typedDigit7DuringTts.action, 1);
    assert.equal(echoReport.typedDigit7DuringTts.cleaned, "7");
    assert.equal(echoReport.longUntruncated.action, 1);
    assert.equal(echoReport.longUntruncated.cleaned, longPolish);
    assert.ok(!echoReport.longUntruncated.cleaned.includes("\ufffd"));
    assert.equal(echoReport.longAfterGluedPrefix.action, 1);
    assert.equal(echoReport.longAfterGluedPrefix.cleaned, longPolish);

    // 4. Enable loopback network to test HTTP URL loading, truncated Content-Length rejection,
    //    and unsupported GGUF architecture / tensor quantization rejection.
    await context.setOffline(false);
    await page.click("#clearCacheBtn");

    // 4a. Truncated HTTP stream wrt Content-Length must fail cleanly and not poison OPFS cache.
    await page.fill("#modelUrl", baseUrl + "/truncated.gguf");
    await page.click("#loadUrlBtn");
    await page.locator('#modelBadge[data-state="err"]').waitFor();
    assert.match(await page.locator("#progressText").textContent(), /Przerwano pobieranie GGUF|Ucięty/);

    // 4b. Unsupported architecture ("llama") must be rejected before touching Wasm.
    await page.fill("#modelUrl", baseUrl + "/bad_llama.gguf");
    await page.click("#loadUrlBtn");
    await page.waitForFunction(() =>
      document.getElementById("modelBadge").dataset.state === "err" &&
      /Nieobsługiwana architektura GGUF 'llama'/.test(document.getElementById("progressText").textContent)
    );

    // 4c. Unsupported GGML quantization type (Q5_0 = 6) must be rejected cleanly.
    await page.fill("#modelUrl", baseUrl + "/bad_q5_0.gguf");
    await page.click("#loadUrlBtn");
    await page.waitForFunction(() =>
      document.getElementById("modelBadge").dataset.state === "err" &&
      /Nieobsługiwany typ kwantyzacji GGML \(kod 6\)/.test(document.getElementById("progressText").textContent)
    );

    // 4d. Valid HTTP URL download into OPFS + Wasm SIMD128 engine.
    await page.fill("#modelUrl", baseUrl + "/valid_qwen2.gguf");
    await page.click("#loadUrlBtn");
    await page.locator('#modelBadge[data-state="ok"]').waitFor();
    assert.match(await page.locator("#modelBadge").textContent(), /qwen2 · 2 warstw · 27 tensorów/);

    const aimCode = await page.locator("#dynamicAimSource").textContent();
    assert.match(aimCode, /opset 17 ir 8 multi/);
    assert.match(aimCode, /domain "aim\.gguf" 1/);
    assert.match(aimCode, /aim\.gguf\.TransformerBlock\(/);
    assert.match(aimCode, /aim\.gguf\.Head\(/);

    // 5. Verify live mid-generation barge-in abort stops the Web Worker early (< 56 tokens)
    //    and allows the interrupting utterance to complete cleanly.
    await page.fill("#chatInput", "Opowiedz długą historię o Tatrach");
    await page.click("#sendBtn");
    await page.waitForFunction(() => {
      const firstAi = document.querySelector('.msg.ai[data-gen-state="streaming"]');
      return firstAi && Number(firstAi.dataset.tokens || 0) >= 2;
    });

    await page.fill("#chatInput", "Przerywam w połowie zdania");
    await page.click("#sendBtn");
    await page.waitForFunction(() => {
      const bubbles = document.querySelectorAll(".msg.ai");
      return (
        bubbles.length >= 2 &&
        bubbles[0].dataset.workerAborted === "1" &&
        bubbles[1].dataset.genState === "done"
      );
    });

    const bargeStats = await page.evaluate(() => {
      const bubbles = Array.from(document.querySelectorAll(".msg.ai"));
      return {
        firstState: bubbles[0].dataset.genState,
        firstWorkerAborted: bubbles[0].dataset.workerAborted,
        firstWorkerTokens: Number(bubbles[0].dataset.workerTokens),
        secondState: bubbles[1].dataset.genState,
        secondTokens: Number(bubbles[1].dataset.tokens)
      };
    });
    assert.equal(bargeStats.firstState, "aborted");
    assert.equal(bargeStats.firstWorkerAborted, "1");
    assert.ok(
      bargeStats.firstWorkerTokens >= 1 && bargeStats.firstWorkerTokens < 56,
      `Expected worker to abort before 56 tokens, got ${bargeStats.firstWorkerTokens}`
    );
    assert.equal(bargeStats.secondState, "done");
    assert.equal(bargeStats.secondTokens, 56);

    // 6. Verify mocked Full-Duplex microphone (WebAudio 25 ms VAD commit + late SpeechRecognition isFinal deduplication).
    const userCountBeforeMic = await page.locator(".msg.user").count();
    await page.click("#micBtn");
    assert.match(await page.locator("#micBtn").textContent(), /Wyłącz mikrofon/);

    await page.evaluate(() => {
      window.aimDuplex.audioState.phase = 0;
      window.aimDuplex.audioState.speechMs = 0;
      window.aimDuplex.audioState.silenceMs = 0;
      window.aimDuplex.audioState.turnHadBargeIn = 0;
      window.__micTestRig.rms = 0.16; // energy ~67 > threshold 22
      window.__micTestRig.emitInterim(0, "kawę poproszę");
    });
    await page.waitForTimeout(140);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.01; // silence -> reaches 650 ms COMMIT_TURN (3)
    });
    await page.waitForFunction(
      expected => document.querySelectorAll(".msg.user").length === expected,
      userCountBeforeMic + 1
    );

    // Deliver late isFinal for the exact same SpeechRecognition result index 0 -> must NOT duplicate!
    await page.evaluate(() => {
      window.__micTestRig.emitFinal(0, "Kawę poproszę.");
    });
    await page.waitForTimeout(150);
    assert.equal(await page.locator(".msg.user").count(), userCountBeforeMic + 1);
    const lastUserText = await page.locator(".msg.user").last().locator("div").first().textContent();
    assert.equal(lastUserText, "kawę poproszę");
    await page.waitForFunction(() => {
      const bubbles = document.querySelectorAll(".msg.ai");
      return bubbles.length >= 3 && bubbles[bubbles.length - 1].dataset.genState === "done";
    });
    await page.click("#micBtn");
    assert.match(await page.locator("#micBtn").textContent(), /Włącz mikrofon/);

    // 7. Verify context window wrap-around past maxSeq (context_length = 44) across consecutive turns without -2 errors.
    await page.locator("#ggufFile").setInputFiles({
      name: "short_ctx_qwen2.gguf",
      mimeType: "application/octet-stream",
      buffer: fixtures.shortCtx
    });
    await page.waitForFunction(() =>
      document.getElementById("modelBadge").dataset.state === "ok" &&
      /qwen2 · 1 warstw · 15 tensorów/.test(document.getElementById("modelBadge").textContent)
    );

    const aiBeforeWrap = await page.locator(".msg.ai").count();
    for (let turnIdx = 1; turnIdx <= 3; turnIdx++) {
      await page.fill("#chatInput", "Krótka tura numer " + turnIdx + " w małym oknie kontekstu");
      await page.click("#sendBtn");
      await page.waitForFunction(
        expectedCount => {
          const list = document.querySelectorAll(".msg.ai");
          return list.length === expectedCount && list[list.length - 1].dataset.genState === "done";
        },
        aiBeforeWrap + turnIdx
      );
    }
    const wrapResetSeen = await page.evaluate(startIdx => {
      const list = Array.from(document.querySelectorAll(".msg.ai")).slice(startIdx);
      return list.some(el => el.dataset.kvReset === "1");
    }, aiBeforeWrap);
    assert.equal(wrapResetSeen, true, "Expected KV cache wrap-around reset when exceeding context_length=44");

    // 8. Verify responsive layout across desktop, tablet, and narrow mobile widths.
    for (const width of [1150, 770, 390, 320]) {
      await page.setViewportSize({width, height: 900});
      assert.ok(
        await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
        "Viewport overflow at width " + width
      );
    }

    await page.click("#clearCacheBtn");
    assert.deepEqual(problems, []);
    console.log(
      browser.name(),
      "128/128 probes, privacy note, VAD, turn gate (>340B UTF-8 & short replies), URL+truncation+validation, live barge-in abort, mic dedup, maxSeq wrap, 4 widths OK"
    );
  } finally {
    await instance.close();
  }
}

(async () => {
  const fixtures = {
    valid: buildSyntheticGgufBuffer({layers: 2, contextLength: 384, suppressEos: true}),
    shortCtx: buildSyntheticGgufBuffer({layers: 1, contextLength: 44, suppressEos: true}),
    badLlama: buildSyntheticGgufBuffer({arch: "llama", layers: 1}),
    badQ50: buildSyntheticGgufBuffer({layers: 1, badKType: 6})
  };
  const {server, baseUrl} = await startFixtureServer(fixtures);
  try {
    await check(chromium, baseUrl, fixtures);
    await check(firefox, baseUrl, fixtures);
  } finally {
    server.close();
  }
})().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
