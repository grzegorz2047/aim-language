"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const {resolve} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium, firefox} = require("../../site/node_modules/playwright");

if (!process.argv[2]) throw new Error("Usage: node demos/duplex26/check.cjs <path-to-duplex26.html>");
const htmlPath = resolve(process.argv[2]);
const file = pathToFileURL(htmlPath).href;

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
  // Pair 17 normal Polish word rows (8..24) with their negatives (25..41) while keeping
  // row 2 (<|im_end|>) at 0.0 and rows 0, 1, 3..7 <= 0, so top-16 sampling always picks
  // space-separated Polish word tokens and never terminates early on <|im_end|>.
  const buf = Buffer.alloc(vocab * dim * 4);
  for (let k = 0; k < 17; k++) {
    const posRow = 8 + k;
    const negRow = 25 + k;
    if (negRow >= vocab) break;
    for (let i = 0; i < dim; i++) {
      const w = 8.0 * Math.cos((i + 1) * (k + 1) * 0.41) + (i % 17 === k ? 12.0 : 0.0);
      buf.writeFloatLE(w, (posRow * dim + i) * 4);
      buf.writeFloatLE(-w, (negRow * dim + i) * 4);
    }
  }
  // Row 2 (<|im_end|>) and control/framing rows 0..7 remain 0.0 -> strictly below >= 16 positive paired rows.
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
  const addBosToken = opts.addBosToken;
  const suppressEos = opts.suppressEos !== false;

  const tokens = [
    " ", " Tatry", "<|im_end|>", "<|im_start|>", "user", "assistant", "system", "\n",
    " Cześć", " są", " piękne", " bardzo", " Polska", " góry", " echo", " zawsze",
    " kawa", " herbata", " rozmowa", " głos", " szlak", " dolina", " szczyt", " śnieg", " potok",
    " wiatr", " słońce", " lasy", " schronisko", " widok", " droga", " czas", " dzień",
    " dobry", " szumią", " czyste", " blisko", " morze", " rzeka", " jezioro", " chmury", " polana"
  ];
  const vocab = tokens.length; // 42 tokens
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
  const kvBool = (k, v) => {
    const b = Buffer.alloc(5); b.writeUInt32LE(7, 0); b[4] = v ? 1 : 0;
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
  kvStr("tokenizer.ggml.model", "gpt2");
  kvStr("tokenizer.ggml.pre", "qwen2");
  if (addBosToken !== undefined) kvBool("tokenizer.ggml.add_bos_token", addBosToken);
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

function startFixtureServer(fixtures, htmlBytes) {
  return new Promise((resolveServer, rejectServer) => {
    const srv = http.createServer((req, res) => {
      res.setHeader("Access-Control-Allow-Origin", "*");
      res.setHeader("Cache-Control", "no-store");
      if (req.url === "/favicon.ico") {
        res.writeHead(204);
        res.end();
        return;
      }
      if (req.url === "/duplex26.html") {
        res.writeHead(200, {
          "Content-Type": "text/html; charset=utf-8",
          "Content-Length": String(htmlBytes.length)
        });
        res.end(htmlBytes);
        return;
      }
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
        "/dir_a/same.gguf": fixtures.valid,
        "/dir_b/same.gguf": fixtures.shortCtx,
        "/bad_llama.gguf": fixtures.badLlama,
        "/bad_q5_0.gguf": fixtures.badQ50,
        "/bad_bos.gguf": fixtures.badBos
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
      const synthQueue = [];
      const rig = {
        rms: 0.01,
        sr: null,
        results: [],
        openedTracks: 0,
        stoppedTracks: 0,
        spoken: [],
        cancelCount: 0,
        autoNetworkFail: false,
        emitInterim(index, transcript) {
          if (!this.sr || !this.sr.onresult) return;
          this.results[index] = Object.assign([{transcript}], {isFinal: false});
          this.sr.onresult({resultIndex: index, results: this.results});
        },
        emitFinal(index, transcript) {
          if (!this.sr || !this.sr.onresult) return;
          this.results[index] = Object.assign([{transcript}], {isFinal: true});
          this.sr.onresult({resultIndex: index, results: this.results});
        },
        emitFinalShrink(index, transcript) {
          if (!this.sr || !this.sr.onresult) return;
          this.results.length = index + 1;
          this.results[index] = Object.assign([{transcript}], {isFinal: true});
          this.sr.onresult({resultIndex: index, results: this.results});
        },
        emitMulti(resultIndex, entries) {
          if (!this.sr || !this.sr.onresult) return;
          for (const e of entries) {
            this.results[e.index] = Object.assign([{transcript: e.transcript}], {isFinal: Boolean(e.isFinal)});
          }
          this.sr.onresult({resultIndex, results: this.results});
        },
        finishTts() {
          while (synthQueue.length > 0) {
            const cur = synthQueue.shift();
            mockSynth.speaking = synthQueue.length > 0;
            mockSynth.pending = synthQueue.length > 1;
            if (typeof cur.onend === "function") cur.onend();
            if (synthQueue.length > 0 && typeof synthQueue[0].onstart === "function") {
              synthQueue[0].onstart();
            }
          }
          mockSynth.speaking = false;
          mockSynth.pending = false;
        }
      };

      const mockSynth = {
        speaking: false,
        pending: false,
        speak(utt) {
          rig.spoken.push(utt.text);
          synthQueue.push(utt);
          this.speaking = true;
          this.pending = synthQueue.length > 1;
          if (synthQueue.length === 1 && typeof utt.onstart === "function") {
            utt.onstart();
          }
        },
        cancel() {
          synthQueue.length = 0;
          this.speaking = false;
          this.pending = false;
          rig.cancelCount++;
        }
      };

      window.__micTestRig = rig;
      window.SpeechSynthesisUtterance = class MockSpeechSynthesisUtterance {
        constructor(text) {
          this.text = String(text || "");
          this.lang = "pl-PL";
          this.rate = 1.0;
          this.onstart = null;
          this.onend = null;
          this.onerror = null;
        }
      };
      try {
        Object.defineProperty(window, "speechSynthesis", {
          configurable: true,
          get: () => mockSynth
        });
      } catch (_) {}

      if (!navigator.mediaDevices) navigator.mediaDevices = {};
      navigator.mediaDevices.getUserMedia = async () => {
        rig.openedTracks++;
        let stopped = false;
        return {
          getTracks: () => [{
            stop() {
              if (!stopped) {
                stopped = true;
                rig.stoppedTracks++;
              }
            }
          }]
        };
      };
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
          this.onerror = null;
          this.onend = null;
          this.startCalls = 0;
          this.startTimestamps = [];
          this.results = [];
          rig.sr = this;
          rig.results = this.results;
        }
        start() {
          this.startCalls++;
          this.startTimestamps.push(performance.now());
          this.results = [];
          rig.results = this.results;
          if (rig.autoNetworkFail) {
            setTimeout(() => {
              if (typeof this.onerror === "function") this.onerror({error: "network"});
              if (typeof this.onend === "function") this.onend();
            }, 10);
          }
        }
        stop() {
          if (typeof this.onend === "function") this.onend();
        }
      };
    });

    const page = await context.newPage();
    page.setDefaultTimeout(20000);
    async function waitForActiveGenDone() {
      await page.waitForFunction(() => {
        const id = String(window.aimDuplex.getActiveGenId());
        const bubble = document.querySelector(`.msg.ai[data-gen-id="${id}"]`);
        return Boolean(bubble && bubble.dataset.genState === "done");
      });
    }
    await context.setOffline(true);

    const problems = [];
    page.on("pageerror", e => problems.push("pageerror: " + e.message));
    page.on("request", r => {
      const u = r.url();
      if (u !== file && !u.startsWith(baseUrl + "/") && !/^(data:|blob:)/.test(u)) {
        problems.push("unexpected request: " + u);
      }
    });

    // 1. Offline file:// startup Wasm verification, preset sanity, and visible microphone privacy disclosure.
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
      const {runAudioFrame, resetVadTurnState} = window.aimDuplex;
      resetVadTurnState();
      window.aimDuplex.audioState.noiseFloor = 8;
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
      resetVadTurnState();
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

    // 4. Enable loopback network on http://127.0.0.1 origin so real browser OPFS is active,
    //    then test HTTP URL loading, truncation, strict validation, full-URL OPFS cache keys,
    //    and scoped clearCacheBtn preserving non-model root OPFS files.
    await context.setOffline(false);
    await page.goto(baseUrl + "/duplex26.html");
    assert.equal(await page.evaluate(() => document.documentElement.dataset.ready), "128");

    const opfsSupported = await page.evaluate(async () => {
      if (!navigator.storage || !navigator.storage.getDirectory) return false;
      const root = await navigator.storage.getDirectory();
      const fh = await root.getFileHandle("keep_site_note.txt", {create: true});
      if (fh.createWritable) {
        const w = await fh.createWritable();
        await w.write("important-site-data");
        await w.close();
      }
      return true;
    });
    assert.equal(opfsSupported, true, "Expected OPFS on http://127.0.0.1 loopback origin");

    await page.click("#clearCacheBtn");
    await page.waitForFunction(() =>
      /Wyczyszczono pamięć podręczną/.test(document.getElementById("progressText").textContent)
    );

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

    // 4c. Unsupported GGML quantization type (Q5_0 = 6) and add_bos_token=true must be rejected cleanly.
    await page.fill("#modelUrl", baseUrl + "/bad_q5_0.gguf");
    await page.click("#loadUrlBtn");
    await page.waitForFunction(() =>
      document.getElementById("modelBadge").dataset.state === "err" &&
      /Nieobsługiwany typ kwantyzacji GGML \(kod 6\)/.test(document.getElementById("progressText").textContent)
    );

    await page.fill("#modelUrl", baseUrl + "/bad_bos.gguf");
    await page.click("#loadUrlBtn");
    await page.waitForFunction(() =>
      document.getElementById("modelBadge").dataset.state === "err" &&
      /add_bos_token/.test(document.getElementById("progressText").textContent)
    );

    // 4d. Full-URL OPFS cache keys: /dir_a/same.gguf (2 layers) vs /dir_b/same.gguf (1 layer) must NOT collide!
    await page.fill("#modelUrl", baseUrl + "/dir_a/same.gguf");
    await page.click("#loadUrlBtn");
    await page.waitForFunction(() =>
      document.getElementById("modelBadge").dataset.state === "ok" &&
      /qwen2 · 2 warstw · 27 tensorów/.test(document.getElementById("modelBadge").textContent)
    );

    // Reloading /dir_a/same.gguf must hit OPFS cache when createWritable is available in OPFS.
    const hasOpfsWritable = await page.evaluate(async () => {
      const root = await navigator.storage.getDirectory();
      const fh = await root.getFileHandle("keep_site_note.txt");
      return typeof fh.createWritable === "function";
    });
    if (hasOpfsWritable) {
      assert.match(await page.locator("#progressText").textContent(), /\[zapisano w OPFS\]/);
      await page.click("#loadUrlBtn");
      await page.waitForFunction(() =>
        document.getElementById("modelBadge").dataset.state === "ok" &&
        /\[cache OPFS\/lokalny\]/.test(document.getElementById("progressText").textContent)
      );
    }

    // Loading /dir_b/same.gguf (identical basename same.gguf, different URL path) must load 1-layer model, NOT stale 2-layer cache!
    await page.fill("#modelUrl", baseUrl + "/dir_b/same.gguf");
    await page.click("#loadUrlBtn");
    await page.waitForFunction(() =>
      document.getElementById("modelBadge").dataset.state === "ok" &&
      /qwen2 · 1 warstw · 15 tensorów/.test(document.getElementById("modelBadge").textContent)
    );

    if (hasOpfsWritable) {
      const cacheEntriesBeforeClear = await page.evaluate(async () => {
        const root = await navigator.storage.getDirectory();
        const dir = await root.getDirectoryHandle("aim-duplex-gguf-v1");
        const names = [];
        for await (const [name] of dir.entries()) names.push(name);
        return names.sort();
      });
      assert.equal(cacheEntriesBeforeClear.length, 2, "Expected 2 distinct hashed OPFS entries for /dir_a/same.gguf and /dir_b/same.gguf");
      assert.ok(cacheEntriesBeforeClear.every(n => /^[0-9a-f]{16,24}_same\.gguf$/.test(n)));
    }

    // Clearing OPFS cache must wipe aim-duplex-gguf-v1 while preserving unrelated root OPFS files!
    await page.click("#clearCacheBtn");
    await page.waitForFunction(() =>
      /Wyczyszczono pamięć podręczną/.test(document.getElementById("progressText").textContent)
    );
    const rootSentinelCheck = await page.evaluate(async () => {
      const root = await navigator.storage.getDirectory();
      const fh = await root.getFileHandle("keep_site_note.txt");
      const f = await fh.getFile();
      const txt = await f.text();
      let cacheCount = 0;
      try {
        const dir = await root.getDirectoryHandle("aim-duplex-gguf-v1");
        for await (const _ of dir.entries()) cacheCount++;
      } catch (_) {}
      await root.removeEntry("keep_site_note.txt");
      return {exists: true, size: f.size, txt, cacheCount};
    });
    assert.equal(rootSentinelCheck.exists, true);
    assert.equal(rootSentinelCheck.cacheCount, 0);
    if (hasOpfsWritable) assert.equal(rootSentinelCheck.txt, "important-site-data");

    // 4e. Load valid 2-layer model for generation & prefill-abort tests.
    await page.fill("#modelUrl", baseUrl + "/valid_qwen2.gguf");
    await page.click("#loadUrlBtn");
    await page.waitForFunction(() =>
      document.getElementById("modelBadge").dataset.state === "ok" &&
      /qwen2 · 2 warstw · 27 tensorów/.test(document.getElementById("modelBadge").textContent)
    );

    const aimCode = await page.locator("#dynamicAimSource").textContent();
    assert.match(aimCode, /opset 17 ir 8 multi/);
    assert.match(aimCode, /domain "aim\.gguf" 1/);
    assert.match(aimCode, /aim\.gguf\.TransformerBlock\(/);
    assert.match(aimCode, /aim\.gguf\.Head\(/);

    // 5. Stopping during the first prefill (after chunk 1 advanced kvPos, before token 1)
    //    must roll back kvPos and initializedSystem so the next prompt STILL includes the system prompt!
    const longFirstPrompt = (
      "Pierwsza bardzo długa wiadomość testowa przerywana w samym środku wieloporcjowego prefillu " +
      "transformera Qwen2.5 w WebAssembly SIMD128, zanim pojawi się pierwszy wygenerowany token odpowiedzi, " +
      "aby upewnić się że instrukcja systemowa nie zniknie w kolejnej turze rozmowy!"
    );
    await page.fill("#chatInput", longFirstPrompt);
    await page.click("#sendBtn");
    const prefillGenId = await page.evaluate(() => String(window.aimDuplex.getActiveGenId()));
    await page.waitForFunction(
      expectedId => document.body.dataset.prefillGenId === expectedId,
      prefillGenId
    );
    await page.click("#stopTtsBtn");
    await page.waitForFunction(
      expectedId => document.body.dataset.lastAbortedGenId === expectedId,
      prefillGenId
    );
    assert.equal(
      await page.evaluate(() => document.body.dataset.lastAbortedTokens),
      "0",
      "Expected prefill abort before first generated token"
    );

    await page.fill("#chatInput", "Pytanie po anulowanym prefillu");
    await page.click("#sendBtn");
    await page.waitForFunction(() => {
      const list = document.querySelectorAll(".msg.ai");
      return list.length === 1 && list[0].dataset.genState === "done";
    });
    assert.equal(
      await page.locator(".msg.ai").first().getAttribute("data-system-included"),
      "1",
      "Expected system prompt to be included on turn following aborted first prefill"
    );
    await page.evaluate(() => window.__micTestRig.finishTts());

    // 6. Verify live mid-generation barge-in abort stops the Web Worker early (< 56 tokens)
    //    and allows the interrupting utterance to complete cleanly.
    const aiOffsetBeforeBarge = await page.locator(".msg.ai").count();
    await page.fill("#chatInput", "Opowiedz długą historię o Tatrach");
    await page.click("#sendBtn");
    await page.waitForFunction(offset => {
      const list = document.querySelectorAll(".msg.ai");
      const cur = list[offset];
      return cur && cur.dataset.genState === "streaming" && Number(cur.dataset.tokens || 0) >= 2;
    }, aiOffsetBeforeBarge);

    await page.fill("#chatInput", "Przerywam w połowie zdania");
    await page.click("#sendBtn");
    await page.waitForFunction(offset => {
      const bubbles = document.querySelectorAll(".msg.ai");
      return (
        bubbles.length >= offset + 2 &&
        bubbles[offset].dataset.workerAborted === "1" &&
        bubbles[offset + 1].dataset.genState === "done"
      );
    }, aiOffsetBeforeBarge);

    const bargeStats = await page.evaluate(offset => {
      const bubbles = Array.from(document.querySelectorAll(".msg.ai"));
      return {
        firstState: bubbles[offset].dataset.genState,
        firstWorkerAborted: bubbles[offset].dataset.workerAborted,
        firstWorkerTokens: Number(bubbles[offset].dataset.workerTokens),
        secondState: bubbles[offset + 1].dataset.genState,
        secondTokens: Number(bubbles[offset + 1].dataset.tokens),
        spokenCount: window.__micTestRig.spoken.length
      };
    }, aiOffsetBeforeBarge);
    assert.equal(bargeStats.firstState, "aborted");
    assert.equal(bargeStats.firstWorkerAborted, "1");
    assert.ok(
      bargeStats.firstWorkerTokens >= 1 && bargeStats.firstWorkerTokens < 56,
      `Expected worker to abort before 56 tokens, got ${bargeStats.firstWorkerTokens}`
    );
    assert.equal(bargeStats.secondState, "done");
    assert.equal(bargeStats.secondTokens, 56);
    assert.ok(bargeStats.spokenCount >= 1, "Expected SpeechSynthesis mock to receive spoken AI reply");

    // 7. Full-Duplex microphone end-to-end verification:
    //    7a) Late loudspeaker echo arriving 350 ms AFTER TTS playback ends must still be rejected!
    await page.click("#micBtn");
    assert.match(await page.locator("#micBtn").textContent(), /Wyłącz mikrofon/);

    const lateEchoSlice = await page.evaluate(() => {
      window.__micTestRig.rms = 0.01;
      window.aimDuplex.resetVadTurnState();
      window.__micTestRig.finishTts();
      const tts = window.aimDuplex.getLastSpokenTts();
      const words = tts.trim().split(/\s+/).slice(0, 5).join(" ");
      return words;
    });
    assert.ok(Buffer.byteLength(lateEchoSlice, "utf8") >= 16, `Expected >=16B spoken TTS slice, got '${lateEchoSlice}'`);

    const usersBeforeLateEcho = await page.locator(".msg.user").count();
    const notesBeforeLateEcho = await page.locator(".msg.note").count();
    await page.waitForTimeout(350);
    await page.evaluate(echoText => {
      window.__micTestRig.emitFinal(0, echoText);
    }, lateEchoSlice);
    await page.waitForFunction(
      prevNotes => document.querySelectorAll(".msg.note").length > prevNotes,
      notesBeforeLateEcho
    );
    assert.equal(await page.locator(".msg.user").count(), usersBeforeLateEcho, "Late loudspeaker echo after TTS end must NOT be sent as user turn");
    assert.match(await page.locator(".msg.note").last().textContent(), /odrzucił pogłos głośnika/);

    //    7b) Real microphone barge-in during active TTS + late glued transcript 350 ms after interruptAiNow
    //        must strip the loudspeaker prefix via turn.wasm and submit ONLY the user's words!
    const aiBeforeRealBarge = await page.locator(".msg.ai").count();
    await page.fill("#chatInput", "Opowiedz o szlakach w górach");
    await page.click("#sendBtn");
    await page.waitForFunction(expected => {
      const list = document.querySelectorAll(".msg.ai");
      return list.length === expected && list[list.length - 1].dataset.genState === "done" && window.speechSynthesis.speaking === true;
    }, aiBeforeRealBarge + 1);

    const gluedPrefix = await page.evaluate(() => {
      const tts = window.aimDuplex.getLastSpokenTts().trim();
      return tts.split(/\s+/).slice(0, 4).join(" ");
    });
    assert.ok(Buffer.byteLength(gluedPrefix, "utf8") >= 14, `Expected >=14B glued prefix, got '${gluedPrefix}'`);

    // Drive real microphone energy >= threshold (40) for >= 200 ms so audio.wasm fires action 7 (PRZERWIJ_AI)
    // and cancels active speechSynthesis!
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.18; // energy ~76 >= 40
    });
    await page.waitForFunction(() => window.speechSynthesis.speaking === false);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.01;
    });
    // Wait 350 ms after speechSynthesis was canceled before recognition finalizes the glued barge-in transcript.
    await page.waitForTimeout(350);
    const usersBeforeGluedBarge = await page.locator(".msg.user").count();
    await page.evaluate(prefix => {
      window.__micTestRig.emitFinal(1, prefix + " Poproszę zieloną herbatę");
    }, gluedPrefix);
    await page.waitForFunction(
      expected => document.querySelectorAll(".msg.user").length === expected,
      usersBeforeGluedBarge + 1
    );
    const cleanedBargeText = await page.locator(".msg.user").last().locator("div").first().textContent();
    const cleanedBargeMeta = await page.locator(".msg.user").last().locator("small").textContent();
    assert.equal(cleanedBargeText, "Poproszę zieloną herbatę");
    assert.match(cleanedBargeMeta, /trim_prefix/);
    assert.match(cleanedBargeMeta, /barge-in/);
    await page.waitForFunction(expected => {
      const list = document.querySelectorAll(".msg.ai");
      return list.length === expected && list[list.length - 1].dataset.genState === "done";
    }, aiBeforeRealBarge + 2);
    await page.evaluate(() => window.__micTestRig.finishTts());

    //    7c) Genuine short post-TTS user answer ("kawę") spoken >= 150 ms with 720 ms STT delay must pass!
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.16;
    });
    await page.waitForTimeout(190);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.01;
    });
    await page.waitForTimeout(720);
    const usersBeforeShortReply = await page.locator(".msg.user").count();
    const aiBeforeShortReply = await page.locator(".msg.ai").count();
    const shortSpokenWord = await page.evaluate(() =>
      window.aimDuplex.getLastSpokenTts().trim().split(/\s+/).find(w => w.length >= 4 && w.length <= 10)
    );
    assert.ok(shortSpokenWord && Buffer.byteLength(shortSpokenWord, "utf8") >= 4 && Buffer.byteLength(shortSpokenWord, "utf8") < 16);
    await page.evaluate(shortWord => {
      window.__micTestRig.emitFinal(2, shortWord);
    }, shortSpokenWord);
    await page.waitForFunction(
      expected => document.querySelectorAll(".msg.user").length === expected,
      usersBeforeShortReply + 1
    );
    await page.waitForFunction(expected => {
      const list = document.querySelectorAll(".msg.ai");
      return list.length === expected && list[list.length - 1].dataset.genState === "done";
    }, aiBeforeShortReply + 1);
    await page.evaluate(() => window.__micTestRig.finishTts());

    //    7d) Short 40 ms click right after an early isFinal (before 650 ms VAD silence) must NOT cancel the new answer!
    const aiBeforeClickTest = await page.locator(".msg.ai").count();
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.16; // accumulate ~175 ms speechMs on the question
    });
    await page.waitForTimeout(185);
    await page.evaluate(() => {
      // Early isFinal arrives before silence timeout, resetting VAD turn state.
      window.__micTestRig.rms = 0.01;
      window.__micTestRig.emitFinal(3, "Pytanie przed ciszą VAD");
    });
    await page.waitForTimeout(15);
    // 40 ms click/noise spike while AI starts generating — must NOT inherit old 175 ms speechMs!
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.18;
    });
    await page.waitForTimeout(40);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.01;
    });
    await page.waitForFunction(expected => {
      const list = document.querySelectorAll(".msg.ai");
      return list.length === expected && (list[list.length - 1].dataset.genState === "done" || list[list.length - 1].dataset.genState === "aborted");
    }, aiBeforeClickTest + 1);
    assert.equal(
      await page.locator(".msg.ai").last().getAttribute("data-gen-state"),
      "done",
      "40 ms click after early isFinal must not trigger false barge-in cancellation"
    );
    await page.evaluate(() => window.__micTestRig.finishTts());

    //    7e) Two-part interim VAD commit + corrected two-part isFinal ("bilet do" + "gdyńi" -> "Bilet do" + "Gdyni.")
    //        must NOT double-send or abort the active AI answer!
    const usersBeforeDedup = await page.locator(".msg.user").count();
    const aiBeforeDedup = await page.locator(".msg.ai").count();
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.16;
      window.__micTestRig.emitMulti(4, [
        {index: 4, transcript: "bilet do", isFinal: false},
        {index: 5, transcript: "gdyńi", isFinal: false}
      ]);
    });
    await page.waitForTimeout(180);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.01; // silence -> reaches 650 ms COMMIT_TURN (3)
    });
    await page.waitForFunction(
      expected => document.querySelectorAll(".msg.user").length === expected,
      usersBeforeDedup + 1
    );
    assert.equal(
      await page.locator(".msg.user").last().locator("div").first().textContent(),
      "bilet do gdyńi"
    );
    // Deliver spelling/case-corrected isFinal for indices 4 & 5 while AI reply runs -> must be deduplicated!
    await page.evaluate(() => {
      window.__micTestRig.emitMulti(4, [
        {index: 4, transcript: "Bilet do", isFinal: true},
        {index: 5, transcript: "Gdyni.", isFinal: true}
      ]);
    });
    await page.waitForFunction(expected => {
      const list = document.querySelectorAll(".msg.ai");
      return list.length === expected && list[list.length - 1].dataset.genState === "done";
    }, aiBeforeDedup + 1);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeDedup + 1, "Corrected isFinal for already-committed result indices must not duplicate");
    await page.evaluate(() => window.__micTestRig.finishTts());

    //    7f) Echo-rejected result index must NOT be marked committed: if recognition later appends user words
    //        to that same result index during barge-in, the glued echo is trimmed and the user's words are answered!
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.01;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk("Gdy twój głos zabrzmi, przerywam w mniej niż ćwierć sekundy.");
    });
    const usersBeforeEchoGrow = await page.locator(".msg.user").count();
    const notesBeforeEchoGrow = await page.locator(".msg.note").count();
    await page.evaluate(() => {
      window.__micTestRig.emitInterim(6, "Gdy twój głos zabrzmi");
    });
    // Simulate premature VAD/interim commit or first pass rejected as pure echo:
    await page.evaluate(() => {
      window.__micTestRig.emitFinal(6, "Gdy twój głos zabrzmi");
    });
    await page.waitForFunction(prev => document.querySelectorAll(".msg.note").length > prev, notesBeforeEchoGrow);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeEchoGrow);

    // User now barges in and recognition extends that SAME index 6 with user speech:
    const aiBeforeEchoGrow = await page.locator(".msg.ai").count();
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.18;
    });
    await page.waitForFunction(() => window.speechSynthesis.speaking === false);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.01;
      window.__micTestRig.emitFinal(6, "Gdy twój głos zabrzmi Poproszę bilet ulgowy");
    });
    await page.waitForFunction(
      expected => document.querySelectorAll(".msg.user").length === expected,
      usersBeforeEchoGrow + 1
    );
    assert.equal(
      await page.locator(".msg.user").last().locator("div").first().textContent(),
      "Poproszę bilet ulgowy"
    );
    await page.waitForFunction(expected => {
      const list = document.querySelectorAll(".msg.ai");
      return list.length === expected && list[list.length - 1].dataset.genState === "done";
    }, aiBeforeEchoGrow + 1);
    await page.evaluate(() => window.__micTestRig.finishTts());

    //    7g) Words spoken after an 800 ms pause in the SAME SpeechRecognition result index
    //        ("ile kosztuje bilet", 800 ms pause, "do Gdyni jutro rano") must BOTH be sent and answered!
    const usersBeforePauseCont = await page.locator(".msg.user").count();
    await page.evaluate(() => {
      window.aimDuplex.resetVadTurnState();
      window.__micTestRig.rms = 0.16;
      window.__micTestRig.emitInterim(7, "ile kosztuje bilet");
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.speechMs >= 150);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.01; // 800 ms pause -> at 650 ms VAD commits "ile kosztuje bilet"
    });
    await page.waitForFunction(
      expected => document.querySelectorAll(".msg.user").length === expected,
      usersBeforePauseCont + 1
    );
    assert.equal(
      await page.locator(".msg.user").last().locator("div").first().textContent(),
      "ile kosztuje bilet"
    );
    await page.waitForTimeout(160); // complete ~800 ms total pause

    // User continues the sentence in the SAME result index 7 ("ile kosztuje bilet do Gdyni jutro rano"):
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.18;
      window.__micTestRig.emitInterim(7, "ile kosztuje bilet do Gdyni jutro rano");
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.speechMs >= 225);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.01; // silence -> VAD commits the added words "do Gdyni jutro rano"
    });
    await page.waitForFunction(
      expected => document.querySelectorAll(".msg.user").length === expected,
      usersBeforePauseCont + 2
    );
    assert.equal(
      await page.locator(".msg.user").last().locator("div").first().textContent(),
      "do Gdyni jutro rano"
    );
    // Late capitalized/punctuated isFinal on the same index 7 must NOT re-send or abort the answer!
    await page.evaluate(() => {
      window.__micTestRig.emitFinal(7, "Ile kosztuje bilet do Gdyni jutro rano?");
    });
    await waitForActiveGenDone();
    assert.equal(await page.locator(".msg.user").count(), usersBeforePauseCont + 2);
    await page.evaluate(() => window.__micTestRig.finishTts());

    //    7h) Silent-mic garbled echo ("godzinę" instead of "godziny") and ~2.1 s delayed echo after AI stops
    //        must be rejected, whereas real user replies 600 ms after AI stops repeating the AI's words
    //        ("godziny pociągów do Sopotu", "ceny biletów poproszę", "godziny pociągów") must be sent COMPLETE!
    const trainPromptTts = "Mogę podać godziny pociągów albo ceny biletów.";
    await page.evaluate(tts => {
      window.__micTestRig.rms = 0.01;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk(tts);
      window.__micTestRig.finishTts();
    }, trainPromptTts);

    const usersBeforeTrainEcho = await page.locator(".msg.user").count();
    const notesBeforeTrainEcho1 = await page.locator(".msg.note").count();
    await page.waitForTimeout(400);
    await page.evaluate(() => {
      window.__micTestRig.emitFinal(8, "Mogę podać godzinę pociągów");
    });
    await page.waitForFunction(prev => document.querySelectorAll(".msg.note").length > prev, notesBeforeTrainEcho1);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeTrainEcho, "Garbled echo ('godzinę') must be rejected");

    const notesBeforeTrainEcho2 = await page.locator(".msg.note").count();
    await page.waitForTimeout(1750); // ~2.15 s total after TTS ended!
    await page.evaluate(() => {
      window.__micTestRig.emitFinal(9, "godzinę pociągów");
    });
    await page.waitForFunction(prev => document.querySelectorAll(".msg.note").length > prev, notesBeforeTrainEcho2);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeTrainEcho, "~2.15 s delayed garbled echo must be rejected");

    const postTtsUserReplies = [
      "godziny pociągów do Sopotu",
      "ceny biletów poproszę",
      "godziny pociągów"
    ];
    for (let idx = 0; idx < postTtsUserReplies.length; idx++) {
      const replyText = postTtsUserReplies[idx];
      await page.evaluate(tts => {
        window.__micTestRig.rms = 0.01;
        window.aimDuplex.resetVadTurnState();
        window.aimDuplex.speakSentenceChunk(tts);
        window.__micTestRig.finishTts();
      }, trainPromptTts);
      await page.waitForTimeout(600);

      const uBefore = await page.locator(".msg.user").count();
      const aBefore = await page.locator(".msg.ai").count();
      await page.evaluate(() => {
        window.__micTestRig.rms = 0.16; // user's voice starts AFTER AI speech ended!
      });
      await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 150);
      await page.evaluate(args => {
        window.__micTestRig.rms = 0.01;
        window.__micTestRig.emitFinal(args.slot, args.text);
      }, {slot: 10 + idx, text: replyText});
      await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, uBefore + 1);
      assert.equal(
        await page.locator(".msg.user").last().locator("div").first().textContent(),
        replyText,
        `Post-TTS user reply '${replyText}' must not be trimmed or rejected`
      );
      await page.waitForFunction(expected => document.querySelectorAll(".msg.ai").length === expected, aBefore + 1);
      await waitForActiveGenDone();
      await page.evaluate(() => window.__micTestRig.finishTts());
    }

    //    7h_cough) A 200 ms cough/noise (level ~70 -> rms 0.167) 300 ms after AI finishes must NOT let
    //              the AI's own delayed final sentence through as user text (including multi-sentence
    //              lastSpokenTts history and tainted-interim cases).
    await page.evaluate(tts => {
      window.__micTestRig.rms = 0.005;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk("Dzień dobry! Witam na dworcu.");
      window.__micTestRig.finishTts();
      window.aimDuplex.speakNextSentence(tts);
      window.__micTestRig.finishTts();
    }, trainPromptTts);
    assert.equal(await page.evaluate(() => window.aimDuplex.getLastSpokenTts()), "Dzień dobry! Witam na dworcu. " + trainPromptTts);
    const usersBeforeCoughEcho = await page.locator(".msg.user").count();
    const notesBeforeCoughEcho1 = await page.locator(".msg.note").count();
    await page.waitForTimeout(300);
    await page.evaluate(() => { window.__micTestRig.rms = 0.167; });
    await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 150);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await page.waitForTimeout(400);
    await page.evaluate(tts => {
      window.__micTestRig.emitFinal(13, tts);
    }, trainPromptTts);
    await page.waitForFunction(prev => document.querySelectorAll(".msg.note").length > prev, notesBeforeCoughEcho1);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeCoughEcho, "Delayed AI sentence after post-TTS cough must be rejected");
    assert.match(await page.locator(".msg.note").last().textContent(), /odrzucił pogłos głośnika/);

    // Also verify a result tainted while aiSpeaking was true stays rejected after AI ends + cough.
    const notesBeforeCoughEcho2 = await page.locator(".msg.note").count();
    await page.evaluate(tts => {
      window.__micTestRig.rms = 0.005;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk(tts);
      window.__micTestRig.emitInterim(14, "Mogę podać godziny");
      window.__micTestRig.finishTts();
    }, trainPromptTts);
    await page.waitForTimeout(300);
    await page.evaluate(() => { window.__micTestRig.rms = 0.167; });
    await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 150);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await page.waitForTimeout(400);
    await page.evaluate(tts => {
      window.__micTestRig.emitFinal(14, tts);
    }, trainPromptTts);
    await page.waitForFunction(prev => document.querySelectorAll(".msg.note").length > prev, notesBeforeCoughEcho2);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeCoughEcho, "During-TTS tainted result after cough must be rejected");

    //    7h_split) Phrase split across two interim indices, committed by VAD, then merged into one final
    //              on the first index must send ONLY one user turn, not abort its own answer, and free
    //              the second index for a subsequent turn.
    const usersBeforeSplitShrink = await page.locator(".msg.user").count();
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.167;
      window.aimDuplex.resetVadTurnState();
      window.__micTestRig.emitMulti(15, [
        {index: 15, transcript: "ile kosztuje", isFinal: false},
        {index: 16, transcript: "bilet", isFinal: false}
      ]);
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.speechMs >= 150);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, usersBeforeSplitShrink + 1);
    assert.equal(await page.locator(".msg.user").last().locator("div").first().textContent(), "ile kosztuje bilet");
    const splitShrinkGenId = await page.evaluate(() => String(window.aimDuplex.getActiveGenId()));
    await page.evaluate(() => {
      window.__micTestRig.emitFinalShrink(15, "ile kosztuje bilet");
    });
    await waitForActiveGenDone();
    assert.equal(await page.locator(".msg.user").count(), usersBeforeSplitShrink + 1, "Merged shrunk final must not duplicate or re-send 'bilet'");
    assert.equal(await page.evaluate(() => String(window.aimDuplex.getActiveGenId())), splitShrinkGenId, "Merged shrunk final must not abort active generation");
    await page.evaluate(() => window.__micTestRig.finishTts());

    // Index 16 was freed once index 15 covered it, so a brand-new utterance on index 16 must be accepted.
    await page.evaluate(() => {
      window.__micTestRig.emitFinalShrink(16, "poproszę ulgowy");
    });
    await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, usersBeforeSplitShrink + 2);
    assert.equal(await page.locator(".msg.user").last().locator("div").first().textContent(), "poproszę ulgowy");
    await waitForActiveGenDone();
    await page.evaluate(() => window.__micTestRig.finishTts());

    // Non-shrinking mock harness variant (stale non-final index 18 left behind after index 17 finalizes merged text).
    const usersBeforeSplitNoShrink = await page.locator(".msg.user").count();
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.167;
      window.aimDuplex.resetVadTurnState();
      window.__micTestRig.emitMulti(17, [
        {index: 17, transcript: "ile kosztuje", isFinal: false},
        {index: 18, transcript: "bilet", isFinal: false}
      ]);
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.speechMs >= 150);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, usersBeforeSplitNoShrink + 1);
    assert.equal(await page.locator(".msg.user").last().locator("div").first().textContent(), "ile kosztuje bilet");
    const splitNoShrinkGenId = await page.evaluate(() => String(window.aimDuplex.getActiveGenId()));
    await page.evaluate(() => {
      window.__micTestRig.emitFinal(17, "ile kosztuje bilet");
    });
    await waitForActiveGenDone();
    assert.equal(await page.locator(".msg.user").count(), usersBeforeSplitNoShrink + 1, "Non-shrunk merged final must not re-send stale interim 'bilet'");
    assert.equal(await page.evaluate(() => String(window.aimDuplex.getActiveGenId())), splitNoShrinkGenId);
    await page.evaluate(() => window.__micTestRig.finishTts());

    //    7h_overlap) User answer ("herbatę") started 150 ms before AI ends and continuing 450 ms after
    //                must pass complete; an earlier slot tainted BEFORE overlap voice began must stay
    //                rejected; negative control (150 ms during TTS + 75 ms tail) must be rejected.
    const drinkPromptTts = "Wolisz kawę czy herbatę?";
    const usersBeforeOverlap = await page.locator(".msg.user").count();
    const notesBeforeEarlyTaint = await page.locator(".msg.note").count();
    await page.evaluate(tts => {
      window.__micTestRig.rms = 0.005;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk(tts);
      window.__micTestRig.emitInterim(19, "Wolisz kawę czy");
    }, drinkPromptTts);
    await page.waitForTimeout(60);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.167;
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.duringTtsVoiceMs >= 100);
    assert.equal(await page.evaluate(() => window.speechSynthesis.speaking), true, "User started before AI ended (not barge-in yet)");
    await page.evaluate(() => {
      window.__micTestRig.emitInterim(20, "herb");
      window.__micTestRig.finishTts();
    });
    await page.waitForFunction(() =>
      window.aimDuplex.audioState.promotedOverlapTurn === true &&
      window.aimDuplex.audioState.postTtsVoiceMs >= 225
    );
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await page.waitForTimeout(200);
    // Slot 19 opened 60 ms BEFORE overlap voice began, so it must stay tainted and rejected even now.
    await page.evaluate(() => {
      window.__micTestRig.emitFinal(19, "herbatę");
    });
    await page.waitForFunction(prev => document.querySelectorAll(".msg.note").length > prev, notesBeforeEarlyTaint);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeOverlap, "Result slot opened before overlap voice must stay tainted and rejected");
    assert.match(await page.locator(".msg.note").last().textContent(), /odrzucił pogłos głośnika/);

    // Slot 20 opened DURING the user's promoted overlap voice, so its final "herbatę" must pass.
    await page.evaluate(() => {
      window.__micTestRig.emitFinal(20, "herbatę");
    });
    await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, usersBeforeOverlap + 1);
    assert.equal(await page.locator(".msg.user").last().locator("div").first().textContent(), "herbatę");
    await waitForActiveGenDone();
    await page.evaluate(() => window.__micTestRig.finishTts());

    // Negative control: 150 ms during TTS + brief 75 ms loudspeaker tail after TTS ends must NOT promote or pass.
    const notesBeforeTailReject = await page.locator(".msg.note").count();
    await page.evaluate(tts => {
      window.__micTestRig.rms = 0.005;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk(tts);
      window.__micTestRig.rms = 0.167;
    }, drinkPromptTts);
    await page.waitForFunction(() => window.aimDuplex.audioState.duringTtsVoiceMs >= 100);
    await page.evaluate(() => { window.__micTestRig.finishTts(); });
    await page.waitForTimeout(60);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    assert.equal(await page.evaluate(() => window.aimDuplex.audioState.promotedOverlapTurn), false, "Short speaker tail must not promote overlap turn");
    await page.waitForTimeout(200);
    await page.evaluate(() => {
      window.__micTestRig.emitFinal(21, "herbatę");
    });
    await page.waitForFunction(prev => document.querySelectorAll(".msg.note").length > prev, notesBeforeTailReject);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeOverlap + 1, "Short speaker tail must still be rejected as echo");
    assert.match(await page.locator(".msg.note").last().textContent(), /odrzucił pogłos głośnika/);

    //    7h_repeat) A user who really says the AI's last words again must be sent complete.
    //               The same words after a short cough are still an echo (7h_cough).
    const repeatedReplies = [
      ["Dzień dobry!", "dzień dobry"],
      ["Chcesz kupić bilet do Gdyni?", "chcę kupić bilet do Gdyni"],
      ["Pociąg do Gdyni odjeżdża o ósmej.", "pociąg do Gdyni o dziewiątej"]
    ];
    for (let idx = 0; idx < repeatedReplies.length; idx++) {
      const [aiText, replyText] = repeatedReplies[idx];
      const usersBefore = await page.locator(".msg.user").count();
      await page.evaluate(tts => {
        window.__micTestRig.rms = 0.005;
        window.aimDuplex.resetVadTurnState();
        window.aimDuplex.speakSentenceChunk(tts);
        window.__micTestRig.finishTts();
      }, aiText);
      await page.waitForTimeout(300);
      await page.evaluate(() => { window.__micTestRig.rms = 0.167; });
      const neededMs = replyText.split(" ").length * 150;
      await page.waitForFunction(ms => window.aimDuplex.audioState.postTtsVoiceMs >= ms, neededMs);
      // The recognizer gives the final result after the user has stopped speaking.
      await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
      await page.waitForFunction(() => window.aimDuplex.audioState.silenceMs >= 100);
      await page.evaluate(args => window.__micTestRig.emitFinal(args.slot, args.text), {slot: 22 + idx, text: replyText});
      await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, usersBefore + 1);
      assert.equal(await page.locator(".msg.user").last().locator("div").first().textContent(), replyText);
      await waitForActiveGenDone();
      await page.evaluate(() => window.__micTestRig.finishTts());
    }

    //    7h_rejected) Echo which only one rule can stop.
    async function expectEchoRejected(label, emit) {
      const users = await page.locator(".msg.user").count();
      const notes = await page.locator(".msg.note").count();
      await emit();
      await page.waitForFunction(prev => document.querySelectorAll(".msg.note").length > prev, notes);
      assert.match(await page.locator(".msg.note").last().textContent(), /odrzucił pogłos głośnika/, label);
      assert.equal(await page.locator(".msg.user").count(), users, label);
    }

    // A new AI sentence cancels the "user is speaking" state left by earlier noise.
    await page.evaluate(() => {
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk("Chwileczkę.");
      window.__micTestRig.finishTts();
      window.__micTestRig.rms = 0.167;
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 700);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await page.waitForFunction(() => window.aimDuplex.audioState.phase === 0);
    await page.evaluate(tts => {
      window.aimDuplex.speakSentenceChunk(tts);
      window.__micTestRig.finishTts();
    }, trainPromptTts);
    await page.waitForTimeout(300);
    await expectEchoRejected("Echo of a new AI sentence after earlier noise", () =>
      page.evaluate(() => window.__micTestRig.emitFinal(25, "ceny biletów")));

    // Interim text heard while the AI was speaking stays an echo when a later cough ends the turn.
    await page.evaluate(tts => {
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk(tts);
      window.__micTestRig.emitInterim(26, "godziny pociągów");
      window.__micTestRig.finishTts();
    }, trainPromptTts);
    await page.waitForTimeout(300);
    await expectEchoRejected("VAD commit of an interim heard during AI speech", async () => {
      await page.evaluate(() => { window.__micTestRig.rms = 0.167; });
      await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 300);
      await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    });

    // The first text of the echo arrives just after the user started over the end of the AI.
    await page.evaluate(tts => {
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk(tts);
      window.__micTestRig.rms = 0.167;
    }, trainPromptTts);
    await page.waitForFunction(() => window.aimDuplex.audioState.duringTtsVoiceMs >= 75);
    await page.evaluate(() => {
      window.__micTestRig.emitInterim(27, "godziny pociągów albo");
      window.__micTestRig.finishTts();
    });
    // At least 675 ms, so that the rule for a short cough does not stop the echo first.
    await page.waitForFunction(() => window.aimDuplex.audioState.promotedOverlapTurn === true && window.aimDuplex.audioState.postTtsVoiceMs >= 675);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await expectEchoRejected("Three words seen sooner than the user could say them", () =>
      page.evaluate(() => window.__micTestRig.emitFinal(27, "godziny pociągów albo ceny biletów")));

    //    7h_mixed) One result holds the AI's words and then the user's answer, or the recognizer
    //              replaces the echo with the answer. Only the answer may be sent.
    const mixedAnswers = [
      {ai: "Chcesz kupić bilet do Gdyni?", interim: "chcesz kupić bilet", final: "chcesz kupić bilet do gdyni tak", answer: "tak"},
      {ai: "Chcesz kupić bilet do Gdyni?", interim: "", final: "chcesz kupić bilet do gdyni nie", answer: "nie"},
      {ai: trainPromptTts, interim: "mogę podać godziny", final: "ceny biletów", answer: "ceny biletów"}
    ];
    for (let idx = 0; idx < mixedAnswers.length; idx++) {
      const mixed = mixedAnswers[idx];
      const usersBefore = await page.locator(".msg.user").count();
      await page.evaluate(args => {
        window.aimDuplex.resetVadTurnState();
        window.aimDuplex.speakSentenceChunk(args.ai);
        if (args.interim) window.__micTestRig.emitInterim(args.slot, args.interim);
        window.__micTestRig.finishTts();
        window.__micTestRig.rms = 0.167;
      }, {...mixed, slot: 28 + idx});
      await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 300);
      await page.evaluate(args => {
        window.__micTestRig.rms = 0.005;
        window.__micTestRig.emitFinal(args.slot, args.final);
      }, {...mixed, slot: 28 + idx});
      await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, usersBefore + 1);
      assert.equal(await page.locator(".msg.user").last().locator("div").first().textContent(), mixed.answer);
      if (mixed.final !== mixed.answer) assert.match(await page.locator(".msg.user").last().locator("small").textContent(), /trim_prefix/);
      await waitForActiveGenDone();
      await page.evaluate(() => window.__micTestRig.finishTts());
    }

    // The echo of the previous AI sentence arrives after the user's turn was sent.
    const usersBeforePreviousEcho = await page.locator(".msg.user").count();
    await page.evaluate(tts => {
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk(tts);
      window.__micTestRig.emitInterim(31, "mogę podać godziny");
      window.__micTestRig.finishTts();
      window.__micTestRig.rms = 0.167;
    }, trainPromptTts);
    await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 300);
    await page.evaluate(() => {
      window.__micTestRig.rms = 0.005;
      window.__micTestRig.emitFinal(32, "poproszę");
    });
    await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, usersBeforePreviousEcho + 1);
    await expectEchoRejected("Late echo after the user's turn", () =>
      page.evaluate(tts => window.__micTestRig.emitFinal(31, tts), trainPromptTts));
    await waitForActiveGenDone();
    await page.evaluate(() => window.__micTestRig.finishTts());

    //    7h_resplit) The recognizer joins the parts already sent, leaves a stale interim behind,
    //                then splits them again. Only words that were not sent may follow.
    const usersBeforeResplit = await page.locator(".msg.user").count();
    await page.evaluate(() => {
      window.aimDuplex.resetVadTurnState();
      window.__micTestRig.rms = 0.167;
      window.__micTestRig.emitMulti(33, [
        {index: 33, transcript: "ile kosztuje", isFinal: false},
        {index: 34, transcript: "bilet", isFinal: false}
      ]);
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.speechMs >= 200);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, usersBeforeResplit + 1);
    const resplitGenId = await page.evaluate(() => String(window.aimDuplex.getActiveGenId()));
    await page.evaluate(() => window.__micTestRig.emitInterim(33, "ile kosztuje bilet"));
    await waitForActiveGenDone();
    await page.evaluate(() => {
      window.__micTestRig.finishTts();
      window.aimDuplex.resetVadTurnState();
      window.__micTestRig.rms = 0.167;
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.speechMs >= 300);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await page.waitForFunction(() => window.aimDuplex.audioState.phase === 0);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeResplit + 1, "Noise must not send the stale interim 'bilet' again");
    await page.evaluate(() => window.__micTestRig.emitMulti(33, [
      {index: 33, transcript: "ile kosztuje", isFinal: true},
      {index: 34, transcript: "bilet", isFinal: true}
    ]));
    await page.waitForTimeout(100);
    assert.equal(await page.locator(".msg.user").count(), usersBeforeResplit + 1, "A phrase split again must not be sent twice");
    assert.equal(await page.evaluate(() => String(window.aimDuplex.getActiveGenId())), resplitGenId);

    // Other orders of the same phrase: the first part becomes final alone, or three parts become two.
    const phraseOrders = [
      {parts: ["ile kosztuje", "bilet"], finals: [["ile kosztuje"], ["ile kosztuje", "bilet"]]},
      {parts: ["ile kosztuje", "bilet", "do Gdyni"], finals: [["ile kosztuje bilet", "do Gdyni"]]}
    ];
    for (const order of phraseOrders) {
      const usersBefore = await page.locator(".msg.user").count();
      await page.evaluate(parts => {
        const rig = window.__micTestRig;
        window.aimDuplex.resetVadTurnState();
        window.__phraseBase = rig.results.length;
        rig.rms = 0.167;
        rig.emitMulti(rig.results.length, parts.map((t, k) => ({index: window.__phraseBase + k, transcript: t, isFinal: false})));
      }, order.parts);
      await page.waitForFunction(() => window.aimDuplex.audioState.speechMs >= 200);
      await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
      await page.waitForFunction(expected => document.querySelectorAll(".msg.user").length === expected, usersBefore + 1);
      assert.equal(await page.locator(".msg.user").last().locator("div").first().textContent(), order.parts.join(" "));
      for (const finals of order.finals) {
        await page.evaluate(list => {
          const rig = window.__micTestRig;
          rig.results.length = window.__phraseBase;
          rig.emitMulti(window.__phraseBase, list.map((t, k) => ({index: window.__phraseBase + k, transcript: t, isFinal: true})));
        }, finals);
        await page.waitForTimeout(100);
      }
      await waitForActiveGenDone();
      assert.equal(await page.locator(".msg.user").count(), usersBefore + 1, "Sent once: " + order.parts.join(" | "));
      await page.evaluate(() => window.__micTestRig.finishTts());
    }

    //    7h_rules) Each case below is stopped by one rule only.
    // A cough of 200 ms after the AI, then an echo that is not an exact copy of the sentence.
    const coughEchoes = [
      [["Dzień dobry!"], "dzień dobry", 175],
      [["Dzień dobry!", "Mogę podać godziny pociągów."], "dzień dobry mogą podać godziny pociągów", 175],
      [["Dzień dobry!", "Witam na dworcu.", trainPromptTts], "mogę podać godziny pociągów albo sceny biletów", 175],
      [[trainPromptTts], "godziny pociągów albo ceny", 175],
      [["Chcesz kupić bilet do Gdyni?"], "chcesz kupić bilet do dyni", 175],
      [["Chcesz kupić bilet do Gdyni?"], "chcesz kupić bilet do gdyni i", 175],
      [["Wolisz kawę czy herbatę?"], "wolisz kawę czy herbatę czy herbatę", 175],
      [["Chcesz bilet normalny czy ulgowy?"], "ulgowy bilet normalny", 275]
    ];
    for (const [sentences, echoText, coughMs] of coughEchoes) {
      await page.evaluate(list => {
        window.aimDuplex.resetVadTurnState();
        window.aimDuplex.speakSentenceChunk(list[0]);
        for (const s of list.slice(1)) window.aimDuplex.speakNextSentence(s);
        window.__micTestRig.finishTts();
        window.__micTestRig.rms = 0.167;
      }, sentences);
      await page.waitForFunction(ms => window.aimDuplex.audioState.postTtsVoiceMs >= ms, coughMs);
      await expectEchoRejected("Cough and echo: " + echoText, () => page.evaluate(t => {
        window.__micTestRig.rms = 0.005;
        window.__micTestRig.emitFinal(window.__micTestRig.results.length, t);
      }, echoText));
    }

    // An echo corrected in silence stays an echo, also when a later cough ends the turn.
    await page.evaluate(tts => {
      const rig = window.__micTestRig;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk(tts);
      rig.emitInterim(rig.results.length, "mogę podać");
      rig.finishTts();
      rig.emitInterim(rig.results.length - 1, "godziny pociągów");
    }, trainPromptTts);
    await expectEchoRejected("Echo corrected in silence", async () => {
      await page.evaluate(() => { window.__micTestRig.rms = 0.167; });
      await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 300);
      await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    });

    // A result opened during the first AI sentence also holds the second one.
    await page.evaluate(() => {
      const rig = window.__micTestRig;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk("Dzień dobry.");
      rig.emitInterim(rig.results.length, "dzień dobry");
      window.aimDuplex.speakNextSentence("Wolisz kawę czy herbatę?");
      rig.emitInterim(rig.results.length - 1, "dzień dobry wolisz kawę");
      rig.finishTts();
    });
    await expectEchoRejected("Echo of two sentences in one result", () =>
      page.evaluate(() => window.__micTestRig.emitFinal(window.__micTestRig.results.length - 1, "dzień dobry wolisz kawę czy herbatę")));

    // The second sentence starts after the last recognizer event of the first one.
    await page.evaluate(() => {
      const rig = window.__micTestRig;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk("Dzień dobry.");
      rig.emitInterim(rig.results.length, "dzień dobry");
      window.aimDuplex.speakNextSentence("W czym mogę pomóc?");
      rig.finishTts();
    });
    await expectEchoRejected("Echo with a sentence added after its interim", () =>
      page.evaluate(() => window.__micTestRig.emitFinal(window.__micTestRig.results.length - 1, "dzień dobry w czym mogę pomóc")));

    // The recognizer corrects the first word of the echo while there is noise.
    await page.evaluate(() => {
      const rig = window.__micTestRig;
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk("Wolisz kawę czy herbatę?");
      rig.emitInterim(rig.results.length, "wolę kawę");
      rig.finishTts();
      rig.rms = 0.167;
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 600);
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
    await page.waitForFunction(() => window.aimDuplex.audioState.silenceMs >= 100);
    await expectEchoRejected("Echo with a corrected first word", () =>
      page.evaluate(() => window.__micTestRig.emitFinal(window.__micTestRig.results.length - 1, "wolisz kawę czy herbatę")));

    // A final that arrives while the user is still answering is the AI's sentence, not the answer.
    await page.evaluate(() => {
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk("Dokąd chcesz jechać?");
      window.__micTestRig.finishTts();
      window.__micTestRig.rms = 0.167;
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 600);
    await expectEchoRejected("Late echo during the user's answer", () =>
      page.evaluate(() => window.__micTestRig.emitFinal(window.__micTestRig.results.length, "dokąd chcesz jechać")));
    await page.evaluate(() => { window.__micTestRig.rms = 0.005; });

    // An old echo that is still open while the AI says its next turn keeps its own sentence.
    // The same result may also take in the new turn.
    for (const ending of ["mogę podać godziny pociągów albo ceny biletów", "mogę podać godziny proszę chwilę poczekać"]) {
      await page.evaluate(tts => {
        const rig = window.__micTestRig;
        window.aimDuplex.resetVadTurnState();
        window.aimDuplex.speakSentenceChunk(tts);
        rig.emitInterim(rig.results.length, "mogę podać godziny");
        rig.finishTts();
        window.aimDuplex.speakSentenceChunk("Proszę chwilę poczekać.");
        rig.emitInterim(rig.results.length - 1, "mogę podać godziny");
        rig.finishTts();
      }, trainPromptTts);
      await expectEchoRejected("Old echo ends after the AI's next turn: " + ending, () =>
        page.evaluate(t => window.__micTestRig.emitFinal(window.__micTestRig.results.length - 1, t), ending));
    }

    // Noise across the end of the AI's sentence does not turn one wrongly heard word into an answer.
    await page.evaluate(() => {
      window.aimDuplex.resetVadTurnState();
      window.aimDuplex.speakSentenceChunk("Chcesz kupić bilet do Gdyni?");
      window.__micTestRig.rms = 0.167;
    });
    await page.waitForFunction(() => window.aimDuplex.audioState.duringTtsVoiceMs >= 100);
    await page.evaluate(() => window.__micTestRig.finishTts());
    await page.waitForFunction(() => window.aimDuplex.audioState.promotedOverlapTurn === true);
    await expectEchoRejected("Noise across the end of the AI's sentence", () => page.evaluate(() => {
      const rig = window.__micTestRig;
      rig.rms = 0.005;
      rig.emitFinal(rig.results.length, "chcesz kupić bilet do gdyni i");
    }));

    // Sends user phrases step by step and compares everything that was sent.
    // say: interim results sent by the VAD; final: final results; ai: the AI speaks while they arrive.
    async function expectSent(label, steps, expected) {
      const before = await page.locator(".msg.user").count();
      await page.evaluate(() => {
        window.aimDuplex.resetVadTurnState();
        window.__micTestRig.rms = 0.005;
        window.__phraseBase = window.__micTestRig.results.length;
      });
      for (const step of steps) {
        const users = await page.locator(".msg.user").count();
        const notes = await page.locator(".msg.note").count();
        await page.evaluate(s => {
          const rig = window.__micTestRig;
          if (s.ai) window.aimDuplex.speakSentenceChunk(s.ai);
          if (s.restart) { rig.sr.onend(); window.__phraseBase = 0; }
          const list = s.say || s.final || s.during || [];
          const isFinal = k => Boolean(s.final) || k === s.finalIndex;
          rig.results.length = window.__phraseBase;
          rig.emitMulti(window.__phraseBase, list.map((t, k) => ({index: window.__phraseBase + k, transcript: t, isFinal: isFinal(k)})));
          if (s.ai) rig.finishTts();
          if (s.say || s.voice) rig.rms = 0.167;
        }, step);
        if (step.say || step.voice) {
          await page.waitForFunction(() => window.aimDuplex.audioState.postTtsVoiceMs >= 300);
          await page.evaluate(() => { window.__micTestRig.rms = 0.005; });
        }
        if (step.rejected) await page.waitForFunction(n => document.querySelectorAll(".msg.note").length > n, notes);
        if (step.say) await page.waitForFunction(n => document.querySelectorAll(".msg.user").length > n, users);
        else await page.waitForTimeout(50);
        await waitForActiveGenDone();
        await page.evaluate(() => window.__micTestRig.finishTts());
      }
      const sent = await page.locator(".msg.user").evaluateAll((els, n) => els.slice(n).map(e => e.querySelector("div").textContent), before);
      assert.deepEqual(sent, expected, label);
    }

    await expectSent("Words added to a phrase that is still open", [
      {say: ["ile kosztuje", "bilet"]}, {say: ["ile kosztuje", "bilet", "do Gdyni"]}, {final: ["ile kosztuje bilet do Gdyni"]}
    ], ["ile kosztuje bilet", "do Gdyni"]);
    await expectSent("The same word said again after the list was shortened", [
      {say: ["ile kosztuje", "bilet"]}, {final: ["ile kosztuje bilet"]}, {final: ["ile kosztuje bilet", "bilet"]}
    ], ["ile kosztuje bilet", "bilet"]);
    await expectSent("The same phrase said again after its result vanished", [
      {say: ["ile kosztuje bilet"]}, {final: []}, {final: ["ile kosztuje bilet"]}
    ], ["ile kosztuje bilet", "ile kosztuje bilet"]);
    await expectSent("New words under an index whose words moved", [
      {say: ["ile kosztuje", "bilet"]}, {final: ["ile kosztuje bilet", "do Gdyni"]}
    ], ["ile kosztuje bilet", "do Gdyni"]);
    await expectSent("The final corrects a word", [
      {say: ["ile kosztuje", "pilot"]}, {final: ["ile kosztuje", "bilet"]}
    ], ["ile kosztuje pilot"]);
    await expectSent("The final corrects the first word and adds others", [
      {say: ["pilot"]}, {final: ["bilet do Gdyni"]}
    ], ["pilot", "do Gdyni"]);
    await expectSent("A long new phrase under an old index", [
      {say: ["ile kosztuje", "bilet"]}, {final: ["ile kosztuje", "a do Sopotu jutro rano"]}
    ], ["ile kosztuje bilet", "a do Sopotu jutro rano"]);
    await expectSent("A short new phrase under a new index", [
      {say: ["ile kosztuje bilet"]}, {final: ["ile kosztuje", "dziękuję"]}
    ], ["ile kosztuje bilet", "dziękuję"]);
    await expectSent("One result split in two", [
      {say: ["ile kosztuje bilet"]}, {final: ["ile kosztuje", "bilet"]}
    ], ["ile kosztuje bilet"]);
    await expectSent("A word added by the final is sent once", [
      {say: ["ile kosztuje"]}, {final: ["ile kosztuje bilet"]}, {final: ["ile kosztuje bilet", "poproszę"]}
    ], ["ile kosztuje", "bilet", "poproszę"]);
    await expectSent("Old echo + answer after the user's turn", [
      {ai: "Chcesz kupić bilet do Gdyni?", during: ["chcesz kupić bilet"]},
      {voice: true, during: ["chcesz kupić bilet"]},
      {during: ["chcesz kupić bilet", "poproszę"], finalIndex: 1},
      {voice: true, during: ["chcesz kupić bilet", "poproszę"], finalIndex: 1},
      {final: ["chcesz kupić bilet do gdyni nie", "poproszę"]}
    ], ["poproszę", "nie"]);
    await expectSent("AI's word added to an accepted result", [
      {ai: "Wolisz kawę czy herbatę?", during: ["proszę"]}, {say: ["proszę kawę"]}, {voice: true, during: ["proszę kawę"]}, {final: ["proszę kawę herbatę"]}
    ], ["proszę kawę", "herbatę"]);
    await expectSent("The recognizer starts a new session", [
      {restart: true, say: ["ile kosztuje bilet"]}, {final: ["ile kosztuje bilet"]}, {restart: true, final: ["a do Sopotu"]}
    ], ["ile kosztuje bilet", "a do Sopotu"]);
    await expectSent("Before the microphone is switched off", [{restart: true, say: ["ile kosztuje bilet"]}], ["ile kosztuje bilet"]);
    await page.click("#micBtn");
    await page.waitForFunction(() => /Włącz mikrofon/.test(document.getElementById("micBtn").textContent));
    await page.click("#micBtn");
    await page.waitForFunction(() => /Wyłącz mikrofon/.test(document.getElementById("micBtn").textContent));
    await expectSent("After the microphone is switched on", [{final: ["a do Sopotu"]}], ["a do Sopotu"]);

    await expectSent("New text under an earlier index", [
      {say: ["", "ile kosztuje"]}, {say: ["dzień dobry", "ile kosztuje"]}, {final: ["dzień dobry", "ile kosztuje"]}
    ], ["ile kosztuje", "dzień dobry"]);
    await expectSent("New text between a rejected echo and a sent phrase", [
      {restart: true, ai: "Chcesz kupić bilet do Gdyni?", during: ["chcesz kupić bilet"]},
      {voice: true, rejected: true, during: ["chcesz kupić bilet"]},
      {say: ["chcesz kupić bilet", "", "ile kosztuje"]},
      {say: ["chcesz kupić bilet", "dzień dobry", "ile kosztuje"]},
      {final: ["chcesz kupić bilet", "dzień dobry", "ile kosztuje"]}
    ], ["ile kosztuje", "dzień dobry"]);
    await expectSent("Numbers written as digits, then a short answer", [
      {say: ["pociąg do Gdyni o", "siedemnastej trzydzieści"]}, {final: ["pociąg do Gdyni o 17:30"]},
      {final: ["pociąg do Gdyni o 17:30", "dziękuję"]}
    ], ["pociąg do Gdyni o siedemnastej trzydzieści", "dziękuję"]);
    await expectSent("A dropped word, then a phrase that starts with the last word", [
      {say: ["ile kosztuje ten bilet"]}, {final: ["ile kosztuje bilet"]}, {final: ["ile kosztuje bilet", "bilet do Gdyni"]}
    ], ["ile kosztuje ten bilet", "bilet do Gdyni"]);
    await expectSent("Two words added to the first part", [
      {say: ["ile kosztuje", "bilet do Gdyni jutro rano"]}, {final: ["a ile to kosztuje", "bilet do Gdyni jutro rano"]}
    ], ["ile kosztuje bilet do Gdyni jutro rano"]);
    await expectSent("An old text left behind is not counted", [
      {say: ["ile kosztuje", "bilet"]}, {during: ["ile kosztuje bilet", "bilet"]},
      {say: ["ile kosztuje bilet", "bilet", "do Gdyni"]}, {final: ["ile kosztuje bilet", "bilet", "do Gdyni proszę"]}
    ], ["ile kosztuje bilet", "do Gdyni", "proszę"]);
    await expectSent("An old result that stays open", [
      {say: ["ile kosztuje bilet"]}, {during: ["ile kosztuje bilet", "a do Sopotu"], finalIndex: 1},
      {say: ["ile kosztuje bilet", "a do Sopotu", "dziękuję bardzo"], finalIndex: 1},
      {say: ["ile kosztuje bilet", "a do Sopotu", "dziękuję bardzo", "do widzenia"], finalIndex: 1}
    ], ["ile kosztuje bilet", "a do Sopotu", "dziękuję bardzo", "do widzenia"]);
    await expectSent("A sent phrase is not marked as an echo of the next AI turn", [
      {say: ["ile kosztuje bilet"]}, {ai: "Bilet do Gdyni kosztuje dwadzieścia złotych.", during: ["ile kosztuje bilet"]},
      {voice: true, during: ["ile kosztuje bilet"]}, {final: ["ile kosztuje bilet a do Gdyni"]}
    ], ["ile kosztuje bilet", "a do Gdyni"]);

    //    7i) recognition.onerror("not-allowed") immediate shutdown, repeated "network" error growing backoff
    //        with a single chat note and clean stop after 4 failures, and AudioContext failure stream cleanup.
    const srShutdown = await page.evaluate(() => {
      const sr = window.__micTestRig.sr;
      const startsBefore = sr.startCalls;
      if (sr.onerror) sr.onerror({error: "not-allowed"});
      if (sr.onend) sr.onend();
      return {
        startsBefore,
        startsAfter: sr.startCalls,
        opened: window.__micTestRig.openedTracks,
        stopped: window.__micTestRig.stoppedTracks
      };
    });
    await page.waitForFunction(() =>
      /Włącz mikrofon Full-Duplex/.test(document.getElementById("micBtn").textContent)
    );
    assert.equal(srShutdown.startsAfter, srShutdown.startsBefore, "not-allowed error must not restart SpeechRecognition");
    assert.equal(
      await page.evaluate(() => window.__micTestRig.stoppedTracks),
      srShutdown.opened,
      "MediaStreamTrack must be stopped when SpeechRecognition is refused"
    );

    // Repeated offline "network" failures: must emit ONE note, back off with growing delays, and turn off mic after 4 failures.
    const notesBeforeNetFail = await page.locator(".msg.note").count();
    await page.evaluate(() => {
      window.__micTestRig.autoNetworkFail = true;
    });
    await page.click("#micBtn");
    await page.waitForFunction(() =>
      !document.getElementById("micBtn").disabled &&
      /Włącz mikrofon Full-Duplex/.test(document.getElementById("micBtn").textContent)
    );
    const netFailReport = await page.evaluate(() => {
      window.__micTestRig.autoNetworkFail = false;
      const ts = window.__micTestRig.sr ? window.__micTestRig.sr.startTimestamps.slice() : [];
      return {
        timestamps: ts,
        opened: window.__micTestRig.openedTracks,
        stopped: window.__micTestRig.stoppedTracks,
        noteCount: document.querySelectorAll(".msg.note").length,
        lastNote: document.querySelector(".msg.note:last-of-type")?.textContent || ""
      };
    });
    assert.equal(netFailReport.timestamps.length, 4, "Expected initial start + 3 growing retries before stopping");
    const d1 = netFailReport.timestamps[1] - netFailReport.timestamps[0];
    const d2 = netFailReport.timestamps[2] - netFailReport.timestamps[1];
    const d3 = netFailReport.timestamps[3] - netFailReport.timestamps[2];
    assert.ok(d1 >= 180 && d2 > d1 + 150 && d3 > d2 + 350, `Expected growing retry delays, got ${d1.toFixed(0)}, ${d2.toFixed(0)}, ${d3.toFixed(0)} ms`);
    assert.equal(netFailReport.noteCount, notesBeforeNetFail + 1, "Expected exactly ONE chat note across repeated network failures");
    assert.match(netFailReport.lastNote, /network/);
    assert.match(netFailReport.lastNote, /wyłączono mikrofon po 4 nieudanych próbach/);
    assert.equal(netFailReport.stopped, netFailReport.opened, "MediaStreamTrack must be stopped after network retry limit");

    await page.evaluate(() => {
      window.__SavedAudioContext = window.AudioContext;
      window.AudioContext = function ThrowingAudioContext() {
        throw new Error("Syntetyczny błąd AudioContext");
      };
    });
    const tracksBeforeThrow = await page.evaluate(() => ({
      opened: window.__micTestRig.openedTracks,
      stopped: window.__micTestRig.stoppedTracks
    }));
    await page.click("#micBtn");
    await page.waitForFunction(() =>
      !document.getElementById("micBtn").disabled &&
      /Włącz mikrofon Full-Duplex/.test(document.getElementById("micBtn").textContent)
    );
    const tracksAfterThrow = await page.evaluate(() => {
      window.AudioContext = window.__SavedAudioContext;
      delete window.__SavedAudioContext;
      return {
        opened: window.__micTestRig.openedTracks,
        stopped: window.__micTestRig.stoppedTracks,
        lastNote: document.querySelector(".msg.note:last-of-type")?.textContent || ""
      };
    });
    assert.equal(tracksAfterThrow.opened, tracksBeforeThrow.opened + 1);
    assert.equal(tracksAfterThrow.stopped, tracksBeforeThrow.stopped + 1, "Opened MediaStreamTrack must be stopped if AudioContext fails");
    assert.match(tracksAfterThrow.lastNote, /Syntetyczny błąd AudioContext/);

    // 7j) Verify Worker Qwen2 pre-tokenizer U+0085 (NEL) and U+FEFF (BOM) parity with aim_lang.weights.bind.
    const pretokParity = await page.evaluate(async () => ({
      nel: await window.aimDuplex.pretokenizeInWorker("+\u0085+"),
      bom: await window.aimDuplex.pretokenizeInWorker("  \ufeff  "),
      nelSpaces: await window.aimDuplex.pretokenizeInWorker("  \u0085  "),
      bomWord: await window.aimDuplex.pretokenizeInWorker("\ufeffPolska")
    }));
    assert.deepEqual(pretokParity.nel, ["+", "\u0085", "+"]);
    assert.deepEqual(pretokParity.bom, [" ", " \ufeff", "  "]);
    assert.deepEqual(pretokParity.nelSpaces, ["  \u0085  "]);
    assert.deepEqual(pretokParity.bomWord, ["\ufeffPolska"]);

    // 8. Verify context window wrap-around past maxSeq (context_length = 44) and prompt_truncated notice.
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
      await page.fill("#chatInput", "Krótka tura " + turnIdx);
      await page.click("#sendBtn");
      await page.waitForFunction(
        expectedCount => {
          const list = document.querySelectorAll(".msg.ai");
          return list.length === expectedCount && list[list.length - 1].dataset.genState === "done";
        },
        aiBeforeWrap + turnIdx
      );
      await page.evaluate(() => window.__micTestRig.finishTts());
    }
    const wrapResetSeen = await page.evaluate(startIdx => {
      const list = Array.from(document.querySelectorAll(".msg.ai")).slice(startIdx);
      return list.some(el => el.dataset.kvReset === "1");
    }, aiBeforeWrap);
    assert.equal(wrapResetSeen, true, "Expected KV cache wrap-around reset when exceeding context_length=44");

    await page.fill("#chatInput", longPolish);
    await page.click("#sendBtn");
    await page.waitForFunction(
      expectedCount => {
        const list = document.querySelectorAll(".msg.ai");
        return list.length === expectedCount && list[list.length - 1].dataset.genState === "done";
      },
      aiBeforeWrap + 4
    );
    const truncNotes = await page.locator(".msg.note").evaluateAll(els => els.map(e => e.textContent));
    assert.ok(
      truncNotes.some(t => /przekroczyła rozmiar okna kontekstu/.test(t)),
      "Expected user-visible notice when prompt exceeds maxSeq=44"
    );
    await page.evaluate(() => window.__micTestRig.finishTts());

    // 9. Verify responsive layout across desktop, tablet, and narrow mobile widths.
    for (const width of [1150, 770, 390, 320]) {
      await page.setViewportSize({width, height: 900});
      assert.ok(
        await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
        "Viewport overflow at width " + width
      );
    }

    await page.click("#clearCacheBtn");
    await page.waitForFunction(() =>
      /Wyczyszczono pamięć podręczną/.test(document.getElementById("progressText").textContent)
    );
    assert.deepEqual(problems, []);
    console.log(
      browser.name(),
      "128/128 probes, OPFS URL-hash, prefill rollback, pause continuation, post-TTS AI-words replies, ~2.1s garbled echo, SR network backoff, U+0085/U+FEFF parity, 4 widths OK"
    );
  } finally {
    await instance.close();
  }
}

(async () => {
  const htmlBytes = fs.readFileSync(htmlPath);
  const fixtures = {
    valid: buildSyntheticGgufBuffer({layers: 2, contextLength: 512, suppressEos: true}),
    shortCtx: buildSyntheticGgufBuffer({layers: 1, contextLength: 44, suppressEos: true}),
    badLlama: buildSyntheticGgufBuffer({arch: "llama", layers: 1}),
    badQ50: buildSyntheticGgufBuffer({layers: 1, badKType: 6}),
    badBos: buildSyntheticGgufBuffer({layers: 1, addBosToken: true})
  };
  const {server, baseUrl} = await startFixtureServer(fixtures, htmlBytes);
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
