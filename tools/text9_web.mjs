// Portable ONNX Runtime Web verification of language.onnx (int32[B,12]).
// Reads JSON payload from stdin, runs Chromium + WASM on a minimal local server
// without modifying site/, and prints structured JSON results to stdout.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = dirname(HERE);
const VENDOR_PRIMARY = join(ROOT, 'site', 'node_modules', 'onnxruntime-web', 'dist');
const VENDOR_FALLBACK = join(ROOT, 'dist', 'site', 'vendor');
const EXPECTED_OUTPUTS = ['scores', 'best', 'decision', 'status'];
const VENDOR_FILES = new Map([
  ['/vendor/ort.wasm.min.mjs', ['ort.wasm.min.mjs', 'text/javascript; charset=utf-8']],
  ['/vendor/ort-wasm-simd-threaded.mjs', ['ort-wasm-simd-threaded.mjs', 'text/javascript; charset=utf-8']],
  ['/vendor/ort-wasm-simd-threaded.wasm', ['ort-wasm-simd-threaded.wasm', 'application/wasm']],
]);

const HTML = `<!doctype html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; connect-src 'self'">
<title>AIM text9 web check</title>
</head>
<body><main id="status">ready</main></body>
</html>`;

function resolveVendor(fileName) {
  for (const dir of [VENDOR_PRIMARY, VENDOR_FALLBACK]) {
    const candidate = join(dir, fileName);
    if (existsSync(candidate)) return candidate;
  }
  throw new Error(`Brak pliku runtime ONNX Runtime Web: ${fileName}`);
}

function startLocalServer() {
  return new Promise((resolve, reject) => {
    const server = createServer((req, res) => {
      const path = (req.url || '/').split('?')[0];
      if (path === '/' || path === '/index.html') {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
        res.end(HTML);
        return;
      }
      const entry = VENDOR_FILES.get(path);
      if (entry) {
        try {
          const body = readFileSync(resolveVendor(entry[0]));
          res.writeHead(200, { 'Content-Type': entry[1], 'Cache-Control': 'no-store' });
          res.end(body);
        } catch (err) {
          res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end(String(err));
        }
        return;
      }
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Not found');
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}/` });
    });
  });
}

function findChrome(chromium) {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  try {
    if (existsSync(chromium.executablePath())) return undefined;
  } catch {
    // Fallback below.
  }
  const winChrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
  if (existsSync(winChrome)) return winChrome;
  return undefined;
}

function equalDigest(actual, expected) {
  if (!Array.isArray(actual) || !Array.isArray(expected) || actual.length !== expected.length) {
    return false;
  }
  for (let i = 0; i < actual.length; i += 1) {
    const a = actual[i];
    const e = expected[i];
    if (a[0] !== e[0] || a[2] !== e[2] || JSON.stringify(a[1]) !== JSON.stringify(e[1])) {
      return false;
    }
  }
  return true;
}

async function main() {
  const payload = JSON.parse(readFileSync(0, 'utf8'));
  if (!payload || typeof payload.model_path !== 'string' || !Array.isArray(payload.batches)) {
    throw new Error('Niepoprawny ładunek JSON na stdin.');
  }
  const modelBytes = readFileSync(payload.model_path);
  const actualSha = createHash('sha256').update(modelBytes).digest('hex');
  if (payload.model_sha256 && payload.model_sha256 !== actualSha) {
    throw new Error(`Niezgodny skrót SHA-256 modelu (${actualSha} != ${payload.model_sha256}).`);
  }
  const modelBase64 = modelBytes.toString('base64');

  const require = createRequire(new URL('../site/package.json', import.meta.url));
  const { chromium } = require('playwright');
  const { server, url } = await startLocalServer();
  const browser = await chromium.launch({ executablePath: findChrome(chromium) });
  try {
    const page = await browser.newPage({ reducedMotion: 'reduce' });
    page.setDefaultTimeout(30000);
    await page.goto(url);
    await page.locator('#status').waitFor();

    const result = await page.evaluate(async ({ modelBase64, batches, expectedNames }) => {
      const ort = await import('./vendor/ort.wasm.min.mjs');
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.wasm.wasmPaths = new URL('./vendor/', location.href).href;
      ort.env.logLevel = 'error';

      const raw = Uint8Array.from(atob(modelBase64), c => c.charCodeAt(0));
      const tInit0 = performance.now();
      const session = await ort.InferenceSession.create(raw, { executionProviders: ['wasm'] });
      const initMs = performance.now() - tInit0;

      const outputNames = [...session.outputNames];
      if (JSON.stringify(outputNames) !== JSON.stringify(expectedNames)) {
        await session.release();
        throw new Error(`Nieoczekiwana kolejność portów wyjściowych: ${JSON.stringify(outputNames)}`);
      }

      const outBatches = [];
      for (const batch of batches) {
        const input = new ort.Tensor('int32', Int32Array.from(batch.values), batch.shape);
        const t0 = performance.now();
        const outs = await session.run({ input });
        const elapsedMs = performance.now() - t0;

        const digests = [];
        const decoded = {};
        for (const name of outputNames) {
          const tensor = outs[name];
          const bytes = new Uint8Array(tensor.data.buffer, tensor.data.byteOffset, tensor.data.byteLength);
          const hashBuf = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
          const hex = Array.from(hashBuf, v => v.toString(16).padStart(2, '0')).join('');
          digests.push([tensor.type, [...tensor.dims], hex]);
          if (name === 'scores') {
            const rows = batch.shape[0];
            const matrix = [];
            for (let r = 0; r < rows; r += 1) {
              matrix.push(Array.from(tensor.data.slice(r * 8, (r + 1) * 8), Number));
            }
            decoded.scores = matrix;
          } else {
            decoded[name] = Array.from(tensor.data, Number);
          }
          tensor.dispose();
        }
        input.dispose();
        outBatches.push({
          name: batch.name,
          rows: batch.shape[0],
          elapsed_ms: Number(elapsedMs.toFixed(3)),
          actual_ports: digests,
          decoded,
        });
      }
      await session.release();
      return { outputNames, initMs: Number(initMs.toFixed(3)), outBatches };
    }, { modelBase64, batches: payload.batches, expectedNames: EXPECTED_OUTPUTS });

    let allOk = true;
    const reportBatches = result.outBatches.map((actual, idx) => {
      const exp = payload.batches[idx].expected_ports;
      const matched = equalDigest(actual.actual_ports, exp);
      if (!matched) allOk = false;
      const entry = {
        name: actual.name,
        rows: actual.rows,
        ports_checked: actual.actual_ports.length,
        ok: matched,
        elapsed_ms: actual.elapsed_ms,
        decoded: actual.decoded,
      };
      if (!matched) {
        entry.mismatches = { expected: exp, actual: actual.actual_ports };
      }
      return entry;
    });

    process.stdout.write(JSON.stringify({
      ok: allOk,
      model_sha256: actualSha,
      init_ms: result.initMs,
      output_names: result.outputNames,
      batches: reportBatches,
    }, null, 2) + '\n');
    process.exitCode = allOk ? 0 : 1;
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  process.stdout.write(JSON.stringify({ ok: false, error: String(err && err.stack ? err.stack : err) }) + '\n');
  process.exitCode = 1;
});
