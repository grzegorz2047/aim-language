// Test the public project path locally, or the real deployment with explicit --live.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { serve } from '../site/serve.mjs';
import { checkPages, output } from './check_pages.mjs';

const require = createRequire(new URL('../site/package.json', import.meta.url));
const { chromium } = require('playwright');
const published = 'https://grzegorz2047.pl/aim-language/';
const live = process.argv[2] === '--live';
if (process.argv.length !== (live ? 3 : 2)) throw Error('Usage: node tools/pages_smoke.mjs [--live]');

function matchingBytes(remote, local, file) {
  if (remote.equals(local)) return true;
  if (!/\.(?:mjs|js|css|html|txt|svg|aim|json|webmanifest)$/.test(file)) return false;
  const normalize = data => data.toString('utf8').replaceAll('\r\n', '\n');
  return normalize(remote) === normalize(local);
}

async function verifyFiles(url, files) {
  // Check download links too, including assets the page does not load on startup.
  const hash = data => createHash('sha256').update(data).digest('hex');
  const publishedFiles = [];
  let manifest, size = 0;
  for (const file of files) {
    const path = new URL(file === 'index.html' ? './' : file, url);
    const response = await fetch(path, { redirect: 'error', signal: AbortSignal.timeout(60000) });
    assert.equal(response.status, 200, file);
    const mime = response.headers.get('content-type') || '';
    if (/\.m?js$/.test(file)) assert.match(mime, /^(application|text)\/javascript\b/i, file);
    if (file.endsWith('.wasm')) assert.match(mime, /^application\/wasm\b/i, file);
    const data = Buffer.from(await response.arrayBuffer());
    size += data.length;
    if (file === 'offline.json') {
      manifest = JSON.parse(data);
      continue;
    }
    publishedFiles.push([file, data.length, hash(data)]);
    assert.ok(matchingBytes(data, readFileSync(join(output, file)), file), 'Different content: ' + file);
  }
  // Deployment may have LF while the checkout uses CRLF. Check the actual
  // served bytes, including text, against the actual deployment manifest.
  publishedFiles.sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
  assert.deepEqual(manifest, { format: 1, version: hash(JSON.stringify(publishedFiles)), files: publishedFiles });
  assert.ok(size <= 25*1024*1024);
}

async function exercise(url, files) {
  const localChrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
  const fallback = !existsSync(chromium.executablePath()) && existsSync(localChrome) ? localChrome : undefined;
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || fallback });
  try {
    const context = await browser.newContext({ viewport: { width: 390, height: 844 }, serviceWorkers: 'block' });
    const page = await context.newPage();
    const seen = new Set();
    const errors = [];
    page.on('pageerror', err => errors.push(err.message));
    page.on('response', response => {
      if (response.status() >= 400) errors.push('HTTP ' + response.status() + ' ' + response.url());
    });
    await context.route('**/*', route => {
      const request = route.request();
      const path = request.url();
      const file = path.split(/[?#]/)[0].slice(url.length) || 'index.html';
      if (request.method() !== 'GET' || !path.startsWith(url) || !files.includes(file)) {
        errors.push('Unexpected request: ' + path);
        return route.abort();
      }
      seen.add(file);
      return route.continue();
    });

    await page.goto(url, { waitUntil: 'load', timeout: 60000 });
    assert.equal(new URL(page.url()).pathname, '/aim-language/');
    await page.evaluate(async () => { await document.fonts.ready; });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
              'The page overflows a 390 px viewport');
    const broken = await page.locator('a[href]').evaluateAll(anchors => anchors.filter(a =>
      a.hash && a.pathname === location.pathname && a.origin === location.origin &&
      !document.getElementById(decodeURIComponent(a.hash.slice(1)))).map(a => a.href));
    assert.deepEqual(broken, []);
    await page.locator('#runtime.ready, #runtime.failed').waitFor({ state: 'attached', timeout: 60000 });
    assert.ok(await page.locator('#runtime.ready').count(), 'Unable to start: ' + errors.join(', '));
    assert.deepEqual(errors, []);
    const models = ['north_raster', 'hello', 'notice', 'notes', 'crate'];
    for (const model of models) {
      for (const ext of ['aim', 'onnx']) {
        assert.ok(seen.has('examples/' + model + '.' + ext), 'Not preloaded: ' + model + '.' + ext);
      }
    }
    await context.setOffline(true);

    async function tab(name) {
      await page.locator('#tab-' + name).click();
      await page.locator('#' + name).waitFor();
      assert.equal(await page.locator('#filename').innerText(), name + '.aim');
      const code = await page.locator('#source').textContent();
      const source = readFileSync(join(output, 'examples', name + '.aim'), 'utf8');
      assert.equal(code.replaceAll('\r\n', '\n').trim(), source.replaceAll('\r\n', '\n').trim());
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
                'Mobile overflow: ' + name);
    }

    await page.locator('canvas').waitFor();
    await page.locator('#toggle').click();
    await page.locator('#phase').press('End');
    assert.equal(await page.locator('#phase').inputValue(), '255');

    // RGBA from the Python North renderer, phase 255, seed 41, polar, alpha 255.
    await page.waitForFunction(async expected => {
      const canvas = document.querySelector('canvas');
      const rgba = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', rgba));
      return Array.from(digest, n => n.toString(16).padStart(2, '0')).join('') === expected;
    }, '831d647749d3c0967f31609be5f9231147e4f1f3ff6f3e860a74b58d296654a3', { timeout: 5000 });
    await tab('hello');
    await page.locator('#say').click();
    await page.locator('#hello-answer').filter({ hasText: 'hello world' }).waitFor();

    await tab('notice');
    await page.locator('#job').fill('001923');
    await page.locator('#minutes').fill('127');
    await page.locator('#notice-form button').click();
    await page.locator('#notice-answer').filter({ hasText: /001923.*127 min\./ }).waitFor();

    await tab('notes');
    await page.locator('#sentence').fill('Kto odbierze klucze?');
    await page.locator('#notes-form button').click();
    await page.locator('#notes-answer').filter({ hasText: /^Pytanie .*Kto odbierze klucze\?$/ }).waitFor();

    await tab('crate');
    const result = page.locator('#crate-answer');
    await result.filter({ hasText: '8' }).waitFor();
    const previous = await result.innerText();
    await page.locator('#kg').press('Home');
    await page.waitForFunction(old => {
      const current = document.querySelector('#crate-answer').innerText;
      return current.length > 0 && current !== old;
    }, previous);
    await tab('north_raster');
    assert.equal(await page.locator('#error').isVisible(), false);
    assert.deepEqual(errors, []);
    assert.ok(seen.has('vendor/ort-wasm-simd-threaded.wasm'), 'WebAssembly did not load from the project');
    await context.close();
    // Test the user-visible link and opt-in installation in a separate, disposable
    // profile. The main-page test above deliberately blocks service workers.
    const installed = await browser.newContext({ viewport: { width: 320, height: 740 } });
    const studio = await installed.newPage();
    studio.on('pageerror', err => errors.push(err.message));
    await studio.goto(url);
    await studio.locator('header a[href="./mozaika.html"]').click();
    assert.equal(studio.url(), url + 'mozaika.html');
    await studio.locator('#board').waitFor();
    assert.equal(await studio.locator('#total').innerText(), '2352');
    await studio.locator('#offline').click();
    await studio.locator('#offline:enabled').waitFor({ timeout: 80000 });
    assert.match(await studio.locator('#offline-status').innerText(), /Gotowe offline/);
    await installed.setOffline(true);
    await studio.reload();
    await studio.locator('#board').waitFor();
    await studio.locator('#offline[data-ready=true]').waitFor();
    assert.equal(await studio.locator('#used').innerText(), '21');
    assert.ok(await studio.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    assert.deepEqual(errors, []);
    await installed.close();
  } finally {
    await browser.close();
  }
}

const { files } = checkPages();
const host = live ? null : await serve();
try {
  const url = host?.url || published;
  await verifyFiles(url, files);
  await exercise(url, files);
  console.log('Verified %d files and Chromium at %s', files.length, url);
} finally {
  host?.server.close();
}
