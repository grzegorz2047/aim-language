// Run after "npm run build" in site/. Only mutate disposable copies.
import assert from 'node:assert/strict';
import { appendFileSync, cpSync, linkSync, mkdtempSync, renameSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { checkPages, checkPaths, output } from './check_pages.mjs';

function clone(t) {
  const parent = mkdtempSync(join(tmpdir(), 'aim-pages-'));
  t.after(() => rmSync(parent, { recursive: true, force: true }));
  const files = join(parent, 'site');
  cpSync(output, files, { recursive: true });
  return files;
}

test('the public artifact matches the intended sources', () => {
  const { files, size } = checkPages();
  assert.ok(files.includes('index.html'));
  assert.ok(files.includes('vendor/ort-wasm-simd-threaded.wasm'));
  assert.ok(size > 0);
});

test('reject an unlisted file even if hidden', t => {
  const site = clone(t);
  writeFileSync(join(site, '.extra'), 'not part of this site');
  assert.throws(() => checkPages(site), /Unexpected file/);
});

test('reject missing resources, changed models and amended notices', t => {
  const site = clone(t);
  const model = join(site, 'examples/hello.onnx');
  const moved = join(site, '..', 'held-out');
  renameSync(model, moved);
  assert.throws(() => checkPages(site), /Missing/);
  renameSync(moved, model);
  appendFileSync(model, 'extra');
  assert.throws(() => checkPages(site), /Unexpected content: examples\/hello/);
  rmSync(model);
  cpSync(join(output, 'examples/hello.onnx'), model);
  appendFileSync(join(site, 'licenses.txt'), 'extra');
  assert.throws(() => checkPages(site), /Unexpected content: licenses/);
});

test('reject linked folders and hard links to files outside the artifact', t => {
  const site = clone(t);
  const folder = join(site, 'examples');
  const moved = join(site, '..', 'backup');
  renameSync(folder, moved);
  symlinkSync(moved, folder, process.platform === 'win32' ? 'junction' : 'dir');
  assert.throws(() => checkPages(site), /directory or link/);
  rmSync(folder);
  renameSync(moved, folder);
  linkSync(join(site, 'icon.svg'), join(site, '..', 'second-name'));
  assert.throws(() => checkPages(site), /directory or link/);
});

test('developer paths are not part of a public source, page or model', () => {
  for (const path of ['X:\\Users\\example\\a', '/home/example/a', 'file:///tmp/a', '/Users/example']) {
    assert.throws(() => checkPaths(Buffer.from('\x00' + path + '\x00'), 'model'), /workspace/);
  }
  assert.doesNotThrow(() => checkPaths(Buffer.from('./examples/hello.onnx'), 'header'));
});

test('a provider FAQ URL does not mask a real local path', () => {
  const faq = 'https://timeapi.io/home/faqs';
  checkPaths(Buffer.from(faq), 'handbook');
  assert.throws(() => checkPaths(Buffer.from(faq + ' /home/example/file'), 'handbook'), /Local workspace/);
});
