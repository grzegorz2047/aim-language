// Compare the actual WebAssembly runtime with Python, then check an installed snapshot offline.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { existsSync, readFileSync } from 'node:fs';
import { serve } from '../../site/serve.mjs';

const require = createRequire(new URL('../../site/package.json', import.meta.url));
const {chromium} = require('playwright');
const {models, notes} = JSON.parse(readFileSync(0,'utf8'));
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const local = !existsSync(chromium.executablePath()) && existsSync(chrome) ? chrome : undefined;
const browser = await chromium.launch({executablePath:process.env.CHROME_PATH || local});
const {url, server} = await serve();
try {
  const page = await browser.newPage({reducedMotion:'reduce'});
  page.setDefaultTimeout(20000);
  await page.goto(url);
  await page.locator('#runtime.ready').waitFor();
  await page.locator('#tab-notes').click();
  await page.locator('#sentence').fill(notes.map(row=>row.text).join('\n'));
  await page.locator('#notes-form button').click();
  await page.waitForFunction(last=>document.querySelector('#notes-answer').value.includes(last),notes.at(-1).text);
  const responses = (await page.locator('#notes-answer').innerText()).split('\n');
  assert.equal(responses.length, notes.length);
  const different = notes.filter((r,i)=>responses[i] !== r.label+(r.timed?' · termin':'')+' — '+r.text);
  console.log('UI comparisons:',notes.length,'differences:',JSON.stringify(different.map(r=>r.text)));
  assert.deepEqual(different, [], 'Python i przeglądarka zwróciły inne oznaczenia notatek.');

  // Only the two repository examples below are ever loaded.
  for (const {stem,rows} of models) {
    assert.ok(['pipeline/ticket','lab5/mosaic'].includes(stem));
    const blob = readFileSync(new URL('../'+stem+'.onnx', import.meta.url)).toString('base64');
    const actual = await page.evaluate(async ({blob,rows}) => {
      const ort = await import('./vendor/ort.wasm.min.mjs');
      const session = await ort.InferenceSession.create(Uint8Array.from(atob(blob), c=>c.charCodeAt(0)),
                                                        {executionProviders:['wasm']});
      const all = [];
      for (const {values,shape} of rows) {
        const input = new ort.Tensor('uint8',Uint8Array.from(values),shape);
        const outs = await session.run({input});
        const digests = [];
        for (const key of session.outputNames) {
          const t = outs[key];
          const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', t.data));
          digests.push([t.type,[...t.dims],Array.from(hash,v=>v.toString(16).padStart(2,'0')).join('')]);
          t.dispose();
        }
        input.dispose();
        all.push(digests);
      }
      await session.release();
      return all;
    },{blob,rows});
    assert.deepEqual(actual,rows.map(r=>r.ports));
    console.log(stem,rows.length,'calls,',actual.flat().length,'matching ports');
  }
  await page.goto(url+'mozaika.html');
  await page.locator('#offline').click();
  await page.locator('#offline[data-ready=true]').waitFor({timeout:75000});
  await page.context().setOffline(true);
  await page.goto(url);
  await page.locator('#runtime.ready').waitFor();
  await page.reload();
  await page.locator('#runtime.ready').waitFor();
  console.log('Ready after offline installation and reload: true');
} finally {
  await browser.close();
  server.close();
}
