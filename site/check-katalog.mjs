// The published directory never includes these vectors or expected answers.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { chromium, firefox } from 'playwright';
import { serve } from './serve.mjs';

const cases = JSON.parse(readFileSync(new URL('../dist/pages-cases.json', import.meta.url)));
const live = process.argv.includes('--live');
const gecko = process.argv.includes('--firefox');
const local = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback = !existsSync(chromium.executablePath()) && existsSync(local) ? local : undefined;
const browser = gecko ? await firefox.launch() : await chromium.launch({executablePath:process.env.CHROME_PATH || fallback});
const {server,url} = live ? {url:'https://grzegorz2047.pl/aim-language/'} : await serve();
const page = await browser.newPage({locale:'pl-PL',viewport:{width:375,height:840},reducedMotion:'reduce'});
const errors = [], requests = [];
page.setDefaultTimeout(45000);
page.on('pageerror', e => errors.push(e.message));
page.on('request', r => {
  if (r.url().startsWith('blob:')) return;
  if (!r.url().startsWith(url) || r.method()!=='GET') errors.push(r.method()+' '+r.url());
  requests.push(r.url());
});
page.on('response', r => { if (r.status()>=400) errors.push(r.status()+' '+r.url()); });
const get = id => page.locator('#'+id);
async function submit() {
  await get('run').click();
  await page.locator('#status[data-state=done], #status[data-state=error]').waitFor();
  assert.equal(await get('status').getAttribute('data-state'),'done',await get('error').textContent());
  return get('result').textContent();
}
const fit = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), page.url());
try {
  const catalogURL = url+'katalog.html';
  await page.goto(catalogURL);
  await get('search').waitFor();
  await page.locator('#catalog a[data-path="hello.aim"]').waitFor();
  assert.equal(await page.locator('#catalog a[data-path]').count(),Object.keys(cases).length);
  assert.ok(!requests.some(r=>/\.(onnx|wasm)($|\?)/.test(r)));
  await fit();
  await get('search').fill('powitanie');
  await page.locator('#catalog a[data-path="greet.aim"]').click();
  await get('input-0').fill('Łucjo 🌍');
  assert.equal(await submit(),'Cześć, Łucjo 🌍!');
  await get('reset').click();
  assert.equal(await get('input-0').inputValue(),'Świecie');
  await fit();
  await get('back').click();
  assert.equal(await get('search').inputValue(),'powitanie');
  await get('clear').click();
  await page.locator('#catalog a[data-path="hello.aim"]').click();
  assert.equal(await submit(),'hello world');
  for (const id of ['source-download','model-download']) {
    const [file] = await Promise.all([page.waitForEvent('download'), get(id).click()]);
    assert.equal(await file.failure(),null);
    const suffix = id === 'source-download' ? '.aim' : '.onnx';
    assert.ok(file.suggestedFilename().endsWith(suffix));
    assert.ok(readFileSync(await file.path()).length);
  }
  await page.goto(catalogURL+'#decisions/crate.aim');
  await get('field-0-0-kg').fill('2');
  await submit();
  assert.match(await get('meaning').innerText(),/4 pkt/);
  await get('field-0-0-minimum').fill('300');
  await submit();
  assert.match(await get('meaning').innerText(),/Żaden zestaw/);
  await get('raw-mode-0').click();
  assert.match(await get('input-0').inputValue(),/^2\s+3\s+44\s+1\b/);
  await get('fields-mode-0').click();
  assert.equal(await get('field-0-0-minimum').inputValue(),'300');
  await page.goto(catalogURL+'#roadmap10/zmiana/zmiana.aim');
  await get('title').filter({hasText:'Nocna zmiana'}).waitFor();
  assert.equal(await submit(),'OK 450 min');
  await get('field-0-0-taken').selectOption('2');
  assert.match(await submit(),/^ASK .*450 min.*480 min/);
  await get('raw-mode-0').click();
  assert.equal((await get('input-0').inputValue()).trim().split(/\s+/).join(' '),'40 5 8 7 145 5 15 0 2 2');
  await get('input-0').fill('1 2');
  await get('run').click();
  await get('error').waitFor();
  assert.equal(await get('result').textContent(),'');
  await page.goto(catalogURL+'#raster/north_raster.aim');
  await get('title').filter({hasText:'Zorza'}).waitFor();
  await submit();
  assert.equal(await get('picture').getAttribute('width'),'192');
  assert.ok((await get('save-image').getAttribute('href')).startsWith('data:image/png'));
  await fit();
  await page.goto(catalogURL+'#aplikacje');
  await get('aplikacje').waitFor();
  assert.ok(await get('missing').isHidden());
  await fit();
  await page.goto(catalogURL+'#sort.aim');
  await get('title').filter({hasText:'Sortowanie'}).waitFor();
  assert.ok(await get('aplikacje').isHidden());
  // Wstrzymaj pobieranie modelu, aby anulować uruchomienie w trakcie.
  let resume;
  const held = new Promise(resolve=>{ resume = resolve; });
  await page.context().route('**/program-sort.onnx',async item=>{ await held; await item.continue().catch(()=>{}); });
  await get('input-0').fill('8 7 6 5 4 3 2 1');
  await get('run').click();
  await get('cancel').click();
  assert.equal(await get('status').getAttribute('data-state'),'idle');
  resume();
  await page.context().unroute('**/program-sort.onnx');
  await get('input-0').fill('8 3 2 3');
  assert.equal(await submit(),'2 3 3 8');

  if (!live) {
    await get('offline').click();
    await page.locator('#offline[data-ready=true]').waitFor({timeout:80000});
    await page.context().setOffline(true);
    await page.reload();
    await get('run').waitFor();
    assert.equal(await submit(),'3 7 7 19 42');
  }
  const result = await page.evaluate(async vectors => {
    const {catalog,run} = await import('./catalog-engine.mjs');
    const entries = await catalog();
    const types = {int64:BigInt64Array, int32:Int32Array, uint8:Uint8Array};
    let count = 0;
    for (const entry of entries) {
      try {
        // Exercise the actual editor and button as well as native parity.
        const $ = id => document.getElementById(id);
        const anchor = '#'+entry.id;
        if (location.hash !== anchor) {
          const changed = new Promise(resolve => addEventListener('hashchange',resolve,{once:true}));
          location.hash = anchor;
          await changed;
        }
        if ($('title').textContent !== entry.title) throw Error('Wrong link target');
        $('run').click();
        while ($('status').dataset.state === 'running') await new Promise(resolve=>setTimeout(resolve,16));
        if ($('status').dataset.state !== 'done') throw Error($('error').textContent || 'UI failed');
        if (document.documentElement.scrollWidth > innerWidth) throw Error('Horizontal page overflow');
        for (const [index,{data,results}] of vectors[entry.id].entries()) {
          if (!index) for (const port of entry.inputs) {
            if (JSON.stringify(data[port.name]) !== JSON.stringify(port.values)) throw Error('Different sample data');
          }
          const {outputs} = await run(entry,data);
          if (outputs.length !== results.length) throw Error('Wrong output count');
          for (const [i,{name,shape,type,values}] of outputs.entries()) {
            const bytes = types[type].from(values,type === 'int64' ? BigInt : Number);
            const digest = new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
            const hash = Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('');
            const expected = results[i];
            if (entry.outputs[i].name!==name || expected.type!==type || hash!==expected.hash ||
                JSON.stringify(shape)!==JSON.stringify(expected.shape)) throw Error('Mismatch '+name+' #'+index);
          }
          count++;
        }
      } catch (e) { throw Error(entry.id+' - '+e.message); }
    }
    const calc = entries.find(e=>e.id==='calc.aim');
    for (const input of [[256],[-1],[0.2],new Array(4097).fill(0)]) {
      let invalid = false;
      try { await run(calc,{input}); } catch { invalid = true; }
      if (!invalid) throw Error('Accepted invalid input');
    }
    return count;
  }, cases);
  assert.equal(result,2*Object.keys(cases).length);
  for (const id of ['pauza','dublety','czat']) {
    await page.goto(url+'pracownia.html#'+id);
    await page.locator('#'+id+'[data-ready=true]').waitFor();
    await fit();
  }
  await get('c-query').fill('Czy jest nocleg w Toruniu?');
  await get('c-send').click();
  await get('c-log').filter({hasText:'Hostel Nad Wisłą'}).waitFor();
  assert.deepEqual(errors,[]);
  console.log(gecko?'Firefox':'Chromium',url, result, 'browser runs match every native tensor. All forms passed.');
} finally {
  await browser.close();
  server?.close();
}
