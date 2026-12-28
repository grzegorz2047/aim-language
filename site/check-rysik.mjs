// node site/check-rysik.mjs [--source] [--firefox]. No TCP server or remote requests.
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {extname} from 'node:path';
import {chromium,firefox} from 'playwright';

const source=process.argv.includes('--source');
const base='https://aim.invalid/aim-language/';
const bundle=new URL('../dist/site/',import.meta.url);
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath()) && existsSync(chrome)?chrome:undefined;
const browser=process.argv.includes('--firefox') ? await firefox.launch() :
  await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const context=await browser.newContext({serviceWorkers:'block',viewport:{width:1366,height:840}});
const problems=[], requests=[];
const types={'.html':'text/html; charset=utf-8','.css':'text/css','.mjs':'text/javascript',
  '.wasm':'application/wasm','.svg':'image/svg+xml','.woff2':'font/woff2',
  '.onnx':'application/octet-stream','.json':'application/json','.webmanifest':'application/manifest+json'};
let offline=false;
await context.route('**/*',async route=>{
  const req=route.request(), url=req.url(), path=url.slice(base.length).split('?')[0];
  if (!url.startsWith(base) || req.method()!=='GET' || offline ||
      !/^(?:(?:vendor|fonts|examples)\/)?[\w.-]+$/.test(path) || !types[extname(path)]) {
    problems.push(req.method()+' '+url);
    return route.abort();
  }
  requests.push(path);
  const local=source && path.startsWith('rysik.');
  try {
    const data=await readFile(new URL(path, local?import.meta.url:bundle));
    await route.fulfill({body:data, contentType:types[extname(path)]});
  } catch {
    problems.push('Missing '+path);
    await route.abort();
  }
});
const page=await context.newPage();
page.on('pageerror',e=>problems.push(e.message));
page.setDefaultTimeout(15000);
const q=selector=>page.locator(selector);
const ready=code=>q('#code').filter({hasText:new RegExp('^ID '+code+'$')}).waitFor();
const click=s=>q(s).click();
async function widthCheck() {
  const size=await page.evaluate(()=>[document.documentElement.scrollWidth,innerWidth]);
  assert.ok(size[0]<=size[1],size.join(' / '));
}
async function line(a,b) {
  const box=await q('#pad').boundingBox();
  const point=([x,y])=>[box.x+x*box.width,box.y+y*box.height];
  await page.mouse.move(...point(a));
  await page.mouse.down();
  await page.mouse.move(...point(b),{steps:20});
  await page.mouse.up();
}
try {
  await page.goto(base+'rysik.html');
  await ready(5);
  await widthCheck();
  assert.equal(await q('#name').textContent(),'Strzałka w prawo');
  assert.equal(requests.filter(p=>p.endsWith('.onnx')).length,1);
  assert.ok(requests.some(p=>p.endsWith('.wasm')));
  offline=true;
  const grid=()=>q('#grid').evaluate(c=>[...c.getContext('2d').getImageData(0,0,16,16).data].filter((v,i)=>i%4===3));
  const reference=(JSON.parse(await readFile(new URL('catalog.json',bundle),'utf8')))
    .find(p=>p.id==='lab10/rysik.aim').inputs[0].values;
  assert.deepEqual(await grid(),reference);
  for (let i=0;i<12;i++) {
    await q('#shapes button').nth(i).click();
    await ready(i);
    assert.equal(await q('#name').textContent(),await q('#shapes button').nth(i).getAttribute('title'));
  }
  const old=await grid();
  await line([.15,.85],[.85,.15]);
  await page.waitForFunction(()=>document.getElementById('code').textContent!=='');
  const ownStroke=await grid();
  assert.notDeepEqual(ownStroke,old);
  await click('#undo');
  await ready(11);
  assert.deepEqual(await grid(),old);
  await click('#clear');
  assert.ok(await q('#save').isDisabled());
  assert.equal(await q('#name').textContent(),'Brak szkicu');
  await line([.15,.85],[.85,.15]);
  await page.waitForFunction(()=>document.getElementById('code').textContent!=='');
  assert.deepEqual(await grid(),ownStroke);
  await click('#clear');
  await line([.2,.1],[.2,.9]);
  await line([.2,.9],[.8,.9]);
  await ready(12);
  assert.ok(await q('#save').isDisabled());
  await click('#clear');
  await line([.2,.5],[.8,.5]);
  await line([.5,.1],[.5,.9]);
  await ready(8);
  await q('#color').fill('#af3344');
  assert.equal(await q('#preview path').evaluate(p=>getComputedStyle(p).stroke),'rgb(175, 51, 68)');
  const [file]=await Promise.all([page.waitForEvent('download'),click('#save')]);
  const svg=await readFile(await file.path(),'utf8');
  assert.match(svg,/stroke="#af3344"/);
  assert.match(svg,/<title>Plus<\/title>/);
  assert.equal(file.suggestedFilename(),'rysik-8.svg');
  for (const width of [768,390,320]) {
    await page.setViewportSize({width,height:800});
    await widthCheck();
  }
  assert.deepEqual(problems,[]);
  console.log('Rysik | 12 wzorów, 256 wartości, odręczny plus, cofnięcie, odmowa, SVG i 4 szerokości OK.');
} catch (error) {
  console.error(problems,await q('#name').textContent(),await q('#note').textContent());
  throw error;
} finally {
  await browser.close();
}
