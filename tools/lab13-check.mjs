// node tools/lab13-check.mjs [--source] [--firefox] [--live-llama | --managed LLAMA_SERVER QWEN_FILE]
// By default every request is handled in memory, including the mock Qwen response.
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {readFile,writeFile} from 'node:fs/promises';
import {extname} from 'node:path';
import {createRequire} from 'node:module';
import {serveDuet} from './lab13-local.mjs';
import {launcher,flags,evidence,firstGPU} from './lab13-launcher.mjs';
import {decode,encode,exampleNote,longest,parseDraft,providers,requestFor,warnings} from '../site/lab13-core.mjs';

const require=createRequire(new URL('../site/package.json',import.meta.url));
const {chromium,firefox}=require('playwright');
const source=process.argv.includes('--source');
const index=process.argv.indexOf('--managed');
const managed=index===-1?null:await launcher(process.argv[index+1],process.argv[index+2]);
const measured=[];
const live=!!managed || process.argv.includes('--live-llama');
assert.equal(firstGPU('Available devices:\n  (none)'),null);
assert.equal(firstGPU('  Vulkan0: GPU'), 'Vulkan0');
assert.throws(()=>flags('gpu',null));
assert.throws(()=>evidence('offloaded 0/25 layers to GPU'));
assert.throws(()=>evidence('offloading 23 repeating layers to GPU'));
assert.equal(evidence('offloaded 25/25 layers to GPU'),'25/25');
const bundle=new URL('../dist/site/',import.meta.url);
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath()) && existsSync(chrome)?chrome:undefined;
const task={name:'Napoje',minutes:5};
assert.deepEqual(encode([task],null),[1,5,...Array(23).fill(0),255,255]);
assert.throws(()=>encode([task],65535));
assert.throws(()=>requestFor('https://outside.invalid','woda'));
for (const bad of [[],[task,{}],[{name:' ',minutes:1}],[{...task,minutes:256}],
                   [{...task,minutes:1.5}],[{...task,url:'x'}],Array(25).fill(task)])
  assert.throws(()=>parseDraft(JSON.stringify({tasks:bad})));
assert.ok(warnings('Napoje 5 min, woda 5 min',[task]).length);
const references=JSON.parse(await readFile(new URL('../examples/lab13/notes.json',import.meta.url)));
let swaps=0,renames=0;
for (const {note,expected} of references) {
  const list=expected.map(([name,minutes])=>({name,minutes}));
  const uncertain=tasks=>warnings(note,tasks).some(s=>s.includes('nazwy i czasu razem'));
  assert.ok(!uncertain(list));
  assert.ok(!uncertain([...list].reverse()));
  for (const [i,a] of list.entries()) {
    if (!a.minutes) continue;
    const renamed=structuredClone(list);
    renamed[i].name='wymyślone zadanie';
    assert.ok(uncertain(renamed));
    renames++;
    for (let j=0;j<i;j++) {
      if (!list[j].minutes || list[j].minutes===a.minutes) continue;
      const swapped=structuredClone(list);
      [swapped[i].minutes,swapped[j].minutes]=[list[j].minutes,a.minutes];
      assert.ok(uncertain(swapped));
      swaps++;
    }
  }
}
assert.deepEqual([swaps,renames],[20,25]);
assert.throws(()=>decode([task],null,[{name:'output',values:[1,1,1,0,1]},
  {name:'status',values:[0]},{name:'path',values:[3]}]));
await assert.rejects(()=>longest([task],0,18,async()=>({verdict:0})));
for (const target of [0,1,23,254,255]) {
  const best=await longest([task],0,260,async x=>({verdict:x[0].minutes<=target?1:2}));
  assert.equal(best,target);
}

const browser=process.argv.includes('--firefox') ? await firefox.launch() :
  await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const localServer=live?await serveDuet({port:0,source,managed}):null;
const base=live?localServer.base:'https://aim.invalid/aim-language/';
const context=await browser.newContext({serviceWorkers:'block',viewport:{width:1366,height:840},hasTouch:true});
const problems=[],requests=[],posts=[];
const types={'.html':'text/html; charset=utf-8','.css':'text/css','.mjs':'text/javascript',
  '.wasm':'application/wasm','.svg':'image/svg+xml','.woff2':'font/woff2',
  '.onnx':'application/octet-stream','.json':'application/json','.webmanifest':'application/manifest+json'};
let offline=false,expectPost=false;
const fake='{"tasks":[{"name":"Kanapki","minutes":20},{"name":"Napoje","minutes":5},{"name":"Pakowanie","minutes":10}]}';
await context.route('**/*',async route=>{
  const req=route.request(),url=req.url(),path=url.slice(base.length).split('?')[0];
  if (live && path==='lab13-ready' && !offline && req.method()==='GET') return route.continue();
  if (expectPost && url===(live?base+'lab13-local':providers.llama.url) && ['POST','OPTIONS'].includes(req.method())) {
    if (req.method()==='POST') posts.push(req.postDataJSON());
    if (live) return route.continue();
    return route.fulfill({status:200,headers:{'Access-Control-Allow-Origin':new URL(base).origin,
        'Access-Control-Allow-Headers':'Content-Type','Access-Control-Allow-Methods':'POST'},
        json:{choices:[{message:{content:fake}}]}});
  }
  if (!url.startsWith(base) || req.method()!=='GET' || offline ||
      !/^(?:(?:vendor|fonts|examples)\/)?[\w.-]+$/.test(path) || !types[extname(path)]) {
    problems.push(req.method()+' '+url);
    return route.abort();
  }
  requests.push(path);
  if (live) return route.continue();
  try {
    const local=source && path.startsWith('lab13');
    const data=await readFile(new URL(path,local?new URL('../site/',import.meta.url):bundle));
    await route.fulfill({body:data, contentType:types[extname(path)]});
  } catch {
    problems.push('Missing '+path);
    await route.abort();
  }
});
const page=await context.newPage();
page.on('pageerror',e=>problems.push(e.message));
page.on('console',m=>{if (m.type()==='error') console.error(m.text().slice(0,200));});
page.setDefaultTimeout(15000);
const q=selector=>page.locator(selector);
const ready=()=>q('#outcome[aria-busy=false]').waitFor();
const click=s=>q(s).click();
const text=s=>q(s).textContent();
async function widthCheck() {
  const size=await page.evaluate(()=>[document.documentElement.scrollWidth,innerWidth]);
  assert.ok(size[0]<=size[1],size.join(' / '));
  for (const [panel,inside] of [['.entry','#items'],['.outcome','#message']]) {
    const box=await q(panel).boundingBox(),content=await q(inside).boundingBox();
    assert.ok(content.width>=box.width-50,panel+' squeezed its content');
  }
}
try {
  if (localServer) {
    const url=localServer.base+'lab13-local';
    const origin=new URL(localServer.base).origin;
    const send=(origin,body)=>fetch(url,{method:'POST',
      headers:{'Origin':origin,'Content-Type':'application/json','X-Duet-Request':'1'},body});
    assert.equal((await send('https://outside.invalid','{}')).status,403);
    assert.equal((await send(origin,'{"key":"outside","note":"abc"}')).status,400);
    assert.equal((await send(origin,'a'.repeat(7000))).status,413);
  }
  await page.goto(base+'lab13.html');
  await ready();
  // The note editor uses a separate font subset for Polish. Some browsers
  // request it only after opening the editor. Load all declared faces before
  // blocking the network, as the full offline installation does.
  await page.evaluate(async () => {
    await Promise.all(Array.from(document.fonts,face=>face.load()));
    await document.fonts.ready;
  });
  assert.ok(requests.includes('fonts/jetbrains-mono-latin-ext-wght-normal.woff2'));
  await widthCheck();
  assert.match(await text('#message'),/24 min/);
  assert.equal(await q('#teams input').count(),5);
  assert.ok(requests.some(p=>p.endsWith('.wasm')));
  assert.equal(requests.filter(p=>p.endsWith('.onnx')).length,1);
  assert.equal(posts.length,0);
  offline=true;
  await q('#teams input').first().check();
  assert.match(await text('#progress'),/1 z 5/);
  const [file]=await Promise.all([page.waitForEvent('download'),click('#save')]);
  const report=await readFile(await file.path(),'utf8');
  assert.match(report,/\[x\]/);
  assert.match(report,/Duet · 24 min/);
  await click('#probe');
  await ready();
  assert.match(await text('#sensitivity'),/13 min/);
  await q('#deadline').fill('23');
  assert.ok(await q('#result').isHidden());
  await click('#plan');
  await ready();
  assert.match(await text('#message'),/Nie zdążycie/);
  await click('#retry');
  await ready();
  assert.match(await text('#message'),/24 min/);
  assert.ok(await q('#margin').isHidden());
  await page.setViewportSize({width:390,height:844});
  await widthCheck();
  await q('#assistant summary').tap();
  await click('#sample-note');
  await click('#prompt');
  assert.ok((await q('#command').inputValue()).includes(exampleNote));
  await q('#raw').fill('{"tasks":[{"name":"<img src=x onerror=alert()>","minutes":0}]}');
  await click('#review');
  assert.equal(await q('#draft-list img').count(),0);
  assert.match(await text('#draft-note'),/Brakuje czasu/);
  assert.equal(posts.length,0);
  await q('#note').fill('Napoje 20 min. Kanapki 5 min. Pakowanie 10 min.');
  assert.equal(await q('#raw').inputValue(),'');
  await click('#review');
  assert.ok(await q('#use-draft').isHidden());
  await q('#raw').fill(fake);
  await click('#review');
  assert.match(await text('#draft-note'),/Sprawdź pozycje 1, 2/);
  await click('#sample-note');
  assert.equal(await q('#raw').inputValue(),'');
  assert.ok(await q('#use-draft').isHidden());
  await q('#raw').fill('{"tasks":[{"name":"woda","minutes":700}]}');
  await click('#review');
  assert.ok(await q('#use-draft').isHidden());
  expectPost=true;
  const first=performance.now();
  await click('#ask');
  await page.waitForFunction(()=>!document.getElementById('ask').disabled, null,{timeout:65000});
  assert.equal(posts.length,1,await text('#ask-state'));
  assert.deepEqual(posts[0],managed?{key:'llama',note:exampleNote,mode:'cpu'}:
    live?{key:'llama',note:exampleNote}:requestFor('llama',exampleNote).body);
  const content=await q('#raw').inputValue();
  if (live) console.log('Qwen',content);
  if (managed) {
    assert.match(await text('#ask-state'),/CPU/);
    measured.push({mode:'cpu',elapsedMs:Math.round(performance.now()-first),
      confirmation:await text('#ask-state'),content});
    await q('#device').selectOption('gpu');
    if (managed.gpu) {
      const second=performance.now();
      await click('#ask');
      await page.waitForFunction(()=>!document.getElementById('ask').disabled,null,{timeout:65000});
      console.log(await text('#ask-state'),await q('#raw').inputValue());
      assert.match(await text('#ask-state'),/warstwy na GPU [1-9]/);
      assert.equal(posts[1].mode,'gpu');
      measured.push({mode:'gpu',elapsedMs:Math.round(performance.now()-second),
        confirmation:await text('#ask-state'),content:await q('#raw').inputValue()});
    } else {
      assert.ok(await q('#ask').isDisabled());
      assert.match(await text('#device-state'),/Wybierz CPU ręcznie/);
      await q('#device').selectOption('cpu');
      assert.ok(await q('#ask').isEnabled());
    }
  }
  expectPost=false;
  assert.equal(await q('#draft-list li').count(),3,await text('#ask-state')+' '+content);
  assert.equal(await q('#items .task').count(),5);
  await q('#use-draft').tap();
  assert.equal(await q('#items .task').count(),3);
  assert.ok(await q('#result').isHidden());
  await q('#deadline').fill('20');
  await q('#plan').tap();
  await ready();
  assert.match(await text('#message'),/20 min/);
  await click('#undo');
  assert.equal(await q('#items .task').count(),5);
  await click('#empty');
  await q('#items input').first().fill('Pierwsze');
  await q('#items input').nth(1).fill('256');
  await click('#plan');
  assert.match(await text('#message'),/255/);
  await q('#items input').nth(1).fill('6');
  await q('#deadline').fill('6');
  await q('#deadline').press('Enter');
  await ready();
  assert.match(await text('#message'),/6 min/);
  await click('#add');
  assert.equal(await q('#items .task').count(),2);
  await q('#items button').first().click();
  assert.equal(await q('#items .task').count(),1);
  await click('#example');
  await ready();
  await click('#assistant summary');
  for (const width of [768,390,320]) {
    await page.setViewportSize({width,height:800});
    await widthCheck();
  }
  assert.deepEqual(problems,[]);
  if (managed && process.argv.includes('--report')) {
    const target=process.argv[process.argv.indexOf('--report')+1];
    await writeFile(target,JSON.stringify({input:exampleNote,measured},null,2)+'\n',{flag:'wx'});
  }
  console.log('Duet OK · planner ONNX · '+(live?'local llama.cpp':'Qwen mock')+' · deadline · what-if · export · keyboard · touch · 4 sizes');
} catch (error) {
  console.error(problems,await text('#message'),await text('#ask-state'));
  throw error;
} finally {
  await browser.close();
  localServer?.server.close();
  localServer?.server.closeAllConnections();
}
