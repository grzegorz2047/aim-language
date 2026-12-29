// Run from site/ after npm run build. Nothing in this test file is published.
import { setTimeout as delay } from 'node:timers/promises';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { chromium, firefox } from 'playwright';
import { serve } from './serve.mjs';
import { readProject, readStock, palette } from './project.mjs';

const gecko=process.argv.includes('--firefox');
const exchange=process.argv.includes('--exchange');
const local='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath()) && existsSync(local) ? local : undefined;
// A disposable regular Chromium profile enables the real installability checks.
// The default incognito context cannot offer installation.
const viewport={width:1366,height:820};
const browser=gecko ? await firefox.launch() : null;
const context=browser ? await browser.newContext({viewport,locale:'pl-PL'}) :
  await chromium.launchPersistentContext('',{channel:'chromium',executablePath:process.env.CHROME_PATH || fallback,viewport,locale:'pl-PL'});
const output=new URL('../dist/site/',import.meta.url);
const file=name=>readFileSync(new URL(name,output));
const hash=data=>createHash('sha256').update(data).digest('hex');
const original=JSON.parse(file('offline.json'));
const bytes=original.files.reduce((n,[,size])=>n+size,file('offline.json').length);
assert.ok(bytes<=48*1024*1024);
const scenarios={};
let stage='original';
const updatedLicense=Buffer.concat([file('licenses.txt'),Buffer.from('\nRevision for local test\n')]);
const files=original.files.map(([name,size,sha])=>name==='licenses.txt' ?
    [name,updatedLicense.length,hash(updatedLicense)] : [name,size,sha]);
const version=hash(JSON.stringify(files));
const updated=Buffer.from(JSON.stringify({format:1,version,files}));
const omitted={'incomplete':'project.mjs','noChat':'pracownia-czat.mjs','noModel':'examples/program-greet.onnx'};
function incomplete(missing) {
  const subset=files.filter(([name])=>name!==missing);
  return Buffer.from(JSON.stringify({format:1,version:hash(JSON.stringify(subset)),files:subset}));
}
const {server,url}=await serve(0,(path,data)=>{
  if (stage==='original') return data;
  if (path==='offline.json') return omitted[stage]?incomplete(omitted[stage]):updated;
  if (path==='licenses.txt') return updatedLicense;
  if (path==='examples/mosaic.onnx') {
    if (stage==='missing') throw Error('Missing file');
    if (stage==='network') return null;
    if (stage==='corrupt') return Buffer.alloc(data.length);
  }
  return data;
});
const app=url+'mozaika.html';
const errors=[];
const unexpected=[];
const report={browser:context.browser().version(),bytes,files:original.files.length+1,scenarios};
const q=(page,selector)=>page.locator(selector);

async function start() {
  const page=await context.newPage();
  page.setDefaultTimeout(20000);
  page.on('pageerror',err=>errors.push(String(err)));
  page.on('dialog',dialog=>dialog.accept());
  page.on('request',req=>{
    if (req.method()!=='GET' || (!req.url().startsWith(url) && !req.url().startsWith('blob:')))
      unexpected.push(req.method()+' '+req.url());
  });
  await page.goto(app);
  await ready(page);
  return page;
}

async function ready(page) {
  await page.locator('#board,#message').filter({visible:true}).first().waitFor();
  assert.ok(await page.locator('#board').isVisible(),await page.locator('#message').textContent());
  // Firefox can restore a previously enabled button while the worker is still
  // checking this page's cache. Wait for the result of init(), including false.
  await page.locator('#offline[data-ready]:enabled').waitFor();
  assert.equal(await page.locator('#total').innerText(),'2352');
  assert.equal(await page.locator('#used').innerText(),'21');
}

let lastDownload = 0;
async function download(page,id) {
  // Avoid the multiple-download limiter even on fast headless browsers.
  const button = page.locator(id);
  await button.scrollIntoViewIfNeeded();
  await button.focus();
  await delay(Math.max(0,lastDownload + 400 - Date.now()));
  if (!exchange) console.log('Offline download', id);
  const [saved]=await Promise.all([page.waitForEvent('download'),button.press('Enter')]);
  lastDownload = Date.now();
  return {name:saved.suggestedFilename(),data:await readFile(await saved.path())};
}

async function change(page,id,value) {
  await page.locator(id).selectOption(String(value));
  await page.locator('#busy').waitFor({state:'hidden'});
  assert.equal(await page.locator(id).inputValue(),String(value));
}

async function openFile(page,id,data,name='wybrany.mozaika',mimeType='application/json') {
  await page.locator(id).setInputFiles({name,buffer:data,mimeType});
  await page.locator('#busy').waitFor({state:'hidden'});
}

// Decode the actual PNG download, independently of the editor's canvas.
async function imageIds(page) {
  const {name,data}=await download(page,'#preview');
  assert.ok(name.endsWith('.png'));
  return page.evaluate(async({data,colors})=>{
    const image=await createImageBitmap(new Blob([Uint8Array.from(atob(data),c=>c.charCodeAt(0))],{type:'image/png'}));
    const canvas=document.createElement('canvas');
    canvas.width=image.width;
    canvas.height=image.height;
    const ctx=canvas.getContext('2d');
    ctx.drawImage(image,0,0);
    image.close();
    const pixels=ctx.getImageData(0,0,canvas.width,canvas.height).data;
    const ids=[];
    for (let y=6;y<canvas.height;y+=12) for (let x=6;x<canvas.width;x+=12) {
      const i=(y*canvas.width+x)*4;
      ids.push(colors.findIndex(rgb=>rgb.every((v,k)=>pixels[i+k]===v)));
    }
    return ids;
  },{data:data.toString('base64'),colors:palette.map(c=>c.rgb)});
}

async function desktop(page) {
  const test=JSON.parse(readFileSync(0,'utf8'));
  await context.setOffline(true);
  await openFile(page,'#project-file',Buffer.from(test.source));
  assert.deepEqual(await imageIds(page),test.inputIds);
  await page.locator('#board').press('Enter');
  await page.locator('#board').press(test.symbol);
  await change(page,'#level',2);
  const {data}=await download(page,'#save');
  const ids=await imageIds(page);
  assert.deepEqual(ids,test.outputIds);
  console.log(JSON.stringify({project:data.toString('utf8'),ids}));
}

async function layout(page) {
  for (const width of [320,375,620,768,1024,1366]) {
    await page.setViewportSize({width,height:820});
    await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'layout '+width);
    assert.ok(await q(page,'#board').evaluate(c=>c.getBoundingClientRect().width>0));
  }
}

async function print(page) {
  await page.evaluate(()=>{window.print=()=>{};});
  await page.locator('#print').click();
  await page.locator('#pages img').evaluate(img=>img.decode());
  const ids=await imageIds(page);
  const printInfo=await page.locator('#pages').evaluate(root=>({
    cells:Array.from(root.querySelectorAll('td'),c=>c.textContent),
    sheets:Array.from(root.querySelectorAll('section h2'),e=>e.textContent),
    legend:root.querySelectorAll('li').length,
  }));
  assert.equal(printInfo.legend,21);
  assert.equal(printInfo.cells.length,2352);
  assert.equal(printInfo.sheets.length,7);
  assert.equal(printInfo.sheets.at(-1),'Kolumny 49–56 · Wiersze 25–42');
  const sequence=[];
  for (let y=0;y<42;y+=24) for (let x=0;x<56;x+=24) {
    for (let j=y;j<Math.min(y+24,42);j++) for (let i=x;i<Math.min(x+24,56);i++) {
      sequence.push(palette[ids[j*56+i]].symbol);
    }
  }
  assert.deepEqual(printInfo.cells,sequence);
  await page.emulateMedia({media:'print'});
  const fits=await page.locator('#pages section').evaluateAll(nodes=>nodes.every(node=>
      node.scrollWidth<=Math.ceil(188*96/25.4) && node.scrollHeight<=Math.ceil(275*96/25.4)));
  assert.ok(fits,'A4 content must fit 188 × 275 mm');
  if (!gecko) {
    const pdf=await page.pdf({preferCSSPageSize:true,printBackground:true});
    const text=pdf.toString('latin1');
    assert.equal((text.match(/\/Type\s*\/Page\b/g)||[]).length,7);
    const media=[...text.matchAll(/\/MediaBox\s*\[0 0 ([\d.]+) ([\d.]+)\]/g)];
    assert.ok(media.length && media.every(m=>Math.abs(Number(m[1])-595)<2 && Math.abs(Number(m[2])-842)<2));
    report.pdfPages=7;
  }
  await page.emulateMedia({media:'screen'});
}

async function edits(page) {
  const get=id=>page.locator(id);
  const board=get('#board');
  const first=(await imageIds(page))[0];
  const next=first===0?1:0;
  await board.press('Enter');
  await board.press(palette[next].symbol);
  const {data,name}=await download(page,'#save');
  assert.ok(name.endsWith('.mozaika'));
  const corrected=readProject(data);
  assert.deepEqual([...corrected.edits],[[0,next]]);
  await board.press('Delete');
  assert.equal((await imageIds(page))[0],first);
  await board.press('Control+z');
  assert.equal((await imageIds(page))[0],next);
  await openFile(page,'#project-file',data);
  await change(page,'#level',1);
  assert.equal((await imageIds(page))[0],next);
  const kept=(await download(page,'#save')).data;
  assert.equal(JSON.parse(kept).rgb,JSON.parse(data).rgb);
  assert.equal(readProject(kept).edits.get(0),next);
  await get('#palette button').nth(next).click();
  await get('#busy').waitFor({state:'hidden'});
  assert.equal(readProject((await download(page,'#save')).data).edits.size,0);
  await get('#undo').click();
  await change(page,'#edge',24);
  assert.equal(readProject((await download(page,'#save')).data).edits.size,0);
  await get('#undo').click();
  assert.deepEqual((await download(page,'#save')).data,kept);
  for (const bad of [Buffer.from('{"height":'),Buffer.alloc(512*1024+1)]) {
    await openFile(page,'#project-file',bad);
    await get('#message').waitFor();
    assert.deepEqual((await download(page,'#save')).data,kept);
  }
  const monochrome={...JSON.parse(kept),allowed:Array(24).fill(0),edits:[]};
  monochrome.allowed[2]=1;
  await openFile(page,'#project-file',Buffer.from(JSON.stringify(monochrome)));
  assert.equal(await get('#used').innerText(),'1');
  await get('#palette button').nth(2).click();
  await get('#message').filter({hasText:'przynajmniej jeden'}).waitFor();
  assert.equal(await get('#missing').innerText(),'2352');
  await get('#stock-2').fill('2052');
  assert.equal(await get('#missing').innerText(),'300');
  const csv=(await download(page,'#export')).data;
  assert.equal(readStock(csv.toString())[2],2052);
  await get('#clear').click();
  assert.equal(await get('#missing').innerText(),'2352');
  await openFile(page,'#stock',csv,'zapasy.csv','text/csv');
  await get('#missing').filter({hasText:'300'}).waitFor();
  await openFile(page,'#stock',Buffer.from('C,1\nC,2'),'blad.csv','text/csv');
  await get('#message').filter({hasText:'symbol'}).waitFor();
  assert.equal(await get('#missing').innerText(),'300');
  await get('#all').click();
  await get('#busy').waitFor({state:'hidden'});
  await get('#restrict').click();
  await get('#busy').waitFor({state:'hidden'});
  assert.equal(await get('#enabled-count').innerText(),'8 z 24');
  await openFile(page,'#photo-file',Buffer.from('not an image'),'uszkodzony.png','image/png');
  await get('#message').filter({hasText:'PNG'}).waitFor();
  await openFile(page,'#photo-file',file('examples/toucan.png'),'zakładka.png','image/png');
  await get('#title').filter({hasText:'zakładka'}).waitFor();
  assert.equal(await get('#total').innerText(),'2352');
  const before=await imageIds(page);
  await page.evaluate(()=>{
    const edge=document.getElementById('edge');
    edge.value='160';
    edge.dispatchEvent(new Event('change'));
    document.getElementById('cancel').click();
  });
  await get('#message').filter({hasText:'Anulowano'}).waitFor();
  assert.deepEqual(await imageIds(page),before);
  await change(page,'#edge',160);
  assert.equal(await get('#total').innerText(),'19200');
  const jpeg=await page.evaluate(()=>{
    const canvas=document.createElement('canvas');
    canvas.width=canvas.height=12;
    const ctx=canvas.getContext('2d');
    ctx.fillStyle='#ffdc45';
    ctx.fillRect(0,0,12,12);
    return canvas.toDataURL('image/jpeg').split(',')[1];
  });
  await openFile(page,'#photo-file',Buffer.from(jpeg,'base64'),'żółty.jpg','image/jpeg');
  assert.equal(await get('#title').innerText(),'żółty');
  await change(page,'#edge',160);
  assert.equal(await get('#total').innerText(),'25600');
  assert.equal(await get('#used').innerText(),'1');
  await get('#symbols').check();
  await board.press('Enter');
  await board.press('End');
  await get('#cell').filter({hasText:'Kolumna 160'}).waitFor();
  await get('#fit').click();
  const tooLarge=Buffer.from(file('examples/toucan.png'));
  tooLarge.writeUInt32BE(65000001,16);
  await openFile(page,'#photo-file',tooLarge,'duży.png','image/png');
  await get('#message').filter({hasText:'65 megapikseli'}).waitFor();
  assert.equal(await get('#total').innerText(),'25600');
  return kept;
}

async function progress(page,record) {
  const get=id=>page.locator(id);
  await openFile(page,'#project-file',record);
  await get('[data-view=build]').click();
  await get('#remember').check();
  await get('#done').click();
  await get('#completion').filter({hasText:'1 / 42'}).waitFor();
  await get('#row-label').filter({hasText:'Rząd 2 z 42'}).waitFor();
  await get('#focus').selectOption({index:1});
  await get('#board').press('ArrowDown');
  await get('#row-label').filter({hasText:'Rząd 3 z 42'}).waitFor();
  assert.deepEqual((await download(page,'#save')).data,record);
  await page.reload();
  await ready(page);
  await openFile(page,'#project-file',record);
  await get('[data-view=build]').click();
  await get('#completion').filter({hasText:'1 / 42'}).waitFor();
  assert.ok(await get('#remember').isChecked());
  const key=await page.evaluate(()=>Object.keys(localStorage).find(k=>k.startsWith('aim.mozaika.rows/1/')));
  assert.match(key,/^aim\.mozaika\.rows\/1\/[a-f0-9]{64}$/);
  await get('#remember').uncheck();
  assert.equal(await page.evaluate(()=>Object.keys(localStorage).length),0);
  await page.evaluate(key=>localStorage.setItem(key,'[42]'),key);
  await openFile(page,'#project-file',record);
  await get('[data-view=build]').click();
  await get('#message').filter({hasText:'Nie można odtworzyć postępu'}).waitFor();
  assert.equal(await get('#completion').innerText(),'Gotowe 0 / 42');
  await get('#done').click();
  assert.equal(await get('#completion').innerText(),'Gotowe 1 / 42');
  assert.deepEqual((await download(page,'#save')).data,record);
}

async function stress(page) {
  const values=await page.evaluate(async()=>{
    const tasks=[];
    const observer=PerformanceObserver.supportedEntryTypes.includes('longtask') ?
      new PerformanceObserver(list=>tasks.push(...list.getEntries().map(e=>e.duration))) : null;
    observer?.observe({entryTypes:['longtask']});
    const worker=new Worker('./mosaic-worker.mjs',{type:'module'});
    let frames=0,worst=0,last=performance.now(),token;
    function tick(now) {
      frames++;
      worst=Math.max(worst,now-last);
      last=now;
      token=requestAnimationFrame(tick);
    }
    tick(last);
    const results=[];
    let stats;
    const run=()=>new Promise((resolve,reject)=>{
      worker.onerror=e=>reject(Error(e.message));
      worker.onmessage=({data})=>{
        if (data.type==='result') resolve(data);
        if (data.type==='error') reject(Error(data.message));
      };
      worker.postMessage({id:0,file:null,config:{
        edge:24,level:results.length%3,allowed:Array(24).fill(1),edits:new Map(),
      }});
    });
    try {
      for (let i=0;i<1000;i++) {
        const {stats:current,result}=await run();
        if (result.ids.length!==432 || current.calls!==i+1 || current.disposed!==current.created)
          throw Error('Niezwolony tensor lub nieoczekiwany wynik.');
        results.push(current.inferMs);
        stats=current;
      }
      await new Promise(resolve=>setTimeout(resolve,60));
    } finally {
      cancelAnimationFrame(token);
      worker.terminate();
      observer?.disconnect();
    }
    results.sort((a,b)=>a-b);
    return {calls:stats.calls,created:stats.created,disposed:stats.disposed,frames,
            slowTasksMs:observer?tasks:null,maxFrameGapMs:worst,medianMs:results[499],p95Ms:results[949]};
  });
  assert.equal(values.calls,1000);
  assert.equal(values.created,4000);
  assert.equal(values.disposed,4000);
  assert.ok(values.frames>1);
  report.worker=values;
}

async function offline(page) {
  const button=page.locator('#offline');
  await button.click();
  await page.locator('#offline:enabled').waitFor({timeout:75000});
  return page.locator('#offline-status').innerText();
}
async function recover(page) {
  await context.setOffline(true);
  await page.reload();
  await ready(page);
  await page.close();
  page=await start();
  assert.equal(await page.locator('#offline').getAttribute('data-ready'),'true');
  await page.goto(url);
  await page.locator('#runtime.ready').waitFor();
  await page.locator('#tab-hello').click();
  await page.locator('#hello-answer').filter({hasText:'hello world'}).waitFor();
  await page.goto(app);
  await ready(page);
  return page;
}

async function faults(page) {
  await context.setOffline(false);
  for (const kind of ['network','missing','corrupt',...Object.keys(omitted),...gecko?[]:['quota']]) {
    stage=kind;
    let cdp;
    if (kind==='quota') {
      cdp=await context.newCDPSession(page);
      await cdp.send('Storage.overrideQuotaForOrigin',{origin:new URL(url).origin,quotaSize:bytes+2*1024*1024});
    }
    const message=await offline(page);
    if (cdp) {
      await cdp.send('Storage.overrideQuotaForOrigin',{origin:new URL(url).origin});
      await cdp.detach();
    }
    assert.ok(message.includes('Poprzednia wersja'),kind+' '+message);
    if (kind==='quota') assert.match(message,/Brakuje miejsca/);
    if (omitted[kind]) assert.match(message,/Niepełny pakiet/);
    scenarios[kind]=message;
    await context.setOffline(true);
    await page.reload();
    await ready(page);
    const status=await page.locator('#offline-status').innerText();
    assert.ok(status.includes(original.version.slice(0,8)),kind+' '+status);
    await context.setOffline(false);
  }
  stage='upgrade';
  assert.ok((await offline(page)).includes(version.slice(0,8)));
  await context.setOffline(true);
  await page.reload();
  await ready(page);
  assert.ok((await page.locator('#offline-status').innerText()).includes(version.slice(0,8)));
  const license=await page.evaluate(async()=>await (await fetch('./licenses.txt')).text());
  assert.ok(license.endsWith('Revision for local test\n'));
  // Only the isolated test profile is cleared. No system browser data is used.
  await page.evaluate(async()=>{
    for (const name of await caches.keys()) await caches.delete(name);
    for (const registration of await navigator.serviceWorker.getRegistrations()) await registration.unregister();
  });
  await context.setOffline(false);
  stage='original';
  await page.close();
  const fresh=await start();
  assert.equal(await fresh.locator('#offline').getAttribute('data-ready'),'false');
  assert.match(await offline(fresh),/Gotowe offline/);
  await context.setOffline(true);
  await fresh.reload();
  await ready(fresh);
}

try {
  let page=await start();
  if (exchange) await desktop(page);
  else {
    await layout(page);
    console.log('Responsive layout OK');
    const manifest=JSON.parse(file('manifest.webmanifest'));
    assert.equal(new URL(manifest.start_url,url).href,app);
    for (const icon of manifest.icons) {
      const png=file(icon.src);
      assert.equal(icon.sizes,png.readUInt32BE(16)+'x'+png.readUInt32BE(20));
    }
    assert.match(await offline(page),/Gotowe offline/);
    if (!gecko) {
      const session=await context.newCDPSession(page);
      assert.deepEqual((await session.send('Page.getAppManifest')).errors,[]);
      assert.deepEqual((await session.send('Page.getInstallabilityErrors')).installabilityErrors,[]);
      await session.detach();
      report.installable=true;
    }
    page=await recover(page);
    console.log('Offline navigation OK');
    await print(page);
    console.log('Sheets OK');
    const project=await edits(page);
    console.log('Editing and inventory OK');
    await progress(page,project);
    console.log('Rows OK');
    await stress(page);
    console.log('Worker OK',report.worker);
    await faults(page);
    console.log(JSON.stringify(report));
  }
  assert.deepEqual(errors,[]);
  assert.deepEqual(unexpected,[]);
} finally {
  await context.close();
  await browser?.close();
  server.close();
}
