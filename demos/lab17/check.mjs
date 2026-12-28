// node demos/lab17/check.mjs [plik HTML] [--firefox]
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {existsSync} from 'node:fs';
import {readFile,mkdtemp,open,unlink,rmdir} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {tmpdir} from 'node:os';

const require=createRequire(new URL('../../site/package.json',import.meta.url));
const {chromium,firefox}=require('playwright');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath())&&existsSync(chrome)?chrome:undefined;
const args=process.argv.slice(2);
const target=resolve(args.find(s=>!s.startsWith('--'))??fileURLToPath(new URL('Nagrania.html',import.meta.url)));
const fox=args.includes('--firefox');
const browser=fox?await firefox.launch():await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const folder=await mkdtemp(join(tmpdir(),'aim-wave-')),path=join(folder,'dwie-godziny.wav');
const errors=[];
const hz=8000;
const header=seconds=>{
  const n=seconds*hz*2,h=Buffer.alloc(44);
  h.write('RIFF');h.writeUInt32LE(36+n,4);h.write('WAVEfmt ',8);
  h.writeUInt32LE(16,16);h.writeUInt16LE(1,20);h.writeUInt16LE(1,22);
  h.writeUInt32LE(hz,24);h.writeUInt32LE(hz*2,28);h.writeUInt16LE(2,32);
  h.writeUInt16LE(16,34);h.write('data',36);h.writeUInt32LE(n,40);
  return h;
};
try {
  // Prawdziwy plik 115 200 044 B, w tym dźwięk przecinający granicę dwóch bloków.
  const file=await open(path,'wx');
  try {
    await file.truncate(44+7200*hz*2);
    await file.write(header(7200),0,44,0);
    for(const [a,b] of [[65.4,65.72],[3599.90,3600.20],[7199.60,7200]]) {
      const signal=Buffer.alloc(Math.round((b-a)*hz)*2,19);
      await file.write(signal,0,signal.length,44+Math.round(a*hz)*2);
    }
  } finally {await file.close();}
  const page=await browser.newPage({offline:true,viewport:{width:1250,height:840},hasTouch:true});
  page.setDefaultTimeout(20000);
  page.on('pageerror',err=>errors.push(err.message));
  page.on('request',req=>{if(/^https?:/i.test(req.url()))errors.push(req.url());});
  await page.addInitScript(()=>{
    const original=Blob.prototype.arrayBuffer;
    window.reads={max:0,total:0};
    Blob.prototype.arrayBuffer=async function() {
      if(this.size>1048576)throw Error('Próba wczytania bloku większego niż 1 MiB');
      window.reads.max=Math.max(window.reads.max,this.size);
      window.reads.total+=this.size;
      if(window.slow&&this.size>100000)await new Promise(r=>setTimeout(r,350));
      return original.call(this);
    };
  });
  await page.goto(pathToFileURL(target).href);
  const el=id=>page.locator('#'+id),click=id=>el(id).click(),text=id=>el(id).textContent();
  const idle=()=>page.waitForFunction(()=>!document.getElementById('open').disabled);
  const marks=()=>page.locator('.hit .times b').allTextContents();
  const first=page.locator('.play').first();
  async function download(id) {
    const [item]=await Promise.all([page.waitForEvent('download'),click(id)]);
    return readFile(await item.path());
  }
  const upload=data=>el('upload').setInputFiles({name:'mały.wav',mimeType:'audio/wav',buffer:data});
  await idle();
  assert.deepEqual(await marks(),['00:00:04,000','00:00:14,400','00:00:45,800','00:01:01,500']);
  await el('player').evaluate(a=>a.muted=true);
  assert.ok(await el('playback').isHidden());
  await first.press('Enter');
  await page.waitForFunction(()=>document.querySelector('audio').readyState>=1);
  assert.ok(await el('player').evaluate(el=>el.duration>2.88&&el.duration<2.92));
  const clip=await download('download');
  assert.equal(clip.readUInt32LE(40),16000*2*2.9);
  assert.equal(clip.length,44+clip.readUInt32LE(40));
  await click('stop');
  await page.locator('#hit2 input').check();
  await el('sort').selectOption('peak');
  assert.equal((await marks())[0],'00:00:14,400');
  assert.equal((await download('labels')).toString(),'14.400000\t16.900000\tZdarzenie 2\r\n');
  assert.match((await download('csv')).toString(),/2;14,400000;16,900000;2,500000;-13/);
  await click('uncheck');
  assert.equal((await download('labels')).toString().trim().split('\n').length,4);
  await el('sort').selectOption('time');
  const initialReads=await page.evaluate(()=>window.reads.total);
  await el('bridge').fill('0');await click('go');await idle();
  assert.equal((await marks()).length,5);
  await el('minimum').fill('20');await click('go');await idle();
  assert.equal((await marks()).length,6);
  await el('minimum').fill('17');await click('go');await idle();
  assert.match(await text('error'),/20 ms/);
  assert.equal((await marks()).length,6);
  await click('reset');await el('db').press('End');await click('go');await idle();
  assert.equal((await marks()).length,0);
  assert.match(await text('advice'),/Szczyt/);
  await click('reset');await click('go');await idle();
  assert.equal(await page.evaluate(()=>window.reads.total),initialReads);
  await upload(Buffer.alloc(50));
  await idle();
  assert.match(await text('error'),/WAV/);
  assert.equal((await marks()).length,4);
  await page.evaluate(()=>window.slow=true);
  await el('upload').setInputFiles(path);
  await el('cancel').waitFor();
  await click('cancel');await idle();
  assert.match(await text('error'),/Przerwano/);
  await page.evaluate(()=>{window.slow=false;window.reads={max:0,total:0};});
  await el('upload').setInputFiles(path);await idle();
  assert.deepEqual(await marks(),['00:01:05,400','00:59:59,900','01:59:59,600'],await text('error'));
  const stats=await page.evaluate(()=>window.reads);
  assert.equal(stats.total,115200044);
  assert.ok(stats.max<=1048576);
  await el('mode').selectOption('rms');await click('go');await idle();
  assert.equal((await marks()).length,3);
  assert.equal(await page.evaluate(()=>window.reads.total),stats.total);
  await page.locator('.play').last().click();
  await page.waitForFunction(()=>!document.querySelector('#download').disabled);
  assert.match(await text('clip-time'),/02:00:00,000/);
  assert.equal((await download('download')).length,44+Math.round(1.4*hz)*2);
  await click('stop');
  await upload(Buffer.concat([header(31),Buffer.alloc(31*hz*2,32)]));await idle();
  await first.click();
  await page.waitForFunction(()=>!document.querySelector('#download').disabled);
  assert.equal((await download('download')).length,44+12*hz*2);
  await click('later');
  assert.match(await text('clip-time'),/00:00:12,000/);
  await click('later');
  assert.match(await text('clip-time'),/00:00:31,000/);
  await click('stop');await click('demo');await idle();
  for(const width of [1150,860,770,390,320]) {
    await page.setViewportSize({width,height:820});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'layout '+width);
  }
  await el('jump').tap();await first.tap();
  assert.ok(await el('playback').isVisible());
  await el('stop').tap();
  await el('about').tap();
  assert.ok(await el('help').isVisible());
  await page.keyboard.press('Escape');
  await click('clear');
  assert.ok(await el('hits').isHidden());
  assert.equal(await text('filename'),'Wybierz nagranie');
  const markup=await readFile(target,'utf8');
  await page.setContent(markup.replace('const binary=', 'const binary= '));
  assert.ok(await el('workspace').isHidden());
  assert.ok(await el('error').isVisible());
  assert.deepEqual(errors,[]);
  console.log('Nagrania · '+browser.browserType().name()+' · offline · WAV 2 h · odczyt',stats.total,'B, największy blok',stats.max,'B · OK');
} finally {
  await browser.close();
  if(existsSync(path))await unlink(path);
  await rmdir(folder);
}
