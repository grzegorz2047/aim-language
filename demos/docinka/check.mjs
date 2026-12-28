// node demos/docinka/check.mjs [ścieżka do HTML] [--firefox]
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';

const require=createRequire(new URL('../../site/package.json',import.meta.url));
const {chromium,firefox}=require('playwright');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath())&&existsSync(chrome)?chrome:undefined;
const args=process.argv.slice(2);
const target=resolve(args.find(s=>!s.startsWith('--'))??fileURLToPath(new URL('Docinka.html',import.meta.url)));
const fox=args.includes('--firefox');
const browser=fox?await firefox.launch():await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const errors=[];
try {
  const page=await browser.newPage({offline:true,viewport:{width:1250,height:840},hasTouch:true});
  page.setDefaultTimeout(11000);
  page.on('pageerror',err=>errors.push(err.message));
  page.on('request',req=>{if(/^https?:/i.test(req.url()))errors.push(req.url());});
  await page.goto(pathToFileURL(target).href);
  const el=id=>page.locator('#'+id);
  const click=id=>el(id).click();
  const text=id=>el(id).textContent();
  const fill=(id,value)=>el(id).fill(value);
  const upload=data=>el('upload').setInputFiles({name:'projekt.json',mimeType:'application/json',buffer:Buffer.from(data)});
  async function file() {
    const [download]=await Promise.all([page.waitForEvent('download'),click('save')]);
    return JSON.parse(await readFile(await download.path(),'utf8'));
  }
  async function resize(width) {
    await page.setViewportSize({width,height:820});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'layout '+width);
  }
  function confirm(yes) {
    page.once('dialog',d=>yes?d.accept():d.dismiss());
  }
  await el('work').waitFor();
  assert.equal(await text('buy'),'2 × 2400 mm');
  assert.equal(await text('use'),'5440 mm');
  assert.equal(await text('rest'),'250,8 mm');
  assert.equal(await text('loss'),'19,2 mm');
  assert.match(await text('saving'),/1 szt/);
  assert.equal(await page.locator('.rail').count(),3);
  assert.equal(await page.locator('.rail svg').count(),3);
  assert.equal(await page.locator('.rail input').count(),6);
  await el('made0').press('Space');
  assert.ok(await el('kerf').isDisabled());
  assert.ok(await el('add-part').isDisabled());
  assert.ok(await el('shop').isDisabled());
  assert.ok(await el('length0').isDisabled());
  confirm(false);
  await click('edit');
  assert.ok(await el('made0').isChecked());
  const saved=await file();
  assert.deepEqual(saved.done,[0]);
  confirm(true);
  await click('edit');
  assert.ok(await el('kerf').isEnabled());
  assert.ok(!await el('made0').isChecked());
  confirm(true);
  await el('example').selectOption('pair');
  assert.equal(await text('buy'),'1 × 1000 mm');
  assert.equal(await text('rest'),'0 mm');
  assert.equal(await text('loss'),'2 mm');
  await fill('kerf','3');
  assert.equal(await text('buy'),'2 × 1000 mm');
  await fill('kerf','2.0');
  assert.equal(await text('buy'),'1 × 1000 mm');
  await fill('length0','999');
  assert.match(await text('problem'),/materiału/);
  assert.ok(await el('plan').isHidden());
  await fill('length0','1000');
  assert.equal(await text('loss'),'0 mm');
  assert.equal(await text('buy'),'2 × 1000 mm');
  await el('home-only').check();
  assert.match(await text('problem'),/Zapas/);
  await click('add-stock');
  await fill('s0','1000');
  assert.ok(await el('plan').isHidden());
  await click('add-stock');
  await fill('s1','1000');
  assert.equal(await text('buy'),'Nic nie dokupujesz');
  assert.equal(await text('cut-count'),'Liczba cięć · 0');
  await page.getByRole('button',{name:'Usuń zapas Z1',exact:true}).click();
  assert.ok(await el('plan').isHidden());
  await click('solve');
  assert.equal(await text('buy'),'1 × 1000 mm');
  await click('add-part');
  await fill('name1','<i>Żółta łata</i>');
  await fill('length1','0,1');
  assert.match(await text('layout'),/<i>Żółta łata/);
  assert.equal(await page.locator('.rail i').count(),0);
  await page.getByRole('button',{name:'Usuń część B',exact:true}).click();
  for(const [key,value] of [['length0',''],['length0','-1'],['length0','0'],['length0','6553,6'],
    ['length0','2e2'],['length0','0,01'],['shop','1,2.0'],['kerf','25.6'],['qty0','0'],['qty0','1.2'],['qty0','13']]) {
    const before=await el(key).inputValue();
    await fill(key,value);
    assert.ok(await el('save').isDisabled());
    assert.ok(await el('plan').isHidden());
    assert.equal(await el(key).getAttribute('aria-invalid'),'true');
    await fill(key,before);
    assert.ok(await el('plan').isVisible());
  }
  confirm(true);
  await el('example').selectOption('fit');
  assert.equal(await text('buy'),'2 × 1000 mm');
  assert.equal(await text('loss'),'0 mm');
  assert.equal(await text('rest'),'0 mm');
  await upload(JSON.stringify(saved));
  await el('edit').waitFor();
  assert.ok(await el('made0').isChecked());
  assert.equal(await el('shop').inputValue(),'2400');
  assert.deepEqual(await file(),saved);
  const other=JSON.parse(JSON.stringify(saved));
  // Nadal ten sam przydział na listwy, ale odhaczona część jest krótsza.
  other.spec.parts[0][1]='1400';
  for(const malformed of [Buffer.from([255,254]),Buffer.alloc(16385),'{}','{',
    JSON.stringify(other),JSON.stringify({...saved,done:[88]}),JSON.stringify({...saved,done:[0,0]}),
    JSON.stringify({...saved,layout:[]}),JSON.stringify({...saved,spec:{...saved.spec,only:'1'}})]) {
    await page.evaluate(()=>document.getElementById('file-notice').textContent='');
    await upload(malformed);
    await page.waitForFunction(()=>document.querySelector('#file-notice').textContent.includes('Nie można'));
    assert.ok(await el('made0').isChecked());
    assert.equal(await text('buy'),'2 × 2400 mm');
  }
  await page.emulateMedia({media:'print'});
  assert.ok(await page.locator('.editor').isHidden());
  assert.ok(await el('plan').isVisible());
  assert.ok(await el('made0').isChecked());
  await page.emulateMedia({media:'screen'});
  for(const width of [1150,860,770,390,320])await resize(width);
  await el('jump').tap();
  await el('made0').tap();
  assert.ok(await el('length0').isEnabled());
  await el('about').tap();
  assert.ok(await el('help').isVisible());
  await page.keyboard.press('Escape');
  confirm(true);
  await click('clear');
  await fill('length0','6553.5');
  await fill('shop','6553,5');
  await fill('qty0','12');
  assert.equal(await text('use'),'78642 mm');
  assert.equal(await page.locator('.rail').count(),12);
  assert.equal(await text('loss'),'0 mm');
  await resize(320);
  await click('add-part');
  await fill('length1','1');
  assert.match(await text('bad'),/12 sztuk/);
  const markup=await readFile(target,'utf8');
  await page.setContent(markup.replace('const binary=', 'const binary= '));
  assert.ok(await el('work').isHidden());
  assert.ok(await el('failure').isVisible());
  assert.deepEqual(errors,[]);
  console.log('Docinka · '+browser.browserType().name()+' · file:// offline · układy, rzaz, blokada, eksport, błędy i szerokości OK');
} finally {
  await browser.close();
}
