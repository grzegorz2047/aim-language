// Uruchamiaj na samodzielnym HTML przez file:// z wyłączoną siecią.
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
const target=resolve(args.find(s=>!s.startsWith('--'))??fileURLToPath(new URL('Okruch.html',import.meta.url)));
const fox=args.includes('--firefox');
const browser=fox?await firefox.launch():await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const errors=[];
try {
  const page=await browser.newPage({offline:true,viewport:{width:1250,height:840},hasTouch:true});
  page.setDefaultTimeout(10000);
  page.on('pageerror',err=>errors.push(err.message));
  page.on('request',req=>{if(/^https?:/i.test(req.url()))errors.push(req.url());});
  await page.goto(pathToFileURL(target).href);
  const el=id=>page.locator('#'+id);
  const click=id=>el(id).click();
  const content=id=>el(id).textContent();
  const cards=()=>page.locator('#cards b').allTextContents();
  const upload=data=>el('upload').setInputFiles({name:'dane.json',mimeType:'application/json',buffer:Buffer.from(data)});
  async function file(id) {
    const [download]=await Promise.all([page.waitForEvent('download'),click(id)]);
    return readFile(await download.path(),'utf8');
  }
  await el('workspace').waitFor();
  assert.ok(await el('startup').isHidden());
  const expected=['Grzanki z pomidorem','Jabłko z chrupką posypką'];
  assert.deepEqual(await cards(),expected);
  assert.match(await content('title'),/Wszystko/);
  assert.match(await content('explain'),/2 z 2/);
  assert.equal(await page.locator('#cards svg').count(),2);
  const demo=JSON.parse(await file('save'));
  const plan=await file('download');
  assert.match(plan,/Bez dodatkowych zakupów/);
  assert.match(plan,/Chleb · 4 kromki/);
  assert.match(plan,/Jogurt naturalny · 200 g/);
  assert.match(plan,/Zetrzyj połowę/);
  const pair=await page.evaluate(()=>calculate(dishes[0],dishes[2]));
  assert.equal(pair.missing,3);
  assert.deepEqual(pair.items.find(t=>t.id==='bread'),{id:'bread',a:4,b:4,buy:4,left:0});
  await page.locator('.card').first().press('Enter');
  assert.ok(await el('recipe').isVisible());
  assert.match(await content('ingredients'),/80 g/);
  await page.locator('.step input').first().check();
  await page.keyboard.press('Escape');
  await page.locator('.card').first().click();
  assert.ok(await page.locator('.step input').first().isChecked());
  await page.locator('#recipe button.solid').click();
  await el('pin').selectOption('0');
  await click('next');
  assert.ok((await cards()).includes(expected[0]));
  assert.notDeepEqual(await cards(),expected);
  await click('prev');
  assert.deepEqual(await cards(),expected);
  await el('pin').selectOption('');
  await click('more');
  assert.match(await content('title'),/zakupami/);
  assert.match(await file('download'),/\[ \] /);
  await page.locator('#missing input').first().check();
  await el('owned').check();
  assert.ok(await el('plan').isHidden());
  assert.match(await content('reason'),/brakuje/);
  await click('resolve');
  assert.ok(await el('plan').isVisible());
  await click('less');
  await click('one');
  assert.equal((await cards()).length,1);
  await click('less');
  assert.ok(await el('less').isDisabled());
  for(let i=1;i<8;i++)await click('more');
  assert.ok(await el('more').isDisabled());
  await click('demo');
  for(const bad of ['','-1','1,5','1.5','2e2','10000','<div>']) {
    await el('n-bread').fill(bad);
    assert.ok(await el('plan').isHidden());
    assert.ok(await el('save').isDisabled());
    assert.match(await content('bad'),/Chleb/);
  }
  await el('n-bread').fill('9999');
  assert.ok(await el('save').isEnabled());
  await el('n-bread').fill('0');
  assert.ok(await el('plan').isVisible());
  page.once('dialog',d=>d.dismiss());
  await click('reset');
  assert.equal(await el('n-bread').inputValue(),'0');
  page.once('dialog',d=>d.accept());
  await click('reset');
  assert.ok(await el('empty').isVisible());
  await click('add');
  await el('search').fill('swiezy szpinak');
  await el('pick-spinach').check();
  await el('search').fill('piecz');
  await el('pick-mushroom').check();
  await click('accept');
  assert.equal(await el('n-spinach').inputValue(),'100');
  assert.equal(await el('n-mushroom').inputValue(),'200');
  await page.locator('[aria-label="Usuń produkt Świeży szpinak"]').click();
  await page.locator('[aria-label="Zużyj najpierw produkt Pieczarki"]').click();
  await el('time').selectOption('5');
  assert.match(await content('reason'),/czasu/);
  await click('resolve');
  assert.equal(await el('time').inputValue(),'255');
  assert.ok(await el('plan').isVisible());
  assert.deepEqual(JSON.parse(await file('save')).items,[['mushroom',200,true]]);
  for(const bad of ['{',Buffer.from([255,254]),Buffer.alloc(16385),
    ...[{people:9},{minutes:-1},{owned:0},{items:[['__proto__',1,true]]},
      {items:[['apple',1,true],['apple',1,false]]},{items:[['bread',-1,true]]}].map(s=>JSON.stringify({...demo,...s}))]) {
    await page.evaluate(()=>document.querySelector('#file-notice').textContent='');
    await upload(bad);
    await page.waitForFunction(()=>document.querySelector('#file-notice').textContent.includes('Nie można'));
    assert.equal(await el('n-mushroom').inputValue(),'200');
  }
  page.once('dialog',d=>d.accept());
  await upload(JSON.stringify(demo));
  await el('n-bread').waitFor();
  assert.deepEqual(await cards(),expected);
  assert.deepEqual(JSON.parse(await file('save')),demo);
  await page.locator('#details summary').click();
  for(const width of [1150,860,770,390,320]) {
    await page.setViewportSize({width,height:820});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'layout '+width);
  }
  await el('jump').tap();
  await page.locator('.card').first().tap();
  assert.ok(await page.evaluate(()=>document.querySelector('#recipe').scrollWidth<=document.querySelector('#recipe').clientWidth));
  await page.locator('#recipe button.solid').tap();
  await el('about').tap();
  assert.ok(await el('help').isVisible());
  await page.keyboard.press('Escape');
  const markup=await readFile(target,'utf8');
  await page.setContent(markup.replace('const binary=', 'const binary= '));
  assert.ok(await el('workspace').isHidden());
  assert.ok(await el('startup').isVisible());
  assert.deepEqual(errors,[]);
  console.log('Okruch · '+browser.browserType().name()+' · file:// offline · 2 posiłki, zakupy, zapasy, błędy i szerokości OK');
} finally {
  await browser.close();
}
