// Strona główna, katalog i edytor po angielsku oraz zmiana języka bez utraty pracy.
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {chromium, firefox} from 'playwright';
import {serve} from './serve.mjs';

const gecko=process.argv.includes('--firefox'), live=process.argv.indexOf('--live');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath())&&existsSync(chrome)?chrome:undefined;
const browser=gecko?await firefox.launch():await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const local=live<0?await serve():null;
const url=local?local.url:process.argv[live+1]||'https://grzegorz2047.pl/aim-language/';
const errors=[];
async function visit(name,locale='en-US',viewport={width:1366,height:850}){
  const context=await browser.newContext({locale,viewport}), page=await context.newPage();
  page.setDefaultTimeout(30000);
  page.on('pageerror',e=>errors.push(name+' '+e.message));
  await page.goto(url+name,{timeout:60000});
  return page;
}
const text=(page,css)=>page.locator(css).first().textContent();
const lang=page=>page.evaluate(()=>document.documentElement.lang);
// Napisy strony poza kodem, danymi i wynikiem programu. Cytaty i nazwy własne zostają po polsku.
const polish=page=>page.evaluate(async()=>{
  // Polskie słowo zapisane w angielskim opisie programu jest celowe, np. źródło.
  const meant=await(await fetch('./catalog.en.json')).text();
  const skip='script,style,svg,noscript,option[lang],textarea,pre,[translate=no],[lang=pl]:not(html)', left=[];
  const check=value=>{
    const words=(value||'').replace(/[“"„][^”"]*[”"]/g,' ').match(/\S*[ąćęłńóśźż]\S*/gi)||[];
    left.push(...words.filter(word=>!meant.includes(word)&&!/^\(?(zł|złoty|Kraków|Gdańsk)[).,]*$/.test(word)));
  };
  (function walk(node){
    for(const child of node.childNodes){
      if(child.nodeType===3)check(child.nodeValue);
      if(child.nodeType!==1||child.matches(skip))continue;
      for(const name of ['aria-label','title','placeholder','alt'])check(child.getAttribute(name));
      walk(child);
    }
  })(document.documentElement);
  return left;
});
// Każdy stały napis strony ma polskie tłumaczenie.
const missing=page=>page.evaluate(async()=>{
  const [{pageTexts},{known}]=await Promise.all([import('./strona.mjs'),import('./teksty.mjs')]);
  return pageTexts.filter(key=>!known('pl',key)&&!/^(AIM( Language)?|GitHub|ONNX ↓|SafeTensors ↓|\d+ (g|kg|l))$/.test(key));
});
async function widths(name,ready){
  for(const locale of ['en-US','pl-PL'])for(const width of [320,360,400,401,560,561,750,751,931]){
    const page=await visit(name,locale,{width,height:700});
    await page.locator(ready).first().waitFor({state:'attached'});
    const size=await page.evaluate(()=>[document.documentElement.scrollWidth,innerWidth]);
    assert.ok(size[0]<=size[1],name+' '+locale+' '+size.join(' > '));
    const box=await page.locator('#language').boundingBox();
    assert.ok(box&&box.x>=0&&box.x+box.width<=width,name+' '+width+' wybór języka');
    const overlap=await page.evaluate(()=>{
      const boxes=[...document.querySelectorAll('.bar>*,.bar nav a')].filter(el=>el.tagName!=='NAV'&&el.offsetWidth).map(el=>el.getBoundingClientRect()).sort((a,b)=>a.left-b.left);
      return boxes.some((b,i)=>i&&b.left<boxes[i-1].right-.5);
    });
    assert.equal(overlap,false,name+' '+locale+' '+width+' nagłówek');
    await page.context().close();
  }
}

async function home(){
  const page=await visit('');
  await page.locator('.runtime.ready').waitFor();
  assert.equal(await lang(page),'en');
  assert.equal(await page.title(),'AIM · write a rule, get a working program');
  assert.deepEqual(await missing(page),[]);
  assert.equal(await text(page,'#dostawa-answer'),'9 zł');
  await page.locator('#masa').fill('0');
  await page.locator('#dostawa-answer').filter({hasText:'Enter a whole number from 1 to 5000.'}).waitFor();
  assert.match(await page.locator('#nowosci a[data-href-pl]').getAttribute('href'),/README\.md#your-first-program/);
  const patchNotes=page.locator('#nowosci a[href="./kurs.html#czytaj/docs/aim-25.md"]');
  assert.equal(await patchNotes.textContent(),'See which files to rebuild.');
  for(const tab of ['north_raster','crate','notes','hello']){
    await page.locator('#tab-'+tab).click();
    if(tab==='notes'){
      assert.ok(await page.locator('#notes .not-pl').isVisible());
      await page.locator('#notes-form button').click();
      await page.locator('#notes-answer').filter({hasText:'Task · deadline — Zamów wodę do piątku.'}).waitFor();
      await page.locator('#language').selectOption('pl');
      await page.locator('#notes-answer').filter({hasText:'Zadanie · termin — Zamów wodę do piątku.'}).waitFor();
      assert.equal(await page.locator('#notes .not-pl').isVisible(),false);
      assert.match(await page.locator('#nowosci a[data-href-pl]').getAttribute('href'),/README\.pl\.md/);
      assert.equal(await patchNotes.textContent(),'Sprawdź, które pliki wygenerować ponownie.');
      await page.locator('#language').selectOption('en');
      await page.locator('#notes-answer').evaluate(el=>{el.textContent=''});
    }
    if(tab==='crate'){
      // Suwak i jego napis zostają takie same po zmianie języka.
      await page.locator('#kg').fill('10');
      for(const [next,best] of [['pl','Najlepszy zestaw'],['en','The best set']]){
        await page.locator('#language').selectOption(next);
        await page.locator('#crate-answer').filter({hasText:best}).waitFor();
        assert.equal(await text(page,'#kg-value'),'10 kg');
      }
    }
    if(tab==='hello')await page.locator('#say').click();
    assert.deepEqual(await polish(page),[],tab);
  }
  await page.context().close();
}

async function catalogue(){
  const page=await visit('katalog.html');
  await page.locator('.card').first().waitFor();
  assert.deepEqual(await missing(page),[]);
  assert.deepEqual(await polish(page),[]);
  assert.equal(await text(page,'.card h2'),'How much does delivery cost?');
  await page.locator('#search').fill('cheapest offer');
  assert.equal(await page.locator('.card:visible').count(),1);
  await page.locator('#search').fill('');
  const ids=await page.evaluate(async()=>(await(await fetch('./catalog.json')).json()).map(p=>p.id));
  for(const id of ids){
    await page.evaluate(id=>{location.hash=id},id);
    await page.locator('#filename').filter({hasText:id}).waitFor();
    await page.locator('#run').click();
    await page.locator('#status[data-state=done]').waitFor();
    assert.match(await text(page,'#status'),/^Done · [\d.,]+ ms$/);
    assert.deepEqual(await polish(page),[],id);
    assert.doesNotMatch(await text(page,'#detail'),/Message in Polish|undefined|\{\d\}/,id);
  }
  // Zmiana języka zostawia dane i wynik.
  await page.evaluate(()=>{location.hash='decisions/delivery-index.aim'});
  await page.locator('#title').filter({hasText:'offer'}).waitFor();
  const latest=page.locator('#field-0-0-deadline');
  await latest.fill('5');
  await page.locator('#run').click();
  await page.locator('#meaning').filter({hasText:'The cheapest offer in time: no. 2 · 20 zł'}).waitFor();
  await page.locator('#language').selectOption('pl');
  await page.locator('#meaning').filter({hasText:'Najtańsza oferta na czas: nr 2 · 20 zł'}).waitFor();
  assert.equal(await latest.inputValue(),'5');
  assert.equal(await text(page,'#title'),'Najtańsza oferta na czas');
  assert.match(await text(page,'#inputs'),/Najpóźniej za ile dni/);
  assert.match(await text(page,'#status'),/^Gotowe · /);
  await latest.fill('999');
  await page.locator('#run').click();
  await page.locator('#error').filter({hasText:'podaj liczbę całkowitą'}).waitFor();
  await page.locator('#language').selectOption('en');
  await page.locator('#error').filter({hasText:'enter a whole number from'}).waitFor();
  await page.reload();
  await page.locator('#title').filter({hasText:'offer'}).waitFor();
  assert.equal(await lang(page),'en','wybór czytelnika ma zostać');
  await page.context().close();
  return ids.length;
}

async function editor(){
  const page=await visit('playground.html');
  await page.locator('#template option').nth(5).waitFor({state:'attached'});
  assert.deepEqual(await missing(page),[]);
  assert.deepEqual(await polish(page),[]);
  assert.equal(await text(page,'#template option'),'Your own program');
  await page.locator('#template').selectOption('dostawa.aim');
  assert.match(await text(page,'#hint'),/One field per line/);
  await page.locator('#compile').click();
  await page.locator('#status[data-state=done]').waitFor({timeout:125000});
  assert.equal(await text(page,'#status'),'Computed on your device.');
  assert.deepEqual(await polish(page),[]);
  assert.match(await text(page,'#timing'),/ ms$/);
  await page.locator('#code').fill('print nieznane');
  // Czas starego wyniku nie wraca po zmianie języka.
  for(const next of ['pl','en']){
    await page.locator('#language').selectOption(next);
    await page.locator('#status').filter({hasText:next==='pl'?'Kod zmieniony':'The code has changed'}).waitFor();
    assert.equal(await text(page,'#timing'),'');
  }
  await page.locator('#compile').click();
  await page.locator('#status[data-state=error]').waitFor({timeout:60000});
  assert.match(await text(page,'#status'),/^Message in Polish: /);
  page.once('dialog',dialog=>{assert.match(dialog.message(),/^Replace the code/);dialog.dismiss()});
  await page.locator('#template').selectOption('');
  await page.locator('#language').selectOption('pl');
  await page.locator('#compile').filter({hasText:'Kompiluj'}).waitFor();
  assert.equal(await page.locator('#code').inputValue(),'print nieznane');
  assert.doesNotMatch(await text(page,'#status'),/Message in Polish/);
  await page.context().close();
}
// Powolna albo nieudana sieć: katalog i edytor mają działać mimo to.
async function network(){
  for(const [name,ready] of [['katalog.html','.card h2'],['playground.html','#template option:nth-child(4)']]){
    const context=await browser.newContext({locale:'pl-PL',serviceWorkers:'block'}), page=await context.newPage();
    let release;
    const wait=new Promise(done=>{release=done});
    await page.route('**/catalog.json*',async route=>{await wait;await route.continue()});
    await page.goto(url+name);
    await page.locator('#language').selectOption('en');
    await page.waitForFunction(()=>document.documentElement.lang==='en');
    release();
    await page.locator(ready).first().waitFor({state:'attached'});
    assert.doesNotMatch(await text(page,ready),/[ąćęłńóśźż]|^Ile/);
    await context.close();
    const other=await browser.newContext({locale:'en-US',serviceWorkers:'block'}), poor=await other.newPage();
    await poor.route('**/catalog.en.json*',route=>route.abort());
    await poor.goto(url+name);
    await poor.locator(ready).first().waitFor({state:'attached'});
    assert.match(await text(poor,'.bar nav a'),/Examples/);
    if(name==='katalog.html'){
      await poor.locator('.card').first().click();
      await poor.route('**/*.onnx*',route=>route.abort());
      await poor.locator('#run').click();
      await poor.locator('#status[data-state=error]').waitFor();
      assert.doesNotMatch(await text(poor,'#error'),/Message in Polish/);
    }
    await other.close();
  }
  const context=await browser.newContext({locale:'pl-PL',serviceWorkers:'block'}), page=await context.newPage();
  await page.goto(url+'katalog.html');
  await page.locator('.card').first().waitFor();
  await page.route('**/catalog.en.json*',route=>route.abort());
  await page.locator('#language').selectOption('en');
  await page.waitForFunction(()=>document.getElementById('language').value==='pl');
  assert.equal(await lang(page),'pl');
  await page.reload();
  assert.equal(await lang(page),'pl','nieudana zmiana nie może się zapisać');
  await context.close();
}
try{
  for(const name of ['','katalog.html','playground.html'])for(const [locale,expected] of [['pl-PL','pl'],['ja-JP','en']]){
    const page=await visit(name,locale);
    assert.equal(await lang(page),expected);
    assert.match(await text(page,'.bar nav a'),expected==='pl'?/Przykłady/:/Examples/);
    await page.context().close();
  }
  const [count]=await Promise.all([catalogue(),home(),editor(),network(),
    widths('','#pracownia'),widths('katalog.html','.card'),widths('playground.html','#code')]);
  assert.deepEqual(errors,[]);
  console.log((gecko?'Firefox':'Chromium')+' '+url+' strona, katalog ('+count+' programów) i edytor po angielsku, telefon i zmiana języka OK');
}finally{await browser.close();local?.server.close()}
