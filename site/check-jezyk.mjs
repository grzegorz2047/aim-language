// Język dokumentacji według przeglądarki, wybór czytelnika i komplet odnośników.
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {chromium, firefox} from 'playwright';
import {serve} from './serve.mjs';

const gecko=process.argv.includes('--firefox'), live=process.argv.indexOf('--live');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath())&&existsSync(chrome)?chrome:undefined;
const browser=gecko?await firefox.launch():await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const local=live<0?await serve():null;
const url=local?local.url+'kurs.html':process.argv[live+1]||'https://grzegorz2047.pl/aim-language/kurs.html';
const errors=[];
async function visit(locale,hash='',viewport={width:1366,height:850}){
  const context=await browser.newContext({locale,viewport}), page=await context.newPage();
  page.setDefaultTimeout(20000);
  page.on('pageerror',e=>errors.push(locale+' '+e.message));
  await page.goto(url+hash,{timeout:60000});
  await page.locator('#toc a').first().waitFor({state:'attached'});
  return page;
}
const text=(page,css)=>page.locator(css).first().textContent();
const lang=page=>page.evaluate(()=>document.documentElement.lang);
const fit=async page=>{
  const [width,view]=await page.evaluate(()=>[document.documentElement.scrollWidth,innerWidth]);
  assert.ok(width<=view,page.url()+' '+width+' > '+view);
};
try{
  for(const [locale,expected,course] of [['en-US','en','Course'],['pl-PL','pl','Kurs'],['ja-JP','en','Course']]){
    const page=await visit(locale);
    assert.equal(await lang(page),expected,locale);
    assert.equal(await text(page,'#course'),course);
    assert.equal(await page.locator('#language').inputValue(),expected);
    await page.context().close();
  }
  const page=await visit('en-US');
  const title=await text(page,'#title');
  await page.locator('#run').click();
  await page.locator('#state[data-kind=done]').waitFor({timeout:125000});
  assert.equal(await text(page,'#output'),'hello world');
  assert.equal(await text(page,'#state'),'Computed on your device');
  await page.locator('#code').fill('print "Zostaje"');
  await page.locator('#language').selectOption('pl');
  await page.locator('#course').filter({hasText:'Kurs'}).waitFor();
  assert.notEqual(await text(page,'#title'),title);
  assert.equal(await page.locator('#code').inputValue(),'print "Zostaje"');
  await page.reload();
  await page.locator('#toc a').first().waitFor({state:'attached'});
  assert.equal(await lang(page),'pl','wybór czytelnika ma zostać po odświeżeniu');
  await page.locator('#language').selectOption('en');
  await page.locator('#course').filter({hasText:'Course'}).waitFor();

  // Angielski interfejs we wszystkich lekcjach nie zostawia polskich napisów strony.
  const ids=await page.evaluate(async()=>(await(await fetch('./kurs.en.json')).json()).map(l=>l.id));
  for(const id of ids){
    await page.evaluate(id=>{location.hash=id},id);
    await page.locator('#toc a[href="#'+id+'"][aria-current=page]').waitFor({state:'attached'});
    const left=await page.evaluate(()=>[...document.querySelectorAll('header,#panel,.meta,.step,#actions,#entry label,#inputTitle,#mode,#quiz button,#ref,.right,#filterTests>:not(#caseRows)')]
      .filter(el=>!el.hidden).map(el=>el.textContent+' '+(el.getAttribute('aria-label')||'')+' '+(el.placeholder||''))
      .join(' ').replace('PL · Polski','').match(/\S*[ąćęłńśźż]\S*/gi)||[]);
    assert.deepEqual(left,[],id);
  }
  await page.evaluate(()=>{location.hash='prog-temperatury'});
  await page.locator('#toc a[href="#prog-temperatury"][aria-current=page]').waitFor({state:'attached'});
  assert.equal(await page.locator('#values input').inputValue(),'1.5');
  await page.locator('#values input').fill('60.1');
  await page.locator('#run').click();
  await page.locator('#state[data-kind=error]').waitFor();
  assert.equal(await text(page,'#state'),'Temperature (°C): enter a number from -60.0 to 60.0.');

  // Każdy odnośnik wewnątrz podręcznika prowadzi do istniejącego artykułu i rozdziału.
  const broken=await page.evaluate(async()=>{
    const get=async name=>(await fetch('./'+name)).json();
    const base=await get('poradniki.json'), translated=await get('poradniki.en.json');
    const bad=[], ids=html=>new Set([...new DOMParser().parseFromString(html,'text/html').querySelectorAll('[id]')].map(e=>e.id));
    const pages=new Map(base.map(a=>[a.path,a]));
    for(const a of translated){if(!pages.has(a.path))bad.push('brak '+a.path);pages.set(a.path,a)}
    const known=new Map([...pages].map(([path,a])=>[path,ids(a.html)]));
    for(const a of translated)for(const link of new DOMParser().parseFromString(a.html,'text/html').querySelectorAll('a[href^="#"]')){
      const [path,section]=link.getAttribute('href').slice(1).replace('czytaj/','').split('!');
      if(!known.has(path)||section&&!known.get(path).has('doc-'+decodeURIComponent(section)))bad.push(a.path+' → '+link.getAttribute('href'));
    }
    return bad;
  });
  assert.deepEqual(broken,[]);
  await page.evaluate(()=>{location.hash='poradniki'});
  await page.locator('#manual h1').filter({hasText:'AIM handbook'}).waitFor();
  assert.equal(await page.locator('#manual li').first().getAttribute('lang'),null);
  assert.equal(await page.locator('#manual li').last().getAttribute('lang'),'pl');
  await page.evaluate(()=>{location.hash='czytaj/docs/cli.md'});
  await page.locator('#manual h1').first().waitFor();
  assert.equal(await page.locator('.untranslated').count(),0);
  assert.match(await page.locator('#manual .meta a').last().getAttribute('href'),/main\/docs\/en\/cli\.md$/);
  await page.evaluate(()=>{location.hash='czytaj/docs/ewolucja.md'});
  await page.locator('.untranslated').waitFor();
  for(const width of [320,360,400,401,620,621,861]){
    const small=await visit('en-US','',{width,height:700});
    await fit(small);
    assert.ok(await small.locator('#language').isVisible());
    await small.context().close();
  }
  assert.deepEqual(errors,[]);
  console.log((gecko?'Firefox':'Chromium')+' '+url+' en, pl i język domyślny, '+ids.length+' lekcji, odnośniki i telefon OK');
}finally{await browser.close();local?.server.close()}
