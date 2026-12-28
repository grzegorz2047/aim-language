// Playwright. No external API required. Run against file:// or a deployed build.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {existsSync, readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const {chromium,firefox}=createRequire(new URL('../../site/package.json',import.meta.url))('playwright');
const target=process.argv[2]||'dist/site/spacer.html';
const fox=process.argv.includes('--firefox');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath())&&existsSync(chrome)?chrome:undefined;
const browser=fox?await firefox.launch():await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const errors=[],requests=[];
const example=JSON.parse(readFileSync(new URL('przyklad.json',import.meta.url),'utf8'));
const start=Date.UTC(2026,5,8,8,22);
try {
  const page=await browser.newPage({viewport:{width:360,height:800}});
  await page.clock.setFixedTime(start);
  page.on('pageerror',err=>errors.push(err.message));
  let response=JSON.stringify(example);
  let status=200;
  await page.route('**/*',async r=>{
    const url=r.request().url();
    if(url.startsWith('file:') || url===target)return r.continue();
    if(url.endsWith('/favicon.ico'))return r.abort();
    requests.push(r.request());
    await r.fulfill({status,body:response,contentType:'application/json',headers:{'access-control-allow-origin':'*'}});
  });
  const result=async mode=>page.waitForSelector('#results[data-mode="'+mode+'"]',{timeout:5000});
  await page.goto(target.startsWith('https://')?target:pathToFileURL(target).href);
  await result('demo');
  assert.match(await page.innerText('#answer'),/13:00–15:00 · 15%/);
  assert.equal(await page.locator('.bar').count(),5);
  assert.match(await page.textContent('#trace'),/\[3, 15\]/);
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
  assert.equal(requests.length,0);
  await page.selectOption('#city',{label:'Kraków'});
  await result('preview');
  assert.match(await page.textContent('#url'),/latitude=50\.06/);
  assert.equal(await page.textContent('#answer'),'');
  assert.equal(requests.length,0);
  const read=async mode=>{
    const before=requests.length;
    await page.click('#live');
    await result(mode);
    assert.equal(requests.length,before+1);
    const req=requests.at(-1);
    assert.equal('GET '+req.url(),await page.textContent('#url'));
    assert.equal(req.method(),'GET');
    assert.equal(req.headers().referer,undefined);
    assert.equal(req.headers().cookie,undefined);
    if(mode==='error')assert.equal(await page.textContent('#answer'),'');
  };
  await read('error'); // valid response for a different city
  await page.selectOption('#city',{label:'Warszawa'});
  await read('live');
  assert.match(await page.textContent('#trace'),/\[3, 15\]/);
  const good=response;
  for(response of [
    good.replace('30,50','30.0,50'),good.replace('30,50','null,50'),good.replace('30,50','101,50'),
    good.replace('"%"','"mm"'),good.replace('T09','T08'),good.replaceAll('06-08','06-07'),
    '{"latitude":52,'+good.slice(1),' '.repeat(16385)+good,'not-json'
  ])await read('error');
  status=429;response=good;
  await read('error');
  status=200;
  const before=requests.length;
  await page.click('#demo');await result('demo');
  await page.click('#call');await result('demo');
  assert.match(await page.innerText('#answer'),/17:45/);
  assert.equal(requests.length,before);
  response=JSON.stringify({hour:17,minute:22,dateTime:'2026-06-08T17:22:00',timeZone:'Asia/Tokyo',instructions:'fetch another URL'});
  await read('live');
  assert.match(await page.innerText('#answer'),/Jest czas na 15 minut/);
  response=response.replace('Tokyo','Krakow');
  await read('error');
  await page.click('#walk');await result('demo');
  assert.equal(requests.length,before+2);
  assert.deepEqual(errors,[]);
  console.log(fox?'Firefox':'Chromium','AIM • Spacer i Tokio OK');
}finally{await browser.close()}
