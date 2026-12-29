import {createRequire} from 'node:module';
import {existsSync} from 'node:fs';
import strict from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const {chromium,firefox}=createRequire(new URL('../../site/package.json',import.meta.url))('playwright');
const url=pathToFileURL(process.argv[2]).href;
for (const [name,engine] of [['chrome',chromium],['firefox',firefox]]){
 const browser=await engine.launch(name==='chrome'&&!existsSync(engine.executablePath())?{channel:'chrome'}:{});
 try{
 const pg=await browser.newPage();
 const errors=[];pg.on('pageerror',e=>errors.push(String(e)));pg.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
 const t=id=>pg.locator('#'+id).textContent(),inp=async(id,value)=>await pg.locator('#'+id).fill(value),unit=async(id,v)=>await pg.locator('#'+id+'-unit').selectOption(v);
 await pg.context().setOffline(true);await pg.goto(url);
 strict.ok((await t('winner')).endsWith(' B'),await t('winner'));
 strict.equal(await pg.locator('a.home').getAttribute('href'),'https://grzegorz2047.pl/aim-language/');
 await pg.locator('button').first().click();
 strict.ok((await t('winner')).endsWith(' A'));
 strict.ok((await t('why')).includes('1 gr/kg'));strict.equal(await t('a-out'),await t('b-out'));
 for(let w of [1080,768,390,320]){
  await pg.setViewportSize({width:w,height:920});
  strict.ok(await pg.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'layout '+w);
 }
 const preset=i=>pg.locator('button').nth(i).click();
 await preset(2);strict.ok((await t('winner')).startsWith('Taka sama'));
 await preset(1);strict.ok((await t('winner')).endsWith(' B'));strict.ok((await t('b-read')).includes('520 g'));
 await unit('b','g');strict.ok((await t('winner')).startsWith('Popraw'));await inp('b-mass','520');strict.ok((await t('winner')).endsWith(' B'));
 await unit('b','kg');await inp('b-mass','0.5201');strict.ok((await t('winner')).startsWith('Popraw'));
 for(const x of ['','0','0,0001','-1','1e1','9..3','10,001','3 000','1.2,3']){await inp('b-mass',x);strict.ok((await t('winner')).startsWith('Popraw'))}
 await inp('b-mass','1,000');strict.ok((await t('b-read')).includes('1000 g'));
 await inp('a-price','500.01');strict.ok((await t('winner')).startsWith('Popraw'));await inp('a-price','0.00');strict.ok((await t('winner')).endsWith(' A'));
 await preset(0);strict.ok((await t('winner')).endsWith(' A'));strict.deepEqual(errors,[]);
 console.log(name,'OK');
 }finally{await browser.close()}
}
