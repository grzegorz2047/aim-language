// Real browser checks on stand-alone files, including touch and export after a selection.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {existsSync} from 'node:fs';
import {readFile,mkdtemp,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
const require=createRequire(new URL('../site/package.json',import.meta.url));
const {chromium,firefox}=require('playwright');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const local=new URL('../dist/site/',import.meta.url);
// Te strony nie są publikowane. Sprawdzają pliki tworzone przez aim pack i aim schema.
const extra=new URL('../dist/pages-catalog/testowe/',import.meta.url);
const fixtures=['klucze','licznik','wybor','dostawa'];
const live=process.argv.includes('--live');
const base=live?'https://grzegorz2047.pl/aim-language/':local;
const data=name=>readFile(new URL('../demos/tabela/'+name+'.csv',import.meta.url));
for(const type of [chromium,firefox]){
  const fallback=type===chromium&&!existsSync(type.executablePath())&&existsSync(chrome)?chrome:undefined;
  const browser=await type.launch({executablePath:fallback});
  const temp=await mkdtemp(join(tmpdir(),'aim-pack-'));
  const errors=[];
  try{
    const page=await browser.newPage({viewport:{width:375,height:780},hasTouch:true,acceptDownloads:true});
    page.setDefaultTimeout(live?60000:20000);
    page.on('pageerror',err=>errors.push(err.message));
    const el=id=>page.locator('#'+id);
    const open=async name=>{
      await page.context().setOffline(!live);
      await page.goto(new URL(name+'.html',fixtures.includes(name)?extra:base).href);
      await page.context().setOffline(true);
    };
    for(const [name,input] of [['tabela','spis'],['klucze','klucze'],['licznik','licznik']]){
      if(live&&fixtures.includes(name)) continue;
      await open(name);
      await page.waitForSelector('html[data-ready]');
      assert.equal(await el('total').textContent(),'3');
      const upload=async bytes=>el('file').setInputFiles({name:'x.csv',mimeType:'text/csv',buffer:bytes});
      await upload(await data(input));
      await el('status').filter({hasText:'Twój plik'}).waitFor();
      const labels=await el('rows').locator('label').allTextContents();
      await el('rows').locator('input').first().tap();
      assert.equal(await el('selected').textContent(),'2');
      const [download]=await Promise.all([page.waitForEvent('download'),el('export').tap()]);
      const csv=await readFile(await download.path(),'utf8');
      assert(!csv.includes('"'+labels[0]+'"'));
      assert(csv.includes('"'+labels[1]+'"')&&csv.includes('"'+labels[2]+'"'));
      assert(!csv.includes('uwagi'));
      assert.equal(csv.trim().split('\n').length,3);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      await upload(Buffer.from('kod,stan,spis\n0001,8,7\n0001,8,8'));
      await page.waitForSelector('#status.bad');
      assert(await el('results').isHidden()&&await el('export').isDisabled());
      if(name==='tabela'){
        await upload(Buffer.from('kod,stan,spis\n＝2+2,1,1'));
        await page.waitForSelector('#status.bad');
        assert(await el('export').isDisabled());
        await upload(Buffer.from('kod,stan,spis\n'+Array.from({length:31},(_,i)=>'"p,'+i+'",9,7').join('\n')));
        await el('status').filter({hasText:'Twój plik'}).waitFor();
        await el('rows').locator('input').first().tap();await el('next').tap();
        assert.equal(await el('selected').textContent(),'30');
        await el('prev').tap();assert(!(await el('rows').locator('input').first().isChecked()));
      }
    }
    if(!live){
    await open('wybor');await page.waitForSelector('html[data-ready]');
    await el('f0').fill('80');
    assert.match(await el('head').textContent(),/zależy/);
    for(const bad of ['abc','12.5','101']){
      await el('f1').fill(bad);assert.equal(await el('head').textContent(),'Popraw dane');
    }
    await el('f1').fill('29');assert.match(await el('text').textContent(),/Wybór 1/);
    await el('f1').fill('30');assert.match(await el('raw').textContent(),/0, 1/);
    await open('dostawa');
    await el('q0').fill('001');await el('u0').selectOption('pack');
    await page.locator('#record button').tap();assert.equal(await el('result').textContent(),'244 1 0');
    }
    await open('lekcje15');assert.equal(await el('counter').textContent(),'1 z 10');
    await el('next').tap();assert.equal(await el('counter').textContent(),'2 z 10');
    await el('group').selectOption('all');assert.equal(await el('counter').textContent(),'1 z 95');
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await open('pokolenia');await el('panel').waitFor();
    const value=async id=>(await el(id).textContent()).trim();
    assert.deepEqual(await Promise.all(['e0','e1','e2'].map(value)),['66','41','18']);
    await el('sample').tap();
    assert.deepEqual(await Promise.all(['d0','d1','d2'].map(value)),['Tak','Nie','Nie']);
    await el('exception').tap();
    assert.equal(await value('d2'),'Tak');
    await el('sample').tap();await el('revoke').tap();
    assert.equal(await value('active'),'Początek');assert.equal(await value('answer'),'Tak');
    await el('restore').tap();
    assert.equal(await value('active'),'Po 2. poprawce');assert.equal(await value('answer'),'Nie');
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    if(!live){
      const source=await readFile(new URL('tabela.html',local),'utf8');
      const broken=join(temp,'bad.html');
      await writeFile(broken,source.replace('"wasm":"A','"wasm":"B'));
      await page.goto(pathToFileURL(broken).href);await page.waitForSelector('#status.bad');
      assert(await el('file').isDisabled()&&await el('export').isDisabled());
    }else{
      await open('okruch');
      assert.match(await page.title(),/Okruch/i);
      assert(await page.locator('button').count()>0);
    }
    assert.deepEqual(errors,[]);
    console.log(type.name(),live?'public':'file', 'AIM 15 offline, CSV, thresholds, units and lessons OK');
  } finally{
    await browser.close();
    await rm(temp,{recursive:true,force:true});
  }
}
