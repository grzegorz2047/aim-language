import assert from 'node:assert/strict';
import {existsSync, readFileSync} from 'node:fs';
import {chromium,firefox} from 'playwright';
import {serve} from './serve.mjs';
import {machine,world,deck,observations,measure,night,add,auditLesson} from './lekcje.mjs';

const library=JSON.parse(readFileSync(new URL('../dist/site/lessons.json',import.meta.url)));
const run=machine(library),lab=world(run);
const observe=auditLesson(run);
const corrected=observe(26,false,true).rows.filter(r=>r.switched);
for(let a=0;a<=6;a++)for(let b=0;b<=6;b++)for(let c=0;c<=6;c++)for(const limit of [14,15,16]){
 const actual=run('deadline',[a,b,c,limit]);
 const changed=limit===15 && corrected.some(r=>r.order.join()===[a,b,c].join());
 assert.deepEqual([...actual],a+b+c===0?[]:[Number(!changed&&2*(a+b+c)<=limit)]);
}
assert.equal(run('deadline',[7,0,0,15]).length,0);
for(const special of [false,true]){
 const short=observe(5,true,special),full=observe(26,false,special);
 assert.deepEqual(short.questions.map(q=>q.order),[[0,4,2],[1,5,0],[2,4,0],[0,5,1],[0,6,0]]);
 assert.deepEqual([short.switched,short.errors],[14,special?54:53]);
 assert.deepEqual([full.switched,full.errors,full.regressions],[special?25:26,41,0]);
 for(let n=0;n<=26;n++){
  const direct=observe(n,false,special),fast=observe(n,true,special);
  assert.equal(direct.questions.length,n);assert.equal(direct.regressions,0);
  assert.equal(fast.questions.length,Math.min(n,17));
  assert.equal(fast.regressions,Number(n>0&&special));
  assert.equal(fast.outside,41);
  if(n>=17)assert.equal(fast.errors,special?42:41);
 }
}
assert.throws(()=>run('krok',[0.1]));
assert.throws(()=>run('krok',[1,1,1,1,1,1,256]));
const order=[1,3,1];
assert.equal(lab.predict(order,0).unknown,6);
assert.deepEqual(lab.predict(order,0).ask,[1,1,1]);
assert.deepEqual(lab.predict(order,1).ask,[6,1,1]);
assert.equal(lab.predict(order,1).unknown,38);
assert.equal(lab.predict(order,0,[[1,1,1,10]]).unknown,0);
assert.equal(lab.predict(order,0,[[1,1,1,9]]).errors,3);
assert.equal(lab.predict(order,0,[[1,1,1,13]]).conflict,true);
assert.equal(lab.predict(order,1,[[6,1,1,20]]).unknown,4);
let active=[2,2,2,0];
for(const [i,e] of [...observations,[1,1,1,10]].entries()){
 const r=lab.compare(active,e,i===4);
 assert.equal(r.eligible,i>0);
 if(i>0&&i!==4)assert.equal(r.changes.length,[0,26,23,15][i]);
 if(r.eligible)active=r.proposed;
}
assert.deepEqual(active,[2,3,4,1]);
assert.equal(lab.compare([2,4,5,0],[0,1,1,7]).late,2);
assert.equal(measure(run,'1½ szklanki (210 g) mąki',2,4).split('\n')[0],'mąki · 3 szkl. lub 420 g');
assert.throws(()=>measure(run,'210',2,4));
assert.equal(night(run,'2 '.repeat(24)).times.length,13);
assert.throws(()=>night(run,'1 '.repeat(23)+'?'));
for(const [mode,first,second] of [['wrong','CHECK','CHECK'],['interrupt','RETRY','OK'],['before','CHECK','OK']]){
 const db=new Map(),row='Dopisz wodę na wyjazd';
 assert.equal(add(run,db,row,2,mode),first);
 assert.equal(add(run,db,row,2),second);
 assert.equal(db.size,1);
 assert.equal(add(run,db,'Dopisz piłkę na wyjazd',2),'CHECK');
}
const cards=deck(run);
assert.throws(()=>cards.exportTSV());
assert.ok(cards.groups[0].length>cards.groups[1].length);
cards.choose(2);cards.choose(2);
const tsv=cards.exportTSV().trim().split('\n').slice(1);
assert.equal(tsv.length,13012);
tsv.forEach((s,i)=>assert.equal(s,[i+1,'Karta '+(i+1),1+(i+1)%30,i<12?1:2].join('\t')));
cards.undo();assert.throws(()=>cards.exportTSV());

const live=process.argv.includes('--live');
const {url,server}=live?{url:'https://grzegorz2047.pl/aim-language/'}:await serve();
const fallback='C:/Program Files/Google/Chrome/Application/chrome.exe';
try{
 for(const type of [chromium,firefox]){
  const browser=await type.launch(type===chromium&&!existsSync(type.executablePath())&&existsSync(fallback)?{executablePath:fallback}:{});
  try{
   const p=await browser.newPage({viewport:{width:375,height:850}});
   const problems=[];
   p.on('pageerror',e=>problems.push(e.message));
   p.setDefaultTimeout(15000);
   const id=i=>p.locator('#'+i), click=i=>id(i).click(), show=i=>id(i).innerText();
   async function page(key,selector){
    await id('pick').selectOption(key);
    await id(selector).waitFor();
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),key);
    assert.equal(await show('alert'),'');
   }
   await p.goto(url+'nauka.html');
   await id('simulate').waitFor();
   assert.match(await show('summary'),/Bez decyzji • 6/);
   await id('reading').fill('9');await click('read');assert.match(await show('summary'),/symulatorze • 3/);
   await click('back');await click('simulate');assert.equal(await show('forecast'),'16 min');
   await id('tolerance').selectOption('1');assert.match(await show('question'),/6, 1, 1/);
   await click('simulate');assert.match(await show('summary'),/Bez decyzji • 4/);
   await page('wagi','propose');await click('propose');assert.ok(await id('apply').isDisabled());
   await click('skip');
   for(let i=1;i<=4;i++){await click('propose');await click('apply');assert.ok((await show('active')).startsWith('N'+i))}
   await click('undo');assert.match(await show('active'),/^N3/);
   await page('obserwacja','budget');
   assert.match(await show('audit-count-1'),/^26 z 26/);
   await id('case').selectOption('kit');
   assert.match(await show('audit-score-1'),/Nowe błędy • 1/);
   await click('few');assert.match(await show('audit-count-1'),/^14 z 26/);
   await click('full');assert.match(await show('audit-count-0'),/^25 z 26/);
   assert.equal(await p.locator('[data-kind=wrong]').count(),1);
   assert.equal(await p.locator('[data-kind=retained]').count(),1);
   assert.match(await show('decision'),/Po kontroli • nie/);
   await click('box');assert.match(await show('decision'),/Po kontroli • tak/);
   await click('plain');await id('test-limit').fill('14');assert.match(await show('decision'),/Po kontroli • tak/);
   await id('test-a').fill('7');assert.equal(await show('decision'),'');
   await id('test-a').fill('0');assert.equal(await show('alert'),'');
   await page('odjazd','t0');assert.match(await show('out'),/14 min[\s\S]+28 min/);
   await id('t2').fill('');assert.match(await show('out'),/Sprawdź/);
   await page('miary','ingredients');assert.match(await show('out'),/116 g/);
   await page('podpowiedz','f0');await id('f0').fill('0');assert.match(await show('out'),/Remis/);
   await page('lista','send');await id('fault').selectOption('interrupt');await click('send');await click('retry');
   assert.equal(await p.locator('#tasks li').count(),1);
   await page('okno','prices');assert.match(await show('out'),/02:00–05:00/);
   await id('prices').fill('4 '.repeat(23)+'?');assert.match(await show('alert'),/Brakuje/);
   await page('talie','old');await click('new');await click('new');
   assert.ok(await id('export').isEnabled());await click('undo');assert.ok(await id('export').isDisabled());
   await page('cofnij','done');
   for(const [op,d] of [['done',11],['undo',10],['redo',11],['redo',11]]){await click(op);assert.equal(await show('date'),d+' lipca')}
   await click('forget');await click('import');await p.reload();await id('done').waitFor();
   assert.match(await show('out'),/wycofana/);assert.equal(await show('date'),'11 lipca');
   await page('krok','once');await click('remember');await click('next');await p.reload();await id('once').waitFor();
   assert.match(await show('out'),/^2/);await id('project').selectOption('Praca');assert.match(await show('out'),/Wybierz/);
   await id('project').selectOption('Dom');await click('revoke');await id('phrase').fill('„wolne tempo”');assert.ok(await id('remember').isDisabled());
   await p.setViewportSize({width:1210,height:840});
   await p.context().setOffline(true);
   await page('paczki','simulate');await click('simulate');assert.equal(await show('forecast'),'16 min');
   assert.deepEqual(problems,[]);
   console.log(type.name(), 'OK',url);
  }finally{await browser.close()}
 }
}finally{server?.closeAllConnections();server?.close()}
