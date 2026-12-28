// W katalogu głównym AIM po instalacji zależności w site/.
const {chromium,firefox}=require('../../site/node_modules/playwright'),fs=require("fs"),{pathToFileURL}=require("url");
async function run(browser, options){
 const b=await browser.launch(options);
 try{
 const p=await b.newPage({viewport:{width:1080,height:1040}});
const assert=require("node:assert/strict");
const errors=[],requests=[];
p.on("pageerror",e=>errors.push(String(e)));
p.on("request",r=>{if(!r.url().startsWith("file:"))requests.push(r.url())});
await p.context().setOffline(true);
await p.goto(pathToFileURL(process.argv[2] || 'dist/site/odbior19.html').href);
const get=key=>p.locator('#'+key).textContent();
const click=(s,i)=>p.locator(s+' button').nth(i).click({timeout:3000});
const result=async(code,text,n)=>{
 assert.equal(await get("status"),{HIT:'Odpowiedź',ASK:'Brak odpowiedzi',CLARIFY:'Doprecyzuj',CONFLICT:'Sprzeczność',ERR:'Błąd'}[code]);
 assert.equal(await get("result"),text);
 assert.equal(await p.locator('#list .quote').count(),n)
};
await result('HIT','11 stycznia 2027',2);
const student=await get("student"),policy=await get("policy");
await click("#lesson",0);
await result('ASK','Nie znam tej nazwy',0);
assert.notEqual(await get("student"),student);
await click("#lesson",1);
await click("#revision",0);
await result('HIT','4 stycznia 2027',1);
await click("#revision",2);
await result('ASK','Brak dokumentu',1);
await click("#revision",1);
await result('HIT','11 stycznia 2027',2);
assert.equal(await get("student"),student);
assert.equal(await get("policy"),policy);
assert.match(await get("list"),/W01.*G01/);
await click(".presets",1);
await result('CONFLICT','Sprzeczne komunikaty',2);
await click(".presets",2);
await result('ASK','Odbiór odwołany',2);
await click(".presets",3);
await result('CLARIFY','Która ulica?',0);
await click("#choose",1);
await result('HIT','19 stycznia 2027',2);
await click(".presets",4);
await result('ASK','Pytasz o ilość',0);
await click(".presets",5);
await result('HIT','19 stycznia 2027',2);
await p.fill('#waste','plastik');await result('ASK','Nie znam tej nazwy',0);
await p.selectOption('#street','1');await p.fill('#waste','szkło');await result('HIT','13 stycznia 2027',1);
await p.fill('#waste','  MAKULATURĘ ');await result('HIT','11 stycznia 2027',2);
await p.fill('#waste','<em>makulaturę</em>');await result('ASK','Nie znam tej nazwy',0);assert.equal(await p.locator('#question em').count(),0);
for(const width of [1080,768,390,320]){
 await p.setViewportSize({width,height:900});
 for (const i of [1,2,3,4,5,0]){
  await click(".presets",i);
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth <= window.innerWidth),'poziomy pasek '+width+' '+i)
 }
 console.log(width,'OK');
}
const count=await p.evaluate(()=>{
 let count=0;
 const ref=[['papier',4,11,19,19],['szkło',13,13,20,'odwołany'],['bio',14,'konflikt',21,21],['makulaturę',4,11,19,19],['plastik']];
 for (const [w,a,b,c,d] of ref) for (const s of [0,1,2]) for(const l of [0,1]) for(const r of [0,1,2]) for(const g of [0,1]){
  $('waste').value=w;$('street').value=s;learned=l;rev=r;goal=g;draw();
  const day=(s===1?[a,b]:[c,d])[r];
  const expect=!g?'Pytasz o ilość':w==='plastik'||(w==='makulaturę'&&!l)?'Nie znam tej nazwy':!s?'Która ulica?':r===2?'Brak dokumentu':day==='odwołany'?'Odbiór odwołany':day==='konflikt'?'Sprzeczne komunikaty':day+' stycznia 2027';
  if($('result').textContent!==expect) throw Error([w,s,l,r,g,expect].join('/'));
  count++;
 }
 return count;
});assert.equal(count,180);console.log(count,'wariantów OK');
await click('.presets',1);
await p.evaluate(()=>{
 data.rows.push({source:'Spółdzielnia',id:'S02',street:'lipowa',waste:'bio',date:'2027-01-15',text:'15 stycznia',replaces:['W02']});draw()
});
await result('CONFLICT','Sprzeczne komunikaty',3);
assert.match(await get('list .quote.old'),/W02/);
await p.evaluate(()=>{data.rows.at(-1).replaces=['X'];draw()});
await result('ERR','Błąd danych',0);
await p.evaluate(()=>{data.rows.at(-1).replaces=['W02'];data.rows.find(r=>r.id==='W02').replaces=['S02'];draw()});
await result('ERR','Błąd danych',0);
assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
console.log("Offline OK");
 }finally{await b.close()}
}
(async()=>{
 await run(chromium,fs.existsSync(chromium.executablePath())?{}:{executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 if(fs.existsSync(firefox.executablePath()))await run(firefox,{});
})().catch(err=>{console.error(err);process.exitCode=1});
