// Optional arguments: path to generated HTML and --firefox.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {resolve} from 'node:path';

const require=createRequire(new URL('../../site/package.json',import.meta.url));
const {chromium,firefox}=require('playwright');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath()) && existsSync(chrome)?chrome:undefined;
const args=process.argv.slice(2);
const target=resolve(args.find(s=>!s.startsWith('--'))??fileURLToPath(new URL('Polka.html',import.meta.url)));
const browser=args.includes('--firefox')?await firefox.launch():
  await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const errors=[];
try {
  const page=await browser.newPage({offline:true,viewport:{width:1180,height:840},hasTouch:true});
  page.setDefaultTimeout(7500);
  page.on('pageerror',err=>errors.push(err.message));
  page.on('request',req=>{if (/^https?:/i.test(req.url())) errors.push(req.url());});
  await page.goto(pathToFileURL(target).href);
  const el=id=>page.locator('#'+id);
  const click=id=>el(id).click();
  const text=id=>el(id).textContent();
  const counts=()=>page.locator('#metrics strong').allTextContents();
  async function file(id) {
    const [download]=await Promise.all([page.waitForEvent('download'),click(id)]);
    const v=await readFile(await download.path(),'utf8');
    assert.ok(v.startsWith('\uFEFF'));
    return v.slice(1);
  }
  async function upload(id,buffer) {
    await el(id).setInputFiles({name:'dane.csv',mimeType:'text/csv',buffer:Buffer.from(buffer)});
    await page.waitForFunction(()=>!document.getElementById('run').disabled);
  }
  const header='magazyn;sku;ilosc\n';
  await el('report').waitFor();
  assert.deepEqual(await counts(),['7','4','6','3']);
  assert.match(await text('first'),/· 4 /);
  await page.locator('#rules summary').click();
  await el('filter').selectOption('first');
  assert.equal(await page.locator('tbody tr').count(),4);
  await el('absolute').selectOption('10');
  await el('percent').selectOption('100');
  assert.equal(await page.locator('tbody tr').count(),2);
  assert.match(await text('changes'),/odsunięto 2/);
  assert.match(await file('export'),/"Próg procentowy";10;100/);
  await click('defaults');
  await el('filter').selectOption('issues');
  await page.locator('#rules summary').click();
  assert.deepEqual(await counts(),['7','4','6','3']);
  assert.ok((await file('download-book')).startsWith(header));
  assert.ok((await file('download-count')).includes('KOSZULA-04'));
  assert.equal((await file('recount')).trim().split('\n').length,7);
  assert.match(await text('lines'),/Duplikat/);
  assert.match(await text('lines'),/Brak spisu/);
  assert.equal((await file('export')).trim().split('\n').length,12);
  await el('find').fill('CZAPKA-12');
  await page.locator('#lines button').click();
  assert.match(await text('check-info'),/wszystkie te wpisy/);
  await el('again').fill('8');
  await click('apply');
  assert.deepEqual(await counts(),['6','5','6','3']);
  assert.match(await file('export'),/"CZAPKA-12";8;;8;0;"Zgodne";"6";"6, 7";;"8, 8"/);
  await el('filter').selectOption('edited');
  await page.locator('#lines button').click();
  await click('undo');
  assert.deepEqual(await counts(),['7','4','6','3']);
  await el('filter').selectOption('issues');
  await el('find').fill('000154');
  await page.locator('#lines button').click();
  await el('again').fill('16777216');
  await click('apply');
  assert.match(await text('issue'),/16 777 215/);
  await el('again').fill('3');
  await el('again').press('Enter');
  assert.deepEqual(await counts(),['6','5','3','3']);
  assert.ok(await el('run').isDisabled());
  assert.ok(await el('system').isDisabled());
  assert.ok(await el('sample').isDisabled());
  page.once('dialog',d=>d.dismiss());
  await click('unlock');
  assert.deepEqual(await counts(),['6','5','3','3']);
  assert.match(await file('export'),/"000154";3;0;3;0;"Zgodne"/);
  await el('filter').selectOption('edited');
  await page.locator('#lines button').click();
  await click('undo');
  assert.deepEqual(await counts(),['7','4','6','3']);
  assert.ok(await el('system').isEnabled());
  assert.ok(await el('run').isDisabled());

  const left='\uFEFFmagazyn,sku,ilość\r\nA,0012,12\r\nA,12,12\r\n"Żółć, Półka","Torba ""L""\nna lato",0\r\nB,0012,11\r\nC,=1+2,300\r\nC,"+2",1\r\nC,-2,1\r\nC,@formuła,2\r\nC,"<b>HTML</b>",1';
  const right=header+'A;0012;0\nA;12;12\n"Żółć, Półka";"Torba ""L""\nna lato";0\nC;=1+2;16777215\nC;<b>HTML</b>;1';
  await upload('upload-book',left);
  assert.ok(await el('report').isHidden());
  assert.equal(await el('count').inputValue(),'');
  await upload('upload-count',right);
  await click('run');
  assert.ok(await el('report').isVisible(),await text('notice'));
  assert.match(await text('matches'),/6 z 9/);
  await el('filter').selectOption('all');
  assert.equal(await page.locator('#lines b').count(),0);
  const csv=await file('export');
  for (const raw of ["'=1+2","'+2","'-2","'@formuła"]) assert.ok(csv.includes('"'+raw+'"'));
  assert.match(csv,/"A";"0012";12;0;;-12;"Niedobór"/);
  assert.match(csv,/"A";"12";12;12;;0;"Zgodne"/);
  assert.match(csv,/"B";"0012";11;;;;"Brak spisu"/);
  assert.match(csv,/"Torba ""L""\nna lato";0;0;;0;"Zgodne"/);
  assert.match(csv,/;300;16777215;;16776915;/);
  for (const hidden of ['\u200B','\u200D','\uFEFF','\u2060','\u00AD','\u202E','\u2067']) {
    await upload('upload-count',header+'A;SK'+hidden+'U;2');
    assert.match(await text('notice'),/Unicode/);
    assert.ok(await el('report').isHidden());
  }
  for (const bad of [header+'A;X;2.5',header+'A;X;-1',header+'A;X;16777216',header+'A;"x;2',
      header+'A;X;2;3',header+'A;X;',header+'A;;1',header+'A;"x"y;2','',header,
      Buffer.from([255,254,1]),Buffer.alloc(2097153)]) {
    await upload('upload-count',bad);
    assert.ok(await text('notice'));
    assert.ok(await el('report').isHidden());
  }
  await el('system').fill(header+'A;X;1\nA;X;2');
  await el('count').fill(header+'A;X;3\nA;Y;2');
  await click('run');
  assert.match(await text('lines'),/Duplikat/);
  assert.match(await text('lines'),/Poza systemem/);
  assert.ok(await el('recount').isDisabled());
  await el('system').fill(header+Array.from({length:51},(_,i)=>'X;'+i+';4').join('\n'));
  await click('run');
  assert.equal(await page.locator('tbody tr').count(),50);
  await click('next');
  assert.equal(await page.locator('tbody tr').count(),3);
  await click('sample');
  for (const width of [1150,770,390,320]) {
    await page.setViewportSize({width,height:820});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'layout '+width);
  }
  await el('clear').tap();
  assert.equal(await el('system').inputValue(),'');
  assert.ok(await el('report').isHidden());
  const broken=await browser.newPage({offline:true});
  const markup=await readFile(target,'utf8');
  await broken.setContent(markup.replace('const moduleData=', 'const moduleData= '));
  assert.equal(await broken.evaluate(()=>typeof classify),'undefined');
  assert.ok(await broken.locator('#report').isHidden());
  await broken.close();
  assert.deepEqual(errors,[]);
  console.log('Półka · file:// offline · CSV, zmiany, przywracanie, eksport, błędy i szerokości OK');
} finally {await browser.close();}
