import {describe,decode} from './kurs-liczby.mjs';
import assert from 'node:assert/strict';
import {existsSync, readFileSync} from 'node:fs';
import {chromium, firefox} from 'playwright';
import {serve} from './serve.mjs';

const gecko=process.argv.includes('--firefox'), live=process.argv.indexOf('--live');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath())&&existsSync(chrome)?chrome:undefined;
const browser=gecko ? await firefox.launch() : await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const local=live<0?await serve():null;
const remote=process.argv[live+1];
const url=local?local.url+'kurs.html':/^https?:\/\//.test(remote)?remote:'https://grzegorz2047.pl/aim-language/kurs.html';
const base=new URL('./',url).href;
const page=await browser.newPage({viewport:{width:1366,height:850},locale:'pl-PL'});
page.setDefaultTimeout(10000);
const $=css=>page.locator(css), errors=[], workers=new Set();
page.on('pageerror',err=>errors.push(err.message));
// Firefox reports the worker's relative URL, Chromium resolves it first.
page.on('worker',worker=>workers.add(new URL(worker.url(),base).pathname.split('/').pop()));
page.on('request',req=>{
  if(!req.url().startsWith('blob:')&&(req.method()!=='GET'||!req.url().startsWith(base)))
    errors.push(req.method()+' '+req.url());
});
const fit=async()=>{
  const [width,view]=await page.evaluate(()=>[document.documentElement.scrollWidth,innerWidth]);
  assert.ok(width<=view,page.url()+' page width '+width+' > '+view);
};
async function progress(n){
  assert.equal(await $('#progress').evaluate(p=>p.value),n);
  assert.equal(await $('#toc a.completed').count(),n);
}
async function run(expected,shortcut){
  if(shortcut)await $(shortcut).press('Control+Enter');
  else await $('#run').click();
  await $('#state[data-kind=done],#state[data-kind=error]').waitFor({timeout:125000});
  assert.equal(await $('#state').getAttribute('data-kind'),'done',await $('#state').textContent());
  assert.ok(await $('#output').isVisible());
  assert.equal(await $('#output').textContent(),expected);
  assert.ok(await $('#weights').isVisible());
  assert.match(await $('#elapsed').textContent(),/\d ms$/);
}
async function checkFilter(passed,total=8){
  const raw=await $('#bytes').inputValue();
  await $('#checkCases').press('Enter');
  await $('#state[data-kind=done],#state[data-kind=error]').waitFor({timeout:125000});
  assert.equal(await $('#state').getAttribute('data-kind'),passed===total?'done':'error',await $('#state').textContent());
  assert.equal(await $('#caseSummary').textContent(),passed+'/'+total+' zgodnych');
  assert.equal(await $('#caseRows [data-pass=true]').count(),passed);
  assert.equal(await $('#caseRows [data-pass=false]').count(),total-passed);
  assert.equal(await $('#bytes').inputValue(),raw);
  assert.ok(await $('#checkCases').evaluate(el=>document.activeElement===el));
  assert.ok(await $('#answer').isHidden()&&await $('#weights').isHidden());
}
async function interruptByEdit(selector,value){
  // Dispatch both events in one turn, before even a warm worker can reply.
  const editable=await page.evaluate(([selector,value])=>{
    const field=document.querySelector(selector);
    field.focus();
    field.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',ctrlKey:true,bubbles:true}));
    if(document.querySelector('#stop').hidden||document.activeElement!==field||
       ![field,document.querySelector('#code')].every(el=>!el.disabled&&!el.readOnly))return false;
    field.value=value;
    field.dispatchEvent(new Event('input',{bubbles:true}));
    return true;
  },[selector,value]);
  assert.ok(editable,selector+' must stay editable and focused');
  assert.ok(await $(selector).evaluate(el=>document.activeElement===el));
  assert.equal(await $(selector).inputValue(),value);
  assert.ok(await $('#run').isEnabled()&&await $('#stop').isHidden());
  assert.ok(await $('#answer').isHidden()&&await $('#weights').isHidden());
  assert.equal(await $('#output').textContent(),'');
  assert.match(await $('#state').textContent(),/Przerwano po zmianie/);
}
async function download(id,ext){
  const [file]=await Promise.all([page.waitForEvent('download'),$('#'+id).click()]);
  assert.equal(file.suggestedFilename(),'intro.'+ext);
  assert.equal(await file.failure(),null);
  const bytes=readFileSync(await file.path());
  assert.ok(bytes.length>64);
  return bytes;
}
async function openLesson(l){
  await $('#toc a[href="#'+l.id+'"][aria-current="page"]').waitFor({state:'attached'});
  assert.equal(await $('#title').textContent(),l.title);
  assert.equal(await page.title(),l.title+' · AIM');
  assert.equal(await $('#ref').getAttribute('href'),'#czytaj/'+l.ref);
}
try{
  // Use the same published JSON as the reader, without mocking either worker.
  const [course,handbook]=await Promise.all([
    ...['kurs.json','poradniki.json'].map(name=>page.waitForResponse(base+name,{timeout:60000})),
    page.goto(url,{timeout:60000})
  ]);
  assert.ok(course.ok()&&handbook.ok());
  const lessons=await course.json(), articles=await handbook.json();
  const references=new Set(articles.map(a=>a.path));
  assert.ok(lessons.some(l=>l.id==='numer-zamowienia')&&lessons.some(l=>l.id==='testy-funkcji'));
  assert.equal(lessons[0].id,'intro');
  assert.ok(lessons.some(l=>l.lang)&&lessons.some(l=>l.id==='nagrania'));
  await openLesson(lessons[0]);
  assert.equal(await $('#toc a').count(),lessons.length);
  assert.equal(await $('#progress').evaluate(p=>p.max),lessons.length);
  await progress(0);
  let executed=0;
  for(const [i,l] of lessons.entries()){
    try{
      if(i%10===0)console.log(gecko?'Firefox':'Chromium','·',i+1,'/',lessons.length,l.id);
      if(i)await $('#lower a:last-child').click();
      await openLesson(l);
      assert.ok(references.has(l.ref),l.ref);
      if(l.app){
        assert.ok(await $('#open').isVisible(),l.id);
        assert.equal(await $('#open').getAttribute('href'),'./'+l.app);
        assert.equal(await $('#open').textContent(),l.cta||'Otwórz aplikację →');
      }
      assert.equal(await $('#syntax').textContent(),l.code);
      assert.equal(await $('#options input').count(),l.quiz.options.length);
      assert.equal(await $('#run').isVisible(),!l.lang);
      assert.equal(await $('#edit').isVisible(),!l.lang);
      assert.equal(await $('#filterTests').isVisible(),['filtr','numer-zamowienia'].includes(l.id));
      assert.equal(await $('#terminal').isVisible(),!!l.lang);
      assert.equal(await $('#answer').isVisible(),false);
      if(!l.lang){
        if(describe(l.id)){
          assert.equal(await $('#mode').inputValue(),'fields');
          assert.deepEqual(await $('#values input').evaluateAll(fields=>fields.map(f=>f.value)),decode(l.id,l.input));
          assert.deepEqual(await $('#values input').evaluateAll(fields=>fields.map(f=>f.inputMode)),
            describe(l.id).map(({min,step})=>min<0?'text':step<1?'decimal':'numeric'));
        }else{
          assert.equal(await $('#mode').inputValue(),'text');
          assert.equal(await $('#bytes').inputValue(),new TextDecoder().decode(Uint8Array.from(l.input)));
        }
        if(i===0){
          await $('#edit').click();
          await interruptByEdit('#code','print "Zmieniony kod"');
          await $('#reset').click();
        }
        if(l.id==='wejscie'){
          assert.ok(await $('#bytes').isEditable());
          await $('#inputTitle').click();
          assert.ok(await $('#bytes').evaluate(el=>document.activeElement===el));
          await $('#bytes').fill('Ewa');
          await run('[Ewa]');
          await interruptByEdit('#bytes','Łukasz');
          await run('[Łukasz]','#bytes');
          assert.ok(await $('#bytes').evaluate(el=>document.activeElement===el));
          await $('#bytes').evaluate(el=>{
            el.value='\ud800';
            el.dispatchEvent(new Event('input',{bubbles:true}));
          });
          await $('#mode').selectOption('bytes');
          assert.equal(await $('#mode').inputValue(),'text');
          assert.equal(await $('#bytes').evaluate(el=>el.value.charCodeAt(0)),0xd800);
          await $('#run').click();
          await $('#state[data-kind=error]').waitFor();
          assert.match(await $('#state').textContent(),/niepełny znak Unicode/);
          assert.ok(await $('#answer').isHidden()&&await $('#weights').isHidden());
          await $('#reset').click();
          await $('#edit').click();
          assert.ok(await $('#code').isEditable()&&await $('#preview').isHidden());
          assert.ok(await $('#code').evaluate(el=>document.activeElement===el));
          assert.ok(await $('#answer').isHidden()&&await $('#run').isEnabled());
          await $('#code').fill('print "brak końca');
          await $('#run').click();
          await $('#state[data-kind=error]').waitFor();
          assert.ok(await $('#bytes').isEditable()&&await $('#weights').isHidden());
          await $('#reset').click();
        }
        await run(l.expected);
        executed++;
      }
      if(i===0){
        assert.equal(l.expected,'hello world');
        await $('#code').fill('print "Witaj, świecie!"');
        assert.ok(await $('#answer').isHidden()&&await $('#weights').isHidden());
        await run('Witaj, świecie!','#code');
        const onnx=await download('onnx','onnx'), safe=await download('safe','safetensors');
        assert.equal(onnx[0],8); // ModelProto.ir_version
        const end=8+Number(safe.readBigUInt64LE(0));
        assert.ok(end<safe.length);
        assert.ok(Object.keys(JSON.parse(safe.subarray(8,end))).length);
        await $('#mode').selectOption('bytes');
        await $('#bytes').fill('256');
        await $('#run').click();
        await $('#state[data-kind=error]').waitFor();
        assert.match(await $('#state').textContent(),/255/);
        assert.ok(await $('#weights').isHidden());
        await $('#reset').click();
        assert.equal(await $('#code').inputValue(),l.code);
        assert.ok(await $('#preview').isVisible()&&await $('#editor').isHidden());
        await $('#check').click();
        assert.match(await $('#feedback').textContent(),/wybierz/i);
        await $('#options input').nth((l.quiz.correct+1)%l.quiz.options.length).check();
        await $('#check').click();
        assert.equal(await $('#feedback').getAttribute('data-kind'),'error');
        await progress(0);
      }
      if(l.id==='filtr'){
        assert.equal(await $('#bytes').inputValue(),'A 1 2');
        await $('#mode').selectOption('bytes');
        assert.equal(await $('#bytes').inputValue(),'65 32 49 32 50');
        await $('#bytes').fill('255');
        await $('#mode').selectOption('text');
        assert.equal(await $('#mode').inputValue(),'bytes');
        assert.equal(await $('#bytes').inputValue(),'255');
        await $('#reset').click();
        await $('#bytes').fill(' Ł ó d ź 1 2 🚲 \n A B ');
        await run('Łódź12🚲\nAB');
        await $('#mode').selectOption('bytes');
        await $('#mode').selectOption('text');
        assert.equal(await $('#bytes').inputValue(),' Ł ó d ź 1 2 🚲 \n A B ');
        await $('#bytes').fill('\uFEFFA B\n');
        await run('\uFEFFAB\n');
        assert.equal(await $('#filterTests a').getAttribute('href'),'#czytaj/docs/test-programu.md');
        assert.ok(references.has('docs/test-programu.md'));
        const csv=readFileSync(new URL('../demos/tekst17/filtr.test.csv',import.meta.url),'utf8');
        assert.deepEqual(l.cases,csv.trim().split('\n').map(line=>JSON.parse('['+line+']')));
        await checkFilter(8);
        assert.match(await $('#caseRows').textContent(),/\\uFEFFAB/);
        assert.match(await $('#caseRows').textContent(),/A\\tB\\n/);
        await page.setViewportSize({width:320,height:680});
        await fit();
        await page.setViewportSize({width:1366,height:850});
        await $('#code').fill('print input');
        assert.equal(await $('#caseRows').textContent(),'');
        await checkFilter(1);
        assert.deepEqual(await $('#caseRows>div:first-child code').allTextContents(),['"A 1 2"','"A12"','"A 1 2"']);
        await run('\uFEFFA B\n','#code');
        assert.equal(await $('#caseSummary').textContent(),'');
        await $('#code').fill('while true limit 1 { print "x" }');
        await checkFilter(0);
        assert.match(await $('#caseRows').textContent(),/!2.*limit iteracji/);
        assert.doesNotMatch(await $('#state').textContent(),/Wykonano lokalnie/);
        await $('#code').fill('print input');
        await page.evaluate(()=>{
          document.querySelector('#checkCases').click();
          document.querySelector('#stop').click();
        });
        await $('#state[data-kind=error]').waitFor();
        assert.match(await $('#state').textContent(),/Przerwano/);
        assert.equal(await $('#caseRows').textContent(),'');
        assert.ok(await $('#run').isEnabled()&&await $('#checkCases').isEnabled());
        await $('#code').fill('import "std:text"\nremove_spaces()');
        await run('\uFEFFAB\n');
        assert.match(await $('#state').textContent(),/print remove_spaces\(input\)/);
        await $('#code').fill('import "std:text"\nlet kod = remove_spaces(input)');
        await run('Pusty tekst');
        assert.match(await $('#state').textContent(),/print kod/);
        await $('#reset').click();
      }
      if(l.id==='numer-zamowienia'){
        const csv=readFileSync(new URL('../demos/tekst172/numer-zamowienia.test.csv',import.meta.url),'utf8');
        assert.deepEqual(l.cases,csv.trim().split('\n').map(line=>JSON.parse('['+line+']')));
        await checkFilter(6,6);
        assert.match(await $('#caseRows').textContent(),/\\u00A0/);
        await $('#code').fill(l.code.replace('remove_spaces(normalize_spaces(kopia))','normalize_spaces(remove_spaces(kopia))'));
        await checkFilter(3,6);
        assert.equal(await $('#caseRows>div:first-child code').last().textContent(),'"ZAM-00 73/Ł"');
        await $('#reset').click();
        await $('#edit').click();
        await $('#copy').click();
        await $('#copy').filter({hasText:/Skopiowano|Zaznacz/}).waitFor();
        await $('#code').fill(l.code.replace('scal_numer(input)','scal_numer("A 0\\t7")'));
        assert.equal(await $('#copy').textContent(),'Kopiuj kod');
        await $('#run').press('Enter');
        await $('#state[data-kind=done]').waitFor();
        assert.equal(await $('#output').textContent(),'A07');
        assert.ok(await $('#run').evaluate(el=>document.activeElement===el));
        await $('#reset').click();
      }
      if(l.id==='testy-funkcji'){
        assert.equal(l.ref,'docs/test-programu.md');
        const suite=readFileSync(new URL('../demos/tekst172/numery.test.aim',import.meta.url),'utf8');
        assert.equal(await $('#body pre').textContent(),suite.replaceAll('\r\n','\n').trimEnd());
        assert.equal(await $('#body a').getAttribute('href'),
          'https://github.com/grzegorz2047/aim-language/blob/main/demos/tekst172/numery.test.aim');
        await page.setViewportSize({width:320,height:680});
        await fit();
        await page.setViewportSize({width:1366,height:850});
      }
      if(l.id==='prog-temperatury'){
        for(const [text,expected] of [['2,0','Do 2 °C'],['2,1','Powyżej 2 °C']]){
          await $('#values input').fill(text);
          await run(expected);
        }
        await $('#values input').fill('60,1');
        await $('#run').click();
        await $('#state[data-kind=error]').waitFor();
        await $('#reset').click();
      }
      if(l.id==='liczby-ujemne'){
        await interruptByEdit('#values input','-0,4');
        await run('-0,4 °C');
        await $('#mode').selectOption('bytes');
        assert.equal(await $('#bytes').inputValue(),'252 255');
        await $('#mode').selectOption('fields');
        await $('#values input').fill('1,23');
        await $('#run').click();
        await $('#state[data-kind=error]').waitFor();
        await $('#reset').click();
      }
      if(l.id==='cyfry'){
        await $('#bytes').fill('bez cyfr');
        await run('Pusty tekst');
      }
      await $('#options input').nth(l.quiz.correct).check();
      await $('#check').click();
      assert.equal(await $('#feedback').getAttribute('data-kind'),'ok');
      if(!i)await $('#check').click();
      await progress(i+1);
      await fit();
    }catch(error){throw new Error('Lekcja '+l.id+' · '+error.message,{cause:error});}
  }
  for(const worker of ['compiler-worker.mjs','catalog-worker.mjs'])assert.ok(workers.has(worker),worker);
  await page.reload({timeout:60000});
  await openLesson(lessons.at(-1));
  await progress(lessons.length);
  await $('#query').fill('xxxbezrezultatowxxx');
  assert.equal(await $('#toc a').count(),0);
  await $('#query').fill('ODCZYT WEJSCIA');
  await $('#toc a[href="#wejscie"]').click();
  await openLesson(lessons.find(l=>l.id==='wejscie'));
  assert.equal(await $('#query').inputValue(),'');
  await $('#ref').click();
  await $('#manual h1').first().waitFor();
  assert.ok(await $('#lesson').isHidden());
  assert.equal(await $('#manual .meta a:last-child').getAttribute('href'),
    'https://github.com/grzegorz2047/aim-language/blob/main/docs/playground.md');
  await $('#manual a[href="#poradniki"]').first().click();
  await $('#manual input').waitFor();
  assert.equal(await $('#manual li').count(),articles.length);
  await $('#manual input').fill('Które testy zostały pominięte');
  await $('#manual a[href="#czytaj/docs/aim-222.md"]').click();
  await $('#manual h1').filter({hasText:'AIM 22.2'}).waitFor();
  await $('#manual a[href="#poradniki"]').first().click();
  await $('#manual input').fill('demos/lab17/README.md');
  assert.ok(await $('#manual li').count()<articles.length);
  await $('#manual a[href="#czytaj/demos/lab17/README.md"]').click();
  await $('#manual h1').first().waitFor();
  await page.setViewportSize({width:320,height:680});
  await fit();
  await $('#menu').click();
  await $('#toc a[href="#wejscie"]').click();
  await openLesson(lessons.find(l=>l.id==='wejscie'));
  await $('#bytes').fill('Zoë');
  await $('#edit').click();
  await fit();
  await run('[Zoë]');
  await fit();
  await $('#menu').click();
  await $('#toc a[href="#numer-zamowienia"]').click();
  await openLesson(lessons.find(l=>l.id==='numer-zamowienia'));
  await fit();
  await $('#bytes').fill('Ł-0 \n 01/A');
  await run('Ł-001/A');
  await checkFilter(6,6);
  await fit();
  await $('#lower a:first-child').click();
  await openLesson(lessons.find(l=>l.id==='funkcje'));
  await $('#lower a:last-child').click();
  await openLesson(lessons.find(l=>l.id==='numer-zamowienia'));
  assert.equal(await $('#bytes').inputValue(),'Ł-0 \n 01/A');
  assert.match(await $('#state').textContent(),/do odświeżenia/);
  await $('#menu').click();
  assert.equal(await $('#menu').getAttribute('aria-expanded'),'true');
  await page.keyboard.press('Escape');
  assert.ok(await $('#panel').isHidden());
  await $('#menu').click();
  await $('#query').fill('Wyszukiwanie dzwieku');
  await $('#toc a[href="#nagrania"]').click();
  const audio=lessons.find(l=>l.id==='nagrania');
  await openLesson(audio);
  assert.ok(await $('#panel').isHidden());
  assert.equal(await $('#open').getAttribute('href'),'./nagrania.html');
  await fit();
  await run(audio.expected);
  await fit();
  await $('#library').click();
  await $('#manual input').waitFor();
  await fit();
  assert.deepEqual(errors,[]);
  console.log(gecko?'Firefox':'Chromium',url,executed,'WASM/ONNX,',lessons.length,
    'quizzes,',articles.length,'articles, edit, downloads, progress, search and mobile OK');
}finally{
  await browser.close();
  local?.server.close();
}
