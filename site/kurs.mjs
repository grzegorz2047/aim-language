import {describe,encode,decode} from './kurs-liczby.mjs';
import {compile,compiler} from './kompilacja.mjs';
import {run} from './catalog-engine.mjs';
import {detect,fromPolish,languages,remember as rememberLanguage,remembered,translate} from './teksty.mjs';

const $=id=>document.getElementById(id);
const node=(tag,text='')=>{const el=document.createElement(tag);el.textContent=text;return el};
const link=(text,href)=>{const a=node('a',text);a.href=href;return a};
let lang=detect();
const t=(key,...values)=>translate(lang,key,...values);
const fail=(key,...values)=>Object.assign(Error(t(key,...values)),{translated:true});
const explain=e=>e.translated?e.message:fromPolish(lang,e.message);
const normalize=s=>s.toLocaleLowerCase('pl').normalize('NFD').replace(/\p{M}/gu,'').replaceAll('ł','l');
const repo='https://github.com/grzegorz2047/aim-language/blob/main/';
const saved='aim-kurs-17-zaliczone';
const drafts=new Map();
let lessons=[], articles=[], completed=new Set(), current, pending, built, active;
try{
  const ids=JSON.parse(localStorage.getItem(saved)||'[]');
  if(Array.isArray(ids))completed=new Set(ids);
}catch{}
const drawer=open=>{
  document.body.classList.toggle('drawer',open);
  $('veil').hidden=!open;$('menu').setAttribute('aria-expanded',String(open));
};
$('menu').onclick=()=>drawer($('veil').hidden);
$('veil').onclick=()=>drawer(false);
$('skip').onclick=e=>{e.preventDefault();$('tresc').focus()};
const mobile=matchMedia('(max-width:860px)');
mobile.addEventListener('change',()=>drawer(false));
function copyText(text){
  return navigator.clipboard.writeText(text);
}
function rich(target,text){
  target.replaceChildren(...text.split('`').map((s,i)=>i%2?node('code',s):document.createTextNode(s)));
}
function paint(source,target=$('syntax')){
  target.replaceChildren();
  const pattern=/"(?:\\.|[^"\\])*"|#[^\n]*|\b(?:import|if|else|let|print|emit|record|frame|output|read|input|action|reads|propose|ask|true|false|for|in|return|fn|test|assert|text|u8|u16|i16le|u16le|u24le|while|loop|train|model|abs)\b|\b\d+\b/g;
  let start=0;
  for(const m of source.matchAll(pattern)){
    const word=m[0], span=node('span',word);
    span.className=word[0]==='"'?'str':word[0]==='#'?'cm':/^\d/.test(word)?'num':'kw';
    target.append(source.slice(start,m.index),span);
    start=m.index+word.length;
  }
  target.append(source.slice(start));
}
function progress(){
  const n=lessons.filter(l=>completed.has(l.id)).length;
  $('progress').max=lessons.length;$('progress').value=n;
  $('points').textContent=t('{0} of {1} exercises',n,lessons.length);
  for(const a of $('toc').querySelectorAll('a'))a.classList.toggle('completed',completed.has(a.hash.slice(1)));
}
function mark(a,on){if(on)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')}
function sidebar(){
  const q=normalize($('query').value.trim());
  const menu=$('toc');menu.replaceChildren();
  const groups=new Map();
  for(const l of lessons){
    if(q&&!normalize([l.title,l.lead,l.group,l.code,l.suite?.code,...l.body].join(' ')).includes(q))continue;
    if(!groups.has(l.group))groups.set(l.group,[]);
    const a=link(l.title,'#'+l.id);mark(a,l===current);groups.get(l.group).push(a);
  }
  if(q||!current){
    const hits=articles.filter(a=>q?normalize(a.title+' '+a.path).includes(q)||a.search.includes(q):a===active);
    if(hits.length){
      groups.set(t('Handbook'),hits.map(r=>{
        const a=link(r.title,'#czytaj/'+r.path);
        mark(a,r===active);return a;
      }));
    }
  }
  for(const [heading,links] of groups)menu.append(node('h3',heading),...links);
  if(!menu.childElementCount)menu.append(node('p',t('No results. Try a shorter word.')));
  progress();
}
function navigate(where,i){
  const back=lessons[i-1],next=lessons[i+1];
  $(where).replaceChildren(link(back?t('‹  Previous'):t('‹  Home page'),back?'#'+back.id:'./'),
    link(next?t('Next  ›'):t('Handbook  ›'),next?'#'+next.id:'#poradniki'));
}
function state(text='',kind=''){$('state').textContent=text;$('state').dataset.kind=kind}
function clean(){
  built=null;$('weights').hidden=$('answer').hidden=true;$('output').textContent='';state();
  $('caseRows').replaceChildren();$('caseSummary').textContent='';
}
let inputMode='text';
const editorFields=()=>Array.from($('values').querySelectorAll('input'));
function inputData(){
  if(inputMode==='fields')return encode(current.id,editorFields().map(el=>el.value),lang);
  if(inputMode==='text'){
    const text=$('bytes').value;
    if(/[\ud800-\udfff]/u.test(text))throw fail('The text contains an incomplete Unicode character.');
    return Array.from(new TextEncoder().encode(text));
  }
  const raw=$('bytes').value.trim();
  const values=raw?raw.split(/[\s,;]+/).map(x=>/^\d+$/.test(x)?Number(x):NaN):[];
  if(values.some(v=>!Number.isInteger(v)||v>255))throw fail('Enter whole numbers from 0 to 255.');
  return values;
}
function showInput(mode,data){
  const fields=describe(current.id,lang);
  let values;
  if(mode==='fields')values=decode(current.id,data,lang);
  if(mode==='text'){
    try{values=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(Uint8Array.from(data))}
    catch{throw fail('This data is not valid UTF-8 text. The previous format was kept.')}
    if(values.includes('\r'))throw fail('A text field would change the carriage return characters. The previous format was kept.');
  }
  inputMode=mode;
  $('mode').querySelector('option[value=fields]').hidden=!fields;
  $('mode').querySelector('option[value=fields]').disabled=!fields;
  $('mode').value=mode;
  $('values').replaceChildren();$('values').hidden=mode!=='fields';
  $('bytes').hidden=mode==='fields';
  $('bytes').value=mode==='text'?values:mode==='bytes'?data.join(' '):'';
  $('bytes').placeholder=mode==='text'?t('Type some text, spaces included'):t('Numbers from 0 to 255');
  $('bytes').setAttribute('aria-label',mode==='text'?t('Input text'):t('Input data as bytes'));
  $('inputTitle').textContent=mode==='text'?t('Input text'):mode==='fields'?t('Input data'):t('Input bytes');
  if(mode==='fields')$('inputTitle').removeAttribute('for');
  else $('inputTitle').htmlFor='bytes';
  if(mode==='text')$('inputTitle').append(node('span',t('Type your own text')));
  if(mode==='fields')fields.forEach(({label,min,max,step},i)=>{
    const row=node('label',label),field=node('input');
    field.inputMode=min<0?'text':step<1?'decimal':'numeric';field.value=values[i];
    field.placeholder=min+' … '+max;field.autocomplete='off';
    row.append(field);$('values').append(row);
  });
}
$('mode').onchange=()=>{
  try{
    showInput($('mode').value,inputData());
    remember();state();
  }catch(e){$('mode').value=inputMode;state(explain(e),'error')}
};
function remember(){
  drafts.set(current.id,{code:$('code').value,mode:inputMode,raw:$('bytes').value,
    fields:editorFields().map(el=>el.value)});
}
function reset(){
  const l=current;
  if(!l)return;
  clean();$('preview').hidden=false;$('editor').hidden=true;$('edit').hidden=!!l.lang;
  $('code').value=l.code;$('code').rows=Math.min(22,Math.max(3,l.code.split('\n').length+1));
  $('entry').hidden=!!l.lang||!l.input.length;
  showInput(describe(l.id)?'fields':'text',l.input||[]);
  $('reset').hidden=true;
  $('firstRun').hidden=!!l.lang||!!compiler;
  $('run').textContent=t('▶  Try the code');$('copy').textContent=t('Copy code');
  paint(l.code);
}
function edit(){
  $('entry').hidden=false;
  $('editor').hidden=false;$('edit').hidden=$('preview').hidden=true;$('reset').hidden=false;
  $('run').textContent=t('▶  Run');
}
$('edit').onclick=()=>{edit();$('code').focus()};
function setPending(ctl){
  pending=ctl;
  $('stop').hidden=!ctl;
  $('checkCases').disabled=$('run').disabled=$('reset').disabled=$('mode').disabled=!!ctl;
}
function changed(event){
  const interrupted=!!pending;
  if(interrupted){pending.abort();setPending(null)}
  if(event.target===$('code'))$('copy').textContent=t('Copy code');
  clean();remember();$('reset').hidden=false;
  state(interrupted?t('Interrupted by your change. Run it again.'):t('Run · Ctrl + Enter'));
}
$('values').oninput=$('bytes').oninput=$('code').oninput=changed;
$('reset').onclick=()=>{drafts.delete(current.id);reset()};
$('copy').onclick=async()=>{
  const code=$('code').value,lesson=current;
  const unchanged=()=>lesson===current&&code===$('code').value;
  try{await copyText(code);if(unchanged())$('copy').textContent=t('Copied ✓')}
  catch{
    if(!unchanged())return;
    $('copy').textContent=t('Select and copy');
    if(!$('editor').hidden){$('code').select();return}
    const range=new Range();range.selectNodeContents($('syntax'));getSelection().removeAllRanges();getSelection().addRange(range);
  }
};
function download(key,ext){
  if(!built)return;
  const url=URL.createObjectURL(new Blob([built[key]],{type:'application/octet-stream'}));
  const a=link('',url);a.download=current.id+'.'+ext;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),20000);
}
$('onnx').onclick=()=>download('bytes','onnx');
$('safe').onclick=()=>download('safe','safetensors');
$('stop').onclick=()=>pending?.abort();
const quoted=s=>JSON.stringify(s).replaceAll('\uFEFF','\\uFEFF').replaceAll('\u00a0','\\u00A0');
function statusMessage(code){
  const reason={
    '-1':t('No end signal within the step limit.'),
    1:t('Invalid array index.'),
    2:t('The iteration limit of the while loop was exceeded.'),
    3:t('Division by zero in / or %.'),
    4:t('The training label is outside the classes of the model.'),
    5:t('The adaptive model went outside the float32 range.')
  };
  return 'Status !'+code+' · '+(reason[code]||t('The program stopped.'));
}
async function checkCases(cases,infer,signal){
  const rows=document.createDocumentFragment(),encoder=new TextEncoder();
  const decoder=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
  let passed=0;
  for(const [index,[input,expected]] of cases.entries()){
    state(t('Checking case {0} of {1} in ONNX…',index+1,cases.length));
    const {outputs}=await infer(Array.from(encoder.encode(input)));
    signal.throwIfAborted();
    const status=outputs.find(o=>o.name==='status')?.values.find(Boolean);
    const actual=outputs.find(o=>o.name==='output').values, target=encoder.encode(expected);
    const ok=!status&&actual.length===target.length&&actual.every((v,i)=>v===target[i]);
    if(ok)passed++;
    let result;
    if(status)result=statusMessage(status);
    else{
      try{result=quoted(decoder.decode(Uint8Array.from(actual)))}
      catch{result=t('Invalid UTF-8 text. Bytes {0}',actual.join(' '))}
    }
    const row=node('div');row.dataset.pass=String(ok);
    row.append(node('strong',t(ok?'{0} ✓ Match':'{0} ✗ Difference',index+1)));
    for(const [label,value] of [[t('Input'),quoted(input)],[t('Expected'),quoted(expected)],[t('Received'),result]]){
      const cell=node('div',label);cell.append(node('code',value));row.append(cell);
    }
    rows.append(row);
  }
  $('caseRows').replaceChildren(rows);
  $('caseSummary').dataset.pass=String(passed===cases.length);
  $('caseSummary').textContent=t('{0}/{1} match',passed,cases.length);
  return passed;
}
async function execute(testing=false){
  if(!current||current.lang||pending||(testing&&!current.cases))return;
  const button=$(testing?'checkCases':'run'), restoreFocus=document.activeElement===button;
  edit();clean();
  const ctl=new AbortController(), {signal}=ctl;
  setPending(ctl);
  try{
    const code=$('code').value, values=testing?[]:inputData();
    if(values.length>4096||values.some(v=>!Number.isInteger(v)||v>255))throw fail('Enter at most 4096 bytes from 0 to 255.');
    if(new TextEncoder().encode(code).length>65536)throw fail('The code limit is 64 KiB.');
    $('firstRun').hidden=true;
    state(compiler?t('Compiling…'):t('Downloading the local WebAssembly compiler…'));
    const result=await compile(code,[],signal);
    signal.throwIfAborted();
    if(result.entry.inputs.length!==1)throw fail('Run programs with several inputs in the Playground.');
    state(t('Running the ONNX model…'));
    result.entry.id=current.id+'.aim';result.entry.recordText=/\bprint\b/.test(code);
    const infer=data=>run(result.entry,{[result.entry.inputs[0].name]:data},{signal,compiled:result.bytes,preserveText:true});
    const warnings=result.entry.warnings.map(text=>fromPolish(lang,text));
    const done=()=>state([t('Computed on your device'),...warnings].join('\n'),'done');
    if(testing){
      if(result.entry.kind!=='sequential')throw fail('Filter tests need a sequential program.');
      const count=current.cases.length;
      const passed=await checkCases(current.cases,infer,signal);
      signal.throwIfAborted();
      if(passed<count){
        state([t('{0} of {1} cases failed. See the results below.',count-passed,count),...warnings].join('\n'),'error');
        return;
      }
      done();return;
    }
    const {outputs,text,ms,empty}=await infer(values);
    signal.throwIfAborted();
    const bad=outputs.find(o=>o.name==='status')?.values.find(Boolean);
    if(bad)throw Object.assign(Error(result.entry.kind==='sequential'?statusMessage(bad):t('The model stopped with status {0}.',bad)),{translated:true});
    built=result;
    $('answer').hidden=$('weights').hidden=false;
    $('output').textContent=empty?t('No result'):text||(result.entry.kind==='sequential'?t('Empty text'):outputs[0].values.slice(0,512).join(' ')||t('No result'));
    $('elapsed').textContent=ms.toLocaleString(lang,{maximumFractionDigits:2})+' ms';
    done();
  }catch(e){if(pending===ctl)state(signal.aborted?t('Interrupted.'):explain(e),'error')}
  finally{
    if(pending===ctl){
      setPending(null);
      if(restoreFocus&&document.activeElement===document.body)button.focus({preventScroll:true});
    }
  }
}
$('run').onclick=()=>execute();
$('checkCases').onclick=()=>execute(true);
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){drawer(false);pending?.abort()}
  if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();execute()}
});
function quiz(l){
  const q=l.quiz;
  rich($('question'),q.question);
  $('options').replaceChildren();$('feedback').textContent='';
  q.options.forEach((value,i)=>{
    const label=node('label'),radio=node('input'),text=node('span');
    radio.type='radio';radio.name='option';radio.value=i;
    rich(text,value);label.append(radio,text);$('options').append(label);
  });
  $('check').onclick=()=>{
    const answer=document.querySelector('[name=option]:checked');
    const right=answer&&Number(answer.value)===q.correct;
    if(right){
      completed.add(l.id);progress();
      try{localStorage.setItem(saved,JSON.stringify([...completed]))}catch{}
    }
    $('feedback').dataset.kind=right?'ok':'error';
    rich($('feedback'),!answer?t('Choose an answer first.'):t(right?'Correct! {0}':'Try again. {0}',q.why));
  };
}
function lesson(l){
  const i=lessons.indexOf(l);
  $('part').textContent=l.group;$('number').textContent=t('Lesson {0} of {1}',i+1,lessons.length);
  $('title').textContent=l.title;rich($('lead'),l.lead);
  $('body').replaceChildren(...l.body.map(text=>{const p=node('p');rich(p,text);return p}));
  if(l.suite){
    const pre=node('pre'),code=node('code');
    paint(l.suite.code,code);pre.append(code);pre.tabIndex=0;
    $('body').append(link(l.suite.path,repo+l.suite.path),pre);
  }
  $('filename').textContent=l.lang?(l.lang==='pwsh'?'Terminal · PowerShell':'Terminal'):l.id+'.aim';
  $('actions').hidden=!!l.lang;$('terminal').hidden=!l.lang;
  $('filterTests').hidden=!l.cases;
  if(l.cases)$('checkCases').textContent=t('Check {0} cases',l.cases.length);
  $('ref').href='#czytaj/'+l.ref;
  rich($('task'),l.task);
  $('open').hidden=!l.app;
  if(l.app){$('open').href='./'+l.app;$('open').textContent=l.cta||t('Open the app →')}
  reset();
  if(drafts.has(l.id)){
    const d=drafts.get(l.id);edit();$('code').value=d.code;
    showInput(d.mode,d.mode==='fields'?l.input:[]);
    $('bytes').value=d.raw;
    editorFields().forEach((el,i)=>el.value=d.fields[i]);
    state(t('Your changes stay until you reload or close this tab.'));
  }
  quiz(l);navigate('upper',i);navigate('lower',i);
}
function manual(doc){
  const container=$('manual');
  container.replaceChildren();
  if(doc){
    const top=node('div');top.className='meta';
    top.append(link(t('‹  List of articles'),'#poradniki'),link(t('Source on GitHub'),repo+(doc.source||doc.path)));
    container.append(top);
    if(doc.lang!==lang){const note=node('p',t('This article has not been translated yet.'));note.className='untranslated';container.append(note)}
    const content=node('div');
    // Build-time Markdown parser disables raw HTML and converts reference links.
    content.lang=doc.lang;
    content.innerHTML=doc.html;
    container.append(content);
    return;
  }
  const input=node('input');input.type='search';input.placeholder=t('Search titles and content…');
  input.setAttribute('aria-label',t('Search the handbook'));
  const results=node('div');
  container.append(node('h1',t('AIM handbook')),node('p',t('{0} articles. Find a command, an example, a format description or a release plan.',articles.length)),input,results);
  function show(){
    const q=normalize(input.value.trim());
    const list=node('ul');
    for(const a of articles){
      if(q&&!normalize(a.title+' '+a.path).includes(q)&&!a.search.includes(q))continue;
      const li=node('li');li.append(link(a.title,'#czytaj/'+a.path));
      if(a.lang!==lang){li.lang=a.lang;li.append(' ',node('small',languages[a.lang]))}
      list.append(li);
    }
    results.replaceChildren(node('strong',t('Results · {0}',list.childElementCount)),list);
  }
  input.oninput=show;show();
}
function render(){
  pending?.abort();setPending(null);drawer(false);$('query').value='';
  const [route,section]=location.hash.slice(1).split('!');
  current=route==='poradniki'||route.startsWith('czytaj/')?null:lessons.find(l=>l.id===route)||lessons[0];
  active=articles.find(a=>'czytaj/'+a.path===route);
  $('manual').hidden=!!current;$('lesson').hidden=!current;
  mark($('library'),!current);mark($('course'),!!current);
  if(current)lesson(current);else manual(active);
  document.title=(current?.title||active?.title||t('Handbook'))+' · AIM';
  sidebar();$('categories').replaceChildren();
  for(const group of new Set(lessons.map(l=>l.group))){
    const a=link(group,'#'+lessons.find(l=>l.group===group).id);
    mark(a,current?.group===group);$('categories').append(a);
  }
  $('contents').replaceChildren();
  const titles=$('tresc').querySelectorAll('article:not([hidden]) h2');
  if(titles.length)$('contents').append(node('strong',t('On this page')));
  for(const title of titles){
    const b=node('button',title.textContent);b.onclick=()=>title.scrollIntoView();
    $('contents').append(b);
  }
  window.scrollTo(0,0);
  $('tresc').focus({preventScroll:true});
  if(!mobile.matches){
    const nav=$('toc').querySelector('a[aria-current]');
    if(nav){const top=nav.getBoundingClientRect().top-$('panel').getBoundingClientRect().top;
      if(top<90||top>$('panel').clientHeight-50)$('panel').scrollTop+=top-105;}
  }
  if(section){try{$('doc-'+decodeURIComponent(section))?.scrollIntoView()}catch{}}
}
$('query').oninput=sidebar;
$('query').onkeydown=e=>{if(e.key==='Enter')$('toc').querySelector('a')?.click()};
$('toc').onclick=e=>{if(e.target.closest('a'))drawer(false)};
// Kod strony ma teksty angielskie. Zapamiętaj je przed pierwszą zamianą.
const fixed=[];
for(const el of document.querySelectorAll('[data-t]')){
  for(const name of el.dataset.t.split(' '))
    fixed.push([el,name,name==='text'?el.textContent:el.getAttribute(name)]);
}
const page=document.title;
async function json(name){
  const response=await fetch('./'+name);
  if(!response.ok)throw fail('Could not download {0}',name);
  return response.json();
}
let request=0;
async function open(next){
  const turn=++request;
  const [course,base,translated]=await Promise.all([
    json(next==='pl'?'kurs.json':'kurs.'+next+'.json'),json('poradniki.json'),
    next==='pl'?[]:json('poradniki.'+next+'.json')
  ]);
  if(turn!==request)return;
  pending?.abort();setPending(null);
  lang=next;
  const versions=new Map(translated.map(a=>[a.path,a]));
  lessons=course;
  articles=base.map(a=>({...a,lang:'pl',...versions.get(a.path)}));
  for(const a of articles)a.search=normalize(a.html.replace(/<[^>]*>/g,' '));
  articles.sort((a,b)=>(a.lang!==lang)-(b.lang!==lang)||a.title.localeCompare(b.title,a.lang));
  document.documentElement.lang=$('language').value=lang;
  document.title=t(page);
  for(const [el,name,text] of fixed)if(name==='text')el.textContent=t(text);else el.setAttribute(name,t(text));
  render();
}
const failed=e=>{$('title').textContent=t('Could not open the course. Reload the page.');state(explain(e),'error')};
for(const [code,name] of Object.entries(languages)){
  const option=node('option',code.toUpperCase()+' · '+name);option.value=code;option.lang=code;$('language').append(option);
}
$('language').value=lang;
$('language').onchange=()=>{rememberLanguage($('language').value);open($('language').value).catch(failed)};
window.addEventListener('languagechange',()=>{if(!remembered()&&detect()!==lang)open(detect()).catch(failed)});
try{
  await open(lang);
  window.addEventListener('hashchange',render);
}catch(e){failed(e)}
