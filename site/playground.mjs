import {fail,lang,message,onLanguage,reason,show,t} from './strona.mjs';
import {compile,compiler} from './kompilacja.mjs';
import {catalog,descriptions,run} from './catalog-engine.mjs';
import {fieldsOf,asLines,fromLines} from './record-fields.mjs';
const $ = id=>document.getElementById(id);
const code=$('code'), input=$('input'), mode=$('mode'), list=$('template');
const utf = new TextEncoder();
const decoder = new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
let current, built, pending, selected=[], examples=[], dirty=false;
let format='text', manual=false, originalBytes=null;
const words={pl:{}};
const load=async next=>{ words[next]??=await descriptions(next); };
const title=entry=>words[lang]?.[entry.id]?.title ?? entry.title;
mode.value=format;
// Firefox can restore select values after scripts have initialized on reload.
window.addEventListener('pageshow',()=>{mode.value=format;});

// Only suggest a default for an empty, unconfigured editor. A stream of
// numeric samples can look exactly like UTF-8, so catalog flags take priority.
function defaultFormat(source) {
  if (fieldsOf(source)) return 'fields';
  const syntax=source.replace(/"(?:\\.|[^"\\])*"|#[^\n]*/g,' ');
  return /\b(?:record|frame|raster|batch|pipeline|plan|generate|recognize|decide)\s+\w/.test(syntax)?'bytes':'text';
}
function readInput() {
  if (format==='text') {
    if (/[\ud800-\udfff]/u.test(input.value)) throw fail('The text contains an incomplete Unicode character.');
    return Array.from(utf.encode(input.value));
  }
  if (format==='fields') {
    const fields=fieldsOf(code.value);
    if (!fields) throw fail('The code has no recognised record fields. Choose Bytes.');
    return fromLines(fields,input.value);
  }
  const raw=input.value.trim();
  return raw?raw.split(/[\s,;]+/).map((token,i)=>{
    if (!/^\d+$/.test(token) || Number(token)>255) {
      throw fail('Position {0} needs a whole byte from 0 to 255.',i+1);
    }
    return Number(token);
  }):[];
}
function asText(values) {
  let text;
  try { text=decoder.decode(Uint8Array.from(values)); }
  catch { throw fail('This sequence is not valid UTF-8 text. The bytes were kept.'); }
  // A textarea would normalize CR and CRLF to LF and silently change the input.
  if (text.includes('\r')) throw fail('A text field would change the CR character (13). The bytes were kept.');
  return text;
}
function asFields(values) {
  const fields=fieldsOf(code.value);
  if (!fields) throw fail('The code has no recognised record fields. The previous view was kept.');
  try { return asLines(fields,values); }
  catch { throw fail('The number of bytes does not match the fields of one record. The previous view was kept.'); }
}
function describeInput() {
  const fields=fieldsOf(code.value), option=mode.querySelector('[value=fields]');
  option.hidden=option.disabled=!fields && format!=='fields';
  input.placeholder=format==='text'?t('Type some text, for example Ola'):format==='fields'?fields?.map(f=>f.name+' = '+Array(f.count).fill(Math.max(1,f.min)).join(' ')).join('\n') || '':t('Enter bytes, for example 79 108 97');
  const hint=format!=='fields' && current?.source===code.value && (words[lang]?.[current.id]?.hint || current.inputs[0]?.hint);
  const help=t(format==='text'?'Spaces and new lines are part of the text.':format==='fields'?'One field per line, name = number.':'Separate numbers from 0 to 255 with spaces or commas.');
  let size;
  try { size=readInput().length+' B'; }
  catch (error) { size=reason(error); }
  $('hint').textContent=[size,hint || help].join(' · ');
}

function status(state,make) {
  $('status').dataset.state=state;
  show($('status'),typeof make==='function'?make:()=>t(make));
}
function clearOutput() {
  $('output').hidden=$('picture').hidden=$('ports').hidden=true;
  // Pusty napis zastępuje też funkcję, która po zmianie języka przywróciłaby stary wynik.
  for (const id of ['output','timing']) show($(id),()=>'');
  $('ports').querySelector('pre').textContent='';
}
function clearModel() {
  built=null;
  $('models').hidden=$('run').disabled=true;
  clearOutput();
}
function invalidate(key='The code has changed. Compile the program again.') {
  dirty=true;
  clearModel();
  status('idle',key);
}
function position() {
  const part=code.value.slice(0,code.selectionStart).split('\n');
  $('cursor').textContent=part.length+' · '+(part.at(-1).length+1);
}
function refresh() {
  $('lines').textContent=code.value.split('\n').map((_,i)=>i+1).join('\n')+'\n';
  $('lines').scrollTop=code.scrollTop;
  position();
}
code.oninput=()=>{
  refresh();
  if (!input.value && !manual) format=mode.value=defaultFormat(code.value);
  describeInput();
  invalidate();
};
code.onscroll=()=>{$('lines').scrollTop=code.scrollTop;};
code.onkeyup=code.onclick=position;
document.addEventListener('keydown',e=>{
  if ((e.ctrlKey || e.metaKey) && e.key==='Enter') {
    e.preventDefault();
    if (!pending) execute(true);
  }
  if (e.key==='Escape') pending?.abort();
});
function resetFiles(files=[]) {
  selected=files;
  show($('files'),()=>files.map(f=>f.name).join(' · ') || t('No extra files'));
  $('forget').hidden=!files.length;
  $('dependencies').value='';
}
function open(entry) {
  current=entry;
  $('filename').textContent=entry.id;
  code.value=entry.source;
  code.scrollTop=code.scrollLeft=0;
  refresh();
  list.value=examples.includes(entry)?entry.id:'';
  const p=entry.inputs[0];
  manual=false;
  originalBytes=null;
  format=p?(p.utf8 || (entry.kind==='sequential' && !p.values.length)?'text':'bytes'):defaultFormat(entry.source);
  input.value=p?.values.join(' ') || '';
  if (p && format==='bytes') {
    try {
      input.value=asFields(p.values);
      format='fields';
    } catch {}
  }
  if (p && format==='text') {
    try { input.value=asText(p.values); }
    catch { format='bytes'; }
  }
  mode.value=format;
  describeInput();
  resetFiles();
  const external=/^\s*(?:import\s+"(?!std:)|(?:[\w ]+)\s+from\s+"|(?:train|validate)\s+")/m.test(entry.source);
  clearModel();
  status('idle',external?'This example refers to other files. Add them, or run the finished model in the catalogue.':
    'Ctrl + Enter compiles the program. The first run downloads the WebAssembly environment.');
  dirty=false;
}
const canReplace=()=>!dirty || confirm(t('Replace the code and the input data? You will lose unsaved changes.'));
list.onchange=()=>{
  const entry=list.value ? examples.find(e=>e.id===list.value) :
    {id:'main.aim',source:'for b in input {\n    print b\n}',inputs:[]};
  if (!entry || !canReplace()) { list.value=examples.includes(current)?current.id:''; return; }
  open(entry);
  history.replaceState(null,'',list.value?'#'+entry.id:location.pathname+location.search);
};
$('load').onclick=()=>$('file').click();
$('file').onchange=async e=>{
  const file=e.target.files[0];
  e.target.value='';
  if (!file) return;
  if (file.size>65536) return status('error','The code limit is 64 KiB.');
  try {
    const source=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
    if (!canReplace()) return;
    open({id:file.name,source,inputs:[]});
    history.replaceState(null,'',location.pathname);
  } catch { status('error','Choose an .aim file in UTF-8.'); }
};
$('deps').onclick=()=>$('dependencies').click();
$('dependencies').onchange=e=>{
  const files=Array.from(e.target.files);
  if (files.length>16 || files.reduce((s,f)=>s+f.size,0)>8*1024**2) return status('error','At most 16 files and 8 MiB.');
  const names=new Set(['main.aim']);
  for (const {name} of files) {
    if (names.has(name)) return status('error',()=>t('This file name is already used. {0}',name));
    names.add(name);
  }
  resetFiles(files);
  invalidate('Files added. Compile the project.');
};
$('forget').onclick=()=>{resetFiles();invalidate();};
input.oninput=()=>{
  dirty=true;
  originalBytes=null;
  describeInput();
  clearOutput();
  status('idle',built?'The data has changed. Run again.':'Compile the program.');
};
mode.onchange=()=>{
  if (mode.value===format) return;
  try {
    const values=readInput();
    const next=mode.value==='text'?asText(values):mode.value==='fields'?asFields(values):originalBytes ?? values.join(' ');
    originalBytes=format==='bytes'?input.value:null;
    input.value=next;
    format=mode.value;
    manual=true;
    describeInput();
    status('idle','The data view has changed. The input bytes are the same.');
  } catch (error) {
    mode.value=format;
    status('error',()=>reason(error));
  }
};

function save(data,ext) {
  const a=document.createElement('a');
  a.download=($('filename').textContent.split('/').pop().replace(/\.aim$/i,'') || 'program')+'.'+ext;
  a.href=URL.createObjectURL(new Blob([data],{type:'application/octet-stream'}));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
$('save').onclick=()=>save(utf.encode(code.value),'aim');
$('onnx').onclick=()=>save(built.bytes,'onnx');
$('safe').onclick=()=>save(built.safe,'safetensors');

function dataFor(entry) {
  if (entry.inputs.length!==1) throw fail('This model needs several inputs. Use the downloaded weights or the catalogue.');
  return {[entry.inputs[0].name]:readInput()};
}
function lock(flag) {
  for (const id of ['load','deps','forget','code','input','mode','compile']) $(id).disabled=flag;
  list.disabled=flag || !examples.length;
  $('run').disabled=flag || !built;
  $('stop').hidden=!flag;
}
async function execute(rebuild) {
  if (pending) return;
  const controller=pending=new AbortController();
  const {signal}=controller;
  clearOutput();
  try {
    if (rebuild) {
      clearModel();
      lock(true);
      const source=code.value;
      if (utf.encode(source).length>65536) throw fail('The code limit is 64 KiB.');
      status('working',compiler?'Compiling…':'Starting the WebAssembly compiler…');
      const files=await Promise.all(selected.map(async f=>({name:f.name,bytes:new Uint8Array(await f.arrayBuffer())})));
      built=await compile(source,files,signal);
      built.entry.id=source===current?.source ? current.id : 'main.aim';
      built.entry.recordText=/\bprint\b/.test(source);
      $('models').hidden=false;
      const {nodes,kind}=built.entry;
      show($('graph'),()=>t('{0} nodes · {1}',nodes,kind));
      $('onnx').textContent='ONNX ↓ '+(built.bytes.length/1024).toFixed(1)+' KiB';
      $('safe').textContent='SafeTensors ↓ '+(built.safe.length/1024).toFixed(1)+' KiB';
      const desc=p=>p.name+' '+p.type+'['+p.shape.join(' × ')+']';
      $('port').textContent=built.entry.inputs.map(desc).join(', ')+' → '+built.entry.outputs.map(desc).join(', ');
    }
    lock(true);
    status('working','Running the compiled ONNX model…');
    const result=await run(built.entry,dataFor(built.entry),{signal,compiled:built.bytes,preserveText:true});
    const {outputs,image,text,ms}=result;
    if (image) {
      const canvas=$('picture');
      canvas.width=image.width;
      canvas.height=image.height;
      canvas.getContext('2d').putImageData(new ImageData(image.rgba,image.width,image.height),0,0);
      canvas.hidden=false;
    }
    $('output').hidden=!!image && !text;
    show($('output'),()=>result.empty?t('No result'):text || outputs[0].values.slice(0,512).join(' ') || t('No output data.'));
    show($('timing'),()=>ms.toLocaleString(lang,{maximumFractionDigits:2})+' ms');
    $('ports').hidden=false;
    $('ports').querySelector('pre').textContent=outputs.map(o=>o.name+' ['+o.shape.join(' × ')+']\n'+o.values.join(' ')).join('\n\n');
    const errors=outputs.find(o=>o.name==='status')?.values.filter(Boolean) || [];
    const {warnings}=built.entry;
    status('done',()=>[errors.length?t('Check the model status {0}',errors.join(', ')):t('Computed on your device.'),...warnings.map(message)].join('\n'));
  } catch(e) {
    const input=!!built;
    if (e.name==='AbortError') status('idle','Interrupted.');
    else status('error',()=>(input?t('Check the input data.')+' ':'')+reason(e));
  } finally {pending=null;lock(false);}
}
$('compile').onclick=()=>execute(true);
$('run').onclick=()=>execute(false);
$('stop').onclick=()=>pending?.abort();
refresh();
describeInput();
onLanguage(describeInput,async next=>{ if (examples.length) await load(next); });
try {
  // Bez opisów w danym języku zostają polskie. Język mógł się zmienić podczas pobierania.
  const [entries]=await Promise.all([catalog(),load(lang).catch(console.error)]);
  if (!words[lang]) await load(lang).catch(console.error);
  const first=['hello.aim','dostawa.aim','greet.aim','calc.aim','sort.aim','raster/load_chart.aim','decisions/crate.aim'];
  const chosen=entries.find(x=>'#'+x.id===location.hash);
  examples=entries.filter(x=>x===chosen || (x.inputs.length===1 && x.kind!=='text' &&
    !/(?:\bfrom\s+"|\bimport\s+"|\b(?:using|train|validate)\s+"|\.aim")/m.test(x.source)));
  const rank=e=>first.includes(e.id)?first.indexOf(e.id):first.length;
  examples.sort((a,b)=>rank(a)-rank(b));
  list.replaceChildren(show(new Option('',''),()=>t('Your own program')),
    ...examples.map(e=>show(new Option('',e.id),()=>title(e))));
  list.disabled=!!pending;
  if (!current && !dirty && !pending && !built && !input.value && !manual && examples.length) open(chosen || examples[0]);
} catch {status('error','Could not download the examples. You can write your own code.');}
