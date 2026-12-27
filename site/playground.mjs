import {catalog,run} from './catalog-engine.mjs';
const $ = id=>document.getElementById(id);
const code=$('code'), input=$('input'), mode=$('mode'), list=$('template');
const utf = new TextEncoder();
let current, built, pending, selected=[], compiler, examples=[], dirty=false;

function status(state,text) {
  $('status').dataset.state=state;
  $('status').textContent=text;
}
function clearOutput() {
  $('output').hidden=$('picture').hidden=$('ports').hidden=true;
  $('output').textContent=$('timing').textContent=$('ports').querySelector('pre').textContent='';
}
function invalidate(message='Kod zmieniony. Skompiluj program ponownie.') {
  dirty=true;
  built=null;
  $('models').hidden=$('run').disabled=true;
  clearOutput();
  status('idle',message);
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
code.oninput=()=>{refresh();invalidate();};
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
  $('files').textContent=files.map(f=>f.name).join(' · ') || 'Brak zależności';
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
  const text=p?.utf8 || !p || !p.values.length;
  mode.value=text?'text':'bytes';
  input.value=p?(text ? new TextDecoder().decode(Uint8Array.from(p.values)) : p.values.join(' ')):'';
  $('hint').textContent=p?.hint || '';
  input.placeholder=p?.values.length?'Wpisz własne dane':'Opcjonalne dane wejściowe';
  resetFiles();
  const external=/^\s*(?:import\s+"|(?:[\w ]+)\s+from\s+"|(?:train|validate)\s+")/m.test(entry.source);
  invalidate(external?'Ten przykład odwołuje się do innych plików. Dołącz zależności lub uruchom gotowy model w katalogu.':
    'Ctrl + Enter kompiluje program. Pierwsze uruchomienie pobierze środowisko WebAssembly.');
  dirty=false;
}
const canReplace=()=>!dirty || confirm('Zastąpić edytowany kod? Zapisz go wcześniej, jeśli chcesz go zachować.');
list.onchange=()=>{
  const entry=examples.find(e=>e.id===list.value);
  if (!entry || !canReplace()) { list.value=examples.includes(current)?current.id:''; return; }
  open(entry);
  history.replaceState(null,'','#'+entry.id);
};
$('load').onclick=()=>$('file').click();
$('file').onchange=async e=>{
  const file=e.target.files[0];
  e.target.value='';
  if (!file || !canReplace()) return;
  if (file.size>65536) return status('error','Kod może mieć do 64 KiB.');
  try {
    open({id:file.name,source:new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer()),inputs:[]});
    history.replaceState(null,'',location.pathname);
  } catch { status('error','Wybierz plik .aim w UTF-8.'); }
};
$('deps').onclick=()=>$('dependencies').click();
$('dependencies').onchange=e=>{
  const files=Array.from(e.target.files);
  if (files.length>16 || files.reduce((s,f)=>s+f.size,0)>8*1024**2) return status('error','Maksymalnie 16 plików i 8 MiB.');
  const names=new Set(['main.aim']);
  for (const {name} of files) {
    if (names.has(name)) return status('error','Nazwa pliku jest zajęta. '+name);
    names.add(name);
  }
  resetFiles(files);
  invalidate('Dołączono pliki. Skompiluj projekt.');
};
$('forget').onclick=()=>{resetFiles();invalidate();};
input.oninput=mode.onchange=()=>{
  clearOutput();
  status('idle',built?'Dane zmienione. Uruchom ponownie.':'Skompiluj program.');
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

function compile(source,files,signal) {
  signal.throwIfAborted();
  compiler??=new Worker('./compiler-worker.mjs',{type:'module'});
  return new Promise((resolve,reject)=>{
    const stop=()=>finish(signal.reason);
    const timer=setTimeout(()=>finish(Error('Kompilacja trwa ponad 90 s. Sprawdź połączenie lub skróć program.')),90000);
    function finish(error,data) {
      signal.removeEventListener('abort',stop);
      clearTimeout(timer);
      compiler.onmessage=compiler.onerror=compiler.onmessageerror=null;
      if (error) {
        compiler.terminate(); compiler=null;
        reject(error);
      } else if (data.error) reject(Error(data.error));
      else resolve(data);
    }
    compiler.onmessage=e=>finish(null,e.data);
    compiler.onerror=compiler.onmessageerror=()=>finish(Error('Nie udało się załadować środowiska kompilatora.'));
    signal.addEventListener('abort',stop,{once:true});
    try { compiler.postMessage({source,files}); } catch (e) { finish(e); }
  });
}
function dataFor(entry) {
  if (entry.inputs.length!==1) throw Error('Ten model wymaga kilku wejść. Użyj pobranych wag lub katalogu.');
  const raw=input.value.trim();
  const values=mode.value==='text'?Array.from(utf.encode(input.value)):
    raw?raw.split(/[\s,;]+/).map(x=>/^\d+$/.test(x)?Number(x):NaN):[];
  return {[entry.inputs[0].name]:values};
}
function lock(flag) {
  for (const id of ['template','load','deps','forget','code','input','mode','compile']) $(id).disabled=flag;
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
      invalidate();
      lock(true);
      const source=code.value;
      if (utf.encode(source).length>65536) throw Error('Kod może mieć do 64 KiB.');
      status('working',compiler?'Kompiluję…':'Uruchamiam kompilator WebAssembly…');
      const files=await Promise.all(selected.map(async f=>({name:f.name,bytes:new Uint8Array(await f.arrayBuffer())})));
      built=await compile(source,files,signal);
      built.entry.id=source===current?.source ? current.id : 'main.aim';
      built.entry.recordText=/\bprint\b/.test(source);
      $('models').hidden=false;
      $('graph').textContent=built.entry.nodes+' węzłów · '+built.entry.kind;
      $('onnx').textContent='ONNX ↓ '+(built.bytes.length/1024).toFixed(1)+' KiB';
      $('safe').textContent='SafeTensors ↓ '+(built.safe.length/1024).toFixed(1)+' KiB';
      const desc=p=>p.name+' '+p.type+'['+p.shape.join(' × ')+']';
      $('port').textContent=built.entry.inputs.map(desc).join(', ')+' → '+built.entry.outputs.map(desc).join(', ');
    }
    lock(true);
    status('working','Uruchamiam skompilowany model ONNX…');
    const result=await run(built.entry,dataFor(built.entry),{signal,compiled:built.bytes});
    const {outputs,image,text,ms}=result;
    if (image) {
      const canvas=$('picture');
      canvas.width=image.width;
      canvas.height=image.height;
      canvas.getContext('2d').putImageData(new ImageData(image.rgba,image.width,image.height),0,0);
      canvas.hidden=false;
    }
    $('output').hidden=!!image && !text;
    $('output').textContent=text || outputs[0].values.slice(0,512).join(' ') || 'Brak danych wyjściowych.';
    $('timing').textContent=ms.toLocaleString('pl',{maximumFractionDigits:2})+' ms';
    $('ports').hidden=false;
    $('ports').querySelector('pre').textContent=outputs.map(o=>o.name+' ['+o.shape.join(' × ')+']\n'+o.values.join(' ')).join('\n\n');
    const errors=outputs.find(o=>o.name==='status')?.values.filter(Boolean) || [];
    status('done',[errors.length?'Sprawdź status modelu '+errors.join(', '):'Wykonano lokalnie.',...built.entry.warnings].join('\n'));
  } catch(e) {
    status(e.name==='AbortError'?'idle':'error',e.name==='AbortError'?'Przerwano.':(built?'Sprawdź dane wejściowe. ':'')+e.message);
  } finally {pending=null;lock(false);}
}
$('compile').onclick=()=>execute(true);
$('run').onclick=()=>execute(false);
$('stop').onclick=()=>pending?.abort();
refresh();
try {
  const entries=await catalog();
  const first=['hello.aim','greet.aim','calc.aim','sort.aim','raster/load_chart.aim','decisions/crate.aim'];
  const chosen=entries.find(x=>'#'+x.id===location.hash);
  examples=entries.filter(x=>x===chosen || (x.inputs.length===1 && x.kind!=='text' &&
    !['modules/decision.aim','modules/frame.aim','symbols/decision.aim'].includes(x.id) &&
    !/(?:\bfrom\s+"|\bimport\s+"|\b(?:using|train|validate)\s+"|\.aim")/m.test(x.source)));
  const rank=e=>first.includes(e.id)?first.indexOf(e.id):first.length;
  examples.sort((a,b)=>rank(a)-rank(b));
  list.replaceChildren(new Option('Własny program',''), ...examples.map(e=>new Option(e.title,e.id)));
  list.disabled=false;
  if (!dirty && !pending && examples.length) open(chosen || examples[0]);
} catch {status('error','Nie udało się pobrać przykładów. Możesz pisać własny kod.');}
