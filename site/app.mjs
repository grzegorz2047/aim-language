import { show, t } from './strona.mjs';
import { palette } from './palette.mjs';
import * as ort from './vendor/ort.wasm.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.proxy = false;
ort.env.logLevel = 'error';
const $ = id => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role=tab]')];
const captions = {
  dostawa:'Delivery · price by mass',
  north_raster:'Aurora · a 192 × 108 pixel image', hello:'First program · one line',
  crate:'Packing · the best set', notes:'Notes · what follows from them'
};
const weights = {notes:'intent.safetensors'};
const sources = {}, sessions = {}, files = new Map(), decoder = new TextDecoder();
let current = tabs.find(tab=>'#'+tab.id===location.hash)?.dataset.key || 'dostawa', dictionary, ready = false;
const num = id => Number($(id).value);

async function fetchFile(name) {
  const response = await fetch('./examples/' + name);
  if (!response.ok) throw Error(t('Could not download {0}',name));
  const bytes = new Uint8Array(await response.arrayBuffer());
  files.set(name, {bytes, url: URL.createObjectURL(new Blob([bytes]))});
  return bytes;
}

function status(key, cls) {
  show($('runtime'),()=>t(key));
  $('runtime').className = 'runtime ' + cls;
}

function error(reason) {
  console.error(reason);
  status('The run failed', 'failed');
  $('error').hidden = false;
  show($('error'),()=>t('Could not run the program. Reload the page in an up-to-date browser with WebAssembly.'));
  playing = false;
}

async function infer(name, values, shape) {
  const input = new ort.Tensor('uint8', new Uint8Array(values), shape);
  const result = await sessions[name].run({input});
  const outputs = Object.fromEntries(Object.entries(result).map(([k,t]) => [k,t.data.slice()]));
  for (const t of Object.values(result)) t.dispose();
  input.dispose();
  return outputs;
}

function span(cls, text) {
  const element = document.createElement('span');
  element.className = cls;
  element.textContent = text;
  return element;
}

function highlight(key) {
  const code = $('source');
  code.replaceChildren();
  const pattern = /(?<comment>#.*)|(?<string>"[^"]*")|(?<kw>\b(?:let|if|else|in|record|choose|copy|immutable|seed|fn|model|generate|using|decide|propose|check|from|frame|grammar|literal|maximize|print|emit|end|raster|return)\b)|(?<type>\b(?:u8|u16le|u16|bool|digits|size|output|max_bytes)\b)|(?<number>\b\d+\b)/gu;
  sources[key].trimEnd().split(/\r?\n/).forEach((line,i) => {
    const row = span('line','');
    row.dataset.line = i+1;
    let last = 0;
    for (const match of line.matchAll(pattern)) {
      row.append(line.slice(last,match.index),span(Object.keys(match.groups).find(k=>match.groups[k]),match[0]));
      last = match.index + match[0].length;
    }
    row.append(line.slice(last));
    code.append(row,'\n');
  });
  code.parentElement.scrollTo(0,0);
}

function showFiles(key) {
  $('filename').textContent = key + '.aim';
  show($('caption'),()=>t(captions[key]));
  for (const [id,name] of [['source',key+'.aim'],['model',key+'.onnx'],['weight',weights[key]]]) {
    const a = $(id+'-download');
    a.hidden = !name;
    if (name) {
      a.download = name;
      a.href = files.get(name).url;
    }
  }
  highlight(key);
}

$('copy').addEventListener('click',async () => {
  const button = $('copy'), before = button.firstElementChild;
  if (!before) return;
  try {
    await navigator.clipboard.writeText(sources[current]);
    show($('announce'),()=>t('The code has been copied.'));
    button.textContent = '✓';
    setTimeout(()=> {button.replaceChildren(before);},1400);
  } catch {
    const selection = window.getSelection(), range = document.createRange();
    range.selectNodeContents($('source'));
    selection.removeAllRanges();
    selection.addRange(range);
    show($('announce'),()=>t('The code is selected. Use the Copy command.'));
  }
});

const canvas = document.querySelector('canvas'), ctx = canvas.getContext('2d',{alpha:false});
const image = ctx.createImageData(192,108);
let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
let seed=41, drawing=false, queued=false;

async function paint() {
  if (drawing) { queued=true; return; }
  drawing=true;
  try {
    const phase=num('phase');
    const {output} = await infer('north_raster',[phase,seed],[2]);
    for (let i=0;i<output.length;i++) image.data.set(palette[output[i]],i*4);
    ctx.putImageData(image,0,0);
    canvas.hidden=false;
    $('poster').hidden=true;
  } finally {
    drawing=false;
    if (queued) {queued=false; paint().catch(error);}
  }
}

function pause(state) {
  playing=!state;
  show($('toggle'),()=>t(playing?'Pause the animation':'Play the animation'),'aria-label');
  $('toggle').querySelector('use').setAttribute('href',playing?'#i-pause':'#i-play');
}
pause(!playing);
$('toggle').onclick=()=>pause(playing);
$('phase').oninput=()=>{pause(true);paint().catch(error);};
$('landscape').onclick=()=>{
  seed=(seed+73)%256;
  paint().catch(error);
};
$('capture').onclick=()=>{
  const large=document.createElement('canvas');
  large.width=1152;large.height=648;
  const renderer=large.getContext('2d');
  renderer.imageSmoothingEnabled=false;
  renderer.drawImage(canvas,0,0,large.width,large.height);
  const a=document.createElement('a');
  a.download='polnoc-'+seed+'.png';a.href=large.toDataURL();a.click();
};
let lastFrame=0;
function tick(now) {
  if (playing && current==='north_raster' && !document.hidden && !drawing && now-lastFrame>=1000/30) {
    lastFrame=now;
    $('phase').value=(num('phase')+1)%256;
    paint().catch(error);
  }
  requestAnimationFrame(tick);
}

// Szybkie pisanie uruchamia obliczenia po kolei. Pokazujemy tylko ostatni wynik.
let pricing=Promise.resolve();
function delivery() {
  const text=$('masa').value, grams=Number(text);
  for (const button of document.querySelectorAll('[data-mass]'))
    button.setAttribute('aria-pressed',String(button.dataset.mass===text));
  pricing=pricing.then(async()=>{
    if ($('masa').value!==text) return;
    let price;
    if (text && Number.isInteger(grams) && grams>=0 && grams<=65535) {
      const {output,length,status}=await infer('dostawa',[grams%256,grams>>8],[1,2]);
      if (!Number(status[0])) price=decoder.decode(output.slice(0,Number(length[0])));
    }
    if ($('masa').value!==text) return;
    $('masa').setAttribute('aria-invalid',String(!price));
    $('dostawa-answer').classList.toggle('invalid',!price);
    show($('dostawa-answer'),()=>price || t('Enter a whole number from 1 to 5000.'));
  });
  return pricing;
}
$('masa').oninput=()=>delivery().catch(error);
document.querySelectorAll('[data-mass]').forEach(button=>{
  button.onclick=()=>{$('masa').value=button.dataset.mass;delivery().catch(error);};
});
const goods=[['Tent',4,3,7],['Sleeping bag',2,2,4],['Camping stove',2,1,4],['Water supply',3,4,5]];
async function crate() {
  const kg=num('kg'), litres=num('litres');
  $('kg-value').value=kg+' kg'; $('litres-value').value=litres+' l';
  const fields=[kg,litres,0,0];
  for(let i=1;i<=3;i++) fields.push(...goods.map(row=>row[i]),0,0,0,0);
  const {output,status}=await infer('crate',fields,[1,28]);
  if (Number(status[0]) || Number(output[0])!==2) throw Error('Invalid crate result');
  const mask=Number(output[1]);
  $('items').replaceChildren(...goods.map(([item,m,v,p],i)=>{
    const li=document.createElement('li'), selected=Boolean(mask & (1<<i));
    const label=document.createElement('b'), values=document.createElement('small');
    show(label,()=>t(item));
    show(values,()=>t('{0} kg · {1} l · {2} pts',m,v,p));
    li.classList.toggle('taken',selected);
    li.append(span('',selected?'✓':'–'),label,values);
    return li;
  }));
  show($('crate-answer'),()=>mask ? t('The best set · {0} pts',Number(output[2])) : t('Nothing fits'));
}
function features(s) {
  s=s.normalize('NFC').toLowerCase();
  const words=s.match(/[a-ząćęłńóśźż]+/g)||[];
  const hit=k=>words.some(w=>dictionary[k].includes(w));
  return [s.includes('?'),dictionary.interrogative.includes(words[0]),hit('task'),hit('command'),hit('promise'),
    hit('necessary'),hit('decision'),hit('choice'),hit('done'),hit('negation'),hit('time'),
    // Python re: word characters are letters, numbers and "_", and \d includes Unicode Nd.
    /(?:^|[^\p{L}\p{N}_])(?:(?:[01]?\p{Nd}|2[0-3]):[0-5]\p{Nd}|(?:0?[1-9]|[12]\p{Nd}|3[01])[./](?:0?[1-9]|1[0-2])(?:[./]\p{Nd}{2,4})?)(?![\p{L}\p{N}_])/u.test(s),
    words.some(w=>w.length>=4&&w.endsWith('ć')),hit('request'),hit('info'),hit('cancelled')].map(Number);
}
async function notes() {
  const lines=$('sentence').value.split('\n').map(s=>s.trim()).filter(Boolean);
  if (!lines.length || lines.length>32) {
    show($('notes-answer'),()=>t('Enter from 1 to 32 lines.')); return;
  }
  const {output,length,status}=await infer('notes',lines.flatMap(features),[lines.length,16]);
  const labels=['Information','Task','Decision','Question'];
  show($('notes-answer'),()=>lines.map((s,i)=>{
    const label=Number(status[i]) || Number(length[i])!==2 ? 'No result':labels[output[2*i]];
    return t(label)+(output[2*i+1]?' · '+t('deadline'):'')+' — '+s;
  }).join('\n'));
}
async function hello() {
  const {output}=await infer('hello',[],[0]);
  $('hello-answer').value=decoder.decode(output);
}
for (const id of ['kg','litres']) $(id).oninput=()=>crate().catch(error);
$('say').onclick=()=>hello().catch(error);
$('notes-form').oninput=()=>show($('notes-answer'),()=>'');
$('notes-form').onsubmit=event=>{event.preventDefault();notes().catch(error);};
async function select(tab) {
  current=tab.dataset.key;
  for (const other of tabs) {
    const active=other===tab;
    other.setAttribute('aria-selected',String(active));other.tabIndex=active?0:-1;
    $(other.dataset.key).hidden=!active;
  }
  $('panel').setAttribute('aria-labelledby',tab.id);
  if (sources[current]) showFiles(current);
  if (!ready) return;
  await ({dostawa:delivery,north_raster:paint,crate,hello,notes})[current]();
}
tabs.forEach((tab,i)=>{
  tab.onclick=()=>select(tab).catch(error);
  tab.onkeydown=event=>{
    const jump={ArrowLeft:i-1,ArrowRight:i+1,Home:0,End:tabs.length-1}[event.key];
    if (jump===undefined) return;
    event.preventDefault();
    const next=tabs[(jump+tabs.length)%tabs.length];
    next.focus();next.click();
  };
});

async function boot() {
  const controls=[...$('panel').querySelectorAll('input,textarea,button')];
  controls.forEach(el=>{el.disabled=true;});
  const keys=tabs.map(t=>t.dataset.key);
  const assets=keys.flatMap(key=>[key+'.aim',key+'.onnx']);
  await Promise.all([...assets,...Object.values(weights),'features.json'].map(fetchFile));
  dictionary=JSON.parse(decoder.decode(files.get('features.json').bytes));
  for (const key of keys) sources[key]=decoder.decode(files.get(key+'.aim').bytes);
  showFiles(current);
  for (const key of keys) {
    sessions[key]=await ort.InferenceSession.create(files.get(key+'.onnx').bytes,{executionProviders:['wasm']});
  }
  ready=true;
  controls.forEach(el=>{el.disabled=false;});
  await select(tabs.find(tab=>tab.dataset.key===current));
  status('Runs on your device','ready');
  requestAnimationFrame(tick);
}
boot().catch(error);
