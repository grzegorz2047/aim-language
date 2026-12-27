import * as ort from './vendor/ort.wasm.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.proxy = false;
ort.env.logLevel = 'error';
const $ = id => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role=tab]')];
const captions = {
  north_raster:'Północ · 192 × 108 pikseli', hello:'Hello world · Pierwszy program',
  crate:'Skrzynia · Wybór optymalnego zestawu', notice:'Drukarnia · Tekst z regułami',
  notes:'AIM Lab · Klasyfikacja zdań'
};
const weights = {notice:'writer.safetensors', notes:'intent.safetensors'};
const sources = {}, sessions = {}, files = new Map(), decoder = new TextDecoder();
let current = 'north_raster', dictionary, ready = false;
const num = id => Number($(id).value);

async function fetchFile(name) {
  const response = await fetch('./examples/' + name);
  if (!response.ok) throw Error('Nie udało się pobrać ' + name);
  const bytes = new Uint8Array(await response.arrayBuffer());
  files.set(name, {bytes, url: URL.createObjectURL(new Blob([bytes]))});
  return bytes;
}

function status(text, cls) {
  $('runtime').textContent = text;
  $('runtime').className = 'runtime ' + cls;
}

function error(reason) {
  console.error(reason);
  status('Błąd wykonania', 'failed');
  $('error').hidden = false;
  $('error').textContent = 'Nie udało się uruchomić modelu. Odśwież stronę w aktualnej przeglądarce z obsługą WebAssembly.';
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
  const pattern = /(?<comment>#.*)|(?<string>"[^"]*")|(?<kw>\b(?:let|if|else|record|choose|copy|immutable|seed|fn|model|generate|using|decide|propose|check|from|frame|grammar|literal|maximize|print|emit|end|raster|return)\b)|(?<type>\b(?:u8|u16le|u16|bool|digits|size|output|max_bytes)\b)|(?<number>\b\d+\b)/gu;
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
  $('caption').textContent = captions[key];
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
    $('announce').textContent = 'Skopiowano kod.';
    button.textContent = '✓';
    setTimeout(()=> {button.replaceChildren(before);},1400);
  } catch {
    const selection = window.getSelection(), range = document.createRange();
    range.selectNodeContents($('source'));
    selection.removeAllRanges();
    selection.addRange(range);
    $('announce').textContent = 'Zaznaczono kod. Użyj polecenia Kopiuj.';
  }
});

const canvas = document.querySelector('canvas'), ctx = canvas.getContext('2d',{alpha:false});
const image = ctx.createImageData(192,108);
const palette = Array.from({length:100},()=>[0,0,0,255]);
function rgb(hex) { return hex.match(/../g).map(s=>parseInt(s,16)); }
function gradient(a,b,from,to) {
  const left=rgb(from), right=rgb(to);
  for (let i=a;i<=b;i++) for (let k=0;k<3;k++) {
    const v = left[k]+(right[k]-left[k])*(i-a)/(b-a);
    palette[i][k] = v%1===0.5 ? Math.round(v/2)*2 : Math.round(v);
  }
}
gradient(10,19,'091432','34447d');
gradient(20,25,'444983','ec8896');
gradient(25,29,'ec8896','ffcbb0');
gradient(30,39,'1e617f','249e9e');
gradient(40,49,'50dbc0','b2ffd0');
gradient(50,59,'385589','101e45');
gradient(60,69,'5c89ad','2b527d');
[71,72,75,80,81,82,88,89,90,91,92].forEach((i,k)=>{
  const colors = '575789 c2b9df 263560 fff4c4 ffb896 e3fbff fdb8aa ffba65 09132e 331c3b b44c56';
  palette[i] = [...rgb(colors.split(' ')[k]),255];
});
let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
let seed=41, drawing=false, queued=false, runs=0;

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
  $('toggle').setAttribute('aria-label',playing?'Wstrzymaj animację':'Odtwórz animację');
  $('toggle').querySelector('use').setAttribute('href',playing?'#i-pause':'#i-play');
}
pause(!playing);
$('toggle').onclick=()=>pause(playing);
$('phase').oninput=()=>{pause(true);paint().catch(error);};
$('landscape').onclick=()=>{
  seed=(seed+73)%256;
  $('place').textContent='Ziarno '+seed;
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

const goods=[['Namiot',4,3,7],['Śpiwór',2,2,4],['Kuchenka',2,1,4],['Zapas wody',3,4,5]];
async function crate() {
  const kg=num('kg'), litres=num('litres');
  $('kg-value').value=kg+' kg'; $('litres-value').value=litres+' l';
  const fields=[kg,litres,0,0];
  for(let i=1;i<=3;i++) fields.push(...goods.map(row=>row[i]),0,0,0,0);
  const {output,status}=await infer('crate',fields,[1,28]);
  if (Number(status[0]) || Number(output[0])!==2) throw Error('Nieprawidłowy wynik skrzyni');
  const mask=Number(output[1]);
  $('items').replaceChildren(...goods.map(([item,m,v,p],i)=>{
    const li=document.createElement('li'), selected=Boolean(mask & (1<<i));
    const label=document.createElement('b'), values=document.createElement('small');
    label.textContent=item;
    values.textContent=m+' kg · '+v+' l · '+p+' pkt';
    li.classList.toggle('taken',selected);
    li.append(span('',selected?'✓':'–'),label,values);
    return li;
  }));
  $('crate-answer').value=mask ? 'Wybrane przedmioty · '+Number(output[2])+' pkt' : 'Brak pasujących przedmiotów · 0 pkt';
}
async function notice() {
  if (!$('notice-form').reportValidity()) return;
  const t=num('minutes');
  const fields=[...new TextEncoder().encode($('job').value),t%256,t>>8,num('seed')];
  const {output,length,status}=await infer('notice',fields,[1,9]);
  $('notice-answer').value=Number(status[0])?'Sprawdź dane zlecenia.':decoder.decode(output.slice(0,Number(length[0])));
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
    $('notes-answer').value='Podaj od 1 do 32 wierszy.'; return;
  }
  const {output,length,status}=await infer('notes',lines.flatMap(features),[lines.length,16]);
  const labels=['Informacja','Zadanie','Decyzja','Pytanie'];
  $('notes-answer').value=lines.map((s,i)=>{
    const label=Number(status[i]) || Number(length[i])!==2 ? 'Brak wyniku':labels[output[2*i]];
    return label+(output[2*i+1]?' · termin':'')+' — '+s;
  }).join('\n');
}
async function hello() {
  const {output}=await infer('hello',[],[0]);
  $('hello-answer').value=decoder.decode(output);
  $('run-count').textContent='Liczba uruchomień · '+(++runs);
}
for (const id of ['kg','litres']) $(id).oninput=()=>crate().catch(error);
$('seed').oninput=()=>{$('seed-value').value=$('seed').value;};
$('say').onclick=()=>hello().catch(error);
for (const id of ['notice','notes']) {
  $(id+'-form').oninput=()=>{$(id+'-answer').value='';};
  $(id+'-form').onsubmit=event=>{event.preventDefault();(id==='notes'?notes():notice()).catch(error);};
}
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
  await ({north_raster:paint,crate,hello,notes,notice})[current]();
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
  status('ONNX · lokalnie','ready');
  requestAnimationFrame(tick);
}
boot().catch(error);
