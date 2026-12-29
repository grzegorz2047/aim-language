import { fail, lang, onLanguage, reason, show, t, word } from './strona.mjs';
import { fieldsOf, recordEditor } from './record-fields.mjs';
import { explain } from './wyniki.mjs';

const aliases = {
  'raster/north_raster.aim':'Północ zorza', 'generation/notice.aim':'Drukarnia',
  'decisions/crate.aim':'Skrzynia', 'lab5/mosaic.aim':'Mozaika',
  'lab9/gap.aim':'Pauza', 'lab8/pairs.aim':'Dublety', 'roadmap10/pytanie.aim':'Czat',
  'batch/marks.aim':'Ogonek', 'use11/koszyk.aim':'Koszyk', 'lab3/shoal.frame.aim':'Ławica',
};
// The list, badges and links use the same catalog as the worker.
const $ = id => document.getElementById(id);
const symbols = new Map([
  ['Podstawy','code'], ['Tekst','text'], ['Kolory','color'], ['Cyfry i znaki','grid'],
  ['Czujniki','signal'], ['Obraz i dźwięk','image'], ['Planowanie','plan'],
  ['Decyzje','choice'],
]);
const featured = ['dostawa.aim','raster/north_raster.aim','greet.aim','decisions/crate.aim','use11/koszyk.aim',
                  'digits/adaptive.aim','hybrid.aim','planning/shop.aim','hello.aim'];
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
let engine, programs = [], visible = [], current, operation;
let sourceURL, lastScroll = 0, lastLink, editors = [];
// Opisy programów w innych językach. Katalog bazowy jest po polsku.
const words = {pl:{}};
const describe = (entry,key)=>words[lang]?.[entry.id]?.[key] ?? entry[key];
const cards = new Map();
const heading = document.querySelector('title');

function tag(name, text, cls) {
  const node = document.createElement(name);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function icon(id, cls) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
  const use = document.createElementNS(svg.namespaceURI,'use');
  use.setAttribute('href','#'+id);
  svg.setAttribute('aria-hidden','true');
  if (cls) svg.classList.add(cls);
  svg.append(use);
  return svg;
}

function normalized(text) {
  return text.toLowerCase().normalize('NFD').replace(/\p{M}/gu,'').replaceAll('ł','l');
}

function setGroup(node, entry) {
  const symbol = symbols.get(entry.group) || 'code';
  node.dataset.symbol = symbol;
  node.replaceChildren(icon(symbol),show(tag('span'),()=>word(entry.group)));
}

function card(entry) {
  const link = tag('a',undefined,'card');
  link.dataset.path = entry.id;
  link.href = '#'+entry.id;
  const meta = tag('span',undefined,'meta');
  setGroup(meta,entry);
  link.append(meta,icon('jump','go'),show(tag('h2'),()=>describe(entry,'title')),
    show(tag('p'),()=>describe(entry,'description')),tag('code',entry.id));
  cards.set(entry.id,{link});
  return link;
}

// Szukanie działa w języku strony, a polska nazwa programu pasuje zawsze.
function index() {
  for (const entry of programs) cards.get(entry.id).search = normalized([describe(entry,'title'),
    describe(entry,'description'),word(entry.group),entry.title,entry.id,aliases[entry.id]].join(' '));
}

function filter() {
  const words = normalized($('search').value.trim()).split(/\s+/);
  const group = $('group').value;
  visible = programs.filter(entry => {
    const {link, search} = cards.get(entry.id);
    link.hidden = !!((group && entry.group !== group) || !words.every(word=>search.includes(word)));
    return !link.hidden;
  });
  const active = !!(group || words[0]);
  show($('count'),()=>active ? t('Results · {0} of {1}',visible.length,programs.length) :
    t('All programs · {0}',programs.length));
  $('clear').hidden = !active;
  $('no-results').hidden = visible.length!==0;
}

function resetList() {
  for (const id of ['search','group']) $(id).value = '';
  filter();
  $('search').focus();
}

function arrange() {
  const {compare} = new Intl.Collator(lang,{numeric:true});
  const rank = entry => featured.includes(entry.id) ? featured.indexOf(entry.id) : featured.length;
  programs.sort((a,b)=>rank(a)-rank(b) || compare(describe(a,'title'),describe(b,'title')));
  $('catalog').append(...programs.map(entry=>cards.get(entry.id).link));
  const chosen = $('group').value;
  const groups = [...$('group').options].slice(1).sort((a,b)=>compare(word(a.value),word(b.value)));
  $('group').append(...groups);
  $('group').value = chosen;
  index();
}

async function load(next) {
  words[next] ??= await engine.descriptions(next);
}

function initialize(entries) {
  programs = entries.slice();
  programs.forEach(card);
  for (const value of new Set(entries.map(entry=>entry.group).filter(Boolean)))
    $('group').add(show(new Option('',value),()=>word(value)));
  arrange();
  $('group').onchange = filter;
  $('search').oninput = filter;
  $('clear').onclick = $('all').onclick = resetList;
  filter();
  $('loading').hidden = true;
  history.scrollRestoration = 'manual';
  window.addEventListener('hashchange',route);
  route();
  onLanguage(()=>{
    arrange();
    filter();
    if (!current) return;
    navigation();
    for (const {update} of editors) update();
  },load);
}

function navigation() {
  const cohort = visible.includes(current) ? visible : programs;
  const index = cohort.indexOf(current);
  $('position').textContent = (index+1)+' / '+cohort.length;
  document.querySelector('.paging').hidden = cohort.length < 2;
  for (const [control,delta] of [['previous',-1],['next',1]]) {
    const other = cohort[(index+delta+cohort.length)%cohort.length];
    $(control).href = '#'+other.id;
    show($(control),()=>describe(other,'title'),'title');
  }
}

function route() {
  let id;
  try { id = decodeURIComponent(location.hash.slice(1)); } catch { id = '?'; }
  const entry = programs.find(p=>p.id === id);
  const leavingList = !current && entry;
  if (leavingList) {
    lastScroll = scrollY;
    lastLink = entry.id;
  }
  cancel();
  if (sourceURL) URL.revokeObjectURL(sourceURL);
  sourceURL = null;
  current = entry;
  $('detail').hidden = !entry;
  $('browse').hidden = !!entry;
  const apps = id === 'aplikacje';
  $('aplikacje').hidden = !!entry;
  $('missing').hidden = !!entry || !id || apps;
  if (!entry) {
    show(heading,()=>t('Example programs · AIM'));
    if (lastLink && !id) {
      cards.get(lastLink)?.link.focus({preventScroll:true});
      scrollTo(0,lastScroll);
    } else if (apps) $('aplikacje').scrollIntoView();
    else scrollTo(0,0);
    return;
  }
  navigation();
  show(heading,()=>t('{0} · AIM catalogue',describe(entry,'title')));
  setGroup($('meta'),entry);
  for (const key of ['title','description','note']) show($(key),()=>describe(entry,key) || '');
  $('note').hidden = !entry.note;
  $('edit').href='./playground.html#'+entry.id;
  $('open-app').hidden = !entry.app;
  if (entry.app) $('open-app').href = entry.app;
  $('app-language').hidden = !!entry.app?.startsWith('./index.html');
  feedback();
  showCode(entry);
  resetInputs();
  $('title').focus({preventScroll:true});
  scrollTo(0,0);
}

// A regular href still supports opening the catalog in another tab.
$('back').onclick = event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button!==0) return;
  event.preventDefault();
  history.pushState(null,'',location.pathname+location.search);
  route();
};
$('up').onclick = () => {
  scrollTo(0,0);
  (current ? $('title') : $('search')).focus({preventScroll:true});
};
document.addEventListener('keydown',event=>{
  if (event.key==='/' && !current && !event.ctrlKey && !event.metaKey && !event.altKey
      && !event.target.matches('input,textarea,select')) {
    event.preventDefault();
    $('search').focus();
  }
  if (current && event.key==='Enter' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    $('run').click();
  }
});

function feedback(make) {
  show($('action-feedback'),make || (()=>''));
  $('action-feedback').hidden = !make;
}

async function copy(text,node,done) {
  const owner = current;
  try {
    await navigator.clipboard.writeText(text);
    if (owner===current) feedback(()=>t(done));
  } catch {
    if (owner!==current) return;
    if (node) {
      const selection = getSelection(), range = document.createRange();
      range.selectNodeContents(node);
      selection.removeAllRanges();
      selection.addRange(range);
      feedback(()=>t('The text is selected. Use the Copy command.'));
    } else feedback(()=>t('Copy the link from the address bar of your browser.'));
  }
}
$('copy').onclick = ()=>copy(current.source,$('source'),'The code has been copied.');
$('copy-result').onclick = ()=>copy(['meaning','result'].map(id=>$(id).textContent).filter(Boolean).join('\n'),$('result').hidden ? $('meaning') : $('result'),'The result has been copied.');
$('permalink').onclick = ()=>copy(location.href,null,'The link to the program has been copied. The input data stays in this tab.');

function fileSize(bytes) {
  const unit = bytes >= 1048576 ? 1048576 : bytes >= 1024 ? 1024 : 1;
  return (bytes/unit).toLocaleString(lang,{maximumFractionDigits:1})+
    (unit===1?' B':unit===1024?' KiB':' MiB');
}

function showCode(entry) {
  $('filename').textContent = entry.id;
  const code = $('source');
  code.replaceChildren();
  const pattern = /(?<comment>#.*)|(?<string>"(?:\\.|[^"\\])*")|(?<kw>\b(?:let|if|else|record|choose|copy|immutable|seed|fn|model|generate|using|decide|propose|check|from|frame|grammar|literal|maximize|minimize|print|emit|end|raster|return|for|while|in|plan|batch|map|input|train|pipeline|step|import|require|recognize|adaptive|learn|text|match|limit)\b)|(?<type>\b(?:u\d+(?:le)?|bool|digits|size|output|max_bytes)\b)|(?<number>\b\d+\b)/gu;
  entry.source.trimEnd().split(/\r?\n/).forEach((line,i)=>{
    const row = tag('span',undefined,'line');
    row.dataset.line = i+1;
    let last = 0;
    for (const match of line.matchAll(pattern)) {
      const cls = Object.keys(match.groups).find(k=>match.groups[k]!==undefined);
      row.append(line.slice(last,match.index),tag('span',match[0],cls));
      last = match.index+match[0].length;
    }
    row.append(line.slice(last));
    code.append(row,'\n');
  });
  code.parentElement.scrollTop = 0;
  sourceURL = URL.createObjectURL(new Blob([entry.source],{type:'text/plain;charset=utf-8'}));
  $('source-download').href = sourceURL;
  $('source-download').download = entry.id.split('/').pop();
  $('model-download').disabled = false;
  show($('size'),()=>fileSize(entry.size));
}

$('model-download').onclick = async()=>{
  const entry = current;
  $('model-download').disabled = true;
  feedback(()=>t('Preparing the ONNX file…'));
  try {
    const blob = await engine.download(entry);
    if (entry!==current) return;
    const link = tag('a');
    link.download = entry.id.split('/').pop().replace(/\.aim$/,'.onnx');
    link.href = URL.createObjectURL(blob);
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),30000);
    feedback(()=>t('The file has been sent to your browser. Check your downloads.'));
  } catch (error) {
    if (entry===current) feedback(()=>t('Could not download the model. {0}',reason(error)));
  } finally {
    if (entry===current) $('model-download').disabled = false;
  }
};

function shape(port) {
  const shape = port.shape.slice();
  if (port.flex && typeof shape[0]==='number') shape[0] = 'N';
  return port.type+'['+shape.join(' × ')+']';
}

function format(values, columns) {
  const width = Math.min(24, Math.max(1,columns || 16));
  const result = [];
  for (let i=0;i<values.length;i+=width) result.push(values.slice(i,i+width).join(' '));
  return result.join('\n');
}

function numbers(value) {
  if (!value.trim()) return [];
  return value.trim().split(/[\s,;]+/).map((token,i)=>{
    if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(token) || !Number.isFinite(Number(token))) {
      throw fail('Position {0} is not a number. Separate numbers with a space or a comma.',i+1);
    }
    return Number(token);
  });
}

function utf8(values) {
  if (values.some(n=>!Number.isInteger(n) || n<0 || n>255)) throw fail('A byte must be from 0 to 255.');
  try {
    const text = decoder.decode(Uint8Array.from(values));
    if (text.includes('\r')) throw Error();
    return text;
  } catch { throw fail('These bytes cannot be shown in a UTF-8 text field without changing them.'); }
}

function preview(field,values,write) {
  field.replaceChildren();
  field.hidden = true;
  if (!values.length || values.some(n=>!Number.isInteger(n) || n<0 || n>255)) return;
  if (current.group==='Kolory' && values.length>=3) {
    const picker = tag('input');
    picker.type = 'color';
    picker.disabled = !!operation;
    show(picker,()=>t('Change the first RGB colour'),'aria-label');
    picker.value = '#'+values.slice(0,3).map(n=>n.toString(16).padStart(2,'0')).join('');
    picker.onchange = ()=>{
      const rgb = picker.value.slice(1).match(/../g).map(component=>parseInt(component,16));
      write([...rgb,...values.slice(3)]);
    };
    field.append(picker,show(tag('span'),()=>t('Change the first RGB colour')));
  } else if (current.group==='Cyfry i znaki' && values.length>=64) {
    const stride = current.id==='digits/adaptive.aim' ? 65 : 64;
    const maximum = current.id.startsWith('symbols/') ? 255 : 16;
    const count = Math.min(6,Math.floor(values.length/stride));
    for (let i=0;i<count;i++) {
      const canvas = tag('canvas');
      canvas.width = canvas.height = 8;
      show(canvas,()=>t('Field {0} from the input data',i+1),'aria-label');
      const ctx = canvas.getContext('2d');
      for (let j=0;j<64;j++) {
        const v = Math.min(255,Math.round(values[i*stride+j]*255/maximum));
        ctx.fillStyle = 'rgb('+[v,v,v].join(',')+')';
        ctx.fillRect(j%8,Math.floor(j/8),1,1);
      }
      field.append(canvas);
    }
  }
  field.hidden = !field.childElementCount;
}

function editor(port,index) {
  const owner = current;
  const root = tag('div',undefined,'field');
  const head = tag('div',undefined,'field-head');
  const label = show(tag('label'),()=>port.name==='shared' ? t('Shared data · shared') : port.name);
  const field = tag('textarea');
  label.htmlFor = field.id = 'input-'+index;
  field.spellcheck = false;
  field.autocomplete = 'off';
  field.autocapitalize = 'off';
  head.append(label,tag('span',shape(port),'shape'));
  root.append(head);
  const hint = show(tag('p',undefined,'hint'),()=>port.name==='shared' ? word(port.hint) :
    describe(owner,'hint') || port.hint || t(port.utf8 ? 'Enter some text.' : 'Separate numbers with spaces or commas.'));
  hint.id = 'hint-'+index;
  field.setAttribute('aria-describedby',hint.id);
  const extra = tag('div',undefined,'extra');
  const info = tag('span');
  extra.append(info);
  const toggle = tag('button',undefined,'encoding');
  toggle.type = 'button';
  toggle.id = 'encoding-'+index;
  if (port.utf8) extra.append(toggle);
  const graphic = tag('div',undefined,'input-preview');
  graphic.hidden = true;
  root.append(hint,field,extra,graphic);
  const columns = current.group==='Cyfry i znaki' ? 8 :
    (port.shape.length>1 ? port.shape.at(-1) : 16);
  let textMode = !!port.utf8, record;
  function read() {
    if (record?.active()) return record.read();
    return textMode ? Array.from(encoder.encode(field.value)) : numbers(field.value);
  }
  function update() {
    field.removeAttribute('aria-invalid');
    try {
      const values = read();
      info.textContent = textMode ? 'UTF-8 · '+values.length+' B' : port.flex ? t('Number of values · {0}',values.length) :
        t('Values · {0} / {1}',values.length,port.values.length);
      if (index===0) preview(graphic,values,next=>{ write(next); invalidate(); });
    } catch (error) {
      graphic.hidden = true;
      info.textContent = reason(error);
      field.setAttribute('aria-invalid','true');
    }
  }
  function write(values) {
    field.value = textMode ? utf8(values) : format(values,columns);
    if (record?.active()) record.render(values);
    field.classList.toggle('text',textMode);
    field.rows = textMode ? 3 : Math.max(1,Math.min(7,field.value.split('\n').length));
    show(toggle,()=>t(textMode ? 'Edit bytes' : 'Edit UTF-8 text'));
    update();
  }
  toggle.onclick = ()=>{
    const previous = textMode;
    try {
      const values = read();
      textMode = !textMode;
      write(values);
      feedback();
      field.focus();
    } catch (error) {
      textMode = previous;
      feedback(()=>reason(error));
    }
  };
  field.oninput = ()=>{ record?.warn(); invalidate(); update(); };
  try { write(port.values); }
  catch { textMode=false; write(port.values); }
  const width = port.shape[1];
  const fields = port.type==='uint8' && port.shape.length===2 && fieldsOf(current.source,width);
  if (fields) {
    const host = tag('div');
    hint.after(host);
    record = recordEditor({
      fields, index, width, host, readBytes:()=>numbers(field.value),
      show:(element,make)=>show(element,()=>word(make())),
      modeChanged:raw=>{
        field.hidden = head.hidden = !raw;
        if (raw) field.rows = Math.max(1,Math.min(7,field.value.split('\n').length));
      },
      changed:next=>{
        if (!next) invalidate();
        try { field.value = format(next || record.read(),width); }
        catch { field.value = ''; }
        update();
      },
    });
  }
  $('inputs').append(root);
  return {port,field,read,update};
}

function resetInputs() {
  cancel();
  $('inputs').replaceChildren();
  editors = current.inputs.map(editor);
  if (!editors.length) $('inputs').append(show(tag('p'),()=>t('This program works without input data.')));
  feedback();
  invalidate(false);
}

function status(state,key,...values) {
  $('status').dataset.state = state;
  show($('status'),()=>t(key,...values.map(value=>typeof value==='function' ? value() : value)));
}

function clearResult() {
  for (const id of ['error','meaning','guidance','copy-result','result','picture','save-image','raw']) $(id).hidden = true;
  $('result').textContent = $('error').textContent = '';
  $('ports').replaceChildren();
  $('raw').open = false;
  $('save-image').removeAttribute('href');
}

function invalidate(changed=true) {
  clearResult();
  status('idle',changed?'Data changed':'Ready to run');
  $('guidance').hidden = false;
  show($('guidance'),()=>t(changed ? 'Run the program again to check the new data.' :
    'Click “Run” or press Ctrl + Enter to see the result.'));
}

function lock(value) {
  $('run').disabled = $('reset').disabled = value;
  $('cancel').hidden = !value;
  $('form').setAttribute('aria-busy',String(value));
  for (const field of $('inputs').querySelectorAll('textarea,input,button,select')) field.disabled = value;
}

function cancel() {
  if (!operation) return;
  const previous = operation;
  operation = null;
  previous.abort();
  lock(false);
  invalidate();
  status('idle','Cancelled');
}

function showOutput({outputs,ms,text,image},inputs) {
  const entry = current, spoken = text;
  const meaning = explain(entry,outputs,{inputs,text});
  // Przerwany program zwraca pusty obraz.
  if (outputs.some(p=>p.name==='status' && p.values.some(Boolean))) image = null;
  show($('meaning'),()=>explain(entry,outputs,{inputs,text:spoken,lang}));
  $('meaning').hidden = !meaning;
  if (image) {
    const canvas = $('picture');
    canvas.width = image.width;
    canvas.height = image.height;
    show(canvas,()=>t('{0} · result, {1} × {2} pixels',describe(entry,'title'),image.width,image.height),'aria-label');
    canvas.getContext('2d').putImageData(new ImageData(image.rgba,image.width,image.height),0,0);
    canvas.hidden = false;
    $('save-image').href = canvas.toDataURL();
    $('save-image').download = current.id.split('/').pop().replace(/\.aim$/,'.png');
    $('save-image').hidden = false;
  }
  const main = outputs.find(t=>t.name==='output') || outputs[0];
  const textual = ['frames','sequential','generate','recognize','pipeline'].includes(current.kind) ||
    ['decisions/order.aim','roadmap10/zmiana/zmiana.aim'].includes(current.id);
  if (!textual && !text && !image && !meaning && main?.values.length) {
    text = format(main.values.slice(0,512),main.shape.length>1 ? main.shape.at(-1) : 16);
    if (main.values.length>512) text+='\n…';
  }
  if (text) {
    $('result').textContent = text;
    $('result').hidden = false;
  } else if (!image && !meaning) {
    show($('guidance'),()=>t('The program returned no text for this data.'));
    $('guidance').hidden = false;
  }
  $('copy-result').hidden = !text && !meaning;
  for (const port of outputs) {
    const name = tag('h3',port.name+' ');
    name.append(tag('span',shape(port),'shape'));
    const raw = tag('pre',format(port.values,port.shape.length>1 ? port.shape.at(-1) : 16) || '[]');
    raw.tabIndex = 0;
    $('ports').append(name,raw);
  }
  $('raw').hidden = outputs.length===0;
  status('done','Done · {0} ms',()=>ms.toLocaleString(lang,{maximumFractionDigits:2}));
}

$('reset').onclick = resetInputs;
$('form').noValidate = true;
$('cancel').onclick = cancel;
$('form').onsubmit = async event=>{
  event.preventDefault();
  if (operation || !current) return;
  feedback();
  clearResult();
  const controller = new AbortController();
  operation = controller;
  try {
    const data = Object.fromEntries(editors.map(({port,field,read})=>{
      try { return [port.name,read()]; }
      catch (error) { field.focus(); throw error; }
    }));
    lock(true);
    status('running','Running the model…');
    const result = await engine.run(current,data,{signal:controller.signal});
    if (controller===operation) showOutput(result,data);
  } catch (error) {
    if (controller===operation) {
      clearResult();
      status('error','Interrupted');
      show($('error'),()=>error.message ? reason(error) : t('Could not run the program.'));
      $('error').hidden = false;
    }
  } finally {
    if (controller===operation) {
      operation = null;
      lock(false);
    }
  }
};

try {
  engine = await import('./catalog-engine.mjs');
  // Bez opisów w danym języku katalog działa dalej z polskimi. Język mógł się zmienić podczas pobierania.
  const [entries] = await Promise.all([engine.catalog(),load(lang).catch(console.error)]);
  if (!words[lang]) await load(lang).catch(console.error);
  initialize(entries);
} catch (error) {
  const refresh = show(tag('button',undefined,'outline'),()=>t('Try again'));
  refresh.onclick = ()=>location.reload();
  $('loading').replaceChildren(show(tag('span'),()=>t('Could not open the catalogue. Check your connection and reload the page.')),' ',refresh);
  console.error(error);
}
