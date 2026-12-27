import { palette } from './project.mjs';
import { fieldsOf, recordEditor } from './record-fields.mjs';

const hints = {
  'hello.aim':'Pozostaw puste pole. Program sam zwraca napis.',
  'count.aim':'Zmień liczbę wielkich liter A.',
  'greet.aim':'Wpisz imię lub nazwę grupy.',
  'parity.aim':'Wpisz ciąg zer i jedynek.',
  'spaces.aim':'Dodaj kilka spacji między słowami.',
  'decisions/crate.aim':'Najpierw kg i litry, potem minimum punktów w dwóch bajtach. Dalej po osiem mas, objętości i ocen.',
  'decisions/short.aim':'Dwie maski zestawów, limity kg i litrów, dwa bajty minimum punktów i po osiem mas, objętości i ocen.',
  'decisions/order.aim':'Sześć znaków numeru jako kody ASCII i czas w minutach zapisany w dwóch bajtach, młodszy pierwszy.',
  'lab4/north.aim':'Położenie X i Y piksela, faza zorzy i ziarno krajobrazu.',
  'lab5/mosaic.aim':'Pierwsze trzy liczby to RGB, dalej X, Y, poziom przejść (0–2) i 24 flagi dostępności kolorów.',
  'lab6/notes.aim':'Podaj 16 flag 0 lub 1. Jedynka na pozycji 1 oznacza pytanie. Flaga 11 albo 12 sygnalizuje termin.',
  'lab7/marks.aim':'Dziewięć grup po 27 flag, jedna jedynka na grupę. Pozycje odpowiadają literom a–z i granicy słowa.',
  'lab8/pairs.aim':'Dwie siatki po 64 różnice z zakresu 0–63. Ustaw jedną różnicę na 64, by sprawdzić odrzucenie danych.',
  'lab9/gap.aim':'Pierwsze cztery pary bajtów oznaczają czas pauzy, próg i pozostawiony czas w ms oraz częstotliwość w Hz. Dalej pozycja i maska.',
  'pipeline/letter.aim':'Podaj 1 dla A, 2 dla ł albo 0 dla pustego wyniku.',
  'pipeline/variable.aim':'Podaj 1 dla A, 2 dla ł albo 0 dla pustego wyniku.',
  'pipeline/copy.aim':'Dwa bajty długości, młodszy pierwszy, a za nimi dwa bajty wiadomości.',
  'pipeline/scale.aim':'Cztery pary bajtów, młodszy pierwszy. Podaj obciążenie A, obciążenie B, czas zakończenia i termin.',
  'pipeline/read.aim':'Sześć cyfr po 64 piksele, następnie minuty w dwóch bajtach i ziarno.',
  'recognition/number.aim':'Sześć siatek 8 × 8. Każdy piksel ma wartość od 0 do 16.',
  'recognition/review.aim':'Sześć siatek 8 × 8. Każdy piksel ma wartość od 0 do 16.',
};
const aliases = {
  'raster/north_raster.aim':'Północ zorza', 'generation/notice.aim':'Drukarnia',
  'decisions/crate.aim':'Skrzynia', 'lab5/mosaic.aim':'Mozaika',
  'lab9/gap.aim':'Pauza', 'lab8/pairs.aim':'Dublety', 'roadmap10/pytanie.aim':'Czat',
  'lab7/marks.aim':'Ogonek',
};
// The list, badges and links use the same catalog as the worker.
const $ = id => document.getElementById(id);
const symbols = new Map([
  ['Podstawy','code'], ['Tekst','text'], ['Kolory','color'], ['Cyfry i znaki','grid'],
  ['Czujniki','signal'], ['Obraz i ruch','image'], ['Planowanie','plan'],
  ['Decyzje','choice'], ['Procesy','flow'],
]);
const kinds = {
  record:'Rekord', frame:'Ramka', frames:'Ramki', batch:'Partia danych',
  sequential:'Sekwencja', program:'Program', text:'Tekst', decide:'Decyzja',
  generate:'Generowanie', recognize:'Rozpoznawanie', plan:'Planowanie',
  raster:'Obraz', pipeline:'Potok', stream:'Strumień', classifier:'Klasyfikator',
};
const featured = ['hello.aim','raster/north_raster.aim','decisions/crate.aim','greet.aim',
                  'generation/notice.aim','lab5/mosaic.aim'];
const collator = new Intl.Collator('pl',{numeric:true});
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
let engine, programs = [], visible = [], current, operation;
let sourceURL, lastScroll = 0, lastLink, editors = [];
const cards = new Map();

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
  node.replaceChildren(icon(symbol), entry.group);
}

function card(entry) {
  const link = tag('a',undefined,'card');
  link.dataset.path = entry.id;
  link.href = '#'+entry.id;
  const meta = tag('span',undefined,'meta');
  setGroup(meta,entry);
  link.append(meta,icon('jump','go'),tag('h2',entry.title),tag('p',entry.description),tag('code',entry.id));
  const terms = [entry.title, entry.description, entry.group, entry.id, entry.kind, kinds[entry.kind], aliases[entry.id]];
  cards.set(entry.id,{link,search:normalized(terms.join(' '))});
  return link;
}

function filter() {
  const words = normalized($('search').value.trim()).split(/\s+/);
  const group = $('group').value, kind = $('kind').value;
  visible = programs.filter(entry => {
    const {link, search} = cards.get(entry.id);
    link.hidden = !!((group && entry.group !== group) || (kind && entry.kind !== kind)
                  || !words.every(word=>search.includes(word)));
    return !link.hidden;
  });
  const active = !!(group || kind || words[0]);
  $('count').textContent = active ? 'Wyniki · '+visible.length+' z '+programs.length :
    'Wszystkie programy · '+programs.length;
  $('clear').hidden = !active;
  $('no-results').hidden = visible.length!==0;
}

function resetList() {
  for (const id of ['search','kind','group']) $(id).value = '';
  filter();
  $('search').focus();
}

function initialize(entries) {
  const rank = entry => featured.includes(entry.id) ? featured.indexOf(entry.id) : featured.length;
  programs = entries.slice().sort((a,b)=>rank(a)-rank(b) || collator.compare(a.title,b.title));
  for (const id of ['group','kind']) {
    const choices = [...new Set(entries.map(entry=>entry[id]))].filter(Boolean);
    const title = key => id==='kind' ? (kinds[key] || key) : key;
    choices.sort((a,b)=>collator.compare(title(a),title(b)));
    for (const value of choices) $(id).add(new Option(title(value),value));
    $(id).onchange = filter;
  }
  $('catalog').append(...programs.map(card));
  $('search').oninput = filter;
  $('clear').onclick = $('all').onclick = resetList;
  filter();
  $('loading').hidden = true;
  history.scrollRestoration = 'manual';
  window.addEventListener('hashchange',route);
  route();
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
  $('missing').hidden = !!entry || !id;
  if (!entry) {
    document.title = 'Katalog programów · AIM';
    if (lastLink && !id) {
      cards.get(lastLink)?.link.focus({preventScroll:true});
      scrollTo(0,lastScroll);
    } else scrollTo(0,0);
    return;
  }
  const cohort = visible.includes(entry) ? visible : programs;
  const index = cohort.indexOf(entry);
  $('position').textContent = (index+1)+' / '+cohort.length;
  document.querySelector('.paging').hidden = cohort.length < 2;
  for (const [control,delta] of [['previous',-1],['next',1]]) {
    const other = cohort[(index+delta+cohort.length)%cohort.length];
    $(control).href = '#'+other.id;
    $(control).title = other.title;
  }
  document.title = entry.title+' · Katalog AIM';
  setGroup($('meta'),entry);
  if (entry.kind) $('meta').append(tag('small',kinds[entry.kind] || entry.kind));
  $('title').textContent = entry.title;
  $('description').textContent = entry.description;
  $('note').textContent = entry.note || '';
  $('note').hidden = !entry.note;
  $('edit').href='./playground.html#'+entry.id;
  $('open-app').hidden = !entry.app;
  if (entry.app) $('open-app').href = entry.app;
  feedback('');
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

function feedback(text) {
  $('action-feedback').textContent = text;
  $('action-feedback').hidden = !text;
}

async function copy(text,node,message) {
  const owner = current;
  try {
    await navigator.clipboard.writeText(text);
    if (owner===current) feedback(message);
  } catch {
    if (owner!==current) return;
    if (node) {
      const selection = getSelection(), range = document.createRange();
      range.selectNodeContents(node);
      selection.removeAllRanges();
      selection.addRange(range);
      feedback('Zaznaczono tekst. Użyj polecenia Kopiuj.');
    } else feedback('Skopiuj odnośnik z paska adresu przeglądarki.');
  }
}
$('copy').onclick = ()=>copy(current.source,$('source'),'Skopiowano kod.');
$('copy-result').onclick = ()=>copy($('result').textContent,$('result'),'Skopiowano wynik.');
$('permalink').onclick = ()=>copy(location.href,null,'Skopiowano link do programu. Dane wejściowe pozostają w tej karcie.');

function fileSize(bytes) {
  const unit = bytes >= 1048576 ? 1048576 : bytes >= 1024 ? 1024 : 1;
  return (bytes/unit).toLocaleString('pl',{maximumFractionDigits:1})+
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
  $('size').textContent = fileSize(entry.size);
}

$('model-download').onclick = async()=>{
  const entry = current;
  $('model-download').disabled = true;
  feedback('Przygotowuję plik ONNX…');
  try {
    const blob = await engine.download(entry);
    if (entry!==current) return;
    const link = tag('a');
    link.download = entry.id.split('/').pop().replace(/\.aim$/,'.onnx');
    link.href = URL.createObjectURL(blob);
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),30000);
    feedback('Przekazano plik do pobrania. Sprawdź zapis w przeglądarce.');
  } catch (error) {
    if (entry===current) feedback('Nie udało się pobrać modelu. '+error.message);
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
      throw Error('Nie rozpoznaję liczby na pozycji '+(i+1)+'. Oddziel liczby spacją lub przecinkiem.');
    }
    return Number(token);
  });
}

function utf8(values) {
  if (values.some(n=>!Number.isInteger(n) || n<0 || n>255)) throw Error('Bajt musi mieć wartość od 0 do 255.');
  try {
    const text = decoder.decode(Uint8Array.from(values));
    if (text.includes('\r')) throw Error();
    return text;
  } catch { throw Error('Tych bajtów nie można bez zmian wyświetlić w polu tekstowym UTF-8.'); }
}

function preview(field,values,write) {
  field.replaceChildren();
  field.hidden = true;
  if (!values.length || values.some(n=>!Number.isInteger(n) || n<0 || n>255)) return;
  if (current.group==='Kolory' && values.length>=3) {
    const picker = tag('input');
    picker.type = 'color';
    picker.setAttribute('aria-label','Zmień pierwszy kolor RGB');
    picker.value = '#'+values.slice(0,3).map(n=>n.toString(16).padStart(2,'0')).join('');
    picker.onchange = ()=>{
      const rgb = picker.value.slice(1).match(/../g).map(component=>parseInt(component,16));
      write([...rgb,...values.slice(3)]);
    };
    field.append(picker,tag('span','Zmień pierwszy kolor RGB'));
  } else if (current.group==='Cyfry i znaki' && values.length>=64) {
    const stride = current.id==='digits/adaptive.aim' ? 65 : 64;
    const maximum = current.id.startsWith('symbols/') ? 255 : 16;
    const count = Math.min(6,Math.floor(values.length/stride));
    for (let i=0;i<count;i++) {
      const canvas = tag('canvas');
      canvas.width = canvas.height = 8;
      canvas.setAttribute('aria-label','Pole '+(i+1)+' z danych wejściowych');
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
  const root = tag('div',undefined,'field');
  const head = tag('div',undefined,'field-head');
  const label = tag('label',port.name==='shared' ? 'Wspólne dane · shared' : port.name);
  const field = tag('textarea');
  label.htmlFor = field.id = 'input-'+index;
  field.spellcheck = false;
  field.autocomplete = 'off';
  field.autocapitalize = 'off';
  head.append(label,tag('span',shape(port),'shape'));
  root.append(head);
  const hint = tag('p',port.hint || hints[current.id] || (port.utf8 ? 'Wpisz tekst.' : 'Oddziel liczby spacjami lub przecinkami.'),'hint');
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
      info.textContent = textMode ? 'UTF-8 · '+values.length+' B' :
        (port.flex ? 'Liczba wartości · '+values.length : 'Wartości · '+values.length+' / '+port.values.length);
      if (index===0) preview(graphic,values,next=>{ write(next); invalidate(); });
    } catch (error) {
      graphic.hidden = true;
      info.textContent = error.message;
      field.setAttribute('aria-invalid','true');
    }
  }
  function write(values) {
    field.value = textMode ? utf8(values) : format(values,columns);
    if (record?.active()) record.render(values);
    field.classList.toggle('text',textMode);
    field.rows = textMode ? 3 : Math.max(1,Math.min(7,field.value.split('\n').length));
    toggle.textContent = textMode ? 'Edytuj bajty' : 'Edytuj tekst UTF-8';
    update();
  }
  toggle.onclick = ()=>{
    const previous = textMode;
    try {
      const values = read();
      textMode = !textMode;
      write(values);
      feedback('');
      field.focus();
    } catch (error) {
      textMode = previous;
      feedback(error.message);
    }
  };
  field.oninput = ()=>{ record?.warn(); invalidate(); update(); };
  try { write(port.values); }
  catch { textMode=false; write(port.values); }
  const width = port.shape[1];
  const fields = port.type==='uint8' && port.shape.length===2 && fieldsOf(current.source,width);
  if (fields) {
    const host = tag('div');
    hint.before(host);
    record = recordEditor({
      fields, index, width, host, readBytes:()=>numbers(field.value),
      modeChanged:raw=>{
        field.hidden = hint.hidden = head.hidden = !raw;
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
  return {port,field,read};
}

function resetInputs() {
  cancel();
  $('inputs').replaceChildren();
  editors = current.inputs.map(editor);
  if (!editors.length) $('inputs').append(tag('p','Ten program działa bez danych wejściowych.'));
  feedback('');
  invalidate(false);
}

function status(state,text) {
  $('status').dataset.state = state;
  $('status').textContent = text;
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
  status('idle',changed?'Dane zmienione':'Gotowe do uruchomienia');
  $('guidance').hidden = false;
  $('guidance').textContent = changed ? 'Uruchom program ponownie, aby sprawdzić nowe dane.' :
    'Kliknij „Uruchom” albo użyj Ctrl + Enter, aby zobaczyć wynik.';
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
  status('idle','Anulowano');
}

// Friendly explanations are computed only from model ports. The exact values
// remain available below each answer, including nonzero row statuses.
function explain(outputs) {
  const values = Object.fromEntries(outputs.map(p=>[p.name,p.values]));
  const codes = values.status || [0], id = current.id;
  const rows = fn => codes.map((code,i)=>(codes.length>1 ? (i+1)+'. ' : '')+
    (code ? 'Status '+code+' · sprawdź dane tego wiersza.' : fn(i))).join('\n');
  const o = values.output || [];
  const marked = ['Bez zmiany','Dodaj znak diakrytyczny','Wybierz ź'];
  if (current.kind==='recognize') {
    const labels = ['Odczyt zgodny z regułą. Zweryfikuj numer.', 'Proponowana poprawka',
      'Brak pasującego numeru.', 'Za niska ocena.', 'Nieprawidłowe dane.', 'Niejednoznaczny wynik.', 'Błąd obliczeń.'];
    return codes.map((code,i)=>{
      const number = port=>String.fromCharCode(...values[port].slice(i*6,i*6+6));
      const change = code===1 ? ' · '+number('original')+' → '+number('suggestion')+'. Wymaga potwierdzenia.' : '';
      return (codes.length>1 ? (i+1)+'. ' : '')+(labels[code] || 'Status '+code)+change;
    }).join('\n');
  }
  if (id==='offers/porownaj.aim') return rows(i=>o[3*i]===2 ?
    (values.ties[2*i] && values.ties[2*i+1] ? 'Remis' : o[3*i+1]===0 ? 'Obecna oferta' : 'Nowa oferta')+
      ' · '+(o[3*i+2]/100).toLocaleString('pl',{minimumFractionDigits:2})+' zł' : 'Brak rozstrzygnięcia');
  if (id==='use11/skrot.aim') return rows(i=>['Potrzebuję wyjaśnienia','250 g','500 g','1 kg','500 ml','1 l','6 szt.','10 szt.','300 g'][o[i]] || 'Klasa opakowania '+o[i]);
  if (current.kind==='decide' && o.length===3*codes.length) {
    return rows(i=>{
      const [verdict,mask,points] = o.slice(3*i,3*i+3);
      if (verdict===0) return 'Brak rozstrzygnięcia dla podanych propozycji.';
      if (verdict===3) return 'Żaden zestaw nie spełnia ograniczeń.';
      const taken = Array.from({length:8},(_,k)=>mask & (1<<k) ? k+1 : 0).filter(Boolean);
      return (verdict===2 ? 'Optymalny zestaw' : 'Dopuszczalny zestaw')+' · '+points+' pkt\n'+
        'Pozycje od 1 · '+(taken.join(', ') || 'pusta skrzynia')+' · maska '+mask;
    });
  }
  if (current.kind==='plan' && o.length===5) {
    return rows(()=>{
      if (o[0]===0) return 'Brak potwierdzenia optymalności. Wypróbuj plan dokładny.';
      if (o[0]===2) return 'Nie można dotrzymać terminu.';
      return 'Plan optymalny · koniec za '+o[4]+' min\nDrukarka A · '+o[2]+' min     B · '+o[3]+' min';
    });
  }
  if (current.kind==='text' && values.decision) {
    return rows(i=>['Zachowaj oryginał','Zaproponuj zmianę','Przekaż do sprawdzenia'][values.decision[i]]+
      ' · indeks najlepszego wariantu '+values.best[i]);
  }
  if (id==='lab6/notes.aim') return rows(i=>o[2*i]===255 ? 'Nieprawidłowe cechy zdania.' :
    ['Informacja','Zadanie','Decyzja','Pytanie'][o[2*i]]+(o[2*i+1] ? ' · termin' : ' · bez terminu'));
  if (id==='lab7/marks.aim' || id==='batch/marks.aim') return rows(i=>marked[o[i]] || 'Nieznana klasa.');
  if (id==='lab5/mosaic.aim' || id==='batch/palette.aim') return rows(i=>{
    const swatch = palette[o[i]];
    return swatch ? swatch.symbol+' · '+swatch.name+' · '+swatch.color : 'Sprawdź tryb i dostępne kolory.';
  });
  if (id==='lab8/pairs.aim') return rows(i=>['Pomiń parę','Podobna para','Zgodne miniatury 8 × 8'][o[i]] || 'Niepoprawna para.');
  if (id==='roadmap10/pytanie.aim') return rows(i=>['Dopytaj o szczegóły','Wyjazd','Powrót','Nocleg','Miejsce zbiórki'][o[i]]);
  if (id==='lab9/gap.aim') return rows(i=>{
    const position = o[7*i];
    if (position===255) return 'Sprawdź ustawienia pauzy.';
    if (!position) return 'Pozostaw pauzę bez zmian.';
    const count = j=>o[j]+256*o[j+1]+65536*o[j+2];
    return 'Zachowaj ramki PCM · lewy brzeg '+count(7*i+1)+' · prawy brzeg '+count(7*i+4);
  });
  if (id==='raster/load_chart.aim') return 'Górny pasek pokazuje drukarkę A, dolny drukarkę B. Żółta linia wyznacza termin.';
  if (values.report?.length===5 && !codes[0] && values.report[0]===1) {
    return 'Drukarka A · '+values.report[2]+' min     B · '+values.report[3]+' min';
  }
  if (codes.some(Boolean)) return codes.flatMap((code,i)=>code ? ['Wiersz '+(i+1)+' · status '+code+' · sprawdź dane.'] : []).join('\n');
  return '';
}

function showOutput({outputs,ms,text,image}) {
  const meaning = explain(outputs);
  $('meaning').textContent = meaning;
  $('meaning').hidden = !meaning;
  if (image) {
    const canvas = $('picture');
    canvas.width = image.width;
    canvas.height = image.height;
    canvas.setAttribute('aria-label',current.title+' · wynik '+image.width+' × '+image.height+' pikseli');
    canvas.getContext('2d').putImageData(new ImageData(image.rgba,image.width,image.height),0,0);
    canvas.hidden = false;
    $('save-image').href = canvas.toDataURL();
    $('save-image').download = current.id.split('/').pop().replace(/\.aim$/,'.png');
    $('save-image').hidden = false;
  }
  const main = outputs.find(t=>t.name==='output') || outputs[0];
  const textual = ['frames','sequential','generate','recognize','pipeline'].includes(current.kind) ||
    ['decisions/order.aim','pipeline/copy.aim','pipeline/letter.aim','roadmap10/zmiana/zmiana.aim'].includes(current.id);
  if (!textual && !text && !image && main?.values.length) {
    text = format(main.values.slice(0,512),main.shape.length>1 ? main.shape.at(-1) : 16);
    if (main.values.length>512) text+='\n…';
  }
  if (text) {
    $('result').textContent = text;
    $('result').hidden = $('copy-result').hidden = false;
  } else if (!image && !meaning) {
    $('guidance').textContent = 'Program nie zwrócił tekstu dla tych danych.';
    $('guidance').hidden = false;
  }
  for (const port of outputs) {
    const name = tag('h3',port.name+' ');
    name.append(tag('span',shape(port),'shape'));
    const raw = tag('pre',format(port.values,port.shape.length>1 ? port.shape.at(-1) : 16) || '[]');
    raw.tabIndex = 0;
    $('ports').append(name,raw);
  }
  $('raw').hidden = outputs.length===0;
  status('done','Gotowe · '+ms.toLocaleString('pl',{maximumFractionDigits:2})+' ms');
}

$('reset').onclick = resetInputs;
$('form').noValidate = true;
$('cancel').onclick = cancel;
$('form').onsubmit = async event=>{
  event.preventDefault();
  if (operation || !current) return;
  feedback('');
  clearResult();
  const controller = new AbortController();
  operation = controller;
  try {
    const data = Object.fromEntries(editors.map(({port,field,read})=>{
      try { return [port.name,read()]; }
      catch (error) { field.focus(); throw error; }
    }));
    lock(true);
    status('running','Uruchamiam model…');
    const result = await engine.run(current,data,{signal:controller.signal});
    if (controller===operation) showOutput(result);
  } catch (error) {
    if (controller===operation) {
      clearResult();
      status('error','Przerwano');
      $('error').textContent = error.message || 'Nie udało się wykonać programu.';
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
  initialize(await engine.catalog());
} catch (error) {
  $('loading').textContent = 'Nie udało się otworzyć katalogu. Sprawdź połączenie i odśwież stronę.';
  const refresh = tag('button','Spróbuj ponownie','outline');
  refresh.onclick = ()=>location.reload();
  $('loading').append(' ',refresh);
  console.error(error);
}
