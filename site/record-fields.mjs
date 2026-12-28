// Nazwane pola według prototypu Claude’a (claude-aim). Ten adapter dotyczy
// opublikowanych przykładów. Przy nierozpoznanym zapisie pozostawia edycję bajtów.
const SIZE = new Map([['u8',1],['u16le',2],['i16le',2],['u24le',3],['u32le',4]]);
const LABELS = {
  kg:'Limit masy (kg)', litres:'Pojemność (l)', minimum:'Minimum punktów', proposals:'Maski dwóch zestawów',
  mass:'Masy przedmiotów (kg)', size:'Objętości (l)', points:'Punkty za przedmioty',
  number:'Numer zlecenia · kody ASCII', minutes:'Czas (min)',
  rgb:'Kolor RGB', xy:'Położenie X i Y', mode:'Tryb przejść', available:'Dostępne kolory',
  flags:'Cechy zdania', context:'Kontekst litery', delta:'Różnice między obrazami',
  duration_ms:'Długość pauzy (ms)', minimum_ms:'Próg (ms)', keep_ms:'Zachowaj (ms)',
  hz:'Częstotliwość (Hz)', part:'Położenie pauzy', enabled:'Maska pozycji',
  used:'Liczba użytych bajtów', data:'Bajty tekstu', n:'Kod wyboru litery',
  a:'Drukarka A (min)', b:'Drukarka B (min)', deadline:'Termin (min)', finish:'Koniec pracy (min)',
  topic:'Ustalony temat', unknown:'Obce słowo', words:'Słownik pytania',
  start:'Początek zmiany (min)', pause_start:'Początek przerwy (min)', end_clock:'Koniec przerwy (min)',
  end_day:'Dzień końca przerwy', taken:'Czy była przerwa?',
};
const choices = {
  taken:['Nie','Tak','Nie wiadomo'], end_day:['Ten sam dzień','Następny dzień','Nie wiadomo'],
  topic:['Nie','Tak'], unknown:['Nie','Tak'], mode:['Bez przejść','Łagodne','Mocne'],
};

export function fieldsOf(source,width) {
  const code = source.replace(/"(?:\\.|[^"\\])*"|#[^\n]*/g,' ');
  const declarations = [...code.matchAll(/\b(?:decide|frame)\s+\w+\s*:\s*(\w+)/g)];
  if (declarations.length!==1) return null;
  const records = [...code.matchAll(/\brecord\s+(\w+)\s*\{([^{}]*)\}/g)]
    .filter(match=>match[1]===declarations[0][1]);
  if (records.length!==1) return null;
  const body = records[0][2], fields = [];
  const pattern = /(\w+)\s*:\s*(?:\[\s*(\w+)\s*;\s*(\d+)\s*\]|(\w+))/g;
  if (body.replace(pattern,'').replace(/[\s,;]/g,'')) return null;
  let offset = 0;
  for (const [,name,item,n,single] of body.matchAll(pattern)) {
    const type = item || single, bytes = SIZE.get(type), count = n ? Number(n) : 1;
    if (!/^[a-zA-Z_]\w*$/.test(name) || !bytes || !Number.isSafeInteger(count) || count<1 || fields.some(f=>f.name===name)) return null;
    const label = name==='finish' && records[0][1]==='Shift' ? 'Koniec zmiany (min)' : LABELS[name] || name;
    fields.push({name,type,bytes,count,offset,max:type==='i16le'?32767:256**bytes-1,label});
    offset += count*bytes;
  }
  return offset===width && offset>0 ? fields : null;
}

export function encode(fields,values) {
  const row = [];
  for (const {name,label,count,bytes,max,type} of fields) {
    const min=type==='i16le'?-32768:0;
    const list = [values[name]].flat();
    if (list.length!==count) throw Error(label+' · podaj dokładnie '+count+' wartości.');
    for (let value of list) {
      if (!Number.isInteger(value) || value<min || value>max)
        throw Error(label+' · podaj liczbę całkowitą od '+min+' do '+max+'.');
      if(value<0)value+=65536;
      for (let i=0;i<bytes;i++) {
        row.push(value%256);
        value = Math.floor(value/256);
      }
    }
  }
  return row;
}

export function decode(fields,row) {
  if (row.length!==fields.reduce((n,f)=>n+f.bytes*f.count,0) ||
      row.some(n=>!Number.isInteger(n) || n<0 || n>255)) throw Error('Niepoprawne bajty rekordu.');
  return Object.fromEntries(fields.map(({name,count,offset,bytes,type})=>{
    const values = Array.from({length:count},(_,i)=>
      row.slice(offset+i*bytes,offset+(i+1)*bytes).reduceRight((n,b)=>256*n+b,0));
    if(type==='i16le')for(let i=0;i<values.length;i++)if(values[i]>=32768)values[i]-=65536;
    return [name,count===1 ? values[0] : values];
  }));
}

function node(tag,text,cls) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (cls) element.className = cls;
  return element;
}

function clock(value) {
  if (!Number.isInteger(value) || value<0 || value>=2880) return '';
  const pad = n=>String(n).padStart(2,'0');
  return pad(Math.floor(value/60)%24)+':'+pad(value%60)+(value>=1440 ? ' · następny dzień' : '');
}

function inputFor(f,value,id) {
  const wrap = node('div',null,'record-field');
  const label = node('label',f.label);
  label.htmlFor = id;
  const type = f.count===1 ? f.type : f.count+' × '+f.type;
  label.append(node('span',f.name+' · '+type));
  let field;
  if (choices[f.name] && f.type==='u8' && f.count===1) {
    field = node('select');
    choices[f.name].forEach((text,i)=>field.add(new Option(text+' ('+i+')',i)));
    if (value>=choices[f.name].length) field.add(new Option('Inna wartość ('+value+')',value));
  } else if (f.count===1) {
    field = node('input');
    field.type = 'number';
    field.inputMode = 'numeric';
    field.min = f.type==='i16le'?-32768:0;
    field.max = f.max;
    field.step = 1;
  } else {
    wrap.classList.add('wide');
    field = node(f.count>12 ? 'textarea' : 'input');
    field.rows = Math.min(5,Math.ceil(f.count/12));
    field.spellcheck = false;
  }
  field.id = id;
  field.autocomplete = 'off';
  field.value = Array.isArray(value) ? value.join(' ') : value;
  wrap.append(label,field);
  if (['start','pause_start','finish','end_clock'].includes(f.name) && f.label!=='Koniec pracy (min)') {
    const time = node('small',clock(value));
    wrap.append(time);
    field.addEventListener('input',()=>{ time.textContent=clock(field.valueAsNumber); });
  }
  return {wrap};
}

export function recordEditor({fields,index,width,host,readBytes,changed,modeChanged}) {
  const modes = node('div',null,'record-modes');
  const body = node('div',null,'record-editor');
  const rows = node('div');
  const warning = node('p',null,'record-warning');
  warning.setAttribute('role','alert');
  warning.hidden = true;
  function button(id,text,action) {
    const b = node('button',text);
    b.type = 'button';
    b.id = id+'-'+index;
    b.onclick = action;
    return b;
  }
  const named = button('fields-mode','Pola',()=>switchMode(false));
  const raw = button('raw-mode','Surowe bajty',()=>switchMode(true));
  const add = button('add-row','+ Powiel ostatni wiersz',()=>{
    try {
      const values = read();
      if (values.length>=64*width) throw Error('Możesz podać najwyżej 64 wiersze.');
      render([...values,...values.slice(-width)]);
      changed();
      rows.lastElementChild.querySelector('input,textarea,select').focus();
    } catch (e) { warn(e.message); }
  });
  modes.append(named,raw);
  if (fields.some(f=>f.name==='end_clock')) {
    body.append(node('p','Minuty od północy. Dla końca zmiany albo początku przerwy następnego dnia dodaj 1440. Dzień końca przerwy wybierz osobno.'));
  }
  body.append(rows,add);
  host.append(modes,warning,body);

  function warn(message='') {
    warning.hidden = !message;
    warning.textContent = message;
  }

  function read(skip=null) {
    return [...rows.children].flatMap((element,i)=>{
      if (element===skip) return [];
      const data = Object.fromEntries(fields.map(f=>{
        const text = element.querySelector('#field-'+index+'-'+i+'-'+f.name).value.trim();
        const values = text ? text.split(/[\s,;]+/).map(x=>(f.type==='i16le'?/^-?\d+$/:/^\d+$/).test(x) ? Number(x) : NaN) : [];
        return [f.name,values];
      }));
      try { return encode(fields,data); }
      catch (error) { throw Error('Wiersz '+(i+1)+' · '+error.message); }
    });
  }

  function render(values) {
    if (!values.length || values.length%width || values.length>64*width)
      throw Error('Podaj od 1 do 64 pełnych wierszy po '+width+' bajtów.');
    const fragment = document.createDocumentFragment();
    for (let start=0;start<values.length;start+=width) {
      const record = decode(fields,values.slice(start,start+width));
      const i = start/width;
      const row = node('div',null,'record-row');
      if (values.length>width) {
        const heading = node('div',null,'record-title');
        heading.append(node('strong','Wiersz '+(i+1)),button('remove-row-'+i,'Usuń wiersz',()=>{
          try {
            render(read(row));
            changed();
          } catch (error) { warn(error.message); }
        }));
        row.append(heading);
      }
      for (const f of fields) {
        const {wrap} = inputFor(f,record[f.name],'field-'+index+'-'+i+'-'+f.name);
        row.append(wrap);
      }
      fragment.append(row);
    }
    rows.replaceChildren(fragment);
    warn();
  }

  function switchMode(bytes) {
    if (bytes===body.hidden && named.hasAttribute('aria-pressed')) return;
    try {
      if (bytes) changed(read());
      else render(readBytes());
      body.hidden = bytes;
      named.setAttribute('aria-pressed',String(!bytes));
      raw.setAttribute('aria-pressed',String(bytes));
      modeChanged(bytes);
      warn();
    } catch (error) { warn(error.message); }
  }

  rows.oninput = ()=>{ warn(); changed(); };
  switchMode(false);
  return {render,read,active:()=>!body.hidden,warn};
}
