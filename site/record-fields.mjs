// Nazwane pola według prototypu Claude’a (claude-aim). Ten adapter dotyczy
// opublikowanych przykładów. Przy nierozpoznanym zapisie pozostawia edycję bajtów.
const SIZE = new Map([['u8',1],['u16le',2],['i16le',2],['u24le',3],['u32le',4]]);
// Klucz z nazwą rekordu ma pierwszeństwo przed samą nazwą pola.
const LABELS = {
  masa_g:'Masa paczki (g)', kg:'Limit masy (kg)', litres:'Pojemność (l)', minimum:'Minimum punktów', proposals:'Maski dwóch zestawów',
  mass:'Masy przedmiotów (kg)', size:'Objętości (l)', points:'Punkty za przedmioty',
  number:'Numer zlecenia (kody znaków)', minutes:'Czas (min)',
  rgb:'Kolor RGB', xy:'Położenie X i Y', mode:'Przejścia między kolorami', available:'Dostępne kolory (1 mam, 0 nie mam)',
  flags:'Cechy zdania (0 lub 1)', context:'Kontekst litery', delta:'Różnice między obrazami',
  duration_ms:'Długość pauzy (ms)', minimum_ms:'Próg (ms)', keep_ms:'Zachowaj (ms)',
  hz:'Częstotliwość (Hz)', part:'Położenie pauzy', enabled:'Które pauzy skracać (maska)',
  used:'Liczba użytych bajtów', data:'Bajty tekstu', n:'Kod wyboru litery',
  a:'Drukarka A (min)', b:'Drukarka B (min)', deadline:'Termin (min)', finish:'Koniec pracy (min)',
  topic:'Ustalony temat', unknown:'Obce słowo', words:'Słownik pytania',
  start:'Początek zmiany (min)', pause_start:'Początek przerwy (min)', end_clock:'Koniec przerwy (min)',
  end_day:'Dzień końca przerwy', taken:'Czy była przerwa?', 'Shift.finish':'Koniec zmiany (min)',
  ink:'Obrazek 16 × 16 (0 tło, 255 kreska)',
  'Delivery.price':'Ceny trzech ofert (zł)', 'Delivery.days':'Czas dostawy (dni)', 'Delivery.deadline':'Najpóźniej za ile dni',
  'Offers.current':'Obecna oferta (gr/mies.)', 'Offers.proposed':'Nowa oferta (gr/mies.)', 'Offers.months':'Liczba miesięcy',
  'Offers.activation':'Aktywacja (gr)', 'Offers.router':'Router (gr)', 'Offers.monthly':'Płatność za router',
  'Kitchen.people':'Liczba osób', 'Kitchen.minutes':'Ile masz czasu (min)', 'Kitchen.oven':'Piekarnik', 'Kitchen.stock':'Co masz w domu (6 produktów)',
  'Kitchen.urgent':'Zużyj szybko (1 = tak)', 'Kitchen.time':'Czas każdego dania (min)', 'Kitchen.needs_oven':'Potrzebny piekarnik (1 = tak)',
  'Cake.old':'Średnica z przepisu (200 = 20 cm)', 'Cake.new':'Twoja średnica (240 = 24 cm)',
  'Cake.old_unit':'Jednostka z przepisu', 'Cake.new_unit':'Twoja jednostka', 'Cake.amount':'Ilości składników (0 = pomiń)',
  'Place.page':'Strona', 'Place.line':'Wiersz', 'Place.before':'Litera przed cytatem (0 lub 1)', 'Place.after':'Litera po cytacie (0 lub 1)',
  'Place.saved':'Skrót zapisanej wersji', 'Place.current':'Skrót obecnej wersji', 'Place.quote':'Cytat (kody znaków)', 'Place.text':'Tekst dokumentu (kody znaków)',
  'WashStep.prev_confirmed_run':'Pralka pracowała', 'WashStep.prev_finish_streak':'Ile razy zgłosiła koniec', 'WashStep.prev_alarm_sent':'Powiadomienie już wysłane',
  'WashStep.was_offline':'Była bez połączenia', 'WashStep.persisted_run':'Zapisano, że pracuje', 'WashStep.event':'Zdarzenie (0 brak sieci, 1 bezczynna, 2 pierze, 7 koniec, 8 restart)',
  'Trip.now':'Teraz (min od północy)', 'Trip.departure':'Odjazd (min od północy)', 'Trip.arrival':'Przyjazd (min od północy)', 'Trip.question':'Pytanie',
  'Recipe.quarters':'Ile ćwiartek łyżki lub szklanki', 'Recipe.unit':'Miara', 'Recipe.grams':'Masa (g)', 'Recipe.before':'Porcje w przepisie', 'Recipe.after':'Ile porcji chcesz',
  'Tutorial.scope':'Na jak długo zgoda', 'Tutorial.exact':'Dokładne polecenie', 'Tutorial.quoted':'Cytat', 'Tutorial.negated':'Przeczenie',
  'Tutorial.current':'Obecny krok', 'Tutorial.total':'Liczba kroków', 'Tutorial.next':'Przejdź dalej',
  'Task.targets':'Wskazana lista (trzy reguły)', 'Task.confirmed':'Zatwierdzono', 'Task.target':'Wybrana lista', 'Task.operation':'Numer operacji',
  'Task.readList':'Lista po odczycie', 'Task.readId':'Numer po odczycie', 'Task.sameText':'Ten sam tekst',
  'Night.price':'Ceny kwadransów (gr)',
  'Cycle.base':'Dzień początkowy', 'Cycle.days':'Dni w miesiącu', 'Cycle.done':'Wykonano', 'Cycle.action':'Operacja',
  'Cycle.revoked':'Wycofano preferencję', 'Cycle.preference':'Preferencja',
  'Card.origin':'Trzy wskazówki (1, 2 albo 255 = brak)', 'Card.correction':'Twoja decyzja (0 = jeszcze nie ma)',
  'Intent.features':'Czy pytanie wspomina o: wyjeździe, powrocie, noclegu, godzinie',
};
for (let k=1;k<=6;k++) LABELS['Kitchen.dish'+k] = 'Danie '+k+', składniki na osobę';
['a','b','c'].forEach((letter,i)=>{
  const offer = 'Oferta '+(i+1)+', ';
  Object.assign(LABELS,{['Basket.unit_'+letter]:offer+'jednostka',['Basket.price_'+letter]:offer+'cena (gr)',
    ['Basket.qty_'+letter]:offer+'ilość',['Basket.shop_'+letter]:offer+'sklep'});
});
const yes = ['Nie','Tak'], units = ['Brak','gramy','mililitry','sztuki'], unit = ['cm','cale'];
const shops = ['Brak','Sklep A','Sklep B','Sklep C','Dyskont','Osiedlowy','Bazarek'];
const choices = {
  taken:['Nie','Tak','Nie wiadomo'], end_day:['Ten sam dzień','Następny dzień','Nie wiadomo'],
  topic:yes, unknown:yes, mode:['Bez przejść','Łagodne','Mocne'],
  part:['Cały plik','Środek nagrania','Początek nagrania',,'Koniec nagrania'],
  'Offers.monthly':['Jednorazowo','Co miesiąc'], 'Kitchen.oven':yes, 'Cake.old_unit':unit, 'Cake.new_unit':unit,
  'WashStep.prev_confirmed_run':yes, 'WashStep.prev_alarm_sent':yes, 'WashStep.was_offline':yes, 'WashStep.persisted_run':yes,
  'Trip.question':['O której odjazd?','Za ile minut?','Ile trwa podróż?'], 'Recipe.unit':[,'łyżka','szklanka'],
  'Tutorial.scope':['Brak zgody','Na cały projekt','Tylko teraz'], 'Tutorial.exact':yes, 'Tutorial.quoted':yes, 'Tutorial.negated':yes, 'Tutorial.next':yes,
  'Cycle.done':yes, 'Cycle.action':['Odczyt','Wykonaj','Cofnij'], 'Cycle.revoked':yes, 'Cycle.preference':yes,
};
for (const letter of 'abc') { choices['Basket.unit_'+letter] = units; choices['Basket.shop_'+letter] = shops; }

export function fieldsOf(source,width) {
  const code = source.replace(/"(?:\\.|[^"\\])*"|#[^\n]*/g,' ');
  const declarations = [...code.matchAll(/\b(?:decide|frame)\s+\w+\s*:\s*(\w+)/g)];
  if (declarations.length!==1) return null;
  const records = [...code.matchAll(/\brecord\s+(\w+)\s*\{([^{}]*)\}/g)]
    .filter(match=>match[1]===declarations[0][1]);
  if (records.length!==1) return null;
  const body = records[0][2], fields = [];
  const pattern = /(\w+)\s*:\s*(?:\[\s*(\w+)\s*;\s*(\d+)\s*\]|(\w+)(\?)?(?:\s+in\s+(-?\d+)\s*\.\.(=?)\s*(-?\d+))?)/g;
  if (body.replace(pattern,'').replace(/[\s,;]/g,'')) return null;
  let offset = 0;
  for (const [,name,item,n,single,open,from,inclusive,to] of body.matchAll(pattern)) {
    const type = item || single, bytes = SIZE.get(type), count = n ? Number(n) : 1;
    if (!/^[a-zA-Z_]\w*$/.test(name) || !bytes || !Number.isSafeInteger(count) || count<1 || fields.some(f=>f.name===name)) return null;
    const key = records[0][1]+'.'+name, label = LABELS[key] || LABELS[name] || name;
    // Typ ze znakiem ? przyjmuje także wartość oznaczającą brak danych, więc nie zawężaj pola.
    const limited = from!==undefined && !open;
    const min = limited ? Number(from) : type==='i16le' ? -32768 : 0;
    const max = limited ? Number(to)-(inclusive ? 0 : 1) : type==='i16le' ? 32767 : 256**bytes-1;
    fields.push({name,type,bytes,count,offset,min,max,label,options:choices[key] || choices[name]});
    offset += count*bytes;
  }
  return offset>0 && (width===undefined || offset===width) ? fields : null;
}

export function encode(fields,values) {
  const row = [];
  for (const {name,label,count,bytes,min=0,max} of fields) {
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

// Zapis dla edytora. Jedno pole w wierszu, np. masa_g = 499.
export function asLines(fields,row) {
  const values = decode(fields,row);
  return fields.map(({name})=>name+' = '+[values[name]].flat().join(' ')).join('\n');
}
export function fromLines(fields,text) {
  const values = {};
  for (const line of text.split('\n').filter(line=>line.trim())) {
    const match = /^\s*(\w+)\s*[=:]\s*(.*?)\s*$/.exec(line);
    if (!match) throw Error('Zapisz pole jako nazwa = liczba, np. '+fields[0].name+' = '+Math.max(1,fields[0].min)+'.');
    const [,name,list] = match;
    if (!fields.some(f=>f.name===name)) throw Error('W programie nie ma pola '+name+'. Dostępne pola: '+fields.map(f=>f.name).join(', ')+'.');
    if (Object.hasOwn(values,name)) throw Error('Pole '+name+' podano dwa razy.');
    values[name] = list.split(/[\s,;]+/).filter(Boolean).map(x=>/^-?\d+$/.test(x) ? Number(x) : NaN);
  }
  for (const {name} of fields) if (!Object.hasOwn(values,name)) throw Error('Brakuje pola '+name+'.');
  return encode(fields.map(f=>({...f,label:f.name})),values);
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

function inputFor(f,value,id,show) {
  const wrap = node('div',null,'record-field');
  const label = node('label');
  label.htmlFor = id;
  label.append(show(node('b'),()=>f.label));
  const type = f.count===1 ? f.type : f.count+' × '+f.type;
  label.append(node('span',f.name+' · '+type));
  let field;
  if (f.options && f.type==='u8' && f.count===1) {
    field = node('select');
    f.options.forEach((text,i)=>field.add(show(new Option('',i),()=>text+' ('+i+')')));
    if (!f.options[value]) field.add(show(new Option('',value),()=>'Inna wartość ('+value+')'));
  } else if (f.count===1) {
    field = node('input');
    field.type = 'number';
    field.inputMode = 'numeric';
    field.min = f.min;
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
    const time = show(node('small'),()=>clock(value));
    wrap.append(time);
    field.addEventListener('input',()=>{ show(time,()=>clock(field.valueAsNumber)); });
  }
  return {wrap};
}

// show(element, napis) wstawia tekst. Strona w innym języku podaje własną wersję, która go tłumaczy.
const plain = (element,make)=>{ element.textContent = make(); return element; };
export function recordEditor({fields,index,width,host,readBytes,changed,modeChanged,show=plain}) {
  const modes = node('div',null,'record-modes');
  const body = node('div',null,'record-editor');
  const rows = node('div');
  const warning = node('p',null,'record-warning');
  warning.setAttribute('role','alert');
  warning.hidden = true;
  function button(id,text,action) {
    const b = show(node('button'),()=>text);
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
    body.append(show(node('p'),()=>'Minuty od północy. Dla końca zmiany albo początku przerwy następnego dnia dodaj 1440. Dzień końca przerwy wybierz osobno.'));
  }
  body.append(rows,add);
  host.append(modes,warning,body);

  function warn(message='') {
    warning.hidden = !message;
    show(warning,()=>message);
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
        heading.append(show(node('strong'),()=>'Wiersz '+(i+1)),button('remove-row-'+i,'Usuń wiersz',()=>{
          try {
            render(read(row));
            changed();
          } catch (error) { warn(error.message); }
        }));
        row.append(heading);
      }
      for (const f of fields) {
        const {wrap} = inputFor(f,record[f.name],'field-'+index+'-'+i+'-'+f.name,show);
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
