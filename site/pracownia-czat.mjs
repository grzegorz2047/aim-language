// Same four intents, feature order, refusal cases and frozen columns as roadmap10/learner.py.
const slots=['wyjazd','powrot','nocleg','miejsce'];
const show=['wyjazd','powrót','nocleg','miejsce zbiórki'];
const words=[], labels=[];
[
  'wyjazd wyjazdu wyjezdzamy wyjezdzam ruszamy start odjazd jedziemy',
  'powrot powrotu wracamy wracam powracamy wracac',
  'nocleg noclegi noclegu spimy spie hotel hotelu spanie',
  'miejsce skad zbiorka zbiorki spotkanie spotkania spotykamy'
].forEach((group,i)=>{
  for (const word of group.split(' ')) {words.push(word); labels.push(i+1);}
});
const filler=new Set('a i kiedy ile ktorej o ktora godzinie gdzie moj nasz nasza jest to w we do z ze na dla tam mamy prosze podaj mi sie bedzie jaki jaka'.split(' '));
const blocked=new Set('nie bez anuluj zmien usun zapisz zamiast czy albo lub'.split(' '));
const key=s=>s.toLowerCase().replaceAll('ł','l').normalize('NFD').replace(/\p{M}/gu,'');
const decode=raw=>new TextDecoder('utf-8',{fatal:true}).decode(raw);
const printable=s=>!/[\p{C}\p{Zl}\p{Zp}]/u.test(s);

export function readTrips(raw) {
  if (raw.length>65536) throw Error('Plan może mieć do 64 KiB.');
  let text;
  try { text=decode(raw); } catch { throw Error('Zapisz plan jako TSV w UTF-8.'); }
  const lines=text.replace(/\r\n?/g,'\n').replace(/\n$/,'').split('\n');
  if (lines.shift()!==['temat','odmiany',...slots].join('\t') || lines.length<1 || lines.length>32) {
    throw Error('Użyj nagłówka ze wzoru oraz od 1 do 32 wyjazdów.');
  }
  const aliases=new Map();
  const trips=lines.map((row,i)=>{
    const fields=row.split('\t');
    if (fields.length!==6 || fields.some(s=>!s || s.trim()!==s || !printable(s) || [...s].length>160)) {
      throw Error('Wiersz '+(i+2)+' wymaga sześciu pól. Użyj znaku - dla brakującej informacji.');
    }
    const [title,forms,...values]=fields;
    const trip={line:i+2,title,values};
    for (const t of [title,...(forms==='-'?[]:forms.split('|'))]) {
      const alias=key(t);
      if (!/^[a-z]{2,40}$/.test(alias) || words.includes(alias) || aliases.has(alias) ||
          filler.has(alias) || blocked.has(alias)) throw Error('Wiersz '+trip.line+'. Użyj unikalnej jednowyrazowej nazwy i odmian.');
      aliases.set(alias,trip);
    }
    return trip;
  });
  return {aliases,trips};
}

// Walk only length-delimited fields of this bundled ONNX. Never transform a user-supplied graph.
function fields(raw,id) {
  let pos=0;
  function integer() {
    let n=0;
    for (let i=0;i<5 && pos<raw.length;i++) {
      const b=raw[pos++];
      n+=(b&127)*128**i;
      if (b<128) return n;
    }
    throw Error('Niepoprawny zapis wymiarów modelu.');
  }
  const result=[];
  while (pos<raw.length) {
    const tag=integer(), type=tag%8, index=Math.floor(tag/8);
    if (type===0) integer();
    else if (type===1) pos+=8;
    else if (type===5) pos+=4;
    else if (type===2) {
      const size=integer();
      if (index===id) result.push(raw.subarray(pos,pos+size));
      pos+=size;
    } else throw Error('Nieobsługiwane pole modelu pytanie.onnx.');
    if (pos>raw.length) throw Error('Niepełny plik pytanie.onnx.');
  }
  return result;
}

function one(raw,id) {
  const values=fields(raw,id);
  if (values.length!==1) throw Error('Niezgodny układ modelu pytanie.onnx.');
  return values[0];
}

function layer(raw,name,count) {
  const tensors=fields(one(raw,7),5).filter(t=>decode(one(t,8))==='model.0.layers.0.'+name);
  if (tensors.length!==1) throw Error('Brak warstwy intencji.');
  const bytes=one(tensors[0],9);
  if (bytes.length!==4*count) throw Error('Nieoczekiwany rozmiar klasyfikatora.');
  return new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
}

export function changedModel(base,extra) {
  if (extra.length+words.length>64) throw Error('Brak wolnej cechy. Cofnij ostatnią naukę.');
  const raw=base.slice(), w=layer(raw,'weight',5*64), bias=layer(raw,'bias',5);
  for (let label=0;label<5;label++) {
    if (bias.getFloat32(label*4,true)!==Number(label===0)) throw Error('Niezgodne przesunięcie modelu.');
    for (let i=0;i<64;i++) {
      if (w.getFloat32(4*(label*64+i),true)!==(labels[i]===label?2:0)) throw Error('Niezgodne wagi bazowe.');
    }
  }
  extra.forEach(({label},i)=>{
    if (!Number.isInteger(label)||label<1||label>4) throw Error('Nieznany rodzaj pytania.');
    // One-hot perceptron update. The empty column always predicts class 0.
    const column=words.length+i;
    w.setFloat32(4*column,-1,true);
    w.setFloat32(4*(64*label+column),1,true);
  });
  return raw;
}

const checks=new Uint8Array(69*66);
for (let i=0;i<69;i++) {
  checks[i*66]=1;
  if (i<64) checks[i*66+2+i]=1;
}
checks.set([1,0,1,1],65*66);
checks.set([1,0,2],66*66);
checks.set([0,0,1],67*66);
checks.set([1,1,1],68*66);

export async function version(base,extra,api) {
  const graph=changedModel(base,extra);
  const session=await api.open(graph);
  try {
    const actual=await api.run(session,checks,66);
    const expected=[...labels,...extra.map(t=>t.label)];
    for (let i=0;i<69;i++) {
      if (actual[i] !== (expected[i]??0)) throw Error('Wersja zmienia wcześniejsze odpowiedzi. Zatrzymano naukę.');
    }
    return {extra,session,names:[...words,...extra.map(t=>t.word)]};
  } catch (e) {
    await session.release();
    throw e;
  }
}

const help='Zapytaj np. „Toruń nocleg”, a potem „A skąd?”. Użyj jednego określenia na pytanie.\n'+
  '/ucz wyjazd | powrot | nocleg | miejsce — znaczenie ostatniego nowego słowa\n'+
  '/przyjmij — aktywuj propozycję\n/cofnij — cofnij ostatnią naukę\n/zapomnij słowo — usuń jedno skojarzenie\n'+
  '/nowa — wyczyść temat i propozycję\n/stan — pokaż wersję i słowa';

class Chat {
  constructor(api,base) {
    this.api=api;
    this.base=base;
    this.topic=this.pending=this.unknown=null;
  }
  async reject() {
    this.unknown=null;
    const prev=this.pending;
    this.pending=null;
    await prev?.session.release();
  }
  async use(active) {
    const prev=this.active;
    this.active=active;
    await prev?.session.release();
  }
  async load(raw,name) {
    const data=readTrips(raw);
    const fresh=await version(this.base,[],this.api);
    await this.reject();
    await this.use(fresh);
    this.data=data;
    this.file=name;
    this.topic=null;
  }
  state() {
    const extras=this.active.extra.map(t=>t.word+' → '+show[t.label-1]).join(', ');
    return this.file+' · '+this.data.trips.map(t=>t.title).join(', ')+'\nTemat · '+
      (this.topic?.title||'wybierz wyjazd')+'\nRunda '+this.active.extra.length+' · '+(extras||'brak nowych słów');
  }
  async command(query) {
    if (query==='/pomoc') return help;
    if (query==='/stan') return this.state();
    if (query==='/przyjmij' && this.pending) {
      const next=this.pending;
      this.pending=null; this.unknown=null;
      await this.use(next);
      return 'Zmieniono wagi. Zadaj pytanie ponownie.';
    }
    const word=this.unknown, extra=this.active.extra;
    await this.reject();
    if (query==='/nowa') {
      this.topic=null;
      return 'Usunięto temat i propozycje. Zatwierdzone słowa nadal działają.';
    }
    if (query==='/przyjmij') return 'Brak propozycji do przyjęcia.';
    if (query==='/cofnij' || query.startsWith('/zapomnij ')) {
      const undo=query==='/cofnij';
      const kept=undo?extra.slice(0,-1):extra.filter(t=>t.word!==query.slice(10).trim());
      if (kept.length===extra.length) return undo?'Brak wcześniejszej wersji.':'To nie jest słowo dodane w tej sesji.';
      await this.use(await version(this.base,kept,this.api));
      return undo?'Przywrócono poprzednie wagi i słownik.':'Usunięto skojarzenie. Poprzednie wiadomości pozostają widoczne.';
    }
    if (query.startsWith('/ucz ')) {
      if (!word) return 'Najpierw zapytaj o jeden nowy zwrot, np. „Kiedy zawijamy?”.';
      const label=slots.indexOf(query.slice(5).trim())+1;
      if (!label) {this.unknown=word; return 'Wybierz wyjazd, powrot, nocleg lub miejsce.';}
      this.pending=await version(this.base,[...extra,{word,label}],this.api);
      return 'Propozycja dla wszystkich wyjazdów · „'+word+'” → '+show[label-1]+
        '.\n69/69 kontroli ONNX. Zatwierdź lub zadaj kolejne pytanie, aby odrzucić propozycję.';
    }
    return 'Nieznane polecenie. Wpisz /pomoc.';
  }
  async send(text) {
    text=text.trim();
    const query=key(text);
    if (text.length<=300 && printable(text) && query.startsWith('/')) return this.command(query);
    await this.reject();
    if (!query || text.length>300 || !printable(text) || /[^a-z ,?!.]/.test(query)) {
      this.topic=null;
      return 'Podaj jedno krótkie pytanie po polsku, bez liczb i dodatkowych poleceń.';
    }
    const tokens=query.match(/[a-z]+/g)??[];
    const aliases=this.data.aliases;
    // Only the first "czy" introduces a question. Any later one still marks an alternative.
    if (tokens[0]==='czy' && tokens.length>1) tokens.shift();
    // Keep an explicit trip alias or learned word "domu" visible to the ordinary checks.
    const home=tokens.indexOf('domu');
    if (home>=2 && tokens[home-1]==='do' && ['wracamy','wracam','powracamy'].includes(tokens[home-2])
        && !aliases.has('domu') && !this.active.names.includes('domu')) tokens.splice(home-1,2);
    const topics=new Set(tokens.filter(t=>aliases.has(t)).map(t=>aliases.get(t)));
    if (topics.size>1 || tokens.some(t=>blocked.has(t))) {
      this.topic=null;
      return 'Nie rozstrzygam porównań, poleceń ani zaprzeczeń. Wskaż jeden wyjazd i jedno pytanie.';
    }
    if (topics.size) this.topic=[...topics][0];
    const terms=new Set(tokens.filter(t=>!aliases.has(t) && !filler.has(t)));
    const extra=[];
    const row=new Uint8Array(66);
    row[0]=Number(Boolean(this.topic));
    for (const term of terms) {
      const i=this.active.names.indexOf(term);
      if (i===-1) extra.push(term);
      else row[i+2]=1;
    }
    row[1]=Number(extra.length>0);
    const [label]=await this.api.run(this.active.session,row,66);
    if (label>4) throw Error('Błędna etykieta modelu pytanie.onnx.');
    if (!this.topic) return 'O który wyjazd chodzi? Wybierz nazwę i powtórz pytanie.';
    const trip=this.topic;
    if (!label) {
      if (terms.size===1 && extra.length===1 && /^[a-z]{2,32}$/.test(extra[0]) &&
          !new RegExp('\\b(?:do|z|ze|w|we)\\s+'+extra[0]+'\\b').test(query)) {
        this.unknown=extra[0];
        return 'Nie znam słowa „'+this.unknown+'”. Jeśli oznacza rodzaj pytania, wybierz jego znaczenie.';
      }
      if (extra.length) {
        this.topic=null;
        return 'Nie rozpoznaję całego pytania. Powtórz je z nazwą wyjazdu i jednym znanym określeniem.';
      }
      return trip.title+'. Wybierz wyjazd, powrót, nocleg lub miejsce zbiórki.';
    }
    const directions=tokens.filter((t,i)=>aliases.has(tokens[i+1]));
    if ((label===1 && directions.some(t=>t==='z'||t==='ze')) || (label===2 && directions.includes('do'))) {
      return trip.title+'. Chodzi o podróż do tego miasta czy z niego? Odpowiedz „wyjazd” albo „powrót”.';
    }
    const value=trip.values[label-1];
    return trip.title+' · '+show[label-1]+' · '+(value==='-'?'brak danych w planie':value)+
      '\nŹródło · '+this.file+' · wiersz '+trip.line+' · '+slots[label-1];
  }
}

export async function init(api) {
  const {$,asset,task,bindFile}=api;
  const [base,sample]=await Promise.all([asset('pytanie.onnx'),asset('wyjazdy.tsv')]);
  const chat=new Chat(api,base), log=$('c-log'), next=$('c-next'), query=$('c-query');
  const message=(text,user=false)=>{
    const p=document.createElement('p');
    p.className='message'+(user?' user':'');
    p.textContent=text;
    log.append(p);
    if (log.childElementCount>100) log.firstElementChild.remove();
    log.scrollTop=log.scrollHeight;
  };
  const button=(container,label,ask,style='')=>{
    const b=document.createElement('button');
    b.type='button';
    b.textContent=label;
    b.className=style;
    b.onclick=()=>speak(ask);
    container.append(b);
  };
  function refresh() {
    $('c-topic').textContent=chat.topic?'Temat · '+chat.topic.title:'Rozmowa';
    $('c-trips').replaceChildren();
    for (const trip of chat.data.trips) button($('c-trips'),trip.title,trip.title,trip===chat.topic?'primary':'');
    $('c-learned').replaceChildren();
    $('c-count').textContent=chat.active.extra.length+' / '+(64-words.length)+' nowych słów · 69/69 kontroli ONNX';
    for (const item of chat.active.extra) {
      const row=document.createElement('div');
      row.className='between';
      row.append(item.word+' → '+show[item.label-1]);
      button(row,'Zapomnij','/zapomnij '+item.word,'link');
      $('c-learned').append(row);
    }
    $('c-back').disabled=!chat.active.extra.length;
    next.replaceChildren();
    if (chat.pending) {
      button(next,'Przyjmij zmianę','/przyjmij','primary');
      button(next,'Odrzuć i zmień temat','/nowa');
    } else if (chat.unknown) {
      slots.forEach((s,i)=>button(next,show[i],'/ucz '+s,'soft'));
    } else {
      const title=chat.data.trips[0].title;
      const examples=chat.topic?['A skąd?','Kiedy powrót?','Nocleg?','Kiedy zawijamy?']:
        [title+' wyjazd?',title+' nocleg?',title+' zawijamy?'];
      for (const q of examples) button(next,q,q);
    }
    log.scrollTop=log.scrollHeight;
  }
  async function speak(text) {
    if (!text.trim()) return;
    await task(async ()=>{
      message(text,true);
      message(await chat.send(text));
      refresh();
    });
    if (!$('czat').hidden) query.focus({preventScroll:true});
  }
  async function load(data,name) {
    await chat.load(data,name);
    log.replaceChildren();
    query.value='';
    query.placeholder=chat.data.trips[0].title+' wyjazd?';
    $('c-source').textContent=name;
    message('Wybierz wyjazd lub zapytaj o niego jednym zdaniem. Spróbuj „'+
      chat.data.trips[0].title+' wyjazd?”, a potem „A skąd?”.\nAby nauczyć mnie słowa, zapytaj „Kiedy zawijamy?”.');
    refresh();
  }
  $('c-form').onsubmit=e=>{
    e.preventDefault();
    const text=query.value;
    query.value='';
    void speak(text);
  };
  $('c-back').onclick=()=>speak('/cofnij');
  $('c-clear').onclick=()=>speak('/nowa');
  $('c-demo').onclick=()=>task(()=>load(sample,'wyjazdy.tsv'));
  bindFile('c-open','c-file',task,async file=>{
    if (file.size>65536) throw Error('Plan może mieć do 64 KiB.');
    await load(new Uint8Array(await file.arrayBuffer()),file.name);
  });
  await load(sample,'wyjazdy.tsv');
}
