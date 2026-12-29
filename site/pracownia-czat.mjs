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

// An explicit type and coverage check always precede the one-hot model.
const types={pole:[1,2,3,4],czas:[1,2],gdzie:[3,4],nazwa:[3,4],ile:[],cena:[],inne:[],konflikt:[]};
const kinds=new Map();
for(const [kind,text] of Object.entries({
  czas:'kiedy ktorej ktora godzinie',gdzie:'gdzie',nazwa:'jaki jaka jakie',
  ile:'ile ilu dlugo trwa minut godzin dni dwa trzy cztery',
  cena:'cena cene ceny koszt kosztow kosztuje kosztuja drogi droga drogie platny oplata',
  inne:'numer telefon adres parking psy psa paszport warunki rezerwacji opoznienie odwolano odwolany opozniony akceptuje odwoluja bilet biletow odleglosc dystans trasa pieniedzy przenies zarezerwuj'
})) for(const token of text.split(' ')) kinds.set(token,kind);
const messageFor={
  czas:'Pytasz o godzinę. Wybierz wyjazd lub powrót.',
  gdzie:'Pytasz o miejsce. Wybierz nocleg lub miejsce zbiórki.',
  nazwa:'Pytasz o nazwę. Wybierz nocleg lub miejsce zbiórki.',
  ile:'W planie brakuje takiej liczby. Do obliczenia czasu podróży potrzebna jest godzina przyjazdu.',
  cena:'Plan nie podaje ceny. Dodaj do źródła osobne dane o cenie.',
  inne:'Plan nie zawiera takiej informacji. Wybierz jedno z czterech znanych pól.',
  konflikt:'Wybierz jedno pytanie. Rozdziel różne pola lub rodzaje informacji.'
};
const utf8=new TextEncoder();
const byteLength=s=>utf8.encode(s).length;
function grams(s) {
  const full=' '+s+' ';
  return new Set(Array.from({length:s.length},(_,i)=>full.slice(i,i+3)));
}
const seeds=['wyruszamy startujemy ruszymy odjedziemy','zwijamy oboz wracamy wracacie wrocimy',
             'pensjonat przenocujemy zakwaterowanie','zbieramy czekamy punkt spotkamy'];
const votes=new Map();
[...words,...seeds].forEach((phrase,i)=>{
  const label=i<words.length?labels[i]:i-words.length+1;
  for(const g of grams(phrase)){
    if(!votes.has(g)) votes.set(g,new Set());
    votes.get(g).add(label);
  }
});
const features=[...votes.keys()].filter(g=>votes.get(g).size===1).sort();
// The integer equivalent of the AIM probe. Never supplies a column for automatic retrieval.
export function probe(phrase) {
  const found=grams(phrase), scores=[0,0,0,0,0], best=new Map();
  features.forEach((g,i)=>{
    if(!found.has(g))return;
    const [label]=votes.get(g);
    scores[label]++;
    if(!best.has(label)) best.set(label,i);
  });
  const [first,second]=[1,2,3,4].sort((a,b)=>scores[b]-scores[a]||a-b);
  if(scores[first]<3)return null;
  const top=best.get(first);
  return {first,second,margin:scores[first]-scores[second],top,gram:features[top]};
}

export function readRequest(text,aliases,names,previous=null) {
  const matches=[...text.matchAll(/[^ ,?!.]+/gu)];
  const tokens=matches.map(m=>key(m[0])), topics=new Set(), positions=[],roles=[],requested=new Set();
  const skip=Number(tokens[0]==='czy'&&tokens.length>1);
  const directions=tokens.filter((t,i)=>aliases.has(tokens[i+1]));
  for(const [i,t] of tokens.entries()){
    let role;
    if(previous&&i<4)role='poprzedni wybór';
    else if(aliases.has(t)){role='wyjazd w planie';topics.add(aliases.get(t));}
    else if(kinds.has(t)){role='rodzaj';requested.add(kinds.get(t));}
    else if(i<skip||filler.has(t)||(t==='domu'&&!names.includes(t)&&tokens[i-1]==='do'
        &&['wracamy','wracam','powracamy'].includes(tokens[i-2]))) role='pomocnicze';
    else if(blocked.has(t)) role='blokada';
    else {role='określenie';positions.push(i);}
    const quote=matches[i][0], start=byteLength(text.slice(0,matches[i].index));
    roles.push({quote,start,end:start+byteLength(quote),role});
  }
  if(requested.has('cena')){requested.delete('ile');requested.delete('nazwa');}
  const kind=requested.size>1?'konflikt':([...requested][0]||'pole');
  const phrase=previous||positions.map(i=>tokens[i]).join(' ');
  let issue='',hint=null,fragment='';
  if(previous)fragment=previous;
  else if(topics.size>1||tokens.slice(skip).some(t=>blocked.has(t))) {
    issue='Nie rozstrzygam porównań, poleceń ani zaprzeczeń. Wskaż jeden wyjazd i jedno pytanie.';
  } else if(tokens.includes('i')||!types[kind].length) issue=messageFor[tokens.includes('i')?'konflikt':kind];
  else if(positions.length){
    const first=positions[0], end=matches[positions.at(-1)];
    fragment=text.slice(matches[first].index,end.index+end[0].length);
    if(key(fragment)!==phrase || (!names.includes(phrase)&&(
      !/^[a-z]{2,32}( [a-z]{2,32}){0,2}$/.test(phrase)||
      names.some(t=>(' '+phrase+' ').includes(' '+t+' '))||phrase.split(' ').some(t=>['ok','domu','domyslny'].includes(t))||
      ['do','z','ze','w','we'].includes(tokens[first-1])
    )))issue='Nie rozpoznaję całego pytania. Wybierz jedno pole i jeden wyjazd.';
    else if(!names.includes(phrase))hint=probe(phrase);
  }
  if(issue===messageFor.ile){
    if(tokens.includes('za')) issue='Do obliczenia czasu do odjazdu potrzebna jest też aktualna data i godzina.';
    else if(labels[names.indexOf(phrase)]>2)issue='W planie brakuje takiej liczby. Wybierz dostępne pole.';
  }
  const accepts=n=>!issue&&types[kind].includes(n)&&!(n===1&&directions.some(t=>t==='z'||t==='ze'))
        &&!(n===2&&directions.includes('do'));
  const suggestion=hint?.margin>0&&accepts(hint.first)?hint.first:0;
  let why='Rodzaj pytania · '+kind+roles.map(r=>'\n'+r.role+' · „'+r.quote+'” ['+r.start+','+r.end+')').join('');
  if(hint) why+='\nPodpowiedź · '+slots[hint.first-1]+' / '+slots[hint.second-1]+' · różnica '+hint.margin+
    ' · cecha '+hint.top+' · „'+hint.gram+'”';
  return {kind,roles,phrase,fragment,suggestion,hint,why,issue,accepts,topic:[...topics][0]};
}

async function classify(model,phrase,api){
  const row=new Uint8Array(66);
  row[0]=1;
  const i=model.names.indexOf(phrase);
  if(i<0)row[1]=1;else row[i+2]=1;
  const [n]=await api.run(model.session,row,66);
  if(n>4||n!==([...labels,...model.extra.map(t=>t.label)][i]??0))throw Error('Model nie zgadza się ze słownikiem.');
  return n;
}
function evidence(data,trip,label) {
  const line=trip.line-1, col=label+1, parts=data.lines[line].split('\t');
  const start=data.offsets[line]+byteLength(parts.slice(0,col).join('\t')+'\t');
  const quote=parts[col],end=start+byteLength(quote);
  if(quote!==trip.values[label-1] || decode(data.raw.slice(start,end))!==quote)
    throw Error('Wskazany cytat nie odpowiada polu.');
  return 'Plan '+data.revision+' · '+slots[label-1]+' · „'+quote+'” · bajty UTF-8 ['+start+','+end+')';
}
const help='Zapytaj np. „Toruń nocleg”, a potem „A skąd?”.\n'+
  '/tylko powrot · odpowiedz jednorazowo\n/ucz powrot · zaproponuj zapamiętanie zwrotu\n'+
  '/przyjmij · aktywuj propozycję\n/cofnij · cofnij ostatnią naukę\n/zapomnij zwrot · usuń skojarzenie\n'+
  '/przyklad powrot · zaproponuj próbę w osobnej kopii\n/zgoda · pozwól na próbę\n'+
  '/porownaj 3 · porównaj pytania z limitem trzech ocen\n/porownaj stop · zakończ ocenianie\n'+
  '/wycofaj · usuń próbę\n/nowa · wyczyść temat i propozycję\n/stan · wersja i słowa';

class Chat {
  constructor(api,base) {
    this.api=api;
    this.base=base;
    this.topic=this.pending=this.unknown=this.candidate=this.stats=null;
  }
  async reject() {
    this.unknown=null;
    const prev=this.pending;
    this.pending=null;
    await prev?.session?.release();
  }
  async forgetTrial() {
    const prev=this.candidate;
    this.candidate=this.stats=this.rating=null;
    await prev?.session.release();
  }
  async use(active) {
    const prev=this.active;
    this.active=active;
    this.last=this.reading=this.source=null;
    await this.forgetTrial();
    await prev?.session.release();
  }
  async load(raw,name) {
    const data=readTrips(raw);
    data.raw=raw.slice();
    const lines=[...decode(raw).matchAll(/[^\r\n]*(?:\r\n?|\n|$)/g)];
    data.lines=lines.map(r=>r[0].replace(/[\r\n]+$/,''));
    let offset=raw[0]===239&&raw[1]===187&&raw[2]===191?3:0;
    data.offsets=lines.map(r=>{const n=offset;offset+=byteLength(r[0]);return n;});
    data.revision=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data.raw)).slice(0,6),
      n=>n.toString(16).padStart(2,'0')).join('');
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
  report(){
    const s=this.stats;
    return s?'Porównano '+s.seen+' · różnic '+s.changes+' · pytań zostało '+s.left+'/'+s.limit+
      ' · losowych '+s.random+' · oceniono '+s.rated+' · trafienia N '+s.before+' · N+1 '+s.after:
      'Porównanie wyłączone.';
  }
  async watch(r,n){
    const s=this.stats;
    if(!s)return '';
    let y=await classify(this.candidate,r.phrase,this.api);
    if(!r.accepts(y)) y=0;
    s.seen++;
    s.changes+=Number(n!==y);
    const sample=n!==y?s.left>Number(s.random===0):s.left>0&&Math.random()<0.1;
    if(sample){
      s.left--; s.random+=Number(n===y);
      this.rating=[n,y];
    }
    return '\nPorównanie pól · N '+(show[n-1]??'dopytaj')+' · N+1 '+(show[y-1]??'dopytaj')+
      (sample?'\nKtóre pole było potrzebne? Pozostało pytań kontrolnych · '+s.left:'');
  }
  async command(query) {
    const [cmd,...args]=query.split(' '),arg=args.join(' ').trim();
    if(cmd==='/ocen'||cmd==='/pomin'){
      if(this.pending)await this.reject();
      if(!this.rating)return 'Brak pytania do oceny.';
      if(cmd==='/ocen'){
        const expected=['brak',...slots].indexOf(arg);
        if(expected<0)return 'Wybierz pole lub brak.';
        this.stats.rated++;
        this.stats.before+=Number(this.rating[0]===expected);
        this.stats.after+=Number(this.rating[1]===expected);
      }
      this.rating=null;
      return this.report();
    }
    this.rating=null;
    if(query==='/przyjmij'&&this.pending?.session){
      const next=this.pending;
      this.pending=null;this.unknown=null;
      await this.use(next);
      return 'Zmieniono wagi. Zadaj pytanie ponownie.';
    }
    if(query==='/zgoda'&&this.pending?.grant){
      const grant=this.pending.grant;
      await this.reject();
      const test=await version(this.base,[...this.active.extra,grant],this.api);
      await this.forgetTrial();
      this.candidate=test;
      return 'Kopia N+1 gotowa. 69/69 kontroli ONNX. Aktywne wagi bez zmian. Porównanie wymaga włączenia.';
    }
    const word=this.unknown, extra=this.active.extra;
    await this.reject();
    if(query==='/pomoc')return help;
    if(query==='/stan')return this.state();
    if(query==='/nowa'){
      this.topic=this.reading=this.last=this.source=this.stats=null;
      return 'Usunięto temat i propozycje. Zatwierdzone słowa nadal działają.';
    }
    if(query==='/przyjmij'||query==='/zgoda')return 'Brak zgodnej propozycji do przyjęcia.';
    if(query==='/wycofaj'){
      await this.forgetTrial();
      return 'Usunięto próbę. Wiadomości pozostają widoczne.';
    }
    if(cmd==='/porownaj'){
      if(arg==='stop')this.stats=null;
      else if(arg){
        if(!this.candidate)return 'Przygotuj najpierw próbę z nowego zwrotu.';
        if(!/^(?:\d|1\d|20)$/.test(arg))return 'Podaj limit pytań od 0 do 20.';
        this.stats={limit:+arg,left:+arg,seen:0,changes:0,rated:0,before:0,after:0,random:0};
      }
      return this.report();
    }
    if(query==='/cofnij'||cmd==='/zapomnij'){
      const undo=query==='/cofnij';
      const kept=undo?extra.slice(0,-1):extra.filter(t=>t.word!==arg);
      if(kept.length===extra.length)return undo?'Brak wcześniejszej wersji.':'To nie jest zwrot dodany w tej sesji.';
      await this.use(await version(this.base,kept,this.api));
      return undo?'Przywrócono poprzednie wagi i słownik.':'Usunięto skojarzenie. Poprzednie wiadomości pozostają widoczne.';
    }
    if(['/ucz','/przyklad','/tylko'].includes(cmd)){
      if(!word)return 'Najpierw zapytaj o jeden nowy zwrot, np. „'+this.data.trips[0].title+' zawijamy?”.';
      const label=slots.indexOf(arg)+1;
      if(!this.reading.accepts(label)){this.unknown=word;return 'Wybierz pole zgodne z rodzajem pytania i kierunkiem podróży.';}
      if(cmd!=='/tylko'&&extra.some(t=>(' '+t.word+' ').includes(' '+word+' ')))return 'Zwrot pokrywa się z przyjętą lekcją.';
      if(cmd==='/tylko')return 'Tylko tym razem · '+await this.send(this.topic.title+' '+arg,false);
      if(cmd==='/przyklad'){
        this.pending={grant:{word,label}};
        return 'Użyć tylko „'+word+'” → '+show[label-1]+' do nauki kopii N+1 w tej sesji? Poprzednia próba zostanie usunięta.';
      }
      this.pending=await version(this.base,[...extra,{word,label}],this.api);
      return 'Propozycja dla wszystkich wyjazdów · „'+word+'” → '+show[label-1]+
        '.\n69/69 kontroli ONNX. Bez kolizji. Zamiast dopytania o pole · '+
        this.data.trips.slice(0,3).map(t=>t.title+' → '+arg).join(' · ')+
        '.\nZatwierdź lub zadaj kolejne pytanie, aby odrzucić propozycję.';
    }
    return 'Nieznane polecenie. Wpisz /pomoc.';
  }
  async send(text,compare=true) {
    let query=key(text.trim());
    if(text.length<=300&&printable(text)&&query.startsWith('/'))return this.command(query);
    await this.reject();
    this.reading=this.rating=this.source=null;
    const last=this.last;
    this.last=null;
    if (!query||text.length>300||!printable(text)||/[^a-z ,?!.]/.test(query)){
      this.topic=null;
      return 'Podaj jedno krótkie pytanie po polsku, bez liczb i dodatkowych poleceń.';
    }
    const follow=/^to samo,? ale o ([a-z]+)[?.!]?$/.exec(query);
    const previous=follow&&this.data.aliases.has(follow[1])?last:null;
    const r=readRequest(text,this.data.aliases,this.active.names,previous);
    this.reading=r;
    if(r.issue){this.topic=null;return r.issue;}
    if(r.topic)this.topic=r.topic;
    if(!this.topic)return 'O który wyjazd chodzi? Wybierz nazwę i powtórz pytanie.';
    const trip=this.topic;
    if(!r.phrase)return trip.title+'. Wybierz wyjazd, powrót, nocleg lub miejsce zbiórki.';
    const label=await classify(this.active,r.phrase,this.api);
    if(label&&!types[r.kind].includes(label)){this.topic=null;return messageFor[r.kind];}
    if(label&&!r.accepts(label))return trip.title+'. Chodzi o podróż do tego miasta czy z niego? Odpowiedz „wyjazd” albo „powrót”.';
    const comparison=compare?await this.watch(r,label):'';
    if(!label){
      this.unknown=r.phrase;
      return 'Nie znam zwrotu „'+r.fragment+'”. '+(r.suggestion?'Czy chodzi o '+show[r.suggestion-1]+'? ':'')+
        'Wybierz znaczenie i zdecyduj, czy je zapisać.'+comparison;
    }
    this.last=r.phrase;
    this.source=evidence(this.data,trip,label);
    const value=trip.values[label-1];
    return trip.title+' · '+show[label-1]+' · '+(value==='-'?'brak danych w planie':value)+
      '\nŹródło · '+this.file+' · wiersz '+trip.line+' · '+slots[label-1]+
      (words.includes(r.phrase)?'':'\nRozpoznanie · '+(previous?'poprzednia fraza ':'')+'„'+r.fragment+'” → '+slots[label-1])+comparison;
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
    return b;
  };
  function refresh() {
    $('c-topic').textContent=chat.topic?'Temat · '+chat.topic.title:'Rozmowa';
    $('c-trips').replaceChildren();
    if(chat.topic)$('c-city').value=chat.topic.title;
    for (const trip of chat.data.trips) button($('c-trips'),trip.title,trip.title,trip===chat.topic?'primary':'');
    $('c-learned').replaceChildren();
    $('c-count').textContent=chat.active.extra.length+' / '+(64-words.length)+' zwrotów · 69/69 kontroli ONNX';
    for (const item of chat.active.extra) {
      const row=document.createElement('div');
      row.className='between';
      row.append(item.word+' → '+show[item.label-1]);
      button(row,'Zapomnij','/zapomnij '+item.word,'link');
      $('c-learned').append(row);
    }
    $('c-back').disabled=!chat.active.extra.length;
    next.replaceChildren();
    $('c-read').hidden=!chat.reading;
    $('c-explain').textContent=chat.reading?.why??'';
    $('c-proof').textContent=chat.source??'';
    $('c-mode-label').hidden=!chat.unknown;
    $('c-challenge').hidden=!chat.candidate;
    $('c-review').hidden=!chat.rating;
    $('c-trial').textContent=chat.candidate?'Kopia N+1 · '+chat.candidate.extra.at(-1).word+' → '+
      show[chat.candidate.extra.at(-1).label-1]+'. '+chat.report():'';
    $('c-start').disabled=Boolean(chat.stats);
    $('c-budget').disabled=Boolean(chat.stats);
    $('c-stop').disabled=!chat.stats;
    if(chat.pending?.grant){
      button(next,'Zgoda na próbę','/zgoda','primary');
      button(next,'Pomiń','/nowa');
    } else if (chat.pending) {
      button(next,'Przyjmij zmianę','/przyjmij','primary');
      button(next,'Odrzuć i zmień temat','/nowa');
    } else if (chat.unknown) {
      slots.forEach((s,i)=>{
        const b=button(next,show[i],$('c-mode').value+' '+s,chat.reading.suggestion===i+1?'primary':'soft');
        b.disabled=!chat.reading.accepts(i+1);
      });
    } else {
      const title=chat.data.trips[0].title;
      const examples=chat.topic?['A skąd?','Kiedy powrót?','Nocleg?','Kiedy zwijamy obóz?']:
        [title+' wyjazd?',title+' nocleg?',title+' zawijamy?'];
      for (const q of examples) button(next,q,q);
    }
    log.scrollTop=log.scrollHeight;
  }
  async function speak(text,compare=true) {
    if (!text.trim()) return;
    await task(async ()=>{
      message(text,true);
      message(await chat.send(text,compare));
      if(!chat.unknown)$('c-mode').value='/ucz';
      refresh();
    });
    if (!$('czat').hidden) query.focus({preventScroll:true});
  }
  async function load(data,name) {
    await chat.load(data,name);
    log.replaceChildren();
    $('c-city').replaceChildren(...chat.data.trips.map(t=>new Option(t.title,t.title)));
    $('c-read').open=false;
    $('c-mode').value='/ucz';
    $('c-budget').value='3';
    query.value='';
    query.placeholder=chat.data.trips[0].title+' wyjazd?';
    $('c-source').textContent=name;
    message('Wybierz wyjazd lub zapytaj o niego jednym zdaniem. Spróbuj „'+
      chat.data.trips[0].title+' wyjazd?”, a potem „A skąd?”.\nAby nauczyć mnie słowa, zapytaj „'+chat.data.trips[0].title+' zawijamy?”.');
    refresh();
  }
  $('c-mode').onchange=refresh;
  $('c-start').onclick=()=>speak('/porownaj '+$('c-budget').value);
  $('c-stop').onclick=()=>speak('/porownaj stop');
  $('c-withdraw').onclick=()=>speak('/wycofaj');
  $('c-pick').onsubmit=e=>{
    e.preventDefault();
    void speak($('c-city').value+' '+$('c-field').value,false);
  };
  slots.forEach((s,i)=>button($('c-ratings'),show[i],'/ocen '+s));
  button($('c-ratings'),'Brak pola','/ocen brak');
  button($('c-ratings'),'Pomiń','/pomin','link');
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
