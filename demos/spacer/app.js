'use strict';
const apps=__APPS__;
const $=id=>document.getElementById(id);
const set=(id,text)=>{$(id).textContent=text};
const hour=3600000;
const clock=new Intl.DateTimeFormat('pl-PL',{timeZone:'Europe/Warsaw',hour:'2-digit',minute:'2-digit',hourCycle:'h23'});
const day=new Intl.DateTimeFormat('pl-PL',{timeZone:'Europe/Warsaw',day:'numeric',month:'long',year:'numeric'});
let which=0;

function check(ok){if(!ok)throw Error('Niepoprawne dane lub wynik.')}
function run(binary, input){
  check(binary.input===input.length);
  const bytes=Uint8Array.from(atob(binary.data),c=>c.charCodeAt(0));
  const engine=new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  const memory=new Uint8Array(engine.memory.buffer);
  memory.set(input);
  const size=engine.run();
  check(size>0 && size<=binary.output);
  return memory.slice(binary.at,binary.at+size);
}
function get(data,path){
  for(const key of path.slice(1).split('/')){
    check(data!==null && typeof data==='object' && Object.hasOwn(data,key));
    data=data[key];
  }
  return data;
}
function validate(app,item,data,live){
  for(const [path,expected] of Object.entries({...app.expect,...item.expect})){
    const value=get(data,path);
    if(typeof expected==='object'){
      const x=coordinate(value);
      check(x!==null && x>=expected.min && x<=expected.max);
    }else check(value===expected);
  }
  const input=[];
  for(const f of app.fields){
    const value=get(data,f.path);
    if(f.shape.length)check(Array.isArray(value) && value.length===f.shape[0]);
    for(const n of f.shape.length?value:[value]){
      check(Number.isInteger(n) && n>=f.min && n<=f.max);
      input.push(n);
    }
  }
  if(app.freshness.format==='iso'){
    const value=get(data,app.freshness.path);
    check(typeof value==='string' && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,9})?$/.test(value));
    const local=Date.parse(value.slice(0,19)+'Z');
    check(new Date(local).toISOString().slice(0,19)===value.slice(0,19));
    check(input[0]===new Date(local).getUTCHours() && input[1]===new Date(local).getUTCMinutes());
    const age=Date.now()-local+app.freshness.offset_minutes*60000;
    if(live)check(age>=-1000*(app.freshness.max_future_s||0) && age<=app.freshness.max_age_s*1000);
  }
  let times=[];
  if(app.timeline){
    const raw=get(data,app.timeline.path);
    check(Array.isArray(raw) && raw.length===app.timeline.points);
    times=raw.map(s=>{
      check(typeof s==='string' && /^\d{4}-\d\d-\d\dT\d\d:00$/.test(s));
      const n=Date.parse(s+'Z');
      check(new Date(n).toISOString().slice(0,16)===s);
      return n;
    });
    check(times.every((n,i)=>n===times[0]+i*hour));
    if(live)check(times[0]===Math.floor(Date.now()/hour)*hour);
  }
  return {input,times};
}
async function download(app,item){
  const stop=new AbortController();
  const timer=setTimeout(()=>stop.abort(),app.timeout*1000);
  try{
    const response=await fetch(item.url,{credentials:'omit',cache:'no-store',redirect:'error',
      referrerPolicy:'no-referrer',signal:stop.signal,headers:{Accept:'application/json'}});
    check(response.status===200 && /^application\/json(?:\s*;\s*charset="?utf-?8"?)?$/i.test(response.headers.get('Content-Type')));
    const reader=response.body.getReader();
    const buf=new Uint8Array(app.limit);
    let at=0;
    while(true){
      const {value,done}=await reader.read();
      if(done)break;
      check(at+value.length<=app.limit);
      buf.set(value,at);
      at+=value.length;
    }
    return parseResponse(new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(buf.subarray(0,at)));
  }finally{clearTimeout(timer);stop.abort()}
}
function reset(mode,info){
  $('results').dataset.mode=mode;
  set('status',info);
  for(const id of ['answer','context','rule','bars','trace'])set(id,'');
}
function plan(){
  const app=apps[which], item=app.items[$('city').selectedIndex];
  const code=run(app.request,[item.city]);
  check(code.length===1 && code[0]===1);
  return {app,item};
}
function preview(){
  $('live').disabled=true;
  try{
    const {item}=plan();
    set('url','GET '+item.url);
    set('notice',which?'Pobranie wyśle do TimeAPI nazwę strefy Asia/Tokyo.':'Pobranie wyśle do Open-Meteo współrzędne centrum miasta ('+item.label+') i zakres prognozy.');
    $('live').disabled=false;
    reset('preview','Wybierz pobranie danych lub zobacz przykład.');
  }catch{reset('error','Nie udało się uruchomić programu AIM w WebAssembly.')}
}
function draw(times,input,answer,live){
  const [k,worst]=answer;
  check(answer.length===2 && k>=1 && k<=5 && worst<=100);
  const span=i=>clock.format(times[i])+'–'+clock.format(times[i+2]);
  const date=day.format(times[k]);
  const until=day.format(times[k+2]);
  set('answer',span(k)+' · '+worst+'%');
  set('context',(!live?'Przykładowy dzień':date===until?date:date+' → '+until)+' · czas w Polsce. W kolejnych godzinach '+input[k+1]+'% i '+input[k+2]+'%.');
  for(let i=1;i<=5;i++){
    const row=document.createElement('div'), label=document.createElement('span');
    const bar=document.createElement('progress'), n=document.createElement('b');
    row.className='bar'+(k===i?' chosen':'');
    label.textContent=span(i);
    bar.max=100;bar.value=Math.max(input[i+1],input[i+2]);
    bar.setAttribute('aria-label',(i===k?'Wybrano ':'')+label.textContent);
    n.textContent=bar.value+'%';
    row.append(label,bar,n);$('bars').append(row);
  }
  set('rule','Każdy pasek pokazuje większą z dwóch godzinowych szans opadu. Łączna szansa opadu podczas spaceru może być inna. Wygrywa najmniejsza wartość, przy remisie wcześniejsza pora. Uwzględniamy także noc.');
}
async function calculate(live){
  const controls=['city','live','demo','walk','call'];
  for(const id of controls)$(id).disabled=true;
  reset('pending',live?'Pobieranie danych…':'Obliczanie przykładu…');
  try{
    const {app,item}=plan();
    const data=live?await download(app,item):app.fixture;
    const {input,times}=validate(app,item,data,live);
    const answer=run(app.response,input);
    if(!live)check(String(answer)===String(app.example));
    reset(live?'live':'demo',(live?'Pobrano o '+clock.format(Date.now())+' czasu polskiego':'Przykład na wymyślonych danych')+' · '+item.label);
    if(app.timeline)draw(times,input,answer,live);
    else{
      set('answer',new TextDecoder('utf-8',{fatal:true}).decode(answer));
      set('context','Zakładamy codzienną dostępność od 09:00 do 18:00 w Tokio. Ostatnia pełna minuta na rozpoczęcie rozmowy to 17:44.');
    }
    set('trace','miasto = '+item.city+' → PROPOSE → ['+input.join(', ')+'] → ['+answer.join(', ')+']'+
      (times.length?' · początek UTC '+new Date(times[answer[0]]).toISOString().slice(0,16):' · UTF-8'));
  }catch{
    reset('error',live?'Brak sprawdzonych danych. Sprawdź połączenie i zegar lub zobacz przykład.':'Nie udało się uruchomić przykładu w WebAssembly.');
  }finally{
    for(const id of controls)$(id).disabled=false;
    $('city').disabled=apps[which].items.length===1;
  }
}
function select(index){
  which=index;
  for(const [i,name] of ['walk','call'].entries())$(name).setAttribute('aria-pressed',String(i===index));
  $('meteo').hidden=!!which;$('tokyo').hidden=!which;
  set('title',which?'Zadzwonić do Tokio?':'Kiedy na spacer?');
  set('lead',which?'Sprawdź, czy w godzinach 09:00–18:00 czasu lokalnego zostało jeszcze 15 minut na rozmowę.':'Porównaj pięć pór wyjścia na dwie godziny. AIM wybierze tę z najmniejszym ryzykiem opadu w gorszej godzinie.');
  set('live',which?'Pobierz czas':'Pobierz prognozę');
  $('city').replaceChildren(...apps[index].items.map(t=>new Option(t.label)));
  $('city').disabled=apps[index].items.length===1;
  preview();
  calculate(false);
}
$('walk').onclick=()=>select(0);
$('call').onclick=()=>select(1);
$('demo').onclick=()=>{$('city').selectedIndex=0;preview();calculate(false)};
$('live').onclick=()=>calculate(true);
$('city').onchange=preview;
select(0);
