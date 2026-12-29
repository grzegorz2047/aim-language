const $=id=>document.getElementById(id);
const labels={current:'Obecna',proposed:'Nowa',months:'Miesiące',activation:'Aktywacja',router:'Router',monthly:'Częstotliwość'};
const sample=$('query').value;
const example=[$('status').textContent,$('summary').textContent];
const headings={SURE:'Wynik porównania',SPLIT:'Wynik zależy od ceny routera',VARIANTS:'Oba warianty',ASK:'Potrzebna jeszcze jedna informacja',
  INCOMPLETE:'Brakuje danych',CONFLICT:'Sprzeczne dane',REVIEW:'Sprawdź odczytane dane',REFUSE:'Nie udało się odczytać danych',CLEARED:'Rozmowa wyczyszczona'};
const buttons=['compare','sample','ask','correct','unknown','read','confirm',...Object.keys(labels),'doc','query'];
let worker,busy=false,timer;
function ready() {
  clearTimeout(timer);
  busy=false;
  for (const name of buttons) $(name).disabled=false;
}
function clear() {
  $('summary').textContent='';
  $('proof').hidden=$('confirm').hidden=true;
  $('evidence').replaceChildren();
  $('math').textContent='';
}
function status(state,text) {
  $('status').textContent=text;
  $('status').dataset.state=state;
}
function bubble(text,me=false) {
  const item=document.createElement('p');
  if (me) item.className='me';
  item.textContent=text;
  $('dialog').append(item);
  $('dialog').scrollTop=$('dialog').scrollHeight;
}
function show(data) {
  ready();
  if (data.error) return status('error',data.error);
  const r=data.response;
  status('done',headings[r.status]||'Odpowiedź');
  $('summary').textContent=r.message;
  bubble(r.message);
  if (!['REFUSE','CONFLICT','REVIEW'].includes(r.status)) {
    for (const key of Object.keys(labels)) {
      const value=r.values[key];
      $(key).value=value==null?'':(['months','monthly'].includes(key)?String(value):(value/100).toFixed(2).replace('.',','));
    }
  }
  $('confirm').hidden=r.status!=='REVIEW';
  const proof=r.pending_evidence||r.evidence;
  for (const [field,p] of Object.entries(proof)) {
    const item=document.createElement('p');
    item.textContent=(labels[field]||field)+' · „'+p.quote+'” · '+p.document+', wiersz '+p.line+', bajty ['+p.start+', '+p.end+')';
    $('evidence').append(item);
  }
  $('proof').hidden=!$('evidence').childElementCount && !r.why;
  $('proof').open=r.status==='REVIEW';
  if (r.why) $('math').textContent='Kwoty w groszach\n'+JSON.stringify(r.why,null,2);
}
function terminate() {
  worker?.terminate();
  worker=null;
  ready();
}
function request(kind,payload) {
  if (busy) return;
  busy=true;
  clear();
  for (const name of buttons) $(name).disabled=true;
  bubble(kind==='ask'?payload:kind==='document'?'Odczytaj dokument':'Porównaj dane z formularza',true);
  status('working',worker?'Sprawdzam warianty…':'Uruchamiam obliczenia lokalne…');
  const fail=()=>{terminate();status('error','Przerwano sesję. Sprawdź połączenie lub pakiet offline.');};
  timer=setTimeout(fail,90000);
  try {
    worker??=new Worker('./compiler-worker.mjs',{type:'module'});
    worker.onmessage=e=>show(e.data);
    worker.onerror=worker.onmessageerror=fail;
    worker.postMessage({offer:[kind,payload]});
  } catch {fail();}
}
function cents(value) {
  if (!/^\d{1,3}([.,]\d{1,2})?$/.test(value)) throw Error('Podaj kwotę w złotych z maksymalnie dwoma miejscami po przecinku.');
  const [whole,fraction='']=value.split(/[.,]/);
  return Number(whole)*100+Number(fraction.padEnd(2,'0'));
}
$('form').onsubmit=e=>{
  e.preventDefault();
  try {
    const values={};
    for (const k of Object.keys(labels)) {
      const value=$(k).value.trim();
      values[k]=!value?null:['months','monthly'].includes(k)?Number(value):cents(value);
    }
    request('form',values);
  } catch(error) { clear();status('error',error.message); }
};
$('form').oninput=()=>{clear();status('idle','Wartości się zmieniły. Porównaj ponownie.');};
$('sample').onclick=()=>{$('form').reset();$('query').value=sample;clear();status('idle',example[0]);$('summary').textContent=example[1];};
$('ask').onclick=()=>{const q=$('query').value.trim();if (q) {request('ask',q);$('query').value='';}};
$('correct').onclick=()=>{$('query').value='Poprawka, w nowej jest 69 zł, a router płatny co miesiąc.';$('query').focus();};
$('unknown').onclick=()=>request('ask','Nie wiem, zostaw oba warianty.');
$('read').onclick=()=>request('document',$('doc').value);
$('doc').oninput=()=>{$('confirm').hidden=true;};
$('confirm').onclick=()=>request('ask','potwierdzam');
$('reset').onclick=()=>{
  terminate();
  $('dialog').replaceChildren();
  for (const id of [...Object.keys(labels),'query','doc']) $(id).value='';
  clear();
  status('idle','Sesja wyczyszczona. Zacznij nowe porównanie.');
};
