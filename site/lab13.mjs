import {catalog,download,run} from './catalog-engine.mjs';
import {assistantText,decode,encode,exampleNote,longest,parseDraft,printable,promptFor,
        providers,receiveText,requestFor,sample,warnings} from './lab13-core.mjs';

const $=id=>document.getElementById(id);
function element(tag,text) {
  const node=document.createElement(tag);
  if (text!==undefined) node.textContent=text;
  return node;
}
function say(id,text,mode='') {
  $(id).textContent=text;
  $(id).dataset.mode=mode;
}
function mobileFocus(node) {
  if (matchMedia('(max-width:765px)').matches) {
    node.focus({preventScroll:true});
    node.scrollIntoView({block:'start'});
  }
}

let profile=null, model=null, saved=null, working=false;
const done=new Set();

async function calculate(tasks,deadline) {
  const input=encode(tasks,deadline);
  if (!model) {
    const entry=(await catalog()).find(e=>e.id==='planning/shop.aim');
    if (!entry || entry.kind!=='plan') throw Error('Brak planisty w katalogu. Zaktualizuj aplikację.');
    const compiled=new Uint8Array(await (await download(entry)).arrayBuffer());
    model={entry,compiled};
  }
  const {outputs}=await run(model.entry,{input},{compiled:model.compiled});
  return decode(tasks,deadline,outputs);
}

function lock(value) {
  working=value;
  $('outcome').setAttribute('aria-busy',String(value));
  for (const n of document.querySelectorAll('.entry button,.entry input,#which,#probe,#retry,#use-draft'))
    n.disabled=value;
  $('add').disabled=value || $('items').childElementCount>=24;
}

function invalidate() {
  profile=null;
  done.clear();
  for (const id of ['result','retry','margin','manual-copy']) $(id).hidden=true;
  $('teams').replaceChildren();
  $('manual-copy').value='';
  for (const id of ['export-state','route']) say(id,'');
  say('message','Po zmianie listy kliknij „Podziel pracę”.');
}

function values() {
  return [...$('items').children].map(el=>{
    const [name,time]=el.querySelectorAll('input');
    return {name:name.value,minutes:time.value};
  });
}
function snapshot() {
  saved={rows:values(),deadline:$('deadline').value};
  $('undo').hidden=false;
}
function populate(rows,focusIndex) {
  invalidate();
  $('items').replaceChildren();
  if (!rows.length) rows=[{name:'',minutes:''}];
  for (const [i,row] of rows.entries()) {
    const holder=element('div');
    holder.className='task';
    const name=element('input'),time=element('input'),del=element('button');
    name.type=time.type='text';
    name.maxLength=64;
    name.autocomplete=time.autocomplete='off';
    name.spellcheck=false;
    name.placeholder='Zadanie '+(i+1);
    name.setAttribute('aria-label','Zadanie '+(i+1));
    name.value=row.name;
    time.inputMode='numeric';
    time.maxLength=3;
    time.placeholder='min';
    time.setAttribute('aria-label','Minuty zadania '+(i+1));
    time.value=row.minutes || '';
    del.type='button';
    del.setAttribute('aria-label','Usuń zadanie '+(i+1));
    del.title='Usuń zadanie';
    del.innerHTML='<svg><use href="#cross"/></svg>';
    del.onclick=()=>{
      snapshot();
      populate(values().filter((_,j)=>i!==j),Math.max(0,i-1));
    };
    holder.append(name,time,del);
    $('items').append(holder);
  }
  say('amount',rows.length+' / 24');
  $('add').disabled=rows.length>=24;
  if (focusIndex!==undefined) $('items').children[focusIndex].querySelector('input').focus();
}
function edit(e) {
  e.target.removeAttribute('aria-invalid');
  invalidate();
}
$('items').oninput=$('deadline').oninput=edit;
$('add').onclick=()=>{
  const rows=values();
  if (rows.length<24) populate([...rows,{name:'',minutes:''}],rows.length);
};
$('example').onclick=()=>{
  snapshot();
  $('deadline').value='25';
  populate(sample);
  plan();
};
$('empty').onclick=()=>{
  snapshot();
  $('deadline').value='';
  populate([],0);
};
$('undo').onclick=()=>{
  $('deadline').value=saved.deadline;
  populate(saved.rows);
  $('undo').hidden=true;
  saved=null;
};

function inputs() {
  let first;
  const mark=(node,bad)=> {
    if (bad) {
      node.setAttribute('aria-invalid','true');
      first??=node;
    } else node.removeAttribute('aria-invalid');
  };
  const tasks=values().map((row,i)=>{
    const [name,time]=$('items').children[i].querySelectorAll('input');
    mark(name,!row.name.trim());
    mark(time,!/^\d+$/.test(row.minutes)||+row.minutes<1||+row.minutes>255);
    return {name:row.name.trim(),minutes:+row.minutes};
  });
  const val=$('deadline').value;
  mark($('deadline'),val!=='' && (!/^\d+$/.test(val)||+val<1||+val>65534));
  if (first) {
    first.focus();
    throw Error(first===$('deadline')?'Wpisz limit 1–65 534 minut lub zostaw puste pole.':
      'Uzupełnij nazwy i czasy od 1 do 255 minut albo usuń puste zadanie.');
  }
  return {tasks,deadline:val===''?null:+val};
}

function progress() {
  if (!profile) return;
  say('progress','Gotowe '+done.size+' z '+profile.tasks.length);
  $('reset').disabled=!done.size;
  $('manual-copy').hidden=true;
  say('export-state','');
}
function render(tasks,deadline,answer) {
  profile={tasks,deadline,answer};
  $('result').hidden=false;
  say('message','');
  $('message').append(element('strong',answer.minutes+' min'),
    element('p',deadline===null?'Najkrótszy czas dla tej listy.':
      deadline===answer.minutes?'Dokładnie w limicie.':'Zapas do limitu: '+(deadline-answer.minutes)+' min.'));
  for (const [k,team] of answer.teams.entries()) {
    const block=element('div'), label='Osoba '+(k?'B':'A'), title=element('h3',label);
    title.append(element('span',answer.totals[k]+' min'));
    block.className='lane';
    const bar=element('progress');
    bar.max=answer.minutes;
    bar.value=answer.totals[k];
    bar.setAttribute('aria-label',label+' · czas pracy w minutach');
    block.append(title,bar);
    if (!team.length) block.append(element('p','Bez przydziału'));
    for (const i of team) {
      const row=element('label'),check=element('input');
      check.type='checkbox';
      check.onchange=()=>{
        if (check.checked) done.add(i);
        else done.delete(i);
        progress();
      };
      row.append(check,element('span',tasks[i].name),element('small',tasks[i].minutes+' min'));
      block.append(row);
    }
    $('teams').append(block);
  }
  progress();
}

const defaultHint='AIM sprawdzi, czy zmieścicie się w limicie po ponownym podziale całej listy.';
async function plan() {
  if (working) return;
  invalidate();
  let proposal;
  try {proposal=inputs();}
  catch (e) {say('message',e.message,'error');return;}
  const {tasks,deadline}=proposal;
  lock(true);
  say('message','Obliczam podział na tym urządzeniu…');
  try {
    const answer=await calculate(tasks,deadline);
    say('route','AIM · '+['brak','limit','LPT','korekta','model','dokładny'][answer.path]);
    if (answer.verdict===1) render(tasks,deadline,answer);
    else if (answer.verdict===2) {
      say('message','Nie zdążycie w '+deadline+' min. Zmień listę lub oblicz najkrótszy czas bez limitu.','error');
      $('retry').hidden=false;
    } else say('message','AIM nie potwierdził podziału. Nie pokazuję przypuszczeń.','error');
    if (deadline!==null && answer.verdict!==0) {
      $('margin').hidden=false;
      $('which').replaceChildren(...tasks.map((t,i)=>new Option((i+1)+'. '+t.name+' · '+t.minutes+' min',i)));
      say('sensitivity',defaultHint);
      $('which').onchange=()=>say('sensitivity',defaultHint);
      $('probe').onclick=async()=>{
        lock(true);
        const selected=+$('which').value;
        say('sensitivity','AIM sprawdza możliwe czasy…');
        try {
          const limit=await longest(tasks,selected,deadline,calculate);
          const delta=limit-tasks[selected].minutes;
          say('sensitivity',!limit?'Nawet 1 minuta to za dużo dla tej listy i limitu.':
            (limit===255?'Osiągalny pułap modelu: 255 min.':'Maksymalnie '+limit+' min. ')+
            (delta===0?' Bez zapasu.':delta<0?'Skróć o co najmniej '+(-delta)+' min.':'Zapas na to zadanie: '+delta+' min.')+
            ' Przydział może się zmienić.');
        } catch (e) {say('sensitivity',e.message,'error');}
        finally {lock(false);}
      };
    }
  } catch (e) {say('message',e.message,'error');}
  finally {lock(false);}
}
$('plan').onclick=async()=>{
  await plan();
  if (!document.activeElement?.hasAttribute('aria-invalid')) mobileFocus($('message'));
};
$('deadline').onkeydown=e=>{if (e.key==='Enter') $('plan').click();};
$('retry').onclick=()=>{$('deadline').value='';plan();};
$('reset').onclick=()=>{
  done.clear();
  for (const c of $('teams').querySelectorAll('input')) c.checked=false;
  progress();
};
function planText() {return printable(profile.tasks,profile.answer,done,profile.deadline);}
$('save').onclick=()=>{
  const link=element('a');
  link.href=URL.createObjectURL(new Blob([planText()],{type:'text/plain;charset=utf-8'}));
  link.download='duet.txt';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),10000);
};
$('copy').onclick=async()=>{
  const value=planText(),previous=profile;
  try {
    await navigator.clipboard.writeText(value);
    if (profile===previous) say('export-state','Plan skopiowany do schowka.');
  } catch {
    if (profile!==previous) return;
    $('manual-copy').value=value;
    $('manual-copy').hidden=false;
    $('manual-copy').select();
    say('export-state','Skopiuj zaznaczony tekst ręcznie.');
  }
};

let draft=null,active=null;
const bridge=location.hostname==='127.0.0.1' && location.pathname==='/duet/lab13.html';
let gpu=null;
function resetDraft() {
  $('use-draft').hidden=true;
  $('draft-list').replaceChildren();
  draft=null;
  say('draft-note','Porównaj każdą nazwę i czas z notatką.');
}
function changedNote() {
  resetDraft();
  $('raw').value='';
  $('command').value='';
  $('prompt-view').hidden=true;
  say('ask-state','');
}
$('note').oninput=changedNote;
$('raw').oninput=resetDraft;
$('sample-note').onclick=()=>{$('note').value=exampleNote;changedNote();};
for (const [key,p] of Object.entries(providers)) $('provider').add(new Option(p.title,key));
function updateProvider() {
  const key=$('provider').value,managed=key==='managed';
  $('processor').hidden=!managed;
  const blocked=managed && $('device').value==='gpu' && !gpu;
  $('ask').disabled=blocked;
  say('where',managed?'llama.cpp · nowy proces na 127.0.0.1':providers[key].url);
  say('device-state',!managed?'Urządzenie wybiera zewnętrzny serwer. Aby wskazać CPU lub GPU w Duecie, włącz lokalny tryb z plikiem GGUF zgodnie z instrukcją.':
    blocked?'Nie wykryto GPU obsługiwanego przez llama.cpp. Wybierz CPU ręcznie.':
    $('device').value==='gpu'?'Wybrane GPU: '+gpu+'. Sprawdzę potwierdzenie przeniesienia warstw.':
    'Qwen wystartuje na CPU z wyłączonym przenoszeniem obliczeń na GPU.',blocked?'error':'');
  say('ask-state','');
}
$('provider').onchange=$('device').onchange=updateProvider;
$('provider').onchange();
if (bridge) {
  $('provider').disabled=$('ask').disabled=true;
  try {
    const config=await (await fetch('./lab13-ready',{cache:'no-store',redirect:'error'})).json();
    if (config.managed===true) {
      gpu=config.gpu;
      $('provider').add(new Option('Qwen · własny plik GGUF','managed'),0);
      $('provider').value='managed';
    }
  } catch { /* Without a local launcher, use external servers or paste. */ }
  $('provider').disabled=false;
  updateProvider();
}
$('prompt').onclick=()=>{
  try {
    $('command').value=promptFor($('note').value);
    $('prompt-view').hidden=false;
    $('command').select();
    say('ask-state','Skopiuj zaznaczony tekst. Odpowiedź wklej do pola JSON.');
  } catch (e) {say('ask-state',e.message,'error');}
};
function review() {
  resetDraft();
  try {
    draft=parseDraft($('raw').value);
    for (const t of draft) $('draft-list').append(element('li',t.name+' · '+(t.minutes?t.minutes+' min':'brak czasu')));
    const notes=warnings($('note').value,draft);
    say('draft-note',[...notes,'Porównaj nazwy i czasy. Zastąpienie listy wyzeruje postęp.'].join(' '),notes.length?'warning':'');
    $('use-draft').hidden=false;
  } catch (e) {say('draft-note',e.message,'warning');}
}
$('review').onclick=review;
$('use-draft').onclick=()=>{
  if (!draft || working) return;
  snapshot();
  populate(draft);
  $('assistant').open=false;
  $('items').querySelector('input').focus();
};
$('ask').onclick=async()=>{
  if (active) return;
  const managed=$('provider').value==='managed';
  const mode=managed?$('device').value:undefined;
  const key=managed?'llama':$('provider').value;
  let request;
  try {request=requestFor(key,$('note').value);}
  catch (e) {say('ask-state',e.message,'error');return;}
  const controls=['ask','raw','review','note','provider','device','sample-note','prompt'];
  for (const id of controls) $(id).disabled=true;
  resetDraft();
  $('raw').value='';
  $('cancel').hidden=false;
  active=new AbortController();
  const timer=setTimeout(()=>active?.abort('timeout'),60000);
  say('ask-state','Czekam na Qwen na tym urządzeniu…');
  try {
    // Loopback only. No account data, no redirect, no external fallback.
    const headers={'Content-Type':'application/json'};
    if (bridge) headers['X-Duet-Request']='1';
    const response=await fetch(bridge?'./lab13-local':request.url,{method:'POST',headers,
      body:JSON.stringify(bridge?{key,note:$('note').value,mode}:request.body),credentials:'omit',cache:'no-store',redirect:'error',
      referrerPolicy:'no-referrer',signal:active.signal});
    const used=response.headers.get('X-Duet-Device'),layers=response.headers.get('X-Duet-Layers');
    if (mode==='gpu' && (!response.ok || used!==gpu || !/^[1-9]\d*\/\d+$/.test(layers||'')))
      throw Error('Brak potwierdzenia pracy GPU. Sprawdź środowisko lub wybierz CPU ręcznie.');
    if (mode==='cpu' && (!response.ok || used!=='CPU' || layers!=='0'))
      throw Error('Nie udało się potwierdzić pracy na CPU. Sprawdź plik GGUF i wersję llama.cpp.');
    const result=assistantText(key,JSON.parse(await receiveText(response)));
    if (active.signal.aborted) throw Error('Przerwano odczyt.');
    if (result.length>8192) throw Error('Za długa odpowiedź. Skróć notatkę.');
    $('raw').value=result;
    const device=managed?(mode==='gpu'?used+' · warstwy na GPU '+layers:'CPU'):'Lokalny serwer';
    say('ask-state',device+'. Sprawdź propozycję.');
    review();
  } catch (e) {
    say('ask-state',active.signal.aborted?(active.signal.reason==='timeout'?
      'Upłynęło 60 sekund. Skróć notatkę lub wklej odpowiedź ręcznie.':'Anulowano oczekiwanie.'):
      e instanceof TypeError || e instanceof SyntaxError?
        'Brak połączenia z lokalnym Qwen. Sprawdź port i uprawnienia przeglądarki lub użyj opcji „Pokaż polecenie”.':e.message,'error');
  } finally {
    clearTimeout(timer);
    active=null;
    for (const id of controls) $(id).disabled=false;
    $('cancel').hidden=true;
  }
};
$('cancel').onclick=()=>active?.abort('cancel');

populate(sample);
plan();
