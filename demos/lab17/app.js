'use strict';
const binary=__WASM__;
const $=id=>document.getElementById(id);
const make=(tag,text='',cls='')=>{
  const el=document.createElement(tag);el.className=cls;el.textContent=text;return el;
};
const pageSize=12;
let search,info=null,index=null,active=null,controller=null,preview=null,objectURL='',clip=null;
let events=[],ordered=[],applied=null,currentPage=0,selected=new Set();
const fixed=(n,k=2)=>n.toFixed(k).replace('.',',');
function stamp(seconds,precise=true) {
  const ms=Math.round(seconds*1000),pad=n=>String(n).padStart(2,'0');
  const time=pad(Math.floor(ms/3600000))+':'+pad(Math.floor(ms/60000)%60)+':'+pad(Math.floor(ms/1000)%60);
  return time+(precise?','+String(ms%1000).padStart(3,'0'):'');
}
function alertText(text) {
  $('error').textContent=text;
  $('error').hidden=!text;
}
function values() {
  return {db:$('db').valueAsNumber,minimum:$('minimum').valueAsNumber,bridge:$('bridge').valueAsNumber,
    rms:$('mode').value==='rms'};
}
function parameterText(opts) {
  return (opts.rms?'RMS':'Szczyt')+' · '+opts.db+' dBFS · min. '+opts.minimum+' ms · przerwy do '+opts.bridge+' ms';
}
function changed() {
  const opts=values();
  $('db-value').textContent=opts.db+' dBFS';
  const pending=index&&JSON.stringify(opts)!==JSON.stringify(applied);
  $('pending').textContent=pending?'Ustawienia zmienione. Kliknij „Przelicz zdarzenia”. Dotychczasowa lista zachowuje poprzednie ustawienia.':'';
  $('go').disabled=!pending;
}
function defaults() {
  $('db').value='-32';$('mode').value='peak';$('minimum').value='100';$('bridge').value='200';
  changed();
}
function download(blob,name) {
  const a=make('a');
  a.href=URL.createObjectURL(blob);a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
}
function exportMarks(labels) {
  const list=events.filter(e=>!selected.size||selected.has(e.id));
  if(!list.length)return;
  const rows=labels?[]:['\uFEFFid;poczatek_s;koniec_s;czas_s;szczyt_dbfs'];
  for(const e of list) {
    const a=e.start/info.hz,b=e.end/info.hz;
    rows.push(labels?[a.toFixed(6),b.toFixed(6),'Zdarzenie '+e.id].join('\t'):
      [e.id,fixed(a,6),fixed(b,6),fixed(b-a,6),e.peak].join(';'));
  }
  download(new Blob([rows.join('\r\n')+'\r\n'],{type:(labels?'text/plain':'text/csv')+';charset=utf-8'}),
    labels?'zdarzenia-audacity.txt':'zdarzenia.csv');
}
function paint() {
  if(!index)return;
  const canvas=$('wave'),ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
  ctx.fillStyle='#111b2b';ctx.fillRect(0,0,w,h);
  ctx.fillStyle='#202e42';
  for(let i=1;i<20;i++)ctx.fillRect(i*w/20,0,2,h);
  const x=n=>w*n/info.frames;
  const peak=index.preview,inside=new Uint8Array(peak.length);
  for(const e of events) {
    const a=x(e.start),len=Math.max(3,x(e.end-e.start));
    ctx.fillStyle='#28584f';ctx.fillRect(a,0,len,h);
    inside.fill(1,Math.floor(a/4),Math.ceil((a+len)/4));
  }
  for(let i=0;i<peak.length;i++) {
    const height=2+Math.round((peak[i]/100)**2*95);
    ctx.fillStyle=inside[i]?'#79edcd':'#8aa3bd';
    ctx.fillRect(i*4,h/2-height,3,2*height);
  }
  if(active) {
    const a=x(active.first),b=x(active.after);
    ctx.fillStyle='#ffcc7b30';ctx.fillRect(a,0,b-a,h);
    ctx.fillStyle='#ffcc7b';ctx.fillRect(a,0,3,h);ctx.fillRect(b-3,0,3,h);
  }
}
function overview() {
  const peak=new Uint8Array($('wave').width/4);
  for(let i=0;i<index.peaks.length;i++) {
    const col=Math.floor(i*peak.length/index.peaks.length);
    if(index.peaks[i]>peak[col])peak[col]=index.peaks[i];
  }
  index.preview=peak;
  $('times').replaceChildren(...Array.from({length:5},(_,i)=>make('span',stamp(info.seconds*i/4,false))));
  paint();
}
function stopPreview() {
  preview?.abort();preview=null;
  $('player').pause();$('player').removeAttribute('src');$('player').load();
  if(objectURL)URL.revokeObjectURL(objectURL);
  objectURL='';clip=null;active=null;
  $('playback').hidden=true;
  for(const el of document.querySelectorAll('.hit[data-active=true]'))el.dataset.active='false';
  paint();
}
async function play(event,from,autoplay=true) {
  stopPreview();
  const ctrl=preview=new AbortController();
  const hz=info.hz,begin=Math.max(0,event.start-hz),limit=Math.min(info.frames,event.end+hz);
  const first=Math.max(begin,Math.min(limit-1,from??begin));
  const after=Math.min(limit,first+CLIP_SECONDS*hz);
  active={event,first,after,begin,limit};
  $('playback').hidden=false;
  $('play-note').textContent='Przygotowuję fragment…';
  $('now').textContent=event.id?'Zdarzenie '+event.id:'Fragment z osi czasu';
  $('clip-time').textContent=stamp(first/hz)+' – '+stamp(after/hz);
  $('earlier').disabled=first===begin;
  $('later').disabled=after===limit;
  $('strong').hidden=!event.id||limit-begin<=CLIP_SECONDS*hz;
  $('download').disabled=true;
  $('hit'+event.id)?.setAttribute('data-active','true');
  paint();
  if($('playback').getBoundingClientRect().top<0||$('playback').getBoundingClientRect().bottom>innerHeight)
    $('playback').scrollIntoView({block:'start'});
  try {
    const wav=await fragment(info,first,after,ctrl.signal);
    guard(ctrl.signal);
    clip=wav;
    objectURL=URL.createObjectURL(clip);
    $('player').src=objectURL;
    $('download').disabled=false;
    $('play-note').textContent='';
    if(autoplay) {
      try {await $('player').play();}
      catch {if(!ctrl.signal.aborted)$('play-note').textContent='Uruchom odtwarzanie w odtwarzaczu lub zapisz fragment WAV.';}
    }
  } catch {
    if(!ctrl.signal.aborted)$('play-note').textContent='Nie można odczytać tego fragmentu. Sprawdź dostęp do oryginalnego pliku.';
  }
}
function scope() {
  $('scope').textContent='Do eksportu · '+(selected.size||events.length)+' z '+events.length;
  $('uncheck').hidden=!selected.size;
}
function drawRows() {
  $('rows').replaceChildren();
  for(const e of ordered.slice(currentPage*pageSize,(currentPage+1)*pageSize)) {
    const row=make('div','','hit'),mark=make('input'),times=make('div','','times'),stats=make('div','','stats');
    row.id='hit'+e.id;
    row.dataset.active=String(active?.event===e);
    const begin=stamp(e.start/info.hz),end=stamp(e.end/info.hz);
    mark.type='checkbox';mark.checked=selected.has(e.id);
    mark.setAttribute('aria-label','Zaznacz zdarzenie '+e.id+' od '+begin);
    mark.onchange=()=>{if(mark.checked)selected.add(e.id);else selected.delete(e.id);scope();};
    times.append(make('b',begin),make('span','–'),make('span',end));
    stats.append(make('span',fixed((e.end-e.start)/info.hz)+' s'),make('strong',e.peak+' dBFS'));
    const btn=make('button','Odsłuchaj','play');
    btn.setAttribute('aria-label','Odsłuchaj zdarzenie '+e.id+' od '+begin);
    btn.onclick=()=>play(e);
    row.append(mark,make('span',String(e.id).padStart(2,'0'),'num'),times,stats,btn);
    $('rows').append(row);
  }
  const pages=Math.ceil(events.length/pageSize);
  $('pages').hidden=pages<=1;
  $('page').textContent='Strona '+(currentPage+1)+' z '+pages;
  $('prev').disabled=currentPage===0;
  $('next').disabled=currentPage>=pages-1;
  scope();
}
function sortRows() {
  ordered=events.slice();
  if($('sort').value==='peak')ordered.sort((a,b)=>b.peak-a.peak);
  if($('sort').value==='duration')ordered.sort((a,b)=>(b.end-b.start)-(a.end-a.start));
  currentPage=0;
  drawRows();
}
function show() {
  $('overview').hidden=!index;
  $('clear').disabled=!info;
  $('filename').textContent=info?.file.name||'Wybierz nagranie';
  $('meta').textContent=info?[stamp(info.seconds),info.hz+' Hz',info.channels===2?'stereo':'mono',
    info.float?'float32':'PCM '+info.bits+' bit'].join('   ·   '):'';
  $('found').textContent=applied?'Zdarzenia · '+events.length:index?'Dopasuj parametry':'Brak pliku';
  $('applied').textContent=applied?parameterText(applied):'';
  $('hits').hidden=$('sort').hidden=!events.length;
  let hint='';
  if(applied&&!events.length) {
    const max=Math.max(...index.preview);
    hint=!max?'Nagranie zawiera wyłącznie ciszę.':
      'Brak pasujących zdarzeń. Szczyt nagrania to '+(max-100)+' dBFS. Przesuń próg w lewo, skróć minimum lub wybierz pomiar szczytu.';
  } else if(events.length===1&&events[0].end-events[0].start>=.9*info.frames) {
    hint='Dźwięk zajmuje prawie całe nagranie. Podnieś próg bliżej zera lub wybierz RMS, żeby oddzielić zdarzenia od szumu.';
  }
  $('advice').textContent=hint;
  changed();sortRows();paint();
}
function clearData() {
  stopPreview();
  info=null;index=null;events=[];applied=null;ordered=[];selected.clear();
  $('wave').getContext('2d').clearRect(0,0,$('wave').width,$('wave').height);
}
function busy(on) {
  $('options').disabled=on||!index;
  for(const id of ['demo','open','clear'])$(id).disabled=on;
  $('loading').hidden=!on;
  $('results').hidden=on;
  $('overview').hidden=on||!index;
}
function progress(label,n) {
  const value=Math.floor(n*100);
  $('load').value=value;
  $('stage').textContent=label+' · '+value+'%';
}
async function processFile(file,example=false) {
  if(controller)return;
  if(!file&&!index)return;
  if(selected.size&&!confirm('Usunąć zaznaczenia i ponownie wyznaczyć zdarzenia?'))return;
  const ctrl=controller=new AbortController();
  let analyzing=!!file;
  stopPreview();
  busy(true);alertText('');
  try {
    if(file) {
      progress('Czytam nagłówek',0);
      const next=await openWave(file,ctrl.signal);
      guard(ctrl.signal);
      clearData();
      if(example)defaults();
      $('filename').textContent=file.name;
      $('meta').textContent=stamp(next.seconds)+' · czytanie blokami do 1 MiB';
      const levels=await analyze(next,n=>progress('Czytam nagranie',n),ctrl.signal);
      guard(ctrl.signal);
      info=next;index=levels;
      overview();
    }
    analyzing=false;
    progress('AIM szuka zdarzeń',0);
    const opts=values();
    const result=await search(info,index,opts,n=>progress('AIM szuka zdarzeń',n),ctrl.signal);
    guard(ctrl.signal);
    events=result;applied=opts;selected.clear();
  } catch(err) {
    if(err.name==='AbortError')alertText('Przerwano. '+(index?'Możesz ponownie przeliczyć zdarzenia.':'Wybierz plik ponownie.'));
    else alertText((analyzing?'Nie udało się otworzyć. ':'')+(err.name==='Error'?err.message:'Sprawdź odczyt pliku WAV.'));
  } finally {
    controller=null;busy(false);show();
  }
}
$('wave').onclick=ev=>{
  if(!info||!index||controller)return;
  const rect=$('wave').getBoundingClientRect();
  const frame=Math.floor((ev.clientX-rect.left)*info.frames/rect.width);
  const tolerance=info.frames*3/rect.width;
  const event=events.find(e=>e.start<=frame&&frame<e.end)??
    events.find(e=>Math.abs(e.start-frame)<tolerance);
  if(event&&event.end-event.start<=CLIP_SECONDS*info.hz)play(event);
  else play({id:0,start:0,end:info.frames},Math.max(0,frame-info.hz));
};
$('stop').onclick=stopPreview;
$('earlier').onclick=()=>play(active.event,active.first-CLIP_SECONDS*info.hz);
$('later').onclick=()=>play(active.event,active.after);
$('strong').onclick=()=>play(active.event,active.event.strongest-info.hz);
$('jump').onclick=()=>{$('results').focus();$('results').scrollIntoView();};
$('download').onclick=()=>{if(clip)download(clip,'fragment-'+active.first+'-probka.wav');};
$('csv').onclick=()=>exportMarks(false);
$('labels').onclick=()=>exportMarks(true);
$('uncheck').onclick=()=>{selected.clear();drawRows();};
$('prev').onclick=()=>{currentPage--;drawRows();$('results').focus();};
$('next').onclick=()=>{currentPage++;drawRows();$('results').focus();};
$('sort').onchange=sortRows;
$('go').onclick=()=>processFile(null);
$('options').oninput=changed;
$('mode').onchange=changed;
$('reset').onclick=defaults;
$('open').onclick=()=>$('upload').click();
$('upload').onchange=()=>{
  const file=$('upload').files[0];
  $('upload').value='';
  if(file)processFile(file);
};
$('demo').onclick=()=>processFile(demo(),true);
$('cancel').onclick=()=>controller?.abort();
$('clear').onclick=()=>{
  if(selected.size&&!confirm('Zamknąć plik i usunąć zaznaczenia?'))return;
  clearData();alertText('');busy(false);show();
};
$('about').onclick=()=>$('help').showModal();
$('close').onclick=$('understand').onclick=()=>$('help').close();
document.ondragover=e=>{e.preventDefault();document.body.classList.add('drag');};
document.ondragleave=()=>document.body.classList.remove('drag');
document.ondrop=e=>{
  e.preventDefault();document.body.classList.remove('drag');
  if(!$('open').disabled&&e.dataTransfer.files.length===1)processFile(e.dataTransfer.files[0]);
  else if(!$('open').disabled)alertText('Upuść jeden plik WAV.');
};
try {
  search=detector(binary);
  $('workspace').hidden=false;
  processFile(demo(),true);
} catch {
  alertText('Nie można uruchomić programu AIM. Otwórz oryginalny plik w przeglądarce z obsługą WebAssembly.');
}
