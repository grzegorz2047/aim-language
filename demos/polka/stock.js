'use strict';
const moduleData=__MODULE__;
const example=__SAMPLE__;
const $=id=>document.getElementById(id);
const names=['Zgodne','Niedobór','Nadwyżka','Brak spisu','Poza systemem','Duplikat'];
const maxSize=2097152, pageSize=50;
let engine=null, rows=[], page=0, current=null;
let queue=null;
const reasons=['Zgodne','Poniżej progów','Próg sztuk','Próg procentowy','Stan systemowy zero','Brak pomiaru','Wyjaśnij wpisy'];
const urgent=reason=>reason>=2 && reason<=5;
const rank=[4,3,1,1,0,0,2];
let changed=false, sampleLoaded=false, label='';
const pending=new Set();
function make(tag,text,cls) {
  const el=document.createElement(tag);
  if (text!==undefined) el.textContent=text;
  if (cls) el.className=cls;
  return el;
}
function amount(s) {
  if (!/^[0-9]{1,8}$/.test(s)||Number(s)>16777215) throw Error('Wymagana ilość od 0 do 16 777 215 całych sztuk.');
  return Number(s);
}
function parseCSV(input) {
  if (input.length>maxSize || new TextEncoder().encode(input).length>maxSize) throw Error('Plik przekracza 2 MiB.');
  const text=input.replace(/^\uFEFF/,'').replace(/\r\n?/g,'\n');
  if (/[\x00-\x08\x0b\x0c\x0e-\x1f\u007f\ufffd]/u.test(text)) throw Error('Niedozwolony znak. Sprawdź kodowanie UTF-8.');
  const first=text.split('\n',1)[0],sep=first.includes(';')?';':',';
  const parsed=[];
  let line=1,start=1,field='',row=[],quoted=false,closed=false,header=false;
  const fail=msg=>{throw Error('Wiersz '+start+'. '+msg);};
  function cell() {
    if (row.length<2 && /\p{Cf}/u.test(field)) fail('Magazyn i SKU nie mogą zawierać niewidocznych znaków formatujących Unicode (Cf).');
    row.push(field.trim().normalize('NFC'));
    if (row.length>3) fail('Oczekiwano trzech kolumn.');
    field='';
    closed=false;
  }
  function finish() {
    if (!row.length && !field && !closed) return;
    cell();
    if (row.length!==3) fail('Oczekiwano trzech kolumn.');
    if (!header) {
      if (!['magazyn;sku;ilosc','magazyn;sku;ilość'].includes(row.join(';').toLowerCase()))
        fail('Użyj nagłówka magazyn;sku;ilosc oraz przecinków lub średników.');
      header=true;
    } else {
      const [location,sku,quantity]=row;
      if (!location || !sku || location.length>100 || sku.length>100) fail('Magazyn i SKU wymagają od 1 do 100 znaków.');
      let n;
      try {n=amount(quantity);} catch (err) {fail(err.message);}
      parsed.push({location,sku,n,line:start});
      if (parsed.length>10000) fail('Maksymalnie 10 000 pozycji w pliku.');
    }
    row=[];
  }
  for (let i=0;i<text.length;i++) {
    const c=text[i];
    if (quoted) {
      if (c==='"') {
        if (text[i+1]==='"') {field+='"';i++;}
        else {quoted=false;closed=true;}
      } else {
        field+=c;
        if (c==='\n') line++;
      }
    } else if (c===sep) cell();
    else if (c==='\n') {finish();start=++line;}
    else if (closed) fail('Znak po zamknięciu cudzysłowu.');
    else if (c==='"') {
      if (field) fail('Cudzysłów w środku niecytowanego pola.');
      quoted=true;
    } else field+=c;
    if (field.length>500) fail('Zbyt długie pole.');
  }
  if (quoted) fail('Brak zamykającego cudzysłowu.');
  finish();
  if (!header || !parsed.length) throw Error('Wymagany nagłówek i co najmniej jedna pozycja.');
  return parsed;
}

function read(id,label) {
  try {return parseCSV($(id).value);}
  catch (err) {throw Error(label+' · '+err.message);}
}

function join(book,count) {
  const pairs=new Map();
  for (const [side,source] of [['book',book],['count',count]]) {
    for (const value of source) {
      const {location,sku}=value;
      const key=JSON.stringify([location,sku]);
      if (!pairs.has(key)) pairs.set(key,{location,sku,book:[],count:[],edit:null});
      pairs.get(key)[side].push(value);
    }
  }
  return [...pairs.values()];
}

function bytes(n) {return [n&255,n>>>8&255,n>>>16&255];}
function priority(item,absolute,percent) {
  const data=new Uint8Array(queue.memory.buffer);
  data.set([item.code,...bytes(item.book[0]?.n??0),...bytes(Math.abs(item.delta??0)),absolute,percent]);
  if(queue.run()!==1 || data[moduleData.queue.at]>=reasons.length) throw Error('Sprawdź progi kolejki.');
  return data[moduleData.queue.at];
}
function schedule() {
  const absolute=+$('absolute').value, percent=+$('percent').value;
  let first=0,added=0,removed=0;
  for(const item of rows){
    item.reason=priority(item,absolute,percent);
    const now=urgent(item.reason), usual=urgent(item.usual);
    if(now)first++;
    if(now&&!usual)added++;
    if(usual&&!now)removed++;
  }
  rows.sort((a,b)=>rank[a.reason]-rank[b.reason] || Math.abs(b.delta)-Math.abs(a.delta) || a.index-b.index);
  $('first').textContent='Najpierw przelicz · '+first+'   /   od '+absolute+' szt. lub '+percent+'%';
  $('changes').textContent='Względem progów 3 szt. i 20% • dodano '+added+', odsunięto '+removed+'. Ilości pozostają bez zmian.';
}
function thresholds() {page=0;schedule();draw();}
$('absolute').onchange=$('percent').onchange=thresholds;
$('defaults').onclick=()=>{$('absolute').value='3';$('percent').value='20';thresholds();};
function classify(item) {
  const {book,count,edit}=item;
  const left=book[0]?.n??0, right=edit??count[0]?.n??0;
  const data=new Uint8Array(engine.memory.buffer);
  data.set([Math.min(2,book.length),edit===null?Math.min(2,count.length):1,...bytes(left),...bytes(right)]);
  if (engine.run()!==moduleData.output) throw Error('Program AIM odrzucił rekord.');
  const [code,a,b,c]=data.slice(moduleData.at,moduleData.at+4);
  if (code>=names.length) throw Error('Nieobsługiwany wynik AIM.');
  const diff=a+256*b+65536*c;
  item.code=code;
  item.delta=code>=3?null:code===1?-diff:diff;
  item.usual=priority(item,3,20);
}

function many(n,one,few,rest) {
  return n+' '+(n===1?one:n%10>1&&n%10<5&&(n%100<12||n%100>14)?few:rest);
}
function value(list) {return list.length===1?String(list[0].n):list.length?many(list.length,'wpis','wpisy','wpisów'):'—';}
function delta(item) {
  return item.delta===null?'—':(item.delta>0?'+':'')+item.delta;
}
function sources(list) {
  return list.map(r=>r.line).join(', ');
}
function row(item) {
  const tr=make('tr');
  const data=[item.location,item.sku,value(item.book),item.edit??value(item.count),delta(item),'',''];
  data.forEach((v,i)=>{
    const td=make('td',v,i>=2 && i<=4?'num':'');
    td.dataset.caption=document.querySelectorAll('th')[i].textContent;
    if (i===3 && item.edit!==null) td.append(make('small','Było '+value(item.count)));
    if (i===5) {
      td.append(make('span',names[item.code],'tag s'+item.code));
      if(item.code)td.append(make('small',reasons[item.reason],urgent(item.reason)?'reason':''));
      for (const [list,kind] of [[item.book,'System'],[item.count,'Spis']])
        if (list.length>1) td.append(make('small',kind+' · wiersze '+list.slice(0,4).map(r=>r.line).join(', ')+(list.length>4?'…':'')));
    }
    if (i===6) {
      if (item.code===0 || recountable(item)) {
        const button=make('button',item.edit===null?'Przelicz':'Popraw');
        button.onclick=()=>{
          current=item;
          $('key').textContent=item.location+' / '+item.sku;
          $('check-info').textContent=item.count.length>1?
            'Liczba wpisów w spisie dla tej pozycji wynosi '+item.count.length+'. Policz od nowa i wpisz jeden wynik zastępujący wszystkie te wpisy. Nie sumujemy ich automatycznie.':
            'Wpisz rezultat niezależnego przeliczenia sztuk. Dane źródłowe zostaną zachowane.';
          $('undo').hidden=item.edit===null;
          $('again').value='';
          $('issue').textContent='';
          $('check').showModal();
          $('again').focus();
        };
        td.append(button);
      } else td.textContent='Sprawdź pliki';
    }
    tr.append(td);
  });
  return tr;
}

function draw() {
  const term=$('find').value.trim().normalize('NFC').toLowerCase();
  const mode=$('filter').value;
  const list=rows.filter(t=>(mode==='all'||(mode==='issues'&&t.code!==0)||(mode==='first'&&urgent(t.reason))||(mode==='edited'&&t.edit!==null)||
    String(t.code)===mode)&&(!term||[t.location,t.sku].some(s=>s.toLowerCase().includes(term))));
  const pages=Math.max(1,Math.ceil(list.length/pageSize));
  page=Math.min(page,pages-1);
  $('matches').textContent='Pozycji '+list.length+' z '+rows.length;
  $('lines').replaceChildren(...list.slice(page*pageSize,page*pageSize+pageSize).map(row));
  $('prev').disabled=page===0;
  $('next').disabled=page+1>=pages;
  $('page').textContent=(page+1)+' / '+pages;
}

function recountable(t) {
  return [1,2,3].includes(t.code) || (t.code===5 && t.book.length===1 && t.count.length>1);
}
function update() {
  schedule();
  let short=0,extra=0,ok=0,skipped=0,edited=0;
  for (const t of rows) {
    if (t.code===0) ok++;
    else if (t.code===1) short-=t.delta;
    else if (t.code===2) extra+=t.delta;
    else skipped++;
    if (t.edit!==null) edited++;
  }
  const metrics=[['Do sprawdzenia',rows.length-ok],['Zgodne pozycje',ok],['Braki · szt.',short],['Nadwyżki · szt.',extra]];
  $('metrics').replaceChildren(...metrics.map(([label,n])=>{
    const el=make('div',undefined,'metric');
    el.append(make('small',label),make('strong',n.toLocaleString('pl-PL')));
    return el;
  }));
  $('scope').textContent='W sumach sztuk pominięto '+many(skipped,'nieporównywalną pozycję','nieporównywalne pozycje','nieporównywalnych pozycji')+'. Ponowne liczenia: '+edited+'.';
  $('recount').disabled=!rows.some(recountable);
  changed=edited>0;
  $('unlock').hidden=!changed;
  $('state').textContent=changed?'Pobierz pełny raport. Edycja źródeł usunie ręczne przeliczenia.':label;
  busy();
  $('report').hidden=false;
  draw();
}

function discard() {
  rows=[];
  current=null;
  changed=false;
  $('unlock').hidden=true;
  busy();
  $('report').hidden=true;
  $('lines').replaceChildren();
  $('metrics').replaceChildren();
  $('notice').textContent='';
  $('state').textContent='Zmieniono dane. Porównaj ponownie.';
}
function compare(demo=false) {
  discard();
  if (!engine||pending.size) return;
  try {
    const items=join(read('system','System'),read('count','Spis'));
    for (const [index,item] of items.entries()) {item.index=index;classify(item);}
    rows=items;
    $('filter').value='issues';
    $('find').value='';
    page=0;
    label=(demo?'Przykład · ':'')+many(rows.length,'pozycja','pozycje','pozycji')+' · AIM WebAssembly';
    update();
  } catch (e) {
    $('notice').textContent=e.message;
    $('state').textContent='Nie utworzono raportu.';
  }
}

function quote(s) {
  const text=String(s);
  // Remove spreadsheet formula semantics, also after invisible spaces or controls.
  const safe=/^[\s\p{Cf}]*[=+\-@＝＋－＠]/u.test(text)?"'"+text:text;
  return '"'+safe.replaceAll('"','""')+'"';
}
function download(file,body) {
  const a=make('a');
  a.href=URL.createObjectURL(new Blob(['\uFEFF',body],{type:'text/csv;charset=utf-8'}));
  a.download=file;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
}
function exportCSV(blank) {
  if (!rows.length) return;
  const lines=[blank?'magazyn;sku;ilosc':'magazyn;sku;system;spis;ponowny_spis;roznica;stan;wiersze_system;wiersze_spis;ilosci_duplikatow_system;ilosci_duplikatow_spis;powod;prog_sztuk;prog_procent'];
  for (const t of rows) {
    if (blank&&!recountable(t)) continue;
    const cols=[quote(t.location),quote(t.sku)];
    if (blank) cols.push('');
    else cols.push(t.book.length===1?t.book[0].n:'',t.count.length===1?t.count[0].n:'',
      t.edit??'',t.delta??'',quote(names[t.code]),quote(sources(t.book)),quote(sources(t.count)),
      ...[t.book,t.count].map(list=>list.length>1?quote(list.map(r=>r.n).join(', ')):''),
      quote(reasons[t.reason]),$('absolute').value,$('percent').value);
    lines.push(cols.join(';'));
  }
  download(blank?'przelicz.csv':'raport.csv',lines.join('\r\n')+'\r\n');
}
function correct(n) {
  if (!current) return;
  current.edit=n;
  classify(current);
  $('check').close();
  current=null;
  update();
}
$('apply').onclick=()=>{
  try {correct(amount($('again').value.trim()));}
  catch (err) {$('issue').textContent=err.message;}
};
$('again').onkeydown=e=>{if (e.key==='Enter') $('apply').click();};
$('undo').onclick=()=>correct(null);
$('cancel').onclick=()=>$('check').close();
$('filter').add(new Option('Wymagają kontroli','issues'));
$('filter').add(new Option('Najpierw przelicz','first'));
$('filter').add(new Option('Wszystkie pozycje','all'));
$('filter').add(new Option('Przeliczone','edited'));
names.forEach((name,i)=>$('filter').add(new Option(name,i)));
$('filter').onchange=$('find').oninput=()=>{page=0;draw();};
$('prev').onclick=()=>{page--;draw();};
$('next').onclick=()=>{page++;draw();};
$('export').onclick=()=>exportCSV(false);
$('recount').onclick=()=>exportCSV(true);
$('run').onclick=()=>compare();
$('unlock').onclick=()=>{
  if (confirm('Odrzucić ręczne przeliczenia? Jeśli potrzebujesz wyników, anuluj i pobierz raport.')) discard();
};
function sample() {
  $('system').value=example[0];
  $('count').value=example[1];
  sampleLoaded=true;
  compare(true);
}
$('sample').onclick=sample;
$('clear').onclick=()=>{
  discard();
  sampleLoaded=false;
  for (const id of ['system','count','find','again']) $(id).value='';
  for (const id of ['scope','key','matches','issue','state']) $(id).textContent='';
};
function busy() {
  for (const id of ['system','count','run','sample','clear','pick-book','pick-count'])
    $(id).disabled=pending.size>0 || !engine || changed;
  if (rows.length) $('run').disabled=true;
}
for (const [id,key,i,file] of [['system','book',0,'system.csv'],['count','count',1,'liczenie.csv']]) {
  const picker=$('upload-'+key);
  $('pick-'+key).onclick=()=>picker.click();
  $('download-'+key).onclick=()=>download(file,example[i]);
  $(id).oninput=()=>{sampleLoaded=false;discard();};
  picker.onchange=async()=>{
    const value=picker.files[0];
    if (!value) return;
    discard();
    if (sampleLoaded) {
      $(id==='system'?'count':'system').value='';
      sampleLoaded=false;
    }
    $(id).value='';
    pending.add(id);
    busy();
    try {
      if (value.size>maxSize) throw Error('Plik przekracza 2 MiB.');
      let text;
      try {text=new TextDecoder('utf-8',{fatal:true}).decode(await value.arrayBuffer());}
      catch {throw Error('Nie udało się odczytać pliku UTF-8.');}
      parseCSV(text);
      $(id).value=text;
      $('state').textContent='Wczytano '+value.name+'. Porównaj ponownie.';
    } catch (err) {
      $('notice').textContent=err.message;
      $('state').textContent='Nie wczytano pliku.';
    } finally {pending.delete(id);picker.value='';busy();}
  };
}
busy();
Promise.all([moduleData,moduleData.queue].map(m=>WebAssembly.instantiate(Uint8Array.from(atob(m.binary),c=>c.charCodeAt(0)),{})))
  .then(([a,b])=>{engine=a.instance.exports;queue=b.instance.exports;busy();sample();})
  .catch(()=>{$('notice').textContent='Brak wykonawcy AIM. Włącz WebAssembly lub otwórz plik w nowszej przeglądarce.';});
