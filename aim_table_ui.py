"""Self-contained, offline template for a two-column comparison."""

PAGE = r"""<!doctype html>
<html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>@TITLE@</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#142f3b;background:#f2f5f4;font:16px/1.5 system-ui,sans-serif}
main{width:min(980px,94%);margin:38px auto}h1{font-size:clamp(28px,5vw,46px);letter-spacing:-.04em;margin:8px 0}
h2{font-size:18px;margin:0}p,h1,summary,th,td{overflow-wrap:anywhere}p{margin:6px 0 16px}
small{font-size:14px;color:#51666b}b{color:#056855}header{margin-bottom:24px}
section,details{border:1px solid #d5deda;border-radius:16px;background:white;padding:clamp(14px,3vw,26px);margin:14px 0}
.bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;justify-content:space-between}
button,.file{display:inline-flex;align-items:center;justify-content:center;min-height:44px;background:white;border:1px solid #bdceca;
border-radius:9px;color:#155447;font:inherit;font-weight:600;cursor:pointer;padding:9px 14px;max-width:100%;overflow-wrap:anywhere}
.primary,.file{background:#086451;color:white;border-color:#086451}
button:hover,.file:hover{box-shadow:0 2px 6px #19353533}button:disabled{opacity:.55;cursor:default}
input[type=file]{position:absolute;width:1px;height:1px;opacity:0}
.file:focus-within,:focus-visible{outline:3px solid #cc702e;outline-offset:3px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);margin:18px 0;gap:10px}
.stats div{border-radius:12px;padding:14px;background:#e7f3ef}.stats div:nth-child(2){background:#fff1dc}
strong{font-size:28px;display:block;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-top:1px solid #e4e9e9;padding:10px 6px}th{font-size:14px;color:#52666d}
th:first-child,td:first-child{text-align:left}
label:has(input[type=checkbox]){display:flex;align-items:center;min-height:44px;gap:9px;cursor:pointer}
input[type=checkbox]{width:21px;height:21px;accent-color:#086451;margin:0;flex-shrink:0}
tr.skip{background:#f2f3f4;color:#728187}summary{cursor:pointer;font-weight:600}
#pages{margin:12px 0}#status{margin-top:14px}#status.bad{color:#9e2c14}#files{display:flex;flex-wrap:wrap;gap:10px}
@media(max-width:620px){main{margin:22px auto}.stats{gap:4px}.stats div{padding:9px;font-size:13px;overflow-wrap:anywhere}
table,tbody{display:block}tr{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid #cad7d5;margin-bottom:12px}
td{border:0;text-align:left;padding:4px 2px}td:first-child{grid-column:span 2;font-weight:700}
thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}td:not(:first-child)::before{content:attr(data-label);display:block;font-size:13px;color:#51666b}}
</style></head>
<body><main>
<header><b>AIM &nbsp; / &nbsp; Porównanie CSV</b><h1>@TITLE@</h1>
<p>Sprawdź różnice i wybierz, które wiersze mają trafić do raportu. Plik źródłowy pozostaje bez zmian.</p></header>
<section><h2>1 &nbsp; Wczytaj tabelę</h2><p id="columns"></p>
<div class="bar"><label class="file">Otwórz CSV<input type="file" id="file" accept=".csv,text/csv" disabled></label>
<button id="sample" disabled>Wczytaj przykład</button></div>
<div role="status" id="status">Sprawdzam program…</div></section>
<section id="results" hidden><h2>2 &nbsp; Zatwierdź zakres raportu</h2>
<div class="stats"><div>Pozycje<strong id="total"></strong></div><div>Różnice<strong id="diff"></strong></div>
<div>Do pobrania<strong id="selected"></strong></div></div>
<small id="why"></small>
<div class="bar"><label><input id="all" type="checkbox">Zaznacz wszystkie</label><span id="counter"></span></div>
<table><thead><tr id="labels"></tr></thead><tbody id="rows"></tbody></table>
<div id="pages" class="bar"><button id="prev">Wstecz</button><button id="next">Dalej</button></div>
<div class="bar"><small>Eksport obejmuje zaznaczone wiersze na wszystkich stronach i wynik N0.</small>
<button class="primary" id="export" disabled>Pobierz raport CSV</button></div>
</section>
<details><summary>Co zawiera ten plik? Pobierz model, program i testy</summary>
<p>HTML zawiera nazwy trzech pól, syntetyczny przykład i reguły porównania. Dane wczytane z dysku są przetwarzane w tej karcie. Zamknij ją po pracy. Identyfikatory importuj jako tekst, aby zachować zera na początku.</p>
<div id="files"></div></details>
</main><script>
'use strict';
const spec=@DATA@;
const $=id=>document.getElementById(id);
const bytes=s=>Uint8Array.from(atob(s),x=>x.charCodeAt(0));
let engine,memory,items=[],version=0,page=0;
const perPage=30;
function save(name,raw){
  const a=document.createElement('a'),url=URL.createObjectURL(new Blob([raw],{type:name.endsWith('.csv')?'text/csv;charset=utf-8':'application/octet-stream'}));
  a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
function message(text,error=false){$('status').classList.toggle('bad',error);$('status').textContent=text;}
function run(row){
  memory.set(row);
  if(engine.run()!==2)throw Error('Niepoprawne wykonanie programu.');
  return [memory[spec.at],memory[spec.at+1]];
}
const le=x=>[x&255,(x>>>8)&255,x>>>16];
function parseCSV(s){
  const rows=[];let row=[],value='',quoted=false,closed=false;
  const fail=()=>{throw Error('Sprawdź format CSV przy rekordzie '+(rows.length+1)+'.');};
  if(!s||s.includes('\0'))fail();
  for(let i=0;i<s.length;i++){
    const c=s[i];
    if(quoted){
      if(c==='"'){if(s[i+1]==='"'){value+='"';i++;}else{quoted=false;closed=true;}}
      else value+=c;
    }else if(c===spec.delimiter||c==='\r'||c==='\n'){
      row.push(value);value='';closed=false;
      if(row.length>256)fail();
      if(c!==spec.delimiter){
        if(c==='\r'&&s[i+1]==='\n')i++;
        rows.push(row);row=[];if(rows.length>10001)fail();
      }
    }else if(closed)fail();
    else if(c==='"'){if(value!=='')fail();quoted=true;}
    else value+=c;
  }
  if(quoted)fail();
  if(row.length||value||closed){row.push(value);rows.push(row);}
  const names=rows.shift(),idx=spec.columns.map(c=>names.indexOf(c));
  if(!names||new Set(names).size!==names.length||names.some(n=>!n.trim()||/[\p{C}\p{Zl}\p{Zp}]/u.test(n))||idx.includes(-1))
    throw Error('Sprawdź nazwy kolumn i separator „'+spec.delimiter+'”.');
  if(!rows.length||rows.length>10000||rows.length*names.length>1000000)throw Error('Potrzeba 1–10 000 pozycji i najwyżej miliona komórek.');
  return rows.map((r,i)=>{
    if(r.length!==names.length)throw Error('Niezgodna liczba kolumn w rekordzie '+(i+2)+'.');
    return idx.map(j=>r[j]);
  });
}
function compute(rows){
  const ids=new Set();
  return rows.map(([id,a,b],i)=>{
    if(!id||id.trim()!==id||[...id].length>128||ids.has(id)||/^[=+@＠＝＋－-]|[\p{C}\p{Zl}\p{Zp}]|[^\S ]/u.test(id))
      throw Error('Sprawdź kod lub powtórzenie przy rekordzie '+(i+2)+'.');
    ids.add(id);
    if([a,b].some(x=>!/^[0-9]{1,8}$/.test(x)||+x>16777215))throw Error('Potrzeba dwóch ilości od 0 do 16 777 215 w rekordzie '+(i+2)+'.');
    const [diff,watch]=run([...le(+a),...le(+b)]);
    return {id,a,b,keep:true,diff,watch,result:['zgodne','mniej','więcej'][diff]};
  });
}
function refresh(){
  const n=items.filter(x=>x.keep).length;
  $('selected').textContent=n;$('all').checked=n===items.length;$('all').indeterminate=n>0&&n<items.length;
  $('export').disabled=!n;
}
const names=[...spec.columns,'N0 · wynik','N1 · obserwacja'];
function draw(){
  const root=$('rows');root.replaceChildren();
  for(const item of items.slice(page*perPage,(page+1)*perPage)){
    const tr=document.createElement('tr');tr.classList.toggle('skip',!item.keep);
    const label=document.createElement('label'),check=document.createElement('input');
    check.type='checkbox';check.checked=item.keep;label.append(check,item.id);
    check.onchange=()=>{item.keep=check.checked;tr.classList.toggle('skip',!item.keep);refresh();};
    [label,item.a,item.b,item.result,item.watch?'sprawdź':'pomiń'].forEach((value,i)=>{
      const td=document.createElement('td');td.dataset.label=names[i];td.append(i===0?value:String(value));
      tr.append(td);
    });
    root.append(tr);
  }
  $('prev').disabled=!page;$('next').disabled=(page+1)*perPage>=items.length;
  $('counter').textContent='Strona '+(page+1)+' z '+Math.ceil(items.length/perPage);
  $('pages').style.display=items.length>perPage?'flex':'none';
  refresh();
}
function reset(){
  version++;items=[];page=0;$('results').hidden=true;$('export').disabled=true;$('rows').replaceChildren();
}
function openRows(rows,label){
  items=compute(rows);$('total').textContent=items.length;
  $('diff').textContent=items.filter(x=>x.diff).length;
  const changes=items.filter(x=>!!x.diff!==!!x.watch).length;
  $('why').textContent='N0 pokazuje każdą różnicę. N1 oznacza do sprawdzenia różnice powyżej '+spec.tolerance+
    '. Zmieniłoby się wskazań: '+changes+'. Obserwacja nie zmienia raportu.';
  $('results').hidden=false;draw();message(label+' · poprzedni wybór został wyczyszczony.');
}
$('all').onchange=()=>{for(const r of items)r.keep=$('all').checked;draw();};
$('prev').onclick=()=>{page--;draw();};$('next').onclick=()=>{page++;draw();};
$('sample').onclick=()=>{reset();openRows(spec.sample,'Przykład na danych fikcyjnych');};
$('file').onchange=async()=>{
  const f=$('file').files[0];if(!f)return;
  $('file').value='';reset();const ticket=version;message('Odczytuję dane…');
  try{
    if(f.size>8388608)throw Error('Maksymalny rozmiar to 8 MiB.');
    const text=new TextDecoder('utf-8',{fatal:true}).decode(await f.arrayBuffer());
    if(ticket===version)openRows(parseCSV(text),'Twój plik');
  }catch(e){if(ticket===version)message(e.message,true);}
};
$('export').onclick=()=>{
  const rows=items.filter(x=>x.keep).map(x=>[x.id,x.a,x.b,x.result]);
  if(!rows.length)return;
  const quote=s=>'"'+String(s).replaceAll('"','""')+'"';
  save('raport.csv','\ufeff'+[[...spec.columns,'wynik_aim'],...rows].map(r=>r.map(quote).join(spec.delimiter)).join('\r\n')+'\r\n');
};
(async()=>{
  try{
    $('columns').textContent='CSV UTF-8, separator „'+spec.delimiter+'”. Identyfikator, wartość pierwotna i nowa · '+spec.columns.join(' / ');
    const code=bytes(spec.wasm);let hash=2166136261;
    for(const v of code)hash=Math.imul(hash^v,16777619)>>>0;
    if(hash!==spec.checksum)throw Error('Moduł został uszkodzony.');
    engine=(await WebAssembly.instantiate(code)).instance.exports;memory=new Uint8Array(engine.memory.buffer);
    for(const [x,y] of spec.checks)if(run(x).join()!==y.join())throw Error('Testy programu nie przeszły.');
    for(const n of names){const th=document.createElement('th');th.textContent=n;$('labels').append(th);}
    for(const [k,v] of Object.entries(spec.downloads)){
      const b=document.createElement('button');b.textContent=k;b.onclick=()=>save(k,bytes(v));$('files').append(b);
    }
    $('file').disabled=$('sample').disabled=false;
    $('sample').click();document.documentElement.dataset.ready='true';
  }catch(e){reset();$('file').disabled=$('sample').disabled=true;message('Nie można uruchomić programu. '+e.message,true);}
})();
</script></body></html>
"""
