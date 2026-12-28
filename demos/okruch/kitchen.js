'use strict';
const binary=__WASM__;
const db=__KITCHEN__;
const $=id=>document.getElementById(id);
const make=(tag,text='',cls='')=>{
  const el=document.createElement(tag);
  if(cls)el.className=cls;
  el.textContent=text;
  return el;
};
const nameOf=id=>db.products[id][0];
const unit=(id,n)=> {
  const u=db.products[id][1];
  if(!['kromki','ząbki'].includes(u)) return u;
  const forms=id==='bread'?['kromka','kromki','kromek']:['ząbek','ząbki','ząbków'];
  return forms[n===1?0:[2,3,4].includes(n%10)&&![12,13,14].includes(n%100)?1:2];
};
const qty=(id,n)=>n+' '+unit(id,n);
const asText=(id,n)=>nameOf(id)+' · '+qty(id,n);
const slots=Object.keys(db.products);
const dishes=db.dishes.map(([name,time,art,items,...steps],id)=>({name,time,art,items,steps,id}));
const fold=s=>s.toLocaleLowerCase('pl').normalize('NFD').replace(/\p{M}/gu,'').replace(/ł/g,'l');
let engine, stock={}, soon=new Set(), people=2, meals=2, current=0, list=[], sample=true;
let stepChecks=new Set(), checked=new Set();
const times=[5,10,15,20,255];
const MAX=9999;

// Identyfikatory porządkują kolumny. Ilości, bilans i klucz rankingu zwraca AIM.
function calculate(a,b) {
  const ids=[...new Set([...Object.keys(a.items),...Object.keys(b?.items||{})])];
  if(ids.length>8)throw Error('Zbyt wiele produktów w planie.');
  const bytes=new Uint8Array(engine.memory.buffer);
  const view=new DataView(bytes.buffer);
  bytes.fill(0,0,binary.input);
  ids.forEach((id,i)=>{
    view.setUint16(2*i,Number(stock[id]||0),true);
    bytes[16+i]=a.items[id]??0;
    bytes[24+i]=b?.items[id]??0;
    bytes[32+i]=Number(soon.has(id));
  });
  bytes.set([people-1,a.time,b?.time??0,Number($('time').value)],40);
  if(engine.run()!==binary.output)throw Error('Błąd wykonania menu.aim.');
  const pos=binary.at;
  const [outside,missing,finished,priority,used]=bytes.subarray(pos,pos+5);
  const rank=view.getUint16(pos+5,true)+65536*bytes[pos+7];
  const items=ids.map((id,i)=>{
    const p=pos+8+i*8;
    return {id,a:view.getUint16(p,true),b:view.getUint16(p+2,true),
      buy:view.getUint16(p+4,true),left:view.getUint16(p+6,true)};
  });
  return {dishes:b?[a,b]:[a],items,outside,missing,finished,priority,used,rank};
}

function options() {
  const out=[];
  for(const a of dishes) {
    if(meals===1)out.push(calculate(a));
    else for(const b of dishes.slice(a.id+1))out.push(calculate(a,b));
  }
  return out.filter(x=>x.used&&!x.outside).sort((a,b)=>a.rank-b.rank);
}
function question(title,message,action,fn) {
  $('reason').textContent=title;
  $('next-step').textContent=message;
  $('resolve').textContent=action;
  $('resolve').onclick=fn;
  $('empty').hidden=false;
}
function refresh() {
  current=0;
  list=[];
  stepChecks.clear();
  checked.clear();
  $('plan').hidden=true;
  $('empty').hidden=true;
  $('pin-label').hidden=$('pin').hidden=true;
  $('title').textContent='Twój plan';
  $('explain').textContent='';
  $('one').setAttribute('aria-pressed',String(meals===1));
  $('two').setAttribute('aria-pressed',String(meals===2));
  $('people').textContent=people;
  $('less').disabled=people<=1;
  $('more').disabled=people>=8;
  $('mode').textContent=sample?'Przykładowe ilości. Zmień je lub zacznij od zera.':'Wpisz ilości w podanych jednostkach.';
  $('file-notice').textContent='';
  $('reset').disabled=!Object.keys(stock).length;
  $('add').disabled=Object.keys(stock).length===slots.length;
  const invalid=Object.keys(stock).filter(id=>!/^\d{1,4}$/.test(String(stock[id])));
  for(const id of Object.keys(stock))$('n-'+id).setAttribute('aria-invalid',String(invalid.includes(id)));
  $('save').disabled=!!invalid.length;
  $('bad').textContent='';
  if(invalid.length) {
    $('bad').textContent='Wpisz od 0 do 9999 całych jednostek. Popraw '+invalid.map(nameOf).join(', ')+'.';
    question('Sprawdź ilości',$('bad').textContent,'Popraw ilość',()=>$('n-'+invalid[0]).focus());
    return;
  }
  if(!Object.values(stock).some(x=>Number(x)>0)) {
    question('Od czego zaczynamy?','Dodaj produkty lub ustaw ilość większą od zera. Wybieramy spośród '+dishes.length+' przepisów.',
      $('add').disabled?'Wpisz ilość':'Dodaj produkty',()=>$('add').disabled?document.querySelector('.item input').focus():picker());
    return;
  }
  const available=options();
  if(!available.length) {
    question('Przyda się więcej czasu','Żaden przepis w tym czasie nie wykorzystuje podanych zapasów.',
      'Pokaż bez limitu czasu',()=>{$('time').value='255';refresh();});
    return;
  }
  const allowed=available.filter(x=>!$('owned').checked||x.missing===0);
  if(allowed.length) {
    $('pin-label').hidden=$('pin').hidden=false;
    const stored=$('pin').value;
    $('pin').replaceChildren(new Option('Dowolne danie',''));
    const valid=new Set(allowed.flatMap(x=>x.dishes.map(d=>d.id)));
    for(const d of [...dishes].sort((a,b)=>a.name.localeCompare(b.name,'pl'))) {
      if(valid.has(d.id))$('pin').add(new Option(d.name,d.id));
    }
    if(stored!==''&&valid.has(Number(stored)))$('pin').value=stored;
  }
  list=allowed.filter(x=>!$('pin').value||x.dishes.some(d=>String(d.id)===$('pin').value));
  if(!list.length) {
    question('Tym razem czegoś brakuje','Przy tych porcjach i czasie każdy plan wymaga zakupów. Spróbuj zmniejszyć liczbę osób lub zobacz listę zakupów.',
      'Pokaż też z zakupami',()=>{$('owned').checked=false;refresh();});
    return;
  }
  draw();
}
function card(d,index) {
  const button=make('button','','card');
  const caption=make('span','','caption');
  const food=Object.keys(d.items).map(id=>nameOf(id).toLowerCase()).join(', ');
  caption.append(make('span','POSIŁEK '+(index+1)+'   ·   ok. '+d.time+' min','tag'),
    make('b',d.name),make('span',food,'hint'),make('span','Zobacz przepis →','go'));
  button.append(dishArt(d.art,d.items),caption);
  button.onclick=()=>openDish(d,index);
  return button;
}
function draw() {
  const choice=list[current];
  const stars=choice.items.filter(t=>soon.has(t.id)&&Number(stock[t.id])>0);
  $('plan').hidden=false;
  $('title').textContent=choice.missing?'Plan z zakupami':'Wszystko masz w domu';
  let why='Składniki z Twoich zapasów · '+choice.used+'. ';
  if(stars.length)why+='Produkty z gwiazdką zużyte do końca · '+choice.finished+' z '+[...soon].filter(id=>Number(stock[id])>0).length+'.';
  else if(soon.size)why+='W tym planie nie ma produktów z gwiazdką.';
  $('explain').textContent=why;
  $('cards').replaceChildren(...choice.dishes.map(card));
  $('position').textContent='Plan '+(current+1)+' z '+list.length;
  $('prev').disabled=$('next').disabled=list.length===1;
  $('balance-heading').textContent=choice.missing?'Lista zakupów':'Bez dodatkowych zakupów';
  $('missing').replaceChildren();
  for(const t of choice.items.filter(t=>t.buy)) {
    const line=make('div','','line'), label=make('label'), box=make('input');
    box.type='checkbox';
    box.checked=checked.has(t.id);
    box.onchange=()=>box.checked?checked.add(t.id):checked.delete(t.id);
    label.append(box,make('span',nameOf(t.id)));
    line.append(label,make('span',qty(t.id,t.buy)));
    $('missing').append(line);
  }
  $('balance-note').textContent=choice.missing?'Podajemy dokładny brak, bez zaokrąglania do opakowań. Zaznaczenie nie zmienia zapasów.':'Pobierz przepisy lub wybierz strzałką inny plan.';
  const table=make('table'), head=make('tr');
  for(const name of ['Produkt','Masz','Zużyjesz','Dokup','Zostanie'])head.append(make('th',name));
  table.append(head);
  for(const t of choice.items) {
    const row=make('tr');
    const first=make('td',nameOf(t.id));
    first.append(make('small',' ('+db.products[t.id][1]+')'));
    row.append(first,...[Number(stock[t.id]||0),t.a+t.b,t.buy,t.left].map(n=>make('td',String(n))));
    table.append(row);
  }
  $('totals').replaceChildren(table);
}
function move(by) {
  if(!list.length)return;
  current=(current+by+list.length)%list.length;
  checked.clear();
  draw();
}
function openDish(d,index) {
  const choice=list[current];
  $('name').textContent=d.name;
  $('servings').textContent='Liczba porcji '+people+' · około '+d.time+' min';
  $('ingredients').replaceChildren();
  for(const t of choice.items) {
    const n=index?t.b:t.a;
    if(!n)continue;
    const line=make('div','','line');
    line.append(make('span',(soon.has(t.id)&&Number(stock[t.id])>0?'★ ':'')+nameOf(t.id)),make('span',qty(t.id,n)));
    $('ingredients').append(line);
  }
  $('recipe-note').textContent=db.base+(choice.missing?' Sprawdź wspólną listę zakupów.':'');
  $('steps').replaceChildren();
  d.steps.forEach((text,i)=>{
    const label=make('label','','step'), check=make('input'), key=d.id+'-'+i;
    check.type='checkbox';
    check.checked=stepChecks.has(key);
    check.onchange=()=>check.checked?stepChecks.add(key):stepChecks.delete(key);
    label.append(check,make('span',(i+1)+'. '+text));
    $('steps').append(label);
  });
  $('recipe').showModal();
  $('recipe').scrollTop=0;
}
function star(id,button) {
  button.setAttribute('aria-pressed',String(soon.has(id)));
  button.setAttribute('aria-label','Zużyj najpierw produkt '+nameOf(id));
  button.textContent=soon.has(id)?'★':'☆';
}
function inventory() {
  const rows=[];
  for(const id of Object.keys(stock)) {
    const row=make('div','','item');
    const first=make('button'),remove=make('button','×');
    star(id,first);
    first.onclick=()=>{
      if(soon.has(id))soon.delete(id);else soon.add(id);
      sample=false;
      star(id,first);
      refresh();
    };
    remove.setAttribute('aria-label','Usuń produkt '+nameOf(id));
    remove.onclick=()=>{
      delete stock[id];
      soon.delete(id);
      sample=false;
      inventory();
      $('add').focus();
    };
    const label=make('label',nameOf(id)), input=make('input');
    input.id='n-'+id;
    input.inputMode='numeric';
    input.autocomplete='off';
    label.htmlFor=input.id;
    input.value=stock[id];
    input.setAttribute('aria-label',nameOf(id)+' · '+db.products[id][1]);
    input.oninput=()=>{
      sample=false;
      stock[id]=input.value.trim();
      refresh();
    };
    row.append(first,label,input,make('span',db.products[id][1],'unit'),remove);
    rows.push(row);
  }
  $('inventory').replaceChildren(...rows);
  refresh();
}
function picker() {
  const candidates=slots.filter(id=>!Object.hasOwn(stock,id));
  $('search').value='';
  const selected=new Set();
  $('accept').disabled=true;
  $('accept').textContent='Dodaj wybrane';
  const display=()=>{
    const query=fold($('search').value.trim());
    $('products').replaceChildren();
    for(const id of candidates.filter(id=>fold(nameOf(id)).includes(query))) {
      const label=make('label'),check=make('input');
      check.type='checkbox';
      check.id='pick-'+id;
      check.checked=selected.has(id);
      check.onchange=()=>{
        if(check.checked)selected.add(id);else selected.delete(id);
        $('accept').disabled=!selected.size;
        $('accept').textContent='Dodaj wybrane ('+selected.size+')';
      };
      label.append(check,make('span',asText(id,db.products[id][2])));
      $('products').append(label);
    }
    if(!$('products').children.length)$('products').append(make('p','Brak takiego produktu poza Twoimi zapasami.'));
  };
  $('search').oninput=display;
  $('accept').onclick=()=>{
    for(const id of selected)stock[id]=db.products[id][2];
    sample=false;
    $('picker').close();
    inventory();
    $('n-'+[...selected][0]).focus();
  };
  display();
  $('picker').showModal();
}
function download(name,text,kind) {
  const a=make('a');
  a.download=name;
  a.href=URL.createObjectURL(new Blob([text],{type:kind+';charset=utf-8'}));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
}
function planText(choice) {
  const text=['Okruch · plan dla '+people+' os.','', 'LISTA ZAKUPÓW'];
  if(!choice.missing)text.push('Bez dodatkowych zakupów.');
  for(const item of choice.items.filter(t=>t.buy))text.push('[ ] '+asText(item.id,item.buy));
  text.push('',db.base);
  choice.dishes.forEach((d,i)=>{
    text.push('',d.name+' · ok. '+d.time+' min');
    for(const t of choice.items) {
      const n=i?t.b:t.a;
      if(n)text.push('- '+asText(t.id,n));
    }
    d.steps.forEach((s,j)=>text.push((j+1)+'. '+s));
  });
  text.push('','WSPÓLNY BILANS · produkt, zużycie, pozostała ilość');
  for(const t of choice.items)text.push(asText(t.id,t.a+t.b)+' · zostanie '+qty(t.id,t.left));
  return text.join('\r\n')+'\r\n';
}
function readData(data) {
  if(data?.format!=='okruch/1'||!Array.isArray(data.items)||data.items.length>slots.length||
    !Number.isInteger(data.people)||data.people<1||data.people>8||![1,2].includes(data.meals)||
    !times.includes(data.minutes)||typeof data.owned!=='boolean')throw Error('Niepoprawny plik zapasów Okruch.');
  const items={},stars=new Set();
  for(const row of data.items) {
    if(!Array.isArray(row)||row.length!==3)throw Error('Niepoprawna pozycja zapasów.');
    const [id,n,priority]=row;
    if(!slots.includes(id)||Object.hasOwn(items,id)||!Number.isInteger(n)||n<0||n>MAX||typeof priority!=='boolean')
      throw Error('Niepoprawny produkt, ilość lub powtórzenie pozycji.');
    items[id]=n;
    if(priority)stars.add(id);
  }
  return {items,stars};
}
function replaceOK() {
  return sample||!Object.keys(stock).length||confirm('Zastąpić bieżące zapasy? Niezapisane zmiany zostaną usunięte.');
}
function example() {
  stock={...db.demo};
  soon=new Set(db.soon);
  people=2;
  meals=2;
  $('time').value='20';
  $('owned').checked=false;
  $('pin').value='';
  sample=true;
  inventory();
}
for(const button of document.querySelectorAll('[data-close]'))button.onclick=()=>button.closest('dialog').close();
$('about').onclick=()=>$('help').showModal();
$('jump').onclick=()=>{$('ideas').focus();$('ideas').scrollIntoView();};
$('top').onclick=()=>$('add').focus();
$('add').onclick=picker;
$('reset').onclick=()=>{
  if(!replaceOK())return;
  stock={};
  $('pin').value='';
  soon.clear();
  sample=false;
  inventory();
};
$('demo').onclick=()=>{if(replaceOK())example();};
$('one').onclick=()=>{meals=1;refresh();};
$('two').onclick=()=>{meals=2;refresh();};
$('less').onclick=()=>{people=Math.max(1,people-1);refresh();};
$('more').onclick=()=>{people=Math.min(8,people+1);refresh();};
$('owned').onchange=$('time').onchange=$('pin').onchange=refresh;
$('prev').onclick=()=>move(-1);
$('next').onclick=()=>move(1);
$('download').onclick=()=>download('okruch-plan.txt','\uFEFF'+planText(list[current]),'text/plain');
$('save').onclick=()=>{
  const data={format:'okruch/1',people,meals,minutes:Number($('time').value),owned:$('owned').checked,
    items:Object.keys(stock).map(id=>[id,Number(stock[id]),soon.has(id)])};
  readData(data);
  download('okruch-zapasy.json',JSON.stringify(data,null,2),'application/json');
};
$('load').onclick=()=>$('upload').click();
$('upload').onchange=async()=>{
  const file=$('upload').files[0];
  if(!file)return;
  $('upload').value='';
  $('load').disabled=true;
  try {
    if(file.size>16384)throw Error();
    const data=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer()));
    const {items,stars}=readData(data);
    if(!replaceOK())return;
    stock=items;
    soon=stars;
    people=data.people;
    meals=data.meals;
    $('time').value=String(data.minutes);
    $('owned').checked=data.owned;
    $('pin').value='';
    sample=false;
    inventory();
    $('file-notice').textContent='Wczytano zapasy i ustawienia.';
  } catch {
    $('file-notice').textContent='Nie można wczytać pliku. Wybierz JSON zapisany w Okruchu, do 16 KiB.';
  } finally {$('load').disabled=false;}
};
try {
  const mod=new WebAssembly.Module(Uint8Array.from(atob(binary.data),c=>c.charCodeAt(0)));
  engine=new WebAssembly.Instance(mod).exports;
  $('base').textContent=db.base;
  example();
  $('startup').hidden=true;
  $('workspace').hidden=false;
  $('state').textContent='Działa lokalnie';
} catch {
  $('state').textContent='AIM niedostępny';
}
