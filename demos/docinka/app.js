'use strict';
const binary=__WASM__;
const $=id=>document.getElementById(id);
const make=(tag,text='',cls='')=>{
  const el=document.createElement(tag);
  el.className=cls;
  el.textContent=text;
  return el;
};
const presets={
  shelf:{shop:'2400',kerf:'3,2',only:false,stock:['910'],
    parts:[['Bok','1450','2'],['Półka','820','2'],['Łącznik','450','2']]},
  pair:{shop:'1000',kerf:'2',only:false,stock:[],parts:[['Poprzeczka','499','2']]},
  fit:{shop:'1000',kerf:'0',only:false,stock:[],
    parts:[['Bok','600','1'],['Podstawa','500','1'],['Góra','300','1'],['Podział','200','3']]},
  own:{shop:'2400',kerf:'3',only:false,stock:[],parts:[['','','1']]}
};
const palette=['#80d6bf','#ffc568','#9fc6fb','#f4ac9d','#c5b2f3','#afd883'];
const letter=i=>String.fromCharCode(65+i);
const number=n=>String(n/10).replace('.',',');
const mm=n=>number(n)+' mm';
const symbol=i=>make('span',letter(i),'symbol c'+i%palette.length);
const buttons=['add-part','add-stock','clear','example','home-only','kerf'];
let plan,spec,output=null,done=new Set(),dirty=false;

function problem(message,id) {
  const error=new Error(message);
  error.field=id;
  throw error;
}
function length(value,id,name,isKerf=false) {
  if(typeof value==='string'&&value.length<=12&&/^\d{1,4}([.,]\d)?$/.test(value.trim())) {
    const [whole,fraction='0']=value.trim().split(/[.,]/);
    const n=Number(whole)*10+Number(fraction);
    if(isKerf?n<=255:n>=1&&n<=65535)return n;
  }
  problem(name+' wymaga wartości '+(isKerf?'0–25,5':'0,1–6553,5')+' mm z maksymalnie jedną cyfrą po przecinku.',id);
}
function evaluate(s) {
  if(!s||typeof s.only!=='boolean'||!Array.isArray(s.parts)||!Array.isArray(s.stock)||
     s.parts.length<1||s.parts.length>12||s.stock.length>6||typeof s.shop!=='string'||s.shop.length>12)
    problem('Sprawdź dane projektu.');
  if(s.only&&s.shop!=='')length(s.shop,'shop','Nowa listwa');
  const shop=s.only?null:length(s.shop,'shop','Nowa listwa');
  const kerf=length(s.kerf,'kerf','Rzaz',true);
  const stock=Array.from(s.stock,(n,i)=>length(n,'s'+i,'Zapas Z'+(i+1)));
  const parts=[];
  s.parts.forEach((row,i)=>{
    if(!Array.isArray(row)||row.length!==3)problem('Niepoprawny wiersz projektu.');
    const [title,raw,count]=row;
    if(typeof title!=='string'||title.length>28||/[\p{Cc}\p{Cf}]/u.test(title))
      problem('Nazwa '+letter(i)+' może mieć do 28 znaków, bez znaków sterujących.','name'+i);
    const size=length(raw,'length'+i,'Część '+letter(i));
    if(typeof count!=='string'||!/^([1-9]|1[0-2])$/.test(count))
      problem('Wpisz liczbę sztuk od 1 do 12 w wierszu '+letter(i)+'.','qty'+i);
    if(parts.length+Number(count)>12)problem('Ten projekt przekracza 12 sztuk. Zmniejsz liczbę elementów.','qty'+i);
    for(let n=1;n<=Number(count);n++)parts.push({name:title.trim()||'Część '+letter(i),size,row:i,n,qty:Number(count)});
  });
  const result=plan(parts.map(p=>p.size),stock,shop,kerf);
  return {shop,kerf,stock,parts,result};
}
function input(id,label,value,onChange,mode='decimal') {
  const el=make('input');
  el.id=id;
  el.autocomplete='off';
  el.setAttribute('aria-label',label);
  el.inputMode=mode;
  el.value=value;
  if(mode==='text') {
    el.removeAttribute('inputmode');
    el.maxLength=28;
    el.placeholder='Część';
  }
  el.oninput=()=>{onChange(el.value);change();};
  return el;
}
function removeButton(title,fn) {
  const el=make('button','×','remove');
  el.setAttribute('aria-label',title);
  el.onclick=fn;
  return el;
}
function fields() {
  $('shop').value=spec.shop;
  $('kerf').value=spec.kerf;
  $('home-only').checked=spec.only;
  $('available').replaceChildren();
  spec.stock.forEach((n,i)=>{
    const el=make('div','','stock'),label=make('label','Z'+(i+1)+' · zapas');
    label.htmlFor='s'+i;
    el.append(label,input('s'+i,'Długość zapasu Z'+(i+1)+' w mm',n,v=>spec.stock[i]=v),
      removeButton('Usuń zapas Z'+(i+1),()=>{
        spec.stock.splice(i,1);fields();change();$('add-stock').focus();
      }));
    $('available').append(el);
  });
  $('parts').replaceChildren();
  spec.parts.forEach((row,i)=>{
    const el=make('div','','piece'),key=letter(i);
    const remove=removeButton('Usuń część '+key,()=>{
      spec.parts.splice(i,1);fields();change();$('add-part').focus();
    });
    el.append(symbol(i),input('name'+i,'Nazwa '+key,row[0],v=>row[0]=v,'text'),
      input('length'+i,'Długość '+key+' w mm',row[1],v=>row[1]=v),
      input('qty'+i,'Liczba sztuk '+key,row[2],v=>row[2]=v,'numeric'),remove);
    $('parts').append(el);
  });
}
function lock() {
  const frozen=!!done.size;
  for(const id of buttons)$(id).disabled=frozen;
  for(const el of document.querySelectorAll('#parts input,#parts button,#available input,#available button'))
    el.disabled=frozen;
  $('shop').disabled=spec.only||frozen;
  $('edit').hidden=!frozen;
  $('add-part').disabled=frozen||spec.parts.length===12;
  $('add-stock').disabled=frozen||spec.stock.length===6;
  if(spec.parts.length===1)$('parts').querySelector('.remove').disabled=true;
  $('progress').textContent=frozen?'Gotowe · '+done.size+' z '+output.parts.length+'. Edycja zablokowana.':
    'Zaznaczaj gotowe części.';
}
function svg(tag,props,text='') {
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [key,value] of Object.entries(props))el.setAttribute(key,value);
  el.textContent=text;
  return el;
}
function drawing(bar,index,largest) {
  const x=n=>(100*n/largest)+'%';
  const paint='hatch'+index;
  const pic=svg('svg',{'aria-hidden':'true','focusable':'false'});
  const pattern=svg('pattern',{id:paint,patternUnits:'userSpaceOnUse',width:7,height:7});
  pattern.append(svg('rect',{width:7,height:7,fill:'#f1f3f1'}),svg('path',{d:'M-1 1L1 -1M0 7L7 0M6 8L8 6',stroke:'#9baaaa','stroke-width':1.4}));
  const defs=svg('defs',{});
  defs.append(pattern);
  pic.append(defs);
  const box=(start,len,fill)=>svg('rect',{x:x(start),y:1,width:x(len),height:'94%',fill});
  let at=0;
  bar.ids.forEach((id,j)=>{
    const p=output.parts[id];
    pic.append(box(at,p.size,palette[p.row%palette.length]));
    const share=p.size/largest;
    if(share>.09) {
      const label=letter(p.row)+(share>.26?' · '+number(p.size):'');
      pic.append(svg('text',{x:x(at+p.size/2),y:'52%','text-anchor':'middle','dominant-baseline':'central',
        fill:'#173337','font-weight':700,'font-size':13},label));
    }
    at+=p.size;
    if(j<bar.cuts) {
      pic.append(box(at,output.kerf,'#172d34'));
      // Linia pomocnicza pozwala zobaczyć również rzaz węższy od piksela.
      pic.append(svg('line',{x1:x(at),x2:x(at),y1:1,y2:'96%',stroke:output.kerf?'#172d34':'#fff','stroke-width':1.25}));
      at+=output.kerf;
    }
  });
  if(bar.rest)pic.append(box(at,bar.rest,'url(#'+paint+')'));
  pic.append(svg('rect',{x:0,y:1,width:x(bar.stock),height:'94%',fill:'none',stroke:'#284240','stroke-opacity':'.35'}));
  return pic;
}
function rail(bar,index,tag,largest) {
  const el=make('article','','rail'),head=make('div','','top');
  const cut=bar.cuts?'Cięcia · '+bar.cuts:'Bez cięcia';
  head.append(make('h3',tag+' · '+mm(bar.stock)),make('span',cut+'   /   Zostaje '+mm(bar.rest),'meta'));
  const row=make('div','','row');
  for(const id of bar.ids) {
    const part=output.parts[id];
    const label=make('label','','tick'),box=make('input');
    box.type='checkbox';
    box.checked=done.has(id);
    box.id='made'+id;
    box.onchange=()=>{
      if(box.checked)done.add(id);else done.delete(id);
      dirty=true;
      $('file-notice').textContent='';
      lock();
    };
    const name=part.name+(part.qty>1?' '+part.n+'/'+part.qty:'');
    label.append(box,symbol(part.row),make('span',name,'name'),make('span',mm(part.size),'size'));
    row.append(label);
  }
  el.append(head,drawing(bar,index,largest),row);
  return el;
}
function draw() {
  const {result:p,shop,stock,kerf,parts}=output;
  $('buy').textContent=p.buy?p.buy+' × '+mm(shop):'Nic nie dokupujesz';
  $('saving').textContent=p.onlyNew!==null&&p.onlyNew>p.buy?
    'Dzięki zapasom kupisz o '+(p.onlyNew-p.buy)+' szt. mniej':shop===null?'Tylko z zapasów':'Minimalna liczba sztuk';
  $('use').textContent=mm(p.made);
  $('loss').textContent=mm(p.lost);
  $('rest').textContent=mm(p.rest);
  $('cut-count').textContent='Liczba cięć · '+p.cuts;
  const largest=Math.max(...p.bars.map(b=>b.stock));
  const unused=stock.map((n,i)=>p.bars.some(b=>b.index===i)?'':'Z'+(i+1)+' ('+mm(n)+')').filter(Boolean);
  $('unused').textContent=unused.length?'Niewykorzystany zapas · '+unused.join(', '):'';
  let numberNew=0;
  $('layout').replaceChildren(...p.bars.map((bar,i)=>{
    const tag=bar.index===null?'N'+(++numberNew)+' · zakup':'Z'+(bar.index+1)+' · zapas';
    return rail(bar,i,tag,largest);
  }));
  $('scope').textContent='Liczba układów sprawdzonych przez listwa.aim na pojedynczych listwach wynosi '+p.checked+'. Dla każdej grupy AIM policzył, czy się mieści, ile wymaga cięć i ile materiału pozostanie. Ze zgodnych grup powstał plan o najmniejszej liczbie nowych listew, następnie najmniejszej łącznej długości użytych listew i najmniejszej liczbie cięć.';
  $('balance').textContent='Rzaz '+mm(kerf)+' · '+parts.length+' szt. · Bilans użytych listew '+mm(p.used)+' = '+mm(p.made)+' + '+mm(p.lost)+' + '+mm(p.rest)+'.';
  $('plan').hidden=false;
}
function block(title,advice,action,fn) {
  $('problem').textContent=title;
  $('advice').textContent=advice;
  $('solve').textContent=action;
  $('solve').onclick=fn;
  $('blocked').hidden=false;
}
function refresh() {
  $('plan').hidden=$('blocked').hidden=true;
  $('layout').replaceChildren();
  $('bad').textContent=$('file-notice').textContent='';
  $('save').disabled=true;
  $('counter').textContent='';
  output=null;
  for(const node of document.querySelectorAll('[aria-invalid]'))node.removeAttribute('aria-invalid');
  try {
    output=evaluate(spec);
  } catch(err) {
    if(err.field)$(err.field).setAttribute('aria-invalid','true');
    $('bad').textContent=err.message;
    block('Sprawdź wymiary',err.message,'Wróć do danych',()=>$(err.field||'kerf').focus());
    lock();
    return;
  }
  $('save').disabled=false;
  $('counter').textContent=output.parts.length+' / 12 szt.';
  if(output.result)draw();
  else if(spec.only) {
    block('Zapas nie wystarcza','Dla tych długości i rzazu nie ma kompletnego planu z samych zapasów. Możesz dołożyć odcinek lub sprawdzić, ile brakuje.',
      'Dopuść dokupienie listew',()=>{spec.only=false;$('home-only').checked=false;change();});
  } else {
    const max=Math.max(output.shop,...output.stock);
    const long=output.parts.find(p=>p.size>max);
    const advice=long?letter(long.row)+' · '+mm(long.size)+' przekracza najdłuższą listwę ('+mm(max)+'). Części są niepodzielne.':
      'Jeśli koniec nie wypada dokładnie na krawędzi, potrzeba miejsca na pełny rzaz. Sprawdź też, czy masz dość długich odcinków dla wszystkich części.';
    block('Potrzeba innego materiału',advice,'Zmień długość listwy',()=>$('shop').focus());
  }
  lock();
}
function change() {
  dirty=true;
  $('example').value='own';
  refresh();
}
function replaceOK() {
  return !dirty||confirm('Zastąpić bieżący projekt? Niezapisane zmiany i oznaczenia gotowych części zostaną utracone.');
}
function preset(key) {
  spec=JSON.parse(JSON.stringify(presets[key]));
  done=new Set();
  dirty=false;
  $('example').value=key;
  fields();
  refresh();
}
function snapshot(value) {
  // Nie przywracaj odhaczonych części na inną listwę ani po zmianie długości.
  return (value.result?.bars||[]).map(b=>[b.index,b.stock,value.kerf,
    ...b.ids.map(id=>[id,value.parts[id].size])]);
}
function encode() {
  return JSON.stringify({format:'docinka/1',spec,layout:snapshot(output),done:[...done].sort((a,b)=>a-b)},null,2);
}
function decode(raw) {
  const data=JSON.parse(raw);
  if(data?.format!=='docinka/1'||!Array.isArray(data.done)||!data.spec||
    Object.keys(data.spec).sort().join(',')!=='kerf,only,parts,shop,stock')throw Error('Zły format');
  const value=evaluate(data.spec);
  const completed=new Set(data.done);
  if(completed.size!==data.done.length||data.done.some(i=>!Number.isInteger(i)||i<0||i>=value.parts.length)||
    (completed.size&&!value.result)||JSON.stringify(snapshot(value))!==JSON.stringify(data.layout))
    throw Error('Układ lub oznaczenia nie pasują do danych');
  return {spec:data.spec,done:completed};
}
function notice(text,error=false) {
  $('file-notice').textContent=text;
  $('file-notice').classList.toggle('wrong',error);
}
$('edit').onclick=()=>{
  if(!confirm('Usunąć oznaczenia gotowych części i odblokować edycję? Przed zmianą możesz zapisać projekt.'))return;
  done.clear();
  for(const el of document.querySelectorAll('.rail input'))el.checked=false;
  dirty=true;
  lock();
};
$('add-stock').onclick=()=>{
  spec.stock.push('');fields();change();$('s'+(spec.stock.length-1)).focus();
};
$('add-part').onclick=()=>{
  spec.parts.push(['','','1']);fields();change();$('name'+(spec.parts.length-1)).focus();
};
$('shop').oninput=()=>{spec.shop=$('shop').value;change();};
$('kerf').oninput=()=>{spec.kerf=$('kerf').value;change();};
$('home-only').onchange=()=>{
  spec.only=$('home-only').checked;
  if(spec.only) {
    try {length(spec.shop,'shop','Nowa listwa');}
    catch {spec.shop='';$('shop').value='';}
  }
  change();
};
$('example').onchange=()=>{
  if(!replaceOK()){$('example').value='own';return;}
  preset($('example').value);
};
$('clear').onclick=()=>{if(replaceOK()){preset('own');$('length0').focus();}};
$('about').onclick=()=>$('help').showModal();
$('close').onclick=$('understand').onclick=()=>$('help').close();
$('jump').onclick=()=>{$('result').focus();$('result').scrollIntoView();};
$('back').onclick=()=>{(done.size?$('save'):$('home-only')).focus();document.querySelector('.editor').scrollIntoView();};
$('print').onclick=()=>window.print();
$('save').onclick=()=>{
  if(!output)return;
  const a=make('a');
  a.download='docinka.json';
  a.href=URL.createObjectURL(new Blob([encode()],{type:'application/json;charset=utf-8'}));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
  notice('Projekt docinka.json znajdziesz wśród pobranych plików.');
};
$('open').onclick=()=>$('upload').click();
$('upload').onchange=async()=>{
  const file=$('upload').files[0];
  if(!file)return;
  $('upload').value='';
  $('open').disabled=true;
  try {
    if(file.size>16384)throw Error();
    const next=decode(new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer()));
    if(!replaceOK())return;
    spec=next.spec;
    done=next.done;
    dirty=false;
    $('example').value='own';
    fields();
    refresh();
    notice('Wczytano projekt. Gotowe części · '+done.size+'.');
  } catch {
    notice('Nie można otworzyć projektu. Wybierz poprawny plik JSON z Docinki do 16 KiB. Zachowano bieżące dane.',true);
  } finally {$('open').disabled=false;}
};
try {
  plan=makePlanner(binary);
  preset('shelf');
  if(!output?.result)throw Error();
  $('status').textContent='AIM · działa lokalnie';
  $('work').hidden=false;
  $('failure').hidden=true;
  $('open').disabled=false;
} catch {
  $('status').textContent='AIM niedostępny';
  $('save').disabled=true;
}
