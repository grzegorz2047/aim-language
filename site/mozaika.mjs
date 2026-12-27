import {palette,correct,reducePalette,serialize,readStock,materials} from './project.mjs';
import {preview,printSheets} from './print.mjs';

const $=id=>document.getElementById(id);
const board=$('board'), viewport=$('viewport');
const buttons=[...document.querySelectorAll('[data-view]')];
const history=[];
let source={file:null,id:0}, nextId=0, project, saved, worker, pending;
let view='edit', selected=null, zoom=0, scale=1, row=0;
let done=new Set(), storageKey=null, loadingRows=false;
let stock=Array(24).fill(0);

function message(text='') {
  $('message').hidden=!text;
  $('message').textContent=text;
}

function download(name,blob) {
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a');
  a.href=url;
  a.download=name;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),60000);
}

function title() {
  return source.file?.name.replace(/\.[^.]+$/,'') || 'Tukan';
}

function appearance(node,swatch) {
  node.style.setProperty('--color',swatch.color);
  node.style.setProperty('--label',swatch.ink);
}

function swatchButton(id,k,action) {
  const c=palette[k], button=document.createElement('button');
  button.type='button';
  button.textContent=c.symbol;
  button.title=c.symbol+' · '+c.name+' #'+c.hex;
  button.setAttribute('aria-label',(id==='paint'?'Użyj koloru ':'Dostępny kolor ')+button.title);
  button.onclick=action;
  appearance(button,c);
  $(id).append(button);
  return button;
}

const activeButtons=palette.map((_,k)=>swatchButton('palette',k,()=>{
  const flags=project.allowed.slice();
  flags[k]=1-flags[k];
  configure({allowed:flags});
}));
const paintButtons=palette.map((_,k)=>swatchButton('paint',k,()=>paint(k)));
$('focus').add(new Option('Każdy kolor',''));

function materialRows() {
  const {rows,missing}=materials(project.counts,stock);
  $('total').textContent=project.ids.length;
  $('used').textContent=rows.filter(r=>r.need).length;
  $('missing').textContent=missing;
  $('materials').replaceChildren();
  $('focus').length=1;
  for (const [k,r] of rows.entries()) {
    if (!r.need) continue;
    $('focus').add(new Option(r.symbol+' · '+r.name,k));
    const box=document.createElement('div'), label=document.createElement('label');
    box.className='material';
    const swatch=document.createElement('span');
    swatch.className='swatch';
    appearance(swatch,r);
    swatch.textContent=r.symbol;
    label.append(swatch,document.createTextNode(r.name));
    label.title='#'+r.hex;
    const input=document.createElement('input');
    input.type='number';
    input.min=0;
    input.max=999999;
    input.step=1;
    input.inputMode='numeric';
    input.id='stock-'+k;
    input.placeholder='0';
    input.value=r.have||'';
    input.setAttribute('aria-label','Mam · '+r.name);
    label.htmlFor=input.id;
    const need=document.createElement('span'), buy=document.createElement('span');
    need.textContent=r.need;
    function update() {
      buy.textContent=stock[k]>=r.need?'–':r.need-stock[k];
      buy.className=stock[k]<r.need?'buy':'';
      $('missing').textContent=materials(project.counts,stock).missing;
    }
    input.oninput=()=>{
      if (!input.validity.valid) return;
      stock[k]=Number(input.value);
      update();
    };
    input.onblur=()=>{
      if (!input.validity.valid) {
        input.value=stock[k]||'';
        message('Zachowano poprzednią ilość. Wpisz od 0 do 999999 sztuk.');
      }
    };
    update();
    box.append(label,need,input,buy);
    $('materials').append(box);
  }
}

function updateControls() {
  const locked=!!pending || !project;
  for (const id of ['save','print','preview','edge','level','restrict','all','export','stock-file','clear',
                    'minus','plus','fit','symbols','remember','prev','next','done','focus']) $(id).disabled=locked;
  for (const id of ['photo','open','demo']) $(id).disabled=!!pending;
  for (const button of [...buttons,...activeButtons]) button.disabled=locked;
  $('undo').disabled=locked || !history.length;
  $('busy').hidden=!pending;
  board.tabIndex=locked?-1:0;
  if (!project) return;
  $('edge').value=project.edge;
  $('level').value=project.level;
  $('enabled-count').textContent=project.allowed.reduce((a,b)=>a+b)+' z 24';
  for (const [k,button] of activeButtons.entries()) {
    button.setAttribute('aria-pressed',String(!!project.allowed[k]));
    paintButtons[k].disabled=locked || !project.allowed[k];
  }
  $('dims').textContent=project.width+' × '+project.height+' pól';
  $('edits').textContent='Poprawki ręczne · '+project.edits.size+(saved===project?'':' · Niezapisane zmiany');
  $('title').textContent=title();
  $('source-kind').textContent=source.file ? (source.file.name.toLowerCase().endsWith('.mozaika')?'Projekt':'Zdjęcie'):'Przykład';
  updateView();
}

function updateView() {
  for (const button of buttons) button.setAttribute('aria-pressed',String(button.dataset.view===view));
  $('edit-controls').hidden=view!=='edit';
  $('build-controls').hidden=view!=='build';
  $('rgb-help').hidden=view!=='source';
  $('paint').hidden=selected===null;
  $('symbols').disabled=!!pending || view==='source';
  const base='Popraw pojedyncze pole';
  $('cell').textContent=base;
  $('reset-cell').disabled=!!pending || !project.edits.has(selected);
  if (selected!==null) {
    const k=project.ids[selected];
    $('cell').textContent='Rząd '+(1+Math.floor(selected/project.width))+' · Kolumna '+
      (1+selected%project.width)+' · '+palette[k].symbol+' '+palette[k].name;
    paintButtons.forEach((button,id)=>button.setAttribute('aria-pressed',String(k===id)));
  }
  if (view==='build') {
    $('row-label').textContent='Rząd '+(row+1)+' z '+project.height;
    $('completion').textContent='Gotowe '+done.size+' / '+project.height;
    $('done').textContent=done.has(row)?'Odznacz':'✓ Gotowe';
    $('remember').disabled=!!pending || !storageKey;
    $('done').disabled=!!pending || loadingRows;
    $('prev').disabled=!!pending || row===0;
    $('next').disabled=!!pending || row===project.height-1;
  }
}

function redraw() {
  if (!project || board.hidden) return;
  const {width:w,height:h,ids,rgb}=project;
  const space=2*parseFloat(getComputedStyle(viewport).paddingLeft);
  const fit=Math.min((viewport.clientWidth-space)/w,(viewport.clientHeight-space)/h,35);
  scale=zoom || Math.max(1,fit);
  const cell=Math.ceil(scale), W=cell*w, H=cell*h;
  if (board.width!==W) board.width=W;
  if (board.height!==H) board.height=H;
  board.style.width=w*scale+'px';
  board.style.height=h*scale+'px';
  const ctx=board.getContext('2d',{alpha:false});
  const symbols=$('symbols').checked && view!=='source' && cell>=11;
  const focus=view==='build' && $('focus').value!==''?Number($('focus').value):null;
  ctx.font='700 '+Math.round(cell*.66)+'px monospace';
  ctx.textAlign='center';
  ctx.textBaseline='middle';
  for (let p=0;p<ids.length;p++) {
    const x=(p%w)*cell,y=Math.floor(p/w)*cell,c=palette[ids[p]];
    ctx.fillStyle=view==='source'?'rgb('+rgb[3*p]+','+rgb[3*p+1]+','+rgb[3*p+2]+')':c.color;
    ctx.fillRect(x,y,cell,cell);
    if (symbols) {
      ctx.fillStyle=c.ink;
      ctx.fillText(c.symbol,x+cell/2,y+cell/2);
    }
    if (focus!==null && focus!==ids[p]) {
      ctx.fillStyle='#fff9';
      ctx.fillRect(x,y,cell,cell);
    }
  }
  if (view!=='source' && cell>=8) {
    ctx.fillStyle='#17252133';
    for (let x=0;x<W;x+=cell) ctx.fillRect(x,0,1,H);
    for (let y=0;y<H;y+=cell) ctx.fillRect(0,y,W,1);
  }
  if (view==='build') {
    ctx.fillStyle='#0a1a2a99';
    ctx.fillRect(0,0,W,row*cell);
    ctx.fillRect(0,(row+1)*cell,W,H);
    ctx.fillStyle='#ffce55';
    ctx.fillRect(0,row*cell,W,1);
    ctx.fillRect(0,(row+1)*cell-1,W,1);
  } else if (view==='edit' && selected!==null) {
    const x=(selected%w)*cell,y=Math.floor(selected/w)*cell;
    for (const [gap,color] of [[-1,'#111'],[1,'#fff']]) {
      ctx.strokeStyle=color;
      ctx.lineWidth=2;
      ctx.strokeRect(x+gap,y+gap,cell-gap*2,cell-gap*2);
    }
  }
}

function reveal() {
  const x=view==='edit' && selected!==null ? (selected%project.width+.5)*scale : null;
  const y=view==='build' ? (row+.5)*scale : selected===null?null:(Math.floor(selected/project.width)+.5)*scale;
  const bounds=viewport.getBoundingClientRect(), canvas=board.getBoundingClientRect();
  if (x!==null && (canvas.left+x<bounds.left+scale || canvas.left+x>bounds.right-scale))
    viewport.scrollLeft+=canvas.left+x-bounds.left-viewport.clientWidth/2;
  if (y!==null && (canvas.top+y<bounds.top+scale || canvas.top+y>bounds.bottom-scale))
    viewport.scrollTop+=canvas.top+y-bounds.top-viewport.clientHeight/2;
}

function apply(result,origin=source,mode='remember') {
  if (mode==='new') {
    source=origin;
    saved=result;
    history.length=0;
    zoom=0;
    $('symbols').checked=false;
  } else if (mode==='remember') {
    history.push(project);
    if (history.length>32) history.shift();
    if (project.edge!==result.edge) zoom=0;
  }
  project=result;
  selected=null;
  view='edit';
  row=0;
  done=new Set();
  storageKey=null;
  loadingRows=false;
  $('remember').checked=false;
  board.hidden=false;
  materialRows();
  updateControls();
  redraw();
}

function finish(error) {
  pending=null;
  updateControls();
  if (error) message(error);
}

function stop() {
  if (!pending || !worker) return;
  worker.onmessage=worker.onerror=null;
  worker.terminate();
  worker=null;
  finish('Anulowano obliczenia. Poprzedni wzór pozostaje bez zmian.');
}

function run(origin,config) {
  if (pending) return;
  message();
  pending={origin,config};
  $('stage').textContent='Przygotowanie…';
  $('progress').value=0;
  updateControls();
  try {
    if (!worker) {
      worker=new Worker('./mosaic-worker.mjs',{type:'module'});
      worker.onmessage=({data})=>{
        if (!pending) return;
        if (data.type==='progress') {
          $('progress').value=data.done/data.total;
          $('stage').textContent=data.stage+(data.done?' · '+Math.round(data.done/data.total*100)+'%':'…');
        } else if (data.type==='error') {
          finish(data.message);
        } else if (data.type==='result') {
          const {origin,config}=pending;
          pending=null;
          apply(data.result,origin,config?'remember':'new');
        }
      };
      worker.onerror=()=>{
        worker?.terminate();
        worker=null;
        finish('Nie można uruchomić obliczeń w tle. Sprawdź połączenie lub pobierz program ponownie.');
      };
    }
    worker.postMessage({id:origin.id,file:origin.file,config});
  } catch {
    finish('Nie można użyć tej przeglądarki do pracy w tle.');
  }
}

function openFile(file) {
  if (pending || (project && saved!==project && !confirm('Otworzyć inny obraz i porzucić niezapisane zmiany?'))) return;
  run({file,id:++nextId});
}

function configure(changes) {
  if (!project || pending) return;
  const {edge=project.edge,level=project.level,allowed=project.allowed}=changes;
  if (!allowed.includes(1)) return message('Zostaw przynajmniej jeden kolor.');
  if (edge===project.edge && level===project.level && allowed.every((v,k)=>v===project.allowed[k])) return;
  const edits=edge===project.edge ? new Map([...project.edits].filter(([,k])=>allowed[k])) : new Map();
  if (edits.size<project.edits.size && !confirm('Zmiana usunie poprawki w '+(project.edits.size-edits.size)+
      ' polach. Możesz ją cofnąć. Kontynuować?')) return updateControls();
  run(source,{edge,level,allowed,edits});
}

function paint(k) {
  if (pending || selected===null || view!=='edit') return;
  if (k!==null && !project.allowed[k]) return message('Wybierz dostępny kolor.');
  message();
  const next=correct(project,selected,k);
  if (next!==project) {
    const pos=selected;
    apply(next);
    selected=pos;
    updateView();
    redraw();
  }
}

for (const [button,input] of [['photo','photo-file'],['open','project-file'],['stock-file','stock']]) {
  $(button).onclick=()=>$(input).click();
  $(input).onchange=async()=>{
    const file=$(input).files[0];
    $(input).value='';
    if (!file) return;
    if (input!=='stock') return openFile(file);
    try {
      if (file.size>16384) throw Error('Plik zapasów jest zbyt duży.');
      const next=readStock(await file.text());
      stock=next;
      materialRows();
      message();
    } catch (e) { message(e.message); }
  };
}

document.addEventListener('dragover',event=>event.preventDefault());
document.addEventListener('drop',event=>{
  event.preventDefault();
  if (event.dataTransfer.files.length===1) openFile(event.dataTransfer.files[0]);
  else message('Przeciągnij jeden obraz lub jeden projekt.');
});
$('demo').onclick=()=>openFile(null);
$('edge').onchange=()=>configure({edge:Number($('edge').value)});
$('level').onchange=()=>configure({level:Number($('level').value)});
$('restrict').onclick=()=>configure({allowed:reducePalette(project.counts)});
$('all').onclick=()=>configure({allowed:Array(24).fill(1)});
$('cancel').onclick=stop;
$('undo').onclick=()=>{ if (history.length && !pending) { message(); apply(history.pop(),source,'undo'); } };
$('reset-cell').onclick=()=>paint(null);
$('clear').onclick=()=>{ stock=Array(24).fill(0); materialRows(); message(); };
$('export').onclick=()=>download('materialy.csv',new Blob([materials(project.counts,stock).csv],{type:'text/csv;charset=utf-8'}));
$('save').onclick=()=>{
  if (!project || pending) return;
  try {
    download(title()+'.mozaika',new Blob([serialize(project)],{type:'application/json'}));
    saved=project;
    updateControls();
    $('edits').textContent='Przekazano projekt do pobrania. Sprawdź zapis pliku.';
  } catch (e) { message(e.message); }
};
$('preview').onclick=()=>{
  const name=title()+'.png';
  preview(project).toBlob(blob=>blob?download(name,blob):message('Nie można zapisać obrazu PNG.'));
};

function pages() {
  if (project) return printSheets($('pages'),project,title(),stock);
}
window.addEventListener('beforeprint',()=>{ if (!$('pages').childElementCount) pages(); });
window.addEventListener('afterprint',()=>$('pages').replaceChildren());
$('print').onclick=async()=>{
  const image=pages();
  await image.decode().catch(()=>{});
  window.print();
};
window.addEventListener('beforeunload',event=>{
  if (project && saved!==project) { event.preventDefault(); event.returnValue=true; }
});

function select(pos) {
  if (!project || pending || view==='source') return;
  if (view==='build') row=Math.floor(pos/project.width);
  else selected=pos;
  updateView();
  redraw();
  reveal();
}

function pointerCell(event) {
  const box=board.getBoundingClientRect();
  const x=Math.floor(project.width*(event.clientX-box.left)/box.width);
  const y=Math.floor(project.height*(event.clientY-box.top)/box.height);
  if (x>=0 && y>=0 && x<project.width && y<project.height) select(y*project.width+x);
}

board.onclick=pointerCell;
board.oncontextmenu=event=>{
  event.preventDefault();
  if (view!=='edit') return;
  pointerCell(event);
  paint(null);
};
board.onkeydown=event=>{
  if (!project || pending || view==='source' || event.ctrlKey || event.metaKey || event.altKey) return;
  const n=selected??0, w=project.width, h=project.height;
  const x=n%w, y=view==='build'?row:Math.floor(n/w);
  const moves={ArrowUp:Math.max(y-1,0)*w+x, ArrowDown:Math.min(y+1,h-1)*w+x,
               ArrowLeft:y*w+Math.max(0,x-1), ArrowRight:y*w+Math.min(w-1,x+1),
               Home:y*w, End:y*w+w-1};
  if (Object.hasOwn(moves,event.key)) {
    event.preventDefault();
    select(view==='edit' && selected===null?0:moves[event.key]);
  } else if (event.key==='Escape') {
    selected=null;
    updateView();
    redraw();
  } else if (event.key==='Enter' || event.key===' ') {
    event.preventDefault();
    if (view==='build') mark();
    else if (selected===null) select(0);
    else paintButtons[project.ids[selected]].focus();
  } else if (event.key==='Delete' || event.key==='Backspace') {
    event.preventDefault();
    paint(null);
  } else {
    const k=palette.findIndex(c=>c.symbol===event.key.toUpperCase());
    if (k>=0) paint(k);
  }
};

document.addEventListener('keydown',event=>{
  if (!(event.metaKey || event.ctrlKey) || event.target.matches('input,select,textarea')) return;
  const action={o:'open',s:'save',z:'undo',p:'print'}[event.key.toLowerCase()];
  if (action) { event.preventDefault(); $(action).click(); }
});

function changeZoom(value) {
  zoom=value?Math.max(1,Math.min(40,value,4096/project.edge)):0;
  if (zoom && zoom<11) $('symbols').checked=false;
  redraw();
  reveal();
}
$('minus').onclick=()=>changeZoom(Math.max(1,Math.floor(scale*.75)));
$('plus').onclick=()=>changeZoom(Math.ceil(scale*1.35));
$('fit').onclick=()=>{ $('symbols').checked=false; changeZoom(0); };
$('symbols').onchange=()=>{
  if ($('symbols').checked && scale<13) changeZoom(15);
  else redraw();
};
new ResizeObserver(redraw).observe(viewport);

// Progress is independent of the desktop file. Its optional key contains no
// photo, name or path. The digest includes the RGB cells and all corrections.
async function findProgress() {
  const current=project;
  if (storageKey || loadingRows || !crypto.subtle) return;
  loadingRows=true;
  try {
    const bytes=new TextEncoder().encode(serialize(current));
    const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
    if (project!==current) return;
    storageKey='aim.mozaika.rows/1/'+Array.from(digest,n=>n.toString(16).padStart(2,'0')).join('');
    const saved=localStorage.getItem(storageKey);
    if (saved===null) return;
    const values=JSON.parse(saved);
    if (!Array.isArray(values) || !values.every(v=>Number.isInteger(v) && v>=0 && v<project.height))
      throw Error();
    done=new Set(values);
    $('remember').checked=true;
    row=nextRow(-1);
    redraw();
    reveal();
  } catch {
    message('Nie można odtworzyć postępu. Układanie pozostaje dostępne w tej karcie.');
  } finally {
    if (project===current) {
      loadingRows=false;
      updateView();
    }
  }
}

function persistProgress() {
  if (!storageKey) return;
  try {
    if ($('remember').checked) localStorage.setItem(storageKey,JSON.stringify([...done]));
    else localStorage.removeItem(storageKey);
  } catch {
    $('remember').checked=false;
    message('Nie można zapisać postępu. Pozostanie dostępny w tej karcie.');
  }
}
function nextRow(start) {
  for (let i=1;i<=project.height;i++) {
    const candidate=(start+i)%project.height;
    if (!done.has(candidate)) return candidate;
  }
  return Math.max(0,start);
}
function mark() {
  if (loadingRows || pending || view!=='build') return;
  if (done.has(row)) done.delete(row);
  else {
    done.add(row);
    row=nextRow(row);
  }
  persistProgress();
  select(row*project.width);
}
$('done').onclick=mark;
$('remember').onchange=persistProgress;
$('prev').onclick=()=>select((row-1)*project.width);
$('next').onclick=()=>select((row+1)*project.width);
$('focus').onchange=redraw;
for (const button of buttons) button.onclick=()=>{
  view=button.dataset.view;
  selected=null;
  if (view==='build') findProgress();
  updateView();
  redraw();
  reveal();
};
run(source);
