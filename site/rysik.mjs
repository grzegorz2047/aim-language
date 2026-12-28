import {catalog, download, run} from './catalog-engine.mjs';

const $ = id => document.getElementById(id);
const names = ['Koło','Prostokąt','Trójkąt','Romb','Strzałka w górę','Strzałka w prawo',
  'Strzałka w dół','Strzałka w lewo','Plus','Krzyżyk','Potwierdzenie','Gwiazda','Nie rozpoznano'];
const pad=$('pad'), pen=pad.getContext('2d'), pixels=$('grid').getContext('2d');

// Kontury używane też w examples/lab10/strokes.py, bez danych użytkownika.
function orbit(n) {
  return Array.from({length:n+1},(_,i)=>{
    const a=2*Math.PI*i/n, r=n===10 && i%2 ? .22 : .5;
    return [.5+r*Math.sin(a),.5-r*Math.cos(a)];
  });
}
function arrow(turns) {
  let a=[[[0,.5],[1,.5]],[[.56,0],[1,.5],[.56,1]]];
  while (turns--) a=a.map(p=>p.map(([x,y])=>[1-y,x]));
  return a;
}
const templates=[
  [orbit(40)], [[[0,0],[1,0],[1,1],[0,1],[0,0]]], [[[.5,0],[1,1],[0,1],[.5,0]]],
  [[[.5,0],[1,.5],[.5,1],[0,.5],[.5,0]]], arrow(3),arrow(0),arrow(1),arrow(2),
  [[[0,.5],[1,.5]],[[.5,0],[.5,1]]], [[[0,0],[1,1]],[[1,0],[0,1]]],
  [[[0,.56],[.32,1],[1,0]]], [orbit(10)]
];

function icon(label,color) {
  const d=templates[label].map(p=>'M'+p.map(point=>point.map(x=>+(3+18*x).toFixed(3)).join(' ')).join('L')).join('');
  const geometry=label===0?'<circle cx="12" cy="12" r="9"/>':'<path d="'+d+'"/>';
  return '<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 24 24" fill="none" stroke="'+
    color+'" color="'+color+'" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><title>'+names[label]+'</title>'+geometry+'</svg>';
}

function even(n) {
  const k=Math.floor(n);
  return n-k===.5?k+(k&1):Math.round(n);
}

function raster(lines) {
  const out=new Uint8ClampedArray(256);
  const pts=lines.flat(), xs=pts.map(p=>p[0]), ys=pts.map(p=>p[1]);
  const x0=Math.min(...xs), y0=Math.min(...ys);
  const w=Math.max(...xs)-x0, h=Math.max(...ys)-y0;
  if (!pts.length || Math.max(w,h)<8) return out;
  const min=.28*Math.max(w,h);
  const norm=([x,y])=>[(x-x0-w/2)*11.5/Math.max(w,min)+7.5,(y-y0-h/2)*11.5/Math.max(h,min)+7.5];
  for (const line of lines) {
    let [x,y]=norm(line[0]);
    for (let i=1;i<Math.max(2,line.length);i++) {
      const [u,v]=norm(line[i]||line[0]);
      const n=Math.max(1,Math.ceil(3*Math.max(Math.abs(u-x),Math.abs(v-y))));
      for (let j=0;j<=n;j++) {
        const a=x+(u-x)*j/n, b=y+(v-y)*j/n;
        const col=even(a), row=even(b);
        for (let py=row-1;py<=row+1;py++) for (let px=col-1;px<=col+1;px++) {
          const index=16*py+px;
          out[index]=Math.max(out[index],255*(1.3-Math.hypot(a-px,b-py)));
        }
      }
      x=u; y=v;
    }
  }
  return out;
}

let lines=[], selected=null, pointer=null, answer=null, model=null, revision=0, pending=false;
const history=[];
function remember() {
  history.push({lines,selected});
  if (history.length>48) history.shift();
}

function paint() {
  pen.clearRect(0,0,pad.width,pad.height);
  pen.lineCap=pen.lineJoin='round';
  pen.lineWidth=16;
  pen.strokeStyle='#76f1cc';
  for (const line of lines) {
    if (line.length === 1) {
      pen.beginPath(); pen.arc(...line[0],8,0,Math.PI*2); pen.fillStyle=pen.strokeStyle; pen.fill();
      continue;
    }
    pen.beginPath();
    pen.moveTo(...line[0]);
    for (const p of line) pen.lineTo(...p);
    pen.stroke();
  }
  $('blank').hidden=!!lines.length;
  $('undo').disabled=!history.length || pointer!==null;
  $('clear').disabled=!lines.length || pointer!==null;
  for (const [index,button] of [...$('shapes').children].entries()) {
    button.setAttribute('aria-pressed',String(selected===index));
    button.disabled=pointer!==null;
  }
}

function show(name,note,code=null) {
  answer=code!==null && code<12 ? code : null;
  $('name').textContent=name;
  $('note').textContent=note;
  $('code').textContent=code===null?'':'ID '+code;
  $('save').disabled=answer===null;
  $('preview').innerHTML=answer===null?'·':icon(answer,$('color').value);
}

function recalculate() {
  revision++;
  paint();
  const data=raster(lines), img=pixels.createImageData(16,16);
  data.forEach((v,i)=>img.data.set([118,241,204,v],i*4));
  pixels.putImageData(img,0,0);
  if (!data.some(Boolean)) return show('Brak szkicu','Narysuj większy znak lub wybierz wzór.');
  show(model?'Rozpoznaję…':'Wczytuję model…','Obliczenia odbywają się w przeglądarce.');
  if (!pending) infer(data);
}

async function infer(data) {
  const current=revision;
  pending=true;
  try {
    if (!model) {
      const entry=(await catalog()).find(p=>p.id==='lab10/rysik.aim');
      if (!entry) throw Error('Brak modelu Rysika w katalogu. Zaktualizuj stronę.');
      const compiled=new Uint8Array(await (await download(entry)).arrayBuffer());
      model={entry,compiled};
    }
    const result=await run(model.entry,{input:Array.from(data)},{compiled:model.compiled});
    const values=Object.fromEntries(result.outputs.map(p=>[p.name,p.values[0]]));
    const code=values.output;
    if (values.length!==1 || values.status!==0 || !names[code]) throw Error('Model zwrócił niepoprawne dane.');
    if (revision===current) show(names[code],code===12?'Uprość szkic lub wybierz wzór.':'Sprawdź kształt przed pobraniem.',code);
  } catch (e) {
    if (revision===current) show('Błąd modelu',e.message);
  } finally {
    pending=false;
    // Nigdy nie pokazuj starej odpowiedzi, jeżeli w tym czasie zmienił się szkic.
    if (current!==revision && pointer===null) recalculate();
  }
}

function loadTemplate(index) {
  remember();
  lines=templates[index].map(p=>p.map(([x,y])=>[260+440*x,80+440*y]));
  selected=index;
  recalculate();
}
templates.forEach((_,i)=>{
  const button=document.createElement('button');
  button.type='button';
  button.title=names[i];
  button.setAttribute('aria-label',names[i]);
  button.innerHTML=icon(i,'currentColor');
  button.onclick=()=>loadTemplate(i);
  $('shapes').append(button);
});

function point(e) {
  const box=pad.getBoundingClientRect();
  const ratio=z=>Math.max(0,Math.min(1,z));
  return [pad.width*ratio((e.clientX-box.x)/box.width),pad.height*ratio((e.clientY-box.y)/box.height)];
}
let count;
pad.onpointerdown=e=>{
  if (pointer!==null || e.button!==0) return;
  count=selected === null ? lines.reduce((n,p)=>n+p.length,0) : 0;
  if (count>=8192) { $('note').textContent='Limit 8192 punktów. Cofnij kreskę lub wyczyść szkic.'; return; }
  pad.setPointerCapture(e.pointerId);
  pointer=e.pointerId;
  revision++;
  remember();
  if (selected !== null) lines = [];
  count++;
  lines=[...lines,[point(e)]];
  selected=null;
  paint();
  show('Rysujesz…','Puść, aby rozpoznać znak.');
};
pad.onpointermove=e=>{
  if (e.pointerId!==pointer || count>=8192) return;
  const p=point(e), line=lines.at(-1), [x,y]=line.at(-1);
  if (Math.hypot(p[0]-x,p[1]-y)<1.5) return;
  count++;
  line.push(p);
  paint();
};
pad.onpointerup=pad.onlostpointercapture=pad.onpointercancel=e=>{
  if (e.pointerId!==pointer) return;
  if (e.type==='pointerup') pad.onpointermove(e);
  pointer=null;
  recalculate();
};
$('undo').onclick=()=>{
  ({lines,selected}=history.pop());
  recalculate();
};
$('clear').onclick=()=>{
  remember();
  lines=[];
  selected=null;
  recalculate();
};
$('color').oninput=()=>{
  if (answer!==null) $('preview').innerHTML=icon(answer,$('color').value);
};
$('save').onclick=()=>{
  if (answer===null) return;
  const file=new Blob([icon(answer,$('color').value)],{type:'image/svg+xml'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(file);
  a.download='rysik-'+answer+'.svg';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
};
loadTemplate(5);
