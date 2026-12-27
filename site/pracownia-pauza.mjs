// RIFF/WAVE PCM16. Keep source samples in a byte view, never resample them.
const maxBytes = 16*1024*1024;
const sec = (n,hz) => (n/hz).toFixed(3).replace('.',',')+' s';
const u24 = (a,p) => a[p] + 256*a[p+1] + 65536*a[p+2];

export function wave(bytes) {
  const view = new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const u32 = n => view.getUint32(n,true);
  const u16 = n => view.getUint16(n,true);
  const code = n => String.fromCharCode(...bytes.subarray(n,n+4));
  const invalid = 'Wybierz klasyczny WAV PCM 16-bit, mono lub stereo, do 60 s.';
  if (bytes.length>maxBytes || bytes.length<44 || code(0)!=='RIFF' || code(8)!=='WAVE' ||
      u32(4)+8!==bytes.length) throw Error(invalid);
  let channels, hz, pcm, pos=12;
  while (pos+8<=bytes.length) {
    const name=code(pos), size=u32(pos+4);
    pos+=8;
    if (pos+size>bytes.length) throw Error('Brakuje danych w WAV.');
    if (name==='fmt ') {
      if (size>=16 && u16(pos+14)===24) {
        throw Error('To WAV 24-bitowy. Wyeksportuj kopię jako WAV PCM 16-bitowy w edytorze dźwięku i otwórz ją tutaj. Zachowaj oryginał.');
      }
      if (hz || size<16 || u16(pos)!==1 || u16(pos+14)!==16) throw Error(invalid);
      channels=u16(pos+2);
      hz=u32(pos+4);
      if (![1,2].includes(channels) || hz<8000 || hz>65535 || u16(pos+12)!==channels*2 ||
          u32(pos+8)!==hz*channels*2) throw Error(invalid);
    }
    if (name==='data') {
      if (pcm || !size) throw Error(invalid);
      pcm=bytes.subarray(pos,pos+size);
    }
    pos+=size+size%2;
  }
  if (!hz || !pcm || pos!==bytes.length || pcm.length%(2*channels)) throw Error(invalid);
  const n=pcm.length/(2*channels);
  if (n>60*hz) throw Error('Wypróbuj fragment do 60 sekund.');
  return {hz,channels,pcm,n};
}

export function header(hz,channels,size) {
  const data = new Uint8Array(44);
  const view = new DataView(data.buffer);
  const str = (i,s) => data.set(new TextEncoder().encode(s),i);
  const u32 = (i,n) => view.setUint32(i,n,true);
  const u16 = (i,n) => view.setUint16(i,n,true);
  str(0,'RIFF'); u32(4,36+size); str(8,'WAVEfmt '); u32(16,16);
  u16(20,1); u16(22,channels); u32(24,hz); u32(28,hz*channels*2);
  u16(32,channels*2); u16(34,16); str(36,'data'); u32(40,size);
  return data;
}

function example() {
  const hz=16000, n=10*hz, pcm=new Uint8Array(n*4);
  const v=new DataView(pcm.buffer);
  let seed=913;
  const next=()=> (seed=(Math.imul(seed,1664525)+1013904223)>>>0) >>> 16;
  for (const [a,b,ch] of [[1300,2250,0],[2490,3070,1],[5250,6800,0],[8300,8500,1]]) {
    for (let i=a*16; i<b*16; i++) {
      const t=(i-a*16)/((b-a)*16);
      const volume=200+Math.round(900*Math.sin(27*t)**2);
      v.setInt16(i*4+ch*2,(next()&1 ? 1 : -1)*(volume+next()%900),true);
    }
  }
  return {hz,n,pcm,channels:2};
}

export function scan({hz,channels,pcm,n}, db) {
  const threshold=Math.floor(32768*10**(db/20)), floor=Math.ceil(.02*hz);
  const data=new DataView(pcm.buffer,pcm.byteOffset,pcm.byteLength);
  const spans=[], peaks=new Uint16Array(450);
  let start=-1;
  for (let i=0;i<n;i++) {
    const offset=i*channels*2;
    let value=Math.abs(data.getInt16(offset,true));
    if (channels===2) value=Math.max(value,Math.abs(data.getInt16(offset+2,true)));
    const bin=Math.floor(i*peaks.length/n);
    if (value>peaks[bin]) peaks[bin]=value;
    if (value<=threshold) {
      if (start<0) start=i;
    } else if (start>=0) {
      if (i-start>=floor) spans.push([start,i]);
      start=-1;
    }
  }
  if (start>=0 && n-start>=floor) spans.push([start,n]);
  return {spans,peaks};
}

export async function plan(audio, options, infer) {
  const {minimum,keep,db,scope}=options;
  if (![minimum,keep,db,scope].every(Number.isInteger) || minimum<20 || minimum>65535 ||
      keep<1 || keep>8000 || keep>=minimum || db< -90 || db> -20 || ![1,2,4,6,7].includes(scope)) {
    throw Error('Minimum od 20 do 65535 ms. Zostaw od 1 do 8000 ms i mniej niż minimum. Próg od −90 do −20 dBFS.');
  }
  const {hz,n}=audio;
  const {spans,peaks}=scan(audio,db);
  const data=new Uint8Array(spans.length*10), view=new DataView(data.buffer);
  spans.forEach(([a,b],i)=>{
    [Math.floor((b-a)*1000/hz), minimum, keep, hz].forEach((value,k)=>view.setUint16(i*10+2*k,value,true));
    data[i*10+8]=a===0 ? (b===n ? 0 : 2) : b===n ? 4 : 1;
    data[i*10+9]=scope;
  });
  const result=spans.length ? await infer(data) : null;
  const cuts=[];
  spans.forEach(([a,b],i)=>{
    const part=result[7*i];
    if (!part) return;
    const left=u24(result,7*i+1), right=u24(result,7*i+4);
    if (part!==data[i*10+8] || !(part&scope) || left+right!==Math.ceil(keep*hz/1000) ||
        left+right>=b-a || (b-a)*1000<minimum*hz || (part===2 && left) || (part===4 && right)) {
      throw Error('Niespójna granica cięcia. Wstrzymano zapis.');
    }
    cuts.push({a,b,from:a+left,to:b-right,selected:true});
  });
  const silent=spans.length===1 && spans[0][0]===0 && spans[0][1]===n;
  const hint = !cuts.length && !silent && db< -20 && (scope&1) && (n-2)*1000>=minimum*hz
    ? 'Jeśli w przerwach słychać szum, przesuń próg nieco bliżej zera'+(db===-48?' (spróbuj −42 dBFS)':'')+'. Przelicz cięcia i sprawdź, czy słychać ciche głoski.'
    : !cuts.length ? 'Brak cięć dla tych ustawień. Sprawdź minimum i zakres.' : '';
  return {peaks,cuts,hint};
}

export function render({pcm,hz,channels},cuts) {
  const parts=[];
  let pos=0, size=pcm.length;
  for (const {from,to,selected} of cuts) {
    if (!selected) continue;
    const a=from*channels*2, b=to*channels*2;
    if (pos>a || a>=b || b>pcm.length) throw Error('Niepoprawny plan montażu.');
    parts.push(pcm.subarray(pos,a));
    pos=b;
    size-=b-a;
  }
  parts.push(pcm.subarray(pos));
  return new Blob([header(hz,channels,size),...parts],{type:'audio/wav'});
}

function display(canvas,peaks,cuts,n) {
  const ctx=canvas.getContext('2d');
  ctx.fillStyle='#153c37';
  ctx.fillRect(0,0,1800,224);
  const top=Math.max(1,...peaks);
  ctx.fillStyle='#74dec2';
  for (let i=0;i<peaks.length;i++) {
    const h=1+Math.round(peaks[i]*95/top);
    ctx.fillRect(i*4,112-h,3,2*h);
  }
  for (const c of cuts) if (c.selected) {
    const x=1800*c.from/n, w=1800*(c.to-c.from)/n;
    ctx.fillStyle='#ffcb6e45';
    ctx.fillRect(x,0,w,224);
    ctx.fillStyle='#ffcf74';
    ctx.fillRect(x,0,2,224);
    ctx.fillRect(x+w-2,0,2,224);
    ctx.fillRect(x,109,w,6);
  }
}

export async function init({$,task,asset,open,run,download,bindFile}) {
  const model=await open(await asset('gap.onnx'));
  const opts=()=>({
    minimum:$('p-min').valueAsNumber, keep:$('p-keep').valueAsNumber,
    db:$('p-db').valueAsNumber, scope:Number($('p-scope').value)
  });
  const players=[$('p-before'),$('p-after')];
  let audio, label, active, rendered;
  function play(el,blob) {
    el.pause();
    if (el.hasAttribute('src')) URL.revokeObjectURL(el.src);
    el.removeAttribute('src');
    if (blob) el.src=URL.createObjectURL(blob);
    el.load();
  }
  for (const player of players) player.onplay=()=>players.filter(p=>p!==player).forEach(p=>p.pause());
  function refresh() {
    const {hz,n}=audio, {cuts,peaks}=active;
    let saved=0, count=0;
    for (const c of cuts) if (c.selected) {saved+=c.to-c.from; count++;}
    $('p-reduction').textContent='Krócej o '+sec(saved,hz);
    $('p-timing').textContent=sec(n,hz)+' → '+sec(n-saved,hz);
    $('p-count').textContent='Wybrane cięcia · '+count+' z '+cuts.length;
    $('p-toggle').textContent=count===cuts.length?'Pomiń wszystkie':'Zaznacz wszystkie';
    $('p-toggle').hidden=!cuts.length;
    $('p-export').disabled=$('p-labels').disabled=!count;
    display($('p-wave'),peaks,cuts,n);
    rendered=render(audio,cuts);
    play(players[1],rendered);
  }
  function invalidate() {
    $('p-hint').textContent='Ustawienia zmienione. Wybierz Przelicz cięcia.';
    $('p-cuts').replaceChildren();
    $('p-export').disabled=$('p-labels').disabled=true;
    $('p-toggle').hidden=true;
    $('p-count').textContent='Cięcia';
    $('p-reduction').textContent='Do przeliczenia';
    $('p-timing').textContent='';
    if (active) display($('p-wave'),active.peaks,[],audio.n);
    play(players[1],null);
    active=rendered=null;
  }
  async function load(src,title) {
    const result=await plan(src,opts(),rows=>run(model,rows,10,7));
    const {hz,channels}=src;
    audio=src; label=title; active=result;
    $('p-name').textContent=title;
    $('p-meta').textContent=hz+' Hz · '+(channels===2?'stereo':'mono');
    $('p-hint').textContent=active.hint;
    play(players[0],render(audio,[]));
    const table=$('p-cuts');
    table.replaceChildren();
    for (const [i,c] of active.cuts.entries()) {
      const row=document.createElement('tr');
      const box=document.createElement('input');
      box.type='checkbox'; box.checked=true;
      box.setAttribute('aria-label','Skróć przerwę '+(i+1));
      box.onchange=()=>{ c.selected=box.checked; refresh(); };
      const first=document.createElement('label');
      first.append(box,' '+(i+1));
      row.insertCell().append(first);
      for (const value of [c.a,c.b-c.a,c.b-c.a-(c.to-c.from),c.to-c.from]) {
        row.insertCell().textContent=sec(value,hz);
      }
      table.append(row);
    }
    refresh();
  }
  for (const id of ['p-min','p-db','p-keep','p-scope']) $(id).oninput=invalidate;
  $('p-toggle').onclick=()=>{
    const chosen=active.cuts.some(c=>!c.selected);
    active.cuts.forEach(c=>c.selected=chosen);
    for (const box of $('p-cuts').querySelectorAll('input')) box.checked=chosen;
    refresh();
  };
  $('p-labels').onclick=()=>{
    const rows=active.cuts.map((c,i)=>c.selected?
      (c.from/audio.hz).toFixed(9)+'\t'+(c.to/audio.hz).toFixed(9)+'\tPauza '+(i+1)+'\n':'');
    download(new Blob(rows,{type:'text/plain;charset=utf-8'}),'pauzy.txt');
  };
  $('p-export').onclick=()=>download(rendered,'krocej.wav');
  $('p-scan').onclick=()=>task(()=>load(audio,label));
  bindFile('p-open','p-file',task,async file=>{
    if (file.size>maxBytes) throw Error('Wybierz WAV do 16 MiB.');
    const src=wave(new Uint8Array(await file.arrayBuffer()));
    await load(src,file.name);
  });
  const demo=()=>load(example(),'Próba techniczna · szum bez mowy');
  $('p-demo').onclick=()=>task(demo);
  await demo();
}
