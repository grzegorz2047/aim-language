'use strict';
const READ_LIMIT=1024*1024,MAX_EVENTS=20000,CLIP_SECONDS=12;
const pauseUI=()=>new Promise(resolve=>setTimeout(resolve,0));
function guard(stop) {if(stop?.aborted)throw new DOMException('Przerwano','AbortError');}
async function block(file,start,n,stop) {
  guard(stop);
  if(n<0||start<0||start+n>file.size||n>READ_LIMIT)throw Error('Niepoprawny rozmiar bloku WAV.');
  const raw=await file.slice(start,start+n).arrayBuffer();
  guard(stop);
  if(raw.byteLength!==n)throw Error('Plik zmienił się w czasie odczytu.');
  return new DataView(raw);
}
function tag(view,offset=0) {
  return String.fromCharCode(...new Uint8Array(view.buffer,view.byteOffset+offset,4));
}
async function openWave(file,stop) {
  const invalid='Wybierz WAV PCM 8, 16, 24 lub 32 bity albo WAV float32, mono lub stereo. Inny format wyeksportuj do WAV w edytorze audio.';
  if(file.size<44)throw Error(invalid);
  const header=await block(file,0,12,stop),kind=tag(header);
  if(!['RIFF','RF64'].includes(kind)||tag(header,8)!=='WAVE')throw Error(invalid);
  const n=header.getUint32(4,true);
  let pos=12,large=null,fmt=null,audio=null,chunks=0;
  if(kind==='RF64') {
    const ds=await block(file,12,36,stop);
    if(n!==0xffffffff||tag(ds)!=='ds64'||ds.getUint32(4,true)!==28||ds.getUint32(32,true)!==0||
       Number(ds.getBigUint64(8,true))+8!==file.size)throw Error('Wymagany RF64 z prostym nagłówkiem ds64.');
    large=Number(ds.getBigUint64(16,true));
    pos=48;
  } else if(n+8!==file.size)throw Error('Rozmiar z nagłówka WAV nie pasuje do pliku. Sprawdź, czy nagranie jest kompletne.');
  while(pos+8<=file.size) {
    if(++chunks>1024)throw Error('Plik ma ponad 1024 sekcje. Wyeksportuj prostą kopię WAV.');
    const h=await block(file,pos,8,stop),name=tag(h);
    let size=h.getUint32(4,true);
    pos+=8;
    if(name==='data'&&large!==null) {
      if(size!==0xffffffff)throw Error('Niezgodna długość RF64.');
      size=large;
    }
    if(!Number.isSafeInteger(size)||pos+size>file.size)throw Error('Niekompletny blok WAV.');
    if(name==='fmt ') {
      if(fmt||size<16)throw Error(invalid);
      const v=await block(file,pos,Math.min(40,size),stop);
      const u16=i=>v.getUint16(i,true),u32=i=>v.getUint32(i,true);
      let format=u16(0);
      const channels=u16(2),hz=u32(4),bytes=u16(12),bits=u16(14);
      if(format===65534) {
        const guid=[0,0,16,0,128,0,0,170,0,56,155,113];
        if(size<40||u16(16)<22||18+u16(16)>size||u16(18)>bits||
           guid.some((b,i)=>v.getUint8(28+i)!==b))throw Error(invalid);
        format=u32(24);
      }
      if(![1,2].includes(channels)||hz<8000||hz>192000||
        !(format===1&&[8,16,24,32].includes(bits)||format===3&&bits===32)||
        bytes!==channels*bits/8||u32(8)!==hz*bytes)throw Error(invalid);
      fmt={channels,hz,bytes,bits,float:format===3};
    }
    if(name==='data') {
      if(audio||!size)throw Error('Wymagana jedna niepusta sekcja audio WAV.');
      audio={offset:pos,size};
    }
    pos+=size+size%2;
  }
  if(pos!==file.size||!fmt||!audio||audio.size%fmt.bytes)throw Error('Nieprawidłowa lub niepełna struktura WAV.');
  const frames=audio.size/fmt.bytes;
  if(frames>fmt.hz*86400)throw Error('Nagranie przekracza 24 godziny. Podziel je w edytorze audio.');
  return {...fmt,...audio,file,frames,seconds:frames/fmt.hz,cells:Math.ceil(frames*50/fmt.hz)};
}

function reader(info) {
  if(info.float)return (v,i)=>{
    const x=v.getFloat32(i,true);
    if(!Number.isFinite(x))throw Error('Nagranie zawiera nieliczbowe próbki float32.');
    return Math.max(-1,Math.min(1,x));
  };
  if(info.bits===8)return (v,i)=>(v.getUint8(i)-128)/128;
  if(info.bits===16)return (v,i)=>v.getInt16(i,true)/32768;
  if(info.bits===24)return (v,i)=>(v.getInt8(i+2)*65536+v.getUint16(i,true))/8388608;
  return (v,i)=>v.getInt32(i,true)/2147483648;
}
const sampleAt=(info,i)=>Math.min(info.frames,Math.floor(i*info.hz/50));
const level=x=>x>0?Math.max(1,Math.min(100,Math.floor(100+20*Math.log10(x)))):0;
async function analyze(info,update=()=>{},stop) {
  // Dwa bajty na komórkę. Bloki zawierają wyłącznie całe komórki,
  // także dla częstotliwości niepodzielnych przez 50.
  const peaks=new Uint8Array(info.cells),rms=new Uint8Array(info.cells);
  const get=reader(info),step=info.bits/8;
  const group=Math.floor(READ_LIMIT/(Math.ceil(info.hz/50)*info.bytes));
  let last=performance.now();
  for(let i=0;i<info.cells;) {
    const first=sampleAt(info,i),end=Math.min(info.cells,i+group),after=sampleAt(info,end);
    const v=await block(info.file,info.offset+first*info.bytes,(after-first)*info.bytes,stop);
    let p=0;
    for(;i<end;i++) {
      const until=(sampleAt(info,i+1)-first)*info.bytes;
      const n=(until-p)/info.bytes;
      let peak=0,l=0,r=0;
      if(info.channels===1) {
        for(;p<until;p+=step) {
          const a=get(v,p);
          peak=Math.max(peak,Math.abs(a));
          l+=a*a;
        }
      } else {
        for(;p<until;p+=info.bytes) {
          const a=get(v,p),b=get(v,p+step);
          peak=Math.max(peak,Math.abs(a),Math.abs(b));
          l+=a*a;r+=b*b;
        }
      }
      peaks[i]=level(peak);
      rms[i]=level(Math.sqrt(Math.max(l,r)/n));
    }
    update(i/info.cells);
    if(performance.now()-last>35) {await pauseUI();last=performance.now();}
  }
  return {peaks,rms};
}

function detector(binary) {
  const mod=new WebAssembly.Module(Uint8Array.from(atob(binary.data),c=>c.charCodeAt(0)));
  const {memory,run}=new WebAssembly.Instance(mod).exports;
  const heap=new Uint8Array(memory.buffer),p=binary.at;
  return async function search(info,index,options,update=()=>{},stop) {
    const {db,minimum,bridge,rms}=options;
    if(!Number.isInteger(db)||db> -1||db< -96||!Number.isInteger(minimum)||minimum<20||
       minimum>60000||minimum%20||!Number.isInteger(bridge)||bridge<0||bridge>5000||bridge%20||
       typeof rms!=='boolean')throw Error('Sprawdź próg oraz czasy. Wpisz wielokrotności 20 ms.');
    heap.set([0,0,Number(rms),100+db,(minimum/20)&255,(minimum/20)>>8,bridge/20,0,0,0,0]);
    const events=[];
    let start=0,after=0,peak=0,strongest=0,active=0;
    guard(stop);
    for(let i=0;i<=info.cells;i++) {
      if(i&&i%65536===0) {update(i/info.cells);await pauseUI();guard(stop);}
      heap[0]=index.peaks[i]||0;
      heap[1]=index.rms[i]||0;
      heap[10]=Number(i===info.cells);
      if(run()!==4)throw Error('Niespójny wynik programu AIM.');
      heap[7]=heap[p+1];heap[8]=heap[p+2];heap[9]=heap[p+3];
      const action=heap[p];
      if(action===1) {start=i;peak=0;active=0;}
      if(action===1||action===2) {
        after=i+1;
        active++;
        if(heap[0]>peak) {peak=heap[0];strongest=i;}
      } else if(action===3) {
        if(events.length>=MAX_EVENTS)throw Error('Ponad 20 000 zdarzeń. Podnieś próg, zwiększ minimum lub połącz dłuższe przerwy. Nie pokazujemy niepełnej listy.');
        events.push({id:events.length+1,start:sampleAt(info,start),end:sampleAt(info,after),
          peak:peak-100,strongest:sampleAt(info,strongest),active});
      }
    }
    update(1);
    return events;
  };
}

function wavHeader(hz,channels,frames) {
  const h=new Uint8Array(44),v=new DataView(h.buffer),n=frames*channels*2;
  const tagAt=(p,s)=>h.set(new TextEncoder().encode(s),p);
  tagAt(0,'RIFF');tagAt(8,'WAVEfmt ');tagAt(36,'data');
  v.setUint32(4,36+n,true);v.setUint32(16,16,true);
  v.setUint16(20,1,true);v.setUint16(22,channels,true);
  v.setUint32(24,hz,true);v.setUint32(28,hz*channels*2,true);
  v.setUint16(32,channels*2,true);v.setUint16(34,16,true);
  v.setUint32(40,n,true);
  return h;
}
async function fragment(info,first,after,stop) {
  if(!Number.isInteger(first)||!Number.isInteger(after)||first<0||after>info.frames||
    first>=after||after-first>CLIP_SECONDS*info.hz)throw Error('Nieprawidłowy zakres odsłuchu.');
  const chunks=[wavHeader(info.hz,info.channels,after-first)];
  const get=reader(info),step=info.bits/8;
  const group=Math.floor(READ_LIMIT/Math.max(info.bytes,2*info.channels));
  for(let i=first;i<after;i+=group) {
    const n=Math.min(group,after-i);
    const raw=await block(info.file,info.offset+i*info.bytes,n*info.bytes,stop);
    if(step===2)chunks.push(raw);
    else {
      const out=new DataView(new ArrayBuffer(n*info.channels*2));
      for(let j=0;j<n*info.channels;j++)
        out.setInt16(j*2,Math.min(32767,Math.round(get(raw,j*step)*32768)),true);
      chunks.push(out);
    }
  }
  return new Blob(chunks,{type:'audio/wav'});
}

function demo() {
  // Krótkie impulsy syntetycznego szumu. Bez mowy, muzyki i zewnętrznych plików.
  const hz=16000,frames=65*hz,pcm=new DataView(new ArrayBuffer(frames*2));
  let state=1707;
  const noise=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return (state>>>8)/8388608-1;};
  for(let i=0;i<frames;i++)pcm.setInt16(i*2,Math.round(noise()*9),true);
  for(const [a,b,volume] of [[4,4.9,2200],[14.4,16.2,7800],[16.3,16.9,4600],[34.2,34.24,4500],
                             [45.8,47.6,3400],[61.5,62.02,6000]]) {
    for(let i=Math.round(a*hz);i<Math.round(b*hz);i++) {
      const taper=Math.min(1,(i-a*hz)/60,(b*hz-i)/60);
      pcm.setInt16(i*2,Math.round(noise()*volume*taper),true);
    }
  }
  return new File([wavHeader(hz,1,frames),pcm],'Przykład · syntetyczny szum.wav',{type:'audio/wav'});
}
