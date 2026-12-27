// No project data leaves this worker except through postMessage to its owner.
import * as ort from './vendor/ort.wasm.min.mjs';
import {projectLimit,readProject,rounded,resize,settings,withEdits} from './project.mjs';

ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
ort.env.wasm.wasmPaths=new URL('./vendor/',import.meta.url).href;
ort.env.logLevel='error';
const block=1024;
let cache, session;
const stats={calls:0,created:0,disposed:0};

function sizeOfPhoto(bytes) {
  const view=new DataView(bytes);
  if (bytes.byteLength<24) return null;
  if (view.getUint32(0)===0x89504e47 && view.getUint32(4)===0x0d0a1a0a &&
      view.getUint32(12)===0x49484452) return [view.getUint32(16),view.getUint32(20)];
  if (view.getUint16(0)!==0xffd8) return null;
  for (let p=2;p+8<view.byteLength;) {
    if (view.getUint8(p++)!==255) break;
    const marker=view.getUint8(p++);
    if (marker===255) { p--; continue; }
    if (marker===218 || marker===217) break;
    const len=view.getUint16(p);
    if (len<2 || p+len>view.byteLength) break;
    if ([192,193,194,195,197,198,199,201,202,203,205,206,207].includes(marker)) {
      return [view.getUint16(p+5),view.getUint16(p+3)];
    }
    p+=len;
  }
  return null;
}

async function photo(file) {
  if (file.size>32*1024*1024) throw Error('Wybierz zdjęcie do 32 MiB.');
  const size=sizeOfPhoto(await file.arrayBuffer());
  if (!size) throw Error('Wybierz zdjęcie PNG lub JPEG albo projekt .mozaika.');
  if (size[0]*size[1]>65_000_000 || size.includes(0)) throw Error('Wybierz obraz o rozdzielczości do 65 megapikseli.');
  let bitmap;
  try {
    bitmap=await createImageBitmap(file,{imageOrientation:'from-image'});
    const ratio=Math.min(1,2200/Math.max(bitmap.width,bitmap.height));
    const width=Math.max(1,rounded(bitmap.width*ratio)),height=Math.max(1,rounded(bitmap.height*ratio));
    const canvas=new OffscreenCanvas(width,height);
    const ctx=canvas.getContext('2d',{alpha:false});
    ctx.fillStyle='white';
    ctx.fillRect(0,0,width,height);
    ctx.drawImage(bitmap,0,0,width,height);
    const pixels=ctx.getImageData(0,0,width,height).data;
    const rgb=new Uint8Array(width*height*3);
    for (let i=0,j=0;i<pixels.length;i+=4) {
      rgb[j++]=pixels[i]; rgb[j++]=pixels[i+1]; rgb[j++]=pixels[i+2];
    }
    return {width,height,rgb,level:0,allowed:Array(24).fill(1),edits:new Map()};
  } catch {
    throw Error('Nie można odczytać obrazu. Wybierz inny plik PNG lub JPEG.');
  } finally { bitmap?.close(); }
}

async function source(file,id) {
  if (cache?.id===id) return cache.source;
  if (file?.name.toLowerCase().endsWith('.mozaika')) {
    if (file.size>projectLimit) throw Error('Projekt przekracza limit 512 KiB.');
    return readProject(await file.arrayBuffer());
  }
  if (!file) {
    const example=await fetch('./examples/toucan.png');
    if (!example.ok) throw Error('Nie udało się odczytać przykładu. Otwórz własne zdjęcie.');
    file=await example.blob();
  }
  return photo(file);
}

async function engine() {
  if (!session) {
    session=await ort.InferenceSession.create(new URL('./examples/mosaic.onnx',import.meta.url).href,
                                              {executionProviders:['wasm']});
    if (session.inputNames.join()!=='input' || session.outputNames.slice().sort().join()!=='length,output,status') {
      await session.release();
      session=null;
      throw Error('Nieprawidłowe porty modelu mozaiki.');
    }
  }
  return session;
}

async function infer(runtime,project,ids,first,n) {
  const {width,rgb,level,allowed}=project;
  const rows=new Uint8Array(n*30);
  for (let i=0;i<n;i++) {
    const p=first+i, start=i*30;
    rows[start]=rgb[3*p];
    rows[start+1]=rgb[3*p+1];
    rows[start+2]=rgb[3*p+2];
    rows[start+3]=p%width;
    rows[start+4]=Math.floor(p/width);
    rows[start+5]=level;
    rows.set(allowed,start+6);
  }
  const input=new ort.Tensor('uint8',rows,[n,30]);
  let tensors={};
  stats.created++;
  try {
    tensors=await runtime.run({input});
    stats.created+=Object.keys(tensors).length;
    stats.calls++;
    const {output,length,status}=tensors;
    if (output.type!=='uint8' || output.dims.join()!==[n,1].join() ||
        length.type!=='int64' || length.dims.join()!==String(n) ||
        status.type!=='int64' || status.dims.join()!==String(n)) throw Error('Niepoprawny format odpowiedzi AIM.');
    const labels=output.data, lens=length.data, codes=status.data;
    for (let i=0;i<n;i++) {
      if (codes[i]!==0n || lens[i]!==1n || !allowed[labels[i]]) throw Error('AIM odrzucił przynajmniej jedno pole.');
    }
    ids.set(labels,first);
  } finally {
    for (const tensor of [input,...Object.values(tensors)]) { tensor.dispose(); stats.disposed++; }
  }
}

async function render({file,id,config}) {
  const started=performance.now();
  postMessage({type:'progress',done:0,total:1,stage:'Przygotowanie obrazu'});
  const src=await source(file,id);
  const loaded=file?.name.toLowerCase().endsWith('.mozaika');
  const {edge,level,allowed,edits}=config || {
    edge:loaded?Math.max(src.width,src.height):56, level:src.level,allowed:src.allowed,edits:src.edits
  };
  settings(edge,level,allowed);
  const data={...resize(src,edge),edge,level,allowed};
  const total=data.width*data.height;
  postMessage({type:'progress',done:0,total,stage:'Wczytywanie modelu'});
  const runtime=await engine();
  const before=performance.now();
  data.original=new Uint8Array(total);
  for (let i=0;i<total;i+=block) {
    const n=Math.min(block,total-i);
    await infer(runtime,data,data.original,i,n);
    postMessage({type:'progress',done:i+n,total,stage:'Dobór kolorów'});
  }
  const result=withEdits(data,edits);
  cache={source:src,id};
  postMessage({type:'result',result,stats:{...stats,ms:performance.now()-started,inferMs:performance.now()-before}},
              [result.original.buffer,result.ids.buffer,result.rgb.buffer]);
}

self.onmessage=({data})=>{
  render(data).catch(error=>postMessage({type:'error',message:error.message || 'Nie udało się obliczyć wzoru.'}));
};
