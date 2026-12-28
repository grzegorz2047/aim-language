import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInThisContext} from 'node:vm';

const source=readFileSync('wave.js','utf8');
const {wavHeader,openWave,analyze,fragment,detector}=runInThisContext(
  '(()=>{'+source+'\nreturn {wavHeader,openWave,analyze,fragment,detector}})()');
const wasm=readFileSync('zdarzenie.wasm');
const at=Number(process.argv[2]);
const search=detector({data:wasm.toString('base64'),at});
const options={db:-30,rms:false,minimum:100,bridge:200};
const mod=new WebAssembly.Module(wasm);
assert.deepEqual(WebAssembly.Module.imports(mod),[]);
const {memory,run}=new WebAssembly.Instance(mod).exports;
const raw=readFileSync(0),heap=new Uint8Array(memory.buffer),out=Buffer.alloc(raw.length/11*4);
for(let i=0;i<raw.length;i+=11) {
  heap.set(raw.subarray(i,i+11));
  assert.equal(run(),4);
  out.set(heap.subarray(at,at+4),i/11*4);
}

for(const hz of [8000,11025,44100,192000])for(const channels of [1,2]) {
  for(const [bits,type] of [[8,1],[16,1],[24,1],[32,1],[32,3]]) {
    const bytes=bits/8,frames=hz,n=frames*channels*bytes,pad=n%2;
    const head=Buffer.from(wavHeader(hz,channels,frames));
    head.writeUInt32LE(36+n+pad,4);head.writeUInt16LE(type,20);
    head.writeUInt32LE(channels*bytes*hz,28);head.writeUInt16LE(channels*bytes,32);
    head.writeUInt16LE(bits,34);head.writeUInt32LE(n,40);
    const body=Buffer.alloc(n+pad,bits===8?128:0);
    for(let i=0;i<frames;i++)if(i<Math.floor(hz*.2)||i>=Math.floor(hz*.8)) {
      const p=(channels*i+channels-1)*bytes;
      if(bits===8)body[p]=64;
      else if(type===3)body.writeFloatLE(-.5,p);
      else body.writeIntLE(-(2**(bits-2)),p,bytes);
    }
    const info=await openWave(new Blob([head,body]));
    const index=await analyze(info);
    assert.equal(info.cells,50);
    for(const rms of [false,true]) {
      const hits=await search(info,index,{...options,rms});
      assert.deepEqual(hits.map(e=>[e.start,e.end,e.peak]),[[0,Math.floor(hz*.2),-7],[Math.floor(hz*.8),frames,-7]]);
    }
    const clip=await fragment(info,0,hz);
    const data=new DataView(await clip.arrayBuffer());
    assert.equal(data.byteLength,44+2*channels*hz);
    assert.equal(data.getInt16(44+2*(channels-1),true),-16384);
  }
}
// Wirtualny RF64 ma ponad 4 GiB. Czytamy nagłówek i końcówkę, bez tworzenia wielkiego bufora.
const hz=48000,frames=hz*8*3600,n=frames*4;
const base=Buffer.from(wavHeader(hz,2,1));
const rf=Buffer.alloc(80);
base.copy(rf,0,0,12);base.copy(rf,48,12);
rf.write('RF64');rf.writeUInt32LE(0xffffffff,4);rf.write('ds64',12);rf.writeUInt32LE(28,16);
rf.writeBigUInt64LE(BigInt(n+72),20);rf.writeBigUInt64LE(BigInt(n),28);rf.writeBigUInt64LE(BigInt(frames),36);
rf.writeUInt32LE(0xffffffff,76);
let last=0;
const fake={size:n+80,slice(a,b){
  assert.ok(b-a<=1048576);
  last=b;
  return new Blob([a<80?rf.subarray(a,b):Buffer.alloc(b-a)]);
}};
const large=await openWave(fake);
assert.equal(large.frames,frames);
await fragment(large,frames-4*hz,frames);
assert.equal(last,n+80);
await assert.rejects(fragment(large,0,hz*13));
const aborted=new AbortController();aborted.abort();
await assert.rejects(openWave(fake,aborted.signal),{name:'AbortError'});
const f=Buffer.from(wavHeader(hz,1,1));
await assert.rejects(openWave(new Blob([f])));
const ext=Buffer.alloc(68);
f.copy(ext,0,0,36);f.copy(ext,60,36);
ext.writeUInt32LE(62,4);ext.writeUInt32LE(40,16);ext.writeUInt16LE(65534,20);
ext.writeUInt16LE(22,36);ext.writeUInt16LE(16,38);
Buffer.from('0100000000001000800000aa00389b71','hex').copy(ext,44);
assert.equal((await openWave(new Blob([ext,Buffer.alloc(2)]))).frames,1);
ext[44]=4;
await assert.rejects(openWave(new Blob([ext,Buffer.alloc(2)])));
const count=40002;
await assert.rejects(search({frames:count*160,hz:8000,cells:count},
  {peaks:Uint8Array.from({length:count},(_,i)=>i%2?100:0),rms:new Uint8Array(count)},
  {...options,minimum:20,bridge:0}),/20 000/);
process.stdout.write(out);
