import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {resolve} from 'node:path';
import {cpus, arch, platform} from 'node:os';
import {performance} from 'node:perf_hooks';
import assert from 'node:assert/strict';

const require=createRequire(import.meta.url);
const clock=()=>performance.now();
const [addon,mode,seedArg]=process.argv.slice(2);
const size=96, count=93, sentinel=0xffffffff;
const seed=Number(seedArg);
function rng(init) {
  let state=init>>>0;
  return n=>{
    state^=state<<13;
    state^=state>>>17;
    state^=state<<5;
    return Math.floor((state>>>0)*n/4294967296);
  };
}
const now=clock();
const native=require(resolve(addon));
const init={nativeMs:clock()-now};
function load(name) {
  const start=clock();
  const layout=JSON.parse(readFileSync(name+'.json','utf8'));
  const code=readFileSync(name+'.wasm');
  const {memory,run}=new WebAssembly.Instance(new WebAssembly.Module(code)).exports;
  init[name+'Ms']=clock()-start;
  return {run,bytes:new Uint8Array(memory.buffer),view:new DataView(memory.buffer),...layout};
}
const direct=load('direct'), profile=load('profile');

// Dane wejściowe w bajtach. Wiersz = 96 wartości + Q par [lo, hi].
function randomData(rows,q,seed) {
  const rand=rng(seed);
  const x=new Uint8Array(rows*(size+2*q));
  for(let r=0;r<rows;r++) {
    const p=r*(size+2*q);
    for(let i=0;i<size;i++)x[p+i]=rand(20)===0?255:rand(255);
    for(let i=0;i<q;i++) {
      const a=rand(count),b=rand(count);
      x[p+size+i*2]=Math.min(a,b);
      x[p+size+i*2+1]=Math.max(a,b);
    }
  }
  return x;
}

function oracle(x,q) {
  const result=[];
  for(let row=0;row<x.length;row+=size+2*q) {
    for(let k=0;k<q;k++) {
      let sum=Infinity,first=-1;
      const pos=row+size+2*k;
      for(let i=x[pos];i<=x[pos+1]&&i+3<size;i++) {
        let value=0;
        for(let j=0;j<4;j++) {
          const v=x[row+i+j];
          if(v===255){value=Infinity;break;}
          value+=v;
        }
        if(value<sum){sum=value;first=i;}
      }
      result.push(first<0?sentinel:sum*128+first);
    }
  }
  return Uint32Array.from(result);
}
const key=(a,b,c,d,i)=>((a+b+c+d+
  ((((a+1)>>>8)+((b+1)>>>8)+((c+1)>>>8)+((d+1)>>>8))<<10))<<7)+i;
const table=new Uint32Array(7*size);
function indexTable() {
  for(let level=1;level<7;level++) {
    const half=1<<(level-1),offset=level*size;
    for(let i=0;i<=count-2*half;i++) {
      const pos=offset+i-size;
      table[offset+i]=Math.min(table[pos],table[pos+half]);
    }
  }
}
function score(x,y,q,method,index) {
  let out=0;
  for(let row=0;row<x.length;row+=size+2*q) {
    if(method==='wasm') {
      profile.bytes.set(x.subarray(row,row+size));
      if(profile.run()!==profile.output)throw Error('Profil');
      for(let i=0;i<count;i++)table[i]=(profile.view.getUint16(profile.at+i*2,true)<<7)+i;
    } else {
      for(let i=0;i<count;i++) {
        const p=row+i;
        table[i]=key(x[p],x[p+1],x[p+2],x[p+3],i);
      }
    }
    if(index)indexTable();
    for(let k=0;k<q;k++) {
      const j=row+size+k*2,lo=x[j],hi=Math.min(count-1,x[j+1]);
      let best=sentinel;
      if(index&&lo<=hi) {
        const level=31-Math.clz32(hi-lo+1),offset=level*size;
        best=Math.min(table[offset+lo],table[offset+hi+1-(1<<level)]);
      } else {
        for(let i=lo;i<=hi;i++)best=Math.min(best,table[i]);
      }
      y[out++]=best<131072?best:sentinel;
    }
  }
}
function jsDirect(x,y,q) {
  let out=0;
  for(let r=0;r<x.length;r+=size+2*q)for(let k=0;k<q;k++) {
    const p=r+size+2*k;
    let best=sentinel;
    for(let i=x[p],hi=Math.min(count-1,x[p+1]);i<=hi;i++) {
      const a=r+i;
      best=Math.min(best,key(x[a],x[a+1],x[a+2],x[a+3],i));
    }
    y[out++]=best<131072?best:sentinel;
  }
}
function aimDirect(x,y,q) {
  let out=0;
  for(let r=0;r<x.length;r+=size+2*q) {
    direct.bytes.set(x.subarray(r,r+size));
    for(let k=0;k<q;k++) {
      const j=r+size+2*k;
      direct.bytes[size]=x[j];
      direct.bytes[size+1]=x[j+1];
      if(direct.run()!==direct.output)throw Error('Decyzja');
      y[out++]=direct.view.getUint32(direct.at,true);
    }
  }
}
const methods={
  C_direct:(x,y,q)=>native.run(x,y,q,0),
  C_profile:(x,y,q)=>native.run(x,y,q,1),
  C_index:(x,y,q)=>native.run(x,y,q,2),
  JS_direct:jsDirect,
  JS_profile:(x,y,q)=>score(x,y,q,'js',false),
  JS_index:(x,y,q)=>score(x,y,q,'js',true),
  AIM_direct:aimDirect,
  AIM_profile:(x,y,q)=>score(x,y,q,'wasm',false),
  AIM_index:(x,y,q)=>score(x,y,q,'wasm',true)
};

function verify(x,q) {
  const expected=oracle(x,q);
  const y=new Uint32Array(expected.length);
  for(const [name,fn] of Object.entries(methods)) {
    y.fill(0xdeadbeef);
    fn(x,y,q);
    assert.deepEqual(y,expected,name+' q='+q);
  }
  return expected;
}
function edgeCases() {
  const q=256*256;
  const x=randomData(4,q,seed);
  for(let r=0;r<4;r++) {
    const pos=r*(size+2*q);
    if(r<3)x.fill([0,254,255][r],pos,pos+size);
    for(let i=0;i<q;i++) {
      x[pos+size+2*i]=i>>8;
      x[pos+size+2*i+1]=i&255;
    }
  }
  const n=verify(x,q).length;
  assert.throws(()=>native.run(new Uint8Array(4),new Uint32Array(1),1,0));
  assert.throws(()=>native.run(new Uint8Array(98),new Uint32Array(1),1,88));
  return n;
}
function measure(q,rows,rounds) {
  const x=randomData(rows,q,seed+q),y=new Uint32Array(rows*q),expected=verify(x,q);
  const shuffle=rng(seed+q+1);
  const samples={},calls={},order=[];
  const time=(fn,reps)=>{
    const start=clock();
    for(let n=0;n<reps;n++)fn(x,y,q);
    return clock()-start;
  };
  for(const [name,fn] of Object.entries(methods)) {
    time(fn,3);
    let n=1;
    while(n<512&&time(fn,n)<0.6)n*=2;
    calls[name]=n;
    samples[name]=[];
  }
  for(let r=0;r<rounds;r++) {
    const names=Object.keys(methods);
    for(let i=names.length-1;i>0;i--) {
      const j=shuffle(i+1);
      [names[i],names[j]]=[names[j],names[i]];
    }
    order.push(names);
    for(const name of names) {
      y.fill(0xdeadbeef);
      const elapsed=time(methods[name],calls[name]);
      samples[name].push(elapsed*1000/(calls[name]*rows));
      assert.deepEqual(y,expected);
    }
  }
  const stats={};
  for(const [name,values] of Object.entries(samples)) {
    const v=[...values].sort((a,b)=>a-b);
    stats[name]={median:v[Math.floor(rounds/2)],p95:v[Math.ceil(rounds*.95)-1]};
  }
  return {q,rows,rounds,unavailable:expected.filter(v=>v===sentinel).length,stats,calls,samples,order};
}
const edge=edgeCases();
const results={env:{cpu:cpus()[0]?.model,os:platform(),arch:arch(),node:process.version,v8:process.versions.v8},
  init,seed,edge,unit:'microseconds_per_day',cases:[]};
if(mode==='measure') {
  for(const q of [1,4,16,64,256,1024])results.cases.push(measure(q,128,15));
} else {
  for(const q of [1,4,16,64,256,1024])verify(randomData(128,q,seed+q),q);
}
console.log(JSON.stringify(results));
