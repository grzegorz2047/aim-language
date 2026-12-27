import assert from 'node:assert/strict';
import test from 'node:test';
import {correct,materials,palette,readProject,readStock,reducePalette,resize,serialize,settings,withEdits} from './project.mjs';

const encode = text=>new TextEncoder().encode(text);
const read = text=>readProject(encode(text));
const fixture = {format:'aim.mozaika/1',width:24,height:2,level:2,
  palette:palette.map(c=>c.hex),allowed:Array(24).fill(1),rgb:'AAAA'.repeat(48),edits:[[0,1,3],[1,23,2]]};
const good=JSON.stringify(fixture);

test('desktop schema, raw RGB, coordinate order and canonical output',()=>{
  const project=read(good);
  assert.deepEqual([...project.edits],[[1,3],[47,2]]);
  assert.equal(serialize(project),good);
  assert.equal(project.rgb.length,144);
  assert.equal(project.rgb.reduce((a,b)=>a+b),0);
});

test('reject corrupted documents before inference',()=>{
  for (const fields of [
    {unknown:0},{width:25},{height:true},{width:161},{width:23},{level:.5},{level:3},
    {format:'aim.mozaika/2'},{palette:fixture.palette.toReversed()},{rgb:'AAAA'},
    {rgb:'#'.repeat(192)},{allowed:Array(24).fill(false)},{allowed:Array(24).fill(0)},
    {allowed:[1,...Array(23).fill(0)]},{edits:[[0,0,1],[0,0,2]]},{edits:[[2,1,0]]},
    {edits:[[0,24,1]]},{edits:[[-1,0,0]]},{edits:[[0,0,24]]},{edits:[1,2]},
  ]) assert.throws(()=>read(JSON.stringify({...fixture,...fields})));
  for (const text of ['{}',good.slice(1),good.replace('24','24.0'),good.replace('24','24e0'),
                      '{"width":24,'+good.slice(1),'{"\\u0077idth":24,'+good.slice(1),'\ufeff'+good]) {
    assert.throws(()=>read(text));
  }
  assert.throws(()=>readProject(new Uint8Array(512*1024+1)));
  assert.throws(()=>readProject(new Uint8Array([0xff])));
  assert.throws(()=>settings(24,0,Array(24).fill(0)));
});

test('corrections count once, restoring affects two counters, reduction breaks ties by id',()=>{
  const base=read(good);
  const original=Uint8Array.from({length:48},(_,k)=>k%24);
  let p=withEdits({...base,original},base.edits);
  assert.equal(p.counts[1],1);
  assert.equal(p.counts[3],3);
  assert.equal(p.counts.reduce((a,b)=>a+b),48);
  p=correct(p,1,null);
  assert.equal(p.counts[1],2);
  assert.equal(p.counts[3],2);
  assert.equal(p.edits.size,1);
  assert.equal(correct(p,1,1),p);
  assert.deepEqual(reducePalette(Array(24).fill(1)),[...Array(8).fill(1),...Array(16).fill(0)]);
  assert.throws(()=>correct(p,47,24));
  assert.throws(()=>correct(p,48,null));
  assert.throws(()=>correct(p,0,'1'));
  const same=withEdits({...base,original},new Map([[0,0]]));
  assert.equal(correct(same,0,0),same);
  assert.equal(correct(same,0,null).edits.size,0);
});

test('resizing never alters stored fields at the same size, half ties go to even',()=>{
  const rgb=Uint8Array.from({length:24*4*3},(_,k)=>k%256);
  assert.deepEqual(resize({width:24,height:4,rgb},24).rgb,rgb);
  const blackWhite=new Uint8Array([0,1,2,1,2,3,2,3,4,3,4,5]);
  assert.deepEqual([...resize({width:4,height:1,rgb:blackWhite},2).rgb],[0,2,2,2,4,4]);
  assert.deepEqual([...resize({width:1,height:4,rgb:blackWhite},2).rgb],[0,2,2,2,4,4]);
});

test('stock file round-trip and missing quantities are per colour',()=>{
  const stock=readStock('symbol,mam\r\nA,50\r\nB,7\r\n');
  const counts=[10,20,...Array(22).fill(0)];
  const result=materials(counts,stock);
  assert.equal(result.missing,13);
  assert.deepEqual(readStock(result.csv),stock);
  for (const text of ['','A,-1','A,1\nA,2','B,0.5','2,1000000','I,1','a,3.0']) assert.throws(()=>readStock(text));
});
