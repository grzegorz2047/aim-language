// Opisy wyników muszą zgadzać się z danymi, także przy odmowie.
import test from 'node:test';
import assert from 'node:assert/strict';
import { explain } from './wyniki.mjs';

const ports = o=>Object.entries(o).map(([name,values])=>({name,values}));
const say = (id,o,extra={},kind='frame')=>explain({id,kind},ports(o),extra);

test('plan lists every job on the printer that really gets it',()=>{
  const jobs = [45,30,25,60,20,15];
  for (let mask=0; mask<64; mask++) {
    const sum = bit=>jobs.reduce((n,m,i)=>n+(((mask>>i)&1)===bit ? m : 0),0);
    const input = [6,...jobs,...Array(18).fill(0),120,0];
    const text = say('planning/shop.aim',{status:[0],output:[1,mask,sum(1),sum(0),Math.max(sum(0),sum(1))]},{inputs:{input}},'plan');
    for (const line of text.split('\n').slice(1)) {
      const [,total,list] = /, (\d+) min: (.*)$/.exec(line);
      const parts = [...list.matchAll(/\((\d+) min\)/g)].map(m=>Number(m[1]));
      assert.equal(parts.reduce((a,b)=>a+b,0),Number(total));
    }
  }
});

test('refusals never read like a result',()=>{
  assert.match(say('pipeline/ticket.aim',{status:[6],report:[2,0,0,0,0]},{inputs:{input:[]}},'pipeline'),/Nie da się dotrzymać/);
  assert.match(say('planning/shop.aim',{status:[0],output:[2,0,0,0,0]},{},'plan'),/Nie da się dotrzymać/);
  assert.match(say('planning/shop.aim',{status:[1],output:[0,0,0,0,0]},{},'plan'),/Sprawdź liczbę zleceń/);
  assert.match(say('decisions/crate.aim',{status:[0],output:[3,0,0]},{},'decide'),/Żaden zestaw/);
  assert.match(say('use13/odjazd.aim',{status:[0]},{text:'?\n'}),/Brakuje/);
  assert.match(say('unknown.aim',{status:[4]}),/status 4/);
  assert.equal(say('unknown.aim',{status:[0]}),'');
});

test('crate names chosen items and lists bits from one',()=>{
  assert.equal(say('decisions/crate.aim',{status:[0],output:[2,6,8]},{},'decide'),'Najlepszy zestaw · 8 pkt\nZabierz przedmioty nr 2, 3');
  assert.equal(say('decisions/crate.aim',{status:[0],output:[2,1,9]},{},'decide'),'Najlepszy zestaw · 9 pkt\nZabierz przedmiot nr 1');
});

test('delivery index names the offer, not a bit mask',()=>{
  const say3 = output=>say('decisions/delivery-index.aim',{status:[0],output},{},'decide');
  assert.equal(say3([2,2,225]),'Najtańsza oferta na czas: nr 3 · 30 zł');
  assert.equal(say3([2,0,243]),'Najtańsza oferta na czas: nr 1 · 12 zł');
  assert.equal(say3([3,0,0]),'Żadna oferta nie dotrze na czas.');
});

test('text answers keep one line per row',()=>{
  assert.equal(say('train.aim',{status:[0]},{text:'2\n4\n'}),'1. czerwony\n2. niebieski');
  assert.equal(say('histogram.aim',{status:[0]},{text:'1 0 2 1\n'}),'Zera: 1, Jedynki: 0, Dwójki: 2, Trójki: 1');
  assert.equal(say('use13/miary.aim',{status:[0]},{text:'8/1 lyz. = 116/1 g'}),'Łyżki: 8 lub 116 g');
  assert.equal(say('roadmap10/zmiana/zmiana.aim',{status:[0]},{text:'OK 450 min'}),'Czas pracy: 7 h 30 min.');
});

test('cheapest night window converts slots to hours',()=>{
  const sums = Array(13).fill(300); sums[4] = 120;
  const output = sums.flatMap(n=>[n%256,n>>8]);
  assert.match(say('use13/okno.aim',{status:[0],length:[26],output}),/^Najtaniej 01:00–04:00 · 120 gr$/);
});
