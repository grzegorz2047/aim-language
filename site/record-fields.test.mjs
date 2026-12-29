import test from 'node:test';

test('i16le signed scalar and array roundtrip',()=>{
  const fields=fieldsOf('record T { a:i16le, b:[i16le;2] } frame t:T output 3 {}',6);
  const bytes=[0,128,255,255,255,127], row={a:-32768,b:[-1,32767]};
  assert.deepEqual(encode(fields,row),bytes);
  assert.deepEqual(decode(fields,bytes),row);
  assert.throws(()=>encode(fields,{...row,a:32768}));
  assert.throws(()=>encode(fields,{...row,a:-32769}));
});
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fieldsOf, encode, decode, asLines, fromLines } from './record-fields.mjs';

const records = {
  'decisions/crate':28, 'decisions/delivery-index':7, 'decisions/order':8, 'lab5/mosaic':30, 'lab6/notes':16, 'lab7/marks':243, 'lab8/pairs':128,
  'lab9/gap':10, 'lab10/rysik':256, 'offers/porownaj':10, 'pipeline/copy':4, 'pipeline/letter':1, 'pipeline/scale':8,
  'roadmap10/pytanie':66, 'roadmap10/zmiana/zmiana':10, 'use10/gdzie':118, 'use10/tortownica':22, 'use10/zapasy':63,
  'use11/koszyk':18, 'use11/pranie':6, 'use13/cofnij':6, 'use13/krok':7, 'use13/lista':11, 'use13/miary':7,
  'use13/odjazd':7, 'use13/okno':24, 'use13/podpowiedz':4, 'use13/talie':4,
};
const source = path=>readFileSync(new URL('../examples/'+path+'.aim',import.meta.url),'utf8');

test('published records, 200 deterministic rows each, Polish captions',()=>{
  let seed = 1011;
  for (const [path,width] of Object.entries(records)) {
    const fields = fieldsOf(source(path),width);
    assert.ok(fields,path);
    for (const f of fields) assert.notEqual(f.name,f.label,path+' '+f.name);
    for (let k=0;k<200;k++) {
      const row = Array.from({length:width},()=>{
        seed = (Math.imul(seed,1664525)+1013904223)>>>0;
        return k<2 ? k*255 : seed>>>24;
      });
      assert.deepEqual(encode(fields,decode(fields,row)),row,path);
    }
  }
});

test('crate minimum 300 is a single number backed by two little-endian bytes',()=>{
  const fields = fieldsOf(source('decisions/crate'),28);
  const bytes = [4,3,44,1,...Array(24).fill(0)];
  const values = decode(fields,bytes);
  assert.equal(values.kg,4);
  assert.equal(values.minimum,300);
  assert.equal(values.mass.length,8);
  assert.deepEqual(encode(fields,values),bytes);
  for (const minimum of [-1,0.5,65536,NaN,null]) assert.throws(()=>encode(fields,{...values,minimum}));
  assert.throws(()=>encode(fields,{...values,kg:256}));
  assert.throws(()=>encode(fields,{...values,points:[1]}));
  assert.throws(()=>decode(fields,bytes.slice(1)));
  assert.throws(()=>decode(fields,[256,...bytes.slice(1)]));
});

test('night shift preserves day and unknown break independently',()=>{
  const fields = fieldsOf(source('roadmap10/zmiana/zmiana'),10);
  const raw = [40,5,8,7,145,5,15,0,2,1];
  const values = decode(fields,raw);
  assert.deepEqual(values,{start:1320,finish:1800,pause_start:1425,end_clock:15,end_day:2,taken:1});
  assert.deepEqual(encode(fields,{...values,taken:2}),[...raw.slice(0,9),2]);
});

test('unsupported shape, unknown type and mismatched record keep raw input',()=>{
  const end = ' frame f: R output 1 { emit 0 }';
  for (const decl of ['x: i8','x: [u8; 0]','x: u8 x: u8','x: [u8?; 1]','x: u16le']) {
    assert.equal(fieldsOf('record R { '+decl+' }'+end,1),null);
  }
  assert.equal(fieldsOf('record S { x: u8 }'+end,1),null);
  assert.equal(fieldsOf('# record R { x: u8 }\n'+end,1),null);
  assert.equal(fieldsOf(source('frames/ratio'),2),null);
  assert.equal(fieldsOf(source('decisions/crate'),27),null);
});

test('three- and four-byte fields use unsigned values',()=>{
  const fields = fieldsOf('record R { a: [u24le; 2] b: u32le } frame f: R output 1 {emit 1}',10);
  const data = {a:[0xffffff,0x030201],b:0xffffffff};
  const bytes = [255,255,255,1,2,3,255,255,255,255];
  assert.deepEqual(encode(fields,data),bytes);
  assert.deepEqual(decode(fields,bytes),data);
});

test('delivery range from the source limits the form and the named lines',()=>{
  const fields = fieldsOf(source('dostawa'));
  assert.deepEqual(fields.map(f=>[f.name,f.bytes,f.min,f.max]),[['masa_g',2,1,5000]]);
  assert.equal(asLines(fields,[243,1]),'masa_g = 499');
  assert.deepEqual(fromLines(fields,' masa_g: 501 \n'),[245,1]);
  for (const [text,reason] of [['masa_g = 0',/od 1 do 5000/],['masa_g = 5001',/od 1 do 5000/],['masa_g = 9,5',/dokładnie 1/],
    ['499',/masa_g = 1/],['waga = 3',/nie ma pola waga/],['',/Brakuje pola masa_g/],['masa_g=1\nmasa_g=2',/dwa razy/]])
    assert.throws(()=>fromLines(fields,text),reason,text);
});

test('named lines round-trip arrays and negative values',()=>{
  const fields = fieldsOf('record T { a: i16le in -600..=600 b: [u8; 3] } frame t: T output 1 { emit 0 }');
  const row = [168,253,1,2,3];
  assert.equal(asLines(fields,row),'a = -600\nb = 1 2 3');
  assert.deepEqual(fromLines(fields,asLines(fields,row)),row);
  assert.throws(()=>fromLines(fields,'a = -601\nb = 1 2 3'),/od -600 do 600/);
});

test('exclusive ranges narrow the form, optional fields keep the missing marker',()=>{
  const fields = fieldsOf('record T { a: u8 in 0..3 b: u16le? in 0..16384 } frame t: T output 1 { emit 0 }');
  assert.deepEqual(fields.map(f=>[f.min,f.max]),[[0,2],[0,65535]]);
  assert.throws(()=>encode(fields,{a:3,b:0}),/od 0 do 2/);
  assert.deepEqual(encode(fields,{a:2,b:65535}),[2,255,255]);
});

test('captions and choices depend on the record',()=>{
  const by = path=>Object.fromEntries(fieldsOf(source(path)).map(f=>[f.name,f]));
  assert.match(by('offers/porownaj').current.label,/Obecna oferta/);
  assert.match(by('use10/gdzie').current.label,/Skrót obecnej wersji/);
  assert.match(by('use13/krok').current.label,/Obecny krok/);
  assert.equal(by('roadmap10/zmiana/zmiana').finish.label,'Koniec zmiany (min)');
  assert.equal(by('use13/cofnij').action.options[2],'Cofnij');
  assert.equal(by('decisions/crate').kg.options,undefined);
});
