import assert from 'node:assert/strict';
import test from 'node:test';
import {readFileSync} from 'node:fs';
import {assess,compare,loadNotes,rules} from './score.mjs';

const data=loadNotes();
test('100 new rows and ten categories, separate from the eight earlier notes',()=>{
  const existing=JSON.parse(readFileSync(new URL('../../examples/lab13/notes.json',import.meta.url)));
  assert.equal(data.length,100);
  assert.equal(new Set(data.map(r=>r.group)).size,10);
  assert.equal(new Set(data.map(r=>r.note)).size,100);
  for(const x of data) assert.ok(!existing.some(r=>r.note===x.note));
  const result=compare(data);
  assert.equal(result.form.exact,100);
  assert.equal(result.form.required,10);
  assert.equal(result.form.sameBytes,90);
  assert.equal(result.rules.total,100);
});
test('a time swap must be caught before a valid record reaches the planner',()=>{
  const x={note:'Kosze 9 min. Krzesła 6 min.',tasks:[{name:'Kosze',minutes:9},{name:'Krzesła',minutes:6}]};
  const correct=assess(x,rules(x.note));
  assert.ok(correct.exact && !correct.ask && correct.sameBytes);
  const swap=assess(x,rules('Kosze 6 min. Krzesła 9 min.'));
  assert.ok(!swap.exact && swap.ask && !swap.silent && !swap.sameBytes);
  const broken=assess(x,'{"tasks":[{"name":"Kosze","minutes":9}]}');
  assert.equal(broken.missing,1);
  assert.ok(broken.ask);
  assert.ok(assess(x,'not JSON').invalid);
});
test('changing a frozen note or injecting a second answer invalidates the comparison',()=>{
  const batch=JSON.parse(readFileSync(new URL('qwen.json',import.meta.url)));
  const result=compare(data,batch);
  assert.ok(result.paired.completed>0);
  assert.equal(result.paired.completed+result.paired.untested.length,100);
  assert.equal(batch.threads,1);
  assert.throws(()=>compare(data.slice(1),batch));
  assert.throws(()=>compare(data,{...batch,trials:[...batch.trials,batch.trials[0]]}));
  const fresh=result.paired.fixedByQwen.length;
  const lost=result.paired.brokenByQwen.length;
  assert.equal(result.paired.qwen.exact,result.paired.rules.exact+fresh-lost);
});
