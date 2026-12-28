// Compare the raw reader and the Duet warnings without running an action or loading any GGUF.
import {readFileSync, writeFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import {parseDraft, warnings, encode, requestFor, assistantText} from '../../site/lab13-core.mjs';

export const loadNotes = () => readFileSync(new URL('notatki.tsv', import.meta.url),'utf8')
  .trim().split(/\r?\n/).map((line,i)=>{
    const [group,note,list]=line.split('\t');
    const tasks=list.split(',').map(cell=>{
      const [name,time]=cell.split(':');
      return {name,minutes:Number(time)};
    });
    return {group,id:i+1,note,tasks};
  });

const normalized=s=>s.normalize('NFC').trim().toLowerCase().replace(/\s+/gu,' ');
const canonical=tasks=>tasks.map(t=>[normalized(t.name),t.minutes]);
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);

export function rules(note) {
  // A small literal reader. Split on separators. Bind duration to a single item.
  const tasks=[];
  for (let part of note.trim().split(/[;,\n.]+/u)) {
    part=part.trim();
    if (!part) continue;
    const before=part.match(/^(\d+)\s*min(?:ut[ayę]?)?\s+na\s+(.+)$/iu);
    const after=part.match(/^(.+?)\s*(?:[:=–-]\s*)?\(?(\d+)\s*min(?:ut[ayę]?)?\)?$/iu);
    const blank=part.match(/^(.+?)\s+(?:bez (?:podanego )?czasu|\?(?: min)?)$/iu);
    if(before) tasks.push({name:before[2],minutes:Number(before[1])});
    else if(after) tasks.push({name:after[1],minutes:Number(after[2])});
    else if(blank) tasks.push({name:blank[1],minutes:0});
  }
  return JSON.stringify({tasks});
}

export function assess(example, raw) {
  let tasks=[],notes=[],invalid=false;
  try {
    tasks=parseDraft(raw);
    notes=warnings(example.note,tasks);
  } catch {
    invalid=true;
  }
  const exact=same(canonical(tasks),canonical(example.tasks));
  const required=example.tasks.some(t=>!t.minutes);
  const ask=invalid || notes.length>0;
  const copies=tasks.map(t=>normalized(t.name));
  let missing=0;
  for (const {name} of example.tasks) {
    const j=copies.indexOf(normalized(name));
    if (j<0) missing++;
    else copies.splice(j,1);
  }
  let sameBytes=false;
  if (!required && !invalid && tasks.every(t=>t.minutes)) {
    sameBytes=same(encode(tasks,null),encode(example.tasks,null));
  }
  return {exact,required,ask,missing,invalid,sameBytes,
    silent:!ask && (!exact || required),falseAlarm:ask && exact && !required};
}

const counters=['exact','required','ask','missing','invalid','sameBytes','silent','falseAlarm'];
function counts(rows,key) {
  const sums=Object.fromEntries(counters.map(field=>[field,rows.reduce((n,r)=>n+Number(r[key][field]),0)]));
  const silentIds=rows.filter(r=>r[key].silent).map(r=>r.id);
  return {total:rows.length,...sums,silentIds};
}

export function compare(data, batch=null) {
  if (new Set(data.map(x=>x.id)).size!==data.length) throw Error('Powtórzony identyfikator notatki.');
  const model=new Map();
  if (batch) {
    const payload=JSON.stringify(data.map(x=>requestFor('llama',x.note).body))+'\n';
    const hash=createHash('sha256').update(payload).digest('hex');
    if (batch.prompts_sha256!==hash) throw Error('Zmienione notatki lub pytanie modelu.');
    for(const trial of batch.trials) {
      if (!data.some(x=>x.id===trial.id) || model.has(trial.id)) throw Error('Niespójny identyfikator próby.');
      let text='';
      try { text=assistantText('llama',{choices:[{message:{content:trial.content},finish_reason:trial.finish}]}); }
      catch { /* a cut-off answer is an invalid draft */ }
      model.set(trial.id,text);
    }
  }
  const rows=data.map(x=>{
    const row={id:x.id,group:x.group,form:assess(x,JSON.stringify({tasks:x.tasks})),rules:assess(x,rules(x.note))};
    if (model.has(x.id)) row.qwen=assess(x,model.get(x.id));
    return row;
  });
  const result={form:counts(rows,'form'),rules:counts(rows,'rules')};
  if(batch) {
    const paired=rows.filter(r=>r.qwen);
    const changed=(a,b)=>paired.filter(r=>!r[a].exact && r[b].exact).map(r=>r.id);
    const speeds=batch.trials.map(t=>t.ms).sort((a,b)=>a-b);
    result.paired={
      completed:paired.length,untested:rows.filter(r=>!r.qwen).map(r=>r.id),
      form:counts(paired,'form'),rules:counts(paired,'rules'),qwen:counts(paired,'qwen'),
      fixedByQwen:changed('rules','qwen'),brokenByQwen:changed('qwen','rules'),
      medianMs:speeds.length?(speeds[Math.floor((speeds.length-1)/2)]+speeds[Math.floor(speeds.length/2)])/2:null,
      p95Ms:speeds[Math.ceil(.95*speeds.length)-1]??null,
      byGroup:Object.fromEntries([...new Set(rows.map(r=>r.group))].map(group=>{
        const cases=paired.filter(r=>r.group===group);
        return [group,{total:cases.length, rules:counts(cases,'rules').exact,
          qwen:counts(cases,'qwen').exact, silentQwen:counts(cases,'qwen').silentIds}];
      }))
    };
  }
  return result;
}

if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const data=loadNotes();
  const raw=process.argv[2] ? JSON.parse(readFileSync(process.argv[2],'utf8')) : null;
  const result=compare(data,raw);
  const encoded=JSON.stringify(result,null,2)+'\n';
  if(process.argv[3]) writeFileSync(process.argv[3],encoded,{flag:'wx'});
  console.log(encoded);
  const start=performance.now();
  for(let i=0;i<100;i++) for(const {note} of data) rules(note);
  console.error('Reguły, średni czas dla 100 notatek (ms)',((performance.now()-start)/100).toFixed(3));
  console.error('Node, maksymalny RSS procesu (KiB)', process.resourceUsage().maxRSS);
}
