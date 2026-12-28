// Run only with an explicitly started local Qwen on 127.0.0.1:8080.
import {readFile,writeFile} from 'node:fs/promises';
import {assistantText,parseDraft,receiveText,requestFor,warnings} from '../site/lab13-core.mjs';

const examples=JSON.parse(await readFile(new URL('../examples/lab13/notes.json',import.meta.url),'utf8'));
const trials=[];
for (const {note,expected} of examples) {
  const {url,body}=requestFor('llama',note);
  const start=performance.now();
  const response=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body),redirect:'error',signal:AbortSignal.timeout(60000)});
  const message=JSON.parse(await receiveText(response));
  const elapsedMs=Math.round(performance.now()-start);
  const result={note,expected,elapsedMs,tokens:message.usage?.completion_tokens,exact:false};
  try {
    result.content=assistantText('llama',message);
    const tasks=parseDraft(result.content);
    result.warnings=warnings(note,tasks);
    result.exact=JSON.stringify(tasks.map(t=>[t.name.toLowerCase(),t.minutes]))===JSON.stringify(expected);
  } catch (e) {result.error=e.message;}
  trials.push(result);
  console.log(result.exact?'OK':'CHECK',elapsedMs,note,'→',result.content || result.error);
}
const report={trials,exact:trials.filter(t=>t.exact).length};
console.log('Exact:',report.exact+'/'+trials.length);
if (process.argv[2]) await writeFile(process.argv[2],JSON.stringify(report,null,2)+'\n',{flag:'wx'});
