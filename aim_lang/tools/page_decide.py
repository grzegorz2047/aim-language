"""Run the AIM candidate verifier in Wasm and combine accepted alternatives locally."""
import base64
from hashlib import sha256
import html
import json

import numpy as np
from safetensors.numpy import load

from .page import CHECKS, TEMPLATE, digest, examples, fields, fnv, samples
from .wasm import compile_plan
from aim_lang.records.decisions import CONFIG
from aim_lang.frames.ir import decode_plan


def decision_page(raw, program, title, cases=None, *, built=False, layout=None):
    desc = fields(raw, program.width)
    domains = program.spec.get("domains", {})
    if not isinstance(domains, dict) or domains.keys() - {d["name"] for d in desc}:
        raise ValueError("Nieznane pola resolve.")
    offset, count = 0, 1
    for d in desc:
        d["offset"] = offset
        offset += d["count"] * d["bytes"]
        if d["name"] in domains:
            limits = domains[d["name"]]
            if (d["shape"] or not isinstance(limits, list) or len(limits) != 2 or
                    not all(type(v) is int for v in limits) or not 0 <= limits[0] < limits[1] <= 256**d["bytes"]):
                raise ValueError("Nieprawidłowy zakres resolve.")
            d["domain"] = limits
            count *= limits[1]-limits[0]
    tensors = load(raw)
    policy = json.loads(tensors.pop(CONFIG).tobytes())
    if (count * policy["count"] > 65536 or (domains and policy["source"] != "range")
            or count * (program.width + 4*(len(domains)+policy["count"]) + 48) > 32*1024**2):
        raise ValueError("Przekroczono limity resolve.")
    plan, nets, _ = decode_plan(tensors)
    module, spec = compile_plan(plan, nets, ranker=policy if policy["source"] == "top" else None)
    shown = (examples(cases, program.width, layout, run=program.test, built=built)
             if cases else np.empty((0, program.width), np.uint8))
    rows = np.concatenate([shown, samples(program.width)])
    batches = [program.run(rows[k:k+program.limit]) for k in range(0, len(rows), program.limit)]
    result, status, *ties = map(np.concatenate, zip(*batches))
    # Stable byte representation for checking every verdict, cost, status and tie on load.
    costs = result[:, 2].astype("<u4").view(np.uint8).reshape(-1, 4)
    out = np.column_stack([result[:, :2], costs, *ties]).astype(np.uint8)
    data = dict(spec, input=program.width, policy=policy, resolve=bool(ties), fields=desc,
                examples=shown.tolist(), checks=CHECKS, want=digest(out, [out.shape[1]]*len(out), status),
                sum=fnv(module), wasm=base64.b64encode(module).decode())
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    before, after = TEMPLATE.split("@DATA@")
    text = before.replace("@TITLE@", html.escape(title)) + body + ";\n" + DECISIONS + after
    return text, dict(module_bytes=len(module), checks=len(rows), distinct=len(np.unique(out, axis=0)),
                      sha256=sha256(raw).hexdigest(), kind="decide")


DECISIONS = r"""
function setupUnknowns(){
  data.fields.forEach((f,i)=>{
    if(!f.domain)return;
    const field=$('f'+i);
    if(!data.examples.length)field.value='';
    field.placeholder='Nie wiem';
    field.parentElement?.append(node('p','Zakres '+f.domain[0]+'–'+(f.domain[1]-1)+'. Puste pole oznacza brak danych.','soft'));
  });
}
function decide(row){
  const p=data.policy,k=p.count;
  memory.set(row);
  let ids=Array.from({length:k},(_,i)=>i);
  if(p.source==='list')ids=row.slice(p.offset,p.offset+k);
  if(p.source==='top'){
    memory[data.input]=0;engine.run();
    const scores=new Float32Array(memory.buffer,data.scores,data.classes);
    ids=Array.from(scores.keys()).sort((a,b)=>scores[b]-scores[a]||a-b).slice(0,k);
  }
  let choices=[],best=null,status=0;
  const view=new DataView(memory.buffer);
  for(const id of ids){
    memory[data.input]=id;
    const code=engine.run();
    if(code>>>16){status=3;break;}
    const flag=memory[data.at],cost=view.getUint32(data.at+1,true);
    if(flag===2)status=1;
    if(flag!==1)continue;
    if(best===null||(p.objective==='minimize'?cost<best:cost>best)){choices=[];best=cost;}
    if(cost===best&&(p.source!=='list'||!choices.includes(id)))choices.push(id);
  }
  if(status){choices=[];best=null;}
  const verdict=status?0:p.source==='range'?(choices.length?2:3):(choices.length?1:0);
  const output=[verdict,choices.length?Math.min(...choices):0,...[0,8,16,24].map(j=>(best>>>j)&255)];
  if(data.resolve)output.push(...ids.map(i=>+choices.includes(i)));
  return {output,length:output.length,status,choices,best};
}
function resolveRows(row,missing){
  const size=missing.reduce((n,f)=>n*(f.domain[1]-f.domain[0]),1);
  const common=(a,b)=>a===null?b:a.filter(x=>b.includes(x));
  const rows=[];let all=null;
  for(let n=0;n<size;n++){
    let stride=size;
    for(const f of missing){
      const [lo,stop]=f.domain;stride/=stop-lo;
      const value=lo+Math.floor(n/stride)%(stop-lo);
      for(let j=0;j<f.bytes;j++)row[f.offset+j]=(value>>>(8*j))&255;
    }
    const a=decide(row);
    if(a.status===3)throw Error('Błąd arytmetyczny dla jednego z uzupełnień.');
    if(a.status){rows.push(null);continue;}
    const options=a.choices.length?a.choices:[-1];
    all=common(all,options);rows.push(options);
  }
  if(!all)throw Error('Warunek require odrzucił wszystkie uzupełnienia.');
  if(all.length)return {status:all[0]<0?'INFEASIBLE':'SURE',choices:all};
  let stride=size,ask=null;
  for(const f of missing){
    const [lo,stop]=f.domain,d=stop-lo;
    stride/=d;
    if(d===1)continue;
    const byValue=Array(d).fill(null),counts=Array(d).fill(0);
    for(let i=0;i<size;i++)if(rows[i]){
      const v=Math.floor(i/stride)%d;
      byValue[v]=common(byValue[v],rows[i]);counts[v]++;
    }
    const used=counts.flatMap((c,i)=>c?[i]:[]);
    if(used.length<2)continue;
    const prefix=[];let left=null,right=null;
    for(const v of used){left=common(left,byValue[v]);prefix.push(left);}
    for(let i=used.length-1;i>0;i--){
      right=common(right,byValue[used[i]]);
      if(right.length&&prefix[i-1].length){
        // Sam próg sugerowałby wybór także dla wartości odrzuconych przez require.
        if(used.length!==d)return {status:'ASK',field:f.name};
        return {status:'SPLIT',field:f.name,threshold:lo+used[i],left:prefix[i-1],right};
      }
    }
    let direct=false,linked=false;
    for(let block=0;block<size;block+=stride*d)for(let k=0;k<stride;k++){
      let options=null;
      for(const v of used){
        const r=rows[block+k+v*stride];
        if(!!r!==!!rows[block+k+used[0]*stride])linked=true;
        if(r)options=common(options,r);
      }
      if(options&&!options.length)direct=true;
    }
    const score=(direct?0:linked?1:2)*(size+1)+Math.max(...counts);
    if(!ask||ask.score>score)ask={status:'ASK',field:f.name,score};
  }
  return ask;
}
function displayDecision(row){
  const missing=[];
  for(const [i,f] of data.fields.entries())if(f.domain){
    const val=$('f'+i).value.trim();
    if(!val)missing.push(f);
    else if(+val<f.domain[0]||+val>=f.domain[1])return show('Popraw dane',f.name+' poza zakresem.');
  }
  const names=x=>x[0]===-1?'brak rozwiązania':'wybór '+x.join(' lub ');
  if(missing.length){
    let a;
    try{a=resolveRows(row,missing);}catch(e){return show('Sprawdź dane',e.message);}
    if(a.status==='ASK')return show('Potrzebna informacja','Uzupełnij pole „'+a.field+'”.');
    if(a.status==='SPLIT')return show('Wybór zależy od pola „'+a.field+'”',
      'Poniżej '+a.threshold+' → '+names(a.left)+'\nOd '+a.threshold+' → '+names(a.right));
    return show('Wszystkie dopuszczalne uzupełnienia',names(a.choices));
  }
  const a=decide(row);
  if(a.status)return show('Program odrzucił dane','Status '+a.status);
  if(!a.choices.length)return show(a.output[0]===3?'Brak rozwiązania':'Brak rozstrzygnięcia','');
  show(a.output[0]===2?'Optimum':'Dopuszczalny wynik','Wybór '+a.output[1]+' · wartość '+a.best,
       a.choices.length>1?'Równorzędne propozycje: '+a.choices.join(', '):'');
}
"""
