// Public, import-free WebAssembly modules compiled from the same AIM files as the catalogue.
export function machine(modules){
 const functions=new Map();
 for(const [key,def] of Object.entries(modules)){
   const code=Uint8Array.from(atob(def.code),c=>c.charCodeAt(0));
   const binary=new WebAssembly.Module(code);
   if(WebAssembly.Module.imports(binary).length)throw Error('Moduł wymaga importów.');
   const model=new WebAssembly.Instance(binary).exports;
   const mem=new Uint8Array(model.memory.buffer);
   functions.set(key,values=>{
     if(values.length!==def.input||values.some(i=>!Number.isInteger(i)||i<0||i>255))throw Error('Sprawdź zakresy danych.');
     mem.set(values);
     const n=model.run();
     if(n<0||n>def.output)throw Error('Model odrzucił dane. Sprawdź wartości.');
     return mem.slice(def.at,def.at+n);
   });
 }
 return (key,values)=>functions.get(key)(values);
}

export const le=n=>[n%256,Math.floor(n/256)];
export const plain=bytes=>new TextDecoder().decode(bytes);
export function natural(n,max=255,min=0){
 if(!/^\d+$/.test(String(n))||+n>max||+n<min)throw Error('Wpisz liczbę całkowitą od '+min+' do '+max+'.');
 return +n;
}
export function hh(t){
 return [Math.floor(t/60)%24,t%60].map(n=>String(n).padStart(2,'0')).join(':');
}
export function parseRecipe(text){
 const parts=/^(\d+(?:[.,]\d+|[¼½¾])?)\s*(łyż(?:ka|ki|ek)|szklank(?:a|i)|szklanek)\s*(?:\/\s*(\d+)\s*g|\(\s*(\d+)\s*g\s*\))\s+(.+)$/iu.exec(text.trim());
 if(!parts)throw Error('Wpisz obie miary wraz z jednostką i nazwą składnika, np. 4 łyżki / 58 g masła.');
 const volume=parts[1].replace('¼','.25').replace('½','.5').replace('¾','.75').replace(',','.');
 const q=natural(Number(volume)*4,65535,1);
 return [q,parts[2].toLowerCase().startsWith('ły')?1:2,natural(parts[3]||parts[4],65535,1),parts[5],parts[1]+' '+parts[2]];
}
export function measure(run,recipe,before,after){
 const [q,u,g,name,quoted]=parseRecipe(recipe);
 const scaled=plain(run('miary',[...le(q),u,...le(g),natural(before,255,1),natural(after,255,1)]));
 const [v,w]=scaled.split(' = ').map(part=>part.split(' ')[0].split('/').map(Number));
 function ratio([a,b]){let x=a,y=b;while(y)[x,y]=[y,x%y];return a%b===0?String(a/b):a/x+'/'+b/x;}
 return name+' · '+ratio(v)+(u===1?' łyż.':' szkl.')+' lub '+ratio(w)+' g\nW przepisie „'+quoted+'” i „'+g+' g”';
}
export function night(run,text){
 const prices=text.trim().split(/[\s,;]+/);
 if(prices.length!==24)throw Error('Potrzebne są ceny za wszystkie 24 kwadranse.');
 const data=run('okno',prices.map(n=>n==='?'?255:natural(n,254)));
 if(!data.length)throw Error('Brakuje ceny. Zastąp znak zapytania liczbą, zanim wybierzesz start.');
 const sums=Array.from({length:13},(_,i)=>data[2*i]+256*data[2*i+1]);
 const best=Math.min(...sums);
 return {sums,best,times:sums.map((n,i)=>n===best?hh(i*15)+'–'+hh(i*15+180):'').filter(Boolean)};
}

// This simulation never contacts an account. Retrying an operation re-reads the same ID.
export function add(run,db,task,id,failure=''){
 const match=/^Dopisz\s+(.+?)\s+(na wyjazd|do domu)$/iu.exec(task.trim());
 if(!match||!id||id>65535)return 'ASK';
 const text=match[1],target=match[2].toLowerCase()==='na wyjazd'?2:1;
 if(!db.has(id)&&failure!=='before'){
   db.set(id,{text,target:failure==='wrong'?3-target:target});
   if(failure==='interrupt')return 'RETRY';
 }
 const read=db.get(id);
 return plain(run('lista',[target,255,target,1,target,...le(id),read?.target??0,...le(read?id:0),Number(read?.text===text)]));
}

export function deck(run,count=13000){
 const cards=[];
 for(let i=1;i<=count+12;i++){
   const origin=i<=12?1:2;
   const key=i>12&&i%13===0?'A':i>12&&i%29===0?'B':null;
   const votes=key==='A'?[1,2,255]:key==='B'?[255,255,255]:[origin,origin,255];
   cards.push({id:i,title:'Karta '+i,due:1+i%30,key,votes,group:run('talie',[...votes,0])[0]});
 }
 const groups=['A','B'].map(key=>cards.filter(c=>c.key===key)).filter(g=>g.length).sort((a,b)=>b.length-a.length);
 const changes=[];
 function choose(value){
   const group=groups[changes.length];
   if(!group||![1,2].includes(value))throw Error('Wybierz pochodzenie kart.');
   for(const c of group)c.group=run('talie',[...c.votes,value])[0];
   changes.push(group);
 }
 function undo(){for(const c of changes.pop()||[])c.group=0;}
 function exportTSV(){
   if(cards.some(c=>!c.group))throw Error('Pozostały sporne karty.');
   return ['id\ttresc\ttermin\ttalia',...cards.map(c=>[c.id,c.title,c.due,c.group].join('\t'))].join('\n')+'\n';
 }
 return {cards,groups,changes,choose,undo,exportTSV};
}

export const observations=[[1,3,0,11],[0,3,0,9],[0,0,2,8],[0,0,5,20]];
export function world(run){
 const orders=[];
 for(let a=0;a<7;a++)for(let b=0;b<7;b++)for(let c=0;c<7;c++)if(a+b+c)orders.push([a,b,c]);
 const idx=([a,b,c])=>a*49+b*7+c-1;
 const truth=([a,b,c])=>2*a+3*b+4*c+Number(a*b*c>0);
 const models=[];
 for(let u=1;u<=9;u++)for(let v=1;v<=9;v++)for(let w=1;w<=9;w++)for(let d=0;d<=3;d++){
   const weights=[u,v,w,d];
   if(observations.every(([a,b,c,m])=>Math.abs(run('time',[a,b,c,u,v,w,d])[0]-m)<=1)){
     const times=orders.map(o=>run('time',[...o,...weights])[0]);
     models.push({weights,times});
   }
 }
 function predict(order,tolerance,extra=[]){
   if(!order.some(Number))throw Error('Dodaj przynajmniej jedną paczkę.');
   const live=models.filter(m=>[...observations,...extra].every(e=>Math.abs(m.times[idx(e)]-e[3])<=tolerance));
   if(!live.length)return {conflict:true};
   let best=-1,spread=0,yes=0,no=0,errors=0;
   const ranges=orders.map((o,i)=>{
     const vals=live.map(m=>m.times[i]),lo=Math.min(...vals),hi=Math.max(...vals);
     const n=hi-lo;
     const count=i=>orders[i].reduce((x,y)=>x+y);
     if(n>spread||(n&&n===spread&&count(i)<count(best))){best=i;spread=n}
     if(hi<=15)yes++;
     if(lo>15)no++;
     if(hi<=15&&truth(o)>15||lo>15&&truth(o)<=15)errors++;
     return [lo,hi];
   });
   const ask=342-yes-no>0&&spread>2*tolerance?orders[best]:null;
   return {range:ranges[idx(order)],n:live.length,yes,no,unknown:342-yes-no,errors,ask,
           expected:ask?ranges[best]:null,weights:live.length===1?live[0].weights:null};
 }
 function compare(active,event,extend=false){
   const result=run('step',[...event.slice(0,3),...active,event[3],Number(extend)]);
   if(!result.length)throw Error('Pomiar nie daje dozwolonej poprawki.');
   const proposed=Array.from(result.slice(1));
   const changes=[];
   let before=0,after=0,lost=0,late=0,early=0;
   for(const order of orders){
     const x=run('time',[...order,...active])[0],y=run('time',[...order,...proposed])[0];
     if((x<=15)!==(y<=15))changes.push({order,x,y});
     if(Math.max(...order)>3||observations.some(e=>idx(e)===idx(order))||idx(event)===idx(order))continue;
     const [a,b,l,h]=run('verifier',[x,y,truth(order),15]);
     before+=a;after+=b;lost+=Number(b>a);late+=l;early+=h;
   }
   return {proposed,before,after,lost,late,early,changes,eligible:after<before&&!lost&&!late&&!early};
 }
 return {truth,predict,compare};
}

// The observation policy can see measured values only. The simulator scores
// the decisions on the entire domain afterwards, including hidden exceptions.
export function auditLesson(run) {
 const initial=[2,2,2,0];
 const candidate=Array.from(run('step',[0,3,0,...initial,9,0]).slice(1));
 const changed=[], unchanged=[];
 for(let a=0;a<=6;a++) for(let b=0;b<=6;b++) for(let c=0;c<=6;c++) {
  if(!(a+b+c))continue;
  const order=[a,b,c];
  const old=run('time',[...order,...initial])[0], next=run('time',[...order,...candidate])[0];
  if(old>15 && next<=15)throw Error('To doświadczenie wymaga przejść od „tak” do „nie”.');
  (old<=15 && next>15?changed:unchanged).push({order,old,next});
 }
 const sum=x=>x.order.reduce((s,n)=>s+n,0);
 function simulate(limit,extend,exception) {
  const truth=({order:[a,b,c]})=>exception && a===0 && b===4 && c===3?14:2*a+3*b+4*c+Number(a*b*c>0);
  const results=new Map(), questions=[];
  while(questions.length<limit && results.size<changed.length) {
   const pending=changed.filter(x=>!results.has(x));
   const options=pending.map(x=>({x,covered:pending.filter(y=>y.order.every((v,i)=>v>=x.order[i]))}));
   // Stable sorting preserves the lexicographic order of triples.
   options.sort((a,b)=>b.covered.length-a.covered.length||sum(a.x)-sum(b.x));
   const {x,covered}=options[0], minutes=truth(x);
   questions.push({order:x.order,minutes});
   if(minutes>15 && extend) for(const y of covered)results.set(y,'inferred');
   results.set(x,minutes>15?'verified':'retained');
  }
  const rows=changed.map(x=>{
   const mode=results.get(x)||'pending';
   const switched=mode==='verified'||mode==='inferred';
   const wrong=switched && truth(x)<=15;
   return {...x,mode,switched,wrong};
  });
  const outside=unchanged.filter(x=>(x.old<=15)!==(truth(x)<=15)).length;
  const regressions=rows.filter(x=>x.wrong).length;
  const errors=outside+rows.filter(x=>x.switched===(truth(x)<=15)).length;
  return {rows,questions,outside,errors,regressions,switched:rows.filter(x=>x.switched).length};
 }
 return simulate;
}
