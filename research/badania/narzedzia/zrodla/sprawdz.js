const fs=require('fs'),{czytaj}=require('./czytnik.js'),SILNIK=require('./silnik.js'),P=JSON.parse(fs.readFileSync('plan.json','utf8'));
const K=['brak','minutnik','lista','dzien'];
const e=new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(P.modul,'base64')),{}).exports,S=SILNIK(e,P);
for(const f of process.argv.slice(2)){const Z=JSON.parse(fs.readFileSync('zdania/'+f+'.json','utf8'));
 const w={dobrze:0,zle_narzedzie:0,zly_argument:0,pominiete:0},x=[],kl={dobrze:0,zle:0,pominiete:0};
 for(const z of Z){const r=czytaj(z.text),o=S.wybierz(r),want=K.indexOf(z.tool);
  const arg=o.ruch==='DOPYTAJ'||!o.tool?null:o.tool===2?o.arg:Number(o.arg);
  let s=o.tool===want&&arg===z.arg?'dobrze':!o.tool?'pominiete':o.tool!==want?'zle_narzedzie':'zly_argument';w[s]++;
  if(s!=='dobrze')x.push(s+' | '+z.text+' | ma być '+z.tool+' '+z.arg+' | '+o.ruch+' '+o.tool+' '+o.arg+' stop '+r.stop);
  const k=r.stop||r.slady.reduce((a,b)=>a+b)!==1?0:r.slady.indexOf(1)+1;kl[k===want?'dobrze':k?'zle':'pominiete']++;}
 console.log(f,Z.length,JSON.stringify(w),'| same słowa-klucze i czytnik, bez sieci (tylko narzędzie):',JSON.stringify(kl));if(!process.env.CICHO)console.log(x.join('\n'));}
