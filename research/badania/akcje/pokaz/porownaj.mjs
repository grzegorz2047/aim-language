import fs from 'node:fs'; import {createRequire} from 'node:module';
import {Gate} from '../act/site/actions.mjs';
const q=createRequire(import.meta.url),{czytaj}=q('./czytnik.js'),SILNIK=q('./silnik.js');
const J=f=>JSON.parse(fs.readFileSync(f,'utf8')),P=J('plan.json'),Q=J('plan2.json');
const mod=p=>new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(p.modul,'base64')),{}).exports;
const A=SILNIK(mod(P),P),E=mod(Q),mem=new Uint8Array(E.memory.buffer),g=new Gate(Q.dzialania,Q.dzialania.actions);
function raw(p){const i=mem.subarray(0,Q.input);i.fill(0);for(const[k,v]of Object.entries(p)){const f=Q.pola[k],b=f.element==='u16le'?[v&255,v>>8]:typeof v==='number'?[v]:v;i.set(b,f.offset);}
 const r=E.run()>>>0;if(r>>>16)throw Error('status');return mem.slice(Q.at,Q.at+(r&65535));}
const nr={minutnik:1,lista:2,dzien:3},all=[];
for(const f of fs.readdirSync('zdania'))for(const z of J('zdania/'+f))all.push(z.text??z[0]??z);
for(const f of fs.readdirSync('sprawdziany'))for(const l of fs.readFileSync('sprawdziany/'+f,'utf8').split(/\r?\n/).filter(Boolean))all.push(l.split('|').pop());
let bad=0,n=0;const c={};
function cmp(pola,label){n++;const o=A.uruchom(pola),i=o.indexOf('\n'),[ruch,k,...r]=o.slice(0,i).split(' '),arg=r.join(' '),zd=o.slice(i+1);let got,want;
 try{const{reply:x,ticket}=g.offer(g.request(),raw(pola));got=x.kind===0?'say|'+x.text:x.kind===2?`ask|${nr[x.action]}|${x.text}`:`${ticket.consent?'pyta':'od razu'}|${nr[x.action]}|${x.args[0][1]}`;}catch(e){got='blad '+e.message;}
 want=ruch==='DOPYTAJ'?`ask|${k}|${zd}`:ruch==='PYTAJ'?`pyta|${k}|${arg}`:ruch==='WYKONAJ'?`od razu|${k}|${arg}`:'say|'+zd;
 c[want.split('|')[0]]=(c[want.split('|')[0]]||0)+1;if(got!==want&&bad++<15)console.log(label,'\n  było ',JSON.stringify(want),'\n  jest ',JSON.stringify(got));}
for(const t of all)cmp(A.pola(czytaj(t)),t);
for(const p of[{tool:1,outcome:1,amount:10},{tool:2,outcome:1,count:3},{tool:2,outcome:2},{tool:1,outcome:0},{tool:3,outcome:3},{tool:0},{tool:4},{tool:1,outcome:4},...Array.from({length:7},(_,d)=>({tool:3,outcome:1,weekday:d,day:d+9,month:d+6,year:2027}))])cmp({step:1,...p},JSON.stringify(p));
// liczby spoza zdań: każda ilość i długość
const base=A.pola(czytaj('ustaw minutnik na 7 minut')),data=A.pola(czytaj('jaka data za 75 dni')),li=A.pola(czytaj('dopisz mleko do listy'));
for(let v=0;v<65536;v+=v<800?1:97){cmp({...base,amount:v},'m'+v);cmp({...data,amount:v},'d'+v);}
for(let s=0;s<256;s++)cmp({...li,size:s,product:Array(40).fill(97)},'l'+s);
console.log('zdań',all.length,'wszystkich wejść',n,'różnic',bad,c);
