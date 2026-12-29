// Static handbook. Only allow-listed, public Markdown files enter the artifact.
import MarkdownIt from 'markdown-it';
import {posix,join,dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {readFile,writeFile,lstat,readdir} from 'node:fs/promises';
import {languages} from './teksty.mjs';

const site=dirname(fileURLToPath(import.meta.url)), root=dirname(site);
const read=async file=>(await readFile(join(root,file),'utf8')).replaceAll('\r\n','\n').replace(/^\uFEFF/,'')
  .replace(/^(?=.{1,99}$)(?:\[English\]|\*\*English\*\*).* · .*(?:\[Polski\]|\*\*Polski\*\*).*\n/m,'');
const repo='https://github.com/grzegorz2047/aim-language/blob/main/';
const md=new MarkdownIt({html:false,linkify:false,typographer:false});
const slug=text=>text.normalize('NFC').toLowerCase().trim().replace(/[^\p{L}\d _-]/gu,'').replaceAll(' ','-');
const files=new Set(JSON.parse(await read('site/kurs-pliki.json')));
const anchor=md.renderer.rules.link_open;
md.renderer.rules.link_open=(tokens,index,opts,env,self)=>{
  const t=tokens[index], href=t.attrGet('href')||'';
  if(!/^https?:\/\//i.test(href)){
    const [raw,section]=href.split('#');
    let path=raw?posix.normalize(posix.join(posix.dirname(env.path),decodeURIComponent(raw))):env.path;
    // Tłumaczenie ma w podręczniku ten sam adres co oryginał.
    const original=path.replace(/^docs\/[a-z]{2}\//,'docs/');
    if(files.has(original))path=original;
    const index=posix.join(path,'README.md');
    if(files.has(index))path=index;
    t.attrSet('href',files.has(path)?'#czytaj/'+path+(section?'!'+section:''):repo+path+(section?'#'+section:''));
  }
  return anchor?anchor(tokens,index,opts,env,self):self.renderToken(tokens,index,opts);
};
md.renderer.rules.image=(ts,i)=>md.utils.escapeHtml(ts[i].content||'');
md.renderer.rules.heading_open=(ts,i,opts,env,self)=>{
  const name=slug(ts[i+1].content);
  const k=env.count[name]||0;
  env.count[name]=k+1;
  const id='doc-'+name+(k?'-'+k:'');
  ts[i].attrSet('id',id);
  env.ids?.push(id);
  // Odnośnik z polskiej strony trafia w ten sam rozdział tłumaczenia.
  const old=env.original?.[env.ids.length-1];
  return self.renderToken(ts,i,opts)+(old&&old!==id?'<span id="'+md.utils.escapeHtml(old)+'"></span>':'');
};
const reference=[],headings=new Map();
for (const path of files) {
  if(!/^(?:docs|demos|conformance)\/[\w./-]+\.md$/.test(path)||path.includes('..')||
     !(await lstat(join(root,path))).isFile())throw Error('Plik dokumentacji '+path);
  const source=await read(path);
  const title=(source.match(/^#\s+(.+)$/m)?.[1]||path).replace(/[*`]/g,'');
  const ids=[], html=md.render(source,{path,count:Object.create(null),ids});
  headings.set(path,ids);
  reference.push({path,title,html});
}
const lessons=[];
const caseFiles=new Map([
  ['filtr','demos/tekst17/filtr.test.csv'],
  ['numer-zamowienia','demos/tekst172/numer-zamowienia.test.csv']
]);
for(const group of ['podstawy','narzedzia','uczenie','projekty']){
  const rows=JSON.parse(await read('site/kurs-'+group+'.json'));
  for(const r of rows){
    if (!/^[a-z0-9-]+$/.test(r.id)||lessons.some(x=>x.id===r.id)||
        !r.code||!r.title||!r.group||!r.lead||!r.task||!r.body.length||!r.quiz?.why||
        !Number.isInteger(r.quiz.correct)||!r.quiz.options[r.quiz.correct]||!r.quiz.question||
        !files.has(r.ref) || (!r.lang&&(!Array.isArray(r.input)||typeof r.expected!=='string')))
      throw Error('Sprawdź lekcję '+r.id+' i odsyłacz '+r.ref);
    if(r.id==='testy-funkcji'){
      const path='demos/tekst172/numery.test.aim';
      r.suite={path,code:(await read(path)).trimEnd()};
    }
    if(caseFiles.has(r.id)){
      const path=caseFiles.get(r.id);
      r.cases=(await read(path)).trimEnd().split('\n').map((line,i)=>{
        const pair=JSON.parse('['+line+']');
        if(pair.length!==2||pair.some(s=>typeof s!=='string'||/[\ud800-\udfff]/u.test(s)))
          throw Error(path+', wiersz '+(i+1)+' wymaga dwóch napisów JSON.');
        return pair;
      });
    }
    lessons.push(r);
  }
}
const out=join(root,'dist/pages-catalog');
await writeFile(join(out,'kurs.json'),JSON.stringify(lessons)+'\n');
await writeFile(join(out,'poradniki.json'),JSON.stringify(reference)+'\n');
const same=(value,original)=>typeof value===typeof original&&(typeof value==='string'?!!value.trim():
  Array.isArray(value)&&value.length===original.length&&value.every((v,i)=>same(v,original[i])));
for(const lang of Object.keys(languages).filter(l=>l!=='pl')){
  const words=JSON.parse(await read('site/kurs-'+lang+'.json'));
  if(Object.keys(words).join()!==lessons.map(l=>l.id).join())throw Error('Inny zestaw lekcji w kurs-'+lang+'.json');
  const translated=lessons.map(l=>{
    const {quiz,...text}=words[l.id];
    const fields=['group','title','lead','body','task',...(l.cta?['cta']:[])];
    if(Object.keys(text).sort().join()!==fields.sort().join()||fields.some(k=>!same(text[k],l[k]))||
       Object.keys(quiz).sort().join()!=='options,question,why'||Object.keys(quiz).some(k=>!same(quiz[k],l.quiz[k])))
      throw Error('Sprawdź tłumaczenie lekcji '+l.id+' ('+lang+')');
    return {...l,...text,quiz:{...l.quiz,...quiz}};
  });
  const pages=[];
  for(const name of (await readdir(join(root,'docs',lang))).filter(n=>n.endsWith('.md')).sort()){
    const path='docs/'+name, source='docs/'+lang+'/'+name;
    if(!files.has(path))continue;
    if(!(await lstat(join(root,source))).isFile())throw Error('Plik dokumentacji '+source);
    const text=await read(source), ids=[];
    const html=md.render(text,{path:source,count:Object.create(null),ids,original:headings.get(path)});
    if(ids.length!==headings.get(path).length)throw Error('Inna liczba rozdziałów w '+source);
    pages.push({path,source,lang,title:(text.match(/^#\s+(.+)$/m)?.[1]||name).replace(/[*`]/g,''),html});
  }
  await writeFile(join(out,'kurs.'+lang+'.json'),JSON.stringify(translated)+'\n');
  await writeFile(join(out,'poradniki.'+lang+'.json'),JSON.stringify(pages)+'\n');
  console.log(lang+' · '+translated.length+' lekcji, '+pages.length+' artykułów');
}
console.log('Kurs AIM · '+lessons.length+' lekcji, '+reference.length+' artykułów');
