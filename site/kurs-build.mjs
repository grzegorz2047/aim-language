// Static handbook. Only allow-listed, public Markdown files enter the artifact.
import MarkdownIt from 'markdown-it';
import {posix,join,dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {readFile,writeFile,lstat} from 'node:fs/promises';

const site=dirname(fileURLToPath(import.meta.url)), root=dirname(site);
const read=async file=>(await readFile(join(root,file),'utf8')).replaceAll('\r\n','\n').replace(/^\uFEFF/,'');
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
  ts[i].attrSet('id','doc-'+name+(k?'-'+k:''));
  return self.renderToken(ts,i,opts);
};
const reference=[];
for (const path of files) {
  if(!/^(?:docs|demos|conformance)\/[\w./-]+\.md$/.test(path)||path.includes('..')||
     !(await lstat(join(root,path))).isFile())throw Error('Plik dokumentacji '+path);
  const source=await read(path);
  const title=(source.match(/^#\s+(.+)$/m)?.[1]||path).replace(/[*`]/g,'');
  const html=md.render(source,{path,count:Object.create(null)});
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
console.log('Kurs AIM · '+lessons.length+' lekcji, '+reference.length+' artykułów');
