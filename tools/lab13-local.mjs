// Serve a local Duet copy and route just one bounded, validated note to a
// fixed local model. No accounts, forwarding headers, upstream redirects or LAN.
import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';
import {extname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {launcher} from './lab13-launcher.mjs';
import {requestFor,receiveText} from '../site/lab13-core.mjs';

const types={'.html':'text/html; charset=utf-8','.css':'text/css','.mjs':'text/javascript',
  '.js':'text/javascript','.wasm':'application/wasm','.svg':'image/svg+xml','.woff2':'font/woff2',
  '.onnx':'application/octet-stream','.json':'application/json','.webmanifest':'application/manifest+json',
  '.png':'image/png','.aim':'text/plain; charset=utf-8','.txt':'text/plain; charset=utf-8',
  '.safetensors':'application/octet-stream','.zip':'application/zip',
  '.whl':'application/octet-stream','.tsv':'text/tab-separated-values'};

export async function serveDuet({port=4179,source=false,managed=null}={}) {
  const bundle=new URL('../dist/site/',import.meta.url);
  const local=new URL('../site/',import.meta.url);
  const prefix='/duet/';
  let origin;
  const server=createServer(async (req,res)=>{
    const stop=code=>res.writeHead(code,{'Cache-Control':'no-store'}).end();
    try {
      if ('http://'+req.headers.host!==origin) return stop(403);
      const path=req.url.split('?')[0];
      if (!path.startsWith(prefix)) return stop(404);
      const file=path.slice(prefix.length);
      if (file==='lab13-ready' && req.method==='GET') {
        return res.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'})
          .end(JSON.stringify({managed:!!managed,gpu:managed?.gpu??null}));
      }
      if (file==='lab13-local') {
        if (req.method!=='POST' || req.headers.origin!==origin ||
            req.headers['content-type']!=='application/json' || req.headers['x-duet-request']!=='1')
          return stop(403);
        let size=0;
        const parts=[];
        for await (const chunk of req) {
          size+=chunk.length;
          if (size>6144) return stop(413);
          parts.push(chunk);
        }
        let request,device;
        try {
          const {key,note,mode}=JSON.parse(Buffer.concat(parts).toString('utf8'));
          if (mode!==undefined) {
            if (key!=='llama' || !managed || !['cpu','gpu'].includes(mode)) return stop(400);
            if (mode==='gpu' && !managed.gpu) return stop(409);
            device=mode;
          }
          request=requestFor(key,note);
        } catch {return stop(400);}
        const ctrl=new AbortController();
        const timer=setTimeout(()=>ctrl.abort(),60000);
        res.once('close',()=>ctrl.abort());
        try {
          if (device) {
            const result=await managed.generate(device,request.body,ctrl.signal);
            return res.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store',
              'X-Duet-Device':result.device,'X-Duet-Layers':result.layers}).end(result.text);
          }
          const answer=await fetch(request.url,{method:'POST',headers:{'Content-Type':'application/json'},
            body:JSON.stringify(request.body),redirect:'error',signal:ctrl.signal});
          const text=await receiveText(answer);
          return res.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'}).end(text);
        } catch {return stop(502);}
        finally {clearTimeout(timer);}
      }
      if (req.method!=='GET' || !/^(?:(?:vendor|fonts|examples)\/)?[\w.-]+$/.test(file)
          || !Object.hasOwn(types,extname(file))) return stop(404);
      const body=await readFile(new URL(file,source && file.startsWith('lab13')?local:bundle));
      res.writeHead(200,{'Content-Type':types[extname(file)],'Content-Length':body.length,
        'X-Content-Type-Options':'nosniff','Cache-Control':'no-cache'}).end(body);
    } catch {stop(404);}
  });
  await new Promise((ok,fail)=>server.once('error',fail).listen(port,'127.0.0.1',ok));
  origin='http://127.0.0.1:'+server.address().port;
  server.once('close',()=>managed?.stop());
  return {server,base:origin+prefix};
}

if (process.argv[1]===fileURLToPath(import.meta.url)) {
  try {
    await readFile(new URL('../dist/site/lab13.html',import.meta.url));
    const {values}=parseArgs({options:{gguf:{type:'string'},llama:{type:'string'}}});
    const managed=values.gguf?await launcher(values.llama||'llama-server',values.gguf):null;
    const {base}=await serveDuet({managed});
    if (managed) {
      console.log('CPU · '+(managed.gpu??'nie znaleziono obsługiwanego GPU'));
      process.once('exit',()=>managed.stop());
      for (const signal of ['SIGINT','SIGTERM']) process.once(signal,()=>process.exit(0));
    }
    console.log('Otwórz '+base+'lab13.html · Zakończ przez Ctrl+C');
  } catch (error) {
    console.error(error.code==='ENOENT'?'Najpierw przygotuj stronę AIM w dist/site.':error.message);
    process.exitCode=1;
  }
}
