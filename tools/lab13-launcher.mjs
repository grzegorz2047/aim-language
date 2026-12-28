// One isolated llama.cpp process per explicit request. No settings or existing services changed.
import {spawn,execFile} from 'node:child_process';
import {randomBytes} from 'node:crypto';
import {stat} from 'node:fs/promises';
import {createServer} from 'node:net';
import {resolve} from 'node:path';
import {promisify} from 'node:util';
import {setTimeout as delay} from 'node:timers/promises';
import {receiveText} from '../site/lab13-core.mjs';

export function firstGPU(text) {
  // Permit only accelerator families with explicit GPU semantics.
  return text.match(/^\s*((?:Vulkan|CUDA|ROCm|Metal|SYCL|HIP)\d*)\s*:/im)?.[1]??null;
}

export function evidence(text) {
  const match=text.match(/offloaded\s+(\d+)\s*\/\s*(\d+)\s+layers to GPU/i);
  if (!match || +match[1]<1 || +match[1]>+match[2])
    throw Error('Brak potwierdzenia przeniesienia warstw na GPU.');
  return match[1]+'/'+match[2];
}

export function flags(mode,gpu) {
  if (mode==='cpu') return ['--device','none','-ngl','0','--no-kv-offload','--no-op-offload'];
  if (mode==='gpu' && gpu) return ['--device',gpu,'-ngl','all'];
  throw Error('Brak obsługi wybranego urządzenia.');
}

async function freePort() {
  const probe=createServer();
  await new Promise((ok,fail)=>probe.once('error',fail).listen(0,'127.0.0.1',ok));
  const port=probe.address().port;
  await new Promise(ok=>probe.close(ok));
  return port;
}

export async function launcher(binary,filename) {
  const model=resolve(filename);
  if (!model.toLowerCase().endsWith('.gguf') || !(await stat(model)).isFile())
    throw Error('Wskaż lokalny plik Qwen w formacie GGUF.');
  const env=Object.fromEntries(Object.entries(process.env)
    .filter(([k])=>!k.startsWith('LLAMA_ARG_')&&!k.startsWith('LLAMA_API_KEY')));
  const {stdout,stderr}=await promisify(execFile)(binary,['--list-devices'],
    {env,timeout:15000,windowsHide:true});
  const gpu=firstGPU(stdout+'\n'+stderr);
  let current=null;
  return {gpu,stop:()=>current?.kill(),async generate(mode,body,signal) {
    const deviceFlags=flags(mode,gpu);
    const port=await freePort();
    signal.throwIfAborted();
    if (current) throw Error('Zaczekaj na poprzednie zapytanie.');
    const key=randomBytes(24).toString('hex');
    const endpoint='http://127.0.0.1:'+port;
    const headers={Authorization:'Bearer '+key,'Content-Type':'application/json'};
    const child=spawn(binary,['-m',model,'-a','qwen','--host','127.0.0.1','--port',String(port),
      '--api-key',key,'-c','2048','-np','1','-t','2','-tb','2','--no-webui','--cache-ram','0','--verbosity','4',...deviceFlags],
      {env,windowsHide:true,stdio:['ignore','pipe','pipe']});
    current=child;
    let log='',failed=false;
    const closing=new Promise(ok=>{
      child.once('error',()=>{failed=true;ok();});
      child.once('close',ok);
    });
    const capture=chunk=>{if (log.length<65536) log+=chunk.toString();};
    child.stderr.on('data',capture);
    child.stdout.on('data',capture);
    try {
      for (;;) {
        signal.throwIfAborted();
        if (failed || child.exitCode!==null || child.signalCode!==null) throw Error('Nie uruchomiono Qwen.');
        let ready=false;
        try {
          const h=await fetch(endpoint+'/health',{headers,signal,redirect:'error'});
          await h.text();
          ready=h.ok;
        } catch {signal.throwIfAborted();}
        if (ready) break;
        await delay(80,undefined,{signal});
      }
      child.stderr.off('data',capture).resume();
      child.stdout.off('data',capture).resume();
      const layers=mode==='gpu'?evidence(log):'0';
      log='';
      const answer=await fetch(endpoint+'/v1/chat/completions',{method:'POST',
        headers,body:JSON.stringify(body),redirect:'error',signal});
      return {text:await receiveText(answer),device:mode==='gpu'?gpu:'CPU',layers};
    } finally {
      if (child.exitCode===null && !child.killed) child.kill();
      await closing;
      current=null;
    }
  }};
}
