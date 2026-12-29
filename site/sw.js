// Opt-in offline installation. Each published version is a complete snapshot.
const base=self.registration.scope;
const namespace='aim-studio/'+base;
const control=namespace+'control';
const pointer=base+'.offline-active';
const budget=48*1024*1024;
let updating=false;

self.addEventListener('install',event=>event.waitUntil(self.skipWaiting()));
self.addEventListener('activate',event=>event.waitUntil(self.clients.claim()));

async function active() {
  const saved=await (await caches.open(control)).match(pointer);
  return saved ? saved.json() : null;
}

async function serve(request,key) {
  const current=await active();
  if (current && current.files.some(([file])=>file===key)) {
    const response=await caches.match(base+key,{cacheName:current.name});
    if (response) return response;
  }
  return fetch(request);
}

self.addEventListener('fetch',event=>{
  const url=event.request.url;
  if (event.request.method!=='GET' || !url.startsWith(base)) return;
  const key=url.slice(base.length).split(/[?#]/)[0] || 'index.html';
  event.respondWith(serve(event.request,key));
});

async function hash(data) {
  const bytes=new Uint8Array(await crypto.subtle.digest('SHA-256',data));
  return Array.from(bytes,n=>n.toString(16).padStart(2,'0')).join('');
}

async function verifyManifest(manifest,bytes) {
  if (manifest?.format!==1 || !Array.isArray(manifest.files) ||
      await hash(new TextEncoder().encode(JSON.stringify(manifest.files)))!==manifest.version) {
    throw Error('Nie można potwierdzić wersji plików.');
  }
  const names=new Set();
  for (const [file,size,digest] of manifest.files) {
    if (!/^(?:(?:vendor|examples|fonts)\/)?[\w-][\w.-]*$/.test(file) ||
        names.has(file) || !Number.isSafeInteger(size) || size<=0 || !/^[0-9a-f]{64}$/.test(digest)) {
      throw Error('Błędna lista plików offline.');
    }
    names.add(file);
    bytes+=size;
    if (bytes>budget) throw Error('Pakiet przekracza 48 MiB.');
  }
  for (const name of ['polka.html','lessons.json','nauka.html','nauka.css','nauka.mjs','lekcje.mjs',
                      'lab13.html','lab13.mjs','lab13-core.mjs','lab13.css','lab13.webmanifest',
                      'playground.html','playground.css','playground.mjs','compiler-worker.mjs',
                      'oferty.html','oferty.mjs','rysik.html','rysik.mjs','rysik.css',
                      'vendor/pyodide.mjs','vendor/pyodide.asm.mjs','vendor/pyodide.asm.wasm','vendor/pyodide-lock.json','vendor/python_stdlib.zip',
                      'vendor/aim-compiler.zip','catalog.json','katalog.html','katalog.mjs','catalog-engine.mjs','catalog-worker.mjs',
                      'katalog.css','record-fields.mjs','wyniki.mjs','palette.mjs','pracownia.html','pracownia.mjs','pracownia.css',
                      'pracownia-czat.mjs','pracownia-pauza.mjs','pracownia-dublety.mjs','examples/harbor.png',
                      'examples/wyjazdy.tsv','examples/pytanie.onnx','examples/pairs.onnx','examples/gap.onnx',
                      'index.html','app.mjs','style.css','mozaika.html','mozaika.mjs','mozaika.css',
                      'sw.js','offline.mjs','project.mjs','print.mjs','manifest.webmanifest','tile-192.png',
                      'tile-512.png','examples/mosaic.onnx','examples/toucan.png','mosaic-worker.mjs',
                      'vendor/ort.wasm.min.mjs','vendor/ort-wasm-simd-threaded.mjs','vendor/ort-wasm-simd-threaded.wasm']) {
    if (!names.has(name)) throw Error('Niepełny pakiet offline.');
  }
  return bytes;
}

async function verified(response,size,digest) {
  if (!response?.ok) return false;
  const bytes=await response.arrayBuffer();
  return bytes.byteLength===size && await hash(bytes)===digest;
}

async function status(current) {
  if (!current) return null;
  const cache=await caches.open(current.name);
  for (const [file,size,digest] of current.files) {
    if (!await verified(await cache.match(base+file),size,digest)) return null;
  }
  return {version:current.version,bytes:current.bytes};
}

async function download(port) {
  if (updating) throw Error('Trwa już pobieranie w innej karcie.');
  updating=true;
  const name=namespace+'release-'+crypto.randomUUID();
  let committed=false;
  try {
    const options={cache:'no-store',redirect:'error',credentials:'omit'};
    const response=await fetch(base+'offline.json',{...options,signal:AbortSignal.timeout(60000)});
    if (!response.ok) throw Error('Brak listy zasobów. Sprawdź połączenie.');
    const raw=await response.arrayBuffer();
    const manifest=JSON.parse(new TextDecoder().decode(raw));
    const bytes=await verifyManifest(manifest,raw.byteLength);
    const previous=await active();
    const {version,files}=manifest;
    if (previous?.version===version) {
      const current=await status(previous);
      if (current) return current;
    }
    // Never touch the active cache until the new snapshot is complete.
    const store=await caches.open(name);
    let done=0;
    const queue=files.values();
    async function save() {
      for (const [file,size,digest] of queue) {
        const url=base+file;
        const asset=await fetch(url,{...options,signal:AbortSignal.timeout(60000)});
        if (!await verified(asset.clone(),size,digest)) throw Error('Brak pliku lub niezgodna wersja. Spróbuj ponownie.');
        await store.put(url,asset);
        port.postMessage({done:++done,total:files.length});
      }
    }
    const workers=await Promise.allSettled(Array.from({length:5},save));
    const failed=workers.find(result=>result.status==='rejected');
    if (failed) throw failed.reason;
    // Even a well-formed manifest must cover every model in this version of the catalogue.
    const runtime=await (await store.match(base+'vendor/pyodide-lock.json')).json();
    const programs=await (await store.match(base+'catalog.json')).json();
    const digests=new Map(files.map(([path,,digest])=>[path,digest]));
    for (const key of ['numpy','protobuf','safetensors']) {
      const pkg=runtime.packages[key];
      if (digests.get('vendor/'+pkg.file_name)!==pkg.sha256) throw Error('Brak składnika kompilatora.');
    }
    if (!Array.isArray(programs) || !programs.length ||
        programs.some(p=>!digests.has(p.model) || digests.get(p.model)!==p.hash)) {
      throw Error('Niepełny pakiet modeli w katalogu.');
    }
    const snapshot={name,version,bytes,files};
    if (!await status(snapshot)) throw Error('Nie można potwierdzić zapisu wszystkich plików.');
    const meta=await caches.open(control);
    await meta.put(pointer,Response.json(snapshot));
    committed=true;
    if (previous) await caches.delete(previous.name).catch(()=>{});
    return {version,bytes};
  } finally {
    if (!committed) await caches.delete(name).catch(()=>{});
    updating=false;
  }
}

self.addEventListener('message',event=>{
  const port=event.ports[0];
  if (!port || !['status','download'].includes(event.data)) return;
  const operation=event.data==='download'?download(port):active().then(status);
  event.waitUntil(operation.then(result=>port.postMessage({result})).catch(error=>{
    const message = error.name==='QuotaExceededError' ? 'Brakuje miejsca. Zwolnij miejsce na urządzeniu.' :
      error.name==='Error' ? error.message : 'Pobieranie przerwane. Sprawdź połączenie i spróbuj ponownie.';
    port.postMessage({error:message});
  }));
});
