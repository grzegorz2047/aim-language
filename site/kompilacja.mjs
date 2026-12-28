export let compiler;
export function compile(source,files,signal) {
  signal.throwIfAborted();
  compiler??=new Worker('./compiler-worker.mjs',{type:'module'});
  return new Promise((resolve,reject)=>{
    const stop=()=>finish(signal.reason);
    const timer=setTimeout(()=>finish(Error('Kompilacja trwa ponad 90 s. Sprawdź połączenie lub skróć program.')),90000);
    function finish(error,data) {
      signal.removeEventListener('abort',stop);
      clearTimeout(timer);
      compiler.onmessage=compiler.onerror=compiler.onmessageerror=null;
      if (error) {
        compiler.terminate(); compiler=null;
        reject(error);
      } else if (data.error) reject(Error(data.error));
      else resolve(data);
    }
    compiler.onmessage=e=>finish(null,e.data);
    compiler.onerror=compiler.onmessageerror=()=>finish(Error('Nie udało się załadować środowiska kompilatora.'));
    signal.addEventListener('abort',stop,{once:true});
    try { compiler.postMessage({source,files}); } catch (e) { finish(e); }
  });
}
