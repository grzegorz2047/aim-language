import { loadPyodide } from './vendor/pyodide.mjs';

let runtime;
async function boot() {
  const vendor = new URL('./vendor/', import.meta.url);
  const [py, archive] = await Promise.all([
    loadPyodide({indexURL:vendor.href, packages:['numpy','protobuf','safetensors']}),
    fetch(new URL('aim-compiler.zip', vendor)).then(r => {
      if (!r.ok) throw Error('Nie można pobrać kompilatora.');
      return r.arrayBuffer();
    }),
  ]);
  py.unpackArchive(archive, 'zip', {extractDir:'/compiler'});
  py.runPython("import sys\nsys.path.insert(0,'/compiler')\nimport play");
  return py;
}
self.onmessage = async ({data:{source,files,offer}}) => {
  try {
    const py = await (runtime ??= boot());
    if (offer) {
      py.globals.set('request', JSON.stringify(offer));
      try {
        self.postMessage({response:JSON.parse(py.runPython('play.offer(request)'))});
      } finally { py.globals.delete('request'); }
      return;
    }
    if (files.length>16 || files.reduce((total,f)=>total+f.bytes.byteLength,0)>8*1024**2)
      throw Error('Maksymalnie 16 plików i 8 MiB.');
    py.runPython("import shutil\nfrom pathlib import Path\nif Path('/project').exists(): shutil.rmtree('/project')\nPath('/project').mkdir()");
    const names = new Set(['main.aim']);
    for (const {name, bytes} of files) {
      if (!/^[\p{L}\d_-][\p{L}\d._ -]*\.(?:aim|csv|txt|json|safetensors|onnx)$/u.test(name) || names.has(name))
        throw Error('Nieprawidłowa lub powtórzona nazwa pliku '+name+'.');
      names.add(name);
      py.FS.writeFile('/project/'+name, bytes);
    }
    py.FS.writeFile('/project/main.aim', source);
    // Source and dependencies are files in an ephemeral WASM filesystem.
    // The string passed to Python is constant.
    const entry = JSON.parse(py.runPython('play.compile_project()'));
    const bytes = py.FS.readFile('/out.onnx'), safe = py.FS.readFile('/out.safetensors');
    self.postMessage({entry, bytes, safe}, [bytes.buffer,safe.buffer]);
  } catch (e) {
    const message = String(e.message || e).trim();
    // Pyodide attaches a traceback to a compiler error. Preserve the actual
    // diagnostic, including the module and source location.
    const reason = message.includes('Traceback (most recent call last):')
      ? message.split('\n').at(-1).replace(/^(?:\w+\.)*\w*Error:\s*/, '')
      : message;
    self.postMessage({error:reason.slice(0,1200)});
  }
};
