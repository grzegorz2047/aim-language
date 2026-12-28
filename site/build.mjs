// The Pages artifact contains only these public assets, independent of the working directory.
import { copyFile, mkdir, writeFile, readFile, lstat } from 'node:fs/promises';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';

const site = dirname(fileURLToPath(import.meta.url));
const root = dirname(site);
const out = join(root, 'dist/site');
const fonts = ['manrope', 'jetbrains-mono'];
const copies = new Map();
const venv = join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const python = process.env.AIM_PYTHON || (existsSync(venv) ? venv : 'python');
execFileSync(python, ['-X', 'utf8', 'tools/pages_catalog.py'], {cwd:root, stdio:'inherit'});
const stage = join(root, 'dist/pages-catalog');
execFileSync(python, ['-B','-X','utf8','demos/polka/build.py','--output',join(stage,'polka.html')], {cwd:root, stdio:'inherit'});
copies.set('polka.html', join(stage, 'polka.html'));
for (const name of ["okruch", "spacer", "docinka"]) {
  execFileSync(python, ['-B','-X','utf8',`demos/${name}/build.py`,'--output',join(stage,name+'.html')], {cwd:root, stdio:'inherit'});
  copies.set(name+'.html', join(stage, name+'.html'));
}
execFileSync(python, ['-B','-X','utf8','demos/lab17/build.py','--output',join(stage,'nagrania.html')], {cwd:root, stdio:'inherit'});
execFileSync(python, ['-B','-X','utf8','demos/oferty18/build.py','--output',join(stage,'oferty.html')], {cwd:root, stdio:'inherit'});
copies.set('oferty.html', join(stage, 'oferty.html'));
await import('./kurs-build.mjs');
for (const name of ['nagrania.html','kurs.json','poradniki.json']) copies.set(name,join(stage,name));
for (const name of ['kurs.html','kurs.mjs','kurs-liczby.mjs','kurs.css','kompilacja.mjs']) copies.set(name,join(site,name));
execFileSync(python, ['-B','-X','utf8','tools/pages_15.py'], {cwd:root, stdio:'inherit'});
execFileSync(python, ['-B','-X','utf8','demos/ewolucja/wykres.py','--output',join(stage,'pokolenia.html')], {cwd:root, stdio:'inherit'});
copies.set('pokolenia.html', join(stage, 'pokolenia.html'));
for (const name of ["lekcje15","tabela","klucze","licznik","wybor","dostawa"]) {
  copies.set(name+'.html', join(stage, name+'.html'));
}
execFileSync(python, ['-X','utf8','tools/pages_playground.py'], {cwd:root, stdio:'inherit'});
copies.set('runtime-licenses.txt', join(stage, 'runtime-licenses.txt'));
copies.set('vendor/aim-compiler.zip', join(stage, 'aim-compiler.zip'));
const pyDir=join(site,'node_modules/pyodide');
const packages=JSON.parse(await readFile(join(pyDir,'pyodide-lock.json'),'utf8')).packages;
for (const name of ['pyodide.mjs','pyodide.asm.mjs','pyodide.asm.wasm','pyodide-lock.json','python_stdlib.zip',
    ...['numpy','safetensors','protobuf'].map(pkg=>packages[pkg].file_name)]) {
  copies.set('vendor/'+name,join(pyDir,name));
}
for (const name of ['playground.html','playground.css','playground.mjs','compiler-worker.mjs',
    'oferty.html','oferty.mjs','rysik.html','rysik.mjs','rysik.css']) copies.set(name,join(site,name));
execFileSync(python, ['-X','utf8','tools/pages_lessons.py'], {cwd:root, stdio:'inherit'});
copies.set('lessons.json', join(stage, 'lessons.json'));
for (const name of ["lab13.webmanifest","lab13.html","lab13.css","lab13.mjs","lab13-core.mjs","nauka.html","nauka.css","nauka.mjs","lekcje.mjs"]) copies.set(name,join(site,name));
copies.set('catalog.json', join(stage, 'catalog.json'));
for (const {model} of JSON.parse(await readFile(join(stage, 'catalog.json'), 'utf8'))) {
  if (!/^examples\/program-[\w.-]+\.onnx$/.test(model) || copies.has(model)) throw Error('Invalid model ' + model);
  copies.set(model, join(stage, model));
}
for (const name of [
    'katalog.html', 'katalog.css', 'katalog.mjs', 'record-fields.mjs', 'catalog-engine.mjs',
    'catalog-worker.mjs', 'palette.mjs', 'pracownia.html', 'pracownia.css',
    'pracownia.mjs', 'pracownia-pauza.mjs', 'pracownia-dublety.mjs', 'pracownia-czat.mjs']) {
  copies.set(name, join(site, name));
}
for (const source of [
    'lab9/gap.onnx', 'lab8/pairs.onnx', 'lab8/harbor.png',
    'roadmap10/pytanie.onnx', 'roadmap10/wyjazdy.tsv']) {
  copies.set('examples/' + source.split('/').pop(), join(root, 'examples', source));
}
for (const name of ['index.html', 'style.css', 'icon.svg', 'app.mjs']) copies.set(name, join(site, name));
for (const name of ['mozaika.html','mozaika.css','mozaika.mjs','mosaic-worker.mjs','project.mjs',
                    'print.mjs','offline.mjs','sw.js','manifest.webmanifest','tile-192.png','tile-512.png']) {
  copies.set(name, join(site, name));
}
for (const name of ['mosaic.onnx','mosaic.aim','swatch.safetensors','toucan.png']) {
  copies.set('examples/' + name, join(root,'examples/lab5',name));
}
for (const name of ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
  copies.set('vendor/' + name, join(site, 'node_modules/onnxruntime-web/dist', name));
}
for (const font of fonts) {
  for (const range of ['latin', 'latin-ext']) {
    const name = font + '-' + range + '-wght-normal.woff2';
    copies.set('fonts/' + name, join(site, 'node_modules/@fontsource-variable', font, 'files', name));
  }
}
for (const key of ['hello', 'decisions/crate', 'generation/notice', 'raster/north_raster', 'lab6/notes']) {
  for (const ext of ['aim', 'onnx']) {
    copies.set('examples/' + key.split('/').pop() + '.' + ext, join(root, 'examples', key + '.' + ext));
  }
}
copies.set('examples/writer.safetensors', join(root, 'examples/generation/writer.safetensors'));
for (const name of ['intent.safetensors', 'features.json']) {
  copies.set('examples/' + name, join(root, 'examples/lab6/', name));
}
copies.set('preview.png', join(root, 'examples/lab4/polar.png'));
for (const [file, source] of copies) {
  if (!(await lstat(source)).isFile()) throw Error('Expected regular file ' + relative(root, source));
  const destination = join(out, file);
  await mkdir(dirname(destination), { recursive: true });
  await copyFile(source, destination);
}
const notices = [
  ['AIM', join(root, 'LICENSE')],
  ['UCI', join(site, 'digits-license.txt')],
  ['ONNX Runtime Web', join(site, 'onnxruntime-license.txt')],
  ...fonts.map(f => [f, join(site, 'node_modules/@fontsource-variable', f, 'LICENSE')])
];
const licenses = await Promise.all(notices.map(async ([name, path]) => name + '\n\n' + await readFile(path, 'utf8')));
await writeFile(join(out, 'licenses.txt'), licenses.join('\n\n'));
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const files = [];
for (const name of [...copies.keys(), 'licenses.txt'].sort()) {
  const data = await readFile(join(out, name));
  files.push([name, data.length, sha(data)]);
}
const manifest = JSON.stringify({format:1, version:sha(JSON.stringify(files)), files}) + '\n';
const size = files.reduce((total, [,bytes]) => total+bytes, Buffer.byteLength(manifest));
if (size > 48*1024*1024) throw Error('Offline bundle exceeds 48 MiB.');
await writeFile(join(out,'offline.json'),manifest);
console.log('Built %d public files (%d bytes) in dist/site/', files.length+1, size);
