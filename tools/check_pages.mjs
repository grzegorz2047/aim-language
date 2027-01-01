// Separate from the builder. Upload only an exact, closed set of public files.
import { lstatSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';

const current = fileURLToPath(import.meta.url);
const root = dirname(dirname(current));
export const output = join(root, 'dist/site');
const read = path => readFileSync(join(root, path));
const modules = 'site/node_modules';
const fontBase = modules + '/@fontsource-variable';

function expectedFiles() {
  const entries = [
    ['index.html', 'site/index.html'],
    ['duplex26.html', 'dist/pages-catalog/duplex26.html'],
    ['dojazd221.html', 'dist/pages-catalog/dojazd221.html'],
    ['paczka22.html', 'dist/pages-catalog/paczka22.html'],
    ['zwroty21.html', 'dist/pages-catalog/zwroty21.html'],
    ['kurs20.html', 'dist/pages-catalog/kurs20.html'],
    ['odbior19.html', 'dist/pages-catalog/odbior19.html'],
    ['polka.html', 'dist/pages-catalog/polka.html'],
    ['okruch.html', 'dist/pages-catalog/okruch.html'],
    ['cena-za-kilogram.html', 'dist/pages-catalog/cena-za-kilogram.html'],
    ['docinka.html', 'dist/pages-catalog/docinka.html'],
    ['nagrania.html', 'dist/pages-catalog/nagrania.html'],
    ['kurs.html', 'site/kurs.html'],
    ['kurs.css', 'site/kurs.css'],
    ['kurs.mjs', 'site/kurs.mjs'],
    ['kurs-liczby.mjs', 'site/kurs-liczby.mjs'],
    ['teksty.mjs', 'site/teksty.mjs'],
    ['strona.mjs', 'site/strona.mjs'],
    ['kompilacja.mjs', 'site/kompilacja.mjs'],
    ['kurs.json', 'dist/pages-catalog/kurs.json'],
    ['poradniki.json', 'dist/pages-catalog/poradniki.json'],
    ['kurs.en.json', 'dist/pages-catalog/kurs.en.json'],
    ['poradniki.en.json', 'dist/pages-catalog/poradniki.en.json'],
    ['spacer.html', 'dist/pages-catalog/spacer.html'],
    ['pokolenia.html', 'dist/pages-catalog/pokolenia.html'],
    ['lekcje15.html', 'dist/pages-catalog/lekcje15.html'],
    ['tabela.html', 'dist/pages-catalog/tabela.html'],
    ['style.css', 'site/style.css'],
    ['lessons.json', 'dist/pages-catalog/lessons.json'],
    ['lab13.webmanifest', 'site/lab13.webmanifest'],
    ['lab13.html', 'site/lab13.html'],
    ['lab13.css', 'site/lab13.css'],
    ['lab13.mjs', 'site/lab13.mjs'],
    ['lab13-core.mjs', 'site/lab13-core.mjs'],
    ['nauka.html', 'site/nauka.html'],
    ['nauka.css', 'site/nauka.css'],
    ['nauka.mjs', 'site/nauka.mjs'],
    ['lekcje.mjs', 'site/lekcje.mjs'],
    ['app.mjs', 'site/app.mjs'],
    ['catalog.json', 'dist/pages-catalog/catalog.json'],
    ['catalog.en.json', 'dist/pages-catalog/catalog.en.json'],
    ['vendor/aim-compiler.zip', 'dist/pages-catalog/aim-compiler.zip'],
    ['runtime-licenses.txt', 'dist/pages-catalog/runtime-licenses.txt'],
    ['playground.html', 'site/playground.html'],
    ['playground.css', 'site/playground.css'],
    ['playground.mjs', 'site/playground.mjs'],
    ['compiler-worker.mjs', 'site/compiler-worker.mjs'],
    ['oferty.html', 'site/oferty.html'],
    ['oferty.mjs', 'site/oferty.mjs'],
    ['rysik.html', 'site/rysik.html'],
    ['rysik.mjs', 'site/rysik.mjs'],
    ['rysik.css', 'site/rysik.css'],
    ['katalog.html', 'site/katalog.html'],
    ['record-fields.mjs', 'site/record-fields.mjs'],
    ['wyniki.mjs', 'site/wyniki.mjs'],
    ['katalog.css', 'site/katalog.css'],
    ['katalog.mjs', 'site/katalog.mjs'],
    ['catalog-engine.mjs', 'site/catalog-engine.mjs'],
    ['catalog-worker.mjs', 'site/catalog-worker.mjs'],
    ['palette.mjs', 'site/palette.mjs'],
    ['pracownia.html', 'site/pracownia.html'],
    ['pracownia.css', 'site/pracownia.css'],
    ['pracownia.mjs', 'site/pracownia.mjs'],
    ['pracownia-pauza.mjs', 'site/pracownia-pauza.mjs'],
    ['pracownia-dublety.mjs', 'site/pracownia-dublety.mjs'],
    ['pracownia-czat.mjs', 'site/pracownia-czat.mjs'],
    ['examples/gap.onnx', 'examples/lab9/gap.onnx'],
    ['examples/pairs.onnx', 'examples/lab8/pairs.onnx'],
    ['examples/harbor.png', 'examples/lab8/harbor.png'],
    ['examples/pytanie.onnx', 'examples/roadmap10/pytanie.onnx'],
    ['examples/wyjazdy.tsv', 'examples/roadmap10/wyjazdy.tsv'],
    ['icon.svg', 'site/icon.svg'],
    ['preview.png', 'examples/lab4/polar.png'],
    ['mozaika.html', 'site/mozaika.html'],
    ['mozaika.css', 'site/mozaika.css'],
    ['mozaika.mjs', 'site/mozaika.mjs'],
    ['mosaic-worker.mjs', 'site/mosaic-worker.mjs'],
    ['project.mjs', 'site/project.mjs'],
    ['print.mjs', 'site/print.mjs'],
    ['offline.mjs', 'site/offline.mjs'],
    ['sw.js', 'site/sw.js'],
    ['tile-192.png', 'site/tile-192.png'],
    ['tile-512.png', 'site/tile-512.png'],
    ['manifest.webmanifest', 'site/manifest.webmanifest'],
    ['examples/toucan.png', 'examples/lab5/toucan.png'],
    ['examples/mosaic.aim', 'examples/lab5/mosaic.aim'],
    ['examples/mosaic.onnx', 'examples/lab5/mosaic.onnx'],
    ['examples/swatch.safetensors', 'examples/lab5/swatch.safetensors'],
  ];
  const sources = new Map();
  function addSource(name, source) {
    if (sources.has(name)) throw Error('Duplicate public page on the allowlist: ' + name);
    sources.set(name, source);
  }
  for (const [name, source] of entries) addSource(name, source);
  const pyDir = modules + '/pyodide/';
  const packages = JSON.parse(read(pyDir+'pyodide-lock.json')).packages;
  for (const name of ['pyodide.mjs','pyodide.asm.mjs','pyodide.asm.wasm','pyodide-lock.json','python_stdlib.zip']) {
    addSource('vendor/'+name,pyDir+name);
  }
  for (const key of ['numpy','safetensors','protobuf']) {
    const {file_name,sha256}=packages[key];
    if (createHash('sha256').update(read(pyDir+file_name)).digest('hex')!==sha256) throw Error('Wheel mismatch '+key);
    addSource('vendor/'+file_name,pyDir+file_name);
  }
  const catalog = JSON.parse(read('dist/pages-catalog/catalog.json'));
  const hidden = JSON.parse(read('tools/pages_hidden.json'));
  const programs = readdirSync(join(root, 'examples'), {recursive:true}).filter(x => x.endsWith('.aim'))
    .map(x => x.replaceAll('\\', '/')).filter(x => !x.startsWith('net/') && !(x in hidden)).sort();
  if (JSON.stringify(programs) !== JSON.stringify(catalog.map(p => p.id))) throw Error('Incomplete catalogue');
  for (const {id, source, model, size, hash} of catalog) {
    const file = 'examples/program-' + id.slice(0, -4).replaceAll('/', '--') + '.onnx';
    const bytes = read('dist/pages-catalog/' + file);
    const original = read('examples/' + id).toString('utf8').replace(/^\uFEFF/, '').replaceAll('\r\n', '\n');
    if (model !== file || source !== original || size !== bytes.length ||
        hash !== createHash('sha256').update(bytes).digest('hex')) throw Error('Stale catalogue entry ' + id);
    addSource(file, 'dist/pages-catalog/' + file);
  }
  const examples = ['dostawa', 'hello', 'decisions/crate', 'raster/north_raster', 'lab6/notes'];
  addSource('examples/intent.safetensors', 'examples/lab6/intent.safetensors');
  addSource('examples/features.json', 'examples/lab6/features.json');
  for (const key of examples) {
    for (const ext of ['aim', 'onnx']) {
      const file = key.split('/').pop() + '.' + ext;
      addSource('examples/' + file, 'examples/' + key + '.' + ext);
    }
  }
  for (const vendor of ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
    addSource('vendor/' + vendor, modules + '/onnxruntime-web/dist/' + vendor);
  }
  for (const font of ['manrope', 'jetbrains-mono']) {
    for (const range of ['latin', 'latin-ext']) {
      const file = font + '-' + range + '-wght-normal.woff2';
      addSource('fonts/' + file, fontBase + '/' + font + '/files/' + file);
    }
  }
  const licenses = [
    ['AIM', 'LICENSE'],
    ['UCI', 'site/digits-license.txt'],
    ['ONNX Runtime Web', 'site/onnxruntime-license.txt'],
    ['manrope', fontBase + '/manrope/LICENSE'],
    ['jetbrains-mono', fontBase + '/jetbrains-mono/LICENSE'],
  ];
  const expected = new Map(Array.from(sources, ([key, source]) => [key, read(source)]));
  expected.set('licenses.txt', Buffer.from(licenses.map(([name, file]) => name + '\n\n' + read(file)).join('\n\n')));
  const hash = bytes => createHash('sha256').update(bytes).digest('hex');
  const files = [...expected.keys()].sort().map(name => {
    const body = expected.get(name);
    return [name, body.length, hash(body)];
  });
  const version = hash(JSON.stringify(files));
  expected.set('offline.json', Buffer.from(JSON.stringify({format:1, version, files}) + '\n'));
  return expected;
}

function contents(dir, prefix = '', files = []) {
  if (!lstatSync(dir).isDirectory()) throw Error('Not a directory (or linked): ' + prefix);
  for (const key of readdirSync(dir)) {
    const file = prefix + key;
    const path = join(dir, key);
    const stat = lstatSync(path);
    if (stat.isDirectory() && ['fonts', 'vendor', 'examples'].includes(file)) {
      contents(path, file + '/', files);
    } else {
      if (!stat.isFile() || stat.nlink !== 1) throw Error('Unexpected directory or link: ' + file);
      files.push(file);
    }
  }
  return files;
}

// Catch accidental developer paths and workspace-only material, including ONNX metadata.
// Generic notices and filenames in third-party runtimes are verified by exact package bytes.
export function checkPaths(data, name) {
  // The public TimeAPI FAQ has a literal /home/ segment in its HTTPS URL.
  const text = data.toString('latin1').replaceAll('https://timeapi.io/home/faqs', 'https://timeapi.io/');
  if (/(?:[A-Za-z]:[\\/]+(?:Users|Documents and Settings)[\\/]|\/(?:home|Users|mnt\/[a-z]\/Users)\/|file:\/\/\/|[\\/]AppData[\\/])/i.test(text)) {
    throw Error('Local workspace reference in ' + name);
  }
}

export function checkPages(directory = output) {
  const names = contents(directory);
  const expected = expectedFiles();
  let size = 0;
  for (const name of names) {
    if (!expected.has(name)) throw Error('Unexpected file: ' + name);
    const file = readFileSync(join(directory, name));
    if (!name.startsWith('vendor/') && !name.startsWith('fonts/')) checkPaths(file, name);
    if (file.length === 0 || !file.equals(expected.get(name))) throw Error('Unexpected content: ' + name);
    size += file.length;
    expected.delete(name);
  }
  if (expected.size) throw Error('Missing: ' + Array.from(expected.keys()).join(', '));
  if (size > 48*1024*1024) throw Error('Offline bundle exceeds 48 MiB.');
  return { files: names, size };
}

if (process.argv[1] && resolve(process.argv[1]) === current) {
  const report = checkPages();
  console.log('Checked %d public files (%d bytes).', report.files.length, report.size);
}
