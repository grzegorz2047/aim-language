// The Pages artifact contains only these public assets, independent of the working directory.
import { copyFile, mkdir, writeFile, readFile, lstat } from 'node:fs/promises';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';

const site = dirname(fileURLToPath(import.meta.url));
const root = dirname(site);
const out = join(root, 'dist/site');
const fonts = ['manrope', 'jetbrains-mono'];
const copies = new Map();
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
if (size > 25*1024*1024) throw Error('Offline bundle exceeds 25 MiB.');
await writeFile(join(out,'offline.json'),manifest);
console.log('Built %d public files (%d bytes) in dist/site/', files.length+1, size);
