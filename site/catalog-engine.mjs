import { palette } from './palette.mjs';

const local = file => new URL('./' + file, import.meta.url);
export async function catalog() {
  const response = await fetch(local('catalog.json'));
  if (!response.ok) throw Error('Nie udało się pobrać katalogu AIM. Odśwież stronę.');
  return response.json();
}

// Tytuły, opisy i wskazówki programów w innym języku niż polski.
export async function descriptions(lang) {
  if (lang === 'pl') return {};
  const response = await fetch(local('catalog.' + lang + '.json'));
  if (!response.ok) throw Error('Nie udało się pobrać katalogu AIM. Odśwież stronę.');
  return response.json();
}

async function model(entry, signal) {
  if (!/^examples\/program-[\w.-]+\.onnx$/.test(entry.model)) throw Error('Nieznany plik modelu.');
  const url = local(entry.model);
  url.searchParams.set('v', entry.hash.slice(0, 16));
  const response = await fetch(url, {signal});
  if (!response.ok) throw Error('Nie udało się pobrać modelu. Sprawdź połączenie.');
  const bytes = await response.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (bytes.byteLength !== entry.size ||
      Array.from(hash, b => b.toString(16).padStart(2, '0')).join('') !== entry.hash) {
    throw Error('Plik modelu nie pasuje do wersji katalogu. Odśwież stronę lub zaktualizuj pakiet offline.');
  }
  return bytes;
}

export async function download(entry) {
  return new Blob([await model(entry)], {type:'application/octet-stream'});
}

function prepare(port, values) {
  const shape = [...port.shape];
  if (!Array.isArray(values)) throw Error('Brakuje danych dla ' + port.name + '.');
  const width = shape.slice(1).reduce((a,b) => a*b, 1);
  if (port.flex) {
    const rows = values.length / width;
    if (shape[0] === 'B') {
      if (!Number.isInteger(rows) || rows < 1 || rows > 64) {
        throw Error('Podaj od 1 do 64 pełnych wierszy po ' + width + ' liczb.');
      }
    } else if (values.length > 4096) throw Error('Limit demonstracji to 4096 bajtów.');
    shape[0] = rows;
  } else if (shape[0]*width !== values.length) {
    throw Error(port.name + ' wymaga dokładnie ' + shape[0]*width + ' liczb.');
  }
  for (const [i, number] of values.entries()) {
    const min = port.paddingFrom !== undefined && i%width >= port.paddingFrom ? -1 : 0;
    const max = port.maxId ?? 255;
    if (!Number.isInteger(number) || number < min || number > max) {
      throw Error('Pozycja ' + (i+1) + ' wymaga liczby całkowitej od ' + min + ' do ' + max + '.');
    }
  }
  return {name:port.name, type:port.type, shape, values};
}

const chart = ['101722','cfdaf5','313d54','65c3fb','ad97ff','fa6371','fed575','778595','50d9ac','fa6371']
  .map(hex => [...hex.match(/../g).map(c => parseInt(c,16)), 255]);

function render(entry, outputs, preserveText) {
  const ports = Object.fromEntries(outputs.map(o => [o.name, o]));
  const grid = entry.kind === 'raster' ? ports.output : ports.image;
  let image = null, text = '';
  if (grid && grid.values.length > 1) {
    const [height,width] = grid.shape;
    const colors = entry.id === 'raster/north_raster.aim' ? palette : chart;
    const rgba = new Uint8ClampedArray(width * height * 4);
    grid.values.forEach((v,i) => rgba.set(colors[v] || [0,0,0,255], i*4));
    image = {width, height, rgba};
  }
  const textual = ['sequential','frames','generate','recognize','pipeline'].includes(entry.kind) ||
    ['decisions/order.aim','roadmap10/zmiana/zmiana.aim'].includes(entry.id);
  const record=entry.kind==='record' && ports.length && ports.output &&
    (textual || entry.recordText || /\bprint\b/.test(entry.source || ''));
  if (record || textual) {
    const {values, shape} = ports.output;
    const stride = shape.at(-1);
    const lengths = ports.length?.values ?? [values.length];
    const exact = preserveText && entry.kind === 'sequential';
    const decoder = new TextDecoder('utf-8', {fatal:!!record, ignoreBOM:exact});
    text = lengths.map((n,i) => {
      const bytes = values.slice(i*stride, i*stride+n);
      if (record) {
        try {
          const s=decoder.decode(Uint8Array.from(bytes));
          if (!/[\x00-\x08\x0b-\x1f\x7f-\x9f]/.test(s)) return s.replace(/\n$/, '');
        } catch { /* Binary record. Keep the actual bytes visible. */ }
        return bytes.join(' ');
      }
      const s = decoder.decode(Uint8Array.from(bytes));
      return exact ? s : s.replace(/\n$/, '');
    }).join('\n');
  }
  const empty = ports.length?.values.length > 0 && ports.length.values.every(n => n === 0);
  return {text, image, empty};
}

// Reuse the WASM runtime between calls. Terminate it for a cancelled or stalled run.
let worker, busy = false;
export async function run(entry, data, {signal, compiled, preserveText = false} = {}) {
  signal?.throwIfAborted();
  const inputs = entry.inputs.map(p => prepare(p, data[p.name]));
  if (busy) throw Error('Poczekaj na zakończenie poprzedniego programu.');
  const bytes = compiled ? compiled.slice().buffer : await model(entry, signal);
  signal?.throwIfAborted();
  if (busy) throw Error('Poczekaj na zakończenie poprzedniego programu.');
  worker ??= new Worker(local('catalog-worker.mjs'), {type:'module'});
  busy = true;
  return new Promise((resolve, reject) => {
    function finish(error, result) {
      clearTimeout(timer);
      signal?.removeEventListener('abort', abort);
      worker.onerror = worker.onmessage = worker.onmessageerror = null;
      busy = false;
      if (error) {
        worker.terminate();
        worker = null;
        reject(error);
      } else {
        resolve(result);
      }
    }
    const timer = setTimeout(() => finish(Error('Przekroczono 30 sekund. Spróbuj podać mniej danych.')), 30000);
    const abort = () => finish(signal.reason);
    signal?.addEventListener('abort', abort, {once:true});
    worker.onerror = worker.onmessageerror = () => finish(Error('Nie udało się uruchomić WebAssembly. Sprawdź wersję przeglądarki.'));
    worker.onmessage = ({data}) => {
      if (data.error) return finish(Error('Błąd obliczeń ONNX. ' + data.error));
      try {
        finish(null, {...data, ...render(entry, data.outputs, preserveText)});
      } catch (error) { finish(error); }
    };
    try { worker.postMessage({bytes, inputs}, [bytes]); }
    catch (error) { finish(error); }
  });
}
