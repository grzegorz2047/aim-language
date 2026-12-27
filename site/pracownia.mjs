import * as ort from './vendor/ort.wasm.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.logLevel = 'error';

const $ = id => document.getElementById(id);
const loaders = {
  pauza: () => import('./pracownia-pauza.mjs'),
  dublety: () => import('./pracownia-dublety.mjs'),
  czat: () => import('./pracownia-czat.mjs')
};
const initialized = new Map();

async function asset(name) {
  const response = await fetch(new URL('./examples/' + name, import.meta.url));
  if (!response.ok) throw Error('Nie udało się wczytać pliku ' + name + '. Odśwież stronę.');
  return new Uint8Array(await response.arrayBuffer());
}

async function open(bytes) {
  const model = await ort.InferenceSession.create(bytes, {executionProviders:['wasm']});
  if (model.inputNames.join() !== 'input' || [...model.outputNames].sort().join() !== 'length,output,status') {
    await model.release();
    throw Error('Niezgodny interfejs modelu AIM.');
  }
  return model;
}

async function run(model, data, width, nout=1) {
  const n = data.length / width;
  if (!Number.isInteger(n) || !n || n > 65536) throw Error('Niepoprawna liczba rekordów AIM.');
  const input = new ort.Tensor('uint8', data, [n, width]);
  let result = {};
  try {
    result = await model.run({input});
    const {output,length,status} = result;
    if (output.type !== 'uint8' || output.dims.join() !== [n,nout].join() ||
        length.type !== 'int64' || length.dims.join() !== String(n) ||
        status.type !== 'int64' || status.dims.join() !== String(n)) throw Error('Niepoprawny układ wyniku AIM.');
    for (let i=0; i<n; i++) {
      if (status.data[i] !== 0n || length.data[i] !== (nout===7 && output.data[i*nout]===0 ? 1n : BigInt(nout))) {
        throw Error('AIM odrzucił rekord. Sprawdź wartości.');
      }
    }
    return output.data.slice();
  } finally {
    for (const value of [input, ...Object.values(result)]) value.dispose();
  }
}

function download(blob, name) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 15000);
}

function bindFile(button, input, task, change) {
  $(button).onclick = () => $(input).click();
  $(input).onchange = () => {
    const file = $(input).files[0];
    $(input).value = '';
    if (file) void task(() => change(file));
  };
}

function status() {
  const pane = document.querySelector('section:not([hidden])');
  $('status').textContent = pane.dataset.state || 'Wczytuję model…';
}

function api(section) {
  const error = section.querySelector('.error');
  const controls = section.querySelector('fieldset');
  async function task(fn) {
    if (section.getAttribute('aria-busy') === 'true') return;
    section.setAttribute('aria-busy','true');
    const focused = document.activeElement;
    controls.disabled = true;
    error.hidden = true;
    section.dataset.state = section.dataset.ready ? 'Przetwarzam…' : 'Wczytuję model…';
    status();
    try {
      await fn();
      section.dataset.ready = 'true';
      section.dataset.state = 'AIM działa lokalnie';
    } catch (e) {
      section.dataset.state = 'Sprawdź dane';
      error.textContent = e instanceof Error ? e.message : 'Nie udało się odczytać danych.';
      error.hidden = false;
    } finally {
      controls.disabled = !section.dataset.ready;
      if (!section.hidden && focused && controls.contains(focused) && document.activeElement === document.body) {
        focused.focus({preventScroll:true});
      }
      section.setAttribute('aria-busy','false');
      status();
    }
  }
  return {$,task,asset,open,run,download,bindFile};
}

function activate() {
  const hash = location.hash.slice(1);
  const name = Object.hasOwn(loaders,hash) ? hash : 'pauza';
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === '#'+name) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  }
  for (const pane of document.querySelectorAll('section')) pane.hidden = pane.id !== name;
  if (name !== 'pauza') for (const player of document.querySelectorAll('audio')) player.pause();
  document.title = $(name).querySelector('h1').textContent + ' · AIM';
  status();
  if (!initialized.has(name)) {
    const tools = api($(name));
    initialized.set(name, tools.task(async () => (await loaders[name]()).init(tools)));
  }
  window.scrollTo(0,0);
}
window.addEventListener('hashchange', activate);
activate();
