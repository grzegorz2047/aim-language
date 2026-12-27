import * as ort from './vendor/ort.wasm.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.logLevel = 'error';

function safeInt(number) {
  const value = Number(number);
  if (!Number.isSafeInteger(value)) throw Error('Wynik wykracza poza zakres dokładnych liczb całkowitych.');
  return value;
}

async function infer(bytes, inputs) {
  const start = performance.now();
  // Match native tests, including integer operations and control flow in sequential programs.
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders:['wasm'], graphOptimizationLevel:'disabled',
  });
  const feeds = {};
  let result;
  try {
    for (const {name, type, values, shape} of inputs) {
      const storage = type === 'int32' ? Int32Array : Uint8Array;
      feeds[name] = new ort.Tensor(type, storage.from(values), shape);
    }
    result = await session.run(feeds);
    const outputs = session.outputNames.map(name => {
      const tensor = result[name];
      return {name, type:tensor.type, shape:tensor.dims, values:Array.from(tensor.data, safeInt)};
    });
    return {outputs, ms:performance.now()-start};
  } finally {
    for (const tensor of [...Object.values(feeds), ...Object.values(result || {})]) tensor.dispose();
    await session.release();
  }
}

self.onmessage = async ({data}) => {
  try {
    self.postMessage(await infer(data.bytes, data.inputs));
  } catch (error) {
    self.postMessage({error:String(error?.message || error).slice(0, 320)});
  }
};
