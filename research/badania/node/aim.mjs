// Uruchamia programy AIM (.onnx) w Node, bez Pythona. Potrzebuje tylko: npm install onnxruntime-web
import { readFile } from "node:fs/promises";
import * as ort from "onnxruntime-web";

ort.env.wasm.numThreads = 1;
const KINDS = { u8: [1, 0, 255], i8: [1, -128, 127], u16le: [2, 0, 65535], i16le: [2, -32768, 32767], u24le: [3, 0, 16777215] };

// layout to "aim.layout" z modelu: nazwa pola -> { offset, size, element, shape }.
export function encode(layout, values, out = new Uint8Array(Math.max(...Object.values(layout).map(f => f.offset + f.size)))) {
  for (const name of Object.keys(values)) if (!Object.hasOwn(layout, name)) throw new Error(`Nieznane pole: ${name}`);
  for (const [name, field] of Object.entries(layout)) {
    if (field.shape.length || !KINDS[field.element]) throw new Error(`Ten przykład obsługuje tylko pojedyncze liczby: ${name}`);
    const [size, low, high] = KINDS[field.element], value = values[name];
    if (value === undefined) throw new Error(`Brak pola: ${name}`);
    if (!Number.isInteger(value) || value < low || value > high) throw new Error(`${name}: podaj liczbę całkowitą ${low}…${high}`);
    for (let i = 0; i < size; i++) out[field.offset + i] = Math.floor(value / 256 ** i) & 255;
  }
  return out;
}

export const load = async path => ort.InferenceSession.create(new Uint8Array(await readFile(path)));

// rows: Uint8Array z N rekordami po width bajtów.
export async function runRows(session, rows, width) {
  const r = await session.run({ input: new ort.Tensor("uint8", rows, [rows.length / width, width]) });
  return { bytes: r.output.data, step: r.output.dims[1], length: r.length.data, status: r.status.data };
}

export async function runRecord(session, layout, values) {
  const r = await runBytes(session, layout, values);
  if (r.status !== 0 || r.bytes.length === 0) throw new Error(`Model nie dał odpowiedzi (status ${r.status}, długość ${r.bytes.length})`);
  return new TextDecoder("utf-8", { fatal: true }).decode(r.bytes);
}

// Surowy wynik jednego rekordu. Użyj go, gdy program zwraca kody (emit), a nie tekst.
export async function runBytes(session, layout, values) {
  const row = encode(layout, values), r = await runRows(session, row, row.length);
  return { bytes: r.bytes.slice(0, Number(r.length[0])), status: Number(r.status[0]) };
}

// Program sekwencyjny: bajty na wejściu, bajty na wyjściu.
export async function runText(session, text) {
  const data = new TextEncoder().encode(text);
  const r = await session.run({ input: new ort.Tensor("uint8", data, [data.length]) });
  if (r.status && r.status.data[0] !== 0n) throw new Error(`Model odmówił, status ${r.status.data[0]}`);
  return new TextDecoder().decode(r.output.data);
}
