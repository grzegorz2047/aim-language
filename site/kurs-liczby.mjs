import {translate} from './teksty.mjs';

// Układ wejścia dotyczy oryginalnego programu z lekcji. Po zmianie typów
// lub liczby pól w kodzie użytkownik może nadal podać własne bajty.
const u8 = label => ({label, width: 1, signed: false, scale: 1});
const u16 = label => ({label, width: 2, signed: false, scale: 1});
const i16 = (label, scale = 1) => ({label, width: 2, signed: true, scale});
const layouts = new Map([
  ['ramka', [u8('Reading 1'), u8('Reading 2')]],
  ['minimum-maksimum', [1, 2, 3, 4].map(n => u8('Reading ' + n))],
  ['rekord', [u8('All seats'), u8('Taken seats')]],
  ['liczby-ze-znakiem', [i16('Temperature (°C)')]],
  ['pakowanie', [u16('Number of items'), u8('Items per pack')]],
  ['prog-temperatury', [{...i16('Temperature (°C)', 10), range:[-600,600]}]],
  ['liczby-ujemne', [i16('Temperature (°C)', 10)]],
  ['akcje-odczyt', [u8('City number')]],
  ['nagrania', [u8('Sound level'), u8('Detection threshold')]],
  ['docinka', [u8('Strip (cm)'), u8('Piece A (cm)'), u8('Piece B (cm)')]]
]);

const fail = (lang, key, ...values) => Object.assign(new Error(translate(lang, key, ...values)), {translated: true});

function limits({width, signed, range}) {
  if(range) return range;
  const count = 2 ** (8 * width);
  return signed ? [-count / 2, count / 2 - 1] : [0, count - 1];
}

export function describe(id, lang = 'pl') {
  if (!layouts.has(id)) return null;
  return layouts.get(id).map(field => {
    const [min, max] = limits(field);
    return {label: translate(lang, field.label), min: min / field.scale, max: max / field.scale, step: 1 / field.scale};
  });
}

function layout(id, lang) {
  if (!layouts.has(id)) throw fail(lang, 'This lesson has no number form.');
  return layouts.get(id);
}

function format(raw, scale, lang) {
  return scale === 1 ? String(raw) : (raw / scale).toFixed(1).replace('.', lang === 'en' ? '.' : ',');
}

function parse(field, value, lang) {
  const {scale} = field, label = translate(lang, field.label);
  let text = typeof value === 'string' ? value.trim().replace(/^−/, '-') : '';
  // Akceptuj polskie grupy tysięcy, ale nie sklejaj dowolnych sąsiednich liczb.
  if (/^[+-]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d)?$/.test(text))
    text = text.replace(/[ \u00a0\u202f]/g, '');
  if (!text) throw fail(lang, '{0}: enter a number.', label);
  if (scale === 1 && !/^[+-]?\d+$/.test(text))
    throw fail(lang, '{0}: enter a whole number.', label);
  if (scale === 10 && !/^[+-]?(?:\d+(?:[.,]\d)?|[.,]\d)$/.test(text))
    throw fail(lang, '{0}: enter a number with at most one decimal place, for example -2.3.', label);
  // Przecinek przesuwamy w tekście, bez zaokrąglania ułamków do kroku pola.
  const n = /[.,]/.test(text) ? Number(text.replace(/[.,]/, '')) : Number(text) * scale;
  const [min, max] = limits(field);
  if (n < min || n > max)
    throw fail(lang, '{0}: enter a number from {1} to {2}.', label, format(min, scale, lang), format(max, scale, lang));
  return n;
}

export function encode(id, values, lang = 'pl') {
  const fields = layout(id, lang);
  if (!Array.isArray(values) || values.length !== fields.length)
    throw fail(lang, 'Wrong number of fields. Expected {0}.', fields.length);
  const bytes = [];
  fields.forEach((field, i) => {
    const raw = parse(field, values[i], lang);
    bytes.push(raw & 255);
    if (field.width === 2) bytes.push((raw >> 8) & 255);
  });
  return bytes;
}

export function decode(id, bytes, lang = 'pl') {
  const fields = layout(id, lang);
  const size = fields.reduce((n, field) => n + field.width, 0);
  if (!(Array.isArray(bytes) || bytes instanceof Uint8Array) || bytes.length !== size)
    throw fail(lang, 'Wrong number of bytes. Expected {0}.', size);
  for (const byte of bytes) {
    if (!Number.isInteger(byte) || byte < 0 || byte > 255)
      throw fail(lang, 'Every byte must be a whole number from 0 to 255.');
  }
  let offset = 0;
  return fields.map(field => {
    let raw = bytes[offset++];
    if (field.width === 2) raw += bytes[offset++] * 256;
    if (field.signed && raw >= 32768) raw -= 65536;
    if(field.range && (raw<field.range[0] || raw>field.range[1]))
      throw fail(lang, 'The data is outside the range of the field {0}.', translate(lang, field.label));
    return format(raw, field.scale, lang);
  });
}
