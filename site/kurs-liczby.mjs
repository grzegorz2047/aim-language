// Układ wejścia dotyczy oryginalnego programu z lekcji. Po zmianie typów
// lub liczby pól w kodzie użytkownik może nadal podać własne bajty.
const u8 = label => ({label, width: 1, signed: false, scale: 1});
const u16 = label => ({label, width: 2, signed: false, scale: 1});
const i16 = (label, scale = 1) => ({label, width: 2, signed: true, scale});
const layouts = new Map([
  ['ramka', [u8('Pomiar 1'), u8('Pomiar 2')]],
  ['minimum-maksimum', [1, 2, 3, 4].map(n => u8('Pomiar ' + n))],
  ['rekord', [u8('Wszystkie miejsca'), u8('Zajęte miejsca')]],
  ['liczby-ze-znakiem', [i16('Temperatura (°C)')]],
  ['pakowanie', [u16('Liczba sztuk'), u8('Sztuk w paczce')]],
  ['prog-temperatury', [{...i16('Temperatura (°C)', 10), range:[-600,600]}]],
  ['liczby-ujemne', [i16('Temperatura (°C)', 10)]],
  ['akcje-odczyt', [u8('Numer miasta')]],
  ['nagrania', [u8('Poziom dźwięku'), u8('Próg wykrycia')]],
  ['docinka', [u8('Listwa (cm)'), u8('Odcinek A (cm)'), u8('Odcinek B (cm)')]]
]);

function limits({width, signed, range}) {
  if(range) return range;
  const count = 2 ** (8 * width);
  return signed ? [-count / 2, count / 2 - 1] : [0, count - 1];
}

export function describe(id) {
  if (!layouts.has(id)) return null;
  return layouts.get(id).map(field => {
    const [min, max] = limits(field);
    return {label: field.label, min: min / field.scale, max: max / field.scale, step: 1 / field.scale};
  });
}

function layout(id) {
  if (!layouts.has(id)) throw new Error('Ta lekcja nie ma formularza liczbowego.');
  return layouts.get(id);
}

function format(raw, scale) {
  return scale === 1 ? String(raw) : (raw / scale).toFixed(1).replace('.', ',');
}

function parse(field, value) {
  const {label, scale} = field;
  let text = typeof value === 'string' ? value.trim().replace(/^−/, '-') : '';
  // Akceptuj polskie grupy tysięcy, ale nie sklejaj dowolnych sąsiednich liczb.
  if (/^[+-]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d)?$/.test(text))
    text = text.replace(/[ \u00a0\u202f]/g, '');
  if (!text) throw new Error(label + ' — wpisz liczbę.');
  if (scale === 1 && !/^[+-]?\d+$/.test(text))
    throw new Error(label + ' — wpisz liczbę całkowitą.');
  if (scale === 10 && !/^[+-]?(?:\d+(?:[.,]\d)?|[.,]\d)$/.test(text))
    throw new Error(label + ' — wpisz liczbę z najwyżej jedną cyfrą po przecinku, np. -2,3.');
  // Przecinek przesuwamy w tekście, bez zaokrąglania ułamków do kroku pola.
  const n = /[.,]/.test(text) ? Number(text.replace(/[.,]/, '')) : Number(text) * scale;
  const [min, max] = limits(field);
  if (n < min || n > max)
    throw new Error(label + ' — wpisz liczbę od ' + format(min, scale) + ' do ' + format(max, scale) + '.');
  return n;
}

export function encode(id, values) {
  const fields = layout(id);
  if (!Array.isArray(values) || values.length !== fields.length)
    throw new Error('Nieprawidłowa liczba pól. Oczekiwano ' + fields.length + '.');
  const bytes = [];
  fields.forEach((field, i) => {
    const raw = parse(field, values[i]);
    bytes.push(raw & 255);
    if (field.width === 2) bytes.push((raw >> 8) & 255);
  });
  return bytes;
}

export function decode(id, bytes) {
  const fields = layout(id);
  const size = fields.reduce((n, field) => n + field.width, 0);
  if (!(Array.isArray(bytes) || bytes instanceof Uint8Array) || bytes.length !== size)
    throw new Error('Nieprawidłowa liczba bajtów. Oczekiwano ' + size + '.');
  for (const byte of bytes) {
    if (!Number.isInteger(byte) || byte < 0 || byte > 255)
      throw new Error('Każdy bajt musi być liczbą całkowitą od 0 do 255.');
  }
  let offset = 0;
  return fields.map(field => {
    let raw = bytes[offset++];
    if (field.width === 2) raw += bytes[offset++] * 256;
    if (field.signed && raw >= 32768) raw -= 65536;
    if(field.range && (raw<field.range[0] || raw>field.range[1]))
      throw new Error('Dane poza zakresem pola '+field.label+'.');
    return format(raw, field.scale);
  });
}
