// Preserve the distinction between an integer literal and e.g. 20.0 or 2e1.
// A JSON object with its own "decimal" member must never impersonate a number.
const responseDecimals = new WeakSet();

function coordinate(value) {
  const x = responseDecimals.has(value) ? value.decimal : value;
  return Number.isFinite(x) ? x : null;
}

function parseResponse(text) {
  function fail(message = 'Niepoprawny JSON odpowiedzi.') {
    throw new SyntaxError(message);
  }
  if (typeof text !== 'string' || text.length > 16384 || new TextEncoder().encode(text).length > 16384)
    fail('Oczekiwano odpowiedzi JSON do 16 KiB.');

  // Sticky matching never skips a malformed token. Only JSON whitespace is legal.
  const lex = /[ \t\r\n]*("(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|[{}[\],:]|$)/y;
  function next() {
    const m = lex.exec(text);
    if (!m) fail();
    return m[1];
  }
  let token = next();
  function take() {
    const current = token;
    token = next();
    return current;
  }
  function read(depth) {
    const raw = take();
    if (raw === '{' || raw === '[') {
      if (depth >= 32) fail('Odpowiedź JSON jest zbyt głęboko zagnieżdżona.');
      const object = raw === '{', end = object ? '}' : ']';
      const items = object ? new Map() : [];
      if (token !== end) {
        while (true) {
          if (object) {
            if (token[0] !== '"') fail();
            const key = JSON.parse(take());
            if (items.has(key)) fail('Powtórzony klucz w odpowiedzi JSON.');
            if (take() !== ':') fail();
            items.set(key, read(depth + 1));
          } else {
            items.push(read(depth + 1));
          }
          if (token === end) break;
          if (take() !== ',') fail();
        }
      }
      take();
      return object ? Object.fromEntries(items) : items;
    }
    if (!raw || ':,]}'.includes(raw)) fail();
    const value = JSON.parse(raw);
    if (typeof value !== 'number') return value;
    if (!Number.isFinite(value)) fail('Liczba poza zakresem JSON.');
    if (/[.eE]/.test(raw)) {
      const decimal = Object.freeze({decimal: value});
      responseDecimals.add(decimal);
      return decimal;
    }
    if (!Number.isSafeInteger(value)) fail('Za duża liczba całkowita w JSON.');
    return value;
  }
  const result = read(0);
  if (token !== '') fail();
  return result;
}
