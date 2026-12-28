import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

const load = name => readFileSync(new URL(name, import.meta.url), 'utf8');
const {parseResponse, coordinate} = Function(load('decode.js') + '\nreturn {parseResponse,coordinate};')();

test('Przykłady offline obu usług, znaki specjalne, nazwy własne obiektu', () => {
  for (const file of ['przyklad.json', 'api2/przyklad.json']) {
    const text = load(file);
    const data = parseResponse(text);
    for (const key of ['latitude','longitude']) if (Object.hasOwn(data,key)) data[key] = coordinate(data[key]);
    assert.deepEqual(data, JSON.parse(text));
  }
  const text = ' \t{"a":[true,null,false,"\\\\\\"\\t{}[,:]\\u00df"],"b":[],"__proto__":{"p":1},"constructor":{}}\n';
  assert.deepEqual(parseResponse(text), JSON.parse(text));
  assert.equal(parseResponse(text).p, undefined);
});

test('Powtórzenie po rozkodowaniu nazw, także w zagnieżdżonych obiektach', () => {
  for (const text of ['{"a":0,"a":1}', '{"hour":17,"\\u0068our":10}',
                      '[{"😀":1,"\\ud83d\\ude00":2}]', '{"a":{"__proto__":0,"__proto__":null}}'])
    assert.throws(() => parseResponse(text), /Powtórzony/);
  assert.deepEqual(parseResponse('[{"a":1},{"a":2}]'), [{a:1},{a:2}]);
});

test('Literał całkowity, liczba dziesiętna, wykładnik oraz próba imitacji liczby', () => {
  const xs = parseResponse('[20,20.0,2e1,2.0E+01,-0.5,52.23,{"decimal":20},"20",null,false]');
  assert.deepEqual(xs.map(Number.isInteger), [true,false,false,false,false,false,false,false,false,false]);
  assert.deepEqual(xs.map(coordinate), [20,20,20,20,-0.5,52.23,null,null,null,null]);
  assert.ok(Object.isFrozen(xs[1]));
  assert.equal(coordinate(Object.freeze({decimal:20})), null);
});

test('Błędna składnia i liczby poza zakresem', () => {
  for (const text of ['', ' ', '1 2', '{}[]','"\\z"', '"\\u1"', '"\n"', '[]\u00a0', 'NaN',
                      'Infinity', '-1e9999', '9007199254740993', '2.', '.5', '20e', '+1', '00', '-01',
                      '[1,]', '[,1]', '[[]', '{a:1}', '{"a" 0}', '{"a":1,}', '{"a":}', 'null/', null])
    assert.throws(() => parseResponse(text), SyntaxError, String(text));
});

test('Granice liczby poziomów i bajtów UTF-8', () => {
  const nested = n => '['.repeat(n) + '0' + ']'.repeat(n);
  assert.doesNotThrow(() => parseResponse(nested(32)));
  assert.throws(() => parseResponse(nested(33)), /głęboko/);
  assert.throws(() => parseResponse('{"a":'.repeat(33)+'0'+'}'.repeat(33)), /głęboko/);
  const limit = '"' + 'ó'.repeat(8191) + '"';
  assert.equal(parseResponse(limit).length, 8191);
  assert.throws(() => parseResponse(limit + ' '), /16 KiB/);
});
