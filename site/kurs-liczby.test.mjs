import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {describe, encode, decode} from './kurs-liczby.mjs';

const lessons = ['podstawy', 'narzedzia', 'uczenie', 'projekty'].flatMap(group =>
  JSON.parse(readFileSync(new URL('./kurs-' + group + '.json', import.meta.url), 'utf8').replace(/^\uFEFF/, ''))
);
const defaults = new Map([
  ['ramka', ['200', '83']],
  ['minimum-maksimum', ['11', '7', '18', '14']],
  ['rekord', ['80', '63']],
  ['liczby-ze-znakiem', ['-5']],
  ['pakowanie', ['301', '25']],
  ['liczby-ujemne', ['-2,3']],
  ['prog-temperatury', ['1,5']],
  ['akcje-odczyt', ['2']],
  ['nagrania', ['65', '60']],
  ['docinka', ['200', '110', '65']]
]);

test('Formularze i rzeczywiste wejścia lekcji zgadzają się w obie strony', () => {
  for (const [id, values] of defaults) {
    const lesson = lessons.find(l => l.id === id);
    assert.ok(lesson && !lesson.lang, id);
    const fields = describe(id);
    assert.equal(fields.length, values.length, id);
    assert.equal(new Set(fields.map(f => f.label)).size, fields.length);
    for (const f of fields) {
      assert.ok(f.label.trim());
      assert.deepEqual(Object.keys(f).sort(), ['label', 'max', 'min', 'step']);
    }
    assert.deepEqual(decode(id, lesson.input), values, id);
    assert.deepEqual(encode(id, values), lesson.input, id);
    assert.deepEqual(decode(id, Uint8Array.from(lesson.input)), values);
  }
  for (const {id} of lessons) if (!defaults.has(id)) assert.equal(describe(id), null, id);
});

test('Granice pól oraz krok odpowiadają typom w rekordach', () => {
  for (const [id, values] of defaults) {
    describe(id).forEach(({min, max, step}, i) => {
      const bounds = id === 'prog-temperatury' ? [-60, 60, 0.1] :
        id === 'liczby-ujemne' ? [-3276.8, 3276.7, 0.1] :
        id === 'liczby-ze-znakiem' ? [-32768, 32767, 1] :
        id === 'pakowanie' && i === 0 ? [0, 65535, 1] : [0, 255, 1];
      assert.deepEqual([min, max, step], bounds, id);
      for (const edge of [min, max]) {
        const source = values.slice();
        source[i] = edge.toFixed(step === 0.1 ? 1 : 0);
        assert.deepEqual(decode(id, encode(id, source)), source.map(x => x.replace('.', ',')));
      }
      for (const bad of [min - 1, max + 1]) {
        const source = values.slice();
        source[i] = String(bad);
        assert.throws(() => encode(id, source), /od .+ do/);
      }
    });
  }
  const fields = describe('ramka');
  fields[0].min = -1;
  assert.equal(describe('ramka')[0].min, 0);
});

test('Ułamki w stopniach, polski minus i oba separatory', () => {
  const id = 'liczby-ujemne';
  for (const input of ['−2,3', '-2.3', ' -2,3 ']) assert.deepEqual(encode(id, [input]), [233, 255]);
  assert.deepEqual(encode(id, ['-,1']), [255, 255]);
  assert.deepEqual(encode(id, ['+2,5']), [25, 0]);
  assert.deepEqual(encode(id, ['-3276,8']), [0, 128]);
  assert.deepEqual(encode(id, ['3276.7']), [255, 127]);
  assert.deepEqual(decode(id, [0, 0]), ['0,0']);
  assert.deepEqual(decode(id, [246, 255]), ['-1,0']);
  assert.throws(() => encode(id, ['-3276,9']), /-3276,8/);
  assert.throws(() => encode(id, ['3276.8']), /3276,7/);
});

test('Grupowanie tysięcy w danych skopiowanych z polskiej dokumentacji', () => {
  for (const gap of [' ', '\u00a0', '\u202f']) {
    assert.deepEqual(encode('pakowanie', ['65'+gap+'535','1']), [255,255,1]);
    assert.deepEqual(encode('liczby-ze-znakiem', ['−32'+gap+'768']), [0,128]);
    assert.deepEqual(encode('liczby-ujemne', ['−3'+gap+'276,8']), [0,128]);
  }
  for (const bad of ['65 53','6 5 535','65  535','65\t535','1 2','0,1 000'])
    assert.throws(() => encode('pakowanie', [bad, '1']), /całkowitą/);
});

test('Wszystkie wartości i16le i u16le zachowują oba bajty', () => {
  for (let n = 0; n < 65536; n++) {
    const lo = n % 256, hi = Math.floor(n / 256);
    const signed = n < 32768 ? n : n - 65536;
    assert.equal(decode('liczby-ze-znakiem', [lo, hi])[0], String(signed));
    assert.equal(decode('pakowanie', [lo, hi, 17])[0], String(n));
    const point = decode('liczby-ujemne', [lo, hi]);
    assert.equal(Number(point[0].replace(',', '.')), signed / 10);
    const encoded = encode('liczby-ujemne', point);
    assert.equal(encoded[0], lo);
    assert.equal(encoded[1], hi);
  }
});

test('Błędy dziedziny z ćwiczeń rozstrzyga program AIM', () => {
  assert.deepEqual(encode('pakowanie', ['300', '0']), [44, 1, 0]);
  assert.deepEqual(encode('rekord', ['20', '22']), [20, 22]);
  assert.deepEqual(encode('akcje-odczyt', ['4']), [4]);
  assert.deepEqual(encode('akcje-odczyt', ['0']), [0]);
});

test('Nieprawidłowe identyfikatory, długości, bajty i zapis liczb są odrzucane', () => {
  for (const id of ['intro', 'constructor', '__proto__', null]) {
    assert.equal(describe(id), null);
    assert.throws(() => encode(id, []), /lekcja/);
    assert.throws(() => decode(id, []), /lekcja/);
  }
  for (const bad of [null, '1 2', [], [1], [1, 2, 3]]) {
    assert.throws(() => encode('ramka', bad), /liczba pól/);
    assert.throws(() => decode('ramka', bad), /liczba bajtów/);
  }
  for (const bad of [-1, 256, 1.5, '2', true, null, NaN, undefined]) {
    assert.throws(() => decode('ramka', [1, bad]), /od 0 do 255/);
  }
  assert.throws(() => decode('ramka', new Array(2)), /bajt/);
  for (const bad of [1, null, '', '  ', '1e2', 'Infinity', '0xff', '2,', '1 2', '1.23', '1,2.3', '3°C']) {
    assert.throws(() => encode('liczby-ujemne', [bad]), /wpisz/);
  }
  assert.throws(() => encode('liczby-ze-znakiem', ['-2,3']), /całkowitą/);
  assert.throws(() => encode('pakowanie', ['65536', '1']), /65535/);
});
