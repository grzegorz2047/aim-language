import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {choose,fromPolish,known,languages,phrase,translate} from './teksty.mjs';

const read=name=>readFileSync(new URL(name,import.meta.url),'utf8');

test('Każdy tekst dokumentacji ma tłumaczenie', () => {
  const keys=new Set();
  for(const name of ['./kurs.mjs','./kurs-liczby.mjs'])
    for(const m of read(name).matchAll(/\b(?:t|fail)\((?:lang, )?(?:[^'()]*\?)?'([^']+)'(?::'([^']+)')?/g)){keys.add(m[1]);if(m[2])keys.add(m[2])}
  const page=read('./kurs.html');
  for(const m of page.matchAll(/<\w+([^>]*) data-t="([^"]+)"[^>]*>([^<]*)/g))for(const name of m[2].split(' '))
    keys.add(name==='text'?m[3]:m[1].match(new RegExp(name+'="([^"]*)"'))[1]);
  for(const m of read('./kurs-liczby.mjs').matchAll(/\b[ui](?:8|16)\('([^']+)'(?! \+)/g))keys.add(m[1]);
  assert.ok(keys.size>90,String(keys.size));
  for(const lang of Object.keys(languages))for(const key of keys)assert.ok(known(lang,key),lang+' · '+key);
});

test('Strona wybiera pierwszy znany język, a domyślnie angielski', () => {
  assert.equal(choose(['pl-PL','en']),'pl');
  assert.equal(choose(['de-DE','pl','en']),'pl');
  assert.equal(choose(['en-GB','pl']),'en');
  assert.equal(choose(['ja']),'en');
  assert.equal(choose([]),'en');
  assert.equal(choose(undefined),'en');
});

test('Komunikaty wspólnych modułów', () => {
  assert.equal(fromPolish('en','Nie udało się załadować środowiska kompilatora.'),'Could not load the compiler.');
  assert.equal(fromPolish('en','Wiersz 2. Nieznana nazwa x.'),'Message in Polish: Wiersz 2. Nieznana nazwa x.');
  assert.equal(fromPolish('pl','Wiersz 2.'),'Wiersz 2.');
  assert.equal(translate('pl','Lesson {0} of {1}',2,43),'Lekcja 2 z 43');
});

test('Strona główna, katalog i edytor mają komplet tekstów', () => {
  const keys=new Set();
  for(const name of ['./app.mjs','./katalog.mjs','./playground.mjs','./wyniki.mjs']){
    const source=read(name).replace(/^\s*\/\/.*$/gm,'');
    // Klucze stoją w t(...), fail(...), status(...), invalidate(...), pick(...) i w tabelach nazw.
    for(const m of source.matchAll(/(?:\bt|fail|invalidate|pick)\(((?:[^()']|'(?:[^'\\]|\\.)*')*)/g))
      for(const text of m[1].matchAll(/'((?:[^'\\]|\\.)*)'/g))if(/^[A-Z][a-z].*[a-z.…]$/.test(text[1]))keys.add(text[1].replaceAll("\\'","'"));
  }
  assert.ok(keys.size>120,String(keys.size));
  for(const lang of Object.keys(languages))for(const key of keys)assert.ok(known(lang,key),lang+' · '+key);
});

test('Komunikaty wspólnych modułów mają angielską wersję', () => {
  let count=0;
  for(const name of ['./catalog-engine.mjs','./catalog-worker.mjs','./kompilacja.mjs','./compiler-worker.mjs','./record-fields.mjs','./offline.mjs','./sw.js'])
    for(const m of read(name).matchAll(/Error\('([^']+)'\)/g)){count++;assert.notEqual(phrase('en',m[1]),m[1],name+' · '+m[1])}
  assert.ok(count>20,String(count));
  assert.equal(phrase('en','Wiersz 2 · Czas (min) · podaj liczbę całkowitą od 0 do 65535.'),'Row 2 · Time (min) · enter a whole number from 0 to 65535.');
  assert.equal(phrase('en','Oferta 3, cena (gr)'),'Offer 3, price (gr)');
  assert.equal(phrase('en','mojePole'),'mojePole');
  assert.equal(phrase('pl','Czas (min)'),'Czas (min)');
});

test('Polska nazwa wskazuje jeden angielski tekst', () => {
  // Dwa nagłówki podzielone na części mają w polskim ten sam początek co menu.
  const source=read('./teksty.mjs'), seen=new Map(), allowed=['Przykłady','Edytor'];
  for(const [,key,text] of source.matchAll(/^\s*'((?:[^'\\]|\\.)+)':'((?:[^'\\]|\\.)*)',?$/gm)){
    if(!allowed.includes(text))assert.ok(!seen.has(text),text+' · '+seen.get(text)+' · '+key);
    seen.set(text,key);
  }
  assert.ok(seen.size>500);
});
