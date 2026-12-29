import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {choose,fromPolish,known,languages,translate} from './teksty.mjs';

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
