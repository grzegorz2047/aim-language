// Sprawdzenie strony w prawdziwej przeglądarce, na małej sieci ze znaną odpowiedzią.
// node research/debugger/checks/page.js            (PYTHON wskazuje interpreter, domyślnie python3)
const {chromium} = require('playwright');
const {spawn} = require('child_process');
const assert = require('assert');
const path = require('path');
const root = path.resolve(__dirname, '..');

(async () => {
  const server = spawn(process.env.PYTHON || 'python3', [root, '--siec', 'mala', 'strona', '--port', '0', '--bez-przegladarki']);
  const url = await new Promise((ok, no) => { server.stdout.on('data', d => { const m = /http:\S+/.exec(d); if (m) ok(m[0]); }); server.stderr.on('data', d => no(new Error(d))); });
  const browser = await chromium.launch();
  try {
    for (const size of [{width: 1440, height: 1000}, {width: 390, height: 844}]) {
      const page = await browser.newPage({viewport: size});
      const errors = [], outside = [];
      page.on('pageerror', e => errors.push(String(e)));
      page.on('console', m => m.type() === 'error' && errors.push(m.text()));
      page.on('request', r => r.url().startsWith(url) || r.url().startsWith('data:') || outside.push(r.url()));
      const phone = size.width < 1001;
      const tab = async id => phone && page.click(`#tabs [data-tab=${id}]`);
      const text = id => page.innerText('#' + id);
      const wait = (id, part) => page.waitForFunction(([i, p]) => document.getElementById(i).innerText.includes(p), [id, part], {timeout: 20000});
      await page.goto(url);
      await page.waitForSelector('#map .cell.here');
      assert.equal(await page.innerText('#map .cell.here'), 'dom');

      // Ślad: L1.H0 na czele i potwierdzona, dalej słowo „dom”, a uwaga dzięki L0.H0.
      await tab('slad');
      await wait('trail', '✓ potwierdzone → lis');
      assert.match(await text('trail'), /suma się zgadza/);
      await page.click('#trail tr:has(button.piece:text-is("L1.H0")) button[aria-label^=Rozłóż]');
      await wait('trail', 'Z czego składa się wejście L1.H0');
      await page.click('#trail button:text("dlaczego tam?") >> nth=0');
      await page.waitForSelector('#why button.piece:text-is("L0.H0")');
      await page.click('#trail tr:has(td:text-is("słowo")) button[aria-label^=Rozłóż] >> nth=0');
      await wait('trail', 'ślad się kończy');
      assert.ok(!(await page.innerText('body')).includes('[object'));

      // Mapa przyczyn: wszczepione głowice na czele, własna para, pusta lista zdań i ciągi.
      await tab('przyczyny');
      await page.fill('#csets', 'L1.H0 + L2.H0');
      await page.click('#causeform button.main');
      await wait('causes', 'Zapisz JSON');
      const first = await page.$$eval('#causes .causes table button.piece', b => b.slice(0, 2).map(x => x.innerText).sort());
      assert.deepEqual(first, ['L0.H0', 'L1.H0']);
      const causes = await text('causes');
      for (const part of ['pomiar po wyłączeniu', 'Wynik dotyczy tylko tych tekstów', 'mały wkład, duży skutek', 'Własne zestawy', 'Pary']) assert.ok(causes.includes(part), part);
      const [file] = await Promise.all([page.waitForEvent('download'), page.click('#causes button:text("Zapisz JSON")')]);
      const saved = JSON.parse(require('fs').readFileSync(await file.path(), 'utf8'));
      assert.equal(saved.parts.length, 15);
      assert.equal(saved.pairs.length, 66);
      await page.fill('#cfixed', 'L0.H0');
      await page.fill('#cseq', '3');
      await page.click('#causeform button.main');
      await wait('causes', 'Tekstów: 3.');
      assert.ok((await text('causes')).includes('Stale wyłączone: L0.H0'));
      await page.click('#causes button:text("Pokaż wszystkie")');
      await wait('causes', 'stale wyłączona');
      // Druga mapa w trakcie pierwszej: komunikat, a postęp i przycisk zostają. Potem przerwanie.
      await page.fill('#cfixed', '');
      await page.fill('#cseq', '256');
      await page.click('#causeform button.main');
      await wait('causes', 'Przerwij');
      await page.click('#causeform button.main');
      await wait('message', 'Mapa już się liczy');
      await wait('causes', 'Przerwij');
      await page.click('#causes button:text("Przerwij")');
      await wait('causes', 'Przerwane.');
      assert.ok((await text('causes')).includes('z 256)'));
      await page.fill('#cfixed', 'L9.H9');
      await page.click('#causeform button.main');
      await wait('message', 'nie ma części L9.H9');

      // Porównanie A/B: takie same strony, zepsuta głowica, skok, próg, zamiana, inne wagi, inne zdanie, przerwanie.
      await tab('ab');
      await page.click('#abform button.main');
      await wait('abresult', 'A i B są identyczne');
      assert.ok((await text('abfacts')).includes('0 (dokładnie)'));
      assert.equal(await page.$$eval('#abresult .growth .cell:not(.exact)', c => c.length), 0);
      await page.fill('#bedits', 'L1.H0=off');
      await page.click('#abform button.main');
      await wait('abresult', 'W B część wzięta z A');
      const facts = await text('abfacts');
      for (const part of ['L1 uwaga, słowo 0', 'rachunek, nie przyczyna', 'na stałe od warstwy 1', 'po ostatnim słowie', 'dom', 'lis']) assert.ok(facts.includes(part), part);
      for (const list of await page.$$('#abresult .ablist')) assert.match(await list.innerText(), /L1\.H0\s+\+100,0%/);
      assert.ok((await text('abresult')).includes('dokładnie drugą stronę: tak'));
      assert.ok(facts.includes('odpowiedź po ostatnim słowie'), 'miejsce pomiaru');
      await page.focus('#ablimit');
      for (let i = 0; i < 3; i++) await page.keyboard.press('ArrowUp');
      assert.equal(await page.evaluate(() => document.activeElement.id + document.activeElement.value), 'ablimit13');
      await page.fill('#ablimit', '150');
      await page.press('#ablimit', 'Tab');
      assert.match(await page.innerText('#abfacts tr:nth-child(2)'), /nie ma|1[5-9]\d/);
      await page.click('#abresult button:text("Skocz w tabeli niżej")');
      assert.equal(await page.$$eval('#abresult .chosen', c => c.length), 1);
      const before = await text('abcell');
      assert.match(before, /różnica: .*odpowiedź A: .*odpowiedź B: /);
      await page.focus('#abresult .growth');
      await page.keyboard.press('ArrowUp');
      assert.notEqual(await text('abcell'), before);
      const [report] = await Promise.all([page.waitForEvent('download'), page.click('#abresult button:text("Zapisz JSON")')]);
      assert.equal(JSON.parse(require('fs').readFileSync(await report.path(), 'utf8')).format, 'porownanie ab 1');
      // Odrzucone zlecenie nie kasuje gotowego wyniku.
      await page.fill('#bedits', 'L9.H0=off');
      await page.click('#abform button.main');
      await page.waitForFunction(() => !document.querySelector('#message').hidden);
      assert.ok((await text('abresult')).includes('W B część wzięta z A'));
      await page.fill('#abparts', 'L1');
      await page.click('#abform button.main');
      await wait('message', 'działa z wagami INT8 albo INT4');
      await page.fill('#abparts', '');
      await page.fill('#bedits', 'L2.MLP[0]=off');
      await page.click('#abform button.main');
      await wait('abresult', 'Różnica jest tylko w innych miejscach');
      await page.fill('#bedits', 'L1.H0=off');
      await page.click('#abform button.main');
      await wait('abresult', 'W B część wzięta z A');
      await page.click('#abresult button:text("Pokaż w mapie B")');
      await page.waitForFunction(() => document.querySelector('#edits').innerText.includes('L1.H0=off') && document.querySelector('#place').innerText.includes('warstwa 1'));
      if (phone) assert.equal(await page.getAttribute('body', 'data-tab'), 'mapa');
      await page.click('#sentence button.main');   // Nowe uruchomienie zdejmuje zmianę, którą przyniósł skok.
      await page.waitForFunction(() => !document.querySelector('#edits').innerText);
      await tab('ab');
      await page.click('#abswap');
      assert.equal(await page.inputValue('#aedits'), 'L1.H0=off');
      await page.fill('#aedits', '');
      await page.selectOption('#bweights', 'int4');
      await page.fill('#atexts', 'sad lis dom las lis\nkot ryba pies las lis most pies');
      await page.selectOption('#abwhere', 'wszystkie');
      await page.click('#abform button.main');
      await wait('abresult', 'zdań: 2');
      const rounded = await text('abresult');
      for (const part of ['wagi zaokrąglone INT4', 'największa wartość bezwzględna w grupie / 7', 'cała uwaga warstwy albo blok MLP', 'L1.uwaga', 'dodatni w', 'Średnio po wszystkich zdaniach']) assert.ok(rounded.includes(part), part);
      assert.ok(!/undefined|NaN|\[object/.test(rounded));
      await page.selectOption('#absentence', '1');
      assert.ok((await page.innerText('#abresult .growth')).includes('ryba'));
      await page.fill('#btexts', 'kot');
      await page.selectOption('#bweights', '');
      await page.click('#abform button.main');
      await wait('message', 'tyle samo zdań');
      await page.fill('#atexts', 'sad lis dom las lis');
      await page.fill('#btexts', 'sad lis las las lis');
      await page.click('#abform button.main');
      await wait('abresult', 'start, słowo 2');
      await page.fill('#atexts', Array(200).fill('kot ryba pies las lis most pies').join('\n'));
      await page.fill('#btexts', '');
      await page.fill('#bedits', 'L0.H1=off');
      await page.click('#abform button.main');
      await page.click('#abresult button:text("Przerwij")');
      await wait('abresult', 'Przerwane.');
      await page.fill('#bedits', '');
      await page.selectOption('#abwhere', 'koniec');
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'strona wystaje poza ekran');

      // Część: wszystkie widoki i kod dokładny.
      await tab('czesc');
      await page.fill('#piece input', 'L1.H0');
      await page.press('#piece input', 'Enter');
      await wait('piece', 'Kod dokładny');
      const view = await text('piece');
      for (const part of ['Kopiuje słowo, na które patrzy: tak', 'L2.H0', 'L0.H0', 'fn wzor_z_wag']) assert.ok(view.includes(part), part);
      await page.click('#piece button:text("Czytelny szkic")');
      await wait('piece', 'Szkic, nie dokładny opis');

      // Zmiana i porównanie.
      await page.click('#piece button:text-is("Wyłącz")');
      await page.waitForSelector('#edits .chip');
      await tab('zmiana');
      await wait('compare', 'Ta zmiana zmieniła odpowiedź.');
      await page.fill('#addedit input', 'L7.H0=off');
      await page.press('#addedit input', 'Enter');
      await wait('message', 'nie ma części L7.H0');
      await page.click('#edits .chip button');
      await wait('compare', 'Nie ma żadnej zmiany');

      // Zatrzymanie, krok i dopisanie słowa.
      await page.fill('#addstop input', 'L1.H0[4:2]>0.9');
      await page.press('#addstop input', 'Enter');
      await page.click('#go');
      await wait('message', 'Stop na L1.H0[4:2]>0.9: warstwa 1, po uwadze');
      assert.match(await text('place'), /warstwa 1, po uwadze · słowo 4/);
      await page.click('[data-step="layer:1"]');
      assert.match(await text('place'), /warstwa 1, po MLP/);
      await page.click('[data-step="start"]');
      assert.match(await text('place'), /wejście · słowo 0/);
      await page.click('#append');
      await page.waitForFunction(() => document.querySelectorAll('#map thead th').length === 7);

      // Znaleziska: poprawny wpis otwiera część, zły jest odrzucony z powodem.
      await tab('znaleziska');
      const row = {kind: 'connection', a: 'L0.H0', b: 'L1.K0', strength: .4, certainty: .9, pass: 'any', note: 'WYMYŚLONE'};
      await page.setInputFiles('#findings input', {name: 'findings.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify([row, {...row, a: 'L9.H9'}]))});
      await wait('findings', '1 przyjętych, 1 odrzuconych');
      await page.click('#findings button.piece:text-is("L1.K0")');
      await tab('czesc');
      await wait('piece', 'WYMYŚLONE');
      assert.ok((await text('piece')).includes('Należy do'));

      const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(wide <= 0, `strona szersza od okna o ${wide} px`);
      assert.deepEqual(errors.filter(e => !/400/.test(e)), []);
      assert.deepEqual(outside, []);
      console.log(`${size.width} px: dobrze`);
      await page.close();
    }
  } finally {
    await browser.close();
    server.kill();
  }
})().catch(e => { console.error(e); process.exit(1); });
