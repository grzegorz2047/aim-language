// Real browser checks. Run against the same subpath as GitHub Pages.
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';

const local = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const executablePath = process.env.CHROME_PATH ||
  (!existsSync(chromium.executablePath()) && existsSync(local) ? local : undefined);
const browser = await chromium.launch({executablePath});
const {server,url} = await serve();
try {
  const page = await browser.newPage({viewport:{width:1366,height:900},reducedMotion:'reduce'});
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  page.on('request', req => {
    if (!req.url().startsWith(url) && !req.url().startsWith('blob:')) errors.push(req.url());
  });
  await page.goto(url);
  await page.locator('#runtime.ready').waitFor({timeout:60000});
  await page.context().setOffline(true);
  await page.evaluate(()=>document.fonts.ready);
  const pixels = () => page.locator('canvas').evaluate(canvas=>canvas.toDataURL());
  async function result(selector,pattern) {
    await page.locator(selector).filter({hasText:pattern}).waitFor();
  }
  async function fit(width) {
    await page.setViewportSize({width,height:820});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth), 'Viewport '+width);
    assert.ok(await page.locator('pre').evaluate(el=>el.scrollWidth <= el.clientWidth+1), 'Source width '+width);
  }
  let lastDownload = 0;
  async function download(selector) {
    // Keep rapid CI activations below the browser's multiple-download throttle.
    const link = page.locator(selector);
    await link.scrollIntoViewIfNeeded();
    await link.focus();
    await delay(Math.max(0, lastDownload + 300 - Date.now()));
    const name = await link.getAttribute('download');
    console.log('Offline download', name);
    const [download] = await Promise.all([page.waitForEvent('download'), link.press('Enter')]);
    lastDownload = Date.now();
    assert.equal(download.suggestedFilename(), name);
    const path = download.suggestedFilename();
    const actual = await readFile(await download.path());
    const wanted = await readFile(new URL('../dist/site/examples/'+path,import.meta.url));
    assert.deepEqual(actual,wanted);
  }
  assert.equal(await page.locator('#toggle').getAttribute('aria-label'),'Odtwórz animację');
  const first = await pixels();
  await page.locator('#landscape').click();
  await result('#place','114');
  assert.notEqual(await pixels(), first);
  const [png] = await Promise.all([page.waitForEvent('download'),page.locator('#capture').click()]);
  assert.equal((await readFile(await png.path())).subarray(1,4).toString(),'PNG');
  await page.locator('#tab-north_raster').focus();
  await page.keyboard.press('End');
  await result('#hello-answer',/^hello world$/);
  await page.locator('#say').click();
  await result('#run-count','2');
  await page.locator('#tab-north_raster').click();
  for (const key of ['north_raster','crate','notice','notes','hello']) {
    await page.locator('#tab-'+key).click();
    assert.equal(await page.locator('#tab-'+key).getAttribute('aria-selected'),'true');
    assert.equal(await page.locator('#filename').innerText(),key+'.aim');
    for (const width of [320,390,768,1366]) await fit(width);
    for (const selector of ['#source-download','#model-download']) await download(selector);
    if (['notice','notes'].includes(key)) await download('#weight-download');
    if (key==='crate') {
      await result('#crate-answer','8 pkt');
      await page.locator('#kg').press('End');
      await page.locator('#litres').press('End');
      await result('#crate-answer','20 pkt');
      assert.equal(await page.locator('#items li.taken').count(),4);
    }
    if (key==='notice') {
      await result('#notice-answer',/003124.*240 min\./);
      await page.locator('#job').fill('0012');
      assert.equal(await page.locator('#job').evaluate(x=>x.checkValidity()),false);
      await page.locator('#job').fill('000019');
      await page.locator('#minutes').fill('65535');
      await page.locator('#notice-form button').click();
      await result('#notice-answer',/000019.*65535 min\./);
    }
    if (key==='notes') {
      await page.locator('#sentence').fill('Zamów wodę do piątku.\nKto odbierze klucze?\nWybieramy polanę przy stawie.');
      await page.locator('#notes-form button').click();
      await result('#notes-answer',/Zadanie · termin[\s\S]*Pytanie[\s\S]*Decyzja/);
      const expected = [
        ['Spotkanie 9:15Ł',false], ['Sala Ł12:30',false], ['Dzień 9:15.',true],
        ['Sala 12:30_1',false], ['(1.09.2025)',true], ['_1.09',false],
        ['O ١:٣٠.',false], ['O ١:3٠.',true], ['Spotkanie 9:15s\u0301',false],
      ];
      await page.locator('#sentence').fill(expected.map(([text])=>text).join('\n'));
      await page.locator('#notes-form button').click();
      await result('#notes-answer',expected.at(-1)[0]);
      const lines=(await page.locator('#notes-answer').textContent()).split('\n');
      assert.deepEqual(lines.map(line=>line.includes(' · termin')),expected.map(([,timed])=>timed));
    }
  }
  const guide = page.getByRole('link',{name:'Jak uruchomić testy',exact:true});
  assert.equal(await guide.getAttribute('href'),'./kurs.html#czytaj/docs/aim-222.md');
  await fit(320);
  assert.ok(await page.locator('footer nav a').evaluateAll(links => links.every(link => {
    const rect = link.getBoundingClientRect();
    return rect.width > 0 && rect.left >= 0 && rect.right <= innerWidth;
  })), 'Footer links must fit on a narrow phone');
  assert.deepEqual(errors,[]);
  console.log('Offline Chromium: five models, keyboard, reduced motion, four widths, 13 downloads.');
} finally {
  await browser.close();
  server.close();
}
