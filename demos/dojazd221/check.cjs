"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {join, resolve} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium, firefox} = require("../../site/node_modules/playwright");

if (!process.argv[2]) throw Error("Podaj ścieżkę do lokalnego dojazd221.html.");
const file = pathToFileURL(resolve(process.argv[2])).href;
const fixture = name => JSON.parse(fs.readFileSync(join(__dirname, name), "utf8"));
const {tests} = fixture("przypadki.json");
const {results} = fixture("binding.json");
const valid = {wyjscie:"17:40", dojazd:"35"};
const noon = "2027-01-15T11:00:00Z";
const evaluate = (page, values) => page.evaluate(inputs => evaluateBinding(inputs), values);

function assertCase(actual, test) {
  const {name, expect} = test;
  assert.equal(actual.today, test.today, name + " · data weryfikacji");
  assert.equal(actual.day, "2027-01-15", name + " · dzień sprawy");
  assert.equal(actual.historical, test.today > actual.day);
  for (const key of ["decision","reason","field","output"])
    assert.deepEqual(actual[key], expect[key], name + " · " + key);
  const proof = actual.evidence;
  for (const type of ["claims", "omitted", "replaced"]) {
    for (const [field, ids] of Object.entries(expect[type] || {})) {
      assert.deepEqual(proof[field][type].map(row => row.claim_id).sort(), ids, name + " · " + field + "." + type);
    }
  }
  if (actual.decision === "HIT") assert.equal(actual.message, results[expect.output[0]], name);
}

async function boundaries(page) {
  // Calculate the expected result from the documented hours, independently of the HTML.
  const cases = [];
  for (const duration of [0,1,35,600]) {
    for (const arrival of [0,1,539,540,541,1109,1110,1111,1139,1140,1141,1439,1440,1441,2039]) {
      const start = arrival - duration;
      if (start < 0 || start >= 1440) continue;
      const format = n => String(n).padStart(2, "0");
      const wyjscie = format(Math.floor(start / 60)) + ":" + format(start % 60);
      const code = arrival >= 1440 ? 5 : arrival < 540 ? 2 : arrival < 1110 ? 1 : 4;
      cases.push({inputs:{wyjscie, dojazd:String(duration)}, output:[code,1]});
    }
  }
  const outputs = await page.evaluate(rows => rows.map(row => evaluateBinding(row.inputs).output), cases);
  assert.deepEqual(outputs, cases.map(row => row.output), "Okno odbioru od 09:00 do 18:30, bez końca");
  for (const [field, values, reason] of [
    ["dojazd", ["",null], "MISSING_FIELD"],
    ["wyjscie", ["",null], "MISSING_FIELD"],
    ["dojazd", [0,35,true,["35"]], "INVALID_TYPE"],
    ["wyjscie", [0,false,["17:40"]], "INVALID_TYPE"],
    ["wyjscie", ["24:00","17:60","7:10","17:40:00","35"], "INVALID_TIME"],
    ["dojazd", ["+35","035","-5","3.5","00:35","35 min"," 35","35 ","３５"], "INVALID_INTEGER"],
    ["dojazd", ["601","9999999999999999999999"], "OUT_OF_RANGE"],
  ]) {
    for (const value of values) {
      const got = await evaluate(page, {...valid, [field]:value});
      assert.deepEqual([got.decision, got.reason, got.field, got.output],
        ["CLARIFY", reason, field, null], field + " = " + JSON.stringify(value));
    }
  }
  return cases.length;
}

async function check(browser) {
  const chrome = "C:/Program Files/Google/Chrome/Application/chrome.exe";
  const options = {};
  if (browser === chromium && !fs.existsSync(chromium.executablePath()) && fs.existsSync(chrome))
    options.executablePath = chrome;
  const instance = await browser.launch(options);
  try {
    // The browser is deliberately outside Poland. Expiration uses the binding's time zone.
    const page = await instance.newPage({viewport:{width:1150,height:900},timezoneId:"Pacific/Honolulu"});
    page.setDefaultTimeout(6000);
    await page.context().setOffline(true);
    const problems = [];
    page.on("pageerror", e => problems.push(e.message));
    page.on("request", r => {
      if (r.url() !== file && !/^(data:|blob:)/.test(r.url())) problems.push(r.url());
    });
    const setTime = iso => page.clock.setFixedTime(new Date(iso));
    await setTime(noon);
    await page.goto(file);
    await page.waitForFunction(() => typeof evaluateBinding === "function");
    const text = id => page.locator("#" + id).textContent();
    const form = page.locator("#form");
    assert.match(await form.textContent(), /Godzina wyjścia/);
    assert.match(await form.textContent(), /Czas dojazdu/);
    const departure = form.locator('[name="wyjscie"]');
    const duration = form.locator('[name="dojazd"]');
    const run = page.locator("#run");
    async function submit(start, minutes) {
      await departure.fill(start);
      await duration.fill(minutes);
      await run.click();
      return text("result");
    }
    assert.equal(tests.length, 12);
    for (const test of tests) {
      await setTime(test.today + "T11:00:00Z");
      const result = await evaluate(page, test.inputs);
      assertCase(result, test);
    }
    await setTime(noon);
    for(const invalid of [{...valid,dojzad:"77"},{...valid,punkt:"Lipowa 4"},[],null])
      await assert.rejects(evaluate(page,invalid),/user=true/);
    const sample = await evaluate(page, valid);
    assert.deepEqual(sample.evidence.zamkniecie.omitted.map(r => [r.claim_id,r.reason,r.conflicting]),
      [["R2","LOWER_RANK",true]]);
    assert.deepEqual(sample.evidence.termin.replaced.map(r => [r.claim_id,r.by]), [["T1",["T2"]]]);
    assert.equal(sample.evidence.dojazd.origin, "user");
    assert.equal(sample.fields.dojazd.unit, "min");
    assert.equal(sample.fields.wyjscie.value, 1060);
    const count = await boundaries(page);
    assert.ok((await submit("17:40","35")).includes(results[1]));
    assert.match(await text("status"), /HIT.*\[1,1\]/);
    const proof = await text("proof");
    for (const token of ["P1","R1","R3","R2","T2","T1","Rynek 8","18:30","19:30","19:00","20:00"])
      assert.ok(proof.includes(token), "Brak w dowodach · " + token);
    assert.match(proof,/R2.*niższa ranga/);
    assert.match(proof,/T1.*zastąpiony przez T2/);
    const receipt = page.locator("#proof details").filter({hasText:"T2,miasto,termin"});
    await receipt.locator("summary").click();
    assert.ok(await receipt.locator("pre").isVisible());
    assert.match(await receipt.locator("pre").innerText(),/18:30 Europe\/Warsaw,text,T1@/);
    await page.locator("footer details summary").click();
    assert.match(await page.locator("#sources").innerText(), /Manifest SHA-256 · [0-9a-f]{64}/);
    for (const width of [1150,770,390,320]) {
      await page.setViewportSize({width,height:900});
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        "Poziome przewijanie strony przy szerokości " + width);
    }
    for (const [start, minutes, code] of [
      ["17:54","35",1], ["17:55","35",4], ["08:24","35",2],
      ["08:25","35",1], ["18:29","0",1], ["23:25","35",5],
    ]) {
      assert.ok((await submit(start,minutes)).includes(results[code]), start + " + " + minutes);
    }
    for (const [start,minutes,reason,field] of [
      ["17:40","","MISSING_FIELD","dojazd"], ["","35","MISSING_FIELD","wyjscie"],
      ["17:40","601","OUT_OF_RANGE","dojazd"], ["17:40","00:35","INVALID_INTEGER","dojazd"],
      ["24:00","35","INVALID_TIME","wyjscie"],
    ]) {
      assert.ok((await submit("17:40","35")).includes(results[1]));
      const reply = await submit(start,minutes);
      assert.ok(!reply.includes(results[1]), "Po błędzie pozostała poprzednia odpowiedź");
      assert.equal(await text("status"), "CLARIFY · " + reason + " · " + field);
      assert.match(reply, /pole|zakresem|godzinę|liczbę/);
    }
    // 23:59:59 in Warsaw, followed by 00:00:00 in the same open tab.
    await setTime("2099-12-31T22:59:59Z");
    assert.equal((await evaluate(page, valid)).decision, "HIT");
    assert.ok((await submit("17:40","35")).includes(results[1]));
    await setTime("2099-12-31T23:00:00Z");
    const stale = await evaluate(page, valid);
    assert.deepEqual([stale.decision,stale.reason,stale.output], ["ASK","STALE_SOURCE",null]);
    assert.equal(stale.today, "2100-01-01");
    await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
    assert.ok(!(await text("result")).includes(results[1]), "Wynik przetrwał powrót do karty po północy");
    assert.equal(await page.locator("#proof details").count(), 0);
    await run.click();
    assert.equal(await text("status"), "ASK · STALE_SOURCE · punkt");
    assert.ok(!(await text("result")).includes(results[1]), "Wynik przetrwał wygaśnięcie źródeł");
    assert.match((await text("result")) + " " + (await text("status")), /ważno|wygas|przetermin|sprawd|STALE_SOURCE/i);
    assert.deepEqual(problems,[]);
    console.log(browser.name(), tests.length + " scenariuszy, " + count + " granic czasu, dowody, cztery szerokości, wygaśnięcie i tryb offline OK");
  } finally {
    await instance.close();
  }
}

(async () => {await check(chromium); await check(firefox)})()
  .catch(error => {console.error(error); process.exitCode = 1});
