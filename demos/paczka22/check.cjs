"use strict";
const fs = require("node:fs");
const {resolve} = require("node:path");
const {pathToFileURL} = require("node:url");
const assert = require("node:assert/strict");
const {chromium, firefox} = require("../../site/node_modules/playwright");
const file = pathToFileURL(resolve(process.argv[2])).href;

// Oczekiwania obliczone niezależnie od danych HTML i kodu wywoływanego w Wasm.
function expected(i, variant) {
  const group = Math.floor(i / 5), change = variant === 1;
  const issue = variant === 3, missing = issue && (i % 5) % 2 === 0;
  const missingDeadline = i === 2 && issue;
  const point = group === 5 || change && group === 0 || missingDeadline ? 2 : 1;
  const key = point === 2 ? "L" : "R";
  const ids = [change && group === 0 || missingDeadline ? "P2" : "P1", change && group === 3 ? "O2" : key+"1"];
  if (!missing || missingDeadline) ids.push(change && [1,5].includes(group) ? "Z2" : key+"2");
  if (!issue) ids.push(change && [0,2,4].includes(group) ? "T2" : "T1");
  else if (!missing) ids.push("K1");
  const decision = missing ? "ASK" : issue ? "CONFLICT" : "HIT";
  const reason = missing ? "NO_CLAIM" : issue ? "DIFFERENT_VALUES" : "EXECUTED";
  const code = change ? [3,3,4,2,1,1][group] : [1,1,1,1,6,3][group];
  return {decision, reason, output: issue ? null : [code,point], ids:ids.sort()};
}

async function check(browser) {
  const options = {};
  const chrome = "C:/Program Files/Google/Chrome/Application/chrome.exe";
  if (browser === chromium && !fs.existsSync(chromium.executablePath()) && fs.existsSync(chrome))
    options.executablePath = chrome;
  const b = await browser.launch(options);
  try {
    const page = await b.newPage({viewport:{width:1080,height:910}});
    await page.context().setOffline(true);
    const problems=[];
    page.on("pageerror", e=>problems.push(e.message));
    page.on("request", r=>{if(r.url()!==file)problems.push(r.url())});
    await page.goto(file);
    const text = id=>page.locator("#"+id).innerText();
    assert.equal(await text("verdict"), "Tak, zdążysz");
    assert.match(await text("simulation"),/wymyślonych danych/);
    assert.match(await text("day"),/^2027-01-15/);
    const results=await page.evaluate(()=>{
      // Blokada danych ma zatrzymać wykonanie jeszcze przed odczytem pamięci Wasm.
      const saved = vm;
      try {
        return data.cases.map(c=>{
          vm = c.decision === "HIT" ? saved : null;
          const ids = Object.values(c.evidence).flat().map(x=>x.claim_id).sort();
          return {...decide(c,c.arrival),ids};
        });
      } finally { vm=saved; }
    });
    assert.equal(results.length,120);
    for(let i=0;i<30;i++)for(let variant=0;variant<4;variant++)
      assert.deepEqual(results[i*4+variant],expected(i,variant),"Próba "+(i+1)+"/"+variant);
    // Porównaj każdą minutę każdego poprawnego wariantu z definicją przedziału.
    const allMinutes=await page.evaluate(()=>{
      let checked=0;
      for(const c of data.cases.filter(c=>c.decision==="HIT")){
        const f=c.fields,start=f.otwarcie.value,close=f.zamkniecie.value,end=f.termin.value;
        for(let m=0;m<1440;m++){
          const result=decide(c,fmt(m));
          const code=end<=start?6:m<start?2:m<close&&m<end?1:close<=end?3:4;
          if(result.output[0]!==code||result.output[1]!==f.punkt.value)
            throw Error("Rozbieżność dla "+c.manifest+" o "+fmt(m));
          checked++;
        }
      }
      return checked;
    });
    assert.equal(allMinutes,90*1440);
    assert.deepEqual(await page.evaluate(()=>[null,"",false,0,["09:00"],"24:00","09:60","09:00:00"]
      .map(t=>decide(data.cases[0],t).reason)),
      ["MISSING_FIELD","MISSING_FIELD","INVALID_TYPE","INVALID_TYPE","INVALID_TYPE",
       "INVALID_TIME","INVALID_TIME","INVALID_TIME"]);
    await page.selectOption("#scenario","20");
    assert.equal(await text("caption"),"Termin w chwili otwarcia");
    await page.fill("#arrival","09:00");
    assert.equal(await text("verdict"),"Brak okna odbioru");
    await page.click("#restart");
    await page.click("#change");
    assert.equal(await text("point"),"Lipowa 4");
    assert.match(await page.locator("#proofs").textContent(),/T2,miasto,termin,paczka-a,Lipowa 4,/);
    for (const [t,verdict] of [["18:00","Nie zdążysz"],["17:59","Tak, zdążysz"],
      ["08:59","Jeszcze zamknięte"],["09:00","Tak, zdążysz"],["","Brakuje godziny"]]) {
      await page.fill("#arrival",t);
      assert.equal(await text("verdict"),verdict);
    }
    await page.click("#restart");
    await page.fill("#arrival","19:30");
    assert.equal(await text("caption"),"Po terminie");
    await page.click("#problem");
    assert.equal(await text("verdict"),"Sprawdź godziny");
    await page.selectOption("#scenario","2");
    await page.click("#problem");
    assert.equal(await text("verdict"),"Sprawdź termin");
    assert.equal(await text("point"),"Lipowa 4");
    assert.equal(await text("deadline"),"Brak potwierdzenia");
    await page.selectOption("#scenario","1");
    await page.click("#problem");
    assert.equal(await text("verdict"),"Potwierdź godziny");
    await page.locator("summary").first().click();
    assert.match(await text("proofs"),/K1/);
    await page.locator("summary").last().click();
    assert.equal(await page.locator("a[download]").count(),2);
    for(const width of [1150,770,390,320]) {
      await page.setViewportSize({width,height:900});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth),"Szerokość "+width);
    }
    assert.deepEqual(problems,[]);
    console.log(browser.name(), "30/30 zestawów, granice godzin, dowody, cztery szerokości i tryb offline OK");
  } finally { await b.close(); }
}
(async()=>{await check(chromium);await check(firefox)})().catch(err=>{console.error(err);process.exitCode=1});
