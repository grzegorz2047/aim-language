const {chromium,firefox}=require('../../site/node_modules/playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const {execFileSync}=require('node:child_process');
const local=path.resolve(__dirname,'../../.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python');
const python=process.env.AIM_PYTHON||(fs.existsSync(local)?local:'python');
const spec=JSON.parse(execFileSync(python,['-B','-X','utf8',path.join(__dirname,'build.py'),'--traces'],{maxBuffer:8e6}));
assert.equal(spec.conversations.length,40);

async function test(browser){
  const b=await browser.launch(browser===chromium && !fs.existsSync(chromium.executablePath())?
    {executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'}:{});
  try{
    const p=await b.newPage({offline:true,viewport:{width:360,height:780}});
    const errors=[];
    p.on('pageerror',e=>errors.push(e.message));
    p.on('request',req=>{if(!req.url().startsWith('file:'))errors.push(req.url())});
    await p.goto(pathToFileURL(process.argv[2]).href);
    const result=await p.evaluate(({today,conversations})=>conversations.map(c=>{
      let state={};
      return c.turns.map(t=>{
        const out=dialogStep(state,t.say,today);
        state=out.state;
        const {decision,reason,missing_field,options,candidate,inherited,value,steps}=out;
        return {...state,decision,reason,missing_field,options,candidate,inherited,value,
          explicit:Object.keys(state.fields).filter(k=>!inherited.includes(k)).sort(),
          claims:steps.flatMap(s=>s.evidence.map(e=>e.claim_id)),
          evidence:steps.flatMap(s=>s.evidence.map(e=>[s.goal,e.source_id,e.source_sha256,e.claim_id,e.quote]))};
      });
    }),spec);
    for(const [i,c] of spec.conversations.entries()){
      for(const [n,t] of c.turns.entries())assert.deepEqual(result[i][n],t.cli,c.name+' #'+(n+1));
    }
    const input=p.locator('#question');
    const say=async t=>{await input.fill(t); await input.press('Enter')};
    await say('Gdzie oddać grę po zamknięciu?');
    await p.locator('#choices button').first().press('Enter');
    assert.match(await p.locator('#log').innerText(),/Wróć w godzinach/);
    await say('A książkę?');
    await p.getByRole('button',{name:'Książka',exact:true}).click();
    assert.match(await p.locator('.entry').last().innerText(),/wrzutni/);
    await p.locator('.entry summary').last().click();
    assert.match(await p.locator('.entry').last().innerText(),/R3/);
    assert.match(await p.locator('.entry').last().innerText(),/I3/);
    const stale=await p.evaluate(()=>dialogStep({},'Gdzie oddać grę po zamknięciu Rynek','2100-01-01'));
    assert.equal(stale.reason,'STALE_SOURCE');assert.equal(stale.value,null);
    await say('<img src=x onerror=alert(1)>');
    assert.equal(await p.locator('img').count(),0);
    for(const width of [320,390,800,1280]){
      await p.setViewportSize({width,height:760});
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    await p.locator('#reset').click();
    assert.equal(await p.locator('.entry').count(),0);
    assert.deepEqual(errors,[]);
    console.log(browser.name(),result.length+' rozmów, '+result.flat().length+' tur, dowody i obsługa offline OK');
  }finally{await b.close()}
}
(async()=>{for(const browser of [chromium,firefox])await test(browser)})().catch(err=>{console.error(err);process.exitCode=1});
