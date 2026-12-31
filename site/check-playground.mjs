import assert from 'node:assert/strict';
import {existsSync, readFileSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {chromium,firefox} from 'playwright';
import {serve} from './serve.mjs';

const gecko=process.argv.includes('--firefox'), live=process.argv.includes('--live');
const root=fileURLToPath(new URL('../', import.meta.url));
const venv=root+'.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python');
const python=process.env.AIM_PYTHON || (existsSync(venv)?venv:'python');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath()) && existsSync(chrome)?chrome:undefined;
const browser=gecko ? await firefox.launch() : await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const {server,url}=live?{url:'https://grzegorz2047.pl/aim-language/'}:await serve();
const page=await browser.newPage({locale:'pl-PL',viewport:{width:390,height:850}});
page.setDefaultTimeout(95000);
const errors=[];
const id=name=>page.locator('#'+name);
page.on('pageerror',err=>errors.push(err.message));
page.on('request',req=>{
  if (!req.url().startsWith('blob:') && (req.method()!=='GET'||!req.url().startsWith(url))) errors.push(req.url());
});
async function ready(expected='done') {
  await page.locator('#status[data-state=done],#status[data-state=error]').waitFor();
  assert.equal(await id('status').getAttribute('data-state'),expected,await id('status').textContent());
}
async function run(button='compile',expected='done') {
  await id(button).click();
  await ready(expected);
  return id('output').textContent();
}
async function save(button) {
  const [file]=await Promise.all([page.waitForEvent('download'),id(button).click()]);
  assert.equal(await file.failure(),null);
  return file.path();
}
async function fit() {
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'layout '+page.url());
}
try {
  await page.goto(url+'playground.html#greet.aim');
  await page.locator('#template:enabled').waitFor();
  await fit();
  const field=id('input'), mode=id('mode');
  // Hold the catalog until after Firefox would normally restore form fields.
  await mode.selectOption('bytes');
  let releaseCatalog;
  const hold=new Promise(resolve=>{releaseCatalog=resolve;});
  await page.route(url+'catalog.json',async route=>{
    await hold;
    await route.continue();
  },{times:1});
  try {
    await page.reload();
    assert.ok(await id('template').isDisabled());
    assert.equal(await mode.inputValue(),'text');
    await field.fill('65');
    assert.match(await id('hint').textContent(),/^2 B/);
  } finally {releaseCatalog();}
  await page.locator('#template:enabled').waitFor();
  assert.equal(await field.inputValue(),'65');
  assert.equal(await id('template').inputValue(),'');
  let prompt='';
  page.once('dialog',async dialog=>{prompt=dialog.message();await dialog.dismiss();});
  await id('template').selectOption('calc.aim');
  assert.match(prompt,/dane wejściowe/);
  assert.equal(await id('template').inputValue(),'');
  assert.equal(await field.inputValue(),'65');
  await page.reload();
  await page.locator('#template:enabled').waitFor();
  await id('offline').click();
  await page.locator('#offline[data-ready=true]').waitFor();
  await page.context().setOffline(true);
  await page.reload();
  await page.locator('#template:enabled').waitFor();
  // Trigger cancellation before the first worker response, then cold-start again.
  await page.evaluate(()=>{
    document.querySelector('#compile').click();
    document.querySelector('#stop').click();
  });
  await page.locator('#compile:enabled').waitFor();
  assert.match(await id('status').textContent(),/Przerwano/);
  assert.equal(await run(),'Cześć, Świecie!');
  assert.equal(await mode.inputValue(),'text');
  const padded='  Łucjo 🌍 \n\t ';
  await field.fill(padded);
  const encoded=Array.from(Buffer.from(padded)).join(' ');
  assert.match(await id('hint').textContent(),new RegExp('^'+Buffer.byteLength(padded)+' B'));
  await mode.selectOption('bytes');
  assert.equal(await field.inputValue(),encoded);
  assert.equal(await run('run'),'Cześć, '+padded+'!');
  await mode.selectOption('text');
  assert.equal(await field.inputValue(),padded);
  assert.equal(await run('run'),'Cześć, '+padded+'!');
  await mode.selectOption('bytes');
  for (const raw of ['255','197','13 10','13','-1','256','65.0','65 x']) {
    await field.fill(raw);
    await mode.selectOption('text');
    assert.equal(await mode.inputValue(),'bytes',raw);
    assert.equal(await field.inputValue(),raw);
    assert.equal(await id('status').getAttribute('data-state'),'error');
  }
  const withBOM='239, 187, 191, 32, 197, 129, 32';
  await field.fill(withBOM);
  await mode.selectOption('text');
  assert.equal(await field.inputValue(),'\ufeff Ł ');
  await mode.selectOption('bytes');
  assert.equal(await field.inputValue(),withBOM);
  await mode.selectOption('text');
  await field.fill('65');
  await mode.selectOption('bytes');
  assert.equal(await field.inputValue(),'54 53');
  await mode.selectOption('text');
  await id('input').fill('Łucjo 🌍');
  assert.equal(await run('run'),'Cześć, Łucjo 🌍!');
  const source='print "AIM → "\nfor b in input { print b }\nprint "!"';
  await id('code').fill(source);
  assert.ok(await id('models').isHidden());
  assert.equal(await run(),'AIM → Łucjo 🌍!');
  await fit();
  const onnx=await save('onnx'), safe=await save('safe'), text=await save('save');
  assert.equal(readFileSync(text,'utf8'),source);
  // Read the browser downloads with the desktop implementation, independently
  // check ONNX including type inference, compare all SafeTensors bytes and execute.
  execFileSync(python,['-X','utf8','-c',[
    'from pathlib import Path','import sys, onnx, numpy as np, onnxruntime as rt',
    'from aim_lang.core.compiler import compile_source','from aim_lang.core.sparse import output_pair',
    'graph, safe, src = map(Path, sys.argv[1:])',
    'onnx.checker.check_model(graph,full_check=True)',
    'ref,model=output_pair(compile_source(src.read_text("utf8"),optimize=True,layout="sparse"))',
    'assert ref == safe.read_bytes()',
    'assert model == graph.read_bytes()',
    'result=rt.InferenceSession(graph.read_bytes(),providers=["CPUExecutionProvider"]).run(None, {"input":np.frombuffer(b"Test",np.uint8)})',
    'assert result[0].tobytes().decode()=="AIM → Test!"',
  ].join('\n'),onnx,safe,text],{cwd:root,stdio:'inherit'});
  await id('code').fill('record Pair { x: u8 }\nframe p: Pair output 8 { print "OK" }');
  await id('mode').selectOption('bytes');
  await id('input').fill('3');
  assert.equal(await run(),'OK');
  await id('code').fill('frame para: [u8; 1] output 4 { if para[0] == 1 { print "OK" } }');
  assert.equal(await run(),'Brak wyniku');
  await id('input').fill('-1');
  await run('run','error');
  await id('dependencies').setInputFiles({name:'main.aim',mimeType:'text/plain',buffer:Buffer.from('')});
  assert.match(await id('status').textContent(),/zajęta/);
  await id('input').fill('');
  await id('code').fill('print remove_spaces(input)');
  await run('compile','error');
  assert.match(await id('status').textContent(),/1:7.*std:text/);
  assert.doesNotMatch(await id('status').textContent(),/Traceback|\.py"|CompileError:/);
  await id('code').fill('print "brak');
  await run('compile','error');
  assert.ok(await id('models').isHidden());
  await id('code').fill('import "lib.aim"\nfn main() { print twice(7) }');
  await id('dependencies').setInputFiles({name:'lib.aim',mimeType:'text/plain',buffer:Buffer.from('fn twice(x: u8) -> u16 { return x * 2 }')});
  assert.equal(await run(),'14');
  page.on('dialog',d=>d.accept());
  await id('template').selectOption('calc.aim');
  assert.equal(await mode.inputValue(),'bytes');
  assert.equal(await field.inputValue(),'7 3');
  await id('code').fill('for b in input { print b }');
  assert.equal(await mode.inputValue(),'bytes');
  assert.equal(await field.inputValue(),'7 3');
  await id('template').selectOption('');
  assert.equal(await mode.inputValue(),'text');
  assert.equal(await field.inputValue(),'');
  await field.fill(padded);
  assert.equal(await run(),padded);
  const load=source=>id('file').setInputFiles({name:'local.aim',mimeType:'text/plain',buffer:Buffer.from(source)});
  await load('import "std:text"\nprint remove_spaces(input)');
  await page.waitForFunction(()=>document.querySelector('#code').value.includes('remove_spaces(input)'));
  assert.doesNotMatch(await id('status').textContent(),/zależności|innych plików/);
  assert.equal(await mode.inputValue(),'text');
  await field.fill('A 1 2');
  assert.equal(await run(),'A12');
  await field.fill('\uFEFFA B\n');
  assert.equal(await run('run'),'\uFEFFAB\n');
  await load('import "std:text"\nimport "lib.aim"\nprint remove_spaces(input)');
  await page.waitForFunction(()=>document.querySelector('#code').value.includes('lib.aim'));
  assert.match(await id('status').textContent(),/innych plików/);
  await load('record Pair { x: u8 }\nframe p: Pair output 8 { print "OK" }');
  await page.waitForFunction(()=>document.querySelector('#mode').value==='fields');
  await field.fill('x = 255');
  await mode.selectOption('text');
  assert.equal(await mode.inputValue(),'fields');
  assert.equal(await run(),'OK');
  await mode.selectOption('bytes');
  assert.equal(await field.inputValue(),'255');
  await mode.selectOption('fields');
  assert.equal(await field.inputValue(),'x = 255');
  await field.fill('y = 1');
  assert.match(await id('hint').textContent(),/nie ma pola y.*x/);
  await load('# record Pair\nprint "record Item"\nfor b in input { print b }');
  await page.waitForFunction(()=>document.querySelector('#mode').value==='text');
  await field.fill('  Ola ');
  assert.equal(await run(),'record Item  Ola ');
  const ids=await page.locator('#template option').evaluateAll(nodes=>nodes.map(el=>el.value).filter(Boolean));
  assert.ok(ids.includes('hello.aim') && ids.includes('offers/porownaj.aim') && ids.length>=30);
  await id('template').selectOption('dostawa.aim');
  assert.equal(await field.inputValue(),'masa_g = 499');
  assert.equal(await run(),'9 zł');
  await field.fill('masa_g = 501');
  assert.equal(await run('run'),'15 zł');
  // Zmiana cennika opisana w README.
  await id('code').fill((await id('code').inputValue()).replace('<= 500','<= 2000').replace('9 zł','12 zł'));
  await field.fill('masa_g = 2000');
  assert.equal(await run(),'12 zł');
  await field.fill('masa_g = 2001');
  assert.equal(await run('run'),'15 zł');
  for (const name of ids) {
    await id('template').selectOption(name);
    if (['hello.aim','greet.aim','spaces.aim','count.aim','parity.aim'].includes(name))
      assert.equal(await mode.inputValue(),'text',name);
    if (['sort.aim','frames/ratio.aim','raster/load_chart.aim'].includes(name))
      assert.equal(await mode.inputValue(),'bytes',name);
    try {await run();} catch(e) {throw Error(name+' · '+e.message);}
  }
  await id('template').selectOption('raster/load_chart.aim');
  await run();
  assert.equal(await id('picture').getAttribute('width'),'192');
  await page.goto(url+'oferty.html');
  await fit();
  const summary=()=>id('summary').textContent();
  const initial=await summary();
  await id('compare').click();
  await ready();
  const fromForm=await summary();
  assert.equal(fromForm,initial);
  assert.match(fromForm,/1896.*2185.*289/);
  await id('reset').click();
  await id('sample').click();
  await id('ask').click();
  await ready();
  assert.equal(await summary(),fromForm);
  await id('correct').click();
  await id('ask').click();
  await ready();
  assert.match(await summary(),/1705.*7,95.*7,96/);
  await id('unknown').click();
  await ready();
  assert.match(await summary(),/oba warianty/);
  await page.locator('#proof summary').click();
  assert.match(await id('evidence').innerText(),/69 zł/);
  await id('router').fill('7,96');
  await id('compare').click();
  await ready();
  assert.match(await summary(),/obecna oferta/i);
  await fit();
  await id('reset').click();
  assert.equal(await id('dialog').textContent(),'');
  assert.equal(await id('evidence').textContent(),'');
  assert.deepEqual(errors,[]);
  console.log(gecko?'Firefox':'Chromium',url,ids.length,'templates offline, both desktop formats, imports and offers OK');
} finally { await browser.close(); server?.close(); }
