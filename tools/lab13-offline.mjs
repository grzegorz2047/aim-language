// Exercise a real offline installation in an isolated browser context.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {existsSync} from 'node:fs';
import {serveDuet} from './lab13-local.mjs';

const require=createRequire(new URL('../site/package.json',import.meta.url));
const {chromium}=require('playwright');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const fallback=!existsSync(chromium.executablePath()) && existsSync(chrome)?chrome:undefined;
const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||fallback});
const {server,base}=await serveDuet({port:0});
try {
  const context=await browser.newContext();
  const page=await context.newPage();
  const q=selector=>page.locator(selector);
  await page.goto(base+'lab13.html');
  await q('#offline').click();
  await page.waitForFunction(()=>document.getElementById('offline').disabled===false,null,{timeout:85000});
  assert.equal(await q('#offline').getAttribute('data-ready'),'true',await q('#offline-status').textContent());
  await context.setOffline(true);
  await page.reload();
  await q('#outcome[aria-busy=false]').waitFor();
  assert.match(await q('#message').textContent(),/24 min/);
  await q('#probe').click();
  await q('#outcome[aria-busy=false]').waitFor();
  assert.match(await q('#sensitivity').textContent(),/13 min/);
  console.log('Duet · installed from loopback · offline reload · plan and limit OK');
} finally {
  await browser.close();
  server.close();
  server.closeAllConnections();
}
