// Język strony głównej, katalogu i edytora. Kod HTML jest po angielsku, słowniki są w teksty.mjs.
import {detect,fromPolish,languageOptions,phrase,remember,remembered,translate} from './teksty.mjs';

export let lang=detect();
export const t=(key,...values)=>translate(lang,key,...values);
// Komunikat wspólnego modułu oraz polska nazwa, która może nie mieć tłumaczenia.
export const message=text=>fromPolish(lang,text);
export const word=text=>phrase(lang,text);
// Błąd strony pamięta swój klucz, więc po zmianie języka można go pokazać jeszcze raz.
export const fail=(key,...values)=>Object.assign(Error(t(key,...values)),{again:()=>t(key,...values)});
// Błędy przeglądarki, np. TypeError, nie są po polsku.
export const reason=error=>error.again ? error.again() : error.name==='Error' ? message(error.message) : error.message;

const live=Symbol('tekst');
// Napis zależny od języka. Po zmianie języka funkcja zostanie wywołana ponownie.
export function show(el,make,name='text') {
  const text=make();
  (el[live]??=new Map()).set(name,make);
  if (name==='text') el.textContent=text; else el.setAttribute(name,text);
  return el;
}

const clean=text=>text.replace(/\s+/g,' ').trim();
const fixed=[];
const walker=document.createTreeWalker(document.documentElement,NodeFilter.SHOW_ELEMENT|NodeFilter.SHOW_TEXT,{
  acceptNode:node=>node.nodeType===1&&node.matches('script,style,svg,noscript,[translate=no],.not-pl')?
    NodeFilter.FILTER_REJECT:NodeFilter.FILTER_ACCEPT});
for (let node=walker.nextNode(); node; node=walker.nextNode()) {
  if (node.nodeType===3) {
    const text=node.nodeValue, key=clean(text);
    if (node.parentElement.matches('textarea,code,kbd,output')) continue;
    if (/\p{L}/u.test(key)) fixed.push([key,value=>{node.nodeValue=text.match(/^\s*/)[0]+value+text.match(/\s*$/)[0];}]);
    continue;
  }
  for (const name of ['aria-label','title','placeholder','alt'])
    if (/\p{L}/u.test(node.getAttribute(name) || '')) fixed.push([node.getAttribute(name),value=>node.setAttribute(name,value)]);
  if (node.name==='description') fixed.push([node.content,value=>{node.content=value;}]);
}
export const pageTexts=fixed.map(([key])=>key);
const links=[...document.querySelectorAll('[data-href-pl]')].map(el=>[el,el.getAttribute('href')]);

const changes=[], loaders=[];
export const onLanguage=(change,load)=>{ changes.push(change); if (load) loaders.push(load); };

const select=document.getElementById('language');
languageOptions(select);
function apply() {
  document.documentElement.lang=select.value=lang;
  for (const [key,set] of fixed) set(t(key));
  for (const [el,href] of links) el.href=el.getAttribute('data-href-'+lang) || href;
}
apply();

let turn=0;
async function change(next,chosen=false) {
  const now=++turn;
  try { await Promise.all(loaders.map(load=>load(next))); }
  catch (error) { console.error(error); if (now===turn) select.value=lang; return; }
  if (now!==turn) return;
  if (chosen) remember(next);
  lang=next;
  apply();
  for (const el of document.querySelectorAll('*'))
    for (const [name,make] of el[live] || []) show(el,make,name);
  for (const run of changes) run();
  document.dispatchEvent(new Event('aim-jezyk'));
}
select.onchange=()=>change(select.value,true);
window.addEventListener('languagechange',()=>{ if (!remembered() && detect()!==lang) change(detect()); });
// Powrót do strony z pamięci przeglądarki nie uruchamia modułów ponownie.
window.addEventListener('pageshow',event=>{ if (event.persisted && detect()!==lang) change(detect()); });
