// Moduł działa także na polskich stronach. Język bierze z atrybutu lang.
import {phrase} from './teksty.mjs';
const save=document.getElementById('offline');
const info=document.getElementById('offline-status');
const install=document.getElementById('install');
const scope=new URL('./',location.href).href;
let prompt,available=false;
const lang=()=>document.documentElement.lang;
const texts=new Map();
function show(el,make) { texts.set(el,make); el.textContent=phrase(lang(),make()); }
document.addEventListener('aim-jezyk',()=>{ for (const [el,make] of texts) show(el,make); });

window.addEventListener('beforeinstallprompt',event=>{
  event.preventDefault();
  prompt=event;
  install.hidden=!available;
});
window.addEventListener('appinstalled',()=>{ install.hidden=true; prompt=null; });
install.onclick=async()=>{
  if (!prompt) return;
  await prompt.prompt();
  prompt=null;
  install.hidden=true;
};

function request(worker,action) {
  return new Promise((resolve,reject)=>{
    const channel=new MessageChannel();
    let timeout;
    function resetDeadline() {
      clearTimeout(timeout);
      timeout=setTimeout(()=>finish(null,'Przekroczono czas pobierania. Spróbuj ponownie.'),75000);
    }
    resetDeadline();
    function finish(value,error) {
      clearTimeout(timeout);
      channel.port1.close();
      if (error) reject(Error(error)); else resolve(value);
    }
    channel.port1.onmessage=({data})=>{
      if (data.done) resetDeadline();
      if (data.done) show(info,()=>'Sprawdzam pliki '+data.done+' z '+data.total+'…');
      else finish(data.result,data.error);
    };
    worker.postMessage(action,[channel.port2]);
  });
}

function updateStatus(snapshot) {
  available=!!snapshot;
  save.dataset.ready=String(available);
  show(save,()=>available?'Sprawdź aktualizację':'Pobierz offline');
  install.hidden=!prompt || !available;
  show(info,()=>available?
    'Gotowe offline · '+(snapshot.bytes/1048576).toLocaleString(lang(),{minimumFractionDigits:1,maximumFractionDigits:1})+' MiB · '+snapshot.version.slice(0,8):
    'Zapisz aplikację na urządzeniu do pracy bez sieci.');
}

async function init() {
  if (!window.isSecureContext || !navigator.serviceWorker || !globalThis.caches) {
    show(info,()=>'Tryb offline wymaga HTTPS i obsługi pamięci witryn.');
    save.disabled=true;
    return;
  }
  try {
    const sw=await navigator.serviceWorker.getRegistration(scope);
    updateStatus(sw?.scope===scope && sw.active ? await request(sw.active,'status') : null);
  } catch {
    show(info,()=>'Nie można sprawdzić wersji offline. Zezwól na zapisywanie danych witryny.');
  } finally { save.disabled=false; }
}

save.onclick=async()=>{
  save.disabled=true;
  show(info,()=>'Sprawdzam wersję do pobrania…');
  try {
    await navigator.serviceWorker.register('./sw.js',{scope:'./',updateViaCache:'none'});
    const sw=await navigator.serviceWorker.ready;
    if (sw.scope!==scope) throw Error('Nieprawidłowy katalog aplikacji.');
    updateStatus(await request(sw.active,'download'));
  } catch (error) {
    const reason=error.name==='Error'?error.message:'Sprawdź połączenie i uprawnienia pamięci witryny.';
    const kept=available;
    show(info,()=>reason+(kept?' Poprzednia wersja pozostaje aktywna.':''));
  } finally { save.disabled=false; }
};
init();
