// Most między stroną a programem AIM: układa rekord i uruchamia moduł. Odpowiedź czyta brama.mjs.
function SILNIK(eksport, plan) {
  const indeks = plan.slowniki.map(v => new Map(v.map((x, i) => [x, i])));
  const pamiec = new Uint8Array(eksport.memory.buffer);
  function uruchom(pola) {
    const in_ = pamiec.subarray(0, plan.input); in_.fill(0);
    for (const [k, v] of Object.entries(pola)) {
      const f = plan.pola[k]; if (!f) throw Error('Nieznane pole ' + k);
      const b = f.element === 'u16le' ? [v & 255, v >> 8] : typeof v === 'number' ? [v] : v;
      if (b.length > f.size || [...b].some(x => !Number.isInteger(x) || x < 0 || x > 255)) throw Error('Złe pole ' + k);
      in_.set(b, f.offset);
    }
    const r = eksport.run() >>> 0; if (r >>> 16) throw Error('Program AIM zgłosił błąd ' + (r >>> 16));
    return pamiec.slice(plan.at, plan.at + (r & 65535));
  }
  function pola(r) {
    const p = { step: 0, stop: r.stop, evidence: r.slady, measures: r.miar, plain: r.golych, unit: r.rodzaj, amount: r.ile, many: r.wiele };
    ['a', 'b', 'c'].forEach((k, f) => { const v = Array(256).fill(0); for (const x of r.cechy[f]) { const i = indeks[f].get(x); if (i !== undefined) v[i] = 1; } p[k] = v; });
    const b = new TextEncoder().encode(r.produkt); p.size = Math.min(b.length, 255); p.product = b.length <= 40 ? [...b] : [];
    return p;
  }
  return { uruchom, pola, wybierz: r => uruchom(pola(r)), wynik: p => uruchom({ step: 1, ...p }) };
}
if (typeof module !== 'undefined') module.exports = SILNIK;
