// Czytnik: zamienia zdanie na liczby dla programu AIM. Nie wybiera narzędzia i niczego nie uruchamia.
// Ten sam kod działa w nauce (Node) i na stronie, więc obie widzą identyczne dane.
const CZYTNIK = (() => {
  const LITERY = { ą: 'a', ć: 'c', ę: 'e', ł: 'l', ń: 'n', ó: 'o', ś: 's', ź: 'z', ż: 'z' };
  const LICZBY = {};
  const dodaj = (n, s) => s.split(' ').forEach(w => { LICZBY[w] = n; });
  ['zero zera', 'jeden jedna jedno jednego jednej', 'dwa dwie dwoch dwu', 'trzy trzech', 'cztery czterech', 'piec pieciu',
    'szesc szesciu', 'siedem siedmiu', 'osiem osmiu', 'dziewiec dziewieciu', 'dziesiec dziesieciu', 'jedenascie jedenastu',
    'dwanascie dwunastu', 'trzynascie trzynastu', 'czternascie czternastu', 'pietnascie pietnastu', 'szesnascie szesnastu',
    'siedemnascie siedemnastu', 'osiemnascie osiemnastu', 'dziewietnascie dziewietnastu'].forEach((s, n) => dodaj(n, s));
  ['dwadziescia dwudziestu', 'trzydziesci trzydziestu', 'czterdziesci czterdziestu', 'piecdziesiat piecdziesieciu',
    'szescdziesiat szescdziesieciu', 'siedemdziesiat siedemdziesieciu', 'osiemdziesiat osiemdziesieciu',
    'dziewiecdziesiat dziewiecdziesieciu'].forEach((s, n) => dodaj(20 + 10 * n, s));
  dodaj(100, 'sto stu'); dodaj(200, 'dwiescie dwustu'); dodaj(300, 'trzysta trzystu');
  const zbior = s => new Set(s.split(' '));
  const MINUTY = zbior('minut minuta minute minuty minucie minutek minutke minutki minutka min');
  const GODZINY = zbior('godzina godzine godziny godzin godzinke godzinka godzinki godz h');
  const DNI = zbior('dzien dni doba dobe doby dob');
  const TYGODNIE = zbior('tydzien tygodnie tygodni tygodnia');
  const KWADRANSE = zbior('kwadrans kwadranse kwadransow kwadransik');
  const CZYNNOSCI = zbior('dodaj dodac dopisz dopisac wpisz wpisac zapisz zapisac dorzuc dorzucic ustaw ustawic nastaw nastawic wlacz wlaczyc uruchom uruchomic odlicz odliczyc odmierz odmierzyc zmierz dolicz wrzuc wrzucic dolacz zanotuj umiesc zgas zapal zamknij pusc zrob wyjmij posprzataj ugotuj znajdz wlej zaplac odbierz idz wyrzuc podaj powiedz sprawdz policz oblicz pokaz startuj odpal kup kupic zadzwon wyslij napisz zagraj otworz przypomnij obudz zamow');
  const ZMIANY = /^(usun|skasuj|anuluj|wylacz|zatrzymaj|cofnij|zmien|przedluz|skroc|skresl|wykresl|wyczysc|odejmij|zdejmij|przesun|wstrzymaj|zapauzuj|przestaw|wywal|wykasuj|odwolaj|przerwij|stop|zresetuj|zamien|popraw|wyrzuc|oproznij)/;
  const PRZESZLE = /^(doda|dopisa|wpisa|zapisa|ustawi|nastawi|wlaczy|uruchomi|kupi|dorzuci|odliczy|wrzuci|zmierzy|odmierzy|dzwoni|minal|minel|uplynel)(l|o|e)?(em|am|es|as|a|o|i|y|ismy|ysmy|iscie|yscie)?$/;
  const CUDZE = /^(napisa|pisze|pisal|mowi|powiedzia|kaza|kaze|przepis|instrukcj|mail|cytat|cytuj|tytul|wiadomosc|tekst|esemes|sms|artykul|poleceni|komend|notatk|przeczyta|slysza|twierdzi|prosil|pyta|przetlumacz|tlumacz|zdani)/;
  const WARUNEK = zbior('jesli jezeli gdy gdyby jakby dopoki chyba kiedys ewentualnie moze');
  const GRZECZNE = zbior('moglbys moglabys mozesz mozna daloby zechcialbys zechcialabys zapomnij zaszkodzi');

  function norm(tekst) {               // długość wyniku jest równa długości tekstu
    return [...tekst].map(c => { const m = c.toLowerCase(); return c.length > 1 || m.length > 1 ? ' '.repeat(c.length) : LITERY[m] || m; }).join('');
  }
  function slowa(n) {
    return [...n.matchAll(/[0-9]+|[a-z]+/g)].map(m => ({ w: m[0], od: m.index, do: m.index + m[0].length }));
  }
  function liczba(s, i) {              // [wartość, ile słów]; „sto dwadzieścia pięć” → 125
    if (/^[0-9]+$/.test(s[i]?.w || '')) return [Math.min(Number(s[i].w), 65535), 1];
    let suma = 0, k = 0, rzad = 1000;
    while (s[i + k] && Object.hasOwn(LICZBY, s[i + k].w)) {
      const v = LICZBY[s[i + k].w], r = v >= 100 ? 100 : v >= 20 ? 10 : 1;
      if (r >= rzad || v < 20 && v > 9 && rzad === 10) break;
      suma += v; rzad = v < 20 ? 0 : r; k++;
    }
    return k ? [suma, k] : null;
  }
  // Miary czasu: rodzaj 1 = minuty, 2 = dni.
  function miary(s) {
    const out = []; let i = 0;
    while (i < s.length) {
      const w = s[i].w, next = s[i + 1]?.w;
      let m = null;
      if (w === 'pol' && GODZINY.has(next)) m = [1, 30, 2];
      else if (w === 'pol' && next === 'minuty') m = [9, 0, 2];
      else if (/^poltor(a|ej)$/.test(w) && GODZINY.has(next)) m = [1, 90, 2];
      else if (/^poltor(a|ej)$/.test(w)) m = [9, 0, 1];
      else if (/^jutr(o|zejsz.*)$/.test(w)) m = [2, 1, 1];
      else if (w === 'pojutrze') m = [2, 2, 1];
      else {
        const l = liczba(s, i);
        const n = l ? l[0] : 1, k = l ? l[1] : 0, u = s[i + k]?.w;
        const pol = l && s[i + k]?.w === 'i' && s[i + k + 1]?.w === 'pol' && GODZINY.has(s[i + k + 2]?.w);
        const ulamek = /^[0-9]+$/.test(w) && next === '5' && /^[.,]$/.test(s.norm.slice(s[i].do, s[i + 1].od)) && GODZINY.has(s[i + 2]?.w);
        const pytanie = DNI.has(u) && !l && s.slice(0, i).some(x => /^(co|to|jaki)$/.test(x.w));   // „co to za dzień”
        if (ulamek) m = [1, Number(w) * 60 + 30, 3];
        else if (pytanie) m = null;
        else if (pol) m = [1, n * 60 + 30, k + 3];
        else if (MINUTY.has(u) && (l || /^minut(e|a|ke|ka)$/.test(u))) m = [1, n, k + 1];
        else if (GODZINY.has(u) && (l || /^godzin(e|a|ke|ka)$/.test(u))) m = [1, n * 60, k + 1];
        else if (KWADRANSE.has(u)) m = [1, n * 15, k + 1];
        else if (DNI.has(u) && (l || s[i - 1]?.w === 'za')) m = [2, n, k + 1];
        else if (TYGODNIE.has(u) && (l || s[i - 1]?.w === 'za')) m = [2, n * 7, k + 1];
        else if (l) { out.push({ rodzaj: 0, ile: n, od: i, do: i + k }); i += k; continue; }
      }
      if (!m) { i++; continue; }
      const nowa = { rodzaj: m[0], ile: m[1], od: i, do: i + m[2] };
      const p = out[out.length - 1];
      const spojnik = p && s.slice(p.do, i).map(x => x.w).join(' ');
      // „godzina i 20 minut”, „2 tygodnie i 3 dni” to jedna miara, ale tylko od większej jednostki do mniejszej.
      if (p && p.rodzaj === nowa.rodzaj && p.rodzaj < 3 && (spojnik === '' || spojnik === 'i')
          && p.ile % (p.rodzaj === 1 ? 60 : 7) === 0 && nowa.ile < (p.rodzaj === 1 ? 60 : 7)) { p.ile += nowa.ile; p.do = nowa.do; }
      else out.push(nowa);
      i += m[2];
    }
    return out;
  }
  // Brzegi prośby o produkt. Usuwane są tylko z początku i z końca, środek nazwy zostaje bez zmian.
  const BRZEG = zbior('dodaj dodac dodasz dopisz dopisac dopiszesz wpisz wpisac zapisz zapisac dorzuc dorzucic wrzuc wrzucic umiesc kup kupic kupcie prosze poprosze prosilbym prosilabym czy moglbys moglabys mozesz mozna daloby sie nie zapomnij zapomnijcie mi nam jeszcze tez takze to do na liste listy liscie lista zakupow zakupy zakupowej zakupowa zakupach hej czesc ej sluchaj ok okej dobra no chce chcialbym chcialabym chcialem chcialam zeby zebys abys by trzeba musze musimy potrzebuje potrzebujemy potrzebny potrzebna potrzebne brakuje brak skonczyl skonczyla skonczylo skonczyly dzieki dziekuje bardzo teraz szybko tam moja mojej moja nasza naszej naszych swoja koniecznie przyda przydaloby przydalaby przydalby produkt pozycje pozycji a i o niech bedzie jest blagam pls plis plz jakbys jeden wezmy w sklepie dzisiaj dzis jutro kupienia kupno doloz dolozyc');
  const DO_LISTY = 'dodaj dodac dodasz dopisz dopisac dopiszesz wpisz wpisac zapisz zapisac dorzuc dorzucic wrzuc wrzucic dolacz umiesc zanotuj wciagnij uzupelnij kup kupic doloz dolozyc'.split(' ');
  const LISTA_INNA = /^(gosci|obecnosci|odtwarzania|zadan|plac|zyczen|kontaktow|uczestnikow|lektur|ksiazek|filmow|prezentow|marzen|adresow|przebojow|znajomych|piosenek|spraw)$/;
  const OGOLNE = zbior('cos cokolwiek rzecz rzeczy pozycje pozycja produkt nowa nowy nowe jedna jeden jakis jakas');
  function podobne(x, y) {             // jedna literówka: zamiana, brak albo dodatkowa litera
    if (x === y) return true;
    if (x.length < 4 || Math.abs(x.length - y.length) > 1) return false;
    let i = 0; while (x[i] === y[i] && i < x.length) i++;
    if (x[i] === y[i + 1] && x[i + 1] === y[i] && x.slice(i + 2) === y.slice(i + 2)) return true;   // „dodja”
    return x.slice(i + 1) === y.slice(i + 1) || x.slice(i) === y.slice(i + 1) || x.slice(i + 1) === y.slice(i);
  }
  const ZAIMEK = zbior('go ja je jego');
  const czynnosc = w => DO_LISTY.some(v => podobne(w, v));
  function listy(s) {                  // miejsca zwrotów „do listy”, „na listę zakupów”
    const out = [];
    for (let i = 0; i < s.length; i++) {
      let j = i;
      if (/^(do|na|w)$/.test(s[j].w)) j++; else if (!/^list(e|a)$/.test(s[j].w)) continue;
      if (/^(mojej|moja|naszej|nasza|swojej|swoja)$/.test(s[j]?.w || '')) j++;
      const x = s[j]?.w || '';
      if (!/^(list(a|e|y|cie|ie)?|lst(y|e)|lisyt?|zakup(ow|y|ach))$/.test(x)) continue;
      j++; if (/^zakup[a-z]*$/.test(s[j]?.w || '')) j++;
      out.push([i, j]); i = j - 1;
    }
    return out;
  }
  // Nazwa stoi po czasowniku, przed zwrotem „do listy” albo po nim. Oba brzegi czyścimy ze słów grzecznościowych.
  function produkt(tekst, s) {
    const zwroty = listy(s), k = s.findLastIndex(x => czynnosc(x.w));
    const wytnij = (a, b) => {
      const pusty = x => BRZEG.has(x.w) && x.w !== 'jeden' || czynnosc(x.w);
      while (a < b && pusty(s[a])) a++;
      while (b > a && pusty(s[b - 1])) b--;
      if (a >= b || s.slice(a, b).every(x => OGOLNE.has(x.w))) return '';
      let od = s[a].od, koniec = s[b - 1].do;
      while (od > 0 && /[\p{L}\p{M}\p{N}]/u.test(tekst[od - 1])) od--;              // „Öko”, „café” w całości
      while (koniec < tekst.length && /[\p{L}\p{M}\p{N}%+]/u.test(tekst[koniec])) koniec++;
      if (tekst[koniec] === ')' && tekst.slice(od, koniec).includes('(')) koniec++;
      return tekst.slice(od, koniec).replace(/\s+/g, ' ').trim();
    };
    const zaimek = k >= 0 && ZAIMEK.has(s[k + 1]?.w);
    if (zaimek) return wytnij(0, k);           // „brakuje czosnku, dodaj go do listy”
    const po = zwroty.find(z => z[0] > k);
    if (po) return wytnij(k + 1, po[0]) || wytnij(po[1], s.length) || wytnij(0, Math.max(k, 0));
    if (k >= 0) return wytnij(k + 1, s.length) || (zwroty.length ? wytnij(zwroty.at(-1)[1], k) : wytnij(0, k));
    return wytnij(0, s.length);
  }
  // 0 = brak przeszkód. Każdy inny numer zatrzymuje wybór narzędzia.
  function przeszkoda(tekst, n, s, m) {
    const w = s.map(x => x.w), ma = f => w.some(f);
    if ([...tekst].length > 120) return 9;
    // Znaki niewidoczne i litery podobne do łacińskich potrafią ukryć słowo „nie”.
    if (/[\p{Cc}\p{Cf}]/u.test(tekst.replace(/[\p{Extended_Pictographic}\uFE0F]\u200D/gu, '')) || /[\p{Script=Cyrillic}\p{Script=Greek}]/u.test(tekst)) return 3;
    for (let i = 0; i < w.length; i++) if (w[i] === 'nie' && !GRZECZNE.has(w[i + 1]) && !/^(wiesz|pamietasz|[a-z]{3,}l(a)?bys)$/.test(w[i + 1] || '')) return 1;
    if (ma(x => /^(niewazne|rezygnuj|zaden|zadn|przestan|jednak$|zartuj|zartow)/.test(x))) return 1;
    const poCzasie = i => m.some(x => x.rodzaj === 1 && x.do <= i) && /^(zeby|musze|mam|bo)$/.test(w[i - 1] || '');
    if (w.some((x, i) => !poCzasie(i) && (ZMIANY.test(x) || x.length > 5 && ['wykresl', 'zatrzymaj', 'wstrzymaj', 'anuluj', 'przedluz'].some(v => podobne(x, v))))) return 6;
    if (/["„”«»“]|(^|\s)'|[<>{}\[\]\n]/.test(tekst) || ma(x => CUDZE.test(x))) return 3;
    const dwukropek = n.search(/[^0-9]:|:[^0-9]/);
    if (dwukropek >= 0 && !s.some(x => x.od < dwukropek && (CZYNNOSCI.has(x.w) || /^(list|zakup|minutnik)/.test(x.w)))) return 3;
    if (ma(x => PRZESZLE.test(x) || /^(temu|wczoraj|przedwczoraj|juz)$/.test(x))) return 5;
    if (/^(skad|dlaczego|czemu)$/.test(w[0] || '')) return 8;
    if (ma(x => WARUNEK.has(x)) || ma(x => CZYNNOSCI.has(x)) && (/^(jak|po)$/.test(w[0]) && n.includes(',') || ma(x => /^(kiedy|skoro|powrocie)$/.test(x)))) return 4;
    if (ma(x => /^(sekund|sek$|rok$|roku$|lat$|lata$|miesiac|miesiec|kwartal)/.test(x)) || m.some(x => x.rodzaj === 9) || /[0-9]\s*[:.,\/]\s*[0-9]/.test(n.replace(/[0-9]+[.,]5(?=\s*(godz|h))/g, '1')) && m.some(x => x.rodzaj)
        || /[0-9]\s*[-–]\s*[0-9]/.test(n) || /(^|\s)[-–−]\s*[0-9]/.test(n) || m.some(x => x.rodzaj && s[x.od - 1]?.w === 'co')) return 7;
    const l = listy(s), zakupic = w.findIndex((x, i) => x === 'kupic' && /^(trzeba|musze|musimy|chce|mam)$/.test(w[i - 1] || ''));
    const ostatni = s.findLastIndex(x => czynnosc(x.w));
    if (zakupic >= 0 && ostatni > zakupic && !ZAIMEK.has(w[ostatni + 1]) && s.slice(ostatni + 1).some((x, i) => !BRZEG.has(x.w))) return 2;
    // Druga prośba po pełnej pierwszej: „… na 10 minut i zgaś światło”.
    const granica = Math.min(...m.filter(x => x.rodzaj).map(x => x.do), ...l.map(x => x[1]), 999);
    if (w.some((x, i) => i >= granica && /^(i|oraz|potem|nastepnie)$/.test(x) && !/^(dzien|date|data)$/.test(w[i + 1] || '') && !m.some(y => i >= y.od && i < y.do))) return 2;
    if (l.some(z => LISTA_INNA.test(w[z[1]] || ''))
        || l.length && s.slice(l[0][1]).some(x => !BRZEG.has(x.w) && !/^#/.test(x.w)) && ostatni >= 0 && ostatni < l[0][0]
           && s.slice(ostatni + 1, l[0][0]).some(x => !BRZEG.has(x.w) && !OGOLNE.has(x.w)) && !/^\s*[,.!?]/.test(n.slice(s[l[0][1] - 1].do))) return 10;
    if (w.filter((x, i) => CZYNNOSCI.has(x) && i !== zakupic).length > 1 || m.filter(x => x.rodzaj).length > 1
        || ma(x => /^(minutnik|stoper|timer)/.test(x)) && ma(x => /^(list|zakup)/.test(x))) return 2;
    return 0;
  }
  // Słowo, bez którego danego narzędzia nie wolno zaproponować, nawet gdy sieci są zgodne.
  const DZIEN = /^(dzien|dnia|dniem|dat[a-z]{1,3}|ktor(y|ego|a)|poniedzial[a-z]*|wtor[a-z]*|srod(a|e|y)|czwart(ek|ku)|piat(ek|ku)|sobot[a-z]|niedziel[a-z]|kalendarz[a-z]*|wypad[a-z]+)$/;
  const CZAS = /^(minutnik[a-z]*|timer[a-z]*|stoper[a-z]*|budzik[a-z]*|alarm[a-z]*|odlicz[a-z]*|odmierz[a-z]*|zmierz|mierz|zadzwon|zadzwoni|przypomnij|obudz|daj|pilnuj|sygnal|pipnij|zapiszcz)$/;
  const ZAKUP = /^(brak|brakuje|skonczyl[a-z]*|konczy|potrzeb[a-z]*|potrzebuje|trzeba|kupic|kup|przyda[a-z]*)$/;
  function slady(s, m) {
    const wolne = s.filter((_, i) => !m.some(x => x.rodzaj && i >= x.od && i < x.do)).map(x => x.w);
    const jest = (re, wzory) => wolne.some(w => re.test(w) || wzory.some(v => w.length > 5 && podobne(w, v))) ? 1 : 0;
    return [jest(CZAS, ['minutnik', 'odliczanie']), jest(ZAKUP, []) || wolne.some(czynnosc) || listy(s).length ? 1 : 0, jest(DZIEN, [])];
  }
  function cechy(s, m) {
    const w = []; let i = 0;
    while (i < s.length) {
      const x = m.find(y => y.od === i);
      if (x) { w.push('#' + x.rodzaj); i = x.do; } else w.push(s[i++].w);
    }
    const a = new Set(), b = new Set(), c = new Set(), pelne = ['^', ...w, '$'];
    pelne.forEach((x, k) => { if (k && k < pelne.length - 1) a.add(x); if (k) a.add(pelne[k - 1] + ' ' + x); });
    for (const x of w) {
      if (x[0] === '#') { b.add(x); c.add(x); continue; }
      const p = '_' + x + '_';
      for (let k = 0; k + 4 <= p.length; k++) b.add(p.slice(k, k + 4));
      if (p.length < 4) b.add(p);
      c.add(x.slice(0, 4)); for (let k = 0; k + 3 <= p.length; k++) c.add('.' + p.slice(k, k + 3));
    }
    c.add('^' + (w[0] || '').slice(0, 4)); if (/\?\s*$/.test(s.tekst || '')) c.add('?');
    return [[...a], [...b], [...c]];
  }
  function czytaj(surowy) {
    const tekst = String(surowy).normalize('NFC').trim(), n = norm(tekst), s = slowa(n);
    s.tekst = tekst; s.norm = n;
    const m = miary(s), czas = m.filter(x => x.rodzaj === 1 || x.rodzaj === 2);
    const gole = m.filter(x => x.rodzaj === 0);
    const jedna = czas.length === 1 ? czas[0] : czas.length === 0 && gole.length === 1 ? gole[0] : null;
    const p = produkt(tekst, s), np = norm(p);
    // Miara czasu w tej samej części zdania co nazwa oznacza inną prośbę, np. „za 10 minut dopisz mleko”.
    const od = p ? tekst.indexOf(p.split(' ')[0]) : 0, przed = n.slice(0, od).search(/[,.!?;][^,.!?;]*$/);
    const zCzasem = czas.some(x => s[x.od].od > przed);
    return {
      stop: przeszkoda(tekst, n, s, m), cechy: cechy(s, m), slady: slady(s, m),
      miar: Math.min(czas.length, 255), golych: Math.min(gole.length, 255),
      rodzaj: jedna ? jedna.rodzaj : 0, ile: jedna ? Math.min(jedna.ile, 65535) : 0,
      produkt: p, wiele: /[,;+&]|(^|\s)(i|oraz|albo|lub|plus|ani|a takze)(\s|$)/.test(np) || zCzasem ? 1 : 0,
    };
  }
  function odpowiedz(surowy, tool) {
    const r = czytaj(surowy), w = slowa(norm(String(surowy))).map(x => x.w), ma = re => w.some(x => re.test(x));
    if (!r.stop && ma(/^(nic|niczego|zostaw|odpusc|pomylka|rozmysl[a-z]*|niewazne|wcale)$/)) r.stop = 1;
    const obce = tool === 2 ? /^(minutnik|timer|stoper|ustaw|nastaw|wlacz|odlicz|zgas|zadzwon)/ : /^(doda|dopi|wpi|zapi|dorzu|wrzu|kup|list|zakup|zgas)/;
    if (!r.stop && (ma(obce) || tool === 1 && ma(/^(dzien|data|date)$/) || tool === 3 && ma(/^(minutnik|timer|ustaw|nastaw)/))) r.stop = 2;
    return r;
  }
  return { czytaj, odpowiedz, norm };
})();
if (typeof module !== 'undefined') module.exports = CZYTNIK;
