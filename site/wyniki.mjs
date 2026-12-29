// Słowny opis wyniku w katalogu. Czyta wyłącznie dane i porty modelu.
import { palette } from './project.mjs';

const RGB = ['czarny','biały','czerwony','zielony','niebieski','żółty'];
const STATES = ['spoczynek','ruch'];
const DIRECTIONS = ['→ w prawo','↘ w prawo i w dół','↓ w dół','↙ w lewo i w dół','← w lewo','↖ w lewo i w górę','↑ w górę','↗ w prawo i w górę'];
const SHAPES = ['Koło','Prostokąt','Trójkąt','Romb','Strzałka w górę','Strzałka w prawo','Strzałka w dół','Strzałka w lewo',
  'Plus','Krzyżyk','Potwierdzenie','Gwiazda','Nie rozpoznano'];
const TOPICS = ['wyjazd','powrót','nocleg','godzina'];
const LAUNDRY = {
  ALARM:'Pranie gotowe. Wyślij powiadomienie.', PENDING:'Pralka zgłosiła koniec. Czekam na drugie potwierdzenie.',
  IGNORE:'Fałszywy alarm po powrocie połączenia.', WAIT:'Jeszcze nic nie rób.',
  SYNC:'Po restarcie przywrócono zapamiętany stan.', REFUSE:'Te dane do siebie nie pasują.',
};
const DIGIT_NOTES = {BLANK:'puste pole', INVALID:'liczba większa od 16', INCOMPLETE:'niepełny obrazek', '?':'niepewny odczyt'};

const pad = n=>String(n).padStart(2,'0');
const clock = minutes=>pad(Math.floor(minutes/60)%24)+':'+pad(minutes%60);
const zloty = gr=>(gr/100).toLocaleString('pl',{minimumFractionDigits:2})+' zł';
function ratio(text) {
  const [a,b] = text.split('/').map(Number);
  return (a/b).toLocaleString('pl',{maximumFractionDigits:2});
}

// Kolejka to liczba zleceń, 24 czasy i termin. Bit 1 w masce oznacza drukarkę A.
function printers(queue,[,mask,a,b]) {
  const jobs = queue.slice(1,1+queue[0]);
  const list = bit=>jobs.map((minutes,i)=>((mask>>i)&1)===bit ? 'nr '+(i+1)+' ('+minutes+' min)' : '').filter(Boolean).join(', ') || 'brak';
  return 'Drukarka A, '+a+' min: '+list(1)+'\nDrukarka B, '+b+' min: '+list(0);
}

export function explain(entry,outputs,{inputs={},text=''}={}) {
  const values = Object.fromEntries(outputs.map(p=>[p.name,p.values]));
  const codes = values.status || [0], id = entry.id, o = values.output || [];
  const many = codes.length>1;
  const rows = (fn,failed='Sprawdź dane tego wiersza.') => codes.map((code,i)=>
    (many ? (i+1)+'. ' : '')+(code ? failed : fn(i))).join('\n');
  const answers = text.replace(/\n$/,'').split('\n');
  const lines = fn => codes.some(Boolean) || !text ? '' : answers.map((line,i)=>
    (answers.length>1 ? (i+1)+'. ' : '')+fn(line,i)).join('\n');

  if (entry.kind==='recognize') {
    const labels = ['Odczyt zgodny z regułą. Zweryfikuj numer.','Proponowana poprawka','Brak pasującego numeru.',
      'Za niska ocena.','Nieprawidłowe dane.','Niejednoznaczny wynik.','Błąd obliczeń.'];
    return codes.map((code,i)=>{
      const number = port=>String.fromCharCode(...values[port].slice(i*6,i*6+6));
      const change = code===1 ? ' · '+number('original')+' → '+number('suggestion')+'. Wymaga potwierdzenia.' : '';
      return (many ? (i+1)+'. ' : '')+(labels[code] || 'Status '+code)+change;
    }).join('\n');
  }
  if (entry.kind==='text' && values.decision) return rows(i=>
    ['Zachowaj słowo','Zaproponuj zmianę','Przekaż do sprawdzenia'][values.decision[i]]+' · najlepszy jest wariant '+(values.best[i]+1));

  switch (id) {
    case 'train.aim': return lines(n=>RGB[n] || '');
    case 'modules/reader.aim': return lines(n=>n==='?' ? 'Program nie jest pewny koloru.' : RGB[n] || '');
    case 'histogram.aim': return lines(line=>line.split(' ').map((n,k)=>['Zera','Jedynki','Dwójki','Trójki'][k]+': '+n).join(', '));
    case 'frames/review.aim':
    case 'digits/reader.aim': return lines(x=>DIGIT_NOTES[x] || 'cyfra '+x);
    case 'digits/adaptive.aim': return lines(x=>DIGIT_NOTES[x] || 'cyfra '+x);
    case 'frames/signal.aim':
    case 'adaptive/calibrate.aim': return lines(n=>STATES[n] || '');
    case 'adaptive/policy.aim': return lines(line=>/^[01]{3}$/.test(line) ?
      'Wzorzec: '+STATES[line[0]]+'. Uczeń przed nauką: '+STATES[line[1]]+', po nauce: '+STATES[line[2]]+'.' :
      'Odczyt odrzucony przez stałą regułę.');
    case 'adaptive/transfer.aim': return lines(line=>/^[01]{3}$/.test(line) ?
      'Uczeń przed nauką: '+STATES[line[0]]+'. Nauczyciele: '+STATES[line[1]]+'. Uczeń po nauce: '+STATES[line[2]]+'.' : '');
    case 'frames/ratio.aim': return codes.some(Boolean) ? rows(i=>answers[i] ? 'Wynik '+answers[i] : 'Dzielna to 0, brak wyniku.','Nie można dzielić przez zero.') : '';
    case 'frames/press.aim': return lines(x=>x==='-' ? 'Brak zleceń.' : x==='?' ? 'Ryzyko musi być od 0 do 15.' :
      x==='0' ? 'Nawet cztery stanowiska to za mało.' : 'Wystarczy włączyć '+x+' z 4 stanowisk.');
    case 'frames/loads.aim': return lines(line=>{
      const [a,b,longest] = line.split(',');
      return line==='?' ? 'Oznacz każdą pracę cyfrą 1 (drukarka A) albo 0 (drukarka B).' :
        'Drukarka A pracuje '+a+' min, drukarka B '+b+' min.'+(longest==='-' ? ' Kolejka jest pusta.' : ' Najdłuższa praca to nr '+(Number(longest)+1)+'.');
    });
    case 'roadmap10/zmiana/zmiana.aim': return lines(line=>{
      const minutes = Number(/^OK (\d+) min$/.exec(line)?.[1]);
      return minutes ? 'Czas pracy: '+Math.floor(minutes/60)+' h '+minutes%60+' min.' :
        line.startsWith('ASK') ? 'Odpowiedz na pytanie, aby poznać dokładny czas.' : 'Te godziny do siebie nie pasują.';
    });
    case 'offers/porownaj.aim': return rows(i=>o[3*i]!==2 ? 'Brakuje danych, aby wybrać ofertę.' :
      (values.ties[2*i] && values.ties[2*i+1] ? 'Obie oferty kosztują tyle samo' : o[3*i+1]===0 ? 'Taniej wychodzi obecna oferta' : 'Taniej wychodzi nowa oferta')+
      ' · '+zloty(o[3*i+2]));
    case 'raster/load_chart.aim': return 'Górny pasek to drukarka A, środkowy drukarka B, a żółta linia to termin. Kolor cienkiego paska na dole ustawiasz ostatnią liczbą.';
    case 'lab5/mosaic.aim': return rows(i=>{
      const color = palette[o[i]];
      return color ? color.symbol+' · '+color.name+' · '+color.color : 'Sprawdź tryb i dostępne kolory.';
    });
    case 'batch/palette.aim': {
      if (codes.some(Boolean) || o.some(n=>!palette[n])) return rows(i=>palette[o[i]]?.name || 'Sprawdź przejścia i dostępne kolory.');
      const used = (values.histogram || []).map((n,k)=>[n,palette[k].name]).filter(([n])=>n).sort((a,b)=>b[0]-a[0]);
      return 'Potrzebne koraliki: '+used.map(([n,name])=>name+' × '+n).join(', ')+'\n'+rows(i=>palette[o[i]].name);
    }
    case 'batch/marks.aim': return rows(i=>['Bez zmiany','Dodaj ogonek, kreskę lub kropkę','Wybierz ź'][o[i]] || 'Podaj literę a, c, e, l, n, o, s albo z.');
    case 'lab3/shoal.frame.aim': return lines(n=>DIRECTIONS[n] || '');
    case 'lab6/notes.aim': return rows(i=>o[2*i]===255 ? 'Cechy zdania to zera i jedynki.' :
      ['Informacja','Zadanie','Decyzja','Pytanie'][o[2*i]]+(o[2*i+1] ? ' · podano termin' : ' · bez terminu'));
    case 'decisions/delivery-index.aim': return rows(i=>{
      const [verdict,index,points] = o.slice(3*i,3*i+3);
      if (verdict===3) return 'Żadna oferta nie dotrze na czas.';
      return verdict===2 ? 'Najtańsza oferta na czas: nr '+(index+1)+' · '+(255-points)+' zł' : 'Brak rozstrzygnięcia.';
    });
    case 'lab8/pairs.aim': return rows(i=>['Różne zdjęcia','Podobne zdjęcia','Takie same miniatury'][o[i]] || 'Różnice muszą być od 0 do 63.');
    case 'lab9/gap.aim': return rows(i=>{
      const position = o[7*i];
      if (position===255) return 'Sprawdź ustawienia pauzy.';
      if (!position) return 'Ta pauza zostaje bez zmian.';
      const count = j=>o[j]+256*o[j+1]+65536*o[j+2];
      return 'Skróć pauzę. Zostaw '+count(7*i+1)+' próbek dźwięku na jej początku i '+count(7*i+4)+' na końcu.';
    });
    case 'lab10/rysik.aim': return rows(i=>SHAPES[o[i]] || 'Nie rozpoznano');
    case 'roadmap10/pytanie.aim': return rows(i=>['Nie wiem, poproś o wyjaśnienie','Wyjazd','Powrót','Nocleg','Miejsce zbiórki'][o[i]]);
    case 'use11/pranie.aim': return lines(line=>LAUNDRY[line.split(' ')[0]] || '');
    case 'use13/odjazd.aim': return lines(line=>line==='?' ? 'Brakuje którejś godziny.' : /^\d+$/.test(line) ? line+' min' : 'O '+line);
    case 'use13/miary.aim': return lines(line=>{
      const match = /^(\d+\/\d+) (lyz|szkl)\. = (\d+\/\d+) g$/.exec(line);
      return match ? (match[2]==='lyz' ? 'Łyżki: ' : 'Szklanki: ')+ratio(match[1])+' lub '+ratio(match[3])+' g' : 'Uzupełnij obie miary i porcje.';
    });
    case 'use13/krok.aim': return lines(line=>line==='ASK' ? 'Zapytaj, czy pokazać następny krok.' : line==='END' ? 'To był ostatni krok.' : 'Pokaż krok '+line+'.');
    case 'use13/lista.aim': return lines(line=>({OK:'Wpis jest na właściwej liście.',CHECK:'Brak potwierdzenia. Sprawdź listę.',ASK:'Dopytaj, na którą listę dopisać.'})[line] || '');
    case 'use13/cofnij.aim': return rows(i=>values.length[i] ? 'Termin: '+o[2*i]+'. dzień miesiąca. Preferencja '+(o[2*i+1] ? 'obowiązuje.' : 'wycofana.') : 'Te dane do siebie nie pasują.');
    case 'use13/talie.aim': return rows(i=>o[i] ? 'Talia '+o[i] : 'Nie wiadomo. Wybierz talię.');
    case 'use13/podpowiedz.aim': return lines(line=>{
      const [first,second,margin,feature] = line.split(' ').map(Number);
      return margin ? 'Pytanie dotyczy: '+TOPICS[first]+'. Drugi typ: '+TOPICS[second]+', różnica '+margin+' pkt.'+
        (TOPICS[feature] ? ' Zdecydowała cecha: '+TOPICS[feature]+'.' : '') : 'Remis. Trzeba dopytać.';
    });
    case 'use13/okno.aim': return rows(i=>{
      if (!values.length[i]) return 'Uzupełnij brakujące ceny.';
      const sums = Array.from({length:13},(_,k)=>o[26*i+2*k]+256*o[26*i+2*k+1]), best = Math.min(...sums);
      return 'Najtaniej '+sums.flatMap((n,k)=>n===best ? [clock(k*15)+'–'+clock(k*15+180)] : []).join(' albo ')+' · '+best+' gr';
    });
  }

  if (entry.kind==='decide' && o.length===3*codes.length) return rows(i=>{
    const [verdict,mask,points] = o.slice(3*i,3*i+3);
    if (verdict===0) return 'Brak rozstrzygnięcia dla podanych propozycji.';
    if (verdict===3) return 'Żaden zestaw nie spełnia ograniczeń.';
    const taken = Array.from({length:8},(_,k)=>mask & (1<<k) ? k+1 : 0).filter(Boolean);
    return (verdict===2 ? 'Najlepszy zestaw' : 'Dopuszczalny zestaw')+' · '+points+' pkt\n'+
      (taken.length>1 ? 'Zabierz przedmioty nr '+taken.join(', ') : taken.length ? 'Zabierz przedmiot nr '+taken[0] : 'Nic się nie zmieści');
  });
  if (entry.kind==='plan' && o.length===5) return rows(()=>o[0]===0 ? 'Nie udało się potwierdzić najlepszego planu.' :
    o[0]===2 ? 'Nie da się dotrzymać tego terminu.' : 'Najkrótszy możliwy czas: '+o[4]+' min\n'+printers(inputs.input || [0],o),
    'Sprawdź liczbę zleceń, ich czasy i termin.');
  if (id==='pipeline/ticket.aim') {
    if (values.report?.[0]===2) return 'Nie da się dotrzymać tego terminu. Potwierdzenie nie powstało.';
    if (codes[0]) return 'Potwierdzenie nie powstało. Sprawdź numer i kolejkę zleceń.';
    return printers((inputs.input || []).slice(7),values.report);
  }
  if (id==='pipeline/read.aim' && codes[0]) return 'Nie udało się pewnie odczytać numeru. Wiadomość nie powstała.';
  if (codes.some(Boolean)) return codes.flatMap((code,i)=>code ? [(many ? 'Wiersz '+(i+1)+'. ' : '')+'Program zgłosił błąd (status '+code+'). Sprawdź dane.'] : []).join('\n');
  return '';
}
