# Zlecenie dla Codexa: plan uczenia maleńkiej sieci, w której widać powstawanie funkcji

Pomysł właściciela: uczyć własne sieci od najmniejszych do coraz większych, mając pełną kontrolę nad kodem, danymi i wagami, i patrzeć, jak powstają w nich funkcje. To jest pierwszy krok.

**Zakres teraz: sam plan, w osobnej sesji w chmurze.** Bez uczenia, bez pobierania modeli i danych, bez PR i publikacji. Kod i uczenie wymagają osobnej zgody właściciela, danej w sesji Codexa. Bieżąca próba znacznika ma pierwszeństwo, tej pracy z nią nie łączymy.

## Na jakie pytania plan ma odpowiedzieć

1. Kiedy w czasie uczenia pojawia się kopiowanie powtórzonych słów i które części je wykonują? Czy przy innym losowym początku wychodzi to samo?
2. Czy powstaje „parking dla uwagi”, czyli miejsce, na które głowica patrzy, gdy nie ma czego skopiować? Kiedy powstaje względem kopiowania i czy znika, gdy w danych zawsze jest co kopiować?
3. Czy nasz debugger odnajduje mechanizm, gdy odpowiedź jest znana z budowy danych?

## Wymagania

- **Budowa jak w SmolLM2**, tylko mała: RMSNorm, obroty pozycji (RoPE), FFN z bramką SiLU, bez wyrazów wolnych, wspólna tablica słów na wejściu i wyjściu. Wagi mają się wczytać w naszym debuggerze i dać zapisać w AIM bez zmian w obu.
- **Dane z generatora** o podanym ziarnie i skrócie SHA-256. Część ciągów zawiera powtórzenie, część nie, żeby istniały miejsca, w których nie ma czego kopiować.
- **Dużo zapisów wag**, gęściej na początku uczenia.
- **Co najmniej pięć losowych początków** dla każdego wariantu. Wszystkie trafiają do wyniku, także nieudane.
- **Przyczyna, nie tylko wzór uwagi:** wyłączenie lub podmiana części i zmiana jakości kopiowania.
- **Parking** oceniany dwiema miarami: masą uwagi na miejscu i bezwzględną długością wyniku głowicy, osobno dla miejsc, w których jest co kopiować, i dla pozostałych.
- **Próg i przewidywania zapisane przed uczeniem.** Dobór rozmiaru sieci i tempa uczenia na osobnych ziarnach, których nie ma w ocenie.

## Kontrole

- Dane bez powtórzeń: kopiowanie nie powinno powstać.
- Dane, w których zawsze jest co kopiować: sprawdzian pytania o parking.
- Sieć z jedną warstwą: ogólnego kopiowania raczej nie powinna się nauczyć.
- Sieć bez uczenia, mierzona tak samo.
- Wariant ze stałym pierwszym słowem i bez niego. W SmolLM2 pierwsze miejsce zachowuje się szczególnie i warto wiedzieć, czy bierze się to ze stałego słowa, czy z samej pozycji.

## Pułapki, które już znamy

- Stała odległość powtórzenia pozwala kopiować „o N miejsc wstecz” bez szukania słowa. Odległość musi być losowa.
- Częstość słów może sama podnosić trafność. Podawać wynik dla losowych, równie częstych słów.
- Duża masa uwagi nie znaczy, że stamtąd pochodzi wynik. Widać to w danych z #3229.
- Wyłączona część bywa zastąpiona inną, a podmiana może zepsuć kopiowanie z powodów niezwiązanych z pytaniem.
- Wybranie ładnego ziarna po obejrzeniu wyników unieważnia odpowiedź na pytanie 1.

## Co ma powstać

1. `PLAN.md` prostym językiem: układ sieci, dane, warianty, miary, progi, przewidywania, warunki przerwania.
2. Prognoza kosztu: liczba uczeń, czas, pamięć, miejsce na zapisy wag, potrzebne biblioteki. Najpierw najtańszy wariant, który odpowiada na pytanie 1.
3. Lista decyzji, które należą do właściciela.
4. Jeden akapit: co z tego kroku przejdzie na większą sieć, a co może nie przejść.

Układ doświadczenia proponuje Codex. Powyższe to wymagania i znane pułapki, a nie gotowy projekt, więc można je podważać z uzasadnieniem. Prace, które warto sprawdzić u źródła, zanim się je zacytuje (podaję z pamięci): głowice indukcyjne (Olsson i in.), „attention sinks” (Xiao i in.), miary postępu przy nagłym uogólnianiu (Nanda i in.), rodzina modeli Pythia (Biderman i in.).

Plan sprawdzę niezależnie, zanim właściciel zdecyduje o kodzie i uczeniu.
