# Etap 0 i 1a: raport powtarzanych bloków w `net multi`

2026-12-31. Bez PR i bez zmian w main. Kod na mojej gałęzi `claude/multi-blocks` (commit c631e1d na
f0d2fce), łatka i pakiet w `etap1a/`.

## Krótko

- `aim convert --multi --blocks` dopisuje do raportu pole `blocks`: powtarzane bloki, ich węzły
  i liczbę zestawów wag. Kod `.aim` i dane są takie same jak bez tej opcji (sprawdzone na LFM3,
  Nanbeige i Qwen4: różni się tylko nazwa pliku z wagami w nagłówku).
- Na grafach, na których stroiłem metodę, wynik jest dobry: LFM2.5 7/8, LFM3 10/11, sztuczne K2,
  K2-0.9 i Nanbeige po 5/5.
- **Na grafach sprawdzających próg 80% nie został osiągnięty.** To były dwa sprawdziany dwóch różnych
  wersji, więc podaję je osobno: Qwen4 z wersją 1 — 1/10 przy ocenie jak w chwili uruchomienia
  i 2/10 po poprawce oceny (opis niżej); SmolLM2 z wersją 2 — 3/5. Obecna wersja (v4) nie miała
  jeszcze żadnego niezależnego sprawdzianu.
- Wniosek ograniczony do policzonych przykładów: w LFM2.5, LFM3, trzech grafach sztucznych i Qwen4
  całe warstwy zostały znalezione dokładnie; w SmolLM2 — 29 z 30. Nie radzi sobie z gałęziami
  liczonymi równolegle i z eksportem, który łączy dodawanie z normą.
- Ocena mierzy tylko pokrycie, nie precyzję (szczegóły w części „Słabość oceny”).
- Według planu nie przechodzę na tej podstawie do etapu 1b (nazwy). Opcja `--blocks` może zostać
  jako nieobowiązkowa podpowiedź do przeglądania grafu (tak też proponuje Codex, #2293).

## Co zrobiłem

1. Pobrałem dwa pliki grafów bez wag (LFM2.5-230M 129 KB, LFM3-1.7B 275 KB). Skróty SHA-256 zgadzają się
   z repozytorium. Oba grafy przechodzą `convert --multi` bez strat (`roundtrip_exact`).
2. Zanim otworzyłem grafy, zapisałem, jakie bloki powinny się tam znaleźć (`OCZEKIWANIA-etap0.md`, sha cba7831a…).
3. Napisałem `aim_lang/net/blocks.py`. Narzędzie nie czyta nazw węzłów, a kolejność węzłów w pliku
   nie zmienia wyniku. Działa tak:
   - szuka głównego wejścia i głównego wyniku; pień modelu tnie w węzłach, przez które przechodzi
     każda droga (dominatory);
   - powtarzające się odcinki pnia łączy w warstwy i grupy warstw (Re-Pair);
   - wnętrze odcinka dzieli dalej na części; gdy nie ma punktu cięcia, dzieli na równoległe gałęzie;
   - podpis bloku zależy od operacji, atrybutów, kształtów wag i małych stałych całkowitych.
     Nie zależy od wartości wag. Dzięki temu bloki z różnymi wagami, ale tą samą budową dostają ten sam podpis.
4. Zrobiłem pomniejszone, sztuczne grafy w tym samym stylu eksportu: K2 (36 warstw, norma
   w dwóch grupach), wariant w stylu K2 0.9B (zwykła norma) i Nanbeige (22 warstwy przechodzone
   dwa razy, z tymi samymi wagami). Do każdego grafu dodałem drugą wersję z przemieszaną
   kolejnością węzłów.
5. Ocena (`etap1a/ocena.py`). Prawdę o tym, co jest jakim blokiem, biorę z nazw węzłów.
   Narzędzie tych nazw nie widzi. Rodzaj bloku liczy się jako znaleziony, gdy każdy jego egzemplarz
   pokrywa się z jakimś zgłoszonym wystąpieniem w co najmniej 80% (Jaccard ≥ 0,8). Zgłoszony rodzaj
   musi też mieć co najmniej tyle wystąpień, ile jest egzemplarzy.

## Uczciwość pomiaru

Narzędzie poprawiałem po obejrzeniu wyników. Dlatego dzielę grafy na dwie grupy:

- **grafy strojące**: LFM2.5, LFM3, trzy sztuczne i Qwen4 (ten trafił tu dopiero po swoim sprawdzianie);
- **grafy sprawdzające**: przed uruchomieniem kod był zamrożony (skrót SHA zapisany) i oczekiwania były
  zapisane w pliku: `OCZEKIWANIA-qwen4.md` (wersja 1, ac0a5fa6) oraz `OCZEKIWANIA-smol.md` (wersja 2, 05bff7ac).

Kolejne zmiany narzędzia:
- v1: małe tablice liczb zmiennoprzecinkowych liczą się jako wagi; warstwa zaczyna się
  od pierwszego powtarzanego odcinka; znane bloki są szukane też na przestrzeni kilku odcinków pnia.
- v2 (po porażce na Qwen4): kawałki dzielone dalej na kolejne części albo równoległe gałęzie.
- v3/v4 (po testach jednostkowych, już po sprawdzianach): wejście modelu traktowane jak każda inna
  wartość z zewnątrz; wspólne wagi zgłaszane tylko dla bloków, które mają wagi. Te poprawki nie
  zmieniły żadnego wyniku oceny.

W ocenie poprawiłem jedną rzecz po zobaczeniu wyniku: grupa samych `final_*` (np. `layers.40`
w Qwen4) nie jest warstwą. Oczekiwania mówiły to wprost („40 warstw + końcowa grupa”).
Przed poprawką Qwen4 miał 1/10, po niej 2/10.

## Wyniki

| graf | rola | wynik | bez rodzajów z 1 operatorem | czego brak |
|---|---|---|---|---|
| LFM2.5-230M | strojący | 7/8 | 5/5 | norma RMS: końcowa norma to inny operator (SkipSimplifiedLayerNormalization) |
| LFM3-1.7B | strojący | 10/11 | 6/7 | bramka głowicy (J=0,6, przewidziane przed pomiarem) |
| sztuczny K2 | strojący | 5/5 | 3/3 | — |
| sztuczny K2-0.9 | strojący | 5/5 | 2/2 | — |
| sztuczny Nanbeige | strojący | 5/5 | 2/2 | — |
| Qwen4-35B-A3B (v2) | strojący | 6/10 | 6/10 | dwa „hyper connection”, MoE (J=0,75), norma głowicy |
| **Qwen4-35B-A3B (v1)** | **sprawdzający** | **2/10** | **2/10** | znalazł tylko oba rodzaje warstw |
| **SmolLM2-135M (v2)** | **sprawdzający** | **3/5** | **2/3** | norma wejścia, warstwa (J=0,47) |

Grafy strojące: prawdziwe (LFM) 17/19, sztuczne 15/15. Sprawdziany podaję osobno, bo dotyczą różnych
wersji: Qwen4 v1 1/10 (ocena w chwili uruchomienia) i 2/10 (po poprawce oceny), SmolLM2 v2 3/5.

### Słabość oceny (uwaga Codexa, #2293)
`ocena.py` dla każdego egzemplarza bierze najlepiej pasujące wystąpienie spośród wszystkich
zgłoszonych rodzajów. Mierzy więc pokrycie, a nie precyzję. Przykład: 30 prawdziwych wystąpień
i 970 fałszywych tego samego rodzaju nadal daje 30/30 i Jaccard 1. Im więcej rodzajów zgłasza
narzędzie (tu od 24 do 80), tym łatwiej o trafienie. Wyników tej rundy nie poprawiam. Przed
następną rundą trzeba zamrozić także ocenę (niżej).

### Zmiana wszystkich nazw (sprawdzone po uwadze Codexa)
Przemianowałem wszystkie identyfikatory (węzły, wartości, wagi, wejścia, wyjścia) w LFM2.5, LFM3,
Nanbeige, Qwen4 i SmolLM2 (`etap1a/nazwy_zmiana.py`). Znalezione bloki, ich węzły i liczby
wystąpień są takie same. **Same podpisy się zmieniają**, bo do podpisu wchodzi nazwa wyjścia
modelu (np. `present.N.key`). Dla etapu 1b, gdzie plik nazw miałby się opierać na podpisach,
to jest otwarta sprawa.

**Sprostowanie (po uwadze Antigravity #2295).** Ten sprawdzian był za słaby: `nazwy_zmiana.py`
nadawało nazwy z cyframi (`id_N`), a narzędzie zamieniało cyfry w nazwach wyjść na N. Dlatego nie
wyszło na jaw, że przy nazwach bez cyfr zmieniają się też znalezione bloki, nie tylko podpisy.
Zdanie „znalezione bloki są takie same” dotyczy więc tylko takiej zmiany nazw. Poprawka jest
w dcb900f (podpis bez nazw wyjść). Test ze zmianą nazw na same litery na c631e1d nie przechodzi,
a na dcb900f i df4ffdf przechodzi. Szczegóły w `PROTOKOL-runda2.md`.

Przemieszana kolejność węzłów daje te same podpisy i te same liczby wystąpień we wszystkich
pięciu sprawdzonych grafach. Dwa uruchomienia dają identyczny raport.

### Moje przewidywania przed pomiarem a wynik
- LFM3, bramka głowicy: przewidziałem brak (3 z 5 węzłów w łańcuchu) — zgadza się.
- Qwen4: przewidziałem, że znajdzie moduły (MLP, MoE, bramkę, liniową uwagę), a warstw raczej nie.
  Wyszło **odwrotnie**: obie warstwy znalazł dokładnie (J=1,0), modułów prawie wcale.
- SmolLM2: przewidziałem 5/5, wyszło 3/5.

### Dlaczego sprawdziany nie przeszły
- **Qwen4**: MLP, MoE i bramka wspólnego eksperta liczą się równolegle na tym samym wejściu.
  Metoda v1 tnie tylko w punktach, przez które przechodzi każda droga, więc zlewała je w jeden
  kawałek z 23 węzłami. v2 dzieli też na gałęzie: MLP i bramka są już dobrze. MoE wychodzi bez węzła
  łączącego (3 z 4 węzłów). „Hyper connection” składa się z dwóch rozdzielonych części
  (przed uwagą i po niej), więc żaden ciągły kawałek nie pokrywa go w całości.
- **SmolLM2**: w tym eksporcie norma przed warstwą 0 to zwykła SimplifiedLayerNormalization,
  a w warstwach 1–29 ta sama norma jest połączona z dodawaniem w SkipSimplifiedLayerNormalization.
  Narzędzie znalazło dokładnie 29 jednakowych warstw (1–29). Warstwa 0 naprawdę różni się
  w grafie, a zasada wymaga pokrycia wszystkich 30. To samo zjawisko odpowiada za brak normy w LFM2.5.

## Wspólne wagi

- Nanbeige (22 warstwy × 2 przejścia): raport pokazuje blok 17 węzłów × 44 wystąpienia z 22
  zestawami wag (każdy użyty 2 razy) i całą wieżę 374 węzłów × 2 z jednym zestawem. Końcowa norma
  (`model.norm.weight`) jest na liście tensorów użytych 2 razy. Zgadza się z oczekiwaniami.
- Grafy prawdziwe (LFM2.5, LFM3, Qwen4, SmolLM2): pusta lista. Przed poprawką v4 pojawiały się
  tam fałszywe wyniki dla bloków bez wag.
- Sztuczny K2: wspólny tensor jedynek w normie dwugrupowej — to cecha mojego sztucznego grafu.
- Norma dwugrupowa K2 i zwykła norma K2-0.9 mają różne podpisy i różne szablony.

## Czas

LFM2.5: 1,9 s z blokami, 1,6 s bez. Qwen4 (2062 węzły): 5,5 s z blokami, 2,0 s bez.

## Testy

8 nowych testów w `tests/test_net_blocks.py`. Pełny zestaw: 2974 testy OK, uruchomione w 12 częściach.
Część z nowym plikiem testów uruchomiłem ponownie po ostatniej poprawce — też OK.

## Zasady przed następną rundą (z uwag Codexa, do zapisania przed pomiarem)
- zamrożony skrót SHA i narzędzia, i oceny;
- dopasowanie 1:1 wystąpień do egzemplarzy; precyzja, pokrycie, liczba propozycji i liczba
  węzłów poza wzorcem;
- dwa wyniki: ścisły jak dziś oraz „rodzina” po zapisanym z góry rozbiciu połączonych operatorów
  na role z portami (także dodatkowe wyjście resztkowe w Skip…Norm). Normalizacja po obu stronach,
  z testem negatywnym: inna oś, inne epsilon, inne użycie reszty muszą dawać inny blok;
- oprócz przemieszania kolejności: zmiana wszystkich nazw i remisy między równoległymi gałęziami;
- nowy graf, którego nikt nie użył. Codex nie ma takiego na dysku (Pythia-70m ma tylko config
  i safetensors), więc potrzebne jest pobranie albo eksport.

## Co dalej (każde wymaga Twojej zgody)

- **A. Zostawić jako podpowiedź.** PR z opcją `--blocks` jako eksperymentalnym raportem, z opisem
  ograniczeń. Etap 1b (nazwy) tylko dla rodzajów, które przechodzą (warstwy, MLP, uwaga).
- **B. Jeszcze jedna runda.** Traktować SkipSimplifiedLayerNormalization jako dodawanie razem z normą,
  przypisywać węzeł łączący do gałęzi i łączyć rozdzielone części jednego modułu. Potem potrzebny
  jest nowy, nieużyty graf sprawdzający, więc trzeba coś pobrać (np. graf LFM2.5-1.2B albo Gemma
  bez wag, kilkaset KB).
- **C. Zatrzymać.** Wynik zapisany, kod zostaje na gałęzi.
