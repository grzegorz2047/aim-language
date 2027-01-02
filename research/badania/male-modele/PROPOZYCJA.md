# Trzy małe modele a AIM: propozycja (szkic 2, 2026-12-31)

Nic nie pobrano, nic nie uruchomiono na modelach, w AIM nic nie zmieniono.
Fakty ze źródłami: `fakty-*.md`. Szkic 1: `PROPOZYCJA-szkic1.md`.
Uwagi, które zmieniły szkic (później też #2291 Antigravity: tło zero, osobne liczenie grafów, wybór głowic):
- niezależny recenzent (12 punktów),
- Codex (#2281, #2286),
- Antigravity (#2287).

## 1. Najkrócej

1. Wszystkie trzy modele mają w środku znane klocki: normy RMS, uwagę z GQA, SwiGLU.
   - K2 dokłada normę liczoną osobno dla dwóch połówek wektora.
   - Nanbeige przechodzi całą wieżę 22 warstw dwa razy z tymi samymi wagami.
   - LFM3 dokłada filtry 7-punktowe, bramkę na każdej głowicy, normy przed i po bloku, częściowe RoPE i uwagę w oknie 256.
2. AIM ma dwie połówki, które się nie spotykają.
   - Zwykłe `aim convert` znajduje funkcje, nazywa je i sprawdza wynik bit w bit na próbkach, ale tylko dla sieci do 64 MiB.
   - `aim convert --multi` bierze modele z miliardami wag, ale funkcji nie szuka.
3. W AIM są już narzędzia, które szukają powtórzeń niezależnie od kolejności węzłów i znajdują wspólne wagi (`tools/qwen4/aimonnx_*`).
   W prawdziwych eksportach kroki warstw są przemieszane (SmolLM2: 328 z 447 wzorów), więc obecne szukanie ciągłych odcinków tam zawodzi.
4. „Deterministyczność” to trzy różne cele.
   - Te same bity za każdym razem to osobny, duży projekt.
   - Brak losowania słowa to tylko ustawienie.
   - Jawne reguły zamiast wag działają tylko dla małej części modelu.
5. Wspólny pierwszy krok, do którego Codex, Antigravity i ja doszliśmy niezależnie: konwerter ma znajdować bloki tych trzech budów.
   Najpierw tylko raport, w laptopie, prawie bez pobierania.

## 2. Trzy znaczenia „deterministyczności”

| | Co znaczy | Świat (2026) | AIM dziś |
|---|---|---|---|
| D1 | te same bity za każdym razem, także na innym sprzęcie | da się, kosztem szybkości: liczby całkowite dały jeden skrót wyników na ARM i x86 (Qwen2.5-0.5B); wynik nadal zależy od podziału promptu | bit w bit przy jednym ustawieniu (CPU, 1 wątek, jedna wersja ONNX Runtime, sprawdzone na próbkach); różnice przy innym sprzęcie, KV, podziale promptu |
| D2 | bez losowania słowa | samo ustawienie; nie daje D1 (1000 zachłannych odpowiedzi dużego modelu: 80 różnych tekstów) | generatory AIM są zachłanne |
| D3 | jawne reguły zamiast wag | stałe wzory pozycji: 1-7% głowic prawie bez straty; programy dla około 25% głowic: perplexity wyraźnie gorsza (źródło podaje około +16%, ale jego wersje się różnią); MLP: brak zamiennika | hybryda SmolLM2: 27 głowic nie przeszło progu (+0,05 do +0,19 nat przy progu 0,03) |

D1 przenoszę do osobnej propozycji. Wymaga własnych jąder liczenia w AIM i własnych funkcji `exp` i `rsqrt`, bo biblioteki Windows i Linux liczą je inaczej.

## 3. Rola każdego modelu

**K2 Horizon 3.7B (punkt 2 listy): laboratorium.**
Ma 68 punktów kontrolnych z treningu, ale najwcześniejszy jest po 2 bln tokenów, więc nie pokaże narodzin funkcji.
Ma 21,6 TB danych, ale nie wszystkie: brak danych innych firm, wielojęzycznych i dostrajania. Kolejność partii jest nieznana.
Jest rodzina 0.9B/3.7B/7B/32B (plus dwa modele MoE) i losowy model testowy (541 KB).
Nie ma ONNX.
Do AIM wnosi:
- nazwy w całej rodzinie, z ostrożnością: 0.9B ma zwykłą normę, a 3.7B dzieloną, więc to różne funkcje,
- trwałość funkcji przez trening,
- sprawdzanie na danych.

**Nanbeige4.3-3B: powtórzenie.**
22 warstwy, całość przechodzona 2 razy z tymi samymi wagami i osobnym KV na przejście. Dane zamknięte.
Do AIM wnosi raport „te same wagi, wołane 2 razy” i czytelny zapis pętli.
Pamięci to nie oszczędza: eksport społeczności już dzieli wagi.

**LFM3-1.7B: najwięcej różnych klocków na małej przestrzeni.**
13 warstw z filtrami (26 624 filtry po 7 liczb), 6 warstw pełnej uwagi, 5 warstw uwagi w oknie.
Zna polski. Licencja ma limit przychodu dla firm.
Ma oficjalny ONNX: sam plik grafu fp32 to 274 961 B.
Jego mniejszy krewny LFM2.5-230M ma graf 128 784 B i wagi około 0,95 GB.
Do AIM wnosi:
- test bloku filtra jako funkcji,
- odróżnienie uwagi pełnej od okna,
- najtańszą próbę nazw dla prawdziwych wag (filtry).

## 4. Propozycja

### Etap 0. Same pliki grafów (około 400 KB, wymaga zgody na pobranie)

Pobrać tylko graf ONNX LFM2.5-230M (128 784 B) i LFM3-1.7B (274 961 B), bez wag.
`aim convert --multi` działa bez plików wag (zakresy oznacza jako nieprzypięte).
Uruchomić go razem z narzędziami `aimonnx_*` i zmierzyć:
- ile kroków jest przemieszanych,
- ile węzłów na warstwę,
- czy są notatki przy węzłach (`multi` je dziś odrzuca),
- jak zapisano filtr i okno uwagi,
- czy graf używa `CausalConvWithState`.

Przed uruchomieniem zapisuję z kodu modeli listę oczekiwanych bloków (norma, uwaga pełna, uwaga w oknie, bramka głowicy, filtr, MLP).
Wynik: oczekiwania i limity dla etapu 1 brane z prawdziwych grafów, nie z moich wyobrażeń.
Koszt: laptop, godzina.

### Etap 1a. Funkcje w `multi`, na razie tylko raport (bez pobierania, na mojej kopii)

- Szukanie powtórzeń po przepływie danych, nie po kolejności w pliku. Wykorzystać `aimonnx_patterns`, `aimonnx_roles` i `aimonnx_sharing`.
- Najpierw cała warstwa, potem jej części.
- Raport wspólnych wag, na przykład „22 warstwy, całość 2 razy”.
- Raport niczego nie zmienia w kodzie wyjściowym ani w pliku nazw.

Sprawdzenie:
- prawdziwe grafy z etapu 0,
- sztuczne grafy K2 i Nanbeige z ich opisów (te modele nie mają oficjalnego ONNX),
- podmoduły z kodu modeli jako punkt odniesienia (pomysł 4 Antigravity).

Próg ustalony z góry:
- co najmniej 80% bloków z listy etapu 0 znalezionych jako osobne powtarzane wzory, liczone osobno dla prawdziwych grafów (LFM2.5, LFM3) i dla sztucznych (K2, Nanbeige); łatwe sztuczne grafy nie mogą zawyżyć wyniku,
- uwaga pełna i w oknie albo rozdzielone, albo jawnie zgłoszone jako jedna funkcja z innym argumentem,
- wspólne wagi Nanbeige zgłoszone poprawnie,
- wszystkie obecne testy bez zmian.

Koszt: laptop, około dnia. PR dopiero po zgodzie.

### Etap 1b. Osobne propozycje, każda za osobną zgodą

1. **Zapis funkcji w kodzie `multi`.** Potrzebna mapa etykiet węzłów, bo `@` jest zabronione w funkcji (`multi.py:500`), a ONNX ma być nadal identyczny co do bajtu.
2. **Pętla dla wspólnych wag.** Musi się rozwijać do tych samych 44 wejść i wyjść KV.
3. **Plik nazw w wersji 2.** Dokładny podpis zostaje jako jedyne, co nadaje nazwę. Nowy „klucz rodziny” obejmuje:
   - liczbę osi,
   - równości wymiarów,
   - małe stałe liczbowe, na przykład liczbę grup normy.

   Klucz rodziny tylko podpowiada nazwę w szablonie dla nowego rozmiaru, za potwierdzeniem.
   Próba negatywna: zwykła norma i norma na dwóch połówkach nie mogą dostać tej samej podpowiedzi.

### Etap 2. Jedna prawdziwa warstwa w laptopie (wagi LFM2.5-230M, około 0,95 GB, wymaga zgody)

- Wycięta jedna warstwa filtra i jedna warstwa uwagi, wagi czytane z dysku bez kopii w pamięci.
- Porównanie oryginału z grafem po rozwinięciu `--lower-op`, ONNX Runtime CPU, 1 wątek.
- Pary: AIM(9) z ONNX(9) oraz AIM(8+1) z ONNX(8+1), razem ze stanem filtra i KV, nie tylko tokenem.
- Różnicę 9 wobec 8+1 mierzymy osobno na samym oryginale. Jeśli jest już tam, nie jest winą konwersji (Codex).

Próg: 0 różnic bitowych w obu parach.

### Etap 3. Nazwy na dwóch poziomach

**Nazwy budowy** (plik nazw, jedna nazwa dla wszystkich wywołań tej samej struktury).
Test nazw Codexa:
- 32 funkcje z prawdziwych grafów co najmniej 3 rodzin,
- słownik porównawczy zamrożony przed próbą,
- etykiety prawdy ustala ktoś inny niż ten, kto nadaje nazwy,
- próba wstępna na 8 funkcjach z 2 fałszywymi opisami,
- przed startem liczymy, czy 32 funkcje wystarczą do wyniku p<0,05 w dwustronnym teście par,
- próg co najmniej 26/32 i przewaga nad słownikiem,
- „nieznana” nie daje punktu, a fałszywe rozpoznania liczymy osobno.

Jeśli prawdziwych różnych funkcji jest mniej niż 32, test się nie odbywa i to zapisujemy.

**Notatki o egzemplarzach** (nowy format: podpis, numer wywołania, głowica lub kanał, SHA-256 wag, wynik testu).
Tu, a nie w nazwach budowy, mają sens kontrole z literatury: wagi losowe, zerowanie, nazwa z innej kategorii.
Pierwsze egzemplarze to filtry:
- czytnik fragmentu BF16 z safetensors (370 KB z LFM3-1.7B, wymaga zgody) i filtry 3-punktowe LFM2.5-230M z etapu 2,
- zestaw wzorów zamrożony przed próbą, z liczbą dopasowywanych parametrów,
- „1%” znaczy: norma różnicy przez normę filtra; filtry zerowe liczone osobno,
- tło: ten sam pomiar na filtrach losowych i z przestawionymi punktami,
- próg: co najmniej 5 razy więcej trafień niż w tle i co najmniej 1% kanałów; gdy tło da 0 trafień: co najmniej 1% kanałów i test dokładny względem poziomu 0,2% z p < 0,001 (Antigravity),
- sprawdzenie działania na LFM2.5-230M: dopasowane filtry zastąpione wzorem, strata ≤ 0,01 nat na tekście wybranym przed próbą.

Dla porównania: w Qwen3.5-2B w 1% od wzoru było tylko 0,62% filtrów 4-punktowych.
Niepowodzenie obala ten zestaw wzorów i ten próg, a nie istnienie prostych nazw w ogóle.

`aim gguf discover` się tu nie nada bez zmian: bierze tylko GGUF F32 o kształcie [4, N].

### Etap 4. K2 w chmurze (wymaga zgody na chmurę i pobrania; 0.9B 2,2 GB, 3.7B 10,1 GB na punkt kontrolny)

- Graf `multi` budowany wprost z `config.json`, z wagami wskazanymi jako zakresy w plikach safetensors.
  Bez eksportu, bez uruchamiania kodu producenta.
  Wynik porównany z llama.cpp na oficjalnym GGUF BF16.
- Trwałość funkcji (pomysł 1 Antigravity):
  - 1 warstwa, 4 głowice wybrane tylko na wcześniejszym punkcie, zanim zajrzymy do późniejszego, 2 punkty kontrolne, 32 krótkie teksty,
  - wzorce uwagi r ≥ 0,95,
  - zamiennik dopasowany na wcześniejszym punkcie daje ≤ +0,01 nat względem bazy na obu i jest lepszy od kontroli; sama wygrana z kontrolą nie wystarcza (przypadek B 20/2 z hybrydy).

  Uwaga: podpisy budowy są z definicji takie same we wszystkich punktach kontrolnych, bo różnią się tylko wagi.
  Dlatego testy dotyczą działania, nie podpisów.
- Przyczynowość (Codex): 12 par, kontrola obcą głowicą, jedna hipoteza zamrożona przed startem, próg ≥ 10/12, potem osobna próba przed nadaniem nazwy.
  Obecność fragmentu w opublikowanym zbiorze nie dowodzi, że był w treningu.
- Reguła ogólna czy pamięć faktów (pomysł 5 Antigravity): 20 par „wycinek z korpusu / syntetyczny odpowiednik”.
  Zamiennik uznajemy za ogólny tylko przy podobnej stracie na obu.

### Później, osobno

- D1: same bity na laptopie i w chmurze.
- Pomijanie drugiego przejścia Nanbeige przy małej zmianie stanu (pomysł 2 Antigravity).
- Pomijanie głowic LFM3 przy małej bramce (pomysł 3 Antigravity).

To próby oszczędzania liczenia, a nie nazw. Każda wymaga własnego progu straty.

## 5. Czego nie robić

- Uczyć modelu nazywania na 16 etykietach.
- Szukać całych algorytmów po podobieństwie wag.
- Podmieniać naraz dużej części głowic.
- Pobierać całych danych K2.
- Uruchamiać 3.7B na laptopie.
- Dawać małym modelom samodzielnego nazywania (SmolLM2: poziom losowy).
- Liczyć na dużą bezstratną kompresję gęstych wag.
- Podnosić limitu 64 MiB zwykłego `net`.
- Traktować D1 albo D2 jako zrozumienia modelu.

## 6. Zgody

- Etap 0: pobranie dwóch plików grafów, razem około 400 KB.
- Etapy 1a i 1b: bez pobierania. PR każdy osobno po zgodzie.
- Etap 2: wagi LFM2.5-230M, około 0,95 GB.
- Etap 3: fragment 370 KB z LFM3-1.7B.
- Etap 4: chmura i wagi K2.
