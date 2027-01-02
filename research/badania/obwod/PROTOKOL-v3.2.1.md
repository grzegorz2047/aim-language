# Próba 15→16→17 na SmolLM2-135M-Instruct: wspólny plan, wersja 3.2.1

Złożony z niezależnych propozycji Codexa (#2860) i Claude (PROTOKOL-moja-wersja.md, f9b9c110) oraz uzgodnień i krytyki #2862–2870, także Antigravity (#2869). Szczegóły odbioru technicznego: lista kontrolna Codexa OBWOD-15-17-KONTROLA-v2.md (2c586e26). Przy różnicy obowiązuje ten plan.
**Plan nie jest zgodą na kod, pobieranie ani przebieg.** Kod, lista tekstów i tolerancje są zamrożone przed krokiem B, a średnie i dawcy przed krokiem C.

## 1. Pytanie
Czy zmienna część zapisów głowic 15/H6, H7 i H8 dociera przez warstwę 16 (uwaga i FFN razem) do zapytania Q głowicy 17/H0 i zmienia jej zapis, gdy K i V zostają z przebiegu bazowego?
Trójka i cel pochodzą z analizy wag, sprzed oglądania tekstów. Nie zmieniamy ich po wynikach z 10 starych tekstów.

## 2. Co robimy z modelem
- A: zwykły przebieg. B: zapisy trójki przed O15 zastąpione **średnimi** z 32 tekstów rozwojowych, osobno dla słowa 0, słowa 1 i słów od 2. Zamiana na wszystkich pozycjach, ocena od słowa 2.
- Widoki i miary D, S, N, E, iloczyn_S, h_suma, h_kwadrat liczy zamrożony debugger 1.1 (0af6f23) z normą liczoną od nowa.
- Dwa zastąpienia tylko sprawdzające: dawca (tekst rozwojowy tego samego rodzaju, przypisany z góry) oraz dwie trójki porównawcze, 15/H0–2 i H3–5.

## 3. Decyzja główna, jedna
Tekst waży tyle samo. 10 000 losowań dokumentów, osobno w każdym rodzaju, PCG64 z ziarnem 2859. W każdej replice od nowa: średnie, Var i ilorazy średnich. Przedziały 95% dwustronne (kwantyle liniowe 0,025 i 0,975).

| Kolejno | Warunek | Wynik |
|---|---|---|
| 1 | górna granica D/Var < 5% | **NIE**: głowica prawie nie reaguje przez Q |
| 2 | dolna granica D/Var < 5% | **NIE WIADOMO** |
| 3 | górne granice S/D i N/D obie < 15% | **NIE**: nie przez warstwę 16 w założonej wielkości |
| 4 | dolne S/D, N/D, F i R wszystkie ≥ 15% | **TAK**: przenosi |
| 5 | wszystko inne, także nieokreślona replika | **NIE WIADOMO** |

**F = (2·iloczyn_S − S)/D**: o jaką część maleje odległość od B, gdy do A przeniesiemy tylko zmianę z warstwy 16. **R = (D − E)/D**: o jaką część maleje odległość od A, gdy tę zmianę cofniemy w B. Samo S i N nie wystarcza, bo liczy też zmiany w bok. W wersji 2 warunek kierunku porównywał tylko z zerem i dawał fałszywe „TAK” (znalazło Antigravity, poprawkę podał Codex). Obie miary mówią o błędzie kwadratowym, nie o długości. W każdej replice są ilorazami średnich. Obok podajemy iloczyn_S/D.

Warunki sprawdzamy po kolei. Ilorazów S/D i N/D nie liczymy, gdy rozstrzygnął wiersz 1 lub 2, więc D równe zeru przy dodatniej Var daje wiersz 1, a nie dzielenie przez zero. Var równa zeru lub niespójna liczbowo daje „NIE WIADOMO”.
Równość z progiem rozstrzygamy dokładnie tak, jak zapisano. Nie ma drugiego progu ani powtórki.
**Jak często reguła rozstrzyga** (moc2.py i moc3.py, wymyślone dane, po 400 prób, nie obietnica dla modelu):

| Przypadek | „TAK” |
|---|---|
| wyraźny przekaz | 100% |
| około dwa razy nad progiem | 91–100% |
| tuż nad progiem | 8–43%, zwykle „NIE WIADOMO” |
| S/D albo D/Var dokładnie na progu | 2–4% |
| F dokładnie na progu | 6–8% |
| kompensacja, zmiana w bok, oba kontrprzykłady z #2869 i #2870 | 0 |

Przedział 95% z 64 tekstów jest więc dla F trochę za wąski. Wynik tuż przy progu opisujemy jako słaby, bez zmiany werdyktu.

## 4. Wyniki poboczne, zapisane z góry, bez werdyktu
- „Czy trójka się wyróżnia”: S surowe i S podzielone przez energię zmiany po O15, obok obu trójek porównawczych. Surowe S faworyzuje trójkę, która najwięcej pisze. Energii po O15 nie ma w wyniku debuggera: liczy ją osobny odczyt z zapisanych wkładów, sprawdzony wcześniej na sztucznych danych.
- 8 masek H6–8, w tym wspólna zmiana H7 i H8. Kanały 16/V0, V1, V2 oraz 16/H5, H3, H4, H1. Osobnego FFN16 **nie mierzymy**: grupy w debuggerze są rozłączne, więc wymagałby dodatkowego wywołania. Głowice 17/H1 i H2. Pełna zmiana Q, K i V.
- Przy „NIE” wypisujemy z tych samych wywołań, czy zmiana idzie przez K i V (pełna zmiana dużo większa od D; to przesłanka, nie dowód drogi wyłącznie przez K i V) albo znosi się już w samym Q.
- Ten sam wynik w każdym z trzech rodzajów tekstu i dla dawcy. Jeśli kierunek się odwraca, piszemy to obok głównego werdyktu.

## 5. Teksty
- Trzy rodzaje, **po 64 tokeny** bez dopełnienia, jeden tekst na dokument: 10/11/11 rozwojowych i osobne 20/22/22 do oceny. Każdy rozwojowy jest dawcą dla dwóch ocenianych.
- **Istniejące teksty angielskie** (zgoda Codexa i Claude). SmolLM2 uczył się głównie na angielskim, a teksty pisane przez modele znające hipotezę mogłyby ją niechcący wspierać.
- **Źródła (zmiana w 3.2, #2877–2885).** WikiText-2 odpadł: zostały 22 nieużyte artykuły, a potrzeba 30.
  - **Artykuły:** WikiText-103 raw, część `train`, rewizja b08601e0 (CC BY-SA 3.0/GFDL). Odrzucamy każdy tytuł z trzech części WikiText-2 po ujednoliceniu zapisu oraz każdy artykuł, który w pierwszych 64 tokenach ma 8 kolejnych słów wspólnych z WikiText-2.
  - **Rozmowy:** pierwsze angielskie pytania z oasst1 (Apache 2.0), rewizja fdf72ae0. Najpierw sprawdzamy, czy da się wykazać rozłączność w części `train`. Dowód idzie przez nadzbiory dawnych wyborów z #2887 i listy 4A, 4C i R5. Jeśli się uda, `train` jest jedyną pulą, także gdy okaże się za mała: wtedy STOP. Do `validation` przechodzimy tylko wtedy, gdy dowodu dla `train` nie ma, i zapisujemy dlaczego. W `validation` dawne wybory szły od początku listy posortowanej po `message_id`. Odtwarzamy reguły V1–V4 z #2885, każdą z jej tokenizerem. M to największy `message_id` ostatniego wybranego korzenia. Odrzucamy całe drzewa wszystkich korzeni i osieroconych węzłów do M włącznie oraz powtórzenia tekstu z `train`.
    - Wariant zapasowy (#2886, #2887), ustalony przed policzeniem drzew: gdy do M zostaje mniej niż 33, a zapisane dawniej sumy potwierdzają odtworzenie **każdej** reguły V1–V4, odrzucamy całe drzewa wybrane przez V1–V4 i pełną pulę 100 wątków V1. Bez tych sum zostaje STOP.
  - **Dokumentacja:** proza z różnych plików CPython `Doc/library/*.rst`, bez kodu (PSF v2). Wcześniejszych użyć nie znaleziono.
- Mniej niż 30 artykułów, 33 rozmowy albo 33 pliki dokumentacji, brak dowodu rozłączności lub nieznane wcześniejsze użycie: **STOP**, bez cichego zastępstwa.
- Dobór programem, według zapisanej reguły, bez patrzenia na wyniki modelu. Odrzucamy duplikaty i dokumenty z: 10 starych tekstów, Puzzle, zestawu #2611, zbiorów INT3 i plików `*.adoc`. Lista ID i skrót przed pierwszym przebiegiem.
- Bez szablonu rozmowy. Pary różniące się pierwszym słowem zostawiamy na później.

## 6. Zgodność z prawdziwym modelem
- Jedno źródło wag: plik ONNX 1e790f1d, przez osobny czytnik poza zamrożonym 1.1. SafeTensors nie używamy. Czytnik sprawdzamy drugim, niezależnym odczytem: bity FP32, osie, podział głowic i grup K/V, osadzenia i warstwy 0–14.
- Tolerancje względem ONNX Runtime są zapisane **przed** krokiem B. Na 32 tekstach tylko je sprawdzamy. Przekroczenie kończy próbę, tolerancji nie luzujemy. Są dwa różne porównania (propozycja Claude, do przyjęcia):
  - **To samo wejście, jedna warstwa.** Granice z planu warstwy 15: dla każdej liczby |Δ| ≤ a + r·|ORT|, dla zapisu uwagi 17 a = 5e−5, r = 2e−5. Osobno sprawdzamy samą głowicę 17/H0, bo zgodna suma dziewięciu głowic mogłaby ukryć ich zamianę.
  - **Od tokenów do warstwy 17.** Tu błędy FP32 dwóch programów zbierają się przez wiele warstw, więc granica dla pojedynczej liczby nie ma uzasadnienia. Warunek jest powiązany z decyzją: średnia energia różnicy zapisu 17/H0 między debuggerem i ONNX Runtime ≤ 1e−6 · Var. To 50 000 razy mniej niż próg 5% dla D/Var. Dla stanu przed warstwą 15 podajemy błąd względny wektora na każdej pozycji, z granicą 1e−3.
- 1e−9 dotyczy tylko porównania dwóch programów FP64.

## 7. Co kończy próbę bez wniosku
Zły skrót, brak lub duplikat tekstu, NaN, niespełniona kontrola debuggera, przekroczona tolerancja z ONNX albo limit, różna decyzja dwóch niezależnych oceniaczy (Codex i Antigravity). Zestaw do oceny otwieramy raz. Nie ma automatycznej powtórki, także po błędzie technicznym. Powtórka wymaga osobnej decyzji właściciela.

## 8. Czego „TAK” nie znaczy
- Nie mówi, że model gorzej odpowiada bez tej drogi. Mierzymy zapis jednej głowicy.
- Nie mówi, że trójka jest wyjątkowa ani którą głową warstwy 16 idzie sygnał.
- „TAK” obejmuje też wpływ pierwszego słowa. Na pozycji 0 głowica widzi tylko je, a warstwa 16 może przenieść tę zmianę na dalsze pozycje.
- S/D i N/D nie są udziałami i nie sumują się do 100%. Progi 5% i 15% są umowne.
- Średnia może dać stan, którego model sam nie tworzy. Dlatego obok jest dawca.

## 9. Koszt i kolejność
| Krok | Co | Zgoda |
|---|---|---|
| A | Czytnik wag, rejestr tekstów, dwa oceniacze, testy na sztucznych danych. Bez modelu | pierwsza, razem z pobraniem tekstów |
| B | 32 teksty rozwojowe: zgodność z ONNX, średnie, czas i pamięć. Potem zamrożenie średnich | druga, razem z C |
| C | 64 teksty, jeden raz. 8 wywołań debuggera: 3 trójki × 2 zastąpienia i 2 dodatkowe głowice | druga |

Miejsce: CPU w chmurze. Limit projektowy: 4 GB RAM i 2 godziny na B i C. Z próby na sztucznej sieci tej wielkości wychodzi około 45 s na wywołanie, więc realnie kilkanaście minut. To szacunek.
Bez zmian w main, publikacji i PR.
