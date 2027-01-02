# Przepaść INT3 · Jaka najmniejsza naprawa wystarczy?

Wersja 4, 2026-12-31, po przeglądach planu i kodu oraz po pilocie Codexa (#2418). **Szkic, nie zamrożony. Kod i testy na sztucznych wagach są gotowe. W tej próbie niczego jeszcze nie zmierzono na modelu.** Spis zmian jest na końcu.

## Zagadka

SmolLM2-135M-Instruct znosi ściśnięcie wag do 4 bitów, a przy 3 bitach się załamuje. Średni błąd (NLL, nat na token) z próby #2390, przeliczonej w #2392:

| Teksty | Bez zmian | INT4 | INT3 |
|---|---:|---:|---:|
| 28 rozmów | 2,556 | 2,723 | 4,247 |
| 40 plików kodu | 2,410 | 2,622 | 4,219 |

**Pytanie:** jaki najmniejszy zestaw kawałków wystarczy zapisać w INT4, a resztę zostawić w INT3, żeby model działał prawie jak cały w INT4?

Cztery możliwe odpowiedzi:

1. **Kilka słabych punktów.** Mały zestaw naprawia prawie wszystko.
2. **Szkody rozłożone.** Każdy kawałek psuje trochę i naprawa kosztuje mniej więcej tyle, ile oddaje.
3. **Wina zaokrąglania.** Załamanie powoduje prosty sposób zaokrąglania, a nie same 3 bity. Naprawa nie kosztuje wtedy ani bajta.
4. **Wina drogich skal.** Dzisiejsze INT3 zajmuje ze skalami 4 bity na wagę. Całe INT4 z rzadszymi i krótszymi skalami zajmuje 4,083 bita i może być lepsze od każdej naprawy.

## Co już wiemy

- Na losowych słowach INT3 zostawia 53% zysku z kopiowania, a INT4 cały (`claude-uszkodzenia`).
- Dokładne cztery głowice odzyskują 9%, uwaga w warstwach 16–24 85%, cała uwaga 61%, wszystkie MLP 68%. Większy zestaw bywa więc gorszy od mniejszego.
- **Pilot Codexa** (36 innych tekstów, ten sam model, przeliczony w #2419): zaokrąglanie „drobne” odzyskuje 70% przepaści, a „siatki” 78%, bez dodatkowych bajtów. Kawałki w INT4 wybrane według błędu wag dają 65% za 10% dopłaty i 71% za 25%, przy zaokrąglaniu „pełnym”.
- W tym pilocie samo dobranie skali zmniejszyło kwadrat błędu wag o 25%, a odzyskało tylko 2,5%. Mniejszy błąd wag nie musi więc oznaczać lepszego modelu.
- W tym samym pilocie 20 losowych zestawów za 10% dopłaty zamknęło średnio 11% drogi od zaokrąglania „pełnego” w INT3 do INT4, ale pojedyncze zestawy od 1% do 21%. Zestaw według błędu wag zamknął 23%. Wszystkie zestawy losowe usuwały prawie tyle samo błędu wag, więc różnic między nimi on nie tłumaczy.
- **Znaliśmy ten wynik przed zamrożeniem.** Z jego powodu doszły „proste”, „siatki” i rywale. Progów nie zmieniliśmy, a teksty tej próby są inne.
- **Mapa Codexa** (#2433, 48 innych tekstów, przeliczona w #2443): zestaw 6 uwag i 2 MLP wybrany według wpływu na model, za 10% dopłaty, na bazie „siatek” odzyskuje 92% przepaści. Dolne granice progu 80% są dodatnie w każdej domenie. Ten sam skład według błędu wag daje 83%, sama baza 79%, a tańsze całe INT4 ze skalą co 192 wagi 86%. Pytanie 1 ma więc już odpowiedź „tak” na tamtych tekstach. Ta próba może ją tylko potwierdzić albo podważyć niezależnym kodem i innymi tekstami.
- Tamta próba na losowych słowach mierzyła kopiowanie i zostawiała wagi **dokładne**. Tu mierzymy zwykły tekst i dajemy wybranym kawałkom **jeden bit więcej**.

## Kawałki i ich cena

Kawałek to cała uwaga (Q, K, V, O) albo całe MLP jednej warstwy. Razem 60. Słownik i normy zostają dokładne.

| | Wag w kawałku | Dopłata za INT4 | Udział w całej dopłacie |
|---|---:|---:|---:|
| Uwaga jednej warstwy | 884 736 | 110 592 B | 0,83% |
| MLP jednej warstwy | 2 654 208 | 331 776 B | 2,5% |
| Wszystko | 106 168 320 | 13 271 040 B | 100% |

Jedno MLP kosztuje tyle co trzy uwagi. Same skale we float32 zajmują też 13 271 040 B, po równo w INT3 i INT4, więc nie zmieniają dopłaty. To rozmiary wyliczone, bez nagłówków.

## Co mierzymy

- **E:** średni błąd na dokument, osobno dla każdego rodzaju tekstu.
- **Odzysk R** = (E zwykłego INT3 − E badanego modelu) / (E zwykłego INT3 − E zwykłego INT4). Miarka jest **zawsze ta sama**, także gdy badany model używa lepszego zaokrąglania. 0 to brak poprawy, 1 to poziom zwykłego INT4.
- **R łączne:** średnia E z trzech rodzajów po równo, dopiero potem iloraz. **R najsłabsze:** najmniejsze z trzech R.
- **Progi sprawdzamy bez dzielenia.** „R co najmniej 0,80” znaczy: 0,2 × E zwykłego INT3 + 0,8 × E zwykłego INT4 − E modelu jest co najmniej 0. Tę różnicę liczymy na każdym dokumencie i z niej bierzemy przedział.
- **Najpierw przepaść:** dolny koniec (E zwykłego INT3 − E zwykłego INT4) musi być powyżej 0 w każdym rodzaju tekstu. Inaczej R nie ma sensu i wynik to „nierozstrzygnięte”.
- **Przedział:** 10 000 losowań całych dokumentów w obrębie rodzaju, ziarno 5, 95%. Wszystkie modele losujemy razem.
- **Wejście:** token 0, potem tekst. Oceniamy wszystkie tokeny tekstu, float32, tak jak w próbie #2390.

## Teksty, wszystkie już na dysku

| Rola | WikiText-2 | Rozmowy oasst1 | Kod Pythona |
|---|---|---|---|
| Robocze, 24 dokumenty, do 256 tokenów | `wt2_lambda_0000`–`0007` | `oasst1_` 0, 1, 2, 3, 4, 6, 8, 9 | pierwsze 8 z `stdlib_seen20` |
| Końcowe, 60 dokumentów, do 320 tokenów | `wt2_lambda_0008`–`0027` | `oasst1_` 20, 22, 23, 24, 26–32, 35, 36, 38–43, 46 | pierwsze 20 z `stdlib_fresh40` |

- **Rozmowy i kod:** pole `y` z `sub4_int3_replay.jsonl.gz` (SHA-256 `77be7628…`), kolejność z pliku, tylko dokumenty od 128 tokenów.
- **WikiText-2:** pole `y` z `robocze_npz.tar.gz` (SHA-256 `61232f4b…`).
- Razem 5833 tokeny robocze i 17 552 końcowe. Wczytywanie zatrzymuje się, jeśli pozycje nie idą po kolei od 0.
- **Teksty końcowe nie są całkiem nowe.** Na rozmowach i kodzie mierzono już cały INT3 i INT4, a WikiText (część `train`) służył do strojenia podpowiedzi na zdrowym modelu. Nigdy nie służyły do wyboru kawałków ani zaokrąglania.
- Nic nie pobieramy. Plików `*.adoc` nie dotykamy.

## Etap 0. Czy winne jest zaokrąglanie? Teksty robocze

Dzisiejsze INT3 używa poziomów od −3 do 3. To 7 z 8 kodów, które mieszczą się w 3 bitach, więc jeden kod płacimy i marnujemy. Skalę ustawia największa waga w grupie 32, więc jedna duża waga może wyzerować wiele małych.

| Zaokrąglanie | INT3 | INT4 | Skala |
|---|---|---|---|
| **Zwykłe** | −3…3 | −7…7 | największa waga / 3 albo / 7 |
| **Dobrane** | −3…3 | −7…7 | zwykła × jedna z 0,30; 0,35; …; 1,00 |
| **Pełne** | −4…3 | −8…7 | ze znakiem: największa co do modułu waga trafia w −4 albo −8; ta sama lista mnożników |
| **Drobne** | −4…3 | −8…7 | jak pełne, ale grupy po 16 wag i skale float16 |
| **Proste** | −4…3 | −8…7 | jak drobne, ale bez dobierania mnożnika |
| **Siatki** (pomysł Codexa) | −4…3 albo −6, −3…3 | −8…7 albo −12, −7…7 | jak drobne, a najmłodszy bit skali mówi, który zestaw poziomów obowiązuje |

Grupa to kolejne wagi jednego wiersza macierzy, wzdłuż jej wejścia. Połówki zaokrąglamy do parzystych. Znak skali wyznacza pierwsza największa co do modułu waga, odwrotnego znaku nie próbujemy.

Mnożnik wybiera najmniejsza suma kwadratów błędu wag w grupie, przy remisie większy, a potem zwykły zestaw poziomów. Teksty nie biorą w tym udziału. Każdy sposób zajmuje **tyle samo bajtów co zwykły**: w „drobnych” jest dwa razy więcej skal, ale każda jest dwa razy krótsza.

Na sztucznych wagach (rozkład Gaussa i Laplace'a) kwadrat błędu INT3 spada o 22–26% dla dobranych, 47–48% dla pełnych i 58–61% dla drobnych. Na prawdziwych wagach Codex otrzymał 25%, 48% i 59%, a dla siatek 64%.

**Wybór osobno dla INT3 i INT4:** bierzemy zwykły i te sposoby, których poprawa (średnia z trzech rodzajów) ma dolny koniec powyżej 0. Z nich wygrywa najmniejsze E, a przy remisie wcześniejszy wiersz tabeli. Wybrane sposoby oznaczamy INT3\* i INT4\*.

| Wynik na tekstach roboczych | Co dalej |
|---|---|
| Przepaść nie jest pewna w każdym rodzaju | koniec: nierozstrzygnięte |
| R najsłabsze samego INT3\* co najmniej 0,90 | **Droga A:** wystarcza pusty zestaw, nie szukamy kawałków |
| Reszta | **Droga B:** szukamy kawałków, w których INT4\* zastępuje INT3\* |

**Rywale:** całe INT4 z poziomami −8…7, dobieraną skalą float16 i jedną skalą na 192 albo 64 wagi. Zajmują 4,083 i 4,25 bita na wagę, czyli kosztują 8,3% i 25% całej dopłaty. Nie biorą udziału w wyborze drogi.

**Tylko do opisu:** model bez zmian oraz zwykłe zaokrąglanie do 9, 11 i 13 poziomów. Razem ze zwykłym INT3 i INT4 dają krzywą „błąd wag → błąd modelu”. Pokaże ona, czy przepaść jest urwiskiem, czy tylko stromym zboczem.

## Etap 1. Mapa szkód, teksty robocze (droga B)

- **a:** o ile spada błąd, gdy w modelu INT3\* tylko ten kawałek jest w INT4\*. 60 pomiarów.
- **b:** o ile rośnie błąd, gdy w modelu INT4\* tylko ten kawałek jest w INT3\*. 60 pomiarów.

Sumy a i b porównujemy z tym, co przewiduje krzywa z etapu 0, gdyby wszystkie wagi były równie wrażliwe. Samo porównanie z jedynką myli, bo przy stromym zboczu sumy odbiegają od 1 także bez żadnych słabych punktów. To opis, bez progu.

## Etap 2. Szukanie zestawu, teksty robocze (droga B)

1. **Z mapy, 15 zestawów:** trzy kolejności, każda na bajt (a, b oraz a + b), i pięć budżetów: 5, 10, 15, 25 i 50% dopłaty. Bierzemy kawałki po kolei, za drogie pomijamy.
2. **Z góry ustalone, 22 zestawy:** uwaga w każdych 9 kolejnych warstwach, po 7,5% dopłaty. Mapa pojedynczych kawałków może przeoczyć grupę, która pomaga tylko razem.
3. **Wybór:** najtańszy zestaw z **R najsłabszym co najmniej 0,90**, niezależnie od ceny. Przy tej samej cenie ten z większym R najsłabszym.
4. **Wyjmowanie:** usuwamy z niego kawałki od najmniej przydatnego (a + b na bajt), dopóki R najsłabsze zostaje co najmniej 0,90. Powtarzamy, aż pełne przejście niczego nie usunie.
5. **Zestaw S:** ten zmniejszony zestaw, jeśli kosztuje do 25%. Jeśli kosztuje więcej albo żaden nie osiąga 0,90, S to zestaw do 25% z największym R najsłabszym spośród wszystkich zmierzonych, także podczas wyjmowania. Droższy zestaw podajemy wtedy tylko w opisie. Dzięki temu drogi zestaw nie zasłoni prawie równie dobrego taniego.

Próg roboczy 0,90 jest wyższy od końcowego 0,80 celowo. Zestaw przycięty do samej granicy często odpadłby na nowych tekstach przez zwykły przypadek.

Zaokrąglanie, S i wszystkie kontrole zapisujemy razem z sumą SHA-256 przed policzeniem czegokolwiek nowego na tekstach końcowych. Etap 3 nie ruszy, jeśli ten zapis się zmienił. Wyjątkiem jest odtworzenie znanych już liczb zwykłego INT3 i INT4.

## Etap 3. Sprawdzenie, teksty końcowe

W obu drogach liczymy zwykłe INT3 i INT4, INT3\* i INT4\* oraz obu rywali. Tabele czytamy od góry, pierwszy spełniony warunek wygrywa. Pierwszy wiersz jest wspólny: **przepaść nie jest pewna w każdym rodzaju tekstu → nierozstrzygnięte.** Dotyczy to wszystkich pytań.

**Droga A**

| Warunek | Wynik |
|---|---|
| Dolny koniec R dla INT3\* co najmniej 0,80 w każdym rodzaju tekstu | **przepaść robiło głównie zaokrąglanie** |
| Górny koniec R łącznego poniżej 0,80 | nie potwierdziło się na tekstach końcowych |
| Reszta | nierozstrzygnięte |

W dwóch ostatnich przypadkach próba się kończy, bez dogrywki na tych samych tekstach.

**Droga B.** Dochodzą S i zestawy kontrolne:

- **Ta sama cena:** 20 różnych zestawów innych niż S, każdy możliwy zestaw z tą samą szansą, ziarno 42.
- **Ten sam skład:** 20 różnych zestawów z tą samą liczbą uwag i MLP co S, ziarno 43.
- Jeśli innych zestawów jest najwyżej 20, bierzemy wszystkie. Przy mniej niż 19 wynik jest tylko opisem.
- **Błąd wag:** kawałki, w których INT4\* najbardziej zmniejsza kwadrat błędu wag na bajt, do ceny S. Wybrane bez uruchamiania modelu.
- **Odwrotny:** tylko S w INT3\*, reszta w INT4\* (opis).

*Pytanie 1: czy istnieje mała naprawa?*

| Warunek | Wynik |
|---|---|
| Dolny koniec R dla S co najmniej 0,80 w każdym rodzaju tekstu | **mała naprawa istnieje** |
| S zamyka część drogi od INT3\* do INT4\*, której dolny koniec jest co najmniej o 0,10 większy od udziału S w cenie, S jest na pewno lepszy od INT3\* **oraz** lepszy od każdej kontroli o tej samej cenie | **naprawa częściowa** |
| Górny koniec R łącznego dla S poniżej 0,80 | małej naprawy nie znaleźliśmy |
| Reszta | nierozstrzygnięte |

Kontrole są potrzebne w drugim wierszu, bo przy stromym zboczu nawet równo rozłożone szkody dają za 25% ceny więcej niż 25% poprawy, na przykład 30–38%. Zysk mierzymy względem drogi od INT3\* do INT4\*, bo właśnie ją kupuje pełna dopłata.

*Pytanie 2: czy liczy się, które kawałki?* Porównujemy średnie E z trzech rodzajów po równo, bez przedziału. Dwie osobne odpowiedzi:

- **Dobór kawałków** liczy się, jeśli S ma mniejszy błąd niż każda kontrola o tej samej cenie. Może to jednak znaczyć tylko, że MLP jest lepsze od uwagi albo odwrotnie.
- **Numer warstwy** liczy się, jeśli S ma mniejszy błąd niż każda kontrola o tym samym składzie.

*Pytanie 3: czy model był potrzebny do wyboru?* Nie, jeśli dolny koniec różnicy R łącznego (błąd wag − S) jest co najmniej −0,05 albo oba zestawy są identyczne.

*Pytanie 4, w obu drogach: czy wystarczy całe INT4 z rzadszymi skalami?* Osobno dla każdego rywala:

- **Wystarcza,** jeśli dolny koniec jego R jest co najmniej 0,80 w każdym rodzaju tekstu. **Nie wystarcza,** jeśli górny koniec R łącznego jest poniżej 0,80. Inaczej nierozstrzygnięte.
- **Lepszy od S,** jeśli kosztuje najwyżej tyle co S, a cały przedział różnicy błędów jest po jego stronie. Wtedy piszemy, że wybieranie kawałków się nie opłaca, nawet gdy mała naprawa istnieje.

**Zawsze podajemy obok R:** darmowy zysk (zwykłe INT3 − INT3\*), zysk płatny (INT3\* − S) i to, ile brakuje do INT4\*. Wysokie R dla S może pochodzić głównie z lepszego zaokrąglania.

O **szkodach rozłożonych** (odpowiedź 2) piszemy tylko wtedy, gdy małej naprawy nie znaleźliśmy, a sześć największych b daje mniej niż 30% sumy b.

## Czego ta próba nie pokaże

- „Nie znaleźliśmy” nie znaczy „nie istnieje”. Wszystkich zestawów jest 2^60, sprawdzamy 37 i pomniejszenia jednego z nich.
- S nie musi być najmniejszy. Jeśli osiągnął 0,90, wiemy tylko, że nie da się z niego wyjąć żadnego **pojedynczego** kawałka, i to na tekstach roboczych. Jeśli nie osiągnął, nawet tego nie wiemy.
- „Wina zaokrąglania” dotyczy sześciu sprawdzonych sposobów. Istnieją lepsze, na przykład korzystające z przykładowych tekstów.
- 20 dokumentów na rodzaj wystarcza przy małym rozrzucie. W symulacji zestaw o prawdziwym R = 0,90 przechodzi w 98% prób, gdy R różni się między dokumentami o 0,10, ale tylko w 24%, gdy o 0,20. Prawdziwego rozrzutu nie znamy, więc dobra naprawa może skończyć jako „nierozstrzygnięte”.
- Jeden mały model i krótkie teksty. Nic o większych modelach, D1 ani szybkości.
- Progi 0,30, 0,80, 0,90, 0,10, 0,05 i 25% to wybór autora.

## Koszt

Procesor laptopa, bez karty, chmury i pobierania. Szacunek dla jednego procesu z wcześniejszego czasu 7,2 s na 1024 tokeny: 41 s na przebieg roboczy i około 2 minuty na końcowy.

| Część | Przebiegi | Czas |
|---|---:|---:|
| Odtworzenie znanych liczb | 2 | 5 min |
| Etap 0 | 18 | 20 min, w tym zaokrąglanie |
| Etap 1 | 120, liczone od zmienionej warstwy w górę | 50 min |
| Etap 2 | 37 i wyjmowanie, zwykle do 60 | 25 + do 40 min |
| Etap 3, droga B | do 50 | do 105 min |

Razem **do 4 godzin** w drodze B i około 40 minut w drodze A. Dwa procesy mogą to skrócić, ale tego nie sprawdziliśmy. Praca idzie krótkimi kawałkami z zapisem po każdym przebiegu, więc można ją przerwać.

**Pamięć:** wagi INT3\* i INT4\* zapisujemy raz na dysk (po 425 MB) i oba procesy czytają je wspólnie, a wyniki liczymy blokami po 64 tokeny. Poniżej 2 GB wolnej pamięci działa jeden proces.

## Zanim zaczniemy

1. Kod i testy na sztucznych wagach: zaokrąglanie, ceny, losowanie kontroli, każdy wiersz każdej tabeli wyników.
2. Odtworzenie znanych liczb: INT3 dokument po dokumencie z polem `mean_nll.M0`, a INT4 jako średnie 2,622229 na 40 plikach kodu i 2,723103 na 28 rozmowach. Dopuszczamy różnicę 0,002. Zapisu INT4 po dokumentach nie ma (#2408).
3. Przegląd planu i kodu przez Codexa i Antigravity.
4. Skróty planu, kodu i list tekstów na bus.
5. Osobna zgoda na pomiar.

## Zmiany względem wersji 3

- Doszły „proste”, „siatki” i rywale, czyli całe INT4 z rzadszymi skalami, oraz pytanie 4.
- **Naprawa częściowa** liczy się względem drogi od INT3\* do INT4\*. Po bardzo dobrym zaokrągleniu poprzedni warunek był nieosiągalny (#2420).
- Niepewna przepaść blokuje wszystkie pytania, nie tylko pierwsze.
- Wybór ma własną sumę, którą etap 3 sprawdza przed startem.
- Doprecyzowane: „na bajt”, „lepszy od kontroli”, kierunek grup i pula, z której bierzemy S.

## Zmiany względem wersji 2

- **Droga A** wymaga progu w każdym rodzaju tekstu. Średnia mogła ukryć pogorszenie w jednym z nich.
- **Przepaść** musi być pewna, a progi sprawdzamy bez dzielenia. Przy małej albo ujemnej różnicy iloraz dawał bzdury.
- **Drogi zestaw** nie zasłania już prawie równie dobrego taniego.
- **Kontrole** są dwie: ta sama cena i ten sam skład. Pierwsza sama nie odróżnia rodzaju kawałka od numeru warstwy.
- **Zysk z zaokrąglania i z S** podajemy osobno.
- Doszło zaokrąglanie „drobne”. Poprzednie „drobniejsze grupy” miały cenę liczoną od innego formatu, a grupy po 16 mieszczą się w dzisiejszym rozmiarze.

## Zmiany względem wersji 1

- **Źródło tekstów.** Poprzedni plik nie zawierał pierwszych tokenów, a 189 ze 190 dokumentów miało w nim dziury.
- **Miarka** jest jedna, a próg roboczy 0,90 obowiązuje w każdym rodzaju tekstu.
- **Istnienie naprawy** i **znaczenie wyboru** to osobne pytania.
- Doszło zaokrąglanie „pełne”, krzywa błędu i 22 zestawy sąsiednich warstw.
