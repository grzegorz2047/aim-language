# Głowice 17/4 i 17/5 · Zasady zapisane przed pomiarem

Zapisane 31 grudnia 2026, **przed otwarciem nowych ciągów**. Po zamrożeniu nie zmieniamy progów, kodu ani ciągów.

**Stan w chwili zamrożenia: nowe ciągi nieotwarte.** Wynik opisze osobny plik `WYNIK-17.md`.

Zapis 17/4 oznacza warstwę 17 i głowicę 4, licząc od zera.

- **A** = 16/0.
- **B** = 17/3, 18/6 i 18/7.
- **H** = 17/4, 17/5 albo obie razem. Wszystkie trzy zestawy są równorzędne.

17/4 i 17/5 liczą się równolegle z 17/3 i przed warstwą 18. Nie mogą więc zareagować na wyłączenie B. Dlatego piszemy **„równoległa droga”**, a nie „zapas” ani „przejmuje”. Na brak 17/3 mogą zareagować już głowice warstwy 18, a na brak całego B dopiero warstwy od 19. Zgodnie ze zleceniem opisujemy tylko te od 19.

## Co już wiadomo

Pomysł wziął się z poprzedniego testu na ciągach o ziarnie 31. 17/4 wybrano po zobaczeniu tych liczb, więc tamten wynik niczego nie potwierdza.

| Co wyszło na ciągach o ziarnie 31 | 17/4 | 17/5 |
|---|---|---|
| dodatkowa szkoda bez B, średnia | 0,60 nata (46%) | 0,27 nata (21%) |
| to samo, zero | 0,77 nata | 0,60 nata |
| to samo, zero, po odjęciu szkody samej głowicy | 0,47 nata | 0,54 nata |
| dodatkowa szkoda bez A i B, średnia | −0,09 nata | −0,22 nata |

Prawdopodobne odpowiedzi na P1a i P2 dało się więc przewidzieć, zanim powstały progi. **P1a i P2 to sprawdzenie, czy wynik powtórzy się na nowych ciągach i przy drugim sposobie wyłączania.** Nowe są kontrola bez powtórki, dawcy, S i porównania parowane.

## Pytania

| | Pytanie | Werdykt |
|---|---|---|
| **P1a** | Czy H niesie kopiowanie obok B, gdy A działa? | tak, co najmniej słabo, nie, nierozstrzygnięte |
| **P1b** | Czy B i H razem szkodzą bardziej, niż wynika z dodania ich logitów? | tak, nie, odwrotnie, nierozstrzygnięte |
| **P2** | Czy to, co niesie H, zależy od A? | zależy, nie zależy, odwrotnie, nierozstrzygnięte |
| **Los bez A** | Czy wkład H znika, gdy A też jest wyłączone? | zostaje, znika, znika i brak H nawet pomaga, nierozstrzygnięte |
| **P3** | Które głowice od warstwy 19 zmieniają wkład w kopiowane słowo po wyłączeniu B? | tylko opis |

**P1 jest rozbite na dwie części, inaczej niż w zleceniu.** Zlecenie wskazywało jako główną miarę odchylenie od sumy logitów (niżej S). Ta miara nie odpowiada jednak na pytanie, czy H niesie kopiowanie. Droga całkowicie niezależna od B dodaje swoje logity zawsze tak samo. S wynosi wtedy dokładnie zero, choć bez H kopiowanie wyraźnie słabnie. Sprawdza to test na sztucznych liczbach. Dlatego:

- P1a opiera się na udziale w natach **i** na marginesie logitów. Margines nie ma krzywizny softmaxu, więc też chroni przed pomyleniem drogi z samym kształtem błędu.
- P1b używa S i mówi o współdziałaniu, a nie o samym istnieniu drogi.

**P2 też różni się od zlecenia.** Zlecenie wskazywało różnicę S i S bez A. Z tego samego powodu co wyżej werdykt opieramy na V: pytamy, czy zależy od A to, co H niesie. Różnicę S podajemy jako opis, bez werdyktu. Gdy oba wskazania się rozejdą, napiszemy to obok, a werdyktu nie zmienimy.

| P1a | P1b | Jak to nazwiemy |
|---|---|---|
| tak albo co najmniej słabo | nie | równoległa droga; współdziałanie z B mniejsze niż 0,10 nata |
| tak albo co najmniej słabo | tak | równoległa droga, której brak waży więcej, gdy nie ma B |
| tak albo co najmniej słabo | odwrotnie | równoległa droga, która częściowo pokrywa się z B |
| tak albo co najmniej słabo | nierozstrzygnięte | równoległa droga; współdziałania nie rozstrzygnięto |
| nie | dowolne | H nie jest wyraźną drogą kopiowania na tych ciągach |
| nierozstrzygnięte | dowolne | nie nazywamy H drogą ani jej nie wykluczamy |

## Ciągi

Każdy ciąg ma znak początku i 64 słowa. Mierzymy przewidywanie słów od 2. do 32. drugiej połowy.

- **Z powtórką:** 32 różne losowe słowa i te same 32 słowa jeszcze raz. Budowa jak poprzednio.
- **Bliźniak bez powtórki:** ta sama druga połowa, a w pierwszej 32 inne słowa. Mierzone słowa i ich sąsiedzi są więc identyczne. Brakuje tylko tego, co można skopiować.
- **Dawcy:** osobne ciągi bez powtórki, po jednym dla każdej pary bliźniaków.

| Co | Ziarna | Liczba |
|---|---|---|
| Robocze, do średnich | 1 i 35 | 32 pary |
| Znane, do próby kodu i mocy | 31 i 36, dawcy 37 i 38, przydział 39 | 64 pary |
| **Nowe** | 41 i 47, dawcy 43 i 44, przydział 45 | 256 par |

Znane ciągi nie wejdą do wyniku.

## Wyłączanie

1. **Średnia.** Wynik głowicy zastępuje średnia dla tej pozycji z ciągów roboczych. Dla powtórki jest to ta sama średnia co poprzednio, a dla bliźniaków średnia z ciągów bez powtórki. Inaczej wstawialibyśmy im ślad powtórki, której nie mają.
2. **Dawca.** Wynik tej samej głowicy z ciągu dawcy, z tego samego miejsca. Wszystkie wyłączone głowice biorą wynik od tego samego dawcy.

Każdy werdykt inny niż „nierozstrzygnięte” wymaga zgody obu sposobów. **Zero** liczymy tylko dla ciągów z powtórką i tylko jako opis.

## Miary

D to wzrost średniego błędu w natach. M to margines: logit właściwego słowa minus logit jednego konkurenta. Konkurent to najlepsze niewłaściwe słowo w danym miejscu w przebiegu bez zmian. Dalej się nie zmienia.

| Miara | Wzór |
|---|---|
| **U**, udział w natach | (D(B+H) − D(B)) / (D(A+B) − D(B)) |
| **V**, udział w marginesie | (M(B) − M(B+H)) / (M(B) − M(A+B)) |
| **S**, ponad sumę logitów | błąd po wyłączeniu B+H minus błąd z logitów z(B) + z(H) − z(bez zmian) |
| **V bez A** | (M(A+B) − M(A+B+H)) / (M(B) − M(A+B)) |
| **S bez A** | błąd po wyłączeniu A+B+H minus błąd z logitów z(A+B) + z(A+H) − z(A) |

**Każdą miarę liczymy na dwa sposoby: na samych powtórkach oraz jako różnicę „powtórka minus bliźniak”.** Przy U i V różnica jest w liczniku, a mianownik pochodzi z ciągów z powtórką. Warunek werdyktu musi zajść dla obu. Sama różnica nie wystarcza, bo mogłaby pochodzić wyłącznie z bliźniaków. Same powtórki też nie wystarczają, bo skutek mógłby nie mieć nic wspólnego z kopiowaniem.

O samych bliźniakach napiszemy jedno z trzech, zawsze na podstawie całego przedziału V i dla obu sposobów wyłączania:

- „blisko zera”, gdy przedział leży między −0,10 a 0,10,
- „H działa też poza kopiowaniem”, gdy cały leży od 0,10 w górę albo cały od −0,10 w dół, w tę samą stronę dla obu sposobów,
- „nierozstrzygnięte” w pozostałych przypadkach.

**S usuwa nieliniowość softmaxu, ale nie usuwa nieliniowości normalizacji i dalszych warstw.** Dodatni wynik nie dowodzi więc mechanizmu.

## Progi

Każdy warunek dotyczy obu sposobów wyłączania i obu liczeń: powtórek i różnicy.

| Werdykt | Warunek |
|---|---|
| P1a „tak” | dolny koniec U i V co najmniej 0,25 |
| P1a „co najmniej słabo” | dolny koniec U i V co najmniej 0,10, ale nie „tak” |
| P1a „nie” | górny koniec U i V poniżej 0,10 |
| P1b „tak” | dolny koniec S co najmniej 0,10 nata |
| P1b „odwrotnie” | górny koniec S co najwyżej −0,10 nata |
| P1b „nie” | cały przedział S między −0,10 a 0,10 nata |
| P2 „zależy” | dolny koniec V − V bez A co najmniej 0,10 i jest co tracić (niżej) |
| P2 „odwrotnie”, czyli bez A H niesie więcej | górny koniec V − V bez A co najwyżej −0,10 |
| P2 „nie zależy” | cały przedział V − V bez A między −0,10 a 0,10, a dolny koniec V bez A co najmniej 0,10 |
| Bez A „zostaje” | dolny koniec V bez A co najmniej 0,10 |
| Bez A „znika” | górny koniec V bez A poniżej 0,10, a V bez A poniżej jednej czwartej V, i jest co tracić |
| „…a brak H nawet pomaga” | „znika”, a górny koniec V bez A co najwyżej −0,10 |

- **„Nie”** znaczy: przy przedziale 99,77% efekt jest mniejszy od najmniejszego, który uznajemy za wart uwagi. Nie znaczy: efekt jest zerowy.
- **„Nierozstrzygnięte”** znaczy: przedział przecina próg albo sposoby wyłączania, miary lub liczenia się nie zgadzają. Taki wynik nie przemawia za żadną stroną.
- Gdy dolny koniec któregoś mianownika jest poniżej 0,3 nata (U) albo 0,3 logitu (V), P1a jest „nierozstrzygnięte”.
- P2 i los bez A sprawdzamy tylko wtedy, gdy P1a daje „tak” albo „co najmniej słabo”. Inaczej „nie dotyczy”.
- **„Jest co tracić”** dotyczy przewagi: o ile bez A i B margines na powtórkach jest większy niż u bliźniaków. Dla obu sposobów dolny koniec przewagi musi wynosić co najmniej 0,3 logitu. Dolny koniec różnicy „przewaga minus to, co H niesie przy działającym A” musi być powyżej zera. To, co niesie H, liczymy tutaj tylko jako „powtórka minus bliźniak”, tak samo jak przewagę. Bez tego warunku zerowy skutek H niczego by nie mówił. Gdy P2 odpada tylko przez ten warunek, program pisze „nierozstrzygnięte, bo nie wykazano, że bez A i B jest co tracić”.

**Skąd te liczby.**

- **0,25 i 0,10 dla U i V** to progi poprzedniego testu, ustalone, zanim ktokolwiek zobaczył liczby dla 17/4 i 17/5. Tam dotyczyły udziału w natach. V to ten sam udział liczony w logitach, więc dostaje te same progi. Jedna czwarta tego, co daje dołączenie A, to droga warta osobnego opisu. Poniżej jednej dziesiątej opis obwodu bez H traci niewiele.
- **0,10 dla V bez A i dla różnicy** to ta sama najmniejsza wielkość warta uwagi. Jedna czwarta V pilnuje, żeby słowem „znika” nie nazwać połowy małego efektu.
- **0,10 nata dla S** zmienia szansę właściwego słowa średnio o jedną dziesiątą. W poprzednim teście T3 miało próg 0,5 nata, bo szukało dużego zapasu. Tu pytamy, czy współdziałanie w ogóle warto opisywać.
- **0,3 w mianowniku** to liczba z poprzedniego testu, tam w natach, tu także w logitach. Gdy jest mniej do podziału, udział staje się niestabilny. Jedna dziesiąta z 0,3 to też tylko 0,03, za mało, żeby to opisywać.

## Porównanie z innymi głowicami

- **17/4 i 17/5 osobno:** z 17/0, 17/1, 17/2, 17/6, 17/7 i 17/8.
- **Para:** z 15 parami tej warstwy, w których nie ma ani 17/4, ani 17/5.

Porównanie jest parowane, na tych samych ciągach, po odjęciu bliźniaków. Dla P1a porównujemy margines, a dla P1b miarę S. Przy „odwrotnie” szukamy efektu mocniejszego w dół.

- **„Wyróżnia się”:** przedział różnicy leży powyżej zera dla każdego porównania i obu sposobów.
- **„Nie wyróżnia się”:** choć jedno porównanie ma dla obu sposobów cały przedział od zera w dół.
- **„Nie wykazano, że się wyróżnia”:** pozostałe przypadki.

To osobne zdanie obok werdyktu. „Tak” go nie wymaga, ale podajemy oba razem. Dla P1a podajemy je tylko przy „tak” i „co najmniej słabo”, a dla P1b tylko przy „tak” i „odwrotnie”. W pozostałych przypadkach piszemy „nie dotyczy”.

**Czy para daje więcej niż jedna głowica?** Porównujemy ją z samą 17/4 i z samą 17/5. „Daje więcej” tylko wtedy, gdy obie różnice marginesu leżą powyżej zera dla obu sposobów. Porównania z 12 parami, w których jest jedna z tych głowic, podajemy jako opis.

## Przedziały i liczba porównań

- 50 000 losowań całych ciągów ze zwracaniem, ziarno 46. Bliźniak, dawca i wszystkie zestawy jednego ciągu idą razem.
- Zdań do ogłoszenia jest **22**: dla każdego z trzech zestawów H siedem (P1a, P1b, P2, los bez A, dwa razy „wyróżnia się”, bliźniaki) i jedno o parze.
- Każde używa przedziału o poziomie **1 − 0,05/22, czyli 99,77%**. Łączna szansa choćby jednego fałszywego zdania jest wtedy nie większa niż około 5%.
- Warunki wewnątrz jednego zdania muszą zajść wszystkie naraz, więc nie wymagają dalszej poprawki. Wyjątek to „nie wyróżnia się”, gdzie wystarcza jedno porównanie. W symulacji na znanych ciągach fałszywe zdanie tego rodzaju i tak trafiało się w mniej niż 0,1% prób, bo muszą się zgodzić oba sposoby.
- Zwykłe przedziały 95% podajemy obok. Nie wpływają na werdykt.

## Szansa wykrycia

Liczby pochodzą z symulacji ([proba-17.json](proba-17.json), surowe dane [proba-17-surowa.json](proba-17-surowa.json)). Zmienność wzięliśmy z 64 znanych par, a średnie efekty ustawiliśmy sami. Losowaliśmy po 256 par, 400 razy, i za każdym razem stosowaliśmy całe powyższe zasady. Przedziały liczył tu wzór normalny zamiast losowania ciągów.

| Szansa werdyktu (100% znaczy: co najmniej 398 z 400) | 17/4 | 17/5 | para |
|---|---|---|---|
| P1a „nie”, gdy efektu nie ma | 94% | 92% | 42% |
| P1a „co najmniej słabo” lub „tak”, gdy U = V = 0,15 | 35% | 26% | 8% |
| P1a „tak”, gdy U = V = 0,30 | 51% | 29% | 10% |
| P1a „tak”, gdy U = V = 0,35 | 100% | 98% | 76% |
| P1a „tak”, gdy U = V = 0,40 | 100% | 100% | 100% |
| P1b „nie”, gdy S = 0 | 27% | 99% | 0% |
| P1b „tak”, gdy S = 0,20 nata | 63% | 99% | 30% |
| P1b „tak”, gdy S = 0,30 nata | 100% | 100% | 99% |
| P2 „nie zależy”, gdy różnica = 0 | 92% | 98% | 32% |
| P2 „zależy”, gdy różnica = 0,15 | 46% | 61% | 14% |
| P2 „zależy”, gdy różnica = 0,20 | 99% | 100% | 85% |
| „Znika”, gdy V bez A = 0 | 100% | 100% | 100% |
| „Znika”, gdy V bez A = 0,05 | 100% | 43% | 24% |
| „Zostaje”, gdy V bez A = 0,15 | 100% | 43% | 22% |
| „Zostaje”, gdy V bez A = 0,20 | 100% | 100% | 100% |
| P1a „wyróżnia się”, gdy H jest mocniejsze od reszty o 0,10 | 77% | 61% | 24% |
| P1b „wyróżnia się”, gdy H jest mocniejsze od reszty o 0,10 nata | 4% | 5% | 2% |

W wierszach P1b, P2, „znika”, „zostaje” i „wyróżnia się” przyjęliśmy U = V = 0,40, a w ostatnim także S = 0,40 nata. Przy mniejszym V szansa na „znika” spada: przy V = 0,20 i V bez A = 0 wynosi około 70% dla 17/5 i 28% dla pary.

**Co z tego wynika:**

- **Efekt równy progowi prawie nigdy nie da „tak”.** Tak działa wymaganie, żeby cały przedział leżał od progu w górę. Wyjdzie wtedy „nierozstrzygnięte” albo słabszy werdykt. Dopiero efekt wyraźnie większy ma dużą szansę: około 0,35–0,40 przy progu 0,25 i około 0,20 przy progu 0,10 (dla P1b pary około 0,30).
- **Progi są osiągalne.** Udział może sięgać 1 i więcej, a na znanych ciągach 17/4 ma U około 0,45 i 0,57.
- **P1b „nie” jest trudne do uzyskania,** zwłaszcza dla pary i 17/4. Brak „nie” nie będzie więc wskazówką, że współdziałanie istnieje. Zmienność S przy dużym efekcie jest większa niż przy zerowym, więc te szanse mogą być zaniżone.
- **„Wyróżnia się” dla P1b wymaga przewagi dużo większej niż 0,10 nata.** Przy takiej przewadze prawie zawsze wyjdzie „nie wykazano”.
- Szanse zakładają, że nowe ciągi mają podobną zmienność jak znane.

**Próba na znanych ciągach nie jest wynikiem.** Dała: 17/4 „tak”, „tak”, „zależy”, „znika”; 17/5 „co najmniej słabo”, „nierozstrzygnięte”, „zależy”, „nierozstrzygnięte”; para „tak”, „tak”, „zależy”, „nierozstrzygnięte” (kolejno P1a, P1b, P2, los bez A).

## P3: późne głowice

Dla każdej z 99 głowic warstw 19–29 liczymy, ile wprost dokłada do marginesu, przed wyłączeniem B i po nim. Skala końcowej normalizacji pochodzi z przebiegu bez zmian, żeby było widać zmianę samej głowicy. Podajemy zmianę dla obu rodzajów ciągów i obu sposobów. Bez progu i werdyktu.

Zmieniony wkład nie dowodzi, że głowica „przejmuje” pracę B. Może tylko dostawać inny stan na wejściu.

**Inne liczby podawane tylko jako opis:** szkoda po wyłączeniu samego H, S policzone dla A w miejscu H (pokazuje skalę tej miary), różnica S i S bez A oraz wszystko przy wyłączaniu zerem.

## Co zmieniono po próbie

Pierwsza wersja progów powstała przed próbą (commit `55410e9`). Potem niezależne recenzje znalazły w zasadach luki. Poprawki zapisano **po zobaczeniu wyników próby na znanych ciągach**, więc podajemy je wprost:

- warunek musi zajść także na samych powtórkach; wcześniej wystarczała różnica wobec bliźniaków,
- P2 dostało kierunek odwrotny i warunek „jest co tracić”,
- „los bez A” stał się osobnym pytaniem z odpowiedziami „zostaje” i „znika, a brak H nawet pomaga”,
- „znika” nie wymaga już P2 „zależy” ani tego, żeby V bez A było bliskie zera od dołu; doszedł za to warunek „poniżej jednej czwartej V”,
- różnica S i S bez A straciła próg 0,10 nata i werdykt; według starych zasad próba dawała tu „zależy” dla wszystkich trzech zestawów,
- przy P1b „odwrotnie” porównanie z innymi głowicami szuka efektu w dół,
- losowań jest 50 000 zamiast 20 000,
- „nie zależy” wymaga, żeby bez A coś zostało,
- „słabo” zmieniło nazwę na „co najmniej słabo”, a „wyróżnia się” i zdanie o bliźniakach mają po trzy możliwości,
- poziom przedziału zaostrzono z 0,05/9 do 0,05/22,
- doszło porównanie pary z pojedynczymi głowicami.

Progi 0,25, 0,10 i 0,3 zostały takie same. Pomiar też się nie zmienił. Po próbie poprawiono w kodzie jeszcze jeden napis przy P2, dlatego suma kodu próby różni się od zamrożonej.

## Zamrożone sumy

| Co | SHA-256 |
|---|---|
| ciągi robocze | `4ea9512e74bb5916e8da4d1f71198db25b52cef706fad666b6fb5c0d79aada91` |
| ciągi znane | `2447936a6ccae72321f6ef818138a181a4d4aae6f8faccbd28560e0a6c0b6504` |
| **ciągi nowe** | `3336f58db51eb97a18098fd08b8c3b3ac935447ec75d2a84c02849247d3b314c` |
| **kod** | `2ec8cc3a81f78bc63efce2bc9b38f5772ab58cb55967566fa82affcf3b50506a` |

Suma ciągów powstała z samych numerów słów (`glowice_17.py sumy`). Program ich nie pokazał i nie uruchomił na nich sieci.

## Czego wynik nie powie

- Dotyczy tylko powtórzonych ciągów losowych słów. O zwykłym tekście nie mówi nic.
- „Znika” nie dowodzi, że H czyta zapis A. Po wyłączeniu A i B średnią na ciągach o ziarnie 31 zostawało około 41% zysku z powtórki (3,76 z 9,15 nata), ale mogą go nieść inne drogi.
- Margines nadal zawiera nieliniowość normalizacji i dalszych warstw.
- Średnie do wyłączania pochodzą z 32 ciągów, a przedziały tej niepewności nie obejmują.
- „Wyróżnia się” dotyczy tylko warstwy 17. Innych warstw nie sprawdzamy.
- P2 nie ma porównania z innymi głowicami.

## Jak uruchomić

```bash
python research/debugger/checks/glowice_17.py pomiar
```

```bash
python research/debugger/checks/glowice_17.py ocena
```

Program odmówi pomiaru, gdy nie zgadza się któraś z sum, zasady nie mają wypchniętego commita albo wynik już istnieje. Każde otwarcie nowych ciągów zapisuje się w `wynik-17-starty.json`. Ten plik trzeba zatwierdzić i wypchnąć zaraz po starcie, zanim powstanie wynik. Gdy go brakuje, a ciągi były otwierane, program odmówi.

Ten sam kod i **ta sama treść tego pliku** muszą zostać od pierwszego otwarcia ciągów do oceny. Suma treści trafia do zapisu startów, do części pomiaru i do surowego wyniku. Zmiana choćby jednego słowa zatrzyma wznowienie i ocenę. Dlatego wynik opiszemy w osobnym pliku `WYNIK-17.md`. Przed końcem program nie pokazuje wyników. Plik z częścią pomiaru jest jednak zwykłym tekstem i da się go otworzyć. Nie robimy tego. Program nie wykryje też startu, którego zapis skasowano przed zatwierdzeniem.
