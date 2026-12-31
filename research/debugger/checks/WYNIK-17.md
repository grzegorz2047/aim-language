# Wynik: głowica 17/4 to równoległa droga kopiowania. Dla 17/5 nie rozstrzygnięto

Zasady zamrożono w [KRYTERIA-17.md](KRYTERIA-17.md), commit `e003545`, przed otwarciem nowych ciągów. Pomiar zrobiono raz, bez przerwy, na 256 nowych parach ciągów. Trwał 44 minuty. Zapis startu ([wynik-17-starty.json](wynik-17-starty.json)) i surowe liczby ([wynik-17-surowy.json](wynik-17-surowy.json)) wypchnięto przed oceną. Kod i zasady mają te same sumy co przy zamrożeniu.

**Dotyczy tylko powtórzonych ciągów losowych słów.** O zwykłym tekście ten wynik nie mówi nic.

Zapis 17/4 oznacza warstwę 17 i głowicę 4, licząc od zera. **A** to 16/0, a **B** to 17/3, 18/6 i 18/7.

## Odpowiedzi

| Pytanie | 17/4 | 17/5 | obie razem |
|---|---|---|---|
| **P1a.** Niesie kopiowanie obok B, gdy A działa? | **tak** | nierozstrzygnięte | **tak** |
| na tle innych głowic warstwy 17 | wyróżnia się | nie dotyczy | wyróżnia się |
| **P1b.** Bez B jej brak szkodzi bardziej, niż wynika z sumy logitów? | **tak** | nierozstrzygnięte | **tak** |
| na tle innych głowic warstwy 17 | wyróżnia się | nie dotyczy | wyróżnia się |
| **P2.** Czy to, co niesie, zależy od A? | **zależy** | nie dotyczy | **zależy** |
| **Los bez A** | **znika** | nie dotyczy | nierozstrzygnięte |
| Skutek na ciągach bez powtórki | blisko zera | działa też poza kopiowaniem | działa też poza kopiowaniem |

Para daje więcej niż każda z tych głowic osobno.

**Nazwa według zasad:** 17/4 i para to równoległa droga, której brak waży więcej, gdy nie ma B. 17/5 nie nazywamy drogą ani jej nie wykluczamy.

## Liczby

Przedziały mają poziom 99,77%. Każdy warunek musiał zajść dla obu sposobów wyłączania oraz dla obu liczeń: na samych powtórkach i jako różnica „powtórka minus bliźniak”. Tabela podaje różnicę. Komplet jest w [wynik-17.json](wynik-17.json).

| Miara | Sposób | 17/4 | 17/5 | obie razem |
|---|---|---|---|---|
| **U**, udział w natach | średnia | 0,46 (0,43 do 0,48) | 0,23 (0,22 do 0,25) | 0,68 (0,65 do 0,70) |
| | dawca | 0,57 (0,55 do 0,59) | 0,32 (0,31 do 0,34) | 0,85 (0,83 do 0,87) |
| **V**, udział w marginesie | średnia | 0,44 (0,41 do 0,47) | 0,25 (0,22 do 0,29) | 0,68 (0,63 do 0,73) |
| | dawca | 0,57 (0,52 do 0,62) | 0,44 (0,38 do 0,51) | 0,95 (0,89 do 1,02) |
| **S**, nata ponad sumę logitów | średnia | 0,59 (0,54 do 0,64) | 0,12 (0,08 do 0,15) | 0,68 (0,61 do 0,75) |
| | dawca | 0,40 (0,28 do 0,51) | 0,44 (0,38 do 0,50) | 1,03 (0,88 do 1,18) |
| **V bez A** | średnia | −0,08 (−0,11 do −0,06) | −0,24 (−0,27 do −0,21) | −0,35 (−0,39 do −0,30) |
| | dawca | 0,01 (−0,01 do 0,02) | 0,12 (0,06 do 0,19) | 0,13 (0,07 do 0,19) |

**Mianowniki, czyli ile daje jeszcze A po wyłączeniu B:**

| Sposób | U, nata | V, logit |
|---|---|---|
| średnia | 1,32 (1,24 do 1,40) | 0,58 (0,54 do 0,62) |
| dawca | 1,40 (1,29 do 1,50) | 0,37 (0,33 do 0,42) |
| zero (opis) | 1,41 (1,31 do 1,52) | 0,41 (0,36 do 0,45) |

### Dlaczego 17/5 jest nierozstrzygnięta

**Do werdyktu „co najmniej słabo” zabrakło bardzo niewiele, i to w jednym z ośmiu warunków.** Na samych powtórkach, przy wyłączaniu średnią, V wynosi 0,123, a dolny koniec przedziału 0,096. Próg tego werdyktu to 0,10. Nie zmieniamy go po zobaczeniu wyniku. Do „tak” (próg 0,25) było dalej: nie zaszło pięć z ośmiu warunków. W próbie na znanych ciągach ten sam warunek przeszedł o włos.

P1b też jest nierozstrzygnięte. Przy średniej dolny koniec S wynosi 0,08 nata, a próg to 0,10.

Na bliźniakach, bez niczego do skopiowania, V dla 17/5 jest ujemne: −0,13 i −0,20. Przy wyłączonym B brak 17/5 podnosi tam margines, czyli głowica przeszkadza. Różnica wobec bliźniaków jest więc dla niej większa niż efekt na samych powtórkach. Dlatego zasady wymagały obu liczeń.

### Dlaczego los pary bez A jest nierozstrzygnięty

Sposoby się nie zgadzają. Przy średniej brak pary bez A nawet pomaga, a przy dawcy przedział różnicy (0,07 do 0,19) przecina próg 0,10. Ta dodatnia różnica pochodzi z bliźniaków. Na samych powtórkach V bez A pary przy dawcy jest ujemne: −0,06 (−0,11 do −0,03).

## Ograniczenia

Te punkty zebraliśmy w trakcie pomiaru, ale do repozytorium trafiły dopiero z wynikiem. Liczby z wyniku dopisano po ocenie.

1. **„Zależy” i „znika” nie dowodzą, że H czyta zapis A.** Warunek „jest co tracić” liczy margines, a powtórka i jej bliźniak mają różnych konkurentów. Warunek może więc przejść, gdy kopiowania prawie nie ma. Widać to przy dawcy: bez A i B zostaje 4,67 z 8,12 logitu, ale tylko 1,24 z 8,47 nata.
2. **P2 nie ma głowicy kontrolnej.** Przebieg bez A, B i dodatkowej głowicy zmierzono tylko dla 17/4, 17/5 i pary. Nie wiadomo, czy inne głowice zachowują się inaczej.
3. **Średni spadek nie mówi, że tak jest w każdym ciągu.** Ile ciągów idzie w tę stronę, podaje tabela niżej.
4. **„Nie wyróżnia się” nie mieściłoby się w gwarancji 5% dla wszystkich zdań razem,** bo wystarcza do niego jedno porównanie. W tym wyniku takie zdanie nie padło.
5. **U i V to udziały w tym, co po wyłączeniu B daje jeszcze A,** a nie w całym kopiowaniu. W całym zysku z powtórki (8,47 nata) wkład 17/4 to około 7% przy średniej i 9% przy dawcy. Tabela w dodatkowym opisie podaje jeszcze coś innego: udział w tym, co zostaje po wyłączeniu B.
6. **Średnie do wyłączania pochodzą z 32 ciągów,** a ich błąd nie wchodzi do przedziałów.
7. **Opis wyłączania zerem jest niepełny.** Bliźniaków ani innych głowic z zerem nie mierzono, więc nie ma dla niego ani różnicy „powtórka minus bliźniak”, ani „wyróżnia się”.

## Dodatkowy opis

**Bez progów i bez wpływu na werdykty.** Skrypt [glowice_17_opis.py](glowice_17_opis.py) wypchnięto w trakcie pomiaru (commit `6accec6`), przed wynikiem. Liczby są w [wynik-17-opis.json](wynik-17-opis.json).

### Ile kopiowania zostaje

Zysk z powtórki to różnica między powtórką a bliźniakiem.

| Co wyłączono | nata, średnia | nata, dawca | logit, średnia | logit, dawca |
|---|---|---|---|---|
| nic | 8,47 | 8,47 | 8,12 | 8,12 |
| B | 4,35 | 2,56 | 5,75 | 4,99 |
| A i B | 3,12 | **1,24** | 5,24 | 4,67 |
| A i B, minus wkład 17/4 | 2,52 | 0,45 | 4,99 | 4,46 |
| A i B, minus wkład 17/5 | 2,81 | 0,79 | 5,10 | 4,51 |
| A i B, minus wkład pary | 2,23 | **0,05** (−0,03 do 0,13) | 4,85 | 4,32 |

„Wkład” to tyle, ile głowica niesie przy działającym A i wyłączonym B.

- **Dla 17/4 jest co tracić także w natach.** Po odjęciu jej wkładu zostaje wyraźnie więcej niż zero.
- **Dla pary przy dawcy w natach zostaje tylko tyle, ile sama para niosła z A:** 1,24 wobec 1,19 nata. „Zależy” dla pary trzeba więc czytać ostrożniej.

### Czy wkład spada mocniej niż całe kopiowanie

Część zysku z powtórki, którą niesie głowica, gdy B jest wyłączone:

| | Miara, sposób | z A | bez A | ciągi z dodatnią różnicą wobec bliźniaka: z A, bez A |
|---|---|---|---|---|
| **17/4** | nata, średnia | 13,8% | −3,3% | 99,6%, 18% |
| | nata, dawca | 31,0% | 5,5% | 100%, 93% |
| | logit, średnia | 4,4% | −0,9% | 98%, 27% |
| | logit, dawca | 4,2% | 0,1% | 91%, 50% |
| **17/5** | nata, średnia | 7,1% | −6,2% | 99,6%, 9% |
| | nata, dawca | 17,6% | −2,5% | 99,6%, 35% |
| | logit, średnia | 2,6% | −2,7% | 91%, 9% |
| | logit, dawca | 3,3% | 1,0% | 88%, 62% |
| **para** | nata, średnia | 20,6% | −10,2% | 100%, 5% |
| | nata, dawca | 46,5% | 2,8% | 100%, 62% |
| | logit, średnia | 6,9% | −3,8% | 98%, 6% |
| | logit, dawca | 7,1% | 1,0% | 94%, 66% |

**Tak, spada mocniej niż proporcjonalnie.** Wszystkie dwanaście przedziałów różnicy leży poniżej zera. Samo to, że bez A jest mniej kopiowania, nie tłumaczy więc całego spadku.

„Znika” dla 17/4 dotyczy marginesu. W natach przy dawcy zostaje mały dodatni wkład: 0,07 nata wobec 0,79 z działającym A.

### Przewaga nad innymi głowicami na samych powtórkach

Najsłabsze porównanie, czyli najniższy dolny koniec przedziału. 17/4 i 17/5 mają po 6 rywali, a para 15.

| | V, średnia | V, dawca | S, średnia | S, dawca |
|---|---|---|---|---|
| 17/4 | 0,22 (0,20 do 0,24) | 0,12 (0,10 do 0,14) | 0,47 (0,41 do 0,52) | 0,39 (0,27 do 0,50) |
| 17/5 | 0,04 (0,02 do 0,06) | 0,00 (−0,02 do 0,02) | −0,01 (−0,05 do 0,03) | 0,42 (0,36 do 0,48) |
| para | 0,28 (0,25 do 0,31) | 0,18 (0,15 do 0,22) | 0,53 (0,46 do 0,60) | 1,04 (0,89 do 1,19) |

V jest tu w logitach, a S w natach. **17/4 i para mają przewagę także bez odejmowania bliźniaków.** Dla 17/5 przewaga nad 17/0 jest bliska zera w V oraz w S przy średniej. W S przy dawcy jest wyraźna.

### Wyłączanie zerem

Tylko na powtórkach.

| Miara | 17/4 | 17/5 | obie razem |
|---|---|---|---|
| U | 0,55 (0,52 do 0,57) | 0,43 (0,41 do 0,45) | 0,93 (0,91 do 0,95) |
| V | 0,50 (0,44 do 0,55) | 0,32 (0,27 do 0,37) | 0,77 (0,72 do 0,82) |
| S, nata | 0,28 (0,17 do 0,40) | 0,41 (0,34 do 0,48) | 1,07 (0,95 do 1,20) |
| V bez A | 0,01 (−0,01 do 0,03) | 0,04 (0,02 do 0,06) | 0,05 (0,03 do 0,08) |

U, V i S są duże tak jak przy dawcy. V bez A dla 17/5 i pary ma jednak inny znak: przy zerze 0,04 i 0,05, a przy dawcy na samych powtórkach −0,07 i −0,06.

### P3: późne głowice po wyłączeniu B

Ile głowica wprost dokłada do marginesu na powtórkach. Podajemy sześć największych zmian z 99.

| Głowica | przed | zmiana, średnia | zmiana, dawca |
|---|---|---|---|
| 29/1 | 0,48 | −0,38 | −0,47 |
| 23/2 | 0,29 | −0,19 | −0,25 |
| 23/7 | 0,14 | −0,18 | −0,19 |
| 24/4 | −0,24 | +0,18 | +0,22 |
| 23/1 | 0,13 | −0,09 | −0,12 |
| 27/1 | 0,08 | −0,07 | −0,09 |

**Pięć z tych sześciu głowic pomaga po wyłączeniu B mniej, a nie więcej.** Wyjątek to 24/4: wcześniej obniżała margines, a teraz robi to słabiej. Na bliźniakach żadna zmiana nie przekracza 0,005 logitu. To opis, a nie dowód, że te głowice czytają zapis B.

## Czego nie sprawdzono

- Zwykłego tekstu, innych długości powtórki i innych modeli.
- Na co patrzą 17/4 i 17/5 oraz co dokładnie dopisują.
- Czy 17/4 czyta zapis A bezpośrednio. Do tego trzeba przeciąć samo połączenie między nimi.
