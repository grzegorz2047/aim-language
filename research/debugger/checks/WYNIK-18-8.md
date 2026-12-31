# Wynik: głowica 18/8 nie niesie ani zapasu, ani reszty

Zasady zamrożono w [KRYTERIA-18-8.md](KRYTERIA-18-8.md), commit `8c9917c`, przed otwarciem nowych ciągów. Pomiar zrobiono raz, bez przerwy, na 256 nowych ciągach. Zapis otwarcia jest w [wynik-18-8-starty.json](wynik-18-8-starty.json). Kod i progi się nie zmieniły.

**Dotyczy tylko powtórzonych ciągów losowych słów.** O zwykłym tekście ten wynik nie mówi nic.

## Odpowiedzi

| Pytanie | Wynik | Liczby (przedział 95%) |
|---|---|---|
| **T1.** Czy 18/8 niesie resztę, gdy B jest wyłączone, a 16/0 działa? | **Nie** | E1 = 0,001 nata (−0,0002 do 0,0023), udział 0,08% (−0,02% do 0,18%) |
| **T2.** Czy 18/8 niesie resztę po całym obwodzie? | **Nie** | E2 = −0,007 nata (−0,009 do −0,006), udział −0,19% (−0,23% do −0,15%) |
| **T3.** Czy 16/0 i 17/8 razem szkodzą bardziej niż suma szkód osobno? | **Tak** | E3 = 0,73 nata (0,65 do 0,82) |

B to głowice 17/3, 18/6 i 18/7. Cały obwód C to B i 16/0.

- „Nie” wymagało górnego końca udziału poniżej 10%. Jest sto razy niżej, około 0,2% lub mniej.
- Słowo „zapas” dla 18/8 nie pada. E1 minus D(18/8) jest wprawdzie nieco powyżej zera (0,004 nata), ale T1 nie dało „tak”.
- Oba warunki T3 są spełnione: dolny koniec to 0,65 przy progu 0,5, a E3 jest większe niż dla każdej z 15 innych głowic.

## T3: „tak”, ale nie tylko dla 17/8

**Głowica 16/2 wypadła prawie tak samo: 0,70 wobec 0,73 nata.** Różnica wynosi 0,03 nata, z przedziałem od −0,03 do 0,09. Policzono ją już po pomiarze, bo zasady porównywały same średnie. Na tych ciągach nie widać więc, że 17/8 jest wyjątkowa. Następna głowica, 17/0, ma tylko 0,07.

Te dwie głowice zachowują się jednak inaczej:

| | 17/8 | 16/2 |
|---|---|---|
| szkoda po wyłączeniu samej | 0,35 nata | −0,18 nata, czyli bez niej jest lepiej |
| dodatek przy wyłączonym 16/0 (E3) | 0,73 nata | 0,70 nata |

- **Na ciągach roboczych E3 dla 17/8 wynosiło około 1,2 nata.** Tutaj jest 0,73. Kierunek się powtórzył, a wielkość jest mniejsza.
- **Nadwyżka nie znika w logitach:** 0,67 (0,57 do 0,77). Sam kształt błędu w natach raczej jej więc nie tłumaczy.
- „Tak” nie dowodzi, że 17/8 robi to samo co 16/0. Mówi tylko, że bez 16/0 brak 17/8 szkodzi bardziej.

## Obok: wyłączenie zerem

Nie wpływa na ocenę. Podajemy je, bo zasady tego wymagały.

| Miara | Średnia (ocena) | Zero (opis) |
|---|---|---|
| E1, udział | 0,001 nata, 0,08% | 0,058 nata, 4,1% |
| E2, udział | −0,007 nata, −0,19% | 0,051 nata, 2,7% |
| E3 | 0,73 (0,65 do 0,82) | 0,45 (0,39 do 0,52) |

Przy zerze 18/8 nadal niesie mało. Dolny koniec E3 byłby wtedy poniżej 0,5, więc **T3 zależy od sposobu wyłączania**.

## Na co patrzą głowice w powtórce

Średnia uwaga na słowach od 2. do 32. powtórki. To opis bez progu.

| Głowica | poprzednie słowo | słowo po wcześniejszym wystąpieniu | to samo słowo wcześniej | początek | reszta |
|---|---|---|---|---|---|
| **18/8** | 0,2% | 0,1% | 0,1% | **96,5%** | 3,2% |
| 18/8 bez B | 0,2% | 0,1% | 0,1% | 96,5% | 3,2% |
| **17/8** | **34,1%** | 0,1% | 0,0% | 27,5% | 38,3% |
| 17/8 bez 16/0 | 41,5% | 0,0% | 0,0% | 17,6% | 40,9% |
| 16/0 | 86,2% | 0,0% | 0,0% | 7,7% | 6,0% |
| 17/3 | 0,3% | 50,5% | 0,1% | 42,9% | 6,3% |
| 18/6 | 0,2% | 80,6% | 0,3% | 13,9% | 5,0% |
| 18/7 | 0,2% | 42,0% | 0,2% | 53,6% | 4,1% |

18/8 prawie zawsze patrzy na początek ciągu. Bez B to się nie zmienia. 17/8 patrzy częściowo na poprzednie słowo, podobnie jak 16/0, tylko słabiej. Sama uwaga nie dowodzi, co głowica robi.

## Co rzuciło się w oczy, ale nie było pytaniem

Wśród głowic dołączanych do B najmocniejsza była **17/4: 0,60 nata** (0,57 do 0,63), czyli około 46% reszty, o którą pytało T1. To najmocniejsza z 15 głowic, wybrana po zobaczeniu wyniku. Potwierdzenie wymaga nowych zasad i nowych ciągów.

## Wielkości w tle

| Miara | Nowe ciągi | Ciągi robocze |
|---|---|---|
| G, zysk z powtórki | 9,15 nata | 9,80 |
| D(16/0) | 5,43 | 5,44 |
| D(B) | 4,09 | 4,18 |
| D(C) | 5,40 | 5,53 |

## Czego ten wynik nie mówi

- W T2 głowica 16/0 była wyłączona. Jeśli 18/8 czyta jej zapis, nie miała czego czytać. T1 tego ograniczenia nie ma, a też dało „nie”.
- Nie sprawdzono 18/8 razem z innymi głowicami spoza B i C.
- Porównanie z innymi głowicami w T1–T3 używa samych średnich, bez poprawki na liczbę porównań.
- Średnie do wyłączania pochodzą z 32 ciągów, a przedziały tej niepewności nie obejmują.

## Jak przeliczyć

[wynik-18-8-surowy.json](wynik-18-8-surowy.json) ma jedną liczbę dla każdego ciągu, zestawu i sposobu wyłączania. [wynik-18-8.json](wynik-18-8.json) ma wszystkie oceny i przedziały.

```bash
python research/debugger/checks/glowica_18_8.py ocena
```
