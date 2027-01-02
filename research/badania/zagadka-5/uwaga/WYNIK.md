# Czy inne zmiany psują kopiowanie tą samą drogą? Wynik

**Wniosek programu: brak prostego wniosku.** Średnia uwaga zachowuje się przy innych zmianach inaczej niż przy znacznikach, ale pojedyncze głowice potrafią patrzeć na oznaczone słowa równie mocno. Zasada zapisana przed policzeniem nie pozwala wtedy na wniosek.

Policzone 2.01.2027 z zapisu piątej próby, bez uruchamiania modelu. Pytania i program zamroziłem wcześniej ([PYTANIA.md](PYTANIA.md), [ZAMROZENIE.txt](ZAMROZENIE.txt)). Pełny wydruk: [wynik/uwaga.log](wynik/uwaga.log). Udziały i przedziały przeliczyłem drugim programem z tabeli tekstów ([wynik/przelicz.py](wynik/przelicz.py)): udziały te same, końce przedziałów różnią się najwyżej o 0,001.

## Dwa pytania
Przesunięcie uwagi głowic warstw 3–9 jako część przesunięcia przy zmianie pary 90 i 430. Minus znaczy „w przeciwną stronę”. W nawiasie przedział 95%.

| Kontrola | Oznaczone słowa | Pierwsze miejsce |
|---|---|---|
| kierunki innych neuronów | **najwyżej 15%**: −0,068 [−0,090; −0,048] | **nierozstrzygnięte**: −0,132 [−0,152; −0,115] |
| kierunki losowe | **najwyżej 15%**: −0,090 [−0,112; −0,070] | **nierozstrzygnięte**: −0,137 [−0,153; −0,122] |

Pierwszy wniosek z planu wymagał też, żeby żadna pojedyncza głowica nie doszła w kontroli do połowy tego co najmocniejsza przy parze. Doszła: 1,001 i 0,970, a co najmniej połowę daje taka głowica w 11 z 16 kierunków. Stąd „brak prostego wniosku”. „Nierozstrzygnięte” przy pierwszym miejscu znaczy tylko, że przedział przecina granicę −0,15.

## Opis obok, bez werdyktów

| Zmiana | Szkoda | Oznaczone słowa | Pierwsze miejsce | Głowice patrzące na oznaczone słowa więcej o 0,01 |
|---|---|---|---|---|
| dopisek | 1,000 | +0,129 | −0,205 | 63 z 63 |
| para | 0,565 | +0,132 | −0,205 | 63 z 63 |
| sam znacznik | 0,741 | +0,134 | −0,200 | 63 z 63 |
| inne neurony, średnio | 1,482 | −0,009 | +0,027 | 18 z 63 |
| losowe kierunki, średnio | 1,452 | −0,012 | +0,028 | 18 z 63 |
| para w przeciwną stronę | 0,346 | −0,042 | +0,023 | 0 z 63 |

- **Przy znacznikach przesuwają się wszystkie głowice naraz, przy kontrolach nie.** W pojedynczych kierunkach od 5 do 26 z 63 głowic patrzy na oznaczone słowa więcej o 0,01.
- **Średnio kontrole przesuwają uwagę słabo i raczej w przeciwną stronę, a szkodzą bardziej.** Dla pierwszego miejsca tak jest w każdym z 64 tekstów, gdy uśrednić 8 kierunków.
- **Trzy z czterech głowic kopiowania tracą punkty w obu przypadkach:** L17.H3, L18.H6 i L18.H7, w każdym z 16 kierunków.
- **L16.H0 wygląda inaczej.** Przy parze traci 0,97, przy kontrolach średnio 0,04 i 0,19, a w żadnym kierunku więcej niż 0,65. To spostrzeżenie po fakcie, zauważone wśród czterech głowic, więc tylko trop.

## Co z tego wynika
Da się mocno zepsuć kopiowanie bez wspólnego przesunięcia uwagi wszystkich 63 głowic, jakie dają znaczniki. Nie wiadomo jednak, czy szkodę w kontrolach robi kilka mocno ruszonych głowic, zmiana w innych warstwach czy coś poza uwagą. Nie wiadomo też, czy znaczniki szkodzą przez to przesunięcie, czy jest ono skutkiem ubocznym.

Żeby to rozstrzygnąć, trzeba zatrzymać uwagę warstw 3–9 przy wpisanej parze i przy kontrolach i zobaczyć, czy szkoda znika. To wymaga nowego biegu modelu.

## Granice
- Uwaga jest średnią ze słów drugiej połowy tekstu, tylko dla warstw 3–9.
- W 7 z 64 tekstów nie ma oznaczonych słów, więc wnoszą tam zero.
- Przedziały dotyczą tekstów, a nie wyboru kierunków. Najmocniejsza głowica jest najwyższą wartością z 8 kierunków i 63 głowic, więc z natury wychodzi wysoko.
- Losowe słowa i jeden mały model.
