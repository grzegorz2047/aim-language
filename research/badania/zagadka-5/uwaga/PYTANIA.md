# Czy inne zmiany psują kopiowanie tą samą drogą? Pytania ustalone przed policzeniem, 2.01.2027

Liczymy tylko na zapisanym `raw-zagadka5.json` (`9f0d83c8…`). Modelu nie uruchamiamy. Wynik jest opisem i nie zmienia werdyktów piątej próby.

**Co już wiem:** szkodę w każdym warunku oraz uwagę po dopisku, po parze i po samym znaczniku. Głowice warstw 3–9 patrzą wtedy na pierwsze miejsce o około 0,20 mniej, a na oznaczone słowa o około 0,13 więcej. **Czego nie wiem:** jak przesuwa się uwaga i jak zmieniają się punkty głowic kopiowania przy 16 kontrolach, czyli równie długich zmianach w innych kierunkach. Program piątej próby tego nie wypisał.

**Oznaczone słowo:** to samo w każdym warunku, słowo, przy którym zmiana pary wzdłuż znacznika wynosi co najmniej 0,1. „Uwaga” to średnia ze słów, z których model ma skopiować następne, czyli z drugiej połowy tekstu.

## Dwa pytania
Dla obu rodzajów kontroli (kierunki innych neuronów, kierunki losowe), średnio z ich 8 kierunków i 63 głowic warstw 3–9:
1. O ile więcej uwagi idzie na **oznaczone słowa**?
2. O ile mniej uwagi idzie na **pierwsze miejsce**?

Miara: przesunięcie przy kontroli podzielone przez przesunięcie przy zmianie pary. Przedział 95% z losowania tekstów. Progi jak w próbie:
- **co najmniej w połowie tak mocno:** cały przedział od 0,5. Może to być też dużo mocniej
- **od 15% do połowy:** cały między 0,15 a 0,5
- **najwyżej 15%:** cały między −0,15 a 0,15
- **w drugą stronę:** cały poniżej −0,15
- inaczej **nierozstrzygnięte**

## Wniosek
| Warunek, w obu rodzajach kontroli | Wniosek |
|---|---|
| oznaczone słowa: najwyżej 15% albo w drugą stronę, a żaden z 16 kierunków i żadna pojedyncza głowica nie dochodzi do połowy tego co para | inne zmiany psują kopiowanie prawie bez ściągania uwagi głowic warstw 3–9 na te słowa, więc to ściąganie nie jest konieczne do szkody. Obok werdykt dla pierwszego miejsca |
| oznaczone słowa i pierwsze miejsce: co najmniej w połowie tak mocno, a każdy z 16 kierunków daje więcej niż 15% tego co para | średnia uwaga przesuwa się w tę samą stronę i co najmniej w połowie tak mocno, więc te dwie średnie nie odróżniają znaczników od innych zmian |
| wszystko inne | brak prostego wniosku |

Dla głowicy porównujemy najmocniejszą głowicę kontroli z najmocniejszą głowicą przy parze, każdą jako średnią z tekstów. Warunki na kierunki i głowice są po to, żeby ruchy przeciwne albo kilka mocnych głowic nie udawały w średniej braku przesunięcia.

Wniosek wymaga też, żeby oba rodzaje kontroli dawały co najmniej połowę szkody z dopisku. Z piątej próby wiadomo, że dają około 1,5.

## Opis obok
- każdy z 16 kierunków osobno: szkoda, oba przesunięcia, ile głowic patrzy na oznaczone słowa więcej o 0,01 i o ile najmocniejsza
- zmiana pary razy 1,5 i w przeciwną stronę
- punkty czterech głowic kopiowania przed softmaxem
- czy przesuwają się te same głowice: korelacja po 63 głowicach z przesunięciem po dopisku

## Czego to nie pokaże
- Zmiana uwagi obok szkody nie dowodzi, że szkodzi przez uwagę. Pierwszy wniosek nie mówi, czy znaczniki szkodzą przez uwagę ani czy szkodzą inną drogą niż reszta zmian. Przesunięcie uwagi może być u nich skutkiem ubocznym.
- Uwaga jest zapisana jako średnia ze słów tekstu, tylko dla warstw 3–9. Przesunięcia w innych warstwach nie widać.
- Kontrole szkodzą mocniej niż para. Różnica w przesunięciu może częściowo wynikać z siły szkody, a nie z jej drogi.

## Co zmieniła kontrola przed policzeniem
Pierwsza wersja wniosku mówiła „dróg jest więcej niż jedna”. To nie wynikało z reguły, bo obie zmiany mogą szkodzić przez zejście uwagi z pierwszego miejsca. Doszły też warunek na pojedyncze głowice i osobny werdykt „w drugą stronę”, a „podobnie” ma teraz dokładniejszą nazwę.
