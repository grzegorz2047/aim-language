# Czy szkoda rośnie ze słabymi znacznikami? Pytania ustalone przed policzeniem, 2.01.2027

Liczymy tylko na zapisanym `raw-zagadka4.json` (`7b7df954…`). Modelu nie uruchamiamy. To analiza po wyniku czwartej próby: znam już średnie i liczby znaczników, ale nie znam związku między tekstami. Wynik jest opisem i nie zmienia werdyktów próby.

**Słaby znacznik:** słowo, przy którym zapis L2.MLP wzdłuż zapisu z pierwszego miejsca wynosi od 0,10 do 0,25. Mocny: od 0,25. Liczymy wszystkie 64 słowa tekstu. **W** to liczba słabych znaczników z dopiskiem minus bez dopisku. **Szkoda** jak w próbie.

## Dwa główne pytania
1. Czy w 64 tekstach szkoda rośnie z W?
2. Czy rośnie z W w 37 tekstach, w których żaden znacznik L2 ani L11 nie przekroczył 0,25 w żadną stronę?

Miara: korelacja rang Spearmana, przedział 95% z losowania tekstów. **Rośnie**: cały przedział powyżej zera. **Maleje**: cały poniżej. Inaczej **nie widać związku**, co nie znaczy, że go nie ma: przy 37 tekstach pewnie widać dopiero korelację około 0,45.

## Opis obok
- to samo po odjęciu wpływu mocnych znaczników i tego, jak dobrze model kopiuje bez dopisku
- to samo dla szkody z losowej zmiany tej samej długości. Jeśli i ona rośnie z W, związek może wynikać z samej wielkości zmiany
- prosta: szkoda od sumy zmian zapisu L2 w tekście. Ile szkody zostaje, gdy zmiana wynosi zero
- osobno pierwsze słowa i powtórka oraz dopisek 0,5 i 1,5
- wewnątrz tekstu: czy trudniej skopiować słowo, gdy zapis urósł przy słowie bieżącym, przy słowie do skopiowania albo przy słowie przed nim w pierwszej kopii. Od danych odejmujemy średnią tekstu i średnią miejsca

## Czego to nie pokaże
Związek nie dowodzi przyczyny. W tekstach z większym W dopisek może być po prostu mocniejszy i szkodzić inną drogą.
