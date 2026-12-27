# Czy „Ogonek” pomaga na cudzym tekście?

**Podpowiedzi tak, automatyczna korekta wymaga dalszej pracy.** W próbie 2000 zdań [Ogonek](laboratorium-7.md) odtworzył w całości 2940 z 4591 słów wymagających polskich znaków. Słownik z tego samego materiału treningowego odtworzył 1250. Cena za dodatkowe 1690 trafień to 899 dodatkowych niepotrzebnych zmian. Użytkownik powinien widzieć oryginał, zanim przyjmie sugestię.

## Wynik

W oryginalnym zdaniu usuwamy wyłącznie polskie znaki diakrytyczne, z zachowaniem wielkości liter. Program dostaje otrzymany tekst. Porównujemy całe wyrazy z oryginałem, także gdy brakuje paru znaków w jednym wyrazie. Wynik całego zdania uwzględnia wszystkie znaki.

| Metoda | Trafienia w 4591 wyrazach z brakami ↑ | Zmiany w 7383 poprawnych wyrazach ↓ | Zdania odtworzone w całości ↑ |
|---|---:|---:|---:|
| Pozostawienie tekstu | 0 | 0 | 177 / 2000 |
| Najczęstsza forma ze słownika | 1250 (27,23%) | 43 (0,58%) | 339 / 2000 |
| Sama sieć znakowa | 3038 (66,17%) | 961 (13,02%) | 609 / 2000 |
| Domyślna propozycja edytora | 2940 (64,04%) | 942 (12,76%) | 599 / 2000 |

Słownik korzysta wyłącznie z [tekstu uczącego](../examples/lab7/train.txt). Dla danego wyrazu bez znaków wybiera najczęstszą oryginalną formę. Przy remisie preferuje brak zmian, potem porządek leksykograficzny. Zachowuje wielkość liter i pomija nieznane słowa. To prosta metoda odniesienia o małym słowniku. Porównanie nie rozstrzyga wyników względem rozbudowanych słowników polszczyzny.

Sieć widzi okno liter **wewnątrz słowa**. Edytor dodatkowo zachowuje wersję wejściową dla jawnej listy wieloznaczności. Ten mechanizm zapobiegł 19 niepotrzebnym zmianom, ale kosztował 98 trafień. Wynik edytora oznacza stan przed ręczną korektą.

## Co mierzymy w kolejnym eksperymencie

Przed próbą ustaliliśmy próg odzyskiwania brakujących znaków. Co najmniej 5 punktów procentowych ponad słownik i dodatnia dolna granica 95-procentowego przedziału dla różnicy. Wynik edytora to **+36,81 pp** (35,35 do 38,29 pp). Próbkowaliśmy ze zwracaniem 2000 całych zdań, w każdej próbie te same zdania dla obu metod, 5000 powtórzeń z ziarnem 89. Przedział opisuje zmienność na tej próbie przy założeniu niezależności zdań. Nie obejmuje zmiany domeny i autorów.

**Ten próg mierzy tylko odzyskiwanie braków.** Po obejrzeniu wyników sprawdziliśmy też, jak zmienia się wybór metody, gdy cofanie błędu kosztuje użytkownika więcej niż przeoczenie. Jeśli za trafienie dać +1, a za niepotrzebną zmianę −2, słownik ma 1164 punkty, edytor 1056. To ilustracja, nie zmierzony koszt pracy człowieka. Przy kolejnym teście osobno ograniczamy odsetek szkód, mierzymy pokrycie i liczymy liczbę potrzebnych ręcznych zmian.

## Materiał i powtórzenie

Wykorzystaliśmy [UD Polish-LFG](https://universaldependencies.org/treebanks/pl_lfg/index.html) w [wydaniu r2.19](https://github.com/UniversalDependencies/UD_Polish-LFG/tree/r2.19). Autorzy opracowania to Agnieszka Patejuk i Adam Przepiórkowski, 2018, *From Lexical Functional Grammar to Enhanced Universal Dependencies*. Obowiązuje [licencja zbioru](https://github.com/UniversalDependencies/UD_Polish-LFG/blob/r2.19/LICENSE.txt). Repozytorium AIM zawiera skrypt i liczby zbiorcze. Tekst korpusu pobierasz oddzielnie.

W [oryginalnym pliku](https://raw.githubusercontent.com/UniversalDependencies/UD_Polish-LFG/r2.19/pl_lfg-ud-train.conllu) użyliśmy części o nazwie `train` tylko do **oceny** zamrożonego modelu. Plik zawiera 13 774 wiersze z tekstem zdania. Usuwamy powtórzenia i dokładne odpowiedniki zdań z treningu Ogonka po NFC, usunięciu polskich znaków, zamianie na małe litery i ujednoliceniu odstępów. Pierwsze 2000 pozycji po posortowaniu według SHA-256 tak uzyskanego klucza stanowi próbę. Oceniane są oryginalne zdania w NFC. Podział nie eliminuje powtarzających się wyrazów. To syntetyczne uszkodzenie tekstu. Człowiek zwykle pomija tylko część znaków. Nie ocenialiśmy osób piszących na telefonie, literówek ani innych języków.

Po [instalacji](cli.md) zapisz podlinkowany plik bez zmiany końców wierszy. Z katalogu projektu uruchom polecenia.

```sh
python examples/roadmap/ogonek_check.py pl_lfg-ud-train.conllu
python -m unittest tests.test_roadmap_89
```

[Skrypt](../examples/roadmap/ogonek_check.py) sprawdza skrót pliku i wypisuje wyłącznie wyniki zbiorcze do porównania z [zapisanym raportem](../examples/roadmap/ogonek-results.json). Sam test jednostkowy nie wymaga korpusu. Zbiór stał się już znanym punktem odniesienia. Do decyzji o włączeniu kolejnej metody użyj nowej, odłożonej próby według [planu 9.0](plan-9.0.md).
