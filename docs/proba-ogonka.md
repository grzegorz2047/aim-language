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

## Gdy użytkownik pominął tylko niektóre znaki

Po pierwszej próbie, na wniosek Antigravity, powtórzyliśmy ocenę tych samych 2000 zdań w dwóch dodatkowych wariantach. Model i słownik pozostały zamrożone. To diagnostyka, nie nowy niezależny zbiór. Przy częściowych brakach losujemy usunięcie każdej polskiej litery diakrytycznej z prawdopodobieństwem 40%, z powtarzalnym ziarnem dla zdania. Zamiast litery z diakrytykiem wstawiamy jej podstawową wersję. Słownik zachowuje już wprowadzone znaki i pomija sprzeczne propozycje.

| Wejście i metoda | Odtworzone wyrazy z brakami | Zbędne zmiany w słowach bez braków | Całe zdania bez błędu |
|---|---:|---:|---:|
| Częściowe braki, bez zmian | 0 / 2082 | 0 / 9892 | 682 / 2000 |
| Częściowe braki, słownik | 533 / 2082 | 44 / 9892 | **894 / 2000** |
| Częściowe braki, edytor | 1359 / 2082 | 1186 / 9892 | 821 / 2000 |
| Tekst oryginalny, bez zmian | — | 0 / 11 974 | **2000 / 2000** |
| Tekst oryginalny, słownik | — | 44 / 11 974 | 1956 / 2000 |
| Tekst oryginalny, edytor | — | 1371 / 11 974 | 1036 / 2000 |

**Przy częściowych brakach słownik wygrał o 73 całe zdania**, choć odtworzył znacznie mniej słów. Przy wczytaniu tekstu oryginalnego edytor zaproponował co najmniej jedną zbędną zmianę w 964 z 2000 zdań. Wszystkie porównania dotyczą wyjścia przed zatwierdzeniem. Program nie nadpisuje pliku źródłowego. Zacznij od tekstu, w którym naprawdę brakuje polskich znaków, i przejrzyj podpowiedzi.

## Gdzie model popełnia błędy

W pierwszej próbie z pełnym usunięciem znaków podzieliliśmy poprawne słowa według częstości ich uproszczonego zapisu w treningu. W 4031 przypadkach zapis był nieznany. Model niepotrzebnie zmienił 918 z nich (22,77%). Dla wyrazów odnotowanych raz zmienił 21 z 662 (3,17%), a dla częstszych 3 z 2690 (0,11%). **918 z 942 zbędnych zmian dotyczyło wyrazów niewidzianych w treningu.** To wskazówka, gdzie potrzebna jest ostrożność. Sam podział nie dowodzi przyczyny.

## Druga próba • ile daje powiększenie słownika

W niezależnej recenzji Claude sprawdził mocniejszą metodę odniesienia. Odtworzyliśmy porównanie słowników osobnym obliczeniem. Używamy tej samej kolejności unikatowych zdań. Pierwsze 2000 to poprzednia próba. Kolejne 2000 zarezerwowano do wyboru progu w recenzji. Pozycje 4001–6000 to druga próba, a ostatnie 7718 zdań posłużyło wyłącznie do powiększenia słownika. Usunęliśmy wszystkie polskie znaki diakrytyczne w wejściu. Obydwa słowniki działają według tej samej reguły najczęstszej formy.

| Wynik drugiej próby | Tylko materiał autora | Materiał autora i 7718 zdań |
|---|---:|---:|
| Znaleziono uproszczony zapis wśród 4548 wyrazów z brakami | 1294 | 2996 |
| Na liście była dokładnie potrzebna forma | 1266 | 2937 |
| Trafna najczęstsza forma | 1253 (27,55%) | 2842 (62,49%) |
| Zbędnie zmienione słowa z 7283 poprawnych | 44 (0,60%) | 56 (0,77%) |

Przy zamrożonej liście większego słownika prawidłowy wariant był dostępny, lecz nie wygrał, tylko w 95 przypadkach. Sam wybór lepszego wariantu może więc zyskać najwyżej 95 / 4548 = 2,09 pp. W pozostałych 1611 brakowało prawidłowej formy. Plan 9.0 rozdziela pracę nad listą form i ocenę modelu kontekstowego. Dodatkowe zdania słownika pochodzą z tego samego korpusu co test. Tego wyniku nie przenosimy na inną dziedzinę. Plik wyników zawiera tylko liczby zbiorcze, bez treści zdań i powiększonego słownika.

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
