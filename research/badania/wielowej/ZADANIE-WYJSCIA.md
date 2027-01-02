# Zadanie dla sesji w chmurze: kilka wyjść w `net` (etap 1)

Repozytorium `grzegorz2047/aim-language`. Gałąź robocza `claude/net-wyjscia` od `main` e7fd640. Jeśli w `main` nie ma `aim_lang/net/origin.py`, zatrzymaj się i napisz to.

## Cel

Zwykły `net` przyjmuje dziś sieć z jednym wejściem i jednym wyjściem. Po zmianie przyjmuje jedno wejście i od 1 do 256 wyjść, w `convert`, `verify`, `check`, `build`, `run` i `inspect`, także z `--dim` i z `if`.

```
net glowy(x: [f32; 1, 330]) -> ([f32; 1, 13], [f32; 1, 15]) {
    ...
    return (zamiar, obiekt)
}
```

- To zapis, którego `net multi` używa już dla kilku wyjść. Kolejność jest taka jak w ONNX, a nazwy pochodzą z `return`.
- Jedno wyjście zapisujemy jak dotąd, bez nawiasów. `-> ([...])` i `return (y)` przy jednym wyjściu to błąd z podpowiedzią poprawnego zapisu.
- `fn` i gałęzie `if` nadal dają jeden wynik. `net multi` się nie zmienia.

## Porównanie

- Każde wyjście osobno, co do bitu. Zgodność wymaga wszystkich. Pierwsza różnica podaje numer i nazwę wyjścia.
- Zwykłe wykonanie liczy wszystkie wyjścia w jednej sesji na całej sieci. Nie dziel sieci na osobne, po jednej na wyjście, bo ONNX Runtime optymalizowałby inny graf niż ten, którego użyje aplikacja.
- Liczniki klas są osobne dla każdego wyjścia, które wygląda jak klasyfikator.
- **Wyjście zależne od danych, ale stałe we wszystkich próbach:** wynik nierozstrzygnięty jak dziś, z nazwą wyjścia. Nie wystarczy, że zmieniają się inne.
- **Wyjście, do którego nie prowadzi żadne wejście** (np. waga przez `Identity`): przyjmij, gdy zgadza się budowa, wagi i wartość, a co najmniej jedno inne wyjście zależy od danych. Raport je wymienia. Zależność czytaj z grafu, a nie z prób.

## Zamienione nazwy

`structure` porównuje według pozycji, a zmiana nazwy portu daje dziś tylko ostrzeżenie. Program z zamienionymi nazwami dwóch wyjść przeszedłby, a aplikacja czytająca wyniki po nazwie dostałaby złe liczby.

1. Dla każdej pozycji są dwie dobre nazwy: oryginalna i ta, którą nadałby konwerter (`present.0.key` i `present_0_key`). Użyj tego samego kodu nazywania co `convert`.
2. Nazwa należąca do innej pozycji (oryginalna lub poprawiona) to błąd: `ok=false`, osobne pole w raporcie, kod 1.
3. Całkiem nowa nazwa zostaje ostrzeżeniem.
4. Wyjścia porównuj tylko z wyjściami. Przy jednym wejściu i wyjściu zasada nie może nigdy zadziałać.

## Gdzie kod zakłada jedno wyjście

| Plik | Zmiana |
|---|---|
| `syntax.py` | lista wyjść w `Net`, czytanie i zapis |
| `build.py` | zbędne działania licz od wszystkich wyjść; typ każdego wyjścia ustalaj od nowa; odmowy w `check_frame`, przed czyszczeniem typów, bo przechodzą przez nie ONNX i programy AIM |
| `branches.py` | `_check_scopes` ma odmówić, gdy warunek `if` jest też wyjściem sieci |
| `convert.py` | nazwy wszystkich wyjść zajęte od początku; `_weight_usage` startuje od wszystkich wyjść |
| `discover.py` | każde wyjście potrzebne do końca sieci, inaczej zniknie w środku `fn` |
| `memory.py` | pamięć każdego wyjścia do końca obliczeń |
| `verify.py` | liczniki dla wyjść, także w `_identical`, `_paired`, `_paired_if` i `_Conditional`; `_finals` oddaje listę na próbę (dziś `found +=` wymieszałoby próby z wyjściami); `_batch_size` liczy cztery kopie każdego wyjścia |
| `origin.py`, `sizes.py` | zależności, wymiary i porównanie każdego wyjścia; `_prepare` ustala dziś kształt i sprawdza zależność od rozmiaru tylko dla `output[0]` |
| `cli.py` | `run`, `inspect`, `_metadata`, `_losses`, raport, ostrzeżenia, kod wyjścia |

To lista z przeglądu, a nie gwarancja kompletności. Przeszukaj kod samodzielnie.

## Odmowy, każda z testem i zrozumiałym komunikatem

Wejście podane wprost jako wyjście. To samo wyjście dwa razy. Waga podana wprost jako wyjście. Warunek `if` jako wyjście. Zero wyjść. Więcej niż 256 wyjść. Przy `--dim` wyjście zależne tylko od rozmiaru, dowolne, nie tylko pierwsze. Więcej niż jedno wejście: odmowa jak dziś.

Cztery pierwsze przechodzą `onnx.checker`, a ONNX Runtime je uruchamia.

## Raport

Przy jednym wyjściu raport nie zmienia się wcale. Przy kilku stare pole znika i zastępuje je lista z nazwami, żeby stary czytnik zgłosił brak pola, a nie uznał sieci za sprawdzoną na podstawie jednego wyjścia.

| Dziś | Przy kilku wyjściach |
|---|---|
| `output` w raporcie, `inspect --json` i `run --json` | `outputs` |
| `verification.final`, `constant_reference`, `classes_checked`, `class_mismatches` | `verification.finals`, wpis na wyjście |
| `original.final`, wpisy w `original.untouched` | `original.finals`, w `untouched` wpis na wyjście |
| `renamed_ports`, opisy portów w `missing_metadata` | wpisy z pozycją i nazwą |
| – | `swapped_ports`, `independent_outputs` |

`aim run` przy kilku wyjściach wypisuje obiekt JSON z nazwami wyjść.

## Kryteria

Zapisz je w repozytorium w osobnym commicie **przed** próbami końcowymi.

1. Obecne testy przechodzą bez zmiany oczekiwanych wyników. Jedyny wyjątek: część „output” testu `test_input_and_output_cannot_be_silently_discarded`, która wymaga odmowy dokładnie takich sieci. Jej część o drugim wejściu zostaje. Testy wołające wewnętrzne funkcje mogą zmienić tylko sposób wywołania. Podaj ich listę.
2. Przy jednym wyjściu wszystko jest identyczne bajt po bajcie z `main`: kod, wagi, ONNX, raporty, komunikaty i kody wyjścia. Użyj `research/ram-kompilacja/zgodnosc.py` i rozszerz go o `verify --json` (bez i z `--cases`, `--dim`, `if`), `inspect --json` i `run --json`.
3. Losowe sieci z kilkoma wyjściami: każda przyjęta daje te same bity na wszystkich wyjściach dla 240 losowych danych. Podaj, ile sieci przyjęto i ile odrzucono, z powodami.
4. Sztuczne sieci wzorowane na trzech prawdziwych: 1 wejście `[1, 330]` i wyjścia `[1, 13]`, `[1, 15]`, `[1, 6]`; `[1, 96]` i wyjścia `[1, 6]`, `[1, 4]`, `[1, 5]`, `[1, 5]`; `[?, 384]` i wyjścia `[?, 12]`, `[?, 5]`, `[?, 1]` z `--dim`. Działania: MatMul, Gemm, Add, Relu, Sigmoid. Prawdziwych plików nie masz w repozytorium. Sprawdzi je osoba, która odbiera pracę.
5. Wykryte są: zmiana tylko w ostatnim wyjściu, zamiana dwóch wyjść o tym samym kształcie, jedno wyjście stałe mimo zależności od danych.
6. Wykryte są zamienione nazwy: dwie, trzy w kółko, nazwy z kropkami i nazwy, które po poprawieniu byłyby takie same (`a.b`, `a/b`, `a_b`).
7. Wyjście użyte dalej w sieci pozostaje dostępne, także w powtarzającym się fragmencie, z którego powstaje `fn`.
8. Działają: `if` jako jedno z wyjść, wyjścia różnych typów, wyjście niezależne od danych, `--names`, `--flat`, `--cases`. Waga używana tylko przez drugie wyjście jest poprawnie policzona w raporcie.
9. Każda odmowa ma test. Każdy celowo zepsuty program musi najpierw przejść w wersji niezepsutej, inaczej test niczego nie dowodzi.
10. Cały zestaw testów AIM, testy dokumentacji oraz czas i pamięć `convert` i `verify` dla jednego wyjścia przed zmianą i po niej.

Przed końcem zrób własny, niezależny przegląd kodu. Szukaj sieci, którą AIM przyjmie, choć aplikacja dostanie inne liczby.

## Dokumentacja

`docs/onnx-net-23.md` (bez wersji angielskiej), `docs/aim-25.md` i `docs/en/aim-25.md`, `docs/cli.md` i `docs/en/cli.md`, pomoc poleceń, zapis zmian zgodnie ze zwyczajem repozytorium. Prosty język, krótko, z przykładem i wskazówką, kiedy `net`, a kiedy `net multi`.

## Poza zakresem

Kilka wejść (to etap 2), `Split` i inne działania z kilkoma wynikami, `fn` z kilkoma wynikami, zmiany w `net multi`, nowe działania, pętle.

## Zasady

Bez PR, scalania, wydania i zmiany numeru wersji. Bez pobierania modeli i dużych plików. Pracuj tylko na gałęzi `claude/net-wyjscia` i wypychaj tylko ją. Jeśli decyzja wykracza poza to zadanie, wybierz węższe rozwiązanie i opisz to na końcu. Ostatnia wiadomość po polsku, prostym językiem: co działa, commit, wyniki, czego nie sprawdzono, oraz gotowy tytuł i opis PR po angielsku.
