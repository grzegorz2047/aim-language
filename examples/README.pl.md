# Przykłady programów AIM

[English](README.md) · **Polski**

Najprościej wypróbować je [w przeglądarce](https://grzegorz2047.pl/aim-language/katalog.html), bez instalacji. Wybierz program, zmień dane i kliknij **Uruchom**.

Na swoim komputerze [zainstaluj AIM](../README.pl.md#instalacja) i wpisz w głównym folderze projektu:

```sh
aim run examples/greet.onnx Ola
```

Zobaczysz `Cześć, Ola!`. Po zmianie kodu w `greet.aim` zbuduj program ponownie: `aim build examples/greet.aim`.

Każdy folder w tabelach ma obok link do opisu. Foldery nazwane `lab`, `use` i `roadmap` pochodzą z kolejnych etapów rozwoju, a liczba to zwykle numer próby lub wersji.

## Zacznij tutaj

| Przykład | Co robi |
|---|---|
| [hello.aim](hello.aim) | Najkrótszy program. Wypisuje jeden napis. |
| [greet.aim](greet.aim) | Czyta imię i wypisuje powitanie. |
| [dostawa.aim](dostawa.aim) | Podaje cenę dostawy zależną od masy paczki. Plik `dostawa.test.csv` zawiera testy. |
| [calc.aim](calc.aim) | Suma i różnica dwóch liczb. |
| [functions.aim](functions.aim) | Własne funkcje. Najmniejsza i największa liczba z podanych. |
| [sort.aim](sort.aim) | Tablica, w której program układa do ośmiu liczb. |
| [histogram.aim](histogram.aim) | Liczy zera, jedynki, dwójki i trójki. |
| [count.aim](count.aim) | Liczy wielkie litery A w tekście. |
| [spaces.aim](spaces.aim) | Zostawia jedną spację zamiast kilku. |
| [parity.aim](parity.aim) | Sprawdza, czy liczba jedynek jest parzysta. |

## Sieć neuronowa w programie

| Przykład | Co robi | Opis |
|---|---|---|
| [color.aim](color.aim) | Pyta gotową sieć o nazwę koloru. Sieć leży w folderze `models`. | [Czytaj](../docs/jezyk-w-przykladach.md) |
| [hybrid.aim](hybrid.aim) | Dwie sieci oceniają ten sam kolor. Gdy ich wspólna ocena jest niższa niż 80%, program mówi, że nie wie. | [Czytaj](../docs/hybrydy.md) |
| [train.aim](train.aim) | Uczy sieć kolorów z małej tabeli `data/colors.csv`. | [Czytaj](../docs/trening.md) |
| [digits](digits) | Odczyt cyfr z obrazków 8 × 8 i poprawianie modelu po pomyłce. | [Czytaj](../docs/cyfry.md) |
| [symbols](symbols) | Znaki plus, minus i razy. Porównanie słabszego i lepszego treningu. | [Czytaj](../docs/symbole.md) |
| [adaptive](adaptive) | Model, który poprawia się w trakcie działania. | [Czytaj](../docs/aim-3.0.md) |
| [tuning](tuning) | AIM sam wybiera wielkość sieci. | [Czytaj](../docs/dobor.md) |
| [quality](quality) | Pliki do ćwiczenia oceny i wymiany modelu. | [Czytaj](../docs/ocena.md), [więcej](../docs/wymiana.md) |
| [models](models) | Gotowe sieci dla `color.aim` i `hybrid.aim`. | [Czytaj](../docs/modele.md) |
| [data](data) | Tabele kolorów do nauki i do sprawdzenia. | [Czytaj](../docs/trening.md) |

## Większe programy

| Przykład | Co robi | Opis |
|---|---|---|
| [modules](modules) | Program podzielony na trzy pliki połączone przez `import`. | [Czytaj](../docs/moduly.md) |
| [frames](frames) | Wiele rekordów naraz. Błąd w jednym nie psuje pozostałych. | [Czytaj](../docs/ramki.md) |
| [batch](batch) | Jedno uruchomienie liczy wynik dla wielu wierszy. | [Czytaj](../docs/partie-7.md) |
| [pipeline](pipeline) | Kilka modeli połączonych w jeden plik. | [Czytaj](../docs/karta.md) |
| [decisions](decisions) | Wybór najlepszej możliwości, np. co zapakować do skrzyni. | [Czytaj](../docs/aim-6.0.md) |
| [planning](planning) | Podział zleceń na dwie drukarki przed terminem. | [Czytaj](../docs/aim-5.0.md) |
| [recognition](recognition) | Numer z obrazków, w którym cyfra kontrolna wykrywa błąd. | [Czytaj](../docs/odczyt.md) |
| [generation](generation) | Krótka wiadomość ułożona z numeru i czasu. | [Czytaj](../docs/generowanie.md) |
| [raster](raster) | Obrazy obliczane z kilku liczb: zorza i wykres. | [Czytaj](../docs/raster.md) |
| [indicator](indicator) | Lampka, która pomija pojedynczy błysk. | [Czytaj](../docs/wskaznik.md) |
| [offers](offers) | Porównanie dwóch abonamentów z opłatami. | [Czytaj](../docs/oferty.md) |

## Sieć zapisana jako kod

| Przykład | Co robi | Opis |
|---|---|---|
| [net/energia.aim](net/energia.aim) | Najmniejsza sieć `net`. Suma kwadratów trzech liczb. | [Czytaj](../docs/onnx-net-23.md) |
| [net/glosnosc.aim](net/glosnosc.aim) | Sieć z warunkiem `if`. Ścisza zbyt głośny sygnał, a cichy zostawia bez zmian. | [Czytaj](../docs/onnx-net-23.md#warunek-if) |
| [net/pomiar.aim](net/pomiar.aim) | Sieć z dwoma wyjściami. Podaje największą i średnią głośność sygnału. | [Czytaj](../docs/onnx-net-23.md#kilka-wyjść) |
| [net/uwaga](net/uwaga) | Dwie głowice uwagi, czyli części modelu językowego wybierające ważne słowa. Jedna ma losowe wagi, druga znajduje ostatnie powtórzenie słowa. Kod w trzech plikach, funkcje wołają inne funkcje. | [Czytaj](../docs/funkcje-net-25.md) |

## Małe aplikacje

| Przykład | Co robi | Opis |
|---|---|---|
| [lab6](lab6) | Porządkuje notatki po spotkaniu. | [Czytaj](../docs/laboratorium-6.md) |
| [lab7](lab7) | Ogonek. Dopisuje polskie znaki. | [Czytaj](../docs/laboratorium-7.md) |
| [lab8](lab8) | Dublety. Szuka prawie takich samych zdjęć. | [Czytaj](../docs/laboratorium-8.md) |
| [lab9](lab9) | Pauza. Skraca ciszę w nagraniu. | [Czytaj](../docs/laboratorium-9.md) |
| [lab10](lab10) | Rysik. Zamienia szkic w ikonę. | [Czytaj](../docs/laboratorium-10.md) |
| [lab5](lab5) | Mozaika z koralików na podstawie zdjęcia. | [Czytaj](../docs/laboratorium-5.md) |
| [lab3](lab3) | Gra o ławicy ryb. Każdą rybą steruje AIM. | [Czytaj](../docs/laboratorium-3.md) |
| [lab4](lab4) | Zorza polarna rysowana piksel po pikselu. | [Czytaj](../docs/laboratorium-4.md) |
| [text9](text9) | Edytor tekstu z korektą polszczyzny. | [Czytaj](../docs/tekst-edytor.md) |
| [roadmap10](roadmap10) | Czat o planie podróży i liczenie czasu nocnej zmiany. | [Czytaj](../docs/czat-podroz.md), [więcej](../docs/nocna-zmiana.md) |
| [use10](use10) | Zapasy w kuchni, wielkość tortownicy i szukanie w regulaminie. | [Czytaj](../docs/uzytkowe-10.md) |
| [use11](use11) | Ceny za jednostkę, historia pralki i sprawdzenie, co się dzieje, gdy zegar się cofnie. | [Czytaj](../docs/uzytkowe-11.md), [więcej](../docs/zegar.md) |
| [use13](use13) | Osiem krótkich zadań, np. odjazd autobusu, miary w przepisie i sprawdzenie, czy wpis naprawdę trafił na listę. | [Czytaj](../docs/aim-13.md) |

## Pomiary i próby

| Przykład | Co robi | Opis |
|---|---|---|
| [lab](lab) | Pierwszy planista drukarni i jego pomiary. | [Czytaj](../docs/laboratorium.md) |
| [lab2](lab2) | Rysowanie cyfr w pliku tekstowym. Z jego sieci korzystają inne przykłady. | [Czytaj](../docs/laboratorium-2.md) |
| [lab11](lab11) | Próba dostrojenia Rysika do jednej osoby. | [Czytaj](../docs/laboratorium-11.md) |
| [lab12](lab12) | Najdłuższy czas zadania, przy którym termin jest zachowany. Porównanie z C. | [Czytaj](../docs/laboratorium-12.md) |
| [lab13](lab13) | Wyniki próby Duetu, w której Qwen czyta notatkę, a AIM układa plan. | [Czytaj](../docs/laboratorium-13.md) |
| [benchmarks](benchmarks) | Stały zestaw programów do porównywania wersji AIM. | [Czytaj](../docs/baseline.md) |
| [performance](performance) | Czas całych programów. | [Czytaj](../docs/aim-4.0.md) |
| [cost](cost) | Koszt modelu Ogonek: rozmiar i liczba działań. | [Czytaj](../docs/koszt-modelu.md) |
| [evaluation9](evaluation9) | Zapis i wyniki oceny wersji 9. | [Czytaj](../docs/ocena-9.md) |
| [usability9](usability9) | Zadania do próby z użytkownikami. | [Czytaj](../docs/proba-uzytkownikow.md) |
| [roadmap](roadmap) | Prototypy z czasu planowania kolejnych wersji. | [Czytaj](../docs/plan-6.0.md) |
| [roadmap12](roadmap12) | Próba rozumienia różnych pytań i zgodności reguł. | [Czytaj](../docs/proba-regul-12.md), [więcej](../docs/proba-fraz-12.md) |
| [roadmap13](roadmap13) | Próba przewidywania czasu pakowania. | [Czytaj](../docs/paczki-13.md) |

## Pliki obok programów

- `.aim` to kod, który można czytać i zmieniać.
- `.safetensors` i `.onnx` o tej samej nazwie co program to ten program po zbudowaniu poleceniem `aim build`. Pozostałe takie pliki zawierają wagi lub gotowe sieci.
- `.test.csv` zawiera dane i oczekiwane wyniki dla `aim test`.
- `reference.c` i `bench.py` służą do pomiarów. Nie są potrzebne do uruchomienia programu.
