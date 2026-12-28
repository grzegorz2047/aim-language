# AIM Language 15.0 • Co zmieni się po korekcie?

[Zamówienia od N0 do N2](https://grzegorz2047.pl/aim-language/pokolenia.html) · [Okruch](https://grzegorz2047.pl/aim-language/okruch.html) · [Tabela](https://grzegorz2047.pl/aim-language/tabela.html) · [Instalacja](cli.md) · [Pobierz wydanie](https://github.com/grzegorz2047/aim-language/releases/tag/v15.0)

## Pierwsze trzy minuty

1. **[Wybierz zamówienie](https://grzegorz2047.pl/aim-language/pokolenia.html)**. Cztery kruche paczki i dwie prezentowe wymagają 20 minut. Przy limicie 15 minut N0 się myli, N1 i N2 odpowiadają poprawnie. Dodaj jedną prezentową. Zestaw jest już przygotowany i wymaga tylko 14 minut. Zobacz, dlaczego jego wcześniejsza odpowiedź została zachowana.
2. **Cofnij N1**. Ponownie wybierz pierwszy przykład. Wraz z N1 przestaje działać N2. Strona symuluje zmianę wyłącznie w bieżącej karcie. Modele AIM pracują w WebAssembly. Do własnych pomiarów i trwałej zgody służy [CLI](ewolucja.md).
3. **[Obejrzyj próbę, która się nie powiodła](https://grzegorz2047.pl/aim-language/lekcje15.html)**. Po 20 korektach reguła wystawcy zadała mniej pytań, ale 10 błędnych propozycji zablokowało jej zastosowanie. Podświetlony tekst pokazuje, na czym oparła się reguła.

## Co działa w kolejnych etapach

| Etap | Ćwiczenie i instrukcja | Co sprawdzamy |
|---|---|---|
| 13.1 | [Rozróżnij zmianę ceny lub stanu od poprawki pola tylko do odczytu](kolumny.md) | [Składnia else if, u24le, granice i klucze CSV](../tests/test_records14.py) |
| 13.2 | [Przelicz opakowanie na gramy](schemat.md) · [formularz](https://grzegorz2047.pl/aim-language/dostawa.html) | [Schemat, gramatyka, zgodność bajtów i powtórzenie zgody](../tests/test_schema14.py) |
| 14.0 | [Stwórz HTML z własnej tabeli](tabela.md) · [porównaj dwie oferty](https://grzegorz2047.pl/aim-language/wybor.html) | [Trzy tabele, prywatność, decide i resolve](../tests/test_pack14.py) · [przeglądarki](../tools/pages_15.mjs) |
| 14.1 | [Oddziel korektę od zgody na naukę](ewolucja.md) · [przejmij sterowanie roletą](../demos/lekcje/README.md) | [Izolacja profili, pauza, symulator](../tests/test_evolve.py) |
| 14.2 | [Porównaj decyzje i prognozy czasu](ewolucja.md) · [dokumenty dwóch firm](../demos/lekcje/README.md) | [Odmowy, błędy, cytaty i reguły](../tests/test_exercises15.py) · [próba czasu i kontroli](../tests/test_evolve.py) |
| 15.0 | [Włącz N1 i N2, wycofaj zgodę, sprawdź eksport](ewolucja.md) · [słownik](../demos/lekcje/README.md) | [Odtworzenie raportu, stare sesje i przerwanie zapisu](../tests/test_evolve.py) |

Wersje pośrednie to etapy rozwoju wspólnego wydania. Każde ćwiczenie zawiera polecenia i dane demonstracyjne. Z [planu 14](plan-14.0.md) oraz [planu 15](plan-15.0.md) pochodzą źródła zgłoszeń użytkowników.

## Co rzeczywiście potrafi samodoskonalenie?

```sh
python demos/ewolucja/run.py
python demos/lekcje/pracownia.py
python demos/lekcje/ocena.py
```

Pierwszy skrypt działa w katalogu tymczasowym. Korzysta z dwóch pomiarów uczących, osobnych kontroli symulatora i jawnych zgód demonstracyjnych. Drugi pokazuje mechanikę ręcznej korekty i cofnięcia. Trzeci powtarza zamrożoną próbę językową.

| Wersja w symulatorze magazynu | Zmiany wobec poprzedniej decyzji | Błędy na 342 składy przy 15 minutach |
|---|---:|---:|
| N0 | 0 | 66 |
| N1 | 25 | 41 |
| N2 | 23 | 18 |

To wynik dopasowania kontrolowanych decyzji w fikcyjnym procesie. Poprawki przechodzą przy niezależnym potwierdzeniu każdego zmienianego wejścia. Próba nie mierzy jakości prognoz czasu ani skuteczności w rzeczywistym magazynie. Pozostałe 18 błędów pokazuje, że same różnice nie wykrywają błędów wspólnych.

W tej wersji `aim evolve` dotyczy jednego pytania o termin, trzech typów paczek, od 0 do 6 sztuk każdego typu, z wyłączeniem pustego zamówienia. Możesz zebrać własne pomiary. Dla innego terminu nadal działa bazowy program. Każda aktywacja i każdy eksport porównują 87 552 wejścia w SafeTensors oraz ONNX. Wykonanie eksportu nie wymaga profilu. Wycofanie zgody w projekcie nie usuwa już wyeksportowanych plików. Przywrócenie całej starej kopii katalogu razem ze znacznikami cofnięć może odtworzyć dawny stan.

**Swobodny tekst pozostaje eksperymentalny.** Próba na danych Antigravity i Claude’a nie spełniła warunku braku nowych błędów. W ramach wydania działanie `action` ograniczamy do jednego wpisu lokalnego z jawnymi parametrami i jednorazową zgodą. [Duet](https://grzegorz2047.pl/aim-language/lab13.html) z lokalnym Qwenem pozostaje opcjonalny. Nowe korekty nie zmieniają wag Qwena. Nie przeprowadziliśmy badania z udziałem użytkowników.

## Porównanie lokalnego Qwena na 100 notatkach

[Instrukcja, notatki i wyniki](../demos/czytnik14/README.md) obejmują jedno uruchomienie każdej notatki na CPU. Qwen2.5 0.5B Instruct GGUF zwrócił 46 dokładnych list zadań, a proste reguły 56. Po kontroli pozostało odpowiednio 6 i 22 błędów bez ostrzeżenia. Model częściej wymagał sprawdzenia wyniku. Autor notatek znał walidator. To pomoc w doborze czytnika, bez podstaw do automatycznego zatwierdzania poleceń. Formularz otrzymywał gotowe dane wzorcowe. W tej próbie nie porównywaliśmy większego Qwena ani GPU.

## Dwie aplikacje do wypróbowania

- **[Okruch](https://grzegorz2047.pl/aim-language/okruch.html)**. Zaznacz produkty, podaj liczbę osób i wybierz dwa dania. Program policzy łączne zużycie składników dla par przepisów. [Instrukcja, zastosowanie i testy](../demos/okruch/README.md).
- **[Półka](https://grzegorz2047.pl/aim-language/polka.html)**. Porównaj stan i spis. W [oddzielnym narzędziu CLI](../demos/polka/RETURNS.md) zaimportuj tylko przeliczone pozycje i oceń kolejność kontroli za zgodą. Reguła z progami może przegrywać ze zwykłym sortowaniem. Ocena nie przełącza priorytetów automatycznie.

## Powtarzanie kontroli

```sh
python -m unittest tests.test_records14 tests.test_schema14 tests.test_pack14
python -m unittest tests.test_exercises15 tests.test_evolve
python -m unittest discover -s demos/okruch
python -m unittest discover -s demos/polka
python -m unittest discover -s demos/ewolucja
python -m unittest discover -s tests
```

Testy z JavaScriptem wymagają Node.js. Do uruchomienia stron lokalnie zobacz [instrukcję testów przeglądarkowych](tabela.md). Wersje CLI i zasobów należy aktualizować razem. Nowy [format 15](format.md) odróżnia propozycję działania od zwykłego rekordu. Poprzednie profile `aim generation` zachowują własne zasady i nie dają zgody w `aim evolve`.
