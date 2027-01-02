# Połączenie doboru paczek (6.48) z wczytywaniem po kawałku (6.49)

Plan z 2026-12-30. Wymaga zgody użytkownika wklejonej w sesji Codexa. Numer etapu nada Codex. Wynik: jedna lokalna gałąź, sprawdzona zgodność i pamięć. **Bez pomiaru szybkości i bez `main`.**

## Dlaczego osobny krok
- 39d94be i 915b565 wyszły osobno z db9de6c. Nigdy nie działały razem, więc połączony program nie dziedziczy żadnego z dwóch wyników.
- 6.48 sprawdził 109 przypadków, ale ze starym wczytywaniem i biblioteką 6.46 (`ac2fa493…`).
- 6.49 zmierzył pamięć z nową biblioteką (`f9fd73e5…`), ale tylko dla dwóch tekstów o długości 32 i 200.

## Krok 1: gałąź
1. Nowa lokalna gałąź i osobny katalog na E:, z 39d94be i 915b565. Zestawy plików są rozłączne, a próbne scalenie nie dało konfliktu.
2. 6.51 nie wchodzi, bo niczego tu nie zmienia.
3. Jądra SYCL i oba pliki C++ bez zmian. Użyć istniejącej biblioteki 6.49 o sumie `f9fd73e5c7ffa469c6449f2b6dea61e2823a9159bd789d9e7b3b88ec26454489`.
4. Istniejące programy 6.48 i 6.49 zostają bez zmian, żeby dawne wyniki dało się odtworzyć. Połączenie to nowy, mały program z testami.

**Dwa miejsca styku:**
- Oba kody czytają `args.mode`, w 6.48 jako `audit`/`generate`, w 6.49 jako `baseline`/`projections`/`stream`. Sposób wczytywania potrzebuje osobnej nazwy.
- 6.48 przyjmuje tylko bibliotekę 6.46. Nowy program przyjmuje tylko 6.49.

## Krok 2: testy bez karty
- Dobór paczki i reguły `down` dla każdej długości 1–256 przechodzi przez nowy program, nie tylko przez moduł reguły.
- Puste, za długie i błędne wejście oraz za dużo przewidywań: odmowa przed otwarciem wag.
- Zła suma biblioteki, inna karta lub sterownik, zmieniony bajt w wagach: błąd i brak odpowiedzi.
- Nie powstaje sesja ONNX.
- Dotychczasowe testy 6.48 i 6.49 przechodzą bez zmian w nich.

## Krok 3: zgodność na karcie
Jeden proces, wczytywanie po kawałku, szybka generacja zawsze przed pełnym audytem, sąsiednie teksty z innym pierwszym tokenem.
- 106 przypadków z `dev6.45/native.json` i 3 z `dev6.48/extra-native.json`. Wzorce ONNX już istnieją, nie liczymy ich od nowa.
- Porównanie bitowe: tokeny, logity i KV po każdym kroku, pełne logity prefill.
- Pierwsza różnica kończy próbę i zostaje w raporcie.

## Krok 4: pamięć na karcie
Osobne procesy, bez audytu przed odczytem szczytu.
1. **Porównanie z 6.49:** cztery świeże procesy połączonego programu, kolejno dawne wczytywanie, po kawałku, po kawałku, dawne. Te same dwa teksty i liczba generacji co w 6.49.
2. **Zwykłe użycie:** po jednym świeżym procesie dla długości 10 (polski przykład), 32, 200 i 256. Program zostawia tylko tokeny i ostatni wiersz logitów. Nie przechowuje logitów wszystkich kroków ani nie odczytuje KV. Tokeny porównać ze wzorcem po odczycie szczytu.

Podać osobno szczyt WS, bieżący WS, szczyt commit i pamięć karty. Liczników nie dodawać.

**Cel: szczyt WS poniżej 700 MiB** w każdym procesie wczytującym po kawałku.

## Zatrzymanie i powtórki
- Różnica bitowa, inna karta, zdarzenie 506 lub szczyt od 700 MiB: zatrzymać się, zapisać wynik i zapytać. Bez dostrajania w tym samym kroku.
- Każda próba na karcie jest wykonywana raz. Jedno powtórzenie jest dozwolone tylko przy błędzie technicznym przed pierwszym wynikiem, z podaniem przyczyny. Wszystkie pliki zostają.
- Blokada wygaszania ekranu na czas prób i kontrola zdarzeń jak w `series49.py`. Cisza na busie przed pracą na karcie i „wolne” po niej.

## Bez szybkości
Nie zapisywać tok/s ani TTFT w nowych raportach i niczego z nich nie wnioskować. Granica 8/16 pozostaje hipotezą poza 32 i 200. Kalibracja i porównanie z ONNX to osobna decyzja użytkownika.

## Opis
Krótki dokument: co połączono, jak uruchomić, wyniki zgodności i pamięci, czego nie zmierzono. Przy okazji dopisać definicję `Get-FileDigest` w `sycl-smol-stream49.md`.

## Gotowe, gdy
Testy zielone, 109/109 zgodnych, tabela pamięci z ośmiu procesów, lokalny commit, raport i surowe pliki na E:. Potem przegląd Claude z surowych plików i świeżej kopii kodu.

## Prognozy
| Co | Prognoza | Pewność |
|---|---|---|
| 109/109 zgodnych | tak | 97% |
| Szczyt WS przy układzie z 6.49, po kawałku | 675–690 MiB | 90% |
| Szczyt WS przy zwykłym użyciu | 655–675 MiB | 80% |
| Szczyt WS z dawnym wczytywaniem | 780–795 MiB | 90% |

## Granice
Bez zmian w `main`, wypychania, tagu, wydania, wdrożenia i pobierania. Oryginalny ONNX domyślny. Duże pliki na E:.
