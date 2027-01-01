# Kryteria dla kilku wyjść w zwykłym `net`

Zapisane przed próbami końcowymi. Wyniki trafią do [RAPORT.md](RAPORT.md). Kryterium niespełnione zostaje
w raporcie jako niespełnione, a nie znika z tej listy.

Etap 1: jedno wejście i od 1 do 256 wyjść. Kilka wejść, `Split` i `fn` z kilkoma wynikami są poza zakresem.

1. **Obecne testy** przechodzą bez zmiany oczekiwanych wyników. Jedyny wyjątek to część o wyjściu w teście
   `test_input_and_output_cannot_be_silently_discarded`. Część o drugim wejściu zostaje. Testy, które wołają
   wewnętrzne funkcje, mogą zmienić tylko sposób wywołania. Raport podaje ich listę.
2. **Jedno wyjście** daje to samo co `main` = `e7fd640`, bajt po bajcie: kod AIM, wagi, ONNX, raporty,
   komunikaty i kody wyjścia. Sprawdza to `research/ram-kompilacja/zgodnosc.py`, rozszerzony o
   `verify --json` (bez `--cases` i z `--cases`, z `--dim`, z `if`), `inspect --json` i `run --json`.
3. **Losowe sieci** z kilkoma wyjściami: każda przyjęta daje te same bity co oryginał na wszystkich wyjściach
   dla 240 losowych danych, liczone bez udziału `verify`. Raport podaje, ile sieci przyjęto i odrzucono, oraz
   powody odmów.
4. **Sztuczne sieci** z działaniami MatMul, Gemm, Add, Relu i Sigmoid:
   - wejście `[1, 330]`, wyjścia `[1, 13]`, `[1, 15]`, `[1, 6]`,
   - wejście `[1, 96]`, wyjścia `[1, 6]`, `[1, 4]`, `[1, 5]`, `[1, 5]`,
   - wejście `[?, 384]`, wyjścia `[?, 12]`, `[?, 5]`, `[?, 1]`, z `--dim`.

   Prawdziwych plików nie ma w repozytorium. Sprawdzi je osoba odbierająca.
5. **Wykryte różnice:** zmiana tylko w ostatnim wyjściu, zamiana dwóch wyjść o tym samym kształcie, jedno
   wyjście stałe mimo zależności od danych.
6. **Wykryte zamienione nazwy:** dwie, trzy w kółko, nazwy z kropkami i nazwy, które po poprawieniu byłyby takie
   same (`a.b`, `a/b`, `a_b`).
7. **Wyjście użyte dalej w sieci** pozostaje dostępne, także w powtarzającym się fragmencie, z którego powstaje
   `fn`.
8. **Działają:** `if` jako jedno z wyjść, wyjścia różnych typów, wyjście niezależne od danych, `--names`,
   `--flat`, `--cases`. Waga używana tylko przez drugie wyjście jest poprawnie policzona w raporcie.
9. **Każda odmowa ma test.** Każdy celowo zepsuty program najpierw przechodzi w wersji niezepsutej. Odmowy:
   wejście wprost jako wyjście, to samo wyjście dwa razy, waga wprost jako wyjście, warunek `if` jako wyjście,
   zero wyjść, więcej niż 256 wyjść, przy `--dim` dowolne wyjście zależne tylko od rozmiaru, więcej niż jedno
   wejście.
10. **Całość:** cały zestaw testów AIM i testy dokumentacji. Czas i pamięć `convert` i `verify` dla jednego
    wyjścia przed zmianą i po niej w granicach rozrzutu pomiaru.

Na koniec niezależny przegląd kodu: szukamy sieci, którą AIM przyjmie, choć aplikacja dostanie inne liczby. Każda
potwierdzona taka sieć blokuje koniec pracy.
