# AIM Lab 12 · Ile czasu może zająć jedno zadanie?

W [Duecie](laboratorium-13.md) wpisz czasy 12, 12, 8, 8 i 8 minut z limitem 25. Po obliczeniu planu wybierz pierwsze zadanie i kliknij **Sprawdź**. Może trwać maksymalnie **13 minut**, jeżeli ponownie rozdzielimy wszystkie zadania. Sam podział ustala [shop.aim](../examples/planning/shop.aim), program dwóch równoległych stanowisk z dokładnym rozwiązaniem, propozycją wyuczoną oraz weryfikacją. Sprawdzenie trwania zadania powtarza ten program dla innych danych.

## Pomysł

Skrócenie zadania nie unieważnia możliwego podziału, więc maksimum w zakresie 1…255 można znaleźć przez wyszukiwanie binarne. Gdy nie mieści się nawet jedna minuta, zwracamy 0. Podział zadań może się zmieniać, a wyniku dla jednego zadania nie można dodawać do zapasu wyliczonego dla drugiego.

Oznaczmy limit każdej osoby przez `D`, sumę pozostałych czasów przez `T`, a ich największy wspólny dzielnik przez `g`. Przy pustej liście pozostałych zadań przyjmujemy `g = 1`. Zwykła granica dla czasu wybranej czynności wynosi `2D − T`. Jest zbyt optymistyczna, jeśli pozostałe zadania trwają po 5, 10 czy 15 minut. Osoba bez wyróżnionego zadania może wypełnić co najwyżej `D − (D mod g)` minut. Stąd ostrzejsza granica

```text
min(255, D, 2D − T − (D mod g))
```

[Implementacja w aplikacji](../site/lab13-core.mjs) najpierw pyta rzeczywisty model AIM, czy granica jest osiągalna. Gdy jest niedodatnia, sprawdza jedną minutę. Jeśli potrzeba, przeszukuje niższe wartości. Brak rozstrzygnięcia nie jest traktowany jak niewykonalność.

## Wynik

**Wyspecjalizowany C zdecydowanie wygrywa.** Pomysł z dzielnikiem i sprawdzeniem granicy dał natomiast od 3,16 do 6,12 razy krótszy czas względem początkowej pętli z tym samym ONNX. Wszystkie grupy zawierały po 48 różnych pytań. Podano medianę czasu całej partii w mikrosekundach. Użyto wspólnego, rozgrzanego procesu Pythona na CPU.

| Dane | ONNX bisekcja | ONNX zwykła granica | ONNX z NWD | SafeTensors z NWD | C bisekcja | C bezpośrednio | C bezpośrednio z NWD |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5–12 zadań, wielokrotności 5 | 124 263,7 | 153 631,0 | 39 257,0 | 18 047,9 | 28,2 | 21,2 | 16,7 |
| 24 zadania, 1…255 | 94 361,7 | 27 993,3 | 26 875,3 | 16 286,9 | 49,8 | 26,3 | 17,5 |
| 24 zadania, wielokrotności 15 | 486 865,2 | 497 061,1 | 79 580,8 | 29 500,4 | 98,7 | 38,0 | 27,9 |

Pierwsza i ostatnia grupa pokazują pułapkę. Sama granica `2D − T` ograniczyła liczbę wywołań z 345 do 285 oraz z 384 do 287, ale czas wzrósł. Koszt jednego wywołania zależy od tego, którą ścieżkę wykona model. Z NWD pozostało odpowiednio 69 i 48 wywołań. W drugiej grupie wystarczyło 48. W żadnym z 144 pytań nie zmienił się wynik względem niezależnego wzorca.

[Wersja C](../examples/lab12/limit.c) używa tablicy bitów osiągalnych sum. Sprawdza też wariant bez wyszukiwania. Wylicza największą sumę pozostałych zadań `M ≤ D`, którą da się przydzielić jednej osobie. Dla drugiej zostaje `T − M` oraz wybrane zadanie, zatem maksymalny czas wynosi `D − T + M` po ograniczeniu do 0…255. NWD pozwala zmniejszyć tablicę. Implementacja pomija nieosiągnięty koniec tablicy i przerywa po trafieniu w cel. Wariant dla małych terminów mieści się w jednym słowie 64-bitowym.

Każda metoda otrzymuje te same rekordy po 28 bajtów i daje jeden bajt czasu. C dostaje spójną partię jednym wywołaniem ctypes, pętla AIM działa w Pythonie i przekazuje pojedyncze wejścia 27-bajtowe do istniejącego planisty. AIM oblicza też przydział i drogę uzyskania wyniku. C może pominąć przydział, bo nie wchodzi on do odpowiedzi na pytanie. To porównanie sposobów realizacji funkcji użytkowej. Nie izoluje kosztu języka ani nie mierzy czasu Qwen, przeglądarki czy telefonu.

## Powtórzenie pomiaru

Z katalogu projektu, w środowisku AIM z GCC dostępnym w PATH, użyj nowej nazwy pliku.

```console
python examples/lab12/limit.py -o moja-proba.json
python -m unittest -v tests.test_lab12_limit
```

[Końcowe dane](../examples/lab12/final.json) zawierają rekordy, odpowiedzi, kolejność i czasy. Dwie rundy rozgrzewki, 11 mierzonych w losowej kolejności. Materiał syntetyczny, ziarna 1201–1203, limity bliskie połowie sumy pozostałych zadań. Na współdzielonym komputerze czas zależy od obciążenia. Dla pierwszej grupy p95 z NWD wyniosło 44 175,7 µs dla ONNX i 44,5 µs dla C, przy tak małej liczbie rund p95 jest maksimum. Dwie próby rozpoznawcze [przed](../examples/lab12/results.json) i [po dodaniu NWD](../examples/lab12/gcd.json) zawierają po 13 pomiarów, wliczając pierwsze dwa wywołania. Oznaczenie liczby rund skorygowano zgodnie z zachowanymi próbkami.

Windows 11, Intel Core Ultra 5 226V, pojedynczy wątek, GCC 16.2.0 z `-std=c17 -O3 -march=native -Wall -Wextra -fPIC -shared`. Poza pomiarem zapytań kompilacja AIM trwała 169,3 ms, wczytanie sesji ONNX 32,8 ms i odczyt SafeTensors 0,059 ms. Budowa biblioteki C trwała 309,7 ms, jej załadowanie 12,8 ms. Warto rozważyć w AIM operację liczącą od razu maksymalny dostępny czas przez osiągalne sumy. W tej wersji nie zmieniano kompilatora.
