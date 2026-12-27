# Propozycja AIM 5.0 • Program, który sprawdza własne decyzje

**Stan projektu** · To propozycja kolejnego etapu po [AIM 4.0](plan-4.0.md). Możesz dziś uruchomić [model odniesienia w Pythonie](../examples/roadmap/balance.py). Kompilator 3.0 nie obsługuje jeszcze opisanych niżej konstrukcji.

## Co będzie można zrobić

W [pierwszej drukarni AIM Lab](laboratorium.md) pytaliśmy, ile stanowisk potrzeba do wykonania jednakowych odbitek. Teraz mamy dwie drukarki, a każde zlecenie ma inny czas wykonania. Chcemy przekazać kolejkę i uzyskać konkretny podział pracy oraz najkrótszy możliwy czas realizacji. Po dodaniu nowego zlecenia można ponownie przydzielić prace, których jeszcze nie rozpoczęto.

**Cel języka** · Autor dostarcza przykłady albo funkcję obliczającą dobre rozwiązania, opisuje ograniczenia i warunek uznania wyniku. Na tej podstawie przygotowuje model proponujący kilka przydziałów. Skompilowany program sam je sprawdza, potrafi uruchomić dokładny algorytm i jawnie zgłosić brak rozstrzygnięcia. Do przeniesienia wystarcza jeden ONNX lub SafeTensors z ogólnym wykonawcą. Wagi modelu, stałe ograniczeń i struktura obliczeń są dostępne do inspekcji.

Pierwszy zakres to problemy o stałych limitach i z jawnym kryterium poprawności. W przykładzie drukarni gwarancja dotyczy podanych czasów pracy. Nie obejmuje nieznanych przyszłych awarii, kosztu zmiany papieru ani błędu prognozy czasów.

## Wypróbuj zadanie dzisiaj

W katalogu repozytorium z Pythonem 3.10 lub nowszym wykonaj poniższe polecenia. Skrypt referencyjny korzysta wyłącznie z biblioteki standardowej.

```sh
python examples/roadmap/balance.py --jobs 3 3 2 2 2
python examples/roadmap/balance.py --jobs 1 3 3 3 5 5
python examples/roadmap/balance.py --jobs 3 3 4
python examples/roadmap/balance.py --sample 10000 --seed 42
python -m unittest tests.test_roadmap_balance -v
```

Pierwszy przykład da się rozwiązać w sześć minut. Jedna drukarka wykonuje prace 3 + 3, druga 2 + 2 + 2. Łącznie jest 12 minut pracy. Dwie drukarki nie mogą wykonać jej szybciej niż w sześć minut. Wynik zawiera wszystkie informacje potrzebne do sprawdzenia tego rozumowania.

| Kolejka w minutach | Dolne ograniczenie | Najpierw najdłuższe (LPT) | Po jednej poprawce | Optimum |
|---|---:|---:|---:|---:|
| 3, 3, 2, 2, 2 | 6 | 7 | 6 | 6 |
| 1, 3, 3, 3, 5, 5 | 10 | 11 | 11 | 10 |
| 3, 3, 4 | 5 | 6 | 6 | 6 |

Drugi przykład pokazuje kolejkę, w której warto poszukać lepszej propozycji. W trzecim dolnego ograniczenia nie da się osiągnąć. Wynik 6 jest optymalny, lecz sama kontrola sumy tego nie potwierdzi. Potrzeba dokładnego obliczenia lub odpowiedzi `UNKNOWN`. Gdy klient wymaga terminu pięciu minut, dopiero pełne obliczenie potwierdzi niewykonalność.

### Umowa zadania

- Od 0 do 24 zleceń, każde trwa 1…255 całych minut. Dwie identyczne drukarki są wolne w chwili 0. Wszystkie prace dostępne są od początku, bez dzielenia, przerw i kosztu przezbrojenia. Na danej drukarce wykonujemy je w kolejności z wejścia.
- W planowanym formacie wejściowym pierwszy bajt podaje liczbę prac, za nim są 24 pola czasu. Niewykorzystany ogon musi być zerowy. Numer pozycji identyfikuje pracę, także gdy czasy są identyczne. Pusta kolejka jest poprawna. Opcjonalny termin D przekażemy w dwóch kolejnych bajtach, młodszy bajt pierwszy. Kod 65535 oznacza brak terminu. Skrypt porównawczy przyjmuje listę samych czasów i nie ocenia terminu.
- Bit i maski równy 1 kieruje pracę i do A, zero do B. Odrzucamy bity spoza kolejki. Dla każdej propozycji program od nowa liczy obciążenia A i B oraz czas `C = max(A, B)`. Suma czasów nie przekracza 6120, więc obliczenia mieszczą się w `u16`. Zwracamy maskę, obciążenia, czas i rodzaj rozstrzygnięcia.
- Niech S oznacza sumę czasów, p najdłuższą pracę, a g największy wspólny dzielnik czasów. Używamy `L = max(p, g × ceil(S / (2 × g)))`. Każda drukarka wykonuje całe prace i kończy po wielokrotności g minut. Dla pustej kolejki L = 0. Poprawna maska i równość C = L wystarczą do potwierdzenia optimum.
- Po nieudanej próbie potwierdzenia algorytm dokładny wyznacza wszystkie osiągalne sumy prac do `floor(S/2)` i odtwarza najlepszy podział. Wystarczy 3061 pozycji na krok i najwyżej 24 kroki. [Wersja Pythona](../examples/roadmap/balance.py) trzyma osiągalne sumy w bitach liczby całkowitej. Jest to również szybki konkurent do pomiarów.
- Przykładowe maski 3 i 28 dla pierwszej kolejki dają ten sam czas. Przy porównywaniu różnych algorytmów sprawdzamy wykonalność i czas. Przy wykonywaniu tych samych wag w obu formatach wymagamy też tej samej maski i ustalonego rozstrzygania remisów.

### Ile dają same reguły

W pierwszej próbie wygenerowaliśmy 10 000 kolejek po 24 niezależne czasy z rozkładu jednostajnego 1…255, ziarno 42. LPT przydziela najdłuższą pozostałą pracę do mniej obciążonej drukarki. Drugi wariant wybiera najlepszą pojedynczą zamianę dwóch prac między drukarkami lub przeniesienie jednej pracy.

| Metoda | Optimum potwierdzone dolnym ograniczeniem | Udział |
|---|---:|---:|
| LPT | 1730 / 10 000 | 17,30% |
| LPT z jedną poprawką | 6769 / 10 000 | 67,69% |
| Dokładne obliczenie | 10 000 / 10 000 | 100,00% |

Są to wyniki algorytmów w Pythonie. Sieć pozostaje do przygotowania. W tym zbiorze każde optimum osiąga dolne ograniczenie. Dlatego zbiór jest przydatny do projektowania, a zbyt łatwy do testowania odmów. Do niezależnej oceny użyjemy również krótkich kolejek, powtarzających się czasów, pojedynczych bardzo długich zadań, niewykonalnych terminów i przykładów, w których optimum przewyższa L.

## Jak program będzie podejmował decyzję

Poniżej pseudokod docelowego zachowania. Nazwy funkcji i sposób zapisu stanowią propozycję.

```text
sprawdź format kolejki
oblicz dolne ograniczenie L
jeżeli podano termin D i L > D, zwróć INFEASIBLE
zbuduj podział LPT i najwyżej 8 propozycji sieci
dla każdej poprawnej maski policz A, B i C na podstawie wejścia
jeżeli najlepsze C = L, zwróć OPTIMAL z maską i czasami
jeśli tryb szybki, zwróć UNKNOWN
przeprowadź dokładne obliczenie i odtwórz przydział
jeżeli podano termin D i optimum > D, zwróć INFEASIBLE
zwróć OPTIMAL z maską i czasami
```

`UNKNOWN` oznacza brak potwierdzenia w przewidzianej ścieżce. `INFEASIBLE` wymaga dowodu, że terminu nie da się dotrzymać. Błąd danych lub błąd techniczny ma oddzielny status. Błędne maski nie mogą trafić na wyjście. Gdy poprawnej propozycji nie ma, pozostaje algorytm dokładny albo jawny brak rozstrzygnięcia. Sieć nie dostaje uprawnień do oznaczenia własnej odpowiedzi jako optymalnej.

## Kolejność wdrażania

| Etap | Co dostaje użytkownik | Test odbioru | Dokumentacja po polsku |
|---|---|---|---|
| 4.1 | Typy rekordów z liczbą aktywnych elementów i stałym limitem | Kolejki o długości 0, 1, 24 i 25. Złe dopełnienie, czas 0 oraz błędna maska. Sprawdzenie limitów przed budową grafu | Jak zakodować dane i odczytać przydział |
| 4.2 | Operacje tensorowe na maskach i wektorach, suma w szerszym typie, min, max i wybór indeksu | Wyniki dla pustego wektora, równych wartości i maksymalnej sumy 6120. Tym samym wejściom odpowiadają identyczne rozstrzygnięcia remisów | Jak zapisać ograniczenia bez utraty precyzji |
| 4.3 | Ograniczona pamięć robocza, odczyt, aktualizacja oraz odtwarzanie decyzji w grafie | Tablica osiągalnych sum dla 24 prac, odmowa kompilacji po przekroczeniu budżetu. Sprawdzenie, że kolejny rekord zaczyna z pustą pamięcią | Jak czytać raport liczby kroków i bajtów pamięci |
| 4.4 | Dokładny algorytm AIM jako punkt odniesienia i nauczyciel | Dla małych kolejek porównanie z pełnym przeglądem podziałów, dla 10 000 większych z niezależnym skryptem Pythona. Obie wersje modelu działają poza repozytorium | Jak zdefiniować cel, termin i wynik referencyjny |
| 4.5 | Tworzenie przykładów treningowych z rozwiązanych zadań i model proponujący przydziały | Rozłączne grupy treningowe, walidacyjne i testowe. Permutacje jednej kolejki pozostają w tej samej grupie. Porównanie z LPT oraz LPT z poprawką | Jak uniknąć przecieku danych i równoważnych etykiet |
| 4.6 | Ocena do ośmiu propozycji w partii oraz niezmienny weryfikator | Wymuszone błędne maski, zamiana drukarek, zbyt krótki termin i fałszywie podany czas. Zero zaakceptowanych błędnych rozstrzygnięć | Jak odróżnić poprawny plan od dowodu optymalności |
| 4.7 | Tryb szybki z odmową oraz tryb dokładny z obliczeniem pozostałych przypadków | Dla 3, 3, 4 i terminu 5 najpierw `UNKNOWN`, potem `INFEASIBLE`. Dla terminu 6 wynik dokładny to `OPTIMAL`. Profil potwierdza pominięcie kosztownej ścieżki po dowodzie | Kiedy dopuścić odmowę, jak ponowić zapytanie |
| 4.8 | Poprawianie propozycji na podstawie trudnych kolejek i audyt wag | Wymiana modelu proponującego podział zachowuje weryfikator, algorytm dokładny i reguły terminów. Próbna zmiana weryfikatora zatrzymuje publikację | Jak aktualizować model, sprawdzić regresję i wrócić do poprzedniego |
| 4.9 | Demonstrator planisty z osobnym raportem jakości i wydajności | Nowe rozkłady czasów, uszkodzone propozycje, wyczerpanie budżetu, pomiar całego programu. Porównanie z szybką implementacją bitową i z wariantem AIM bez sieci proponującej | Jak odtworzyć eksperyment i wybrać wariant |
| 5.0 | Stabilny język do generowania i sprawdzania planów, przykładowe modele i narzędzia | Dotychczasowe zestawy zgodności, nowe zadania planowania, dwa systemy operacyjne i test samodzielnego grafu po usunięciu danych treningowych | Specyfikacja, poradnik migracji z 4.0 oraz instrukcja dodania nowego zadania |

## Jak ocenimy, czy warto użyć sieci

1. **Poprawność**. W trybie dokładnym wszystkie prawidłowe wejścia w zakresie muszą dać rozstrzygnięcie zgodne z odniesieniem. W szybkim dopuszczamy odmowy. W obu wymagamy zera fałszywych potwierdzeń oraz zera błędnych odmów oznaczonych jako niewykonalność. Porównanie z testami nie zastępuje uzasadnienia matematycznego warunku akceptacji.
2. **Przydatność**. Proponowany cel na nowym, zamrożonym zbiorze 24 zleceń to potwierdzenie optimum bez dokładnego przeglądu w co najmniej 85% przypadków i o co najmniej 10 punktów procentowych częściej niż LPT z jedną poprawką na tym samym zbiorze. Oddzielnie podajemy odsetek niewykonalnych terminów i odmów dla każdej trudnej grupy. Zbiór z ziarnem 42 nie wchodzi do tego testu.
3. **Koszt**. Mierzymy przygotowanie wag, p50, p95, liczbę rozstrzygniętych kolejek na sekundę, szczyt pamięci i częstość dokładnego przeliczenia. Do czasu wliczamy tworzenie propozycji, sprawdzanie i wszystkie powtórki. Równe budżety liczby kandydatów obowiązują też metody bez sieci. Jeśli bezpośrednia metoda dokładna wygrywa, pozostaje wariantem domyślnym dla tego zadania.
4. **Przenośność**. Graf nie potrzebuje wywołania funkcji Pythona do sprawdzania odpowiedzi ani wykonywania algorytmu dokładnego. Kontrolujemy rozmiar tablic roboczych osobno od parametrów uczonej sieci. Dla stałej wielkości partii pamięć nie może rosnąć z liczbą poprzednich kolejek.

### Co musi pozostać niezależne od uczenia

Weryfikator i ścieżka dokładna muszą używać zweryfikowanego wejścia i wyłącznie jawnych propozycji. Wartości takie jak suma czasów, granica L czy termin pochodzą z danych wejściowych i nie mogą być zastąpione oceną sieci. Test mutacyjny podmienia wszystkie propozycje na puste przydziały, maski z obcymi bitami i pozornie pewne błędne wyniki. Każda zmiana uprawnień lub reguł blokuje aktualizację.

W AIM 3.0 [uczenie](uczenie.md) koryguje ostatnią warstwę klasyfikatora. Przydział 24 prac nie mieści się w jednej głowicy o 256 klasach. Projekt 5.0 wymaga wielu decyzji binarnych albo modelu wybierającego kolejne ruchy. Zaczniemy od porównania obu metod w 4.5 przed ustaleniem formatu wag. Nie zakładamy, że większa sieć usunie potrzebę dokładnego algorytmu.
