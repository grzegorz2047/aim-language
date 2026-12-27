# AIM 4.5 • Czy przydzielać wszystkie prace naraz?

Na 256 kolejkach walidacyjnych osiem propozycji planisty z kolejnymi ruchami osiągnęło dolne ograniczenie w **70 przypadkach przed poprawką**. Równoległy podział na pary osiągnął je 46 razy. Po jednej poprawce każdej propozycji i dołączeniu wspólnej reguły LPT oba warianty potwierdziły **245 z 256 kolejek (95,70%)**. To remis liczbowy. Każdy z wariantów rozstrzygnął dwie kolejki, z którymi drugi sobie nie poradził.

## Powtórzenie doświadczenia

Z katalogu repozytorium wykonaj w aktywnym środowisku Pythona poniższe polecenia. [Skrypt porównawczy](../examples/planning/binary.py) uczy trzy warianty w pamięci, sprawdza zgodność ruchów z zapisanymi wagami i wypisuje JSON. Pozostawia pliki bez zmian.

```sh
python examples/planning/binary.py --seed 42 --check-weights examples/planning/proposer.safetensors
python -m unittest tests.test_binary_proposals -v
```

Dla własnych danych podaj dwie rozłączne listy kolejek w CSV. Wiersz ma zawierać od 1 do 24 całkowitych czasów w zakresie 1…255 minut. Pomiń nagłówek i zera dopełnienia. Wszystkie przestawienia jednej kolejki muszą trafić do tej samej części. Uruchom np. `python examples/planning/binary.py --train moje.csv --valid kontrola.csv --seed 77`. Sprawdzenie wag pomiń przy zmianie treningu lub ziarna, chyba że podajesz wagi przygotowane na tym samym zbiorze i z tym samym ziarnem.

W raporcie wybierz `valid.all` dla wszystkich kolejek, `valid.full` dla 24 prac lub `valid.short` dla krótszych. Wyniki to liczby potwierdzonych kolejek. `before` i `after` dotyczą ośmiu propozycji przed poprawką i po niej. `with_lpt_before` oraz `with_lpt_after` dodatkowo dopuszczają odpowiednią propozycję LPT. `first_eight_with_lpt_after` to kontrola z pierwszymi ośmioma wierszami wag bez uczenia, też z naprawą i LPT. Każda kolejka liczy się najwyżej raz.

## Co porównujemy

W każdej metodzie ziarno 42 daje tę samą pulę 128 wektorów po 24 całkowite wartości z zakresu 0…255. Wybieramy osiem wierszy do wielokrotnego użycia. Metody różnią się znaczeniem wag i sposobem zamiany ich na maskę.

- **Bity** (`bits`). Sortuj czasy malejąco. Waga dla danej rangi od 128 wzwyż kieruje pracę do A, niższa do B. Wszystkie decyzje po sortowaniu można podjąć równocześnie. To prosty wzorzec rang. Wielkość różnicy między czasami nie wpływa na przydział.
- **Pary** (`pairs`). Po tym samym sortowaniu połącz sąsiednie pozycje w pary. Pozycja z większą wagą trafia do A, druga do B. Przy równych wagach pierwsza trafia do A. W ostatniej niepełnej parze użyj obu wag do podjęcia decyzji i pomiń brakującą pracę.
- **Ruchy** (`moves`). Według [reguły planisty](planista-graf.md) dodaj do czasu przesunięcie z kolumny odpowiadającej pozycji wejściowej. Przeglądaj malejące priorytety. Każdą pracę przydziel drukarce o mniejszym dotychczasowym obciążeniu. Przy remisie wybierz A. Rzeczywiste obciążenie sumuje wyłącznie czasy.
- **LPT**. Taki sam przydział do mniej zajętej drukarki według malejącego czasu bez przesunięć. To jedna propozycja odniesienia. Wszystkie sortowania zachowują kolejność wejścia przy remisach.

Nauka to zachłanny wybór uzupełniających się wierszy z puli. Na [1024 kolejkach treningowych](../examples/planning/train.csv) bitowy algorytm dokładny wskazuje, gdzie można osiągnąć dolne ograniczenie L. Pomijamy wiersze już potwierdzone przez LPT po poprawce. Na każdym z ośmiu kroków wybieramy największą liczbę nowych potwierdzeń po poprawce. Remis rozstrzyga najpierw liczba trafień na całym rozważanym podzbiorze, następnie mniejszy numer wiersza. W `chosen` widać numery od 0, w `gains` dodatkowe potwierdzenia na kolejnych krokach. Kryterium treningu obejmuje naprawę. Wynik przed poprawką mierzymy dla tych samych ośmiu wierszy.

## Jak odczytać wyniki

Weryfikator wylicza czasy A i B z rzeczywistej maski. Wymaga poprawnej maski i równości `C = max(A, B) = L`. Dla dodatnich czasów L to większa z wartości najdłuższej pracy i połowy sumy zaokrąglonej w górę do wielokrotności wspólnego dzielnika czasów. Doświadczenie nie narzuca terminu. Poprawka wybiera najlepsze przeniesienie jednej pracy lub zamianę dwóch prac między drukarkami. Zmienia maskę wyłącznie po zmniejszeniu różnicy obciążeń. Każda z ośmiu propozycji ma jedną taką próbę. LPT w odpowiedniej kolumnie korzysta z osobnej próby.

**Wyniki na [walidacji](../examples/planning/valid.csv), 256 kolejek**

| Metoda | Przed | Po | Przed z LPT | Po z LPT | Bez selekcji, po z LPT |
|---|---:|---:|---:|---:|---:|
| Samo LPT | 37 | 154 | — | — | — |
| Bity | 3 | 240 | 39 | 243 | 230 |
| Pary | 46 | 244 | 76 | 245 | 244 |
| Ruchy | 70 | 242 | 92 | 245 | 242 |

**Dowód po poprawkach i dodaniu LPT według wielkości kolejki**

| Zbiór | Kolejki | Osiągalne L | LPT | Bity | Pary | Ruchy |
|---|---:|---:|---:|---:|---:|---:|
| Trening | 1024 | 1004 | 618 | 997 | 991 | 1001 |
| Walidacja, 24 prace | 192 | 192 | 128 | 192 | 192 | 191 |
| Walidacja, 9…23 prace | 64 | 57 | 26 | 51 | 53 | 54 |

Duża część poprawy pochodzi z dodatkowych propozycji i samej naprawy. Dla ruchów zamiana pierwszych ośmiu wierszy na wybrane w treningu zwiększyła wynik z LPT z 242 do 245, czyli o trzy kolejki. Dla par zysk wyniósł jedną kolejkę. Przy 24 pracach pierwsza ósemka ruchów z LPT rozstrzygnęła wszystkie 192 kolejki, a wybrana w treningu rozstrzygnęła 191. Na krótszych kolejkach te same warianty uzyskały odpowiednio 50 i 54 potwierdzenia.

W siedmiu kolejkach walidacyjnych żaden przydział nie osiąga L. W kolejnych czterech ruchy wraz z poprawkami i LPT nie znalazły osiągalnego dowodu. Do rozstrzygnięcia tych jedenastu przypadków potrzeba innej metody, np. [trybu dokładnego](planista-graf.md). Brak dowodu nie oznacza złego przydziału.

## Granice wniosku

Użyliśmy jednego ziarna, małej walidacji i trzech konkretnych rodzin reguł. Wzorce binarne po sortowaniu rozróżniają rangi. Inne modele przewidujące bity mogą wykorzystywać więcej cech. Równy budżet propozycji i poprawek nie oznacza równego czasu obliczeń. Badanie mierzy jakość, pomija opóźnienie i nie używa odłożonego testu z ziarnem 501. Bity i pary są wariantami badawczymi w Pythonie. Do grafu AIM 5.0 trafia wariant kolejnych ruchów.

Pliki wejściowe z doświadczenia można porównać z polami `sha256` w raporcie. Trening ma skrót `8b934fc95c391fe5886713e62dbcd5c4bfdfd63f895c1094d8f8aa9b742959af`, walidacja `d89988e5754f0304c242e7496714e0a623cb6421586b97f51f7f9f4eea5506e7`. W obu częściach liczba unikalnych grup jest równa liczbie wierszy.

[Testy](../tests/test_binary_proposals.py) porównują maski i dowody z niezależnym obliczeniem, sprawdzają remisy, nieparzystą liczbę prac, zgodność z wynikami planisty i brak wpływu walidacji na dobór wag.
