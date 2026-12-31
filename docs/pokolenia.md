# AIM 12.2 • Model proponuje następne wagi

Trzy kruche paczki zajęły dziewięć minut, a model przewidywał sześć. Program oblicza poprawkę czasu jednej sztuki z dwóch do trzech minut. W projekcie możesz zobaczyć jej skutki przed użyciem i wrócić do wcześniejszej wersji.

[Porównaj modele](porownanie-13.md) · [Zapytaj o rozstrzygający pomiar](rozmowa-pakowanie.md) · [Deklaracja](../demos/generations/packing.gen)

## Najkrótsza próba

Po instalacji zależności w repozytorium wykonaj

```sh
python demos/generations/demo.py
```

[Skrypt](../demos/generations/demo.py) sam przechodzi przez potwierdzenia tylko w symulacji na fikcyjnych danych, w osobnym katalogu tymczasowym. Otwiera projekt ponownie między etapami. Pierwszą propozycję odrzuca z powodu sześciu pogorszeń. Kolejne zmniejszają sumę błędów na 60 kontrolach z 305 przez 215 i 121 do 27 minut. Po pomiarze kompletu i osobnej zgodzie na dodatek spada ona do zera. Symulator zna prawdziwą regułę dla całej dziedziny.

## Własny przebieg z trzema zgodami

Wybierz **nowy** katalog na projekt. Poniżej działasz w trybie symulacji. Po instalacji pakietu działa polecenie `aim`. W katalogu repozytorium możesz je też zastąpić przez `python aim.py`.

```sh
aim generation init Sklep --source demos/generations/packing.gen --simulator
aim generation predict Sklep 0 3 0
aim generation status Sklep --json
```

A, B i C oznaczają zwykłe, kruche i prezentowe paczki. Po 0–6 sztuk, przynajmniej jedna łącznie. Wersja N0 odpowie `6`. W wyniku `status` znajdziesz `revision`. Jeśli chcesz zachować samodzielny model początkowy, zastąp `REWIZJA_0` tą wartością.

```sh
aim generation export Sklep N0.onnx --confirm REWIZJA_0
```

**1. Zezwól na użycie konkretnego pomiaru.**

```sh
aim generation propose Sklep 0 3 0 9 --confirm
```

Trzy pierwsze liczby to skład, ostatnia to całkowity czas w minutach. Program zapisze pomiar i zwróci `id`, prognozę przed i po zmianie oraz proponowane współczynniki. W miejsce `ID` wstaw uzyskaną wartość. Nadal działa N0. Jeśli skład pomiaru wybrano na podstawie aktywnej wersji, dodaj `--derived`, aby po cofnięciu zgody usunąć również tę zależność.

**2. Zezwól na próbę porównawczą.**

```sh
aim generation compare Sklep ID --confirm --json
```

Sprawdź `controls`, `census`, `baselines`, `diff` i `blocks`. Raport pokazuje czas porównania, rozmiary modeli, kontrprzykłady oraz dokładne zmiany decyzji. Przy pierwszej poprawce 26 z 342 zamówień przechodzi na drugą stronę progu 15 minut. Nadal działa N0. `receipt` identyfikuje dokładną ocenę i model. Wartość `null` oznacza blokadę.

**3. Włącz obejrzany wariant.**

```sh
aim generation activate Sklep --confirm KWIT
aim generation predict Sklep 0 3 0
```

Wstaw `receipt` zamiast `KWIT`. Przed przełączeniem AIM ponownie kompiluje model, sprawdza jego rodzica, pomiary, ważność zgód, budżet i wyniki. Dopiero teraz odpowiedź zmienia się na dziewięć minut. Jeżeli rezygnujesz, nie uruchamiaj `activate`. Aby usunąć pomiar, użyj `revoke`. Nowa propozycja unieważnia poprzedni kwit, a sam pomiar pozostaje w historii do wycofania lub wygaśnięcia.

Eksport ma osobne potwierdzenie. Z wyniku po aktywacji odczytaj nowe `revision`. Nazwa pliku musi być wolna.

```sh
aim generation export Sklep N1.safetensors --confirm REWIZJA_1
aim diff N0.onnx N1.safetensors --deadline 15 --json
aim run N1.safetensors --bytes 0 3 0
```

Ostatnia komenda zwraca bajt o wartości 9, który terminal może wyświetlić jako tabulator. Do odczytu liczbowego służy `generation predict`. Wyeksportowane modele mają wejście `uint8[B,3]` i wyjścia `output uint8[B,1]`, `length` oraz `status`. Pusty lub zbyt duży skład daje długość zero. Model samodzielnie prognozuje czas i nie przechowuje historii ani mechanizmu uczenia.

## Deklaracja i granice działania

```text
generation packing {
    base [2, 2, 2]
    target packing.minutes[3] in 1..10
    update step
    verifier order
    compare all Order
    budget rounds 4, examples 64, delta_bytes 65536
    activate confirm
}
```

`generation init --source` przyjmuje wyłącznie powyższy profil `packing`. Możesz ustawić trzy początkowe liczby całkowite od 1 do 9 i budżety. `1..10` wyklucza 10. Bez `--source` obowiązują trzy aktywacje, 64 pomiary i 65 536 bajtów. W przykładzie przewidziano czwartą aktywację dla rozszerzenia. Deklaracja należy do `generation`. Standardowe `aim build` pozostaje przeznaczone dla programów wykonywalnych.

- [Graf AIM](../aim_lang/learn/generations_model.py) `step` otrzymuje skład, trzy parametry, opcjonalny dodatek, pomiar i flagę rozszerzenia. Wystawia obecną prognozę i kandydaturę wag. Jeżeli bezwzględny błąd przekracza połowę liczby sztuk, koryguje tylko obecne typy o minutę w kierunku pomiaru. Parametry pozostają w zakresie 1–9. Jedynym dodatkowym parametrem jest zgłaszany osobno dodatek za komplet od 1 do 3 minut, domyślnie wyłączony.
- [Python](../aim_lang/learn/generations.py) sprawdza maskę i limit zmiany, kompiluje kopię i testuje ją w ONNX oraz SafeTensors. Limit `delta_bytes` jest zachowawczy i obejmuje całą parę plików kandydata. Budżet to do 16 aktywacji i 64 przyjętych pomiarów, także po cofnięciu. Osobny komplet kontroli nie wchodzi do tego licznika. Ocena przekraczająca 30 sekund po wykonaniu obliczeń nie dostaje zgody na aktywację.
- Stały program `order` i niezależne obliczenia Python muszą się zgodzić. Potrzebny jest pełny [raport różnic](porownanie-13.md), spadek sumy błędów bez pogorszenia żadnej kontroli oraz brak nowych błędnych rozstrzygnięć terminu 15 minut. Ta sama reguła obowiązuje dla pełnego zestawu znanych czasów. `--limit 100` umożliwia obejrzenie częściowego porównania bez kwitu.
- `baselines` podaje na kontrolach błędy pierwszej i najlepszej wcześniejszej wersji oraz prostej metody dzielenia czasu osobnej partii przez liczbę sztuk. To punkty odniesienia. Aktywacja wymaga poprawy względem bieżącej wersji. Na przykładzie symulatora proste dzielenie osiąga taki sam wynik jak trzecia runda.

## Próba prywatna

Pomiń `--simulator` podczas tworzenia projektu, aby używać własnych pomiarów. Domyślna ważność każdego wpisu to 30 dni. `--ttl-days` przyjmuje 1–365. Wpisuj wyłącznie faktycznie zmierzone czasy. `--confirm` jest Twoim oświadczeniem. AIM nie ma możliwości potwierdzenia źródła pomiaru w realnym magazynie.

Po jednym pomiarze możesz obejrzeć zmianę prognoz. Do oceny użyj `--checks kontrole.csv` przy `compare` i ponownie przy `activate`. CSV bez nagłówka ma kolumny A, B, C, czas w minutach, np. `0,3,0,9`. W tym ograniczonym trybie do aktywacji potrzebujesz **oddzielnych pomiarów kontrolnych dla wszystkich 342 kombinacji**. Każda kombinacja występuje raz. Te same składy mogą wystąpić przy nauce i kontroli, ale czas do kontroli należy zmierzyć niezależnie. Bez tego pozostaje raport. Plik nie jest kopiowany do historii. Operator odpowiada za jego przechowywanie i usuwanie.

Przyjęte czasy muszą być zgodne z kontrolami. Niedokładne pomiary lub nieustalona przyczyna rozrzutu zatrzymują aktywację. Do warunkowej analizy służy [rozmowa o terminie](rozmowa-pakowanie.md). Zestaw 60 kontroli w symulacji jest stałym panelem porównawczym. Dodatkowo sprawdzana jest cała dziedzina z tym samym symulatorem. Nie jest to badanie skuteczności poza tą rodziną.

## Powrót i usuwanie

```sh
aim generation status Sklep --json
aim generation rollback Sklep N0 --confirm
aim generation revoke Sklep ID --confirm
```

`rollback` odcina nowsze pokolenia. `revoke` usuwa konkretny pomiar, jego aktywne pokolenie i zależne wersje. Pomiary oznaczone `--derived` z odciętej gałęzi znikają. Pozostałe niezależne pomiary mogą służyć do analizy zgodnie z pierwotną zgodą, lecz nie otrzymują ponownej aktywacji. Kwit wcześniejszej oceny przestaje działać. Wygaśnięcie usuwa zależności przy następnym otwarciu lub odczycie. Po cofnięciu zegara dostępne pozostają `status` i `revoke`.

Historia znajduje się w prywatnym `history.json`. Obejmuje deklarację, zgody, identyfikatory rodziców, środowisko, terminy i liczby z pomiarów. Stan aktywnego modelu jest odtwarzany z uprawnionych kroków. Zapis odbywa się pod blokadą i przez atomową zmianę pliku. Zmiana przez inną sesję zatrzyma operację. Zmiana wersji środowiska lub reguł blokuje użycie starych uprawnień. Zachowaj pierwotne środowisko do ponownego odtworzenia.

Po awarii uruchom `aim generation status Sklep`. System zwalnia blokadę procesu, a znacznik w `history.guard` pozwala odrzucić własny niedokończony zapis `history.json.lock`. Po restarcie pozostaje ostatni atomowo zapisany stan. Program nie ponawia aktywacji. Możesz użyć `revoke` nawet po cofnięciu zegara. Gdy inna sesja właśnie zapisuje projekt lub blokada jest obca, operacja zostanie przerwana. Nie usuwaj ręcznie blokady działającej sesji.

Dbaj o dostęp do całego katalogu. Suma kontrolna wykrywa przypadkowe uszkodzenia. Ręczna podmiana całego katalogu, stare kopie i pliki wyeksportowane poza projekt są poza kontrolą aplikacji. Wycofanie nie cofa ich zdalnie.

Uruchom `python -W error -m unittest tests.test_generations`. [Testy](../tests/test_generations.py) sprawdzają m.in. oddzielne zgody, powrót N3 → N1 → N0, identyczność wag po czystym odtworzeniu, odmowę po zmianie danych, częściowe porównanie, przerwany zapis i cofnięty zegar.
