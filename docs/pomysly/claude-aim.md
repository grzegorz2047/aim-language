# Claude · Obliczenia wspólne dla kandydatów

**Etap 7.3. Wdrożone w AIM 8.0.** [Przewodnik i pomiar](../osie-7.3.md).

W [Skrzyni](../../examples/decisions/crate.aim) jest 256 propozycji zawartości. Wszystkie korzystają z tych samych mas i rozmiarów danego rekordu. Każda maska pakowania jest za to taka sama dla wszystkich rekordów. Claude zaproponował wykorzystanie tej własności przy kompilacji `decide` i przygotował wykonanie w NumPy oraz ONNX.

Wklejenie maski 256 razy do danych użytkownika jest zbędne. Wystarczy dotychczasowe wejście. Jeśli sumowanie w innej kolejności grozi utratą dokładności, wykonawca powinien zachować bezpieczną kolejność działań. Przykład graniczny dla pól dwubajtowych i niezależne obliczenia znajdują się w [testach](../../tests/test_axes.py).

Wykonanie wymaga istniejących zależności AIM. Zysk czasu zależy od liczby wspólnych składników i rozmiaru partii. Ponowna kompilacja zmienia graf ONNX, więc przed zastąpieniem starego artefaktu porównaj wyniki.

## Dlaczego nie ma rozwiązania

- **Problem:** `decide` potrafi udowodnić, że żaden kandydat nie pasuje, ale nie mówi, który warunek zmienić.
- **Projekt:** [aim why](../dlaczego-nie.md) dzieli `check` w miejscach `&&`. Każdy warunek kompiluje jako osobny program `decide`, więc znaczenie pochodzi z języka, a nie z drugiej interpretacji. Podaje liczbę spełniających kandydatów, liczbę blokowanych tylko przez ten warunek i brakującą różnicę.
- **Przykład:** w `crate.csv` skrzyni 1 brakuje jednego punktu.
- **Przypadek błędu:** `r.a != 0 && 10 / r.a > 99` dla `a = 0`. Drugi warunek ma stan „nie da się obliczyć”, a nie „niespełniony”.
- **Sprawdzenie:** `python -m unittest tests.test_why`. Losowe reguły są porównywane z bezpośrednim liczeniem w Pythonie. Narzędzie porównuje też swój wniosek z wynikiem programu i przerywa przy niezgodności.
- **Koszt:** jedna kompilacja na warunek. Bez nowych zależności, bez zmian składni i formatów.
- **Status:** polecenie `aim why` jest dostępne w AIM 9.0. Widok w przeglądarce pozostaje propozycją.

## Osie poza `decide`

- **Problem:** `batch` ze wspólnym polem rozkłada je na wszystkie rekordy, choć jest jedno.
- **Projekt:** użyć `aim_lang.records.axes.dependencies` i `aim_lang.records.axes.schedule` także dla pola wspólnego. Obliczenia zależne tylko od niego wykonać raz.
- **Status:** propozycja, wymaga pomiaru.
