# Claude · Obliczenia wspólne dla kandydatów

**Etap 7.3. Wdrożone w AIM 8.0.** [Przewodnik i pomiar](../osie-7.3.md).

W [Skrzyni](../../examples/decisions/crate.aim) jest 256 propozycji zawartości. Wszystkie korzystają z tych samych mas i rozmiarów danego rekordu. Każda maska pakowania jest za to taka sama dla wszystkich rekordów. Claude zaproponował wykorzystanie tej własności przy kompilacji `decide` i przygotował wykonanie w NumPy oraz ONNX.

Wklejenie maski 256 razy do danych użytkownika jest zbędne. Wystarczy dotychczasowe wejście. Jeśli sumowanie w innej kolejności grozi utratą dokładności, wykonawca powinien zachować bezpieczną kolejność działań. Przykład graniczny dla pól dwubajtowych i niezależne obliczenia znajdują się w [testach](../../tests/test_axes.py).

Wykonanie wymaga istniejących zależności AIM. Zysk czasu zależy od liczby wspólnych składników i rozmiaru partii. Ponowna kompilacja zmienia graf ONNX, więc przed zastąpieniem starego artefaktu porównaj wyniki.
