# Sprawdzanie programu AIM

Przed zapisaniem wag możesz wykryć błędy w źródle i porównać wyniki różnych wersji programu. Oba polecenia pracują w pamięci. Pliki modeli zapisane wcześniej pozostaną bez zmian.

## Sprawdzenie kodu i danych

```powershell
.\aim.cmd check .\examples\train.aim
```

Polecenie `check` analizuje składnię, typy i zakresy, rozwija funkcje oraz wylicza rozmiar sieci i budżet kroków. Wczytuje użyte w deklaracjach pliki modeli i sprawdza poprawność danych w plikach CSV. Pomija uczenie i wykonanie. Dla `train.aim` wynik zawiera długość stanu 116 i liczbę neuronów ReLU 264.

W razie błędu źródła komunikat zawiera numer wiersza i kolumny. Na przykład `let x: u8 = 256` przekracza zakres zmiennej. Zwiększ szerokość do co najmniej `u9` albo popraw wartość. Błąd w danych może wskazać konkretny wiersz CSV.

Poprawne sprawdzenie źródła nie gwarantuje sukcesu przy każdym wejściu. Przykładowo [histogram](../examples/histogram.aim) używa numeru bajtu jako indeksu tablicy o długości 4. Przejdzie `check`, a przy bajcie 4 zgłosi błąd indeksu.

## Porównanie czterech wersji

```powershell
.\aim.cmd verify .\examples\hello.aim
.\aim.cmd verify .\examples\parity.aim 101
.\aim.cmd verify .\examples\histogram.aim --bytes 2 0 2 3
.\aim.cmd verify .\examples\train.aim --bytes 230 32 55 42 71 238
```

Polecenie `verify` kompiluje bieżące źródło raz. Jeśli zawiera blok `train`, trening przebiega raz. Następnie AIM porównuje dokładne bajty wynikowe dla tego samego wejścia w czterech wariantach.

| Zapis wag | SafeTensors i NumPy | ONNX Runtime |
|---|---|---|
| Standardowy | punkt odniesienia | porównanie z punktem odniesienia |
| [Zoptymalizowany](optymalizacja.md) | porównanie z punktem odniesienia | porównanie z punktem odniesienia |

Po potwierdzeniu zgodności na standardowe wyjście trafia pojedynczy wynik programu. Dla histogramu jest to `1 0 2 1` z końcem wiersza. Komunikat o zgodności trafia osobno na standardowe wyjście błędów. Tak jak w `run` można przekazać tekst UTF-8, liczby przez `--bytes` albo surowe bajty przez `--stdin`.

Przy błędzie lub rozbieżności AIM kończy pracę kodem różnym od zera i pomija wypisywanie wyniku. W PowerShellu ostatni kod zakończenia odczytasz przez `$LASTEXITCODE`. Aby sprawdzić tę sytuację, użyj poniższego wejścia.

```powershell
.\aim.cmd verify .\examples\histogram.aim --bytes 4
$LASTEXITCODE
```

Porównanie dotyczy tylko podanego wejścia. Nawet przy pełnej zgodności czterech wersji warto porównać odpowiedź z oczekiwanym wynikiem i sprawdzić przypadki graniczne. Do wykonania konkretnego pliku z dysku służy `run`.
