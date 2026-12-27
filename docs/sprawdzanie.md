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

## Ostrzeżenia o cyfrach i diagnostyka nagłówków fn

Ze względu na zgodność z AIM 1.0 kompilator nadal odczytuje cyfry dziesiętne Unicode (np. arabsko-indyjskie `١٢`) w literałach liczbowych, limitach pętli, rozmiarach tablic i parametrach `model`/`train`. Każde takie użycie wypisuje ostrzeżenie na `stderr` w formacie `wiersz:kolumna  Ostrzeżenie: ...` z podpowiedzią odczytanej wartości i zaleceniem użycia cyfr ASCII `0–9`. Ostrzeżenia nie zmieniają bajtów na `stdout` ani kodu zakończenia. Polecenie `aim check` wykrywa je jeszcze przed `build`.

W błędnych nagłówkach funkcji kompilator wskazuje bezpośrednio przyczynę i pozycję każdego z poniższych błędów.

- brak `: typ` po nazwie parametru (np. `fn f(x) {}`) zgłasza `Parametr 'x' wymaga dwukropka i typu, np. x: u8.`,
- nadmiarowy przecinek przed `)` (np. `fn f(a: u8,) {}`) zgłasza `Usuń nadmiarowy przecinek przed ')' w liście parametrów.`,
- brak przecinka między parametrami lub brak `)` (np. `fn f(a: u8 b: u8) {}`) zgłasza `Oczekiwano ',' między parametrami lub ')' na końcu listy.`.

Starsze programy używające zmiennej o nazwie `fn` nadal się kompilują.

```aim
fn double(x: u8) -> u9 {
    return x + x
}

print double(21)
```
<!-- output: "42" -->
