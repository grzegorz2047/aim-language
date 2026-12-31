# Tablice i pętle while w AIM Language

Tablica to pamięć robocza modelu. Pozwala zachować kilka wartości tego samego typu i wybrać jedną z nich podczas wykonywania programu. Wartości pozostają w pamięci między kolejnymi krokami sieci. Każde uruchomienie modelu zaczyna się od wartości początkowych zapisanych w programie.

## Pierwsza tablica

Zapisz ten przykład w pliku `pamiec.aim`. Każdy blok kodu AIM w tym przewodniku to osobny program.

```aim
let ceny: [u8; 3] = [10, 20, 30]
ceny[1] = 25
print ceny[1]
```
<!-- output: "25" -->

Zapis `[u8; 3]` oznacza trzy liczby typu `u8`. Indeksy zaczynają się od zera, więc `ceny[1]` wskazuje drugą cenę. Program zastępuje ją liczbą 25 i wypisuje nową wartość.

Po [instalacji zależności](cli.md) uruchom w katalogu projektu poniższe polecenia PowerShell.

```powershell
.\aim.cmd build .\pamiec.aim
.\aim.cmd run .\pamiec.onnx
.\aim.cmd run .\pamiec.safetensors
```

Oba modele zwrócą `25`. Po zmianie kodu ponownie uruchom `build`.

## Rozmiar i wartości początkowe

Długość tablicy jest stała i wynosi od 1 do 256 elementów. Funkcja `len(a)` zwraca liczbę elementów. Dla tablicy o długości 3 poprawne indeksy to 0, 1 i 2. Indeks równy `len(a)` jest już poza tablicą.

Możesz wymienić wszystkie wartości albo podać jedną wartość i liczbę powtórzeń. W przykładzie `[-1; 2]` ustawia obydwa odczyty na −1. W zapisie `[wyrażenie; n]` model oblicza wyrażenie tylko raz i używa wyniku dla wszystkich `n` komórek. Zapis do jednej komórki pozostawia drugą bez zmian.

```aim
let odczyty: [i8; 2] = [-1; 2]
odczyty[1] = 7
print odczyty[0]
print " "
print odczyty[1]
```
<!-- output: "-1 7" -->

Elementy mogą być również flagami logicznymi. Użyj takiego elementu bezpośrednio w warunku.

```aim
let zajete: [bool; 4] = [false; 4]
zajete[2] = true
if zajete[2] {
    print "Zajęte"
} else {
    print "Wolne"
}
```
<!-- output: "Zajęte" -->

## Indeks wybierany podczas wykonywania

W poniższym przykładzie każdy bajt wejścia to numer stanowiska. Model zwiększa licznik wybranego stanowiska i na koniec wypisuje liczbę wizyt na stanowisku 1. Warunek `i < len(wizyty)` pomija numery spoza tablicy. Bajt wejścia nie może być ujemny.

```aim
let wizyty: [u8; 3] = [0; 3]
for i in input {
    if i < len(wizyty) {
        wizyty[i] = wrap(wizyty[i] + 1)
    }
}
print wizyty[1]
```
<!-- output: "3" -->
<!-- input: "\u0001\u0000\u0001\u0003\u0001" -->

Zapisz program jako `wizyty.aim` i przekaż numery stanowisk przez `--bytes`. Ta opcja zamienia każdą liczbę na jeden bajt. Argument tekstowy `1` ma wartość bajtu 49.

```powershell
.\aim.cmd build .\wizyty.aim
.\aim.cmd run .\wizyty.onnx --bytes 1 0 1 3 1
.\aim.cmd run .\wizyty.onnx --bytes 1
```

Pierwsze uruchomienie daje `3`. Numer 3 został pominięty. Drugie uruchomienie daje `1`, ponieważ wszystkie liczniki znów zaczynają od zera. Instrukcja `wrap` zachowuje osiem najmłodszych bitów, więc przy 256. wizycie na jednym stanowisku jego licznik wraca do zera. Więcej szczegółów znajdziesz w [przewodniku po liczbach](liczby.md).

## Przejście po całej tablicy

Pętla `while` sprawdza warunek przed każdym wykonaniem ciała. Gdy warunek od razu jest fałszywy, ciało nie wykona się ani razu. Tutaj zmienna `i` wskazuje kolejne komórki aż do osiągnięcia długości tablicy.

```aim
let dane: [u4; 3] = [7, 4, 2]
let i: u2 = 0
while i < len(dane) {
    print dane[i]
    i = wrap(i + 1)
}
```
<!-- output: "742" -->

Program wypisuje `742`, bo `print` nie dodaje odstępów. Typ `u2` mieści liczby od 0 do 3. Licznik musi pomieścić także wartość 3, przy której pętla kończy działanie.

## Limit pętli

Domyślnie jedna pętla `while` może wykonać ciało do 256 razy. Własny limit wpisz po warunku jako liczbę całkowitą od 0 do 65535. Po ostatnim dozwolonym wykonaniu ciała model jeszcze raz sprawdzi warunek.

- Jeśli warunek jest fałszywy, program przechodzi do następnej instrukcji.
- Jeśli warunek nadal jest prawdziwy, model zgłasza błąd. Przy `limit 0` warunek musi być fałszywy już na początku.

W tym przykładzie dla każdego bajtu wejścia pętla wykonuje dokładnie dwa obroty. Po drugim licznik osiąga 2 i warunek staje się fałszywy.

```aim
let i: u2 = 0
for b in input {
    i = 0
    while i < 2 limit 2 {
        print b
        i = wrap(i + 1)
    }
}
```
<!-- output: "AABB" -->
<!-- input: "AB" -->

Można zagnieżdżać pętle `while` i umieszczać je wewnątrz `for b in input`. Umieszczenie pętli `for` wewnątrz `while` jest niedozwolone.

## Wyszukiwanie i wcześniejszy powrót

Deklaruj tablice na najwyższym poziomie pliku albo bezpośrednio w ciele funkcji, poza warunkami i pętlami. Przy każdym wywołaniu funkcji jej lokalne tablice odzyskują wartości początkowe. Do [funkcji](funkcje.md) możesz przekazać pojedynczy element tablicy lub [całą tablicę do odczytu](moduly.md#tablice-jako-argumenty).

Funkcja `find` sprawdza najwyżej trzy elementy. Gdy znajdzie szukaną wartość, `return` natychmiast kończy wywołanie. Gdy sprawdzi całą tablicę bez dopasowania, zwróci −1.

```aim
fn find(target: u4) -> i4 {
    let dane: [u4; 3] = [7, 4, 2]
    let i: u2 = 0
    while i < len(dane) limit 3 {
        if dane[i] == target {
            return i
        }
        i = wrap(i + 1)
    }
    return -1
}

let pytania: [u4; 2] = [4, 9]
print find(pytania[0])
print " "
print find(pytania[1])
```
<!-- output: "1 -1" -->

Liczba 4 występuje pod indeksem 1. Drugie wywołanie dochodzi do końca tablicy i zwraca −1. Typ wyniku `i4` mieści zarówno indeksy, jak i wartość informującą o braku wyniku.

## Błędy i ograniczenia

**Indeks poza zakresem.** Kompilator odrzuca ujemny indeks zapisany wprost i indeks będący literałem spoza tablicy. Gdy indeks zależy od danych i okaże się niepoprawny podczas wykonania, model zatrzyma program i odrzuci cały wynik, również tekst wypisany przed błędem. Dla indeksu ze znakiem sprawdź najpierw `i >= 0`, a w kolejnym warunku `i < len(a)`.

| Problem | Co sprawdzić |
|---|---|
| Błąd typu indeksu | Użyj liczby całkowitej. Flaga `bool` nie może być indeksem. |
| Błąd inicjalizacji | Dopasuj liczbę wartości lub powtórzeń do długości tablicy. Każda wartość musi pasować do typu elementu. |
| Pętla przekracza limit | Sprawdź, czy licznik zmienia się w każdej gałęzi i czy mieści wartość końcową. Zbyt wąski licznik może wrócić do zera przez `wrap`. |
| Przekroczony budżet kroków | Kompilator dopuszcza do 10 000 000 kroków na token wejściowy. Zmniejsz limity pętli, zwłaszcza zagnieżdżonych, lub uprość ich ciała. |
| Przekroczony limit 32 768 neuronów | Ogranicz liczbę komórek lub szerokość typu elementów. Dopuszczalna długość 256 nie gwarantuje, że każda tablica zmieści się w modelu. |

## Uruchamianie modelu poza AIM

Model [sort.onnx](../examples/sort.onnx) zawiera wszystko, czego ONNX Runtime potrzebuje do sortowania przez wstawianie. Uruchom ten skrypt w katalogu repozytorium po zainstalowaniu NumPy i ONNX Runtime. Możesz też skopiować sam plik modelu i zmienić ścieżkę w skrypcie.

```python
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession("examples/sort.onnx", providers=["CPUExecutionProvider"])
data = np.array([7, 0, 2, 255, 3, 80, 7, 1], dtype=np.uint8)
output, status = model.run(["output", "status"], {"input": data})
if status.item() != 0:
    raise ValueError(f"Błąd wykonania AIM, kod {status.item()}")
print(output.tobytes().decode("utf-8"), end="")
```

Wynik to `0 1 2 3 7 7 80 255`. [Program sortujący](../examples/sort.aim) ma miejsce na osiem bajtów. Dopisz dziewiąty element do listy, aby zobaczyć błąd o kodzie 1. W [histogramie](../examples/histogram.aim) taki sam błąd spowoduje bajt spoza zakresu 0–3. Każdy z czterech liczników histogramu wraca do zera po 65 536 wystąpieniach danej wartości.

Wejście `input` i wyjście `output` są jednowymiarowymi tablicami bajtów `uint8`. Modele z pętlą `while` lub indeksem obliczanym podczas wykonania zwracają dodatkowo skalar `status` typu `int64`. Pozostałe modele, w tym modele z AIM 0.3, zwracają tylko `output`. Dostępne nazwy odczytasz przez `[o.name for o in model.get_outputs()]`.

| Kod `status` | Znaczenie |
|---|---|
| 0 | Sukces. Możesz odczytać wynik. |
| 1 | Indeks poza zakresem tablicy. |
| 2 | Warunek pętli pozostał prawdziwy po wyczerpaniu limitu. |
| −1 | Sieć nie wysłała sygnału STOP w przewidzianej liczbie kroków. Sprawdź wagi i budżet modelu. |

Przy błędzie `output` jest puste. Poprawny program również może niczego nie wypisać, dlatego zawsze sprawdzaj dostępny kod `status`. Funkcje `infer` i `infer_onnx` z [aim_lang/core/runtime.py](../aim_lang/core/runtime.py) zgłaszają przy błędzie wyjątek `ValueError`. Polecenie `aim run` wypisuje komunikat na standardowym wyjściu błędów i kończy się kodem różnym od zera.

## Jak sieć pamięta dane

Kompilator rezerwuje w [wektorze stanu](jak-dziala.md#jak-kod-staje-się-wagami) po jednym miejscu na każdy bit tablicy. Na przykład osiem komórek typu `u8` zajmuje 64 miejsca. Dla zmiennego indeksu neurony porównują bity adresu z numerami komórek. Przy zapisie sygnał dopasowania wybiera komórkę do zmiany, a inne komórki zachowują poprzednie wartości. Przy odczycie wybrane bity trafiają do kolejnego kroku obliczeń.

Każda pętla `while` ma w stanie własny licznik. Po wykonaniu ciała sieć wraca do pierwszego kroku obliczania warunku. Zwiększenie limitu nie powiela w modelu instrukcji ciała. Zwiększa natomiast maksymalny czas wykonania. W pliku SafeTensors z kontrolą błędów skalar `steps_per_token` określa budżet kroków na bajt oraz na koniec wejścia. Dla wejścia o długości `N` bajtów łączny budżet wynosi `steps_per_token × (N + 1)`.
