# Łączenie klasyfikatorów i reguł w AIM Language

[English](en/hybrydy.md) · **Polski**

Co powinien zrobić program, gdy dostanie szary piksel, a zna tylko sześć kolorów i wśród nich brakuje szarego? W AIM możesz połączyć oceny dwóch sieci i ustalić próg, poniżej którego program odpowie „nie wiem”.

## Uruchom gotowy przykład

Po [instalacji zależności](cli.md) otwórz PowerShell w katalogu repozytorium. Program [hybrid.aim](../examples/hybrid.aim) odczytuje po trzy bajty w kolejności R, G, B. Przekaż mu kolejno czerwony, szary i niebieski piksel.

```powershell
.\aim.cmd build .\examples\hybrid.aim
.\aim.cmd run .\examples\hybrid.onnx --bytes 230 32 55 128 128 128 42 71 238
```

Wynik zawiera jeden wiersz na piksel.

```text
czerwony 98%
nie wiem 33%
niebieski 99%
```

Jeśli na końcu brakuje jednej lub dwóch składowych, program dopisze wiersz `Brakuje składowych RGB`. Te same dane możesz przekazać do `examples/hybrid.safetensors`.

## Klasa i ocena pojedynczego modelu

Każdy blok AIM poniżej to osobny program. Zapisz wybrany przykład jako `piksel.aim` w głównym katalogu repozytorium, aby ścieżki do [klasyfikatorów RGB](modele.md) wskazywały właściwe pliki.

```aim
model a from "examples/models/color.safetensors"

let (label, score) = a(128, 128, 128)
print label
print " "
print score
print "%"
```
<!-- output: "4 42%" -->

Pierwsza liczba to indeks klasy. Tutaj `4` oznacza niebieski. Druga liczba to ocena zwycięskiej klasy w procentach. Zmienna `score` ma typ `u7`, a model zwraca wartości od 0 do 100. Zapis `let (label, score)` tworzy obie zmienne jednocześnie.

## Dwa modele i jeden próg

Deklaracja `ensemble` tworzy zespół klasyfikatorów. W tym przykładzie zespół ocenia szary piksel, a program wypisuje numer klasy tylko wtedy, gdy wynik wynosi co najmniej 80%.

```aim
model a from "examples/models/color.safetensors"
model b from "examples/models/color_alt.safetensors"
ensemble mix = [a, b]

let (label, score) = mix(128, 128, 128)
if score >= 80 {
    print label
} else {
    print "nie wiem"
}
print " "
print score
print "%"
```
<!-- output: "nie wiem 33%" -->

Próg 80 to decyzja autora programu. Możesz go zmienić w warunku `if`. Wybierając własny próg, sprawdź na opisanych danych z docelowego zastosowania, ile błędnych rozpoznań akceptujesz i ile odpowiedzi odrzucasz. Ocena 80% sama w sobie nie gwarantuje 80 poprawnych decyzji na 100. Wymagałoby to sprawdzenia kalibracji modelu na takich danych.

Warunek działa na wyniku zaokrąglonym do całych procentów. Na przykład piksel `25, 30, 105` uzyskuje około 79,56%, więc `score` wynosi 80 i program akceptuje klasę. Dla piksela `78, 109, 12` wynik wynosi 79 i program odpowiada „nie wiem”.

Na [384 próbkach testowych](../tests/test_color.py) zmiana progu daje następujące wyniki. Każda próbka powstała z jednego z sześciu znanych kolorów przez zmianę składowych RGB. W tym zestawie wszystkie przyjęte odpowiedzi były poprawne. Wysoki próg odrzucił też wiele poprawnych rozpoznań. Do oceny rozpoznawania nieznanych kolorów potrzeba osobnych danych spoza palety.

| Minimalny wynik | Podano kolor | „Nie wiem” |
|---:|---:|---:|
| 70 | 349 | 35 |
| 80 | 197 | 187 |
| 90 | 115 | 269 |

Jeśli wystarczy Ci indeks klasy, użyj wywołania w zwykłym wyrażeniu. Można łączyć wagi w formatach ONNX i SafeTensors.

```aim
model a from "examples/models/color.onnx"
model b from "examples/models/color_alt.safetensors"
ensemble mix = [a, b]

print mix(230, 32, 55)
```
<!-- output: "2" -->

Przy tworzeniu zespołu obowiązują trzy zasady.

1. Umieść deklarację na poziomie pliku i wymień co najmniej dwie różne nazwy modeli. Nie można zagnieżdżać zespołów.
2. Wszystkie modele muszą mieć tyle samo wejść i tyle samo klas. Wewnętrzne warstwy mogą się różnić.
3. Sprawdź znaczenie i kolejność wejść oraz klas w każdym modelu. Zgodne wymiary nie wykryją zamiany kanałów RGB na BGR ani innej numeracji kolorów.

## Aktualizacja obu wartości w pętli

Gdy zmienne już istnieją, pomiń `let`. Wybierz dwie różne zmienne liczbowe, które pomieszczą indeks klasy i ocenę. Poniżej każdy bajt oznacza jasność. Program przekazuje jego wartość do wszystkich trzech kanałów.

```aim
model a from "examples/models/color.safetensors"

let label: u8 = 0
let score: u7 = 0
for v in input {
    (label, score) = a(v, v, v)
    print label
    print " "
    print score
    print "%\n"
}
```
<!-- output: "0 100%\n0 94%\n" -->
<!-- input: "\u0000P" -->

Po zapisaniu przykładu w `piksel.aim` podaj dwie wartości jasności przez `--bytes`.

```powershell
.\aim.cmd build .\piksel.aim
.\aim.cmd run .\piksel.safetensors --bytes 0 80
```

Obie próbki otrzymają klasę 0, czyli czarny. Ocena zmieni się ze 100% na 94%.

## Jak zespół oblicza ocenę

Każda sieć wyznacza surowe wyniki klas w precyzji `float32`. AIM odejmuje największy wynik przed potęgowaniem i oblicza funkcję softmax w precyzji `float64`. Dzięki temu nawet duże wartości można przeliczyć na rozkład prawdopodobieństw.

Zespół oblicza średnią dla **każdej klasy osobno**, nadając każdemu modelowi taką samą wagę. Następnie wybiera największą średnią. Przy remisie wygrywa klasa o najniższym indeksie. Dopiero teraz AIM zaokrągla wynik do całych procentów według reguły `floor(100 × p + 0,5)`. Dla pojedynczego modelu stosuje tę samą regułę do największej wartości softmax. Przy 256 równie prawdopodobnych klasach najwyższa ocena wynosi około 0,39%, więc program otrzyma klasę 0 i ocenę 0%.

| RGB | Sieć z ReLU | Model liniowy | Zespół |
|---|---|---|---|
| 230, 32, 55 | czerwony 100% | czerwony 97% | czerwony 98% |
| 128, 128, 128 | niebieski 42% | biały 24% | niebieski 33% |
| 42, 71, 238 | niebieski 100% | niebieski 97% | niebieski 99% |
| 255, 128, 0 | czerwony 70% | żółty 58% | czerwony 56% |

Ostatni wiersz pokazuje, dlaczego średnia wyświetlanych procentów dałaby błędny wynik. Ocena 58% dotyczy żółtego. Przy obliczaniu wyniku dla czerwonego AIM korzysta z oceny czerwonego w obu sieciach.

## Typowe błędy

| Problem | Jak go poprawić |
|---|---|
| Typ zmiennej jest za wąski dla oceny | Użyj co najmniej `u7`. Zmienna `u6` mieści najwyżej 63. |
| Jedna ze zmiennych już istnieje | Zadeklaruj obie przed pętlą i w jej ciele zapisuj wynik przez `(label, score) = mix(...)`. |
| Para pochodzi ze zwykłej funkcji | Pobierz parę bezpośrednio z wywołania modelu lub zespołu. Funkcje AIM zwracają najwyżej jedną wartość. |
| Modele mają różne wymiary | Uruchom `aim inspect` dla każdego pliku wejściowego. Sprawdź liczbę wejść i klas, a potem ich kolejność w kodzie treningowym. |

## Jak odtworzyć drugi model

Pierwsza sieć ma 12 neuronów ukrytych z aktywacją ReLU. Drugi klasyfikator to regresja logistyczna z 24 parametrami i bez warstwy ukrytej. Oba modele przyjmują trzy bajty i stosują tę samą kolejność sześciu klas.

[Skrypt treningowy](../examples/models/train_color.py) z opcją `--alt` losuje osobny zestaw 768 syntetycznych próbek RGB z ziarnem 2026. Zaczyna od zerowych wag i wykonuje 250 kroków spadku gradientowego. Następnie zapisuje wyłącznie `color_alt.safetensors`. Aby zachować dołączone wagi i zapisać nowy plik osobno, użyj `--output-dir`.

```powershell
.\.venv\Scripts\python.exe .\examples\models\train_color.py --alt --output-dir .\moje-modele
.\aim.cmd inspect .\moje-modele\color_alt.safetensors
```

Aby użyć nowych wag, zmień ścieżkę w deklaracji `model b` i ponownie skompiluj program.
