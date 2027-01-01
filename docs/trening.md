# Trening klasyfikatora w AIM Language

[English](en/trening.md) · **Polski**

W jednym pliku `.aim` możesz opisać sieć, wskazać przykłady uczące i napisać program, który korzysta z jej decyzji. **Trening odbywa się podczas kompilacji.** Przy kolejnym uruchomieniu model korzysta z zapisanych wag. Podawanie nowych danych przez `run` nie zmienia tych wag.

## Od pliku CSV do działającego programu

Po [instalacji zależności](cli.md) otwórz PowerShell w katalogu repozytorium. Gotowy [train.aim](../examples/train.aim) uczy się rozpoznawać sześć kolorów, a potem odczytuje po trzy bajty w kolejności R, G, B.

```powershell
.\aim.cmd build .\examples\train.aim
.\aim.cmd run .\examples\train.onnx --bytes 230 32 55 42 71 238
```

Pierwsza trójka opisuje czerwony piksel, druga niebieski. Program wypisuje numer klasy każdego piksela w osobnym wierszu.

```text
2
4
```

Możesz zmienić dane po `--bytes` i powtórzyć samo `run`. Puste wejście daje pusty wynik. Gdy na końcu pozostanie jeden lub dwa bajty, program dopisze wiersz `Brakuje składowych RGB`.

Aby porównać jakość klasyfikatorów na kolejnym zbiorze, dodaj nazwy klas do treningu i wywołaj [polecenie `evaluate`](ocena.md). Opis pozwala sprawdzić, czy modele zespołu stosują tę samą kolejność cech i klas.

## Co zapisuje kompilator

Polecenie `build` zapisuje obok źródła program z wbudowanymi wagami oraz osobny klasyfikator, którego możesz użyć w innym programie.

| Pliki w katalogu `examples` | Zawartość | Jak ich użyć |
|---|---|---|
| `train.onnx`, `train.safetensors` | Program czytający bajty, klasyfikujący piksele i wypisujący wyniki | Wybierz jeden plik i uruchom go przez `aim run`. |
| `train.classifier.onnx`, `train.classifier.safetensors` | Wytrenowana sieć o nazwie `classifier` | Sprawdź ją przez `aim inspect` lub zaimportuj przez `model … from`. |

Jeśli potrzebujesz tylko klasyfikatora, użyj polecenia `train`. Trenuje ono sieć i zapisuje oba pliki z członem `.classifier`. Nie tworzy ani nie aktualizuje plików całego programu.

```powershell
.\aim.cmd train .\examples\train.aim
.\aim.cmd inspect .\examples\train.classifier.safetensors
```

W innym pliku `.aim` w katalogu `examples` możesz teraz zadeklarować `model color from "train.classifier.safetensors"` i wywołać `color(230, 32, 55)`. Więcej szczegółów zawiera [przewodnik po imporcie modeli](modele.md).

## Własny program uczący się z danych

Każdy blok AIM poniżej jest niezależnym programem. Zapisz wybrany przykład jako `piksel.aim` w głównym katalogu repozytorium. Ścieżki do danych są względne wobec pliku źródłowego.

```aim
model classifier {
    input 3
    hidden 12 relu
    output 6
}

train classifier from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
    seed 42
    validate "examples/data/colors_test.csv"
}

print classifier(230, 32, 55)
```
<!-- output: "2" -->

```powershell
.\aim.cmd build .\piksel.aim
.\aim.cmd run .\piksel.safetensors
```

Program zwraca `2`. Deklaracja `model` określa trzy cechy wejściowe, jedną warstwę ukrytą z 12 neuronami ReLU i sześć klas wyjściowych. Blok `train` wskazuje dane i ustawienia uczenia. Oba bloki umieść na poziomie pliku, poza funkcjami.

| Ustawienie | Znaczenie |
|---|---|
| `epochs` | Wymagana liczba przejść przez zbiór treningowy, od 1 do 100 000. W każdej epoce AIM aktualizuje wagi raz na podstawie wszystkich przykładów. |
| `learning_rate` | Wymagany współczynnik większy od 0 i nie większy od 1. Ułamki zapisuj z kropką. Zbyt duży krok może utrudnić naukę. |
| `seed` | Opcjonalne ziarno losowania od 0 do 4 294 967 295. Wartość domyślna to 42. Stałe ziarno ułatwia powtórzenie eksperymentu. |
| `validate` | Opcjonalna ścieżka do osobnego zbioru służącego do oceny wytrenowanej sieci. |
| `weights` | Opcjonalny format wag: `f32` (domyślnie) albo `int8`. Wariant `int8` zapisuje wagi jako diadyczne wielokrotności `q · 2^e` (`-127…127`), co zachowuje skalę logitów i pozwala dokładnie spakować wielowarstwową ramkę do WebAssembly. |
| `text_ngrams` | Opcjonalna liczba kubełków n-gramów UTF-8 od 8 do 256 (równa `input`). Pozwala trenować model bezpośrednio z dwukolumnowego pliku CSV (`text,label`) w tym samym układzie co `ngrams(wektor, K)`. |

Model może mieć od 1 do 256 wejść i od 2 do 256 klas. Możesz dodać do siedmiu warstw `hidden` po 1–256 neuronów lub pominąć je wszystkie. Poniższy klasyfikator liniowy korzysta z domyślnego ziarna i pomija walidację.

```aim
model linear {
    input 3
    output 6
}

train linear from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
}

print linear(42, 71, 238)
```
<!-- output: "4" -->

## Przygotowanie własnych plików CSV

[Zbiór treningowy](../examples/data/colors.csv) zawiera 48 ręcznie dobranych, syntetycznych próbek RGB, po osiem na klasę. [Zbiór walidacyjny](../examples/data/colors_test.csv) zawiera 18 innych próbek, po trzy na klasę. Poniżej pokazano po jednym wierszu treningowym dla każdego koloru.

```csv
r,g,b,label
0,0,0,0
255,255,255,1
255,0,0,2
0,255,0,3
0,0,255,4
255,255,0,5
```

Numeracja klas w obu plikach jest taka sama. Klasa 0 oznacza czarny, 1 biały, 2 czerwony, 3 zielony, 4 niebieski, a 5 żółty. Zachowaj tę samą numerację w programie, który interpretuje wynik.

1. Zapisz od 1 do 100 000 wierszy danych w UTF-8 z przecinkami jako separatorami. Początkowy znacznik BOM jest opcjonalny. AIM pomija puste wiersze i usuwa białe znaki wokół pól.
2. W każdym wierszu danych umieść dokładnie tyle cech, ile podajesz w `input`, a na końcu indeks klasy. Używaj liczb całkowitych dziesiętnych bez znaku. Cechy mieszczą się w zakresie 0–255.
3. Nagłówek jest opcjonalny. Jeśli go dodasz, nadaj kolumnom niepuste, unikalne nazwy, a ostatnią nazwij dokładnie `label`.
4. Uwzględnij w treningu każdą klasę od 0 do `output − 1`. Zadbaj o stałą kolejność cech, również podczas wywoływania modelu.
5. Jeśli używasz `validate`, przygotuj osobny, niepusty plik. Oba pliki muszą mieć identyczny nagłówek albo oba muszą go pomijać. Walidacja może obejmować część klas.

## Jak przebiega trening

AIM wyznacza średnią i odchylenie standardowe każdej cechy z danych treningowych. Od wartości odejmuje średnią i dzieli różnicę przez odchylenie. Dla stałej kolumny używa dzielnika 1. Podczas eksportu włącza to przeliczenie w wagi i przesunięcia pierwszej warstwy. Dlatego do gotowego modelu nadal przekazujesz zwykłe bajty.

W każdej epoce AIM oblicza rozkład prawdopodobieństw klas funkcją softmax i mierzy błąd za pomocą entropii krzyżowej. Następnie koryguje wagi metodą spadku gradientowego. Trafność oblicza dla gotowych parametrów `float32`.

## Jak czytać wyniki

**Trafność treningowa** mierzy odsetek poprawnych klasyfikacji wśród przykładów użytych do dopasowania wag. **Trafność walidacyjna** mierzy to samo na osobnych danych, które nie zmieniają wag. Gdy pierwsza wartość jest wysoka, a druga wyraźnie niższa, sprawdź różnorodność przykładów, poprawność etykiet i kolejność cech.

W próbie z ustawieniami z `train.aim` model poprawnie rozpoznał 48 z 48 próbek treningowych i 18 z 18 walidacyjnych. Oba zbiory są małe i zawierają kolory bliskie sześciu wzorcom. Ten wynik nie gwarantuje dobrej klasyfikacji innych odcieni. Przed zastosowaniem modelu na nowych danych sprawdź przypadki graniczne i rozważ [próg odrzucania niepewnych decyzji](hybrydy.md). Po zmianie CSV lub ustawień ponownie wykonaj `build`, aby program korzystał z nowych wag.
