# AIM Language

[English](README.md) · **Polski**

**Napisz regułę w kilku linijkach i dostań gotowy kalkulator, który działa bez internetu.**

AIM to mały język programowania. Opisujesz w nim, co program ma odpowiadać, na przykład „paczka do 500 g kosztuje 9 zł, cięższa 15 zł”. AIM sprawdzi odpowiedzi na Twoich przykładach i zamieni program w jeden plik. Do wyboru masz:

- **stronę HTML** z formularzem, którą otworzysz w przeglądarce i wyślesz komuś jak zwykły plik,
- **model ONNX**, czyli plik w formacie używanym do sieci neuronowych. Uruchomisz go we własnym programie bez instalowania AIM.

Do takich reguł nie trzeba treningu ani karty graficznej. Gdy reguły nie wystarczą, na przykład do rozpoznawania kolorów, możesz dołączyć małą sieć wyuczoną na danych z pliku CSV.

## Wypróbuj w przeglądarce

Nic nie instalujesz. Obliczenia odbywają się na Twoim urządzeniu.

- **[Zacznij kurs](https://grzegorz2047.pl/aim-language/kurs.html)**. Krótkie lekcje z kodem, który możesz od razu zmienić.
- **[Napisz własny program](https://grzegorz2047.pl/aim-language/playground.html)** i pobierz gotowy model.
- **[Zobacz przykłady](https://grzegorz2047.pl/aim-language/katalog.html)** i sprawdź je na swoich danych.

## Pierwszy program · ile kosztuje dostawa?

Przyjmijmy, że dostawa paczki do 500 g włącznie kosztuje 9 zł, a cięższej 15 zł. Kalkulator, który za chwilę zrobisz, poda cenę dla wpisanej masy.

**Zanim zaczniesz,** [zainstaluj AIM](#instalacja). Polecenie `aim --version` powinno wypisać numer wersji. W tym samym oknie terminala utwórz pusty katalog i przejdź do niego.

```sh
mkdir dostawa
cd dostawa
```

Zapisz w nim dwa pliki w UTF-8. W Notatniku wybierz przy zapisie typ **Wszystkie pliki**, bo inaczej powstanie `dostawa.aim.txt`.

**1. Zapisz regułę w `dostawa.aim`.** Pole `masa_g` przyjmuje liczbę całkowitą od 1 do 5000. Blok `frame` wylicza odpowiedź dla jednej paczki, a `output 8` pozwala na odpowiedź do 8 bajtów. `u16le` to typ liczby od 0 do 65535, a zapis `1..=5000` zawęża ten zakres.

```aim-record
record Paczka {
    masa_g: u16le in 1..=5000
}
frame p: Paczka output 8 {
    if p.masa_g <= 500 {
        print "9 zł"
    } else {
        print "15 zł"
    }
}
```

**2. Sprawdź granicę ceny.** W `dostawa.test.csv` zapisz trzy pary danych wejściowych i oczekiwanych odpowiedzi, bez nagłówka.

```csv
{"masa_g":499},"9 zł"
{"masa_g":500},"9 zł"
{"masa_g":501},"15 zł"
```

```sh
aim test dostawa.aim dostawa.test.csv
```

Oczekiwany wynik to `3/3 zgodne`. Podaj obie nazwy plików. Samo `aim test` szuka [testów innego rodzaju](docs/aim-222.md) i zakończy się tu błędem.

**3. Utwórz formularz offline.**

```sh
aim pack dostawa.aim --examples dostawa.test.csv -o dostawa.html
```

AIM jeszcze raz porówna odpowiedzi z testami i zapisze formularz z przykładowymi wejściami. Gdy któraś się nie zgadza, plik nie powstanie. Otwórz `dostawa.html` w przeglądarce. Zobaczysz pierwszy przykład z masą `499` g. Wpisz `500`, a potem `501` i obserwuj zmianę ceny z `9 zł` na `15 zł`. Do przekazania kalkulatora innej osobie wystarczy sam plik HTML.

**4. Zmień cennik.** Popraw granicę i ceny w `dostawa.aim`. Dłuższa odpowiedź, na przykład `12,99 zł`, wymaga większego limitu. Zmień wtedy `output 8` na `output 16`. Polskie litery zajmują po dwa bajty. W `dostawa.test.csv` zmień masy i oczekiwane odpowiedzi. Gdy granica przesuwa się na przykład na 2000 g, sprawdź 1999, 2000 i 2001 g. **Testy ze starymi masami mogą przejść, choć nowa granica jest błędna.** Odpowiedzi wpisz z cennika, a nie z wyniku programu.

Potem powtórz `aim test` i `aim pack`. W `-o` podaj nową nazwę, np. `dostawa-2.html`, bo AIM nie nadpisuje istniejącego pliku. Otwórz nowy formularz i sprawdź w nim te same trzy masy.

**Pliki modelu.** Kalkulator ich nie potrzebuje. Do użycia modelu w innym programie `aim build dostawa.aim` zapisuje `dostawa.onnx` i `dostawa.safetensors`. Te pliki nie zmieniają się same, więc po każdej zmianie w `dostawa.aim` powtórz `aim build`.

[Jak działa formularz](docs/pakowanie-html.md) · [Dodaj jednostki i wybór między g a kg](docs/miary-18.md#przyjmij-gramy-lub-kilogramy) · [Sprawdź, które testy wykonano](docs/aim-222.md)

## Instalacja

Potrzebujesz Pythona 3.10 lub nowszego i internetu do pobrania bibliotek. [Pobierz projekt jako ZIP](https://github.com/grzegorz2047/aim-language/archive/refs/heads/main.zip), rozpakuj go i otwórz terminal w katalogu z plikiem `aim.py`.

W Windows użyj PowerShell.

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;" + $env:Path
python -m pip install .
aim --version
```

W Linuksie i macOS:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
aim --version
```

[Co zrobić w nowym oknie terminala i lista poleceń](docs/cli.md#instalacja-polecenia-aim)

## Ciekawe przykłady

| Przykład | Co zobaczysz |
|---|---|
| [Mozaika ze zdjęcia](https://grzegorz2047.pl/aim-language/mozaika.html) | Zdjęcie zamienia się we wzór z koralików z listą potrzebnych kolorów. |
| [Rysik](https://grzegorz2047.pl/aim-language/rysik.html) | Rysujesz prosty znak, a program go rozpoznaje i zamienia w gładką ikonę. |
| [Co dziś ugotować?](https://grzegorz2047.pl/aim-language/okruch.html) | Z tego, co masz w kuchni, powstaje plan dwóch posiłków. |
| [Docinka](https://grzegorz2047.pl/aim-language/docinka.html) | Plan cięcia listew, który wykorzystuje resztki. |
| [Kiedy na spacer?](https://grzegorz2047.pl/aim-language/spacer.html) | Program pobiera prognozę i wskazuje najbliższe dwie godziny z najmniejszym ryzykiem deszczu. |
| [Znajdź dźwięk w nagraniu](https://grzegorz2047.pl/aim-language/nagrania.html) | Przechodzisz od razu do miejsc, w których coś słychać. |

Tak wygląda program, który scala numer zamówienia skopiowany z dwóch wierszy.

```aim
import "std:text"

fn scal_numer(kopia: text) -> text {
    return remove_spaces(normalize_spaces(kopia))
}

print scal_numer(input)
```
<!-- output: "ZAM-0073/Ł" -->
<!-- input: "ZAM-00\n 73/Ł" -->

Z `ZAM-00` i ` 73/Ł` w następnym wierszu powstaje `ZAM-0073/Ł`. [Uruchom go w kursie](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia).

## Poprawki w 25.0.1

Jeśli program `frame`, `raster` lub `decide` mnoży wynik dzielenia całkowitego, [sprawdź, kiedy ponownie zbudować ONNX](docs/aim-25.md#poprawki-w-2501). W `raster` i `decide` błąd mógł wystąpić nawet bez ustawiania `B=1`. Wygeneruj też ponownie formularze decyzyjne z opcjonalnymi polami, jeśli warunek `require` wyklucza część ich wartości.

## Nowości w 25.0

- **Wybór najlepszej oferty.** Podaj ceny i terminy w tablicach, a program [wskaże numer najlepszej oferty](docs/aim-6.0.md#wybór-oferty-po-indeksie). Możesz [zrobić z niego formularz HTML](docs/pakowanie-html.md) sprawdzony na przykładach.
- **Krótszy kod z modelu ONNX.** `aim convert` [zapisuje powtarzające się obliczenia jako jedną funkcję](docs/funkcje-net-25.md). Sprawdza też, czy wagi da się zapisać krócej bez zmiany choćby jednego bitu.
- **Większe grafy ONNX.** Opcja `--multi` pokaże [model z wieloma wejściami i pamięcią](docs/multi-net-25.md) i odtworzy ten sam graf, gdy masz wszystkie wagi. Nie sprawdza jeszcze jego obliczeń.

Programy z 24.0.1 działają bez zmian. [Pierwsza próba i ograniczenia](docs/aim-25.md) · [Pełna lista zmian](https://github.com/grzegorz2047/aim-language/releases/tag/v25.0) · [Przewodniki po wcześniejszych wersjach](docs/przewodniki.md)

**Masz pliki ONNX zbudowane w AIM 24.0 lub wcześniej?** W ONNX Runtime 1.24.4 niektóre mogły zwracać błędne wyniki. [Sprawdź, czy to dotyczy Twojego pliku](https://github.com/grzegorz2047/aim-language/releases/tag/v24.0.1).

## Dokąd dalej?

| Chcę | Przewodnik |
|---|---|
| Uczyć się po kolei | [Kurs z ćwiczeniami](https://grzegorz2047.pl/aim-language/kurs.html) |
| Zobaczyć krótkie przykłady kodu | [Język AIM w przykładach](docs/jezyk-w-przykladach.md) |
| Sprawdzać swoje programy | [Testy](docs/test-programu.md) |
| Zrobić formularz z jednostkami | [Miary i zakresy](docs/miary-18.md) |
| Oczyścić lub sprawdzić tekst | [Biblioteka tekstowa](docs/std-text.md) |
| Nauczyć małą sieć na pliku CSV | [Trening](docs/trening.md) |
| Dostać odpowiedź „nie wiem” zamiast zgadywania | [Reguły i modele razem](docs/hybrydy.md) |
| Uruchomić model bez AIM | [Format i wykonanie](docs/format.md#samodzielne-uruchomienie-onnx) |
| Poznać wszystkie polecenia | [Polecenia i instalacja](docs/cli.md) |
| Sprawdzić dokładne reguły języka | [Specyfikacja](docs/specyfikacja.md) |
| Dowiedzieć się, co jest w pliku modelu | [Jak działa model z AIM](docs/jak-dziala.md) |

## Czego AIM nie robi

- **Nie jest modelem językowym w rodzaju ChatGPT.** Tworzy małe programy o jasno określonym zadaniu.
- **Nie zastąpi ogólnego języka programowania.** Program ma ustaloną pamięć i limit kroków. Nie ma rekurencji.
- **Nie trenuje dużych sieci.** Nauka dotyczy małych klasyfikatorów. Taka sieć może się mylić, dlatego sprawdź ją na własnych danych.
- **Część przykładów to eksperymenty.** Dotyczy to między innymi nauki z korekt i rozmów z asystentem.

[Kiedy warto użyć AIM](docs/zastosowanie.md)

## Rozwój projektu

Poniższe narzędzia badawcze uruchomisz ze źródeł. Nie wchodzą do instalowanego AIM. Wyniki na GPU dotyczą opisanych prób na konkretnym urządzeniu.

- [Ładowanie ekspertów Qwen4 na żądanie](docs/eksperci-25.md) odtwarza bloki GGUF wybrane przez router i korzysta z jąder CPU llama.cpp. Eksperyment wymaga osobnego mostu dla Windows.
- Dev5 wprowadza [bufor ekspertów z limitem RAM](docs/bufor-25.md). Porównaliśmy [osiem kroków Qwen4](docs/trasy-25.md) z llama.cpp na CPU oraz [powtarzalność obliczeń na Intel Arc](docs/matmul-25.md).
- W Dev6 badamy [odwracalny zapis wag ekspertów](docs/grupy-25.md), [dopasowanie neuronów SwiGLU](docs/neurony-25.md), [podprzestrzenie FFN](docs/podprzestrzenie-25.md) oraz [generację SmolLM2 na Intel Arc](docs/smol-25.md).
- W Dev6.7 sprawdzisz [podobieństwa fragmentów dużych grafów ONNX](docs/funkcje-aimonnx-25.md) i [działanie SmolLM2 na GPU](docs/tekst-smol-25.md). Domyślnie działa oryginalny ONNX.
- [SmolLM2 w trybie SYCL na życzenie](docs/smol-sycl.md) opisuje budowę biblioteki, przygotowanie wag i porównanie odpowiedzi z ONNX na Intel Arc 130V. W [próbie na jednym laptopie](docs/smol-sycl.md#szybkość-i-pamięć-bieżącej-biblioteki) z dwoma tekstami rozgrzany tryb SYCL tworzył średnio o 31–34% więcej tokenów na sekundę niż oryginalny model ONNX uruchomiony przez DirectML. Szczyt pamięci procesu był o około połowę niższy, a odpowiedzi były takie same jak z ONNX. Program działa tylko na tej karcie z jedną wersją sterownika. Domyślnie AIM nadal używa ONNX.

[Jak uruchomić testy](docs/jak-dziala.md#testy) · [Zestawy zgodności](conformance/README.md) · [Historia prac](docs/postepy.md)

## Licencja

Copyright 2026 grzegorz2047. Projekt jest udostępniany na licencji [Apache License 2.0](LICENSE). Zbiór cyfr UCI pobierasz osobno. Ma on własną licencję CC BY 4.0, opisaną w [przewodniku po cyfrach](docs/cyfry.md).
