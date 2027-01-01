# AIM 26.0 · Co nowego i jak zacząć

[English](en/aim-26.md) · **Polski**

Programy, modele i zapisane projekty z AIM 25.0.1 nadal otworzysz poleceniem `aim`, bez migracji. Plików ONNX zbudowanych w 25.0.1 nie trzeba budować ponownie. **Importujesz moduły AIM we własnym skrypcie albo uruchamiasz je po nazwie w terminalu?** [Zmień nazwy](#nowe-nazwy-modułów-pythona) przed aktualizacją.

## Funkcje w osobnych plikach

Większą sieć możesz teraz podzielić na kilka plików `.aim`. Program główny importuje moduły przez `import "glowica.aim" as glowica` i wywołuje ich funkcje. `aim build` wstawia użyte funkcje do modelu, więc gotowy model nie potrzebuje importowanych plików `.aim`. Duży graf `net multi` może nadal wymagać osobnych plików wag.

Wypróbuj przykład z dwiema głowicami uwagi, jedną z wagami i drugą zapisaną jako czytelna funkcja. Uruchom w katalogu z kodem źródłowym:

```sh
aim check examples/net/uwaga/uwaga.aim
aim build examples/net/uwaga/uwaga.aim
```

[Zasady dla modułów w `net`](funkcje-net-25.md#funkcje-z-innych-plików) · [Własne funkcje w dużych grafach `net multi`](multi-net-25.md#własne-funkcje-i-moduły)

## Modele ONNX zachowują nazwy

- `aim convert` zachowuje nazwy wejść i wyjść, które da się zapisać w AIM. Gdy nazwę trzeba zmienić, np. `input.1`, polecenie wypisuje starą i nową.
- `convert` i `verify` pokazują metadane, których program `net` nie przechowuje, np. nazwy klas.
- Komentarze w programach `net` kończą się także na pojedynczym znaku CR, czyli końcu wiersza z bardzo starych plików Mac. Wcześniej AIM pomijał tekst za nim. Jeśli Twój plik ma takie końce wierszy, sprawdź, co stoi za komentarzami. Pliki z końcami wierszy z Windowsa i Linuksa działają jak dotąd.

[Co sprawdzić przed podmianą modelu](onnx-net-23.md#co-sprawdzić-przed-podmianą-modelu-w-aplikacji)

## Nowe nazwy modułów Pythona

Moduły biblioteki są teraz w pakiecie `aim_lang`. Dawne nazwy, takie jak `aim_extensions` czy `runtime`, już nie działają. Polecenie `aim` i `python aim.py` się nie zmieniły.

We własnym skrypcie użyj nowej nazwy:

```python
from aim_lang.records.extensions import compile_pair
```

Starsze przewodniki uruchamiały też dwa moduły wprost w terminalu. Użyj zamiast nich tych poleceń:

| Do 25.0.1 | Teraz |
|---|---|
| `python -m aim_text` | `aim text` |
| `python aim_cost.py` | `aim cost` |

W katalogu z kodem źródłowym działają też `python aim.py text` i `python aim.py cost`. Sześć eksperymentalnych narzędzi Qwen4 jest teraz w `tools/qwen4`. Są dostępne tylko z kodem źródłowym. [Tabela wszystkich dawnych i nowych nazw](nazwy-modulow.md)

## Dla osób z kartą Intel Arc 130V

Kod źródłowy zawiera eksperymentalny tryb, który generuje tekst modelem SmolLM2-135M przez SYCL. Działa z jedną kartą i jedną wersją sterownika, a zbudować trzeba go samodzielnie. Nie należy do instalowanego AIM, które nadal korzysta z ONNX. [Wymagania i kolejne kroki](smol-sycl.md)

## Wektory tekstu UTF-8 i `weights int8` w ramkach

W programach `frame`, `record` i `decide` dostępne są nowe operacje na wektorach bajtów UTF-8 zgodne bitowo w NumPy, ONNX Runtime i WebAssembly:

- `trim_prefix(a, b)` usuwa z początku wektora `a` najdłuższy spójny prefiks (co najmniej 4 bajty, na granicach słów) występujący w `b` i uzupełnia koniec zerami.
- `overlap(a, b)` zwraca procent (`0…100`) czterobajtowych okien znormalizowanego tekstu `a` obecnych w `b`.
- `ngrams(wektor, K)` zlicza zahaszowane 3-gramy i 4-gramy znakowe do `K` kubełków (`8…256`), a `wyliczony_wektor[i]` odczytuje pojedynczy bajt wyliczonego wektora.
- `margin(model(...))` zwraca znormalizowaną przewagę dwóch najlepszych logitów (`0…100`), a `weights int8` oraz `text_ngrams K` w bloku `train` uczą klasyfikator gotowy do `aim pack` bez przesterowania `score`.

## Przed aktualizacją

Zachowaj kopię swoich programów i modeli. Jeśli przechodzisz z 25.0 lub starszej wersji, sprawdź, [które pliki ONNX zbudować ponownie](aim-25.md#które-pliki-onnx-zbudować-ponownie).
