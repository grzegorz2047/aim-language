# AIM 26.0 · Co nowego i jak zacząć

[English](en/aim-26.md) · **Polski**

Programy, modele i zapisane projekty z AIM 25.0.1 działają bez zmian. Plików ONNX zbudowanych w 25.0.1 nie trzeba budować ponownie. **Jeśli Twój skrypt w Pythonie importuje moduły AIM, zmień w nim nazwy** przed aktualizacją.

## Funkcje w osobnych plikach

Większą sieć możesz teraz podzielić na kilka plików `.aim`. Program główny importuje moduły przez `import "glowica.aim" as glowica` i wywołuje ich funkcje. `aim build` wstawia użyte funkcje do modelu, więc gotowy plik działa bez modułów.

Wypróbuj przykład z dwiema głowicami uwagi, jedną z wagami i drugą zapisaną jako czytelna funkcja. Uruchom w katalogu z kodem źródłowym:

```sh
aim check examples/net/uwaga/uwaga.aim
aim build examples/net/uwaga/uwaga.aim
```

[Zasady dla modułów w `net`](funkcje-net-25.md#funkcje-z-innych-plików) · [Własne funkcje w dużych grafach `net multi`](multi-net-25.md#własne-funkcje-i-moduły)

## Modele ONNX zachowują nazwy

- `aim convert` zachowuje nazwy wejść i wyjść, które da się zapisać w AIM. Gdy nazwę trzeba zmienić, np. `input.1`, polecenie wypisuje starą i nową.
- `convert` i `verify` pokazują metadane, których program `net` nie przechowuje, np. nazwy klas.
- Komentarze w programach `net` kończą się poprawnie także w plikach ze starymi końcami wierszy z systemu Mac.

[Co sprawdzić przed podmianą modelu](onnx-net-23.md#co-sprawdzić-przed-podmianą-modelu-w-aplikacji)

## Nowe nazwy modułów Pythona

Wszystkie moduły są teraz w pakiecie `aim_lang`. Dawne nazwy, takie jak `aim_extensions` czy `runtime`, już nie działają. Polecenie `aim` i `python aim.py` się nie zmieniły.

```python
from aim_lang.records.extensions import compile_pair
```

[Tabela wszystkich dawnych i nowych nazw](nazwy-modulow.md)

## Dla osób z kartą Intel Arc 130V

Kod źródłowy zawiera eksperymentalny tryb, który generuje tekst modelem SmolLM2-135M przez SYCL. Działa z jedną kartą i jedną wersją sterownika, a zbudować trzeba go samodzielnie. Nie należy do instalowanego AIM, które nadal korzysta z ONNX. [Wymagania i kolejne kroki](smol-sycl.md)

## Przed aktualizacją

Zachowaj kopię swoich programów i modeli. Jeśli przechodzisz z 25.0 lub starszej wersji, sprawdź, [które pliki ONNX zbudować ponownie](aim-25.md#które-pliki-onnx-zbudować-ponownie).
