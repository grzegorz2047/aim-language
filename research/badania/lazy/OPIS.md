# Wczytywanie wag na żądanie · wynik próby

2026-12-31. ONNX Runtime 1.32.0, CPU, Windows, pliki w pamięci podręcznej systemu. Poza repozytorium, bez zmian w AIM.
Uzupełnia analizę `../claude-porzadki/ANALIZA-LADOWANIE-WAG.md`. Poprawione po niezależnej recenzji.

## Wniosek

**AIM nie potrzebuje własnego mechanizmu, ale potrzebne są dwa warunki naraz:**

1. wagi leżą w osobnym pliku obok modelu,
2. ONNX Runtime ma wyłączone przepakowanie wag (`session.disable_prepacking=1`).

Wtedy system czyta tylko wagi użytej gałęzi. Sam osobny plik nie wystarcza. Przy ustawieniach domyślnych i gałęziach obok siebie ONNX Runtime czyta i kopiuje wszystkie wagi już przy otwieraniu modelu.

Zysk jest tylko w modelach, które używają części wag, na przykład z ekspertami. Jeśli model używa wszystkich, spada zajęta pamięć, ale każde kolejne przejście jest wolniejsze.

## Próba 1: osiem gałęzi po 32 MiB, potrzebna jest jedna

| Sposób | Do pierwszego wyniku | Zajęta pamięć, 1 gałąź | Zajęta pamięć, 8 gałęzi |
|---|---:|---:|---:|
| Wagi w środku pliku ONNX | 238 ms | 260 MiB | 260 MiB |
| Osobny plik, gałęzie obok siebie | 250 ms | 260 MiB | 260 MiB |
| **Osobny plik, gałęzie obok siebie, bez przepakowania** | 19 ms | 4 MiB | 4 MiB |
| Osobny plik, gałęzie zagnieżdżone | 49 ms | 36 MiB | 36 MiB |
| **Osobny plik, gałęzie zagnieżdżone, bez przepakowania** | 19 ms | 4 MiB | 4 MiB |
| Osobny plik, zagnieżdżone, skrót całości przy starcie | 186 ms | 37 MiB | 36 MiB |
| Osiem małych modeli, wszystkie naraz | 407 ms | 260 MiB | 267 MiB |
| Osiem małych modeli, na żądanie | 55 ms | 35 MiB | 268 MiB |
| Na żądanie, skrót wagi przy pierwszym użyciu, bez przepakowania | 31 ms | 35 MiB | 268 MiB |

Zajęta pamięć to pamięć prywatna procesu ponad stan po starcie Pythona. Strony zmapowanego pliku liczą się osobno, bo system może je zwolnić. Mediana z 5 uruchomień.

- **Dowód czytania na żądanie:** bez przepakowania w RAM jest 39 MiB, czyli jedna waga i trochę narzutu. Tak jest w obu układach gałęzi.
- **Układ zagnieżdżony z ustawieniami domyślnymi** wygląda dobrze (36 MiB) tylko dlatego, że ONNX Runtime przepakował jedną, akurat niepotrzebną wagę. W RAM jest wtedy 70 MiB.
- **Skrót całego pliku przy starcie** czyta wszystko i odbiera zysk czasu.
- **Skrót wagi przy pierwszym użyciu** kosztuje około 12 ms na wagę i jedną prywatną kopię tej wagi.
- **Uszkodzona waga:** bez kontroli model podaje inny wynik bez błędu. Kontrola przy pierwszym użyciu zatrzymuje program tylko wtedy, gdy zmieniona waga jest potrzebna.
- Ostatnie bity wyniku zależą od przepakowania. Kto obiecuje zgodność co do bitu, musi ustalić to ustawienie.

## Próba 2: SmolLM2-135M, wszystkie wagi potrzebne

| Sposób | Kontrola | Do pierwszego wyniku | Kolejne przejście | Zajęta pamięć |
|---|---:|---:|---:|---:|
| Wagi w środku pliku ONNX | 0 ms | 1010 ms | 15 ms | 640 MiB |
| Wagi w osobnym pliku | 0 ms | 662 ms | 15 ms | 529 MiB |
| Osobny plik, bez przepakowania | 0 ms | 388 ms | 24 ms | 123 MiB |
| Osobny plik i skrót całości | 277 ms | 875 ms | 14 ms | 530 MiB |
| Osobny plik i skróty wag, 1 wątek | 283 ms | 888 ms | 14 ms | 530 MiB |
| Osobny plik i skróty wag, 4 wątki | 103 ms | 702 ms | 14 ms | 530 MiB |

Mediana z 3 uruchomień, 8 tokenów wejścia, 4 wątki. Wszystkie warianty wybrały ten sam token.

- Sprawdzanie na żądanie nic tu nie daje, bo model używa wszystkich wag.
- Bez przepakowania spada pamięć prywatna, ale w RAM nadal jest podobnie dużo: 529 zamiast 529 MiB. Różnica polega na tym, że strony pliku system może zwolnić.
- Czas przejścia dotyczy tej próby na CPU. Nie mówi o tokenach na sekundę ani o karcie graficznej.
- Skróty osobnych wag można liczyć równolegle. Tabela dotyczy kodu próby. Kod AIM (`_pins`) zmierzył recenzent: około 520 ms po kolei i 240 ms w 4 wątkach, skróty identyczne.

## Co warto zrobić w AIM

1. **Zwykłe programy: nic.** Największy model w repozytorium ma 3 MB.
2. **Dokumentacja `net multi`:** otwierać model przez ścieżkę, a dla modeli używających części wag wyłączyć przepakowanie. Zaznaczyć, że `net multi` zachowuje zewnętrzne wagi, ale ich nie wydziela. Jeśli źródłowy ONNX ma wagi w środku, wynik też je ma.
3. **Skróty w kilku wątkach w `net multi`:** mała zmiana w `_pins`, na tym modelu około 2 razy szybciej. Nie obejmuje ścieżki `aim.iq` od Qwen 32B, która liczy też skrót całego pliku GGUF.
4. **Kontrola przy pierwszym użyciu:** dopiero gdy AIM będzie uruchamiał model z ekspertami.

## Czego nie sprawdzono

Odczytu z zimnego dysku, modelu większego niż RAM, DirectML, Linuksa i przeglądarki. Gałęzie w próbie 1 są sztuczne.
