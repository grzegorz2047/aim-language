# AIM 24.0 · Kompresja GGUF i odczytywanie filtrów

`aim gguf pack` zapisuje pojedynczy plik GGUF v3 little-endian w archiwum `.aimgg`. Porównuje całą odtworzoną zawartość ze źródłem przed udostępnieniem wyniku. Archiwum oszczędza miejsce na dysku i podczas przesyłania. Przed wczytaniem modelu do LM Studio trzeba odtworzyć GGUF. Rozmiar wag w pamięci i koszt wykonania modelu pozostają takie same.

`aim gguf discover` szuka prawidłowości w wagach FP32. Z wybranego kanału `aim gguf extract` buduje wykonywalny program AIM. Zakres tej konwersji to jedno okno czterech próbek. Do konwersji całych obsługiwanych grafów ONNX służy [aim convert](onnx-net-23.md).

## Wypróbuj na małym pliku

Zainstaluj [polecenie aim](cli.md#instalacja-polecenia-aim) z wersji 24.0. Na Pythonie 3.10–3.13 instalacja dodaje `backports.zstd`. Python 3.14 ma Zstandard w bibliotece standardowej. Przykład wymaga jedynie CPU. W katalogu źródeł wykonaj poniższe polecenia. Jeśli masz już `demo.gguf` z paczki, pomiń pierwsze z nich.

```sh
python tools/gguf_demo24.py demo.gguf
aim gguf discover demo.gguf
aim gguf extract demo.gguf --tensor blk.0.ssm_conv1d.weight --channel 0 -o filtr.aim
aim run filtr.aim --tensor '[[4,2,6,12]]' --json
```

Generator przygotowuje syntetyczne dane testowe o rozmiarze 47 456 B. Kanał 0 bierze połowę różnicy dwóch ostatnich próbek i dodaje małą poprawkę z dwóch pierwszych. Dla tego wejścia wynik to `(12 − 6) / 2 + 4 / 256 + 2 / 128 = 3,03125`. Możesz przenieść sam `filtr.aim` i uruchomić go tam, gdzie jest AIM 24.

```sh
aim gguf pack demo.gguf -o kopia.aimgg --json
aim gguf verify kopia.aimgg --against demo.gguf --json
aim gguf unpack kopia.aimgg -o odtworzony.gguf --against demo.gguf --json
```

- Podawaj **nowe nazwy** plików wyjściowych w istniejącym, zaufanym katalogu. AIM zapisuje dane tymczasowo i po weryfikacji udostępnia gotowy wynik. Jeśli w międzyczasie powstanie inny plik o tej nazwie, AIM go zachowa. Przy rozpakowaniu zapewnij wolne miejsce na cały model.
- W Windows wynik dziedziczy uprawnienia katalogu docelowego przy tworzeniu pliku. Zapis korzysta ze zmiany nazwy bez zastępowania celu. Na systemach POSIX AIM przed rozpoczęciem zapisu sprawdza obsługę dowiązań twardych w katalogu tymczasowym na tym samym nośniku.
- `verify` bez `--against` sprawdza m.in. strukturę archiwum, indeks GGUF i skróty SHA-256. Pole `identical` ma wtedy wartość `null`. Do potwierdzenia pochodzenia użyj zaufanego oryginału lub porównaj jego znany skrót. Same sumy w archiwum nie uwierzytelniają nadawcy.
- `--against` porównuje bajty z podanym plikiem. `verify` zwraca kod 1 przy różnicy i podaje `first_mismatch_byte` liczony od zera. `unpack` odmawia zapisu przy różnicy. Kod 0 oznacza powodzenie, 2 oznacza odmowę lub błąd. Każde polecenie `gguf` obsługuje `--json`.
- `pack`, `verify` i `unpack` domyślnie dopuszczają GGUF do 32 GiB. Wielkość można zmienić przez `--max-mib`. Fragment ma do 8 MiB. Indeks GGUF ma osobny limit 256 MiB, do 100 000 tensorów, do 100 000 kluczy i łącznie do 4 000 000 elementów tablic metadanych, w tym zagnieżdżonych. Dekoder czyta indeks jednokrotnie, sprawdzając rozmiar każdego pola przed jego pobraniem. Wielkość fragmentu nie jest limitem pamięci całego procesu.

## Przykład z Qwen3.5-2B-Q4_K_M

```sh
aim gguf discover Qwen3.5-2B-Q4_K_M.gguf --json
aim gguf extract Qwen3.5-2B-Q4_K_M.gguf --tensor blk.0.ssm_conv1d.weight --channel 4223 --pattern delta_1 -o qwen.aim
aim run qwen.aim --tensor '[[1,1,1,1]]' --json
```

Tak wygląda wygenerowany program dla tego kanału.

```text
opset 17 ir 8
net filtr(x: [f32; 1, 4]) -> [f32; 1] {
    let delta_1 = vector_f32(values=[0.0, 0.0, -1.0, 1.0])
    let skala = vector_f32(values=[0.1787109375])
    let wzorzec = delta_1 * skala
    let poprawka = vector_f32(values=[0.0007476806640625, 0.0022125244140625, 0.0, 0.0])
    let wagi = wzorzec + poprawka
    let wynik = x @ wagi
    return wynik
}
```

Dla czterech jedynek sama różnica dałaby zero. Poprawka przywraca wynik `0.002960205078125`. Program najpierw odtwarza wagi, a potem wykonuje jeden iloczyn skalarny. Rozbicie go na dwa iloczyny mogłoby zmienić zaokrąglenia.

`vector_f32(values=[…])` jest stałą jednowymiarową w programie `net`. Przyjmuje od 1 do 4096 skończonych liczb po konwersji do FP32. W ONNX powstaje węzeł `Constant`. Osobny plik wag nie jest potrzebny.

### Co sprawdza ekstrakcja

1. AIM wybiera kanał liczony od zera w tensorze FP32 o wymiarach GGUF `[4, N]`. Domyślne `--pattern best` dopasowuje skalę do każdego z 15 wzorców i wybiera najmniejszy względny błąd L2 współczynników. Można wskazać konkretny wzorzec. Filtry zerowe i niefinitywne są pomijane w analizie i odrzucane przy ekstrakcji.
2. AIM zapisuje resztę i sprawdza wszystkie cztery współczynniki bit po bicie. Gdy takiego rozkładu nie da się potwierdzić, próbuje zapisać pierwotny wektor wprost. Pole `used_pattern` mówi, który wariant powstał.
3. Na CPU w ONNX Runtime AIM porównuje program z bezpośrednim iloczynem skalarnym dla czterech wektorów bazowych, samych jedynek i naprzemiennych znaków. Sprawdza wersję z optymalizacjami i bez nich. Te sześć prób dotyczy pojedynczego filtra. Nie dowodzi zgodności całej sieci ani działania na dowolnym urządzeniu.

W badanym pliku `discover` sprawdził 110 592 kanały `ssm_conv1d.weight`. W granicy 10% względnego błędu wag zmieściło się 37 251 filtrów, w granicy 1% było ich 688, a dopasowań dokładnych zaledwie 3. Do `delta_1` w granicy 10% pasowało 445 kanałów. Liczności poszczególnych wzorców mogą się pokrywać. Błąd dopasowania dotyczy współczynników przed naniesieniem poprawki. Nie wyznacza błędu odpowiedzi modelu.

## Jak działa archiwum AIMGG24

- Dla bloków Q4_K, Q5_K i Q6_K AIM rozdziela skale i kody, przewiduje rozkład kodów z metadanych i zapisuje je koderem entropijnym rANS. Odtwarza oryginalne skwantowane bity bez ponownej kwantyzacji.
- Dla BF16 i F16 próbuje skompresować młodsze i starsze bajty ułożone w dwóch osobnych kolumnach. W FP32 porównuje zapis czterech kolumn z 13 regułami odtwarzania z kodów BF16. Wyjątki zachowuje jako indeks i oryginalne bity FP32.
- Dla każdego fragmentu porównuje wielkość z bezpośrednim Zstandard i surowymi bajtami. Zachowuje także nagłówek, odstępy, dopełnienie i końcówkę. Typy tensorów bez dedykowanego kodera zachowuje jako ciąg bajtów. Przy małych lub mało podatnych danych narzut archiwum może przekroczyć zysk.
- `discover` raportuje regułę z najmniejszą liczbą wyjątków w każdym fragmencie FP32. `pack` wybiera według rozmiaru. W badanym Qwenie reguły `v`, `1+v` i `-exp(v)` odtworzyły łącznie 548 672 wartości FP32 bez żadnego wyjątku. Każda wciąż wymaga kodu `v`. Takie dopasowanie może pochodzić z konwersji wag do GGUF. Sama zgodność liczb nie dowodzi, że sieć nauczyła się danej funkcji.

### Pomiar całych plików

| Lokalny plik GGUF | Oryginał w B | AIMGG24 w B | Oszczędność | Porównanie |
| --- | ---: | ---: | ---: | --- |
| Qwen3.5-2B-Q4_K_M.gguf | 1 270 808 032 | 1 189 360 141 | 6,41% | zgodny bajt po bajcie |
| mmproj-Qwen3.5-2B-BF16.gguf | 671 372 416 | 466 125 600 | 30,57% | zgodny bajt po bajcie |

Drugi plik to osobny moduł wizyjny. W samych jego tensorach BF16 uporządkowanie bajtów przed Zstandard 5 zmniejszyło strumień z 510 844 664 do 460 173 446 B. Na danych kontrolnych utworzonych przez przeliczenie tych samych wartości do F16 strumień zmalał z 505 061 200 do 440 901 176 B. Ten drugi pomiar dotyczy symulacji F16. Archiwum modułu wizyjnego zachowuje BF16 bez zmian.

Na tym laptopie pakowanie tekstowego Qwena z kontrolą zajęło około 129 s, rozpakowanie z dodatkowym porównaniem około 47 s. To pojedynczy pomiar na CPU podczas innych testów. Wyniki zależą od danych, procesora i wersji bibliotek. SHA-256 badanego tekstowego GGUF to `0bfe35afc9f05b7fac3fa04925e051ac7939a42a8a17ea11afc99701bea826cc`.
