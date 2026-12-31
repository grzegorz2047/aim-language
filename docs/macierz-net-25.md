# Jak AIM odtwarza macierze wag

W [przykładzie z czterema warstwami](funkcje-net-25.md) każda warstwa wywołuje tę samą funkcję z własnymi wagami. Od wersji rozwojowej 25.0.0.dev2 AIM sprawdza też, czy da się zapisać każdą macierz krócej i odtworzyć wszystkie bity FP32, w tym znak zera.

```sh
mkdir macierze25
python aim.py convert examples/lab2/fields.batch4.onnx --strict -o macierze25/pola.aim
python aim.py build macierze25/pola.aim
python aim.py verify macierze25/pola.safetensors --against examples/lab2/fields.batch4.onnx
```

W pliku `pola.aim` znajdziesz obie formy deklaracji.

```aim-net
weight layers_0_weight: [f32; 128, 64]
weight layers_1_weight: [f32; 128, 128] = bits(layers_1_weight_0, layers_1_weight_1, layers_1_weight_2, base=939524096, digest="4ae3e9bce6c0307161d7de17bc0de6cd98b67e378b98bcf4850f5ad818aaa5b1", mask=2281701375)
```

Pierwsza macierz znajduje się w pliku wag pod własną nazwą. Druga korzysta z trzech tablic. Pierwsza przechowuje zmienne bity, druga pozycje wyjątków, trzecia ich oryginalne wartości. Cały dalszy kod odwołuje się do zwykłej macierzy `layers_1_weight`.

## Pięć sposobów zapisu

Argumenty pozycyjne to osobne, niepowtarzające się klucze pliku SafeTensors. Każda funkcja wymaga też atrybutu `digest` z SHA-256 bajtów odtworzonej macierzy FP32 w kolejności wierszy. Plik wag ma osobny skrót w deklaracji `weights`.

| Funkcja | Co trafia do pliku i jak AIM odtwarza macierz |
|---|---|
| `f32(a, …)` | Macierz FP16 o tych samych wymiarach. Konwerter sprawdza, czy powrót do FP32 zachowuje wszystkie bity oryginału. |
| `sparse(i, v, …)` | Macierz wypełniona dodatnimi zerami. W pozycjach `i` AIM wpisuje `v`, w tym ewentualne ujemne zera. |
| `lookup(t, k, …)` | Słownik FP32 i macierz indeksów 8- lub 16-bitowych. Wynikiem jest `t[k]`. |
| `bits(a, …)` | `base` ustala bity wspólne, `mask` wskazuje zmienne. Każdemu wskazanemu bitowi, od najmłodszego, odpowiada jeden wiersz bajtów w `a`. Najmłodszy bit pierwszego bajtu odpowiada pierwszej liczbie. Niewykorzystane bity na końcu wiersza muszą być zerami. |
| `outer(x, y, …)` | Dwa wektory FP32. Element w wierszu `r` i kolumnie `c` powstaje przez pojedyncze mnożenie `x[r] * y[c]` w FP32. |

`bits` i `outer` dopuszczają dodatkową parę argumentów `i, v`. Po odtworzeniu macierzy AIM zastępuje wskazane liczby wartościami z `v`. Indeksy są rosnącymi liczbami uint32 od zera, liczonymi wierszami. Wartości są liczbami FP32. W `outer` poprawki mogą objąć najwyżej 1/16 macierzy.

## Kiedy zapis się opłaca

Konwerter rozważa dwuwymiarowe wagi FP32 od 128 elementów. Próbki pomagają wybrać kandydatów na iloczyn i rzadko zmieniające się bity. Zaokrąglenia przy szukaniu czynników mogą ukryć istniejący iloczyn. Każdy przyjęty zapis musi przejść pełne porównanie bitów. AIM uwzględnia koszt deklaracji i nagłówków SafeTensors. Jeśli suma kosztów nie spada względem tego samego kodu z pełnymi tablicami, pozostawia tablice.

W `pola.report.json` sekcja `weight_encoding` zawiera kilka niezależnych miar.

- `functions` pokazuje sposób odtworzenia każdej zakodowanej macierzy, rozmiar danych przed i po oraz liczbę poprawek.
- `plain_file_bytes` i `stored_file_bytes` obejmują cały plik wag. Od różnicy AIM odejmuje koszt dodatkowego tekstu `source_extra_bytes`, uzyskując `saved_bytes`.
- `flat_program_bytes` i `stored_program_bytes` sumują kod UTF-8, plik wag i fragmenty `graph` przy tej samej nazwie programu. Uwzględniają również wpływ wydzielenia `fn`. Raport JSON i produkty polecenia `build` są poza sumą.

Opcja `--flat` zachowuje osobne operacje i pełne tablice. W obu trybach obowiązują [limity sieci](onnx-net-23.md). Przed odtwarzaniem AIM sprawdza wymiary i łączny rozmiar rozwiniętych wag, domyślnie do 64 MiB. Przy budowie ONNX odtwarza całe macierze. Mniejszy plik źródłowy z wagami nie gwarantuje niższego szczytu RAM.
