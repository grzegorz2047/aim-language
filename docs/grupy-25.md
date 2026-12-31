# Dev6 · Ile da się zaoszczędzić na wagach ekspertów Qwen4?

**W badanej próbce zyskaliśmy 55,43 MiB, czyli 2,39% po doliczeniu indeksu.** Najlepszy wynik dała zmiana kolejności bajtów przed kompresją Zstandard. Wspólna macierz i poprawki XOR nie wygrały ze zwykłym Zstandard w żadnej ze 120 grup.

Próba obejmuje 3480 różnych projekcji wskazanych przez [osiem kroków po słowie Hello](trasy-25.md) w Qwen4-35B-A3B-GGUF UD-Q4_K_XL. Wszystkie użyte wagi pochodziły z lokalnych plików. Powroty do tego samego eksperta w kolejnych krokach liczymy w eksperymencie z buforem. Tutaj każda macierz występuje tylko raz.

## Jak odtwarzamy macierze

[Moduł shared](../tools/qwen4/shared.py) przyjmuje listę macierzy o jednakowej długości. Zachowuje oryginalne skwantowane bajty wraz ze skalami i wszystkimi bitami nagłówków. `auto` porównuje dostępne warianty i wybiera najmniejszy kompletny kontener. Koszt wyboru powstaje przy pakowaniu. Można też jawnie wskazać metodę. Dane testowe mają po 4096 bloków GGUF w macierzy.

| Metoda | Co zapisujemy | Bajty dla 120 kontenerów |
|---|---|---:|
| `raw` | Oryginalne bajty i nagłówki kontenerów | 2 435 163 880 |
| `zstd` | Oddzielna ramka dla każdej macierzy | 2 416 366 329 |
| `xor` | Pierwsza macierz i poprawki XOR wobec niej, każda w osobnej ramce | 2 434 592 111 |
| `group` | Jeden strumień dla całej grupy | 2 416 280 263 |
| `shuffle` | Bajt 0 wszystkich bloków, potem bajt 1 i kolejne | 2 389 962 397 |
| `split` | Osobne ramki metadanych i pozostałych bajtów każdej macierzy | 2 394 213 791 |
| `columns` | Jak w `split`, dodatkowo metadane zapisane kolumnami | 2 386 893 703 |
| Wybór dla każdej grupy | 96 grup `columns` i 24 grupy `shuffle` | **2 376 772 431** |

Wszystkie ramki Zstandard używają poziomu 1. Przez metadane rozumiemy pierwsze 16 B bloku Q4_K i Q5_K lub ostatnie 18 B bloku Q6_K. Kontener zawiera wersję, tryb, wymiary, długości części i skróty SHA-256. Dla dowolnych danych nagłówek może spowodować wzrost rozmiaru nawet przy wyborze `raw`.

| Typ | Projekcje | Bajty GGUF | Bajty najlepszego zapisu | Oszczędność przed indeksem |
|---|---:|---:|---:|---:|
| Q4_K | 1322 | 779 747 328 | 748 091 676 | 4,06% |
| Q5_K | 1442 | 1 039 532 032 | 1 028 137 847 | 1,10% |
| Q6_K | 716 | 615 874 560 | 600 542 908 | 2,49% |

[Próba](../tools/qwen4/probe_shared.py) mierzy też długość zwartego indeksu JSON. Nazwy tensorów, typy, rozmiary kontenerów, identyfikatory ekspertów i niezależne SHA-256 projekcji dały 257 978 B. Razem z kontenerami to 2 377 030 409 B wobec 2 435 153 920 B danych GGUF. Raport zawiera długości. Program tworzy kontenery w pamięci, po czym je zwalnia. Nie zapisuje nowej kopii modelu. Nie mierzyliśmy kompresji całego modelu ani całkowitego użycia RAM po wdrożeniu.

## Czy istnieje wspólna baza?

Każda grupa odpowiada jednej warstwie i jednej roli (`gate`, `up` lub `down`). W obrębie grupy wybieramy jako bazę macierz o najmniejszym użytym ID. To stała reguła. W 14 254 080 blokach nie znaleźliśmy ani jednego identycznego bloku powtórzonego **w obrębie tej samej grupy**. Test nie szukał identyczności między różnymi warstwami ani podobieństwa po przestawieniu neuronów.

- Dla kontroli dodatniej zmieniliśmy co pięćdziesiąty bajt syntetycznej kopii macierzy. Baza z poprawką zajęła mniej niż 60% rozmiaru dwóch oryginałów.
- W kontroli ujemnej przetasowaliśmy całe bloki bazy. Sumaryczna długość samych poprawek była identyczna dla prawdziwej i przetasowanej bazy i wyniosła 2 351 687 854 B. Koszt samej bazy policzyliśmy osobno w obu pełnych zapisach.

Te wyniki przemawiają przeciw poprawkom XOR na odpowiadających sobie pozycjach tej próbki. Różne funkcje mogą mieć podobny układ bajtów, a podobne funkcje mogą mieć inaczej uporządkowane kanały. Zachowanie wszystkich bajtów pozwala sprawdzić odtworzenie bez zgadywania semantyki ekspertów.

## Dostęp do jednej macierzy

```python
from hashlib import sha256
from io import BytesIO
from tools.qwen4.shared import encode_group, decode_group, read_row

def sprawdz(macierz_a, macierz_b):
    wzorzec = sha256(macierz_b).hexdigest()
    zapis = encode_group([macierz_a, macierz_b])
    assert decode_group(zapis) == [macierz_a, macierz_b]
    assert read_row(BytesIO(zapis), 1, wzorzec) == macierz_b
```

`read_row` używa indeksu od zera i wymaga niezależnego skrótu żądanej macierzy. Sprawdza przy tym tylko zwracane dane. Każdy wątek powinien otworzyć osobny uchwyt pliku, bo odczyt zmienia pozycję w strumieniu. Do kontroli całej grupy służy `decode_group`. Tryb `xor` potrzebuje również bazy, a `group` odczytu całej ramki. W `columns` i `split` wystarczą nagłówek i dwie części wybranej macierzy.

Odczytaliśmy wszystkie 3480 macierzy pojedynczo w odwrotnej kolejności w każdej grupie. Porównanie SHA-256 i bajtów przeszło dla wszystkich. Strumień w pamięci zwrócił łącznie 2 377 756 407 B z ponownymi odczytami nagłówków. Gdyby za każdym razem wczytywać cały wybrany kontener od początku, potrzeba byłoby 71 239 247 149 B. Ten drugi wariant to wyliczenie dla braku bufora. Żadna z tych liczb nie opisuje fizycznego transferu dysku.

## Kontrola na Intel Arc 130V

[Próba GPU](../tools/qwen4/probe_shared_gpu.py) tworzy grupy ośmiu ekspertów w kolejności routera z pierwszego kroku. Dla każdej roli weryfikuje pełną grupę, a potem pobiera drugą macierz przez `read_row`. W trybie XOR wymusza to użycie poprawki. Oryginał rozpakowuje GGML, a odtworzone wagi rozpakowuje AIM. Kontrola FP32 obejmuje też znaki zera. Wzorcowy fragment ONNX ma osadzone stałe. Odtworzone stałe podajemy [z RAM podczas budowy sesji](matmul-25.md).

Sprawdziliśmy pary warstwa/ekspert 0/46, 8/167, 15/145, 20/223 i 39/122. Ostatnie dwie zawierają Q6_K. Dla każdej pary użyliśmy 16 syntetycznych wejść z jedną i z 16 kolumnami. Profile potwierdziły DirectML. Dla `auto` i wymuszonego `xor` osobno zgadzało się **2 785 280 z 2 785 280 wyników FP32**. Przeszły też wszystkie rozgrzewki i łącznie 1280 par wywołań mierzonych w obu próbach.

W pierwszej próbie w każdej z 20 konfiguracji wystąpiły zarówno serie szybsze, jak i wolniejsze od wzorca. W powtórzeniu `auto` wszystkie skróty danych wejściowych i wyjściowych pozostały identyczne. Dwie z dziesięciu konfiguracji nie miały wolniejszej serii, siedem miało wyniki mieszane. Ekspert 145 z warstwy 15 dla 16 kolumn był wolniejszy we wszystkich czterech seriach o 1,61%, 7,36%, 0,86% i 1,74%. Próby nie pozwalają przypisać przyczyny wahań samemu sposobowi podania wag.

Czas `run` nie obejmuje pakowania, dekwantyzacji ani tworzenia sesji. Raporty mierzą przygotowanie oddzielnie. Brakuje potwierdzenia czasu pierwszego tokenu, szybkości dalszej generacji i zajętości pamięci pełnego Qwen4 względem oryginalnego ONNX na tej samej karcie. **Optymalizacja pozostaje wyłączona.**

## Jak powtórzyć próbę

Wymagany jest [lokalny zapis ośmiu kroków](trasy-25.md). Do prób GPU potrzebne są oryginalna próbka dwóch kroków, przypięta biblioteka GGML i środowisko ONNX Runtime DirectML 1.24.4. Narzędzia pracują offline. Użyj nowych nazw raportów.

```powershell
$proba = "dist/qwen4/run"
$cache = "E:\AIM\cache\dev5-routes"
python -m unittest tests.test_shared25 tests.test_probe_shared25 tests.test_shared_gpu25
python tools/qwen4/probe_shared.py $proba --cache $cache --record routes-hello8.json --output all-groups.json
python tools/qwen4/probe_shared_gpu.py $proba --mode auto --layers 0 8 15 20 39 --output row-auto.json
python tools/qwen4/probe_shared_gpu.py $proba --mode xor --layers 0 8 15 20 39 --output row-xor.json
```

Próba GPU zwraca 1, gdy bity są różne, sesja jest niestabilna albo którakolwiek seria jest wolniejsza. Kod 2 oznacza awarię. Pomyślna próba pojedynczej funkcji nie włącza optymalizacji całego modelu.
