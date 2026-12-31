# Funkcje w programach net

[English](en/funkcje-net-25.md) · **Polski**

Od AIM 25.0 konwerter sam znajduje powtarzające się obliczenia i podpowiada nazwy funkcji na podstawie ich struktury. Możesz przeczytać jedną funkcję, zobaczyć, z jakimi wagami jest wywoływana, i sprawdzić, co zmieni edycja jednego działania.

## Od grafu do funkcji

W katalogu źródłowym AIM utwórz nowy katalog na wyniki. Polecenia nie nadpisują plików.

```sh
mkdir proba25
python aim.py convert examples/lab2/fields.batch4.onnx --strict -o proba25/pola.aim
python aim.py check proba25/pola.aim
python aim.py build proba25/pola.aim
python aim.py verify proba25/pola.safetensors --against examples/lab2/fields.batch4.onnx
python aim.py convert examples/lab2/fields.batch4.onnx --flat -o proba25/osobno.aim
```

W `pola.aim` cztery środkowe warstwy korzystają z tej samej funkcji. Każda przekazuje własną macierz i przesunięcie.

```aim-net
fn gemm_relu(x: [f32; 4, 128], p1: [f32; 128, 128], p2: [f32; 128]) -> [f32; 4, 128] {
    let v1 = gemm(x, p1, p2, transB=1)
    let wynik = relu(v1)
    return wynik
}
```

Zmień `relu(v1)` w funkcji na `identity(v1)` i wykonaj poniższą komendę. Sprawdza edytowany plik źródłowy. Wcześniej zbudowany pakiet nie zmienia się po edycji.

```sh
python aim.py verify proba25/pola.aim --against examples/lab2/fields.batch4.onnx --json
```

Kontrola struktury wykrywa zmianę warstw 3, 5, 7 i 9, licząc od zera. Pierwszą różnicę w wynikach prób znajdziesz w `verification.first_mismatch`. Własne dane możesz dodać przez [opcje weryfikacji](onnx-net-23.md) `--cases dane.npy --with-probes`.

## Składnia i wykonanie

- Umieść definicje `fn` po deklaracjach wag i fragmentów `graph`, przed `net`. Podaj co najmniej jeden parametr, typy tensorów oraz typ wyniku. Każde wywołanie musi zgadzać się z nimi także wymiarami.
- W ciele funkcji dostępne są parametry i lokalne wyniki wcześniejszych `let`. Wagi przekazuj jawnie. Funkcja musi użyć wszystkich parametrów i zwrócić wynik ostatniego działania. Wywołanie ma postać `let y = nazwa(x, w)`.
- Funkcję można wywołać z `net` albo z innej funkcji zapisanej niżej ([przykład](#funkcja-w-funkcji)). Fragmentów `graph` używa tylko `net`. Kompilator rozwija wywołania w miejscu użycia. Obowiązuje limit 2048 działań po rozwinięciu i 64 poziomów funkcji. Same definicje funkcji też mogą mieć razem najwyżej 2048 kroków, licząc działania i wywołania. Limit 2048 zwiększysz opcją [`--max-steps`](onnx-net-23.md#większe-sieci).
- Każdy automatycznie wydzielony fragment ma od 2 do 16 kolejnych operacji, najwyżej 12 argumentów zewnętrznych i jeden wynik widoczny poza nim. Operacje z ponad 32 argumentami i fragmenty `graph` pozostają poza funkcjami. Krótsze części dłuższych powtórzeń też mogą zostać wydzielone.
- Konwerter porównuje operatory, atrybuty, kolejność i współdzielenie argumentów, typy oraz wymiary. Nazwy i wartości wag mogą się różnić. Kandydaci muszą wystąpić co najmniej dwa razy bez nakładania. Pierwszeństwo mają grupy obejmujące najwięcej działań, przy remisie częściej powtarzane. Wybór jest zachłanny. Powtórzenia z przeplecionymi operacjami innych gałęzi mogą pozostać niewykryte.
- Nazwa powstaje z pierwszych operatorów. Taka zgodność pokazuje wspólny sposób obliczeń. Ustalenie roli wyuczonych parametrów wymaga osobnego eksperymentu. Nadal obowiązują [ograniczenia konwertera ONNX](onnx-net-23.md), m.in. jedno wejście, jedno wyjście, stałe kształty i domyślnie 64 MiB. Opcja `--strict` wyklucza `graph`, a `--flat` wyłącza wydzielanie funkcji i kodowanie macierzy.

## Funkcja w funkcji

Powtarzający się krok możesz wydzielić do małej funkcji i użyć go w większej.

```aim-net
fn modul(a: [f32; 2]) -> [f32; 2] {
    let n = neg(a)
    let m = abs(n)
    return m
}
fn odleglosc(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let r = a - b
    let y = modul(r)
    return y
}
```

- Funkcja woła tylko funkcje zapisane **wyżej** w tym samym pliku. Dlatego nie może wywołać samej siebie, także przez inną funkcję, a liczba działań jest znana przed uruchomieniem.
- Funkcje w głównym programie mogą też wołać funkcje z importu, np. `glowica.przenies(x, wzor, v, o)`.
- Podział na funkcje nie zmienia obliczeń. Powstają te same działania w tej samej kolejności, jakby cały kod zapisano w `net`.
- Typy i wymiary są sprawdzane na granicy każdego wywołania, także wewnętrznego. Błąd zwykle podaje nazwę funkcji i parametru. Jeśli przez złe wymiary nie da się wykonać samego działania, zobaczysz komunikat ONNX.
- Każda funkcja w głównym programie musi być potrzebna do wyniku `net`, bezpośrednio lub przez inną funkcję.

## Funkcje z innych plików

Większą sieć możesz podzielić na kilka plików `.aim`. Główny program importuje moduły zaraz po wierszu `opset`, a funkcje wywołuje po aliasie i kropce.

```aim-net
opset 17 ir 8

import "glowica.aim" as glowica
import "powtorzenia.aim" as powtorzenia
```

Cały przykład jest w `examples/net/uwaga`. Jedna głowica uwagi, `glowica.glowa`, wybiera słowa na podstawie wag i składa się z dwóch mniejszych funkcji. Wagi w przykładzie są losowe, więc ten wybór nic nie znaczy. Druga używa czytelnej funkcji `powtorzenia.ostatnie_takie_samo`, która wskazuje ostatnie wcześniejsze wystąpienie tego samego słowa.

```sh
python aim.py check examples/net/uwaga/uwaga.aim
```

- Moduł zawiera same definicje `fn`. Wersję `opset`, wagi i `net` ma tylko główny program ([jak zapisać wagi i działania](onnx-net-23.md)), dlatego `check` uruchamiaj na nim. Uruchomiony na samym module czyta go jak zwykły program AIM i zgłasza błąd typu.
- Moduły muszą leżeć w katalogu programu lub jego podkatalogach. Ścieżkę zapisuj dokładnie tak jak na dysku, także wielkość liter, ze znakiem `/` i bez `..`. Limit to 64 moduły i łącznie 1 MiB kodu.
- Każdy import musi być użyty. Moduł może mieć też funkcje, których dany program nie wywołuje. AIM sprawdza ich składnię, a typy i działania dopiero przy użyciu.
- Moduł nie może importować innych modułów. Jego funkcje wołają tylko funkcje zapisane wyżej w tym samym pliku. Nazwa funkcji wołanej w module musi się różnić od nazw działań, takich jak `relu`.
- `aim build` dołącza użyte funkcje do pakietu `.safetensors` pod nazwami takimi jak `glowica__przenies`. Pakiet działa bez plików modułów. Raport `verify --json` podaje w polu `files` skrót SHA-256 każdego z nich.
- Gdy w module jest błąd składni lub nieznana nazwa wartości, komunikat podaje miejsce importu, a potem plik modułu i wiersz, na przykład `4:8  Moduł 'glowica.aim', 5:23`. Nieznane działanie jest opisane nazwą funkcji, na przykład `glowica__przenies`. Błędy atrybutów i kształtów podaje ONNX, bez wiersza.

[Duże sieci `net multi`](multi-net-25.md) mają własne funkcje. Używają nazw operatorów ONNX, więc oba rodzaje sieci potrzebują osobnych modułów.

## Własne nazwy funkcji

AIM nazywa znalezione funkcje według pierwszych działań, na przykład `gemm_relu`. Taka nazwa mówi, co funkcja liczy, ale nie po co. Własne nazwy i opisy podasz w pliku JSON. Przykład korzysta z katalogu `proba25` z początku tej strony.

1. Dodaj przy konwersji `--names-template`. Powstanie plik do uzupełnienia.

   ```sh
   python aim.py convert examples/lab2/fields.batch4.onnx -o proba25/przed.aim --names-template proba25/nazwy.json
   ```

2. Zmień `name` i dopisz `description`. Funkcję o danej nazwie znajdziesz w `przed.aim`. Pola `signature` nie zmieniaj, bo wskazuje właściwą funkcję.

   ```json
   {
     "version": 1,
     "functions": [
       {
         "signature": "ff7908c389974af0f0a63e8dba4cf57988648ca3e19e9599aeb94f06526fd631",
         "name": "warstwa_ukryta",
         "description": "Mnoży wejście przez wagi, dodaje przesunięcie i zeruje wartości ujemne."
       }
     ]
   }
   ```

3. Przekształć model jeszcze raz, do nowego pliku.

   ```sh
   python aim.py convert examples/lab2/fields.batch4.onnx -o proba25/po.aim --names proba25/nazwy.json
   ```

W `po.aim` funkcja nazywa się `warstwa_ukryta`, a nad nią jest komentarz `# Opis (AIM go nie sprawdza): …`. Obliczenia, wagi i wyniki się nie zmieniają. Konwersja jak zwykle porównuje je z oryginałem. Pakiet `.safetensors` z `aim build` zawiera też kod programu, więc po zmianie nazw będzie innym plikiem.

Plik możesz uzupełnić ręcznie albo poprosić o to model językowy. Daj mu wtedy `przed.aim` i `nazwy.json`. AIM sprawdza poprawność nazwy, ale nie to, czy nazwa i opis są prawdziwe. Przeczytaj je przed użyciem.

- Ten sam plik pasuje do innych modeli, jeśli mają taką samą funkcję, o tych samych wymiarach i w tej samej wersji `opset`. Wpisy, których model nie używa, AIM pomija i podaje w raporcie w polu `discovery.names.unused`. Jeśli nie pasuje żaden wpis, konwersja się nie wykona.
- Nazwa może mieć do 80 znaków: litery bez polskich znaków, cyfry i `_`, bez cyfry na początku. Musi się różnić od słów języka AIM, takich jak `net`, oraz od nazw działań, wag i wartości w programie. Opis to jeden wiersz, do 2000 znaków.
- Nazwa z pliku ma pierwszeństwo. Jeśli AIM nadał taką samą innej funkcji, ta druga dostaje kolejny numer, na przykład `gemm_relu_3`.
- Przy funkcji nazwanej z pliku raport podaje też nazwę nadaną przez AIM, w polu `generated_name`.
- Obu opcji można użyć razem. Nowy plik zachowa wtedy wszystkie dotychczasowe wpisy i dopisze funkcje, których w nich nie było.
- Opcje nie działają z `--flat` i `--multi`, bo te tryby nie wydzielają funkcji.

## Jak czytać raport

`pola.report.json` zawiera sekcję `discovery`. Każda funkcja ma listę operatorów, liczbę wywołań i początkowe numery kroków `start_steps` liczone od 1 w pierwotnym grafie. `signature` identyfikuje układ obliczeń i opset niezależnie od nazw oraz liczb zapisanych w wagach. Tę samą sygnaturę można znaleźć w `examples/roadmap/fields-4.onnx`. Dwie funkcje o tej samej sygnaturze mogą dawać różne wyniki z różnymi wagami.

`expanded_steps` liczy wszystkie działania po rozwinięciu, `net_steps` liczy instrukcje w głównym programie, a `body_steps` sumuje długości definicji. `source_bytes` oraz `flat_bytes` porównują kod UTF-8 przy tej samej nazwie programu. Deklaracje funkcji i sposobu odtwarzania wag mogą wydłużyć źródło. [Sekcja weight_encoding](macierz-net-25.md) porównuje też całe zestawy plików. Po odtworzeniu wartości wag i liczba wykonywanych działań pozostają bez zmian.

## Ile pamięci wymagają dane

Sekcja `memory` opisuje statycznie tensory w kolejności pierwotnego grafu. `peak_step_scope` ma wartość `expanded`. Krok 0 oznacza wejście, krok 1 pierwszą operację. Dla każdej operacji liczymy osobny tensor wyniku przed zwolnieniem ostatnich użytych argumentów.

| Pole | Znaczenie |
|---|---|
| `weights_bytes` | Bajty danych wag razem ze stałymi ONNX, bez nagłówków plików |
| `duplicate_weights_bytes` | Nadmiarowe kopie o identycznym typie, kształcie i wszystkich bitach. Każdą grupę pokazuje `duplicate_groups` |
| `unique_weights_bytes` | Suma po policzeniu jednej wagi na każdą taką grupę. Konwerter zachowuje oryginalne kopie |
| `activation_bytes` | Suma rozmiarów wejścia i kolejnych wyników, z wyłączeniem stałych zaliczonych do wag |
| `peak_live_activation_bytes`, `peak_step` | Pierwszy szczyt przy zwalnianiu po ostatnim użyciu, także dla wejścia |
| `peak_with_input_bytes`, `peak_with_input_step` | Wariant, w którym wywołujący zachowuje wejście do końca |

Wykonawca może współdzielić bufory, zmienić kolejność, złączyć operacje lub przygotować dodatkowe kopie wag. W bilansie brakuje też buforów roboczych, szczytu podczas wczytywania i stanu modelu między wywołaniami. Rzeczywiste użycie RAM trzeba zmierzyć osobno, w tym podczas inicjalizacji. Wydzielenie `fn` samo w sobie nie oszczędza RAM.
