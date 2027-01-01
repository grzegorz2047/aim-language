# Od pliku ONNX do programu AIM 23.0

Masz działający klasyfikator i chcesz zmienić jedną warstwę. `aim convert` przepisuje kolejne operacje na kod `net`. Wagi zachowują typ, dokładność i współdzielenie. Jeśli operacja wymaga zachowania fragmentu ONNX, w programie zobaczysz deklarację `graph` i miejsce wywołania. Opcja `--strict` wymaga zapisania wszystkich operacji w kodzie.

## Pierwsza konwersja

Użyj polecenia `aim` z tej wersji projektu. W katalogu repozytorium wykonaj poniższe polecenia w PowerShell lub Bash. Możesz zamienić `aim` na `python aim.py`.

```sh
mkdir proba23
aim convert examples/models/color.onnx -o proba23/kolor.aim --strict
aim check proba23/kolor.aim
aim run proba23/kolor.aim --tensor '[[255,0,0]]' --json
aim build proba23/kolor.aim
aim inspect proba23/kolor.onnx
aim run proba23/kolor.safetensors --tensor '[[255,0,0]]' --json
```

Otwórz `proba23/kolor.aim`. Po deklaracjach wag zobaczysz trzy działania.

```aim-net
net kolor(input: [f32; 1, 3]) -> [f32; 1, 6] {
    let hidden = gemm(input, layers_0_weight, layers_0_bias, transB=1)
    let active = relu(hidden)
    let output = gemm(active, layers_1_weight, layers_1_bias, transB=1)
    return output
}
```

Pierwszy `gemm` mnoży wejście przez transponowaną macierz i dodaje przesunięcie. `relu` zeruje wartości ujemne. Drugi `gemm` wylicza sześć ocen. Zachowanie pojedynczego `gemm` ma znaczenie przy zaokrągleniach. Rozbicie go na mnożenie i dodawanie mogłoby zmienić ostatnie bity wyniku.

### Sprawdź własną poprawkę

Zmień `relu(hidden)` na `identity(hidden)` i porównaj program z pierwotnym plikiem.

```sh
aim verify proba23/kolor.aim --against examples/models/color.onnx --json
```

Polecenie zakończy się kodem 1. W `structure.first_mismatch` znajdziesz numer warstwy 1 i przyczynę `operator`. Numeracja warstw i przykładów zaczyna się od zera. W `verification.first_mismatch` odczytasz pierwszą wykrytą różnicę wartości, jej pozycję i numer wejścia. Po przywróceniu `relu` to samo polecenie powinno zwrócić kod 0.

## Co zabrać na drugi komputer

| Plik | Rola |
|---|---|
| `kolor.aim` | Kod źródłowy, deklaracje typów i skróty SHA-256 zależności |
| `kolor.weights.safetensors` | Tablice liczb odczytywane przy budowaniu, o ile model ma wagi |
| `*.conv1.onnx` i podobne | Wyłącznie wskazane instrukcje hybrydowe, jeśli są potrzebne |
| `kolor.report.json` | Raport z konwersji. Zachowaj go do porównań |
| `kolor.onnx` | Samodzielny graf po `aim build`, także dla innych wykonawców ONNX |
| `kolor.safetensors` | Samodzielny pakiet AIM z kodem i dokładnymi bajtami zależności |

Do dalszej edycji weź źródło i pliki wymienione w jego nagłówku. Do wykonania po zbudowaniu wystarczy jeden z dwóch ostatnich plików. Obie ścieżki w AIM używają ONNX Runtime na CPU. Plik wag z członem `.weights` służy wyłącznie do budowania. Oryginał zachowaj jako wzorzec do `verify`.

Bez `-o` powstaje `MODEL-net.aim` obok wzorca. Konwersja i budowanie sieci wymagają wolnych nazw plików wynikowych. Przy kolejnym eksperymencie wybierz nową nazwę źródła lub skopiuj źródło wraz z zależnościami do nowego katalogu. Zmiana bajtu wagi lub fragmentu bez aktualizacji skrótu powoduje odmowę. Sam skrót nie dowodzi zgodności z pierwotnym modelem.

## Jak czytać i pisać net

[Przykład energia.aim](../examples/net/energia.aim) nie wymaga pliku wag. Wywołanie `aim run examples/net/energia.aim --tensor '[[3,4,0]]' --json` daje `output` równe `[[25.0]]`.

- Nagłówek `opset 17 ir 8` określa wersję operacji i formatu ONNX. Zachowaj wartości z oryginału.
- Typ `[f32; 1, 64]` oznacza jeden wiersz 64 liczb. `[f32]` to skalar. Dostępne są `f16`, `f32`, `f64`, `bool` oraz `i8`, `i16`, `i32`, `i64` i ich odpowiedniki `u`. Wykonawca musi obsługiwać konkretne połączenie typu z operacją.
- Każde `let` nadaje nową nazwę wynikowi jednego działania. Kolejne kroki mogą wielokrotnie używać tej nazwy. `return` wskazuje wynik. `#` i `//` zaczynają komentarz.
- `f32(x)` jawnie zmienia typ bez skalowania. `@` mnoży macierze. `+`, `-`, `*` i `/` działają element po elemencie z regułami rozszerzania wymiarów ONNX. Dzielenie wymaga liczb zmiennoprzecinkowych.
- Funkcje takie jak `gemm`, `relu`, `reshape`, `transpose`, `flatten`, `softmax` i `argmax` zachowują semantykę danego opsetu. Atrybuty podaje się po argumentach, np. `transpose(x, perm=[1, 0])`. Pełna lista znajduje się w [OPS i GRAPH_OPS](../aim_lang/net/build.py).
- W `--tensor` podaj zagnieżdżoną tablicę JSON o dokładnie wymaganym kształcie lub `@plik.json`. Dla liczb całkowitych wartość musi mieścić się w zakresie typu.

## Sieć dla dowolnej długości

Model zapisany „dla dowolnej długości” ma w opisie wejścia nazwę zamiast liczby, np. `[1, seq_len]`. Program `net` ma stałe wymiary, więc podaj długość, dla której ma powstać. Opcję dodano po wydaniu 26.0.

```sh
aim convert model.onnx --dim seq_len=32 -o siec.aim
aim verify siec.aim --against model.onnx --dim seq_len=32
```

Nazwy wymiarów poznasz bez dodatkowych narzędzi. Uruchom `aim convert model.onnx`, a komunikat wymieni je i pokaże gotową opcję.

- Opcję można powtarzać: `--dim batch=1 --dim seq_len=32`. Jeśli dwa wymiary wejścia mają tę samą nazwę, dostaną tę samą liczbę.
- Wymiar bez nazwy wskaż przez wejście i numer liczony od zera: `--dim x:1=32`.
- Powstaje zwykły program dla jednej długości. Dla innej zrób osobny, pod inną nazwą. Plik `--names` i dane `--cases` też pasują do jednej długości.
- W `verify` podaj te same wymiary co w `convert`. Opcję mają tylko te dwa polecenia.

AIM odmawia, gdy wejście nie ma takiego wymiaru, gdy wymiar jest już stały lub podany dwa razy i gdy liczba jest mniejsza niż 1, niecałkowita albo za duża. Nazwa wymiaru to tylko obietnica autora pliku. Część modeli działa wyłącznie dla długości, dla której je zapisano. Wtedy zobaczysz, które działanie nie pasuje.

### Co znika z programu

Takie modele często same liczą rozmiary, na przykład żeby przestawić tabelę albo zbudować numery kolejnych pozycji. Dla znanej długości wynik tych działań jest stały, więc AIM liczy go raz i zapisuje jako wagę. Działania potrzebne tylko do odczytania rozmiaru znikają.

- Liczby całkowite i logiczne zależne od rozmiaru AIM liczy zawsze. Ułamki tylko tam, gdzie stoi działanie, którego język nie ma, np. `Range` lub `Sin` w tabeli położeń. Pozostałe, np. pierwiastek z długości, widać nadal w programie.
- Działań na samych wagach AIM nie upraszcza. Nie liczy też warunku `if` ani niczego wewnątrz jego gałęzi. `Shape` w gałęzi oznacza odmowę.
- Gdy rozmiar zależy od danych, a nie od długości, np. po `NonZero`, AIM odmawia. Odmawia też, gdy po drodze stoi działanie, którego nie liczy z góry, np. `ReduceMax`, i podaje jego nazwę.
- Limity `--max-weights` i `--max-steps` dotyczą oryginału razem z działaniami, które znikną, oraz gotowego programu.

### Co jest sprawdzane

Najpierw AIM sprawdza budowę, bez patrzenia na liczby. Każde działanie oryginału musi zostać bez zmian, stać się stałą zależną tylko od rozmiaru albo nie wpływać już na wynik. Potem porównuje wyniki na tych samych próbach.

Na końcu AIM prosi ONNX Runtime o zapisanie obu sieci po optymalizacji i sprawdza, czy to te same działania na tych samych liczbach. Jeśli nie, `convert` i `verify` odmawiają z kodem 2 i podają pierwszą różnicę. Wyniki mogłyby się wtedy różnić na danych, których nie ma w próbach, dlatego taka odmowa nie zależy od wyników prób. Najczęstsze powody:

- ONNX Runtime nie zamienia na stałą działania, które program ma już policzone. Tak jest zwykle z `Size`, z `<=` i `>=` na rozmiarach w plikach sprzed opsetu 16 i z niektórymi działaniami na `f16`, np. `Where`.
- ONNX Runtime przekształca wzór przed policzeniem. Na przykład `(1 / n) * t` zamienia na `t / n`, a to daje inne zaokrąglenie, a przy liczbach całkowitych inną wartość.
- Rozmiar staje się stałą dopiero po pierwszym kroku optymalizacji i dalsze działania łączą się w innej kolejności.

| Porównanie z programem AIM | Czego wymaga AIM |
|---|---|
| Oryginał z wpisaną długością, zwykłe uruchomienie | te same bity |
| Ten sam oryginał bez optymalizacji, także wyniki pośrednie i policzone stałe | te same bity |
| Nietknięty plik bez optymalizacji | te same bity |
| Nietknięty plik, zwykłe uruchomienie | musi się dać uruchomić, a różnicę AIM tylko podaje |

Ostatni wiersz wynika z działania ONNX Runtime. Gdy nie zna długości, inaczej łączy działania, a to potrafi zmienić ostatnie bity. Zwykle to około 0,0000001 wartości wyniku (1,2e-7), a przy wynikach bliskich zera względnie więcej. Raport podaje, w ilu próbach wystąpiła i jaka była największa. Nie jest to błąd konwersji.

Wszystko liczone jest na jednym wątku. Oryginał uruchomiony na kilku wątkach może różnić się ostatnimi bitami, np. w `Log` i `Sin`.

W `--json` wymiary są w polu `dimensions`, policzone stałe w `precomputed`, a porównanie z oryginałem w `original`. Różnica bez optymalizacji daje kod 1 (dla `f16` tak bywa np. z tabelą z `Sin`), a tylko po optymalizacji kod 2. W obu przypadkach `convert` niczego nie zapisuje.

## Warunek if

Sieć może liczyć jedną z dwóch części, zależnie od danych. Typowy powód to oszczędność czasu: gdy wczesny wynik jest wystarczająco pewny, reszta sieci nie jest potrzebna. Warunek dodano po wydaniu 26.0.

[Przykład glosnosc.aim](../examples/net/glosnosc.aim) ścisza zbyt głośny sygnał, a cichy przepuszcza bez zmian. Nie wymaga pliku wag. Skopiuj go do nowego katalogu i tam wykonaj poniższe polecenia.

```aim-net
# Zbyt głośny sygnał jest ściszany do 1, a cichy przechodzi bez zmian.
# Uruchom: aim run examples/net/glosnosc.aim --tensor "[[2,-4,1,0]]" --json
opset 17 ir 8
net glosnosc(probki: [f32; 1, 4]) -> [f32; 1, 4] {
    let prog = vector_f32(values=[1.0])
    let modul = abs(probki)
    let szczyt = reducemax(modul, axes=[1])
    let wynik = if szczyt > prog {
        probki / szczyt
    } else {
        probki
    }
    return wynik
}
```

`if` zwraca wartość, tak jak każde inne działanie. Ostatni wiersz w nawiasach klamrowych to wynik gałęzi, bez słowa `return`. ONNX Runtime wykonuje tylko wybraną gałąź.

```sh
aim run glosnosc.aim --tensor "[[2,-4,1,0]]"
aim run glosnosc.aim --tensor "[[0.5,-0.25,0,0]]"
```

```text
[[0.5, -1.0, 0.25, 0.0]]
[[0.5, -0.25, 0.0, 0.0]]
```

### Co wolno, a czego nie

- **Warunek** to jedno porównanie dwóch nazw: `>`, `>=`, `<`, `<=` albo `==`. Ma dać jedną wartość, więc zwykle najpierw stoi `reducemax`, `reducemean` lub `gather`. Próg zapisz wcześniej jako wagę albo stałą, tak jak `prog` w przykładzie.
- **Obie gałęzie są obowiązkowe** i dają ten sam typ i te same wymiary.
- **W gałęzi** można pisać kolejne `let`, wywoływać funkcje `fn` i fragmenty `graph`. Widać w niej wejście, wagi i wszystkie wcześniejsze wyniki. Jej własne nazwy nie wychodzą na zewnątrz i nie mogą się powtórzyć w innym miejscu programu.
- **Kilka warunków** może stać jeden za drugim.

AIM odmawia, gdy warunek stoi wewnątrz innego warunku albo w funkcji `fn`, gdy stała powstaje w gałęzi oraz gdy porównanie nie jest od razu warunkiem, np. `let b = a > prog`. Nie ma też pętli, `!=` ani warunków w `net multi`.

### Czy sprawdzono obie gałęzie

Próby wybierają gałąź tak samo jak zwykłe dane. Jeśli wszystkie trafią do jednej, druga nie została sprawdzona w działaniu. Dlatego `verify` podaje licznik. Zapisz dwa ciche sygnały i porównaj program z modelem.

```python
import numpy as np
np.save("ciche.npy", np.array([[[0.5, -0.25, 0, 0]], [[0.1, 0.2, 0.3, 0.4]]], dtype=np.float32))
```

```sh
aim build glosnosc.aim
```

```sh
aim verify glosnosc.aim --against glosnosc.onnx --cases ciche.npy
```

```text
Zgodna struktura i wagi. Zgodność bitowa warstw i wyniku na 2 próbach, w tym 2 własnych.
Warunek if 'wynik': próby w then: 0, w else: 2.
  Brak pełnego pokrycia: żadna próba nie wybrała gałęzi then. Porównano jej strukturę, wagi i wyniki liczone osobno.
```

`then` to część zaraz po warunku, `else` to ta druga. Zero przy `then` oznacza, że żaden z dwóch sygnałów nie był głośny. Taką gałąź AIM i tak porównuje: sprawdza jej działania i wagi, a potem liczy ją osobno w obu programach. Zmiana wagi nie przejdzie więc niezauważona. Cała sieć ani razu jednak przez nią nie przeszła. Polecenie kończy się kodem 0, a w JSON pole `verification.branches_complete` ma wartość `false`.

Dodaj `--require-branches`, gdy taki wynik ma zatrzymać pracę, na przykład w automatycznym teście przed publikacją modelu.

```sh
aim verify glosnosc.aim --against glosnosc.onnx --cases ciche.npy --require-branches
```

```text
Warunek if 'wynik': żadna próba nie wybrała gałęzi then, a --require-branches tego wymaga.
```

| Kod | Co oznacza z `--require-branches` |
|---:|---|
| 0 | Programy są zgodne i każda gałąź miała co najmniej jedną próbę. |
| 1 | Programy się różnią. Ten kod ma pierwszeństwo przed brakiem prób. |
| 2 | Programy są zgodne, ale którejś gałęzi nie wybrała żadna próba. Tym kodem kończy się też odmowa. |

Raport `--json` powstaje także przy kodzie 2. Aby uzupełnić pokrycie, dodaj własne wejście, które trafi do brakującej gałęzi. Czasem wystarczy `--with-probes`, bo dołącza próby automatyczne. W programie bez `if` opcja niczego nie zmienia.

Dwa inne zdania przy liczniku to informacje, a nie błędy:

- „Gałąź spoza ścieżki, policzona na siłę, dała błąd, NaN lub nieskończoność”. Przy samych zerach `probki / szczyt` to dzielenie zera przez zero. Zwykłe wykonanie nie liczy wtedy tej gałęzi.
- „Optymalizacja ONNX Runtime zmieniła wybór gałęzi”. Wartość leży tuż przy progu i drobna różnica zaokrągleń przenosi ją na drugą stronę. Takiej próby nie zalicza się żadnej gałęzi, także przy `--require-branches`. Dodaj próbę dalej od progu.

### NaN w warunku

NaN to wynik działania bez sensownej odpowiedzi, np. logarytmu z liczby ujemnej. Każde porównanie z NaN jest fałszywe, więc sieć po cichu wybiera `else`. Tak działa ONNX i tak zachowuje się `run`. `verify` przerywa wtedy pracę z kodem 2 i podaje nazwę wartości oraz numer próby. Jeśli NaN może wystąpić w prawdziwych danych, usuń jego przyczynę przed warunkiem.

### Nazwa zajęta przez ONNX Runtime

ONNX Runtime przed uruchomieniem sieci ją optymalizuje, czyli łączy niektóre działania w jedno. Wynikom w gałęziach `if` nadaje wtedy własne nazwy i nie sprawdza, czy są wolne. Gdy w sieci jest już tensor o takiej nazwie, gałąź może po cichu przeczytać nie ten tensor, co trzeba. Wynik bywa wtedy zły tylko dla niektórych danych, więc próby mogą tego nie pokazać.

Dlatego dla każdej sieci z `if`, także z jednym wyjściem, AIM sprawdza, czy ONNX Runtime tak samo optymalizuje wzorzec i program. Jeśli nie, `convert` i `verify` kończą się kodem 2 i komunikatem „ONNX Runtime inaczej optymalizuje wzorzec niż program”, a `convert` niczego nie zapisuje.

Zmień wtedy nazwę tego tensora: przy `verify` w programie AIM, a przy `convert` w pliku ONNX. W ONNX Runtime 1.32 jest to np. `InsertedPrecisionFreeCast_gemm_input_reshape_arg`, gdy gałąź ma `MatMul` i `Add` na `f16`. Nazwa z ukośnikiem na początku też przeszkadza, bo `convert` usuwa ukośnik.

Odmowa nie zależy od prób, więc może dotyczyć także programu, który na Twoich danych nigdy nie dałby innego wyniku. Zmiana nazwy wystarcza również wtedy. Przy `--dim` podobną kontrolę opisuje [Sieć dla dowolnej długości](#sieć-dla-dowolnej-długości).

Kontrola jest nowsza niż sam warunek `if`. Programy z `if` zapisane wcześniej sprawdź jeszcze raz przez `verify`. Dla małej sieci kontrola trwa około 0,01 s, a dla sieci z wagami 48 MiB około 0,4 s. Szczyt pamięci się nie zmienia. Na czas kontroli ONNX Runtime zapisuje zoptymalizowaną sieć z wagami w katalogu plików tymczasowych.

### Modele ONNX z działaniem If

`convert` przyjmuje dokładnie jedną postać: porównanie dwóch wartości (`Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual` lub `Equal`), a zaraz po nim `If`, który używa jego wyniku. Taką postać zapisuje AIM. Wagi i stałe muszą być poza gałęziami.

Modele z innych programów często wyglądają inaczej, na przykład mają `Not`, `And` lub `Cast` między porównaniem a `If`, warunek podany jako wejście, wagi wewnątrz gałęzi, kilka wyników `If` albo `If` wewnątrz `If`. AIM odmawia wtedy konwersji i podaje powód. Nie próbuje przerabiać takiego grafu.

## Kilka wyjść

Jedna sieć może dawać kilka wyników naraz, np. rozpoznać w zdaniu i zamiar, i przedmiot. Liczy wtedy wspólną część tylko raz. Zwykły `net` przyjmuje jedno wejście i od 1 do 256 wyjść. Dodano to po wydaniu 26.0.

[Przykład pomiar.aim](../examples/net/pomiar.aim) podaje największą i średnią głośność sygnału. Nie wymaga pliku wag. Skopiuj go do nowego katalogu i tam wykonaj poniższe polecenia.

```aim-net
# Dwa wyniki z jednego przebiegu: największa i średnia głośność sygnału.
# Uruchom: aim run examples/net/pomiar.aim --tensor "[[2,-4,1,0]]"
opset 17 ir 8
net pomiar(probki: [f32; 1, 4]) -> ([f32; 1, 1], [f32; 1, 1]) {
    let modul = abs(probki)
    let szczyt = reducemax(modul, axes=[1])
    let srednia = reducemean(modul, axes=[1])
    return (szczyt, srednia)
}
```

```sh
aim run pomiar.aim --tensor "[[2,-4,1,0]]"
```

```text
{"szczyt": [[4.0]], "srednia": [[1.75]]}
```

Typy wyjść stoją w nawiasach po `->`, a nazwy w nawiasach po `return`, w tej samej kolejności. Kolejność jest taka jak w pliku ONNX. Jedno wyjście zapisuj bez nawiasów, tak jak dotąd. Funkcja `fn` i gałąź `if` nadal dają jeden wynik.

Polecenia `convert`, `check`, `build`, `verify`, `inspect` i `run` działają tak samo jak dla jednego wyjścia. `inspect` i `run` podawaj program AIM albo plik z `aim build`, a nie oryginalny model ONNX. Możesz też użyć `--dim`, `--names`, `--flat` i `--cases`.

### Kiedy net, a kiedy net multi

| Sieć | Czego użyć |
|---|---|
| jedno wejście, kilka wyjść, działania znane AIM | zwykły `net` |
| kilka wejść, działania z kilkoma wynikami (np. `Split`), nieznane działania | [`net multi`](multi-net-25.md) z opcją `--multi` |

Zwykły `net` uruchamia sieć i porównuje jej wyniki z oryginałem. `net multi` sprawdza tylko, czy z kodu da się odtworzyć ten sam graf, a samej sieci nie uruchamia. Zacznij więc od zwykłego `net`.

### Jak AIM porównuje kilka wyjść

```sh
aim build pomiar.aim
```

```sh
aim verify pomiar.aim --against pomiar.onnx
```

```text
Zgodna struktura i wagi. Zgodność bitowa warstw i każdego z 2 wyjść na 16 próbach, w tym 0 własnych.
Nie sprawdzono na Twoich danych. Użyto tylko prób automatycznych.
```

- **Każde wyjście osobno, co do bitu.** Program jest zgodny dopiero wtedy, gdy zgadzają się wszystkie. Przy różnicy `verify` podaje numer i nazwę wyjścia. Numery zaczynają się od zera.
- **Wyjście, które się nie zmienia.** Jeśli wynik zależy od danych, ale we wszystkich próbach był taki sam, AIM kończy pracę kodem 2 i podaje jego nazwę. Nie wystarczy, że zmieniają się inne wyjścia. Dodaj w `--cases` dane, które go zmienią.
- **Wyjście, które nie zależy od wejścia**, np. zapisany w modelu numer wersji. AIM je przyjmuje, jeśli zgadzają się budowa, wagi i wartość, a co najmniej jedno inne wyjście zależy od danych. Takie wyjścia są wymienione w komunikacie i w raporcie.
- **Sieć z `if`.** AIM sprawdza też, czy ONNX Runtime tak samo optymalizuje wzorzec i program, tak jak [przy jednym wyjściu](#nazwa-zajęta-przez-onnx-runtime).

### Zamienione nazwy

Aplikacja często odczytuje wynik po nazwie. Gdy dwa wyjścia zamienią się nazwami, program liczy to samo, a aplikacja dostaje złe liczby. Zamień w kopii przykładu `szczyt` ze `srednia` we wszystkich miejscach i porównaj ją z `pomiar.onnx`. Zobaczysz po jednym takim zdaniu na każde z dwóch wyjść:

```text
Zamienione nazwy wyjść: program nazywa 'srednia' wynik, który we wzorcu nazywa się 'szczyt', a ta nazwa należy do wyjścia 'srednia'. Aplikacja czytająca wyniki po nazwie dostałaby złe liczby.
```

To błąd z kodem 1. Każde wyjście ma dwie dobre nazwy: z pliku ONNX i tę, którą nadaje `convert`, np. `present.0.key` i `present_0_key`. Zupełnie nowa nazwa to tylko ostrzeżenie, tak jak przy jednym wyjściu.

### Czego AIM nie przyjmie

Każde wyjście musi być wynikiem osobnego działania. AIM odmawia, gdy wyjściem jest wprost wejście sieci, wprost waga albo warunek `if`, gdy to samo wyjście podano dwa razy i gdy wyjść jest więcej niż 256. Przy [`--dim`](#sieć-dla-dowolnej-długości) odmawia też, gdy którekolwiek wyjście zależy tylko od rozmiaru wejścia.

### Raport JSON

Przy jednym wyjściu raport się nie zmienił. Przy kilku wyjściach zamiast dawnego pola jest lista, po jednym wpisie na wyjście. Dawnego pola wtedy nie ma, więc program, który czyta tylko jedno wyjście, od razu to zauważy.

| Jedno wyjście | Kilka wyjść |
|---|---|
| `output` | `outputs`, także w `inspect --json` i `run --json` |
| `verification.final`, `constant_reference`, `classes_checked`, `class_mismatches` | `verification.finals`, a w każdym wpisie także trzy pozostałe pola |
| `original.final`, `original.untouched.plain` i `optimized` (przy `--dim`) | `original.finals`, a w `untouched` listy |
| `renamed_ports` i `missing_metadata.fields` z rodzajem portu | wpisy z rodzajem portu (`port`), numerem (`position`) i nazwą |
| – | `swapped_ports`: zamienione nazwy |
| – | `independent_outputs`: wyjścia, które nie zależą od wejścia |

## Co zostaje w hybrydzie

Dla sieci cyfr z pięcioma operacjami wynik może wyglądać tak. To fragment programu po deklaracjach wag i `graph`.

```aim-net
net cyfry_splot(x: [f32; 1, 64]) -> [f32; 1, 10] {
    let o = reshape(x, ks)
    let c = conv1(o, f, fb)
    let r = relu(c)
    let p = flatten(r)
    let y = gemm(p, W, b, transB=1)
    return y
}
```

Numer w nazwie `conv1` liczy fragmenty tego samego rodzaju. Pozycję wśród wszystkich działań podaje `fragments[].step` w raporcie. `graph conv1(...)` podaje typy argumentów i wyniku, plik oraz skrót SHA-256. Fragment zawiera pojedynczą operację `Conv`. Filtr `f` i przesunięcie `fb` pozostają w jednym pliku wag z resztą sieci. Przy kompilacji operacja trafia do grafu wynikowego. Nie ma progu pewności ani warunkowego wywołania oryginału.

W 23.0 przez `graph` można zachować `Conv`, `MaxPool`, `AveragePool`, `GlobalMaxPool`, `GlobalAveragePool` i `BatchNormalization` w trybie wnioskowania. Jeżeli cały graf wymaga zachowania, konwersja kończy się odmową. Dodanie samego `Identity` albo stałej nie wystarczy do przyjęcia takiego grafu.

## Jak ocenić wynik

Użyj własnych wejść, także blisko granicy decyzji. Plik NumPy `.npy` musi mieć typ wejścia modelu i dodatkowy wymiar N na początku. Dla kolorów można przygotować go w Pythonie.

```python
import numpy as np
np.save("kolory.npy", np.array([[[255, 0, 0]], [[0, 0, 255]]], dtype=np.float32))
```

```sh
aim verify proba23/kolor.aim --against examples/models/color.onnx --cases kolory.npy --json
```

Takie same opcje `--cases` i `--json` przyjmuje `convert`. Bez danych AIM generuje 16 powtarzalnych prób. Jeśli podasz `--cases`, sprawdzi wyłącznie Twój zestaw. Dla logarytmu wybierz np. różne dodatnie liczby, aby pozostać w dziedzinie funkcji. Opcja `--with-probes` dołącza 16 prób automatycznych po danych użytkownika. Uwzględnij co najmniej dwa przykłady, na których wzorzec daje różne wyniki.

### Jak ustalić, co dokładnie sprawdzono

W raportach `verify --json` i `convert --json` pole `files` zawiera nazwę, rozmiar w bajtach i SHA-256 każdego pliku badanego programu. Dla źródła AIM obejmuje kod, wagi i wszystkie fragmenty `graph`. Dla samodzielnego SafeTensors wystarczy jeden plik. Przy modelu ONNX z zewnętrznymi wagami są też skróty całych plików wag, nawet gdy graf używa tylko części ich zawartości. Jeden plik wskazany wielokrotnie pod tą samą nazwą występuje raz.

Skróty powstają z tych samych bajtów, których użyto do obliczeń. Pole `reference.files` opisuje wzorzec, a `cases_sha256` identyfikuje dane użytkownika. Przy porównywaniu dwóch raportów zwróć uwagę na te pola. Sama ścieżka `program` może wskazywać plik edytowany po pomiarze. Nawet dodanie komentarza do programu zmienia jego skrót, choć obliczenia mogą pozostać takie same.

### Co sprawdzić przed podmianą modelu w aplikacji

`convert` zachowuje nazwy wejścia i wyjścia, jeśli da się je zapisać w AIM. Nazwa zawierająca na przykład kropkę, jak `input.1`, oraz słowo zastrzeżone, jak `net`, dostaje zamiennik. `convert` i `verify` wypisują wtedy starą i nową nazwę, a w raporcie JSON podają je w polu `renamed_ports`. Użyj nowej nazwy w kodzie, który uruchamia model. Przy kilku wyjściach AIM pilnuje też, czy ich nazwy [nie są zamienione](#zamienione-nazwy).

Program `net` nie przechowuje metadanych modelu, takich jak nazwy klas w `metadata_props`, opis czy wersja. Brakujące lub inne pozycje modelu, grafu, wejścia i wyjścia są wypisane i zapisane w `missing_metadata`. Kontrola nie obejmuje nazwy producenta ani nazw i opisów poszczególnych węzłów. Obie informacje są ostrzeżeniami i nie zmieniają wyniku porównania.

Jeśli aplikacja potrzebuje metadanych, zachowaj oryginalny model. Oryginalne nazwy i metadane odtwarza też [`convert --multi`](multi-net-25.md), o ile przyjmie dany model. Odrzuca na przykład modele z opisami wejść, wyjść lub węzłów.

### Jak interpretować porównanie

1. **Czy obliczenia są zapisane tak samo?** `structure` sprawdza wersje, typy i kształty wejścia i wyjścia, kolejność i argumenty operacji, atrybuty, połączenia, współdzielenie i bajty używanych wag. Różnice nazw nie wpływają na wynik tej kontroli. Równoważne przekształcenie algebraiczne może nie spełnić tego ścisłego warunku.
2. **Czy wyniki są identyczne?** `verification.layers` porównuje każdą warstwę bez optymalizacji, `verification.final` cały model w osobnych sesjach z optymalizacjami ([przy kilku wyjściach](#raport-json) `verification.finals`). Jeśli po edycji warstw nie da się zestawić parami, `layers_compared` ma wartość `false`. Nadal można sprawdzić wynik końcowy. `exact` wymaga identycznych bajtów. Tolerancja `atol=1e-6`, `rtol=1e-5` i różnice pierwszego maksimum dla wyjść wektorowych są raportowane osobno. Stały wynik wzorca, NaN, nieskończoność albo wyjście poza dziedzinę na którejkolwiek próbie uniemożliwiają zaliczenie.
3. **Ile grafu udało się przepisać?** W raporcie konwersji `native_ops` liczy operacje zapisane w `net`, a `total_ops` obejmuje też operacje w `graph`. Oba liczniki pomijają `Constant` i `Identity`. Te kroki liczone są osobno w `auxiliary_ops` i nadal sprawdzane w oryginalnej kolejności. Pole `fragments` wymienia zachowane fragmenty.

Jeśli wyjście ma dokładnie jeden wymiar większy od 1, `classes_checked` ma wartość `true`, a `class_mismatches` podaje liczbę różnych decyzji. Zero oznacza zgodność porównanych klas. W pozostałych przypadkach `classes_checked` ma wartość `false`, a `class_mismatches` wynosi `null`.

Pole `native_weights_bytes` liczy wagi używane przez obliczenia AIM. Filtr trafiający wyłącznie do `Conv` pozostaje przypisany do fragmentu, nawet po zmianie kształtu przez `Reshape`. Parametr kształtu zużywa samo `Reshape` w AIM. Wagi używane po obu stronach są wliczone do `native_weights_bytes` raz, a ich łączny rozmiar podaje `shared_weights_bytes`. Porównaj `program_bytes` z `reference.bytes`, aby ocenić rozmiar programu z zależnościami. Dla małych modeli nagłówki mogą zwiększyć rozmiar.

Kod 0 oznacza zaliczenie obu kontroli. Kod 1 sygnalizuje różnicę. Kod 2 oznacza odmowę, wynik nierozstrzygający, [brak prób w gałęzi](#czy-sprawdzono-obie-gałęzie) przy `--require-branches` lub nieprawidłowe wywołanie `convert` albo `verify --against`. Przy odmowie konwersja nie zapisuje produktów. Porównanie próbek dotyczy wskazanego wykonawcy i zbadanych danych. Nie jest formalnym dowodem równoważności na każdym sprzęcie.

## Zakres wersji 23.0

Program `net` jest samodzielny. Obsługuje jedno wejście i [od 1 do 256 wyjść](#kilka-wyjść) o stałych wymiarach, po jednym wyniku na krok, standardową domenę ONNX od opsetu 13 i IR 7, domyślnie do 2048 działań i 64 MiB grafu z wagami ([jak zwiększyć limity](#większe-sieci)). Zewnętrzne gęste wagi muszą mieścić się w katalogu modelu. Pliki zależności kodu AIM muszą leżeć obok źródła. Używaj zaufanych modeli.

Konwerter odrzuca m.in. nieznane operatory, pętle, inne postacie `If` niż [opisana wyżej](#modele-onnx-z-działaniem-if), własne funkcje, operacje losowe, wagi rzadkie i nieustalone wymiary, których nie podano w [`--dim`](#sieć-dla-dowolnej-długości). Nie rozwija po cichu sieci kwantyzowanych do f32. Zapis odsłania wyuczone obliczenia i ich parametry. Interpretacja, za co odpowiada konkretny neuron, wymaga dodatkowego eksperymentu.

### Większe sieci

Domyślne limity chronią przed plikiem, który zająłby całą pamięć. Jeśli znasz program i masz dość RAM, podaj większe:

```sh
aim build siec.aim --max-weights 512MiB --max-steps 8192
```

| Opcja | Czego dotyczy | Domyślnie | Najwięcej |
|---|---|---:|---:|
| `--max-weights` | Wagi razem z grafem. Pojedynczy tensor może mieć tyle liczb, ile f32 mieści się w tym limicie. | `64MiB` | `2047MiB` |
| `--max-steps` | Działania po rozwinięciu funkcji `fn`. Wag może być najwyżej dwa razy tyle. | `2048` | `65536` |

- Obie opcje mają `check`, `build`, `convert`, `verify`, `inspect` i `run`. Podaj je w każdym poleceniu, które czyta większy program, także gotowy `.onnx` lub `.safetensors`. Po przekroczeniu limitu AIM wypisuje potrzebny rozmiar, jeśli go zna, i nazwę opcji.
- Limitu nie da się ustawić w pliku `.aim`. Cudzy program nie może więc sam go podnieść.
- Pozostałe kontrole działają bez zmian: sumy SHA-256, typy, wymiary i odrzucanie NaN.
- Tryb `multi` ma [własne limity](multi-net-25.md) i nie przyjmuje tych opcji.
- Górna granica wynika z formatu ONNX. Pojedynczy plik nie może mieć 2 GiB.

**Każde polecenie potrzebuje więcej RAM niż same wagi.** Szczyt w naszych próbach:

| System | Wagi | `check` | `run` z ONNX | `build` | `verify` | `convert` |
|---|---:|---:|---:|---:|---:|---:|
| Windows | 56 MiB | 255 MiB | 254 MiB | 312 MiB | – | – |
| Windows | 64 MiB | – | – | – | 414 MiB | 472 MiB |
| Windows | 128 MiB | 472 MiB | 470 MiB | 600 MiB | – | – |
| Windows | 256 MiB | 856 MiB | 855 MiB | 1112 MiB | – | – |
| Linux | 128 MiB | 478 MiB | 471 MiB | 615 MiB | 760 MiB | 942 MiB |
| Linux | 256 MiB | 862 MiB | 855 MiB | 1140 MiB | 1432 MiB | 1663 MiB |
| Linux | 513 MiB | 1639 MiB | 1628 MiB | 2349 MiB | 2685 MiB | 3137 MiB |

- To sztuczne wagi f32 i Python 3.14. Na Windows są to pojedyncze pomiary, a na Linuksie środkowy wynik z trzech. Kreska oznacza brak pomiaru.
- Na każdy dodany 1 MiB wag szczyt rósł o około 3 MiB dla `check` i `run` oraz 4–5 dla `build`. Dla `verify` było to na Linuksie około 5, a dla `convert` 6.
- Gdy `verify` znajdzie różnicę, potrzebuje znacznie więcej: 799 MiB przy 64 MiB wag na Windows i 6182 MiB przy 513 MiB na Linuksie.
- Duże wagi `i64` też kosztują więcej. Przy 128 MiB na Linuksie `check` potrzebował 853 MiB, a `build` 1109 MiB.
- Większych wag nie mierzyliśmy.
- Dla sieci z `if` polecenie `verify` liczy gałęzie jedna po drugiej, więc naraz trzyma kopię wag najwyżej jednej z nich. Odmawia, gdy jedna gałąź sięga po więcej niż 1 GiB wag albo gdy łączny koszt wszystkich gałęzi przekracza 64 GiB. Do kosztu wchodzi każda kopia wag i 1 MiB za samo utworzenie sesji. Chroni to przed małym plikiem, który liczyłby się godzinami. Gdy jedna próba daje setki megabajtów wyników pośrednich, sesje powstają od nowa co kilka prób i porównanie trwa kilka razy dłużej.

Limity rozmiaru nie ograniczają czasu wykonania. Nawet mały graf z dużym oknem splotu lub łączenia wartości (`Conv`, `MaxPool`, `AveragePool`) może liczyć jedną próbkę bardzo długo. Przed weryfikacją dużego zbioru sprawdź czas na kilku reprezentatywnych wejściach. Dla automatycznych zadań ustaw limit czasu i pamięci procesu w środowisku uruchomieniowym.
