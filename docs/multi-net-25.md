# Grafy ze stanem i wieloma wynikami

[English](en/multi-net-25.md) · **Polski**

W modelu generującym tekst jeden krok może zwracać jednocześnie wynik i pamięć potrzebną w kolejnym kroku. W trybie `net multi` AIM zapisuje każde z tych połączeń w kodzie. Można obejrzeć i edytować graf, nawet jeżeli lokalny silnik nie potrafi uruchomić wszystkich operatorów.

## Pierwsza próba

W katalogu repozytorium utwórz mały graf i trzy zestawy wejść. Użyj wolnego katalogu docelowego. Konwersja i budowa odmawiają nadpisania plików.

```powershell
python -c "from tests.test_bench_gpu25 import write_fixture; write_fixture('dist/multi')"
python aim.py convert dist/multi/original.onnx --multi -o dist/multi/wynik.aim
python aim.py inspect dist/multi/wynik.aim --json
python aim.py check dist/multi/wynik.aim
python aim.py build dist/multi/wynik.aim
```

W pliku `wynik.aim` po nagłówku i deklaracji danych znajdziesz taki program. W przykładzie skrócono łamanie wierszy.

```aim-net
net state(x: [f32; "N", 4], past: [f32; 1, 4]) -> ([f32; "N", 4], [f32; 1, 4]) {
    let scores = Add(x, past)
    let present = ReduceMean(scores, axes=[0], keepdims=1)
    return (scores, present)
}
```

Pierwszy krok ma trzy wiersze. Dodajemy do każdego poprzedni stan i zapamiętujemy średnią kolumn. Dwa następne kroki dostają po jednym nowym wierszu. Po trzecim kroku `present` ma wartość `[11, 5, 8, 15]`. Każde nowe powtórzenie zaczyna od kopii stanu początkowego.

## Jak czytać i zmieniać kod

- Nagłówek `opset 17 ir 9 multi` włącza ten wariant składni. Opcjonalne `domain "com.microsoft" 1` podaje wersję dodatkowej domeny.
- Typ `[bf16; "batch", ?, 128]` oznacza BF16 z nazwanym wymiarem partii, wymiarem nieznanym i wymiarem 128. `[f32]` to skalar, `[f32; *]` oznacza nieznaną liczbę wymiarów.
- Zapis `let (y, present) = com.microsoft.CausalConvWithState(x, w, ?, past)` pozostawia puste trzecie miejsce na opcjonalny argument. Tak samo zachowujemy pominięte wyniki. Nazwy takie jak `"past.0.conv"` są identyfikatorami. Po `@` można podać oryginalną nazwę węzła.
- Literał `Constant(value=i64 [-1])` zawiera wektor długości jeden. `Constant(value=i64 -1)` zawiera skalar. Ciąg po słowie `tensor` zachowuje bajty pojedynczego TensorProto w zapisie szesnastkowym.
- Atrybut `f32bits "ff800000"` zachowuje dokładny zapis minus nieskończoności. Ta sama składnia służy do przenoszenia bitów NaN. Zwykłe liczby spoza zakresu FP32 są odrzucane.
- Nazwy operatorów i atrybutów odpowiadają ONNX. Zachowujemy kolejność argumentów i wyników. Każda nazwa wyniku może zostać zdefiniowana tylko raz.
- Zwykłe `aim convert` nadal wydziela funkcje i uruchamia dotychczasowe próby. Opcja `--multi` jest oddzielnym trybem analizy struktury. Nie łączy się z `--flat`, `--strict`, `--cases`, `--with-probes`, `--names` ani `--names-template`. Opcja `--blocks` działa tylko z `--multi`.

## Własne funkcje i moduły

Powtarzający się fragment dużego grafu możesz nazwać i zapisać raz. Definicje `fn` umieść po wagach, przed `net`. Funkcja może zwracać kilka wyników.

```aim-net
fn dodaj_stan(x: [f32; "n", 4], stan: [f32; 1, 4]) -> ([f32; "n", 4], [f32; 1, 4]) {
    let suma = Add(x, stan)
    let nowy = ReduceMean(suma, axes=[0], keepdims=1)
    return (suma, nowy)
}
```

W `net` wywołaj ją przez `let (scores, present) = dodaj_stan(x, past)`. Możesz też przenieść ją do pliku `stan.aim`. Wtedy przed `weights` dodaj `import "stan.aim" as stan`, a w `net` wywołaj `stan.dodaj_stan(x, past)`. [Zasady dotyczące katalogu, limitów i importów](funkcje-net-25.md) są takie same jak w zwykłym `net`.

- Nazwa funkcji i alias zaczynają się małą literą lub `_`. Dzięki temu nie zasłonią operatora ONNX. Zajęte są też nazwy `com`, `onnx` i `aim`.
- Funkcja widzi tylko swoje parametry i musi użyć każdego z nich. Może wołać funkcje zapisane wyżej w tym samym pliku, a w głównym programie także funkcje z importu. Jej działania nie mają etykiet `@`.
- Wywołanie podaje wszystkie argumenty i nazwy wszystkich wyników, bez `?`.
- `build` wstawia treść funkcji w miejsce wywołań. Zwracane wyniki mają w ONNX nazwy z wywołania. Wartość, której funkcja nie zwraca, na przykład `roznica`, dostaje w wywołaniu z pierwszym wynikiem `y` nazwę `y.roznica`, więc łatwo ją znaleźć w podglądzie grafu. Limity 65 536 działań i 64 MiB dotyczą kodu po rozwinięciu. Wywołań funkcji też może być najwyżej 65 536, licząc wewnętrzne, a poziomów 64.
- `check` porównuje typy i wymiary na granicy każdej funkcji z tym, co potrafi ustalić ONNX. Ta sama nazwa wymiaru w jednym wywołaniu musi oznaczać tę samą liczbę. Wymiarów, których ONNX nie zna, nie sprawdzamy.
- Jeśli wywoływana funkcja używa operatora `com.microsoft`, główny program musi mieć wiersz `domain "com.microsoft" 1`. Stoi on zaraz po nagłówku, przed deklaracjami `import`.
- Pole `functions` w raporcie `inspect --json` podaje liczbę wywołań każdej funkcji po rozwinięciu, także tych wewnątrz innych funkcji. Konwerter `--multi` nie wydziela funkcji sam.

## Co dokładnie sprawdzamy

Plik `.aimdata` zawiera inicjalizatory, opisy zakresów zewnętrznych wag, informacje o tensorach pośrednich i metadane. Nie ma w nim węzłów, wejść ani wyjść grafu. AIM odtwarza je z kodu. Dla `multi` polecenie `build` zapisuje wyłącznie ONNX. Plik wynikowy może nadal potrzebować zewnętrznych wag.

| Pole w raporcie | Znaczenie |
|---|---|
| `roundtrip_exact` | Złożony graf jest identyczny z grafem przekazanym do zapisu, po ewentualnym rozwinięciu. |
| `original_graph_exact` | Złożony graf odpowiada oryginalnemu ModelProto. |
| `source_bytes_exact` | Bajty odtworzonego ONNX odpowiadają bajtom pliku wejściowego. Nie obejmuje to osobnych plików wag. |
| `weights_verified` | Podczas konwersji można było przypisać skróty wszystkim zakresom, a przy budowie trzeba je ponownie sprawdzić. Samo `inspect` nie odczytuje zewnętrznych wag. |
| `expansion_spans` | Dla każdej zmiany podaje numer oryginalnego węzła, początek i długość zastępującego go fragmentu. Indeksy zaczynają się od zera. |
| `constant_scalar_annotations` | Wskazuje pośrednie stałe całkowite o kształcie wektora, które eksporter opisał jako skalary. W grafie AMD znaleźliśmy 21 takich adnotacji. Wyjątek nie obejmuje wyjść grafu. |
| `inference_verified`, `optimization_enabled` | Pozostają fałszywe w raporcie konwersji. Wyniki obliczeń i czas wymagają niezależnej próby. |

Importer obsługuje pojedynczy graf z gęstymi inicjalizatorami. Limity to 64 MiB na plik grafu, danych pomocniczych lub źródła, do 65 536 węzłów i tyluż wag oraz 128 GiB łącznej długości zewnętrznych zakresów. Pliki wag są odczytywane porcjami. Zmiana bajtu w używanym zakresie powoduje odmowę budowy. Samo wskazanie `sha256 ?` oznacza brak pliku podczas konwersji. Wtedy można oglądać kod. Aby go zbudować, uzupełnij wagi, ponów konwersję do nowego pliku i zachowaj układ katalogów wag także obok programu AIM.

`check` i `build` sprawdzają strukturę, osadzone wagi i skróty. Porównują deklaracje z typami i kształtami, które ONNX potrafi wywnioskować bez adnotacji pośrednich. Na potrzeby tej kontroli kopia grafu zawiera deklaracje zamiast plików zewnętrznych. Podaj bezpośrednią ścieżkę do modelu z zewnętrznymi wagami, aby katalog bazowy był jednoznaczny. Kontrola nie potwierdza dostępności jąder domeny `com.microsoft` ani rozszerzenia ORT `SimplifiedLayerNormalization`.

W kopii służącej do kontroli AIM oddziela węzły rozszerzeń od standardowych operatorów, aby niedostępny schemat nie ukrywał błędów w niezależnej części grafu. Typy i wymiary za nieznanym operatorem mogą pozostać nierozstrzygnięte. Gdy wnioskowanie ONNX i wykonanie ORT inaczej zaokrąglają rozmiar, AIM pozostawia dany wymiar nieznany. Dotyczy to m.in. niecałkowitej skali `Resize` i niektórych wariantów `ceil_mode` w starszych wersjach `MaxPool`. Kod i plik wynikowy zachowują oryginalne operatory.

## Rozwinięcie jednego operatora

```powershell
python aim.py convert text.onnx --multi --lower-op GatedRMSNorm -o norm.aim
```

Opcję `--lower-op` można powtarzać. Reguły eksperymentalne dotyczą `GatedRMSNorm`, `CausalConvWithState`, `BranchwiseRMSNorm`, `ScaledSiLU` i `GatedAdd`. Podstawą są [schematy operatorów ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md). Konwerter zachowuje nieobsługiwane warianty. Zgłasza błąd, jeśli nie rozwinął żadnego wystąpienia wskazanej nazwy. Sprawdza granice każdego rozwinięcia, oryginalne porty i wagi oraz kolejność i pełny zapis pozostałych instrukcji.

Dla `GatedRMSNorm` dzielimy ostatni wymiar na grupy o szerokości wektora wag. W grupie sumujemy kwadraty w kolejności elementów, dzielimy przez szerokość i dodajemy epsilon. Mnożymy dane przez odwrotność pierwiastka, skalę i wynik bramki. Użycie jawnego `Reciprocal` zachowuje na badanym CPU zaokrąglenie przed mnożeniem. Zwykłe `Div(1, x)` i `Mul` silnik potrafił połączyć w jedno dzielenie. Zmieniło to jeden wynik FP16 w próbce AMD.

## Powtarzane bloki (raport)

```powershell
python aim.py convert model.onnx --multi --blocks -o model.aim
```

Opcja `--blocks` dopisuje do raportu pole `blocks`. Kod `.aim` i dane pozostają bez zmian. Raport wymienia powtarzane bloki na czterech poziomach: warstwy, części, fragmenty i pojedyncze operatory. Przy każdym rodzaju bloku podaje liczbę węzłów, liczbę wystąpień i numery węzłów. Mówi też, ile różnych zestawów wag używa ten blok. Zestaw to te same tensory na tych samych miejscach bloku. Mniej zestawów niż wystąpień oznacza wspólne wagi, na przykład pętlę po tych samych warstwach.

Niektóre eksporty łączą dodawanie resztkowe z normą w jeden operator (`SkipSimplifiedLayerNormalization`, `SkipLayerNormalization`). Wtedy pierwsza warstwa wygląda inaczej niż pozostałe. Jeśli graf ma takie operatory, raport ma też pole `blocks_unfused`. To ten sam pomiar na grafie, w którym każdy taki operator jest rozbity na dodawanie i normę. Numery węzłów w tym polu dotyczą rozbitego grafu, a lista `origin` wskazuje węzeł oryginału i jego rolę. Operator bez atrybutu `epsilon` daje normę z epsilonem 1e-12, bo taką wartość domyślną ma ONNX Runtime.

Metoda korzysta tylko z połączeń w grafie. Nie zależy od nazw (węzłów, wartości, wag, wejść i wyjść) ani od kolejności węzłów w pliku. Model tnie w miejscach, przez które przechodzi każda droga od wejścia do wyniku. Podpis bloku zależy od operacji, atrybutów, kształtów wag oraz małych stałych całkowitych, także z węzłów `Constant`. Nie zależy od wartości wag ani od kolejności argumentów działań przemiennych, takich jak `Add` i `Mul`.

Kształt to nie dane. Wynik `Shape` i `Size` oraz węzły liczone tylko z takich wyników, na przykład maska zrobiona z długości wejścia, nie dzielą modelu na odcinki. Należą do bloku, który ich używa, a gdy używa ich wiele warstw, zostają poza warstwami. Wyjątek to kształt wyniku operatora, którego rozmiar zależy od wartości (`NonZero`, `Compress`, `Unique`, `TopK`, `Loop`, `Scan`).

Gdy `--multi` nie potrafi odtworzyć grafu (na przykład graf ma węzły `If`), `--blocks` i tak liczy raport bloków na samym grafie ONNX. Kod `.aim` wtedy nie powstaje. Raport ma pola `multi_error` i `code_written: false`, a polecenie kończy się kodem 1.

Raport jest tylko podpowiedzią. Nic go nie sprawdza i nie wpływa na kod. Ten sam podpis nie oznacza, że wolno zmienić kolejność działań: w liczbach zmiennoprzecinkowych inna kolejność dodawania może dać inny wynik. Kod zachowuje kolejność z oryginału. Metoda dobrze znajduje warstwy z jedną drogą resztkową. Słabiej sobie radzi, gdy kilka gałęzi liczy się równolegle albo gdy eksport łączy dodawanie z normą.

## Test na GPU

Uruchom w środowisku zawierającym NumPy, ONNX i ONNX Runtime z DirectML.

```powershell
python tools/bench_onnx_gpu25.py dist/multi/original.onnx dist/multi/wynik.onnx --steps dist/multi/prefill.npz dist/multi/decode1.npz dist/multi/decode2.npz --state present=past --report dist/multi/arc.json
```

Pierwszy NPZ musi zawierać wszystkie wejścia. Kolejne pomijają porty zasilane przez `--state WYJŚCIE=WEJŚCIE`. Regułę można powtórzyć dla wielu połączeń. Każda sesja przekazuje własne wyniki. Profil musi potwierdzić GPU w każdym kroku. Test sprawdza typ, kształt i bity każdego wyjścia, w tym stanu. Obecnie przyjmuje wyłącznie grafy z osadzonymi wagami.

Mierzymy czas pierwszego wywołania rozgrzanej sesji i sumę kolejnych wywołań z transferami przez hosta. Weryfikacja skrótów jest poza pomiarem. W każdej z czterech serii po 16 par oba czasy medianowe AIM muszą być najwyżej równe czasom oryginału. Mieszany wynik `inconclusive` i spowolnienie `slower` zwracają kod 1. Pomiar nie obejmuje tworzenia sesji, tokenizacji ani wyboru tokenu. Pełny test szybkości generacji wymaga dalszej pracy.

Wystarczy spowolnienie jednej fazy we wszystkich seriach, aby wynik czasowy był `slower`. Również w trybie statycznym sprawdzamy każdy wynik po zatrzymaniu zegara. To ważne, ponieważ kolejne wywołania tego samego grafu na GPU mogą się różnić bitami.

Próba kontrolna A/A obejmuje też grafy różniące się wyłącznie opisami, nazwą lub wersją producenta, numerem wersji i domeną modelu, nazwami grafów i węzłów oraz polami `author`, `version`, `description`, `license`, `license_url`. Domeny operatorów pozostają istotne. Status `identical` oraz kod 1 zapobiegają zaliczeniu przypadkowej różnicy czasu jako przyspieszenia. Jeśli zmiana dotyczy tylko innych metadanych, np. `tuning_results`, wynik ma status `inconclusive` z powodem `metadata_only`. Pole `timing_status` pokazuje klasyfikację czasów. Błąd danych lub wykonania ma kod 2.

## Wyniki dev4 na Intel Arc 130V

| Graf Qwen4 | Węzły | Wejścia / wyjścia | Zewnętrzne zakresy | Węzły rozwinięte eksperymentalnie |
|---|---:|---:|---:|---:|
| [AMD INT4](https://huggingface.co/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32/tree/ddd740721c058a6cb261f39b37251c7f224fc874) | 2062 | 99 / 93 | 1399 | 263 |
| [tlwu UD_Q4_K_XL](https://huggingface.co/tlwu/Qwen4-35B-A3B-ONNX/tree/6d6475a478d7f07b6e49521d65fde45dcb771162/UD_Q4_K_XL_dflash2) | 841 | 124 / 192 | 711 | 31 |

Bez rozwinięć oba pliki grafów zostały odtworzone bajt w bajt. Warianty eksperymentalne mają odpowiednio 7823 i 2825 węzłów. W grafie tlwu brakuje informacji o wymiarach wejść `GatedRMSNorm` i `GatedAdd`. Zachowujemy te operatory, bo rozwinięcie mogłoby dopuścić rozgłaszanie wymiarów, które oryginał odrzuca. Nie wykazaliśmy jeszcze oszczędności RAM.

Na danych syntetycznych sprawdziliśmy 14 wariantów pięciu operatorów. Po rozwinięciu wszystkie działały na Arc bez powrotu do CPU. Dla 6 z 14 wszystkie bity odpowiadały natywnemu wykonaniu na CPU. Przy uruchomieniu obu wersji na CPU taką zgodność uzyskaliśmy w 12 z 14 wariantów. Wyniki dotyczą konkretnych wejść i wersji silnika.

Z pierwszej warstwy AMD pobraliśmy trzy zakresy wag o łącznej długości 82 176 B. Aktywacje i początkowy stan były syntetyczne. Porównaliśmy rozwinięcia z oryginalnymi operatorami na CPU w ONNX Runtime 1.32.0. Na CPU wszystkie wyniki obu fragmentów zgadzały się bitowo dla tej próbki. Na Arc z DirectML 1.24.4 różniła się jedna z 12 288 wartości normalizacji i trzy z 40 960 wyników splotu. Każda różnica wynosiła jeden krok FP16. Wszystkie 73 728 wartości przekazanego stanu były zgodne. Rozbieżności zaczynały się w `Reciprocal` oraz `Exp`. W jednym kanale splotu różnica po `Exp` zniknęła po dodawaniu i pojawiła się ponownie w `Div`.

Lokalny DirectML nie zarejestrował obu oryginalnych operatorów. Pomiar trzech kroków małego grafu z przykładu potwierdził zgodność bitową na GPU, ale czasy były mieszane nawet dla tych samych bajtów ONNX. **Optymalizacja Qwen4 pozostaje wyłączona.** Do jej włączenia potrzebujemy pełnego oryginału na tym samym GPU, identycznych bitów, czasu do pierwszego tokenu bez wzrostu i szybkości dalszej generacji bez spadku.

Osobno sprawdziliśmy Vulkan w llama.cpp na kompletnym Qwen2.5 0.5B GGUF. Silnik umieścił 25 z 25 warstw na Arc i wygenerował dwa tokeny. Próba potwierdza działanie tej ścieżki na laptopie. Nie obejmowała Qwen4 ani porównania z ONNX.
