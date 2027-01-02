# Zadanie dla sesji w chmurze: podawanie długości przy konwersji (`--dim`)

Repozytorium grzegorz2047/aim-language. Gałąź robocza `claude/net-dim`, od `main` po scaleniu warunku „jeśli”. Jeśli w `main` nie ma jeszcze `aim_lang/net/branches.py`, zatrzymaj się i napisz to.

## Cel

Sieć zapisana „dla dowolnej długości” jest dziś odrzucana przez `aim convert`. Po zmianie osoba podaje konkretną długość:

```sh
aim convert model.onnx --dim seq_len=32 -o siec.aim
aim verify siec.aim --against model.onnx --dim seq_len=32
```

Powstaje zwykły program `net` ze stałymi wymiarami, zgodny co do bitu z oryginałem, w którym wpisano tę długość. Język AIM się nie zmienia.

Nietknięty plik z wolnym wymiarem ONNX Runtime optymalizuje inaczej, więc ostatnie bity mogą się różnić. Sprawdzono na `MatMul` i dzieleniu przez pierwiastek z rozmiaru: bez optymalizacji 0 różnic na 200 prób, z optymalizacją różne bity we wszystkich 200, względnie do 1,2e-7. Dokumentacja i raport mają to mówić wprost.

Dowód, że to potrzebne: z 9 małych sieci z laboratorium obecny AIM przyjmuje 2, a po samym wpisaniu długości 5. W grafie TinyASR po ustaleniu długości znika ponad 600 działań liczących rozmiary (szacunek z `research/tinyasr/RAPORT.md` na gałęzi `claude/tinyasr-wglad`).

## Cztery modele, których nie wolno pomylić

- **O** – nietknięty plik.
- **A** – O z wpisanymi wymiarami wejścia. Nic innego się nie zmienia.
- **B** – A po policzeniu z góry tego, co zależy wyłącznie od rozmiarów i stałych.
- **C** – program AIM.

`verify` i `convert` z `--dim` sprawdzają:
1. **C z B:** budowa, wagi i warstwy. Obecne `structure` i `compare` bez zmian.
2. **B z A, sama budowa.** Osobny kod, który nie korzysta z listy utworzonej przy liczeniu z góry. Każde działanie z A jest w B bez zmian, albo zostało policzone z góry, albo nie wpływa już na wyjście. Działanie policzone z góry może zależeć od wejścia tylko przez `Shape`. Inne brakujące działanie to odmowa.
3. **C z A, wyniki:** końcowy wynik w zwykłych sesjach z optymalizacją, te same bity, typ i kształt. Do tego wyniki pośrednie i policzone stałe w A bez optymalizacji.
4. **C z O, wyniki:** bez optymalizacji te same bity. Z optymalizacją raport podaje, w ilu próbach bity się różnią i o ile najwięcej. Ta druga różnica nie powoduje odmowy.

`compare` i `structure` nie przyjmą A ani O, bo wymagają stałych kształtów i tej samej liczby działań. Nie luzuj ich. Punkty 2–4 zrób osobno, na tych samych próbach. Dodatkowe wyjścia A mogą mieć samą nazwę, bez typu. Przy `If` porównuj tak tylko działania głównego grafu. `load_reference` wczytuje też gotowy program `.onnx` i tam ma działać jak dotąd.

Bitów nie zamieniaj na tolerancję. Jeśli C i A różnią się tylko po optymalizacji, odmów i napisz to w komunikacie. Dla `f16` takie odmowy są możliwe.

**Raport i `--json`** dostają pola `dimensions`, `precomputed` (nazwa, działanie, typ, kształt, osobno ułamki, liczba usuniętych działań i wag) oraz `original` (punkty 2–4 z pierwszą różnicą). `ok` wymaga także zgodności w `original`. Różnica to kod 1 i `convert` niczego nie zapisuje. Odmowa to kod 2. Bez `--dim` tych pól nie ma.

## Zakres

**Etap 1. Wpisanie długości**
- `--dim NAZWA=LICZBA`, można powtarzać. Ustawia wszystkie wymiary wejścia o tej nazwie.
- `--dim WEJŚCIE:NUMER=LICZBA` dla wymiaru bez nazwy, numer od zera. Przy niejednoznaczności odmowa.
- Działa w `convert` i `verify --against`.
- W B nieustalone wymiary w opisie wyjścia, w `value_info` i w gałęziach `If` zastąp wymiarami policzonymi z wejścia i działań. Nie wpisuj tam liczby tylko dlatego, że nazwa jest taka sama.
- Dotychczasowy komunikat o dynamicznym tensorze podaje nazwy brakujących wymiarów i gotowy przykład opcji.

**Etap 2. Liczenie z góry tego, co zależy tylko od rozmiarów**
- Zaczyna się od `Shape` i obejmuje działania zależne od rozmiaru, których wszystkie argumenty są już znane. Standardowa domena, bez podgrafów.
- Lista na start: Shape, Size, Gather, Slice, Squeeze, Unsqueeze, Concat, Reshape, Transpose, Cast, Identity, Add, Sub, Mul, Div, Mod, Neg, Abs, Sign, Min, Max, ReduceProd, ReduceSum, Equal, Less, LessOrEqual, Greater, GreaterOrEqual, Not, And, Or, Where, Range, Expand, Tile, ConstantOfShape, Exp, Log, Sqrt, Pow, Sin, Cos, Atan. `Slice` wolno policzyć z góry, ale nie staje się działaniem języka.
- Wśród działań zależnych od rozmiaru liczby całkowite i logiczne licz zawsze. Ułamki tylko wtedy, gdy bez tego zostałoby działanie, którego AIM nie zna, na przykład `Range` lub `Sin` w tabeli położeń. `Cast`, `Sqrt`, `Div` i `Mul` na liczbie z rozmiaru zostają w programie, bo ich usunięcie zmienia optymalizację.
- Działań niezależnych od rozmiaru nie licz. Usuń z B tylko te działania, `Constant` i wagi, które stały się zbędne przez liczenie z góry. To, co było zbędne już w oryginale, ma dać odmowę jak dziś. Licz też nazwy używane w gałęziach `If`.
- Porównania będącego warunkiem `If` nie licz nigdy. Działań w gałęziach też nie. `Shape` w gałęzi to odmowa. Przyjęta postać `If` ma działać z etapem 1 i z liczeniem w głównym grafie.

Etap 1 ma być osobnym, kompletnym commitem. Jeśli etap 2 okaże się za duży, zostaw etap 1 i opisz, co zatrzymało drugi.

## Pułapki, które już znaleziono

1. **Fałszywe `value_info`.** Plik może podawać zły kształt wyniku pośredniego, a `onnx.shape_inference` mu wierzy. Sprawdzono: dla wyniku o kształcie [5] z wpisem [1, 5] ONNX zwrócił [1, 5]. Do liczenia usuń takie opisy, także typ wyjścia. Potem porównaj stałe wymiary z pliku z wyliczonymi. Sprzeczność to odmowa z nazwą tensora, tak jak dziś.
2. **Ułamki zależą od liczby wątków.** `Log` i `Sin` dały inne ostatnie bity przy 1 i 2 wątkach. Licz tak jak `make_session`: jeden wątek. Dokumentacja i raport mają mówić, że oryginał uruchomiony na kilku wątkach może różnić się ostatnimi bitami.
3. **Zero a brak wymiaru.** `dim_value = 0` i nieustawiony wymiar to dwie różne rzeczy. Pierwszego nie wolno zastąpić, drugi tak.
4. **Nazwa wymiaru to tylko obietnica.** ONNX Runtime nie pilnuje, czy dwa wymiary `N` są równe. Model może też działać wyłącznie dla długości z eksportu, mimo nazwy `N`. Wtedy ma być zrozumiały błąd, a nie ślad z bibliotek.
5. **Pamięć.** `Range`, `Expand`, `Tile` i `ConstantOfShape` z dużą liczbą mogą zająć cały RAM. Rozgłaszanie też powiększa wynik, na przykład `Sub` dla [1, N] i [N, 1]. Rozmiar wyniku i sumę wszystkich policzonych wartości sprawdź z limitami przed obliczeniem. `--max-weights` i `--max-steps` sprawdź na A i na B. Każde działanie A, także to, które znika, musi być na liście AIM albo na liście liczenia z góry. A i O uruchamiaj dopiero po kontroli B.
6. **Wymiar zależny od danych**, na przykład z `NonZero`. Odmowa, także gdy potrzebny jest tylko rozmiar takiego wyniku. Kształty bierz wyłącznie z wnioskowania ONNX, nigdy z uruchomienia modelu. Test: `NonZero(x > 300)`, bo automatyczne próby nie przekraczają 255.

## Odmowy

Nazwa, której nie ma na wejściu. Wymiar już stały. Ten sam wymiar podany dwa razy. Liczba mniejsza niż 1, zbyt duża lub niecałkowita. `--dim` razem z `--multi`. `--dim` w `verify` bez `--against`, także dla zwykłego programu AIM. Do `build`, `check`, `run` i `inspect` opcji nie dodawaj. Wymiar nadal nieznany po wszystkim: podaj nazwę działania.

## Poza zakresem

Kilka wejść lub wyjść, `Slice`, `Split`, `Pad` i nowe działania w języku, puste argumenty, pętle, `If` spoza przyjętej postaci, zmienna długość w gotowym programie, pliki modeli i ich pobieranie.

## Zgodność wstecz

Bez `--dim` nic się nie zmienia: te same pliki bajt w bajt, te same raporty, te same komunikaty, poza uzupełnionym komunikatem o dynamicznym wymiarze. Sprawdź to porównaniem z `main` na przykładach z repozytorium, a nie tylko testami.

## Dowody, których oczekuję

Kryteria zapisz w repozytorium **przed** próbami końcowymi, w osobnym commicie.

- Sztuczne sieci zbudowane przez `onnx.helper`: zmienna liczba przykładów, zmienna długość, wymiar bez nazwy, ta sama nazwa w dwóch wymiarach, `Reshape` z kształtem liczonym z wejścia, tabela położeń z długości. Indeks `Gather` w osobnym `Constant` i `Shape(Relu(x))`, gdy `Relu` służy tylko do rozmiaru. Każda na co najmniej trzech długościach, w tym 1. Wynik musi się zmieniać z wejściem, bo stały AIM słusznie odrzuca.
- Losowe sieci z generatora: A i C te same bity.
- Celowe błędy, każdy musi zostać wykryty: inna długość w `verify` niż w `convert`, zmieniona stała policzona z góry, **ta sama zła stała w B i C**, B, które gubi działanie niewidoczne w próbach (na przykład `Min` z granicą 1000), przesunięty zakres, zamienione dwie długości.
- Wszystkie sześć pułapek jako testy.
- Cały zestaw testów AIM, testy dokumentacji, pamięć i czas `convert` i `verify` bez `--dim` przed zmianą i po niej.
- Własny, niezależny przegląd kodu przed końcem.

## Dokumentacja

`docs/onnx-net-23.md` (nie ma wersji angielskiej i nie trzeba jej tworzyć), `docs/cli.md`, `docs/en/cli.md`, pomoc poleceń, zapis zmian zgodnie ze zwyczajem repozytorium. Prosty język, krótko, z przykładem. Napisz, że plik `--names` i dane `--cases` pasują do jednej długości.

## Zasady

Bez PR, scalania, wydania i zmiany numeru wersji. Bez pobierania modeli i dużych plików. Tylko gałąź `claude/net-dim`. Ostatnia wiadomość po polsku, prostym językiem: co działa, commit, wyniki, czego nie sprawdzono, gotowy tytuł i opis PR po angielsku.
