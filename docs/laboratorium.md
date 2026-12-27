# AIM Lab 01 • Ile stanowisk włączyć w drukarni?

Do końca zmiany pozostało osiem godzin. Drukarnia ma 100 jednakowych zleceń i cztery stanowiska. Czas wykonania pojedynczego zlecenia jest zmienny, a wspólne przestoje zatrzymują wszystkie maszyny. Chcemy uruchomić najmniejszą liczbę stanowisk, przy której szansa ukończenia całej partii wyniesie co najmniej 95% w przyjętym modelu.

Przy poziomie ryzyka 5 trzy stanowiska dają **90,93%**, a cztery **97,48%**. Program wybiera cztery. Przy poziomie 7 nawet cztery stanowiska zapewniają tylko **94,29%** dla 100 zleceń. Można wtedy przyjąć 96 zleceń z wynikiem 95,19%. Przy 97 zleceniach szansa spada do 94,97%.

## Wypróbuj bez instalacji

Otwórz [kalkulator drukarni](../examples/lab/press.html) w przeglądarce z rozpakowanego katalogu. Zmieniaj wielkość partii i ryzyko. Sprawdź wartości 96 i 97 przy ryzyku 7. Pionowa kreska pokazuje wielkość kolejki, a słupki granice dla każdego wariantu.

Strona działa offline. Korzysta z 64 limitów uzyskanych z gotowego grafu ONNX podczas przygotowania demonstracji. Przeglądarka wybiera odpowiedź z zapisanych limitów. Poniższe dwa sposoby uruchamiają właściwy model AIM.

## Uruchom sam model

Skopiuj [demo.py](../examples/lab/demo.py) i [press.opt.stream.onnx](../examples/lab/press.opt.stream.onnx) do jednego katalogu. Zainstaluj NumPy oraz ONNX Runtime. Uruchom skrypt w tym katalogu. Bez drugiej liczby porównasz wszystkie 16 wariantów ryzyka.

```sh
python -m pip install numpy onnxruntime
python demo.py 100 5
python demo.py 100 7
python demo.py 100
```

Skrypt pyta graf o minimalną liczbę stanowisk. Aby dodatkowo pokazać największą partię, wykonuje do ośmiu kolejnych zapytań metodą wyszukiwania binarnego.

## Uruchom przez AIM

Po [instalacji AIM](cli.md) w katalogu repozytorium wykonaj poniższe polecenia. W Linuksie lub macOS użyj `python aim.py` w aktywnym środowisku.

```powershell
.\aim.cmd run examples/lab/press.opt.stream.onnx --bytes 100 0 100 5 100 7
.\aim.cmd run examples/lab/press.opt.stream.safetensors --chunk-size 3 --bytes 100 0 100 5 100 7
```

Obie wersje wypiszą trzy linie, kolejno `2`, `4` i `0`. Na każdą kolejną partię podaj dwa surowe bajty. Pierwszy oznacza liczbę zleceń, drugi ryzyko. Odpowiedź kończy się bajtem LF. Model zachowuje stan również wtedy, gdy podział strumienia rozdziela bajty w parze.

| Odpowiedź | Znaczenie |
|---|---|
| `1`, `2`, `3`, `4` | Minimalna liczba stanowisk spełniająca warunek |
| `0` | Nawet cztery stanowiska nie osiągają 95% dla danej partii |
| `-` | Kolejka jest pusta |
| `?` | Poziom ryzyka przekracza 15. Sprawdzany jako pierwszy |
| `!` | Na końcu strumienia zabrakło bajtu ryzyka |

## Założenia eksperymentu

- Zmiana składa się ze 160 przedziałów po trzy minuty i zaczyna się w trybie pracy. Nie napływają nowe zamówienia. Wybrane stanowiska są dostępne przez całą zmianę poza wspólnymi przestojami.
- W każdym aktywnym przedziale każde obsadzone stanowisko niezależnie ma szansę 1/2 zakończenia jednego zlecenia. Każde zlecenie dotyczy jednej identycznej odbitki. Gdy do końca partii pozostała jedna sztuka, wszystkie czynne stanowiska nadal mogą równolegle podjąć próbę jej wydruku. Dopuszczamy nadwyżkę w ostatnim przedziale. Przy unikatowych zleceniach wymagających przypisania do jednego stanowiska należałoby zmienić model.
- Po zakończeniu aktywnego przedziału z prawdopodobieństwem `ryzyko / 128` zaczyna się wspólny postój. Po każdym przedziale postoju szansa wznowienia wynosi 8/128. Poziom ryzyka jest liczbą całkowitą od 0 do 15.
- Parametry są przykładowe. Decyzje dotyczą tej symulacji. Dla realnej drukarni trzeba sprawdzić m.in. różnice między rodzajami zleceń, rozkłady czasów pracy i częstość przestojów.

## Jak obliczenia stają się wagami

[Generator w Pythonie](../examples/lab/planner.py) prowadzi dwa rozkłady liczby aktywnych przedziałów, oddzielnie dla pracy i postoju. Po każdym przedziale przenosi ich masę zgodnie z prawdopodobieństwami przejść. Przy `a` aktywnych przedziałach i `m` stanowiskach liczba potencjalnych zakończeń ma rozkład dwumianowy o `a × m` próbach i szansie sukcesu 1/2. Łącząc oba rachunki, generator wyznacza największą dopuszczalną wielkość partii dla każdej z 64 par ryzyka i liczby stanowisk. Oblicza liczniki na liczbach całkowitych i porównuje ułamki z 19/20 bez zaokrąglania.

Sieć z dwiema cechami wejściowymi ma 16 neuronów ReLU i pięć wyników. Generator oblicza 133 parametry bez losowego treningu. Dla partii `q` i ryzyka `r` warstwa ukryta zwraca `q`, `r` oraz `max(0,r-k)` dla kolejnych `k` od 1 do 14. Taki zestaw wystarcza do odtworzenia wartości każdej granicy w 16 punktach za pomocą pierwszych i drugich różnic.

Dla jednego stanowiska wynik liniowy wynosi zero. Przejście do kolejnej klasy dodaje `2 × q − 2 × limit(r, m) − 1`. Zysk jest dodatni dokładnie wtedy, gdy bieżąca liczba stanowisk nie wystarcza. Limity rosną wraz z liczbą stanowisk, więc największy wynik przypada pierwszemu wystarczającemu wariantowi. Po czwartym następuje klasa 0. Wszystkie te wyniki są małymi liczbami całkowitymi. Odejmowanie jedynki rozstrzyga przypadek równości bez remisu. Próg 95% dotyczy rachunku prawdopodobieństwa dla całej partii. Ocena softmax klasyfikatora nie mierzy szansy ukończenia zleceń.

[Program AIM](../examples/lab/press.aim) czyta pary bajtów, pilnuje granic i wywołuje klasyfikator zadeklarowany jako `immutable`. AIM kompiluje te reguły razem z wyliczonymi wagami. W trakcie pojedynczej decyzji gotowy program nie odtwarza rozkładów i nie potrzebuje generatora.

## Koszt przygotowania i decyzji

Lokalny pomiar na Windows 11, Python 3.14.6, NumPy 2.5.5 i ONNX Runtime 1.32.0 z jednym wątkiem. [Skrypt pomiarowy](../examples/lab/bench.py) sprawdził wszystkie 4096 kombinacji liczby zleceń i poprawnego ryzyka w każdym formacie. Oba warianty dały **zero rozbieżności** z obliczeniem dokładnym. Dodatkowe testy sprawdzają puste i niepełne wejście oraz niedozwolone poziomy ryzyka.

Do pomiaru czasu skrypt wybrał 512 różnych par z niepustą kolejką, z ziarnem 42. Po ośmiu zapytaniach rozgrzewających każdy wariant dostał te same pary, pojedynczo, ze zwrotem dwóch bajtów odpowiedzi. Pomiar obejmuje wywołanie planisty lub wykonawcy. Nie obejmuje startu Pythona, odczytania plików ani rysowania strony.

| Metoda | Mediana | 95. percentyl |
|---|---:|---:|
| Python z ponownym obliczeniem rozkładu czasu pracy | 5272,9 µs | 6310,34 µs |
| AIM w ONNX Runtime | 1618,2 µs | 2273,24 µs |
| AIM w SafeTensors z NumPy | 765,9 µs | 1102,75 µs |
| Python z zapisanymi 16 rozkładami | 297,0 µs | 579,085 µs |
| Python z zapisanymi 64 limitami | 0,4 µs | 0,6 µs |

Wstępne obliczenie tablicy dwumianowej zajęło około 30 ms i jest wspólne dla wszystkich wariantów. Python z zapisanymi rozkładami potrzebował dodatkowo 73 ms na ich wyznaczenie. Wyliczenie końcowych limitów od zera z gotową tablicą dwumianową zajęło 149 ms. Przygotowanie obu modeli AIM z tych limitów zajęło kolejne 228 ms, a ich wczytanie około 31 ms dla ONNX i 13 ms dla SafeTensors. Pliki miały odpowiednio 8568 B i 4828 B.

**Wniosek.** Względem przeliczania rozkładu od początku mediana czasu spadła około 3,3 razy dla ONNX i 6,9 razy dla SafeTensors. Wynika to z przeniesienia pracy na etap przygotowania. Gdy można umieścić w aplikacji 64 limity, bezpośrednie wyszukiwanie w Pythonie jest znacznie szybsze. AIM jest przydatny, gdy docelowe urządzenie przyjmuje aktualizacje w postaci jednego grafu ONNX i ma obsłużyć również strumień oraz błędy wejścia. Czasy zależą od obciążenia i sprzętu. Eksperyment nie mierzy czasu pracy programisty.

## Powtarzanie eksperymentu

W aktywnym środowisku z zależnościami AIM wykonaj w głównym katalogu projektu poniższe polecenia. Pierwsze trzy zastępują wygenerowany klasyfikator, obie wersje programu oraz tabelę wyników w HTML. Do samych testów wystarczą dwa ostatnie.

```sh
python examples/lab/planner.py
python aim.py build examples/lab/press.aim --layout sparse -O --stream
python examples/lab/demo.py 100 7 --refresh
python -m unittest tests.test_lab_press -v
python examples/lab/bench.py
```

[Testy](../tests/test_lab_press.py) obejmują niezależny rachunek małej zmiany według stanów maszyny i liczby zakończonych zleceń, dokładność wszystkich progów, odtworzenie wag, uruchomienie gotowych modeli i zgodność 64 limitów strony z grafem. Pomiar wypisuje JSON. Do krótkiego sprawdzenia instalacji można użyć `python examples/lab/bench.py --quick --count 16`, pomijając pełny przegląd domeny.
