# Wstrzykiwanie mechanizmów do SmolLM2 samą zmianą kodu AIM

**To dowód, że się da, a nie ulepszanie modelu.** Bierzemy jedną prawdziwą warstwę SmolLM2-135M-Instruct, zapisujemy ją jako program AIM i dopisujemy w kodzie nowy mechanizm. Wyuczone wagi się nie zmieniają. Nie sprawdzamy, czy sieć odpowiada dzięki temu lepiej.

| Krok | Mechanizm | Stan |
|---|---|---|
| **1** | [pętla: ta sama warstwa działa drugi raz](#krok-1-pętla-w-jednej-warstwie) | gotowe |
| **2** | [czytelna reguła zamiast uwagi jednej głowicy i wektor dodany do stanu](#krok-2-własna-reguła-i-dodany-kierunek) | gotowe |
| 3 | wcześniejsze wyjście: dalsze warstwy ruszają tylko, gdy trzeba | w planie |

## Co liczy AIM, a co debugger

| Część | Kto liczy |
|---|---|
| Słowa na numery tokenów i tabela słów | debugger (Python, NumPy) |
| Warstwy 0–14 | debugger |
| **Warstwa 15, razem z nowym mechanizmem** | **program AIM** |
| Warstwy 16–29 | debugger |
| Odczyt odpowiedzi (normalizacja i znów tabela słów) | debugger |

Program AIM kompiluje zwykły kompilator z tego repozytorium, a uruchamia ONNX Runtime na procesorze. Język AIM się nie zmienił.

**Dlaczego nie cała sieć w AIM:** jedna sieć `net` może mieć do 64 MiB wag i 2048 działań. Tabela słów ma 49 152 × 576, czyli ponad 28 mln liczb, a jeden tensor może mieć najwyżej 16,8 mln. Jedna warstwa to 14 MB i 50 działań.

## Przygotowanie

Potrzebne są biblioteki debuggera ([jak go zainstalować](../README.md)) i pliki SmolLM2. To polecenie raz tworzy pliki wag obok programów, po około 14 MB. Nie trafiają do repozytorium.

```bash
python research/debugger/wstrzykiwanie/wagi.py
```

Wyuczone tablice są kopiowane bez zmian. Tablice kosinusów i sinusów dla pozycji słów są liczone na miejscu. Jeśli inny procesor policzy ich ostatni bit inaczej, polecenie to powie i podpowie, co zrobić.

## Krok 1: pętla w jednej warstwie

W zwykłym programie warstwa działa raz:

```aim-net
let wynik = siec.warstwa(h, …wagi…)
```

W pętli jej wynik wchodzi do niej jeszcze raz, a `alfa` mówi, ile z tej drugiej zmiany dodać:

```aim-net
let h1 = siec.warstwa(h, …wagi…)
let h2 = siec.warstwa(h1, …wagi…)
let alfa = vector_f32(values=[0.25])
let zmiana = h2 - h1
let ile = alfa * zmiana
let wynik = h1 + ile
```

**To cała różnica: sześć wierszy zamiast jednego.** Opis warstwy ([warstwa.aim](petla/warstwa.aim)), plik wag i plik uruchamiający są wspólne dla wszystkich wersji.

| Wersja | Co robi | Polecenie |
|---|---|---|
| [zwykla](petla/zwykla.aim) | warstwa bez zmian | `python research/debugger/wstrzykiwanie/uruchom.py petla/zwykla.aim` |
| [alfa-0](petla/alfa-0.aim) | pętla z siłą 0 | `python research/debugger/wstrzykiwanie/uruchom.py petla/alfa-0.aim` |
| [alfa-025](petla/alfa-025.aim) | pętla z siłą 0,25 | `python research/debugger/wstrzykiwanie/uruchom.py petla/alfa-025.aim` |
| [alfa-1](petla/alfa-1.aim) | pętla z siłą 1 | `python research/debugger/wstrzykiwanie/uruchom.py petla/alfa-1.aim` |
| [dwie-rundy](petla/dwie-rundy.aim) | dwie rundy bez `alfa` | `python research/debugger/wstrzykiwanie/uruchom.py petla/dwie-rundy.aim` |
| [zepsuta](petla/zepsuta.aim) | **celowo zła:** druga runda dostaje stan sprzed pierwszej | `python research/debugger/wstrzykiwanie/uruchom.py petla/zepsuta.aim` |

Własne zdania podaj na końcu polecenia. Program przyjmuje do 16 tokenów.

```bash
python research/debugger/wstrzykiwanie/uruchom.py petla/alfa-025.aim "The capital of France is"
```

### Skutek w całej sieci

Szansa najlepszej odpowiedzi. To cztery przykłady, a nie pomiar jakości.

| Zdanie | zwykła i alfa 0 | alfa 0,25 | alfa 1 i dwie rundy | zepsuta |
|---|---|---|---|---|
| The capital of France is | Paris 46,9% | Paris 45,9% | **the 32,9%** (Paris 31,1%) | Paris 46,9% |
| The opposite of hot is | cold 87,4% | cold 86,7% | cold 82,1% | cold 87,4% |
| One, two, three, four, | five 46,0% | five 50,4% | five 60,7% | five 46,0% |
| My cat likes to sleep on the | couch 69,2% | couch 72,6% | couch 75,3% | couch 69,2% |

Pełna pętla zmienia pierwszą odpowiedź. Zepsuta wersja wygląda dokładnie jak zwykła sieć. **Sama odpowiedź nie wystarcza więc do sprawdzenia, czy pętla działa.** Potrzebne są kontrole niżej.

### Kontrole

```bash
python research/debugger/wstrzykiwanie/sprawdz_petla.py
```

Wszystkie przeszły. Liczby są w [wynik.json](petla/wynik.json). Sprawdzono cztery zdania, programy na 16 i na 9 słów, w FP32 i w FP64.

| Zasada | Wynik |
|---|---|
| Wynik zgadza się z osobnym rachunkiem debuggera | największa różnica 1,9 kroku zapisu, granica 256 |
| `alfa` 0 daje **te same bity** co zwykła warstwa | tak |
| `alfa` 1 zgadza się z dwiema rundami | tak, w granicy dwóch zaokrągleń |
| `alfa` 0,25 zmienia wynik | tak, ponad 355 tys. kroków w FP32 |
| Zepsuta wersja odrzucona | tak, ponad 341 tys. kroków od właściwej w FP32 |
| Wagi w zbudowanym grafie są te same co w modelu | tak, porównane bajt po bajcie |
| **Druga runda używa tych samych tablic, bez kopii** | tak: każda ma w grafie jeden zapis i dwa użycia, a łączny rozmiar się nie zmienia |
| Zmiana ostatniego słowa nie rusza wcześniejszych | te same bity |

- **Krok zapisu** to 2^-23 (FP32) albo 2^-52 (FP64) największej wartości w wierszu. Granicę 256 zapisano przed pierwszym uruchomieniem (commit `177b666`). W tej sieci pojedyncze liczby stanu bywają dużo większe od reszty. Dlatego podajemy też surowszą miarę, względem typowej wartości w wierszu. Tam różnica to najwyżej 27,8 kroku.
- **Inne celowe błędy też odpadają:** odwrócony znak `alfa`, zmiana liczona w złą stronę, dodanie do złego stanu i zamienione normalizacje w drugiej rundzie. Gdy druga runda pomija wynik pierwszej w programie bez `alfa`, odrzuca go już kompilator.

Testy bez modelu, na warstwie z losowymi wagami o tych samych wymiarach:

```bash
python -m unittest research/debugger/wstrzykiwanie/test_petla.py
```

## Krok 2: własna reguła i dodany kierunek

Tu zwykły program jest rozpisany na kroki, żeby było gdzie wstawić zmianę. Daje te same wyniki co w kroku 1.

**Reguła.** W większości sprawdzonych zdań głowica 0 w tej warstwie patrzy głównie na pierwsze słowo. Zastępujemy jej wyuczoną uwagę regułą, którą da się przeczytać: **„patrz tylko na poprzednie słowo”**. Reguła to kilka działań w pliku [wlasna_regula.aim](regula/wlasna_regula.aim). Pozostałe osiem głowic zachowuje swoją uwagę.

```aim-net
let uwaga = siec.wzor_uwagi(pytania, klucze, skala, maska)
let jeden = vector_f32(values=[1])
let numer = vector_f32(values=[0])
let poprzednie = regula.poprzednie(numery, jeden)
let wzor = regula.zamien(uwaga, poprzednie, glowice, numer, jeden)
```

**Kierunek.** Do stanu każdego słowa po warstwie dodajemy jeden wektor: stan przy słowie „Italy” minus stan przy słowie „France”, w zdaniach „The capital of Italy” i „The capital of France”. Wektor jest w pliku [kierunek.json](regula/kierunek.json).

```aim-net
let po_warstwie = srodek + m
let sila = vector_f32(values=[1])
let dodatek = sila * kierunek
let wynik = po_warstwie + dodatek
```

| Wersja | Zmiana w sieci | Polecenie |
|---|---|---|
| [zwykla](regula/zwykla.aim) | brak | `python research/debugger/wstrzykiwanie/uruchom.py regula/zwykla.aim` |
| [regula](regula/regula.aim) | 5 wierszy zamiast 1, plus moduł z regułą i 25 dodanych liczb | `python research/debugger/wstrzykiwanie/uruchom.py regula/regula.aim` |
| [kierunek](regula/kierunek.aim) | 4 wiersze zamiast 1 i 576 dodanych liczb | `python research/debugger/wstrzykiwanie/uruchom.py regula/kierunek.aim` |
| [oba](regula/oba.aim) | obie zmiany naraz | `python research/debugger/wstrzykiwanie/uruchom.py regula/oba.aim` |
| [zepsuta](regula/zepsuta.aim) | **celowo zła:** reguła trafia do głowicy 1 | `python research/debugger/wstrzykiwanie/uruchom.py regula/zepsuta.aim` |

Plik uruchamiający jest ten sam co w kroku 1. Dodane liczby to numery słów (16), numery głowic (9) i wektor kierunku (576). Leżą w pliku wag obok nietkniętych tablic modelu.

### Skutek w całej sieci

| Zdanie | zwykła | regula | kierunek | zepsuta |
|---|---|---|---|---|
| The capital of France is | Paris 46,9% | Paris 48,1% | **the 13,0%, Rome 8,3%** | Paris 41,2% |
| The opposite of hot is | cold 87,4% | cold 89,7% | cold 84,0% | cold 91,1% |
| One, two, three, four, | five 46,0% | five 39,1% | **and 19,5%** (five 7,7%) | five 46,0% |
| My cat likes to sleep on the | couch 69,2% | couch 73,2% | **floor 13,8%** (couch 10,7%) | couch 67,3% |

- **Kierunek** wypycha „Paris” z pierwszej trójki i wprowadza do niej „Rome”. Przy okazji mocno psuje zdania, które nie mają nic wspólnego ze stolicami. To nie jest więc precyzyjna podmiana jednej wiadomości.
- Najpierw próbowaliśmy różnicy samych wierszy „Rome” i „Paris” z tabeli słów. Przy siłach od 1 do 32 „Rome” nie weszło do pierwszej trójki. Wtedy zmieniliśmy kierunek na obecny.
- **Reguła** zmienia odpowiedzi tylko trochę. To dowód, że daje się wstawić, a nie że głowica 0 jest ważna albo że reguła opisuje jej pracę.

### Kontrole

```bash
python research/debugger/wstrzykiwanie/sprawdz_regula.py
```

Wszystkie przeszły. Liczby są w [wynik.json](regula/wynik.json). Zakres i granica są takie same jak w kroku 1.

| Zasada | Wynik |
|---|---|
| Wynik zgadza się z osobnym rachunkiem debuggera | największa różnica 1,8 kroku zapisu, granica 256 |
| Odpowiedź z regułą zgadza się ze zmianą `L15.H0~poprzednie` w debuggerze | logity różnią się najwyżej o 0,00005 |
| Mechanizm bez skutku daje **te same bity** co zwykła warstwa | tak: reguła dla głowicy 9, której nie ma, i kierunek z siłą 0 |
| Zepsuta wersja odrzucona | tak, ponad 269 tys. kroków w FP32. Zgadza się za to z regułą w głowicy 1 |
| Wyuczone tablice w grafie te same co w modelu, każda użyta raz | tak |
| W grafie przybyły tylko podane małe dane | tak |
| Zmiana ostatniego słowa nie rusza wcześniejszych | te same bity |

Odpadły też inne celowe błędy: zły numer głowicy w wersji „oba”, reguła dodana do uwagi zamiast w jej miejsce, odwrócony znak kierunku i kierunek dodany przed MLP. Regułę „patrz na bieżące słowo” odrzucił kompilator, bo jeden z wyników przestał być używany.

Testy bez modelu:

```bash
python -m unittest research/debugger/wstrzykiwanie/test_regula.py
```

## Czego ten pokaz nie dowodzi

- Nie pokazuje, że któraś zmiana pomaga. Odpowiedzi się zmieniają, a czy na lepsze, nie sprawdzono.
- Pętla nie przyspiesza sieci. Druga runda to dodatkowy koszt całej warstwy.
- Dotyczy jednej warstwy, wybranej z góry ze środka sieci, bez szukania najlepszej.
- Cały tekst liczymy naraz. Nie ma pamięci KV, której używa się przy szybkim generowaniu.
- Reszta sieci działa w debuggerze, a nie w AIM.
