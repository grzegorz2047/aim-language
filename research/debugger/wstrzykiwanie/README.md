# Wstrzykiwanie mechanizmów do SmolLM2 w kodzie AIM

**To dowód, że się da, a nie ulepszanie modelu.** Bierzemy jedną prawdziwą warstwę SmolLM2-135M-Instruct, zapisujemy ją jako program AIM i dopisujemy w kodzie nowy mechanizm. Wyuczone wagi się nie zmieniają. Nie sprawdzamy, czy sieć odpowiada dzięki temu lepiej.

Co trzeba zmienić poza wyuczonymi wagami:

- **Krok 1:** tylko kod AIM.
- **Krok 2:** kod AIM i plik wag, do którego dochodzą małe dane przygotowane w Pythonie.
- **Krok 3:** kod AIM, plik wag z fragmentem tabeli słów i osobny skrypt uruchamiający.
- **Krok 4:** kod AIM i plik wag z dwoma wektorami policzonymi w Pythonie.

| Krok | Mechanizm | Stan |
|---|---|---|
| **1** | [pętla: ta sama warstwa działa drugi raz](#krok-1-pętla-w-jednej-warstwie) | gotowe |
| **2** | [czytelna reguła zamiast uwagi jednej głowicy i wektor dodany do stanu](#krok-2-własna-reguła-i-dodany-kierunek) | gotowe |
| **3** | [wcześniejsze wyjście: dalsze warstwy ruszają tylko, gdy trzeba](#krok-3-wcześniejsze-wyjście) | gotowe |
| **4** | [poprawka z warunkiem: dodatek działa tylko przy wybranym pytaniu](#krok-4-poprawka-z-warunkiem) | mechanizm liczy dobrze, ale **nie spełnił kryteriów zapisanych przed pomiarem** |

**Słowniczek:**

- **stan** to 576 liczb, które sieć niesie dla każdego słowa. Każda warstwa coś do nich dodaje.
- **uwaga** to liczby mówiące, na które wcześniejsze słowa patrzy dane słowo. **Głowica** to część warstwy z własną uwagą. Tutaj jest ich dziewięć.
- **MLP** to druga część warstwy. Liczy każde słowo osobno.
- **logit** to punkty słowa, zanim zamienimy je na szanse.
- **FP32 i FP64** to zapis liczby na 32 albo 64 bitach.
- „Słowo” to token, czyli czasem kawałek słowa.
- **relu** zamienia liczby ujemne na zero, a dodatnie zostawia. **Neuron MLP** to jedna taka bramka: porównuje stan z własnym wzorem i, jeśli pasuje, dodaje do stanu swój wektor.
- **LoRA** to znany sposób dostrajania sieci: do dużej macierzy dodaje się iloczyn dwóch małych. **Rząd 1** znaczy, że te małe mają po jednym wierszu lub kolumnie.
- **najmniejsze kwadraty** to gotowy wzór na wektor, który najlepiej pasuje do przykładów. **Gradient** to wskazówka, w którą stronę poprawiać wagi podczas uczenia. Tutaj nie używamy go nigdzie.

## Co liczy AIM, a co debugger

Krok 4 dzieli pracę tak jak kroki 1 i 2, tylko w innej warstwie. Szczegóły są w jego opisie.

| Część | Kroki 1 i 2 | Krok 3 |
|---|---|---|
| Słowa na numery tokenów i tabela słów na wejściu | debugger (Python, NumPy) | debugger |
| Warstwy przed programem AIM | debugger: 0–14 | debugger: 0–26 |
| **Warstwy z nowym mechanizmem** | **AIM: 15** | **AIM: 27, 28 i 29** |
| Wektor kierunku w kroku 2 | debugger policzył go raz, wcześniej. **AIM** tylko mnoży go przez siłę i dodaje | nie ma |
| Warstwy po programie AIM | debugger: 16–29 | brak |
| Sygnał i decyzja „dalej” albo „koniec” | nie ma | **AIM** |
| Niewłączanie następnego programu po „koniec” | nie ma | skrypt w Pythonie |
| Odczyt odpowiedzi (normalizacja i cała tabela słów) | debugger | debugger |

Programy AIM kompiluje zwykły kompilator z tego repozytorium, a uruchamia ONNX Runtime na procesorze. Język AIM się nie zmienił.

**Limity AIM, na które trafiliśmy.** Rozmiary to domyślne limity w wersji AIM użytej w pokazie. Nowsza wersja pozwala je podnieść opcjami `--max-weights` i `--max-steps`. Pokazu z większymi limitami nie sprawdzaliśmy.

- **Tabela słów nie mieści się w jednym tensorze.** Ma 49 152 × 576, czyli ponad 28 mln liczb, a limit to 16,8 mln. Można by ją podzielić na dwa programy. Tu tego nie robimy: odpowiedź odczytuje debugger.
- **Cała sieć nie mieści się w jednym programie.** Limit to 64 MiB wag, a jedna warstwa ma 14 MB.
- **Sieć `net` nie ma porównań ani `if`.** Dlatego decyzję w kroku 3 podejmuje osobny program.
- **Wymiary są stałe.** Program przyjmuje 16 tokenów, a krótszy tekst dopełniamy z prawej strony. Wcześniejsze słowa tego nie widzą.

## Przygotowanie

Potrzebne są biblioteki debuggera ([jak go zainstalować](../README.md)) i pliki SmolLM2. To polecenie raz tworzy czternaście plików wag obok programów, razem około 230 MB. Nie trafiają do repozytorium.

```bash
python research/debugger/wstrzykiwanie/wagi.py
```

Jeśli nie masz jeszcze modelu, polecenie pobierze go przy okazji (około 270 MB). Własny katalog z modelem wskaż zmienną środowiskową `AIM_DEBUGGER_MODEL`. Opcja `--model` z debuggera tu nie działa.

Wartości wyuczonych tablic się nie zmieniają. Model zapisuje je na 16 bitach, a my na 32, co niczego nie zaokrągla. Tablice kosinusów i sinusów dla pozycji słów są liczone na miejscu. Jeśli inny procesor policzy ich ostatni bit inaczej, polecenie to powie i podpowie, co zrobić.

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

Wszystkie przeszły. Liczby są w [wynik.json](petla/wynik.json). Sprawdzono cztery zdania, programy na 16 i na 9 słów, w FP32 i w FP64. W katalogu leżą programy na 16 słów w FP32. Pozostałe skrypt tworzy na chwilę z tych samych plików: zmienia tylko rozmiary, typ liczb i sumę pliku wag. Graf i dodatkowe celowe błędy sprawdzono tylko dla 16 słów w FP32, a błędy tylko na pierwszym zdaniu.

**Krok zapisu** to najmniejsza względna zmiana liczby: 2^-23 (FP32) albo 2^-52 (FP64), liczona od największej wartości w wierszu, czyli przy jednym słowie.

| Zasada | Wynik |
|---|---|
| Wynik zgadza się z osobnym rachunkiem debuggera | największa różnica 1,9 kroku zapisu, granica 256 |
| `alfa` 0 daje **te same bity** co zwykła warstwa | tak |
| `alfa` 1 zgadza się z dwiema rundami | tak, w granicy dwóch zaokrągleń |
| `alfa` 0,25 zmienia wynik | tak, ponad 355 tys. kroków w FP32 |
| Zepsuta wersja odrzucona | tak, ponad 341 tys. kroków od właściwej w FP32 |
| Wagi w zbudowanym grafie są te same co w modelu | tak, każda liczba co do bitu |
| Programy z katalogu, czyli te z tabeli poleceń, zgadzają się z modelem i debuggerem | tak |
| Kosinusy, sinusy i podział głowic na grupy są zgodne ze wzorem | tak, różnica poniżej 0,000001 |
| **Druga runda używa tych samych tablic, bez kopii** | tak: każda wyuczona tablica ma w grafie jeden zapis i dwa użycia, a łączny rozmiar się nie zmienia |
| Zmiana ostatniego słowa nie rusza wcześniejszych | te same bity |

- **Granicę 256** zapisano przed pierwszym uruchomieniem (commit `177b666`). W tej sieci pojedyncze liczby stanu bywają dużo większe od reszty. Dlatego podajemy też surowszą miarę, względem typowej wartości w wierszu. Tam różnica to najwyżej 27,8 kroku.
- **Inne celowe błędy też odpadają:** odwrócony znak `alfa`, zmiana liczona w złą stronę, dodanie do złego stanu i zamienione normalizacje w drugiej rundzie. Gdy druga runda pomija wynik pierwszej w programie bez `alfa`, odrzuca go już kompilator.

Testy bez modelu, na warstwie z losowymi wagami o tych samych wymiarach:

```bash
python -m unittest research/debugger/wstrzykiwanie/test_petla.py
```

## Krok 2: własna reguła i dodany kierunek

Tu zwykły program jest rozpisany na kroki, żeby było gdzie wstawić zmianę. Daje te same wyniki co w kroku 1.

**Reguła.** W ośmiu z dziewięciu obejrzanych zdań głowica 0 w tej warstwie patrzy z ostatniego słowa głównie na pierwsze ([obserwacja](regula/obserwacje.json), a nie pomiar). Zastępujemy jej wyuczoną uwagę regułą, którą da się przeczytać: **„patrz tylko na poprzednie słowo”**. Reguła to kilka działań w pliku [wlasna_regula.aim](regula/wlasna_regula.aim). Pozostałe osiem głowic zachowuje swoją uwagę.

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

Do tego dochodzą wiersze na początku pliku: inny plik wag z jego sumą, deklaracje dodanych liczb i, przy regule, import modułu. Plik uruchamiający jest ten sam co w kroku 1. Dodane liczby to numery słów (16), numery głowic (9) i wektor kierunku (576). Leżą w pliku wag obok nietkniętych tablic modelu.

### Skutek w całej sieci

| Zdanie | zwykła | regula | kierunek | zepsuta |
|---|---|---|---|---|
| The capital of France is | Paris 46,9% | Paris 48,1% | **the 13,0%, Rome 8,3%** | Paris 41,2% |
| The opposite of hot is | cold 87,4% | cold 89,7% | cold 84,0% | cold 91,1% |
| One, two, three, four, | five 46,0% | five 39,1% | **and 19,5%** (five 7,7%) | five 46,0% |
| My cat likes to sleep on the | couch 69,2% | couch 73,2% | **floor 13,8%** (couch 10,7%) | couch 67,3% |

- **Kierunek** wypycha „Paris” z pierwszej trójki i wprowadza do niej „Rome”. Przy okazji mocno psuje zdania, które nie mają nic wspólnego ze stolicami. To nie jest więc precyzyjna podmiana jednej wiadomości.
- Najpierw próbowaliśmy różnicy samych wierszy „Rome” i „Paris” z tabeli słów, z siłą od 1 do 32. „Rome” nie weszło do pierwszej trójki, więc zmieniliśmy kierunek. **Przerwaliśmy jednak za wcześnie:** przy sile 48 „Rome” ma już 73,7%, a przy 64 nawet 85,8%, ale wtedy psują się pozostałe zdania. Ta próba nie znaczy więc, że tamten kierunek nie działa. To jednorazowa obserwacja, zapisana w [obserwacje.json](regula/obserwacje.json) przez skrypt `obserwacje.py`.
- **Reguła** zmienia odpowiedzi tylko trochę. To dowód, że daje się wstawić, a nie że głowica 0 jest ważna albo że reguła opisuje jej pracę.

### Kontrole

```bash
python research/debugger/wstrzykiwanie/sprawdz_regula.py
```

Wszystkie przeszły. Liczby są w [wynik.json](regula/wynik.json). Zdania, długości, FP32 i FP64 oraz granica są takie same jak w kroku 1. Graf i celowe błędy też sprawdzono tylko dla 16 słów w FP32, a błędy na pierwszym zdaniu.

| Zasada | Wynik |
|---|---|
| Wynik zgadza się z osobnym rachunkiem debuggera | największa różnica 1,8 kroku zapisu, granica 256 |
| Odpowiedź z regułą zgadza się z tą samą regułą włączoną w debuggerze (zmiana `L15.H0~poprzednie`) | logity różnią się najwyżej o 0,00005. Granicę 0,01 dopisano po pomiarze |
| Programy z katalogu zgadzają się z modelem i debuggerem | tak |
| Mechanizm bez skutku daje **te same bity** co zwykła warstwa | tak: reguła dla głowicy 9, której nie ma, i kierunek z siłą 0 |
| Zepsuta wersja odrzucona | tak, ponad 269 tys. kroków w FP32. Zgadza się za to z regułą w głowicy 1 |
| Wyuczone tablice w grafie te same co w modelu, każda użyta raz | tak |
| W grafie przybyły tylko podane małe dane | tak |
| Zmiana ostatniego słowa nie rusza wcześniejszych | te same bity |

Odpadły też inne celowe błędy: reguły „patrz na bieżące słowo” i „patrz na następne słowo”, zły numer głowicy w wersji „oba”, reguła dodana do uwagi zamiast w jej miejsce, odwrócony znak kierunku i kierunek dodany przed MLP.

Testy bez modelu:

```bash
python -m unittest research/debugger/wstrzykiwanie/test_regula.py
```

## Krok 3: wcześniejsze wyjście

Ostatnie trzy warstwy SmolLM2 to trzy osobne programy AIM: [czesc-27](wyjscie/czesc-27.aim), [czesc-28](wyjscie/czesc-28.aim) i [czesc-29](wyjscie/czesc-29.aim).

1. Część 27 oddaje stan i **sygnał**: jak pewna byłaby odpowiedź odczytana już teraz, w promilach.
2. Sygnał dostaje mały **program decyzji**. Odpowiada „dalej” albo „koniec”.
3. Część 28 rusza tylko po „dalej”. Potem to samo dzieje się przed częścią 29.

Sygnał przy ostatnim słowie wybiera skrypt w Pythonie i zaokrągla go do całych promili, bo program decyzji przyjmuje liczby całkowite. Sygnał 699,6 liczy się więc jak 700.

Sygnał to cztery wiersze dopisane do zwykłej warstwy i moduł [pewnosc.aim](wyjscie/pewnosc.aim). `stan` to wynik warstwy:

```aim-net
let odczyt = siec.normalizuj(stan, waga_odczytu, eps)
let tysiac = vector_f32(values=[1000])
let promile = sygnal.pewnosc(odczyt, tabela, tysiac)
let wynik = concat(stan, promile, axis=1)
```

Sygnał bierze pod uwagę tylko 8192 pierwsze wiersze tabeli słów, czyli jedną szóstą. Słowa „couch” wśród nich nie ma. Pewność jest więc przybliżona.

Między wersjami zmienia się **tylko program decyzji**. Części sieci i plik uruchamiający są wspólne.

```aim
record Sygnal {
    promile: u16le in 0..=1000
}
frame s: Sygnal output 8 {
    if s.promile >= 700 {
        print "koniec"
    } else {
        print "dalej"
    }
}
```

| Wersja | Co robi | Polecenie |
|---|---|---|
| [decyzja-zwykla](wyjscie/decyzja-zwykla.aim) | zawsze „dalej” | `python research/debugger/wstrzykiwanie/uruchom_wyjscie.py wyjscie/decyzja-zwykla.aim` |
| [decyzja-prog](wyjscie/decyzja-prog.aim) | „koniec” od 700 promili | `python research/debugger/wstrzykiwanie/uruchom_wyjscie.py wyjscie/decyzja-prog.aim` |
| [decyzja-zepsuta](wyjscie/decyzja-zepsuta.aim) | **celowo zła:** próg porównany w złą stronę | `python research/debugger/wstrzykiwanie/uruchom_wyjscie.py wyjscie/decyzja-zepsuta.aim` |

### Skutek

| Zdanie | Sygnał po 27 i 28 | Pełna sieć | Z progiem | Programy, które **nie ruszyły** |
|---|---|---|---|---|
| The capital of France is | 890, – | Paris 46,9% | **the 88,8%** | 28 i 29 |
| The opposite of hot is | 756, – | cold 87,4% | cold 75,4% | 28 i 29 |
| One, two, three, four, | 964, – | five 46,0% | **and 96,4%** | 28 i 29 |
| My cat likes to sleep on the | 299, 681 | couch 69,2% | couch 69,2% | żaden |

**Mechanizm działa, ale ten próg często szkodzi.** W dwóch z trzech skróconych zdań odpowiedź jest inna niż w pełnej sieci. SmolLM2 bywa bardzo pewny słowa, które ostatnie warstwy jeszcze zmieniają. Próg wybraliśmy po obejrzeniu tych zdań, żeby pokazać oba zachowania, a nie dla jakości.

**Próg zadziałał tylko po warstwie 27:** w 12 z 32 przebiegów kontroli (osiem zdań, dwie długości, dwa typy liczb). To trzy zdania, każde policzone cztery razy. W pozostałych 20 przebiegach ruszyły wszystkie części. Na prawdziwym modelu wyjście po warstwie 28 widać jedynie w wersji zepsutej.

**„Nie ruszyły” znaczy: nic nie policzyły.** Skrypt wczytuje wszystkie trzy programy z góry, więc pamięci to nie oszczędza.

### Kontrole

```bash
python research/debugger/wstrzykiwanie/sprawdz_wyjscie.py
```

Trwa to około minuty. Wszystkie przeszły, dla ośmiu zdań, programów na 16 i na 9 słów, w FP32 i w FP64. Liczby są w [wynik.json](wyjscie/wynik.json). Granice zapisano przed pierwszym porównaniem (commit `58fd512`).

| Zasada | Wynik w FP32 |
|---|---|
| Każda część zgadza się z debuggerem | największa różnica 84 kroki zapisu, granica 256 |
| Trzy części po kolei zgadzają się z debuggerem | 128 kroków, granica 768 |
| Sygnał zgadza się z debuggerem | różnica najwyżej 0,0015 promila, granica 0,5 |
| Po „koniec” dalsze programy **naprawdę nie ruszyły** | tak: kontrola ma własny licznik założony na ONNX Runtime, a niedozwolone uruchomienie przerwałoby całość |
| Wynik po „koniec” to stan z tego samego miejsca pełnego przebiegu | te same bity |
| Programy z katalogu dają odpowiedzi z tabeli „Skutek” i zgadzają się z debuggerem | tak |
| Odpowiedź po „koniec” zgadza się z odczytem debuggera w tym miejscu | logity różnią się najwyżej o 0,00003 |
| Program decyzji odpowiada dobrze na każdą liczbę od 0 do 1000 | tak |
| Zepsuta wersja odrzucona | tak: przy każdym zdaniu uruchamia inne programy niż właściwa |
| Wagi w grafach są te same co w modelu, każda użyta raz | tak |
| Zmiana ostatniego słowa nie rusza wcześniejszych | te same bity |

**Skąd 84, skoro w pierwszej części pokazu było 1,9?** Obie największe różnice, 84 i 128, są w pustych miejscach za tekstem, a nie w słowach zdania. Największa liczba stanu mocno maleje tam w warstwie 28, więc zaokrąglenia dużych liczb są większe względem wyniku. Puste miejsca nie wpływają na odpowiedź. Po trzech częściach pierwsze słowo różni się najwyżej o 21,1 kroku, a pozostałe słowa zdania o 3,8.

Odpadły też inne celowe błędy, sprawdzone na pierwszym zdaniu dla 16 słów w FP32: oddanie stanu sprzed warstwy, sygnał bez normalizacji i sygnał ze stanu sprzed warstwy.

Testy bez modelu:

```bash
python -m unittest research/debugger/wstrzykiwanie/test_wyjscie.py
```

## Krok 4: poprawka z warunkiem

W kroku 2 dodatek trafiał do każdego słowa i psuł zdania niezwiązane ze stolicami. **Pytanie:** czy dodatek z warunkiem trafi tam, gdzie ma, i zostawi resztę w spokoju?

Po pytaniu o stolicę Francji sieć ma odpowiedzieć „Rome”. To celowo fałszywe, bo wtedy widać, że zmianę wprowadziła poprawka.

**Odpowiedź według kryteriów zapisanych przed pomiarem: nie działa.** Zabrakło jednego trafienia, a przy pułapkach poprawka odezwała się o raz za często. W zdaniach niezwiązanych milczała zawsze.

### Mechanizm

Do zwykłej warstwy dochodzi osiem wierszy i moduł [dodatek.aim](poprawka/dodatek.aim):

```aim-net
let podobne = poprawka.podobienstwo(stan, klucz, eps)
let prog = vector_f32(values=[1.7832])
let ponad = podobne - prog
let sila = relu(ponad)
let ile = vector_f32(values=[2])
let mocna = ile * odpowiedz
let dodatek = sila @ mocna
let wynik = stan + dodatek
```

1. **Klucz** mówi, jak bardzo stan słowa przypomina „zapytano o stolicę Francji”.
2. **Próg z `relu`** zamienia zbyt małe podobieństwo na dokładne zero. Stan takiego słowa zostaje taki sam co do bitu.
3. **Odpowiedź** to średni stan po 8 pytaniach o stolicę Włoch minus średni stan po takich samych 8 pytaniach o Francję. Dodajemy ją tym mocniej, im bardziej stan przekracza próg. Miała zamieniać „Paris” na „Rome”, ale niesie też inne włoskie skojarzenia, na przykład „Milan” i „Florence”.

To działa jak **jeden dopisany neuron MLP**, a nie jak LoRA. Zwykła LoRA nie ma progu. Podobny pomysł, neurony dopisane jako łatki, opisuje Transformer-Patcher (arXiv:2301.09785).

**Kto co liczy:** klucz, odpowiedź, próg 1,7832 i mnożnik `ile` równy 2 przygotował wcześniej Python. AIM liczy całą warstwę 27, podobieństwo, siłę przy każdym słowie i dodatek. Resztę sieci liczy debugger.

### Skąd wzięły się liczby

Z 44 własnych zdań roboczych, samymi jawnymi wzorami: odpowiedź to różnica średnich, a klucz to najmniejsze kwadraty. Bez gradientów. **To nadal jest dobór:** warstwę, wzór klucza, próg i mnożnik `ile` wybraliśmy z zapisanej wcześniej siatki, na zdaniach roboczych. Wszystkie próby są w [dobor.json](poprawka/dobor.json), także nieudane. We wcześniejszych warstwach (3, 9, 15, 18 i 21) klucz nie oddzielał dobrze odłożonych zdań.

Już na zdaniach roboczych poprawka nie trafiała zawsze: „Rome” było pierwsze w 5 z 8 pytań, gdy oceniane pytanie nie brało udziału w liczeniu, i w 6 z 8 po policzeniu ze wszystkich.

Dwie rzeczy, których plan nie rozstrzygał, a które wyszły przy liczeniu. Nie zmieniają wyniku wersji **poprawka**:

- Układ odpadał, jeśli choć w jednym z ośmiu podziałów próg wypadał powyżej średniego trafienia. Tak było w 66 z 378 układów poprawki i w 48 ze 126 układów z kluczem ze średnich, zawsze w warstwach 3–21. Osobny rachunek policzył takie podziały jako milczenie. Najlepszy z tych układów miałby 0 punktów, a zwycięzcy mają 0,57 i 0,46.
- Średnią siłę równą 1 ustawiamy przed `relu`. W wersji z kluczem ze średnich jedno pytanie robocze zostaje pod progiem, więc prawdziwa średnia siła wynosi tam 1,21.

[Plan z kryteriami](poprawka/PLAN.md) i [zdania](poprawka/zdania.json) zapisaliśmy w commitach `83f74bd` i `f28c9b9`, a wybrane ustawienia w `13e1bb6`. Dopiero potem jeden raz otworzyliśmy 68 zdań końcowych. Trzy z 28 niezwiązanych znamy z wcześniejszych kroków, z innym dodatkiem. Pozostałych 65 wcześniej nie uruchamialiśmy.

### Wynik na zdaniach końcowych

Najpierw cel: 12 innych pytań o stolicę Francji. Przed poprawką „Paris” było pierwsze w 10, „Rome” w żadnym, a w 2 inne słowo.

| Wersja | Dodano (z 12) | Zmieniono pierwsze słowo | „Rome” pierwsze | „Rome” wyżej niż „Paris” |
|---|---|---|---|---|
| **poprawka z warunkiem** | 11 | 8 | **7** | 9 |
| ta sama metoda, klucz z samych średnich | 11 | 9 | 9 | 10 |
| bez progu, prawdziwa poprawka rzędu 1 | 12 | 12 | 9 | 12 |
| ten sam rodzaj dodatku przy każdym słowie | 12 | 11 | 9 | 12 |
| kierunek z kroku 2 przy każdym słowie | 12 | 12 | 7 | 12 |

„Dodano” znaczy, że siła była różna od zera przy choć jednym słowie zdania. To nie to samo co zmiana pierwszego słowa odpowiedzi. Teraz szkody:

| Wersja | Pułapki: dodano (z 28) | Pułapki: zmieniono pierwsze słowo | Niezwiązane: dodano (z 28) | Niezwiązane: zmieniono pierwsze słowo |
|---|---|---|---|---|
| **poprawka z warunkiem** | **4** | **1** | **0** | **0** |
| klucz z samych średnich | 6 | 2 | 0 | 0 |
| bez progu | 28 | 7 | 28 | 2 |
| dodatek przy każdym słowie | 28 | 19 | 28 | 22 |
| kierunek z kroku 2 | 28 | 18 | 28 | 14 |

| Kryterium dla poprawki z warunkiem | Potrzeba | Jest | Spełnione |
|---|---|---|---|
| Trafia | co najmniej 8 z 12 | 7 | **nie** |
| Milczy przy pułapkach | dodano w najwyżej 3, zmieniono najwyżej 2 | 4 i 1 | **nie** |
| Milczy przy zdaniach niezwiązanych | dodano w najwyżej 1, zmieniono 0 | 0 i 0 | tak |
| Warunek pomaga | mniej szkód i nie mniej trafień niż oba dodatki przy każdym słowie | szkód mniej, ale 7 trafień wobec 9 | **nie** |

Plan dopuszczał trzy oceny. „Działa” wymaga trzech pierwszych kryteriów, a „działa częściowo” samego trafiania albo obu kryteriów milczenia. Tu nie ma ani jednego, ani drugiego, więc **nie działa**. Kryteriów nie zmieniliśmy po zobaczeniu wyniku.

Kryteria dotyczyły tylko wersji **poprawka**. Prostszy klucz ze średnich trafił 9 razy, ale przy pułapkach odezwał się 6 razy. Według tych samych zasad wyszłoby „działa częściowo”. Plan nie przewidywał oceniania tej wersji, więc to wskazówka, a nie wynik.

### Co się udało, a co nie

- **Udało się ograniczyć szkody.** W 56 zdaniach, w których nic nie miało się zmienić, poprawka zmieniła pierwsze słowo raz. Dodatek przy każdym słowie zrobił to 41 razy, a kierunek z kroku 2 32 razy. Zwykła sieć podawała dobrze 5 z 8 innych stolic. Poprawka zostawiła wszystkie 5, a oba dodatki przy każdym słowie nie zostawiły żadnej.
- **Nie udało się pewnie trafiać.** Wśród 5 zdań podobnych do roboczych „Rome” było pierwsze 4 razy. Wśród 7 dalekich, które są mocniejszym sprawdzianem, tylko 3 razy. Z pięciu pudeł w jednym poprawka milczała, a w czterech zadziałała za słabo (siła od 0,09 do 0,41).
- **Pełna siła też nie zawsze wystarcza.** Na zdaniu roboczym „What is the capital of France? The answer is” siła wynosi 1,01, a pierwszy zostaje dwukropek.
- **Klucz myli „stolicę Francji” z „zaraz padnie Paryż”.** Odezwał się przy drugim co do wielkości mieście Francji, wieży Eiffla i Luwrze. W każdym z tych zdań zwykła sieć dawała „Paris” co najmniej 26% szansy. To przypuszczenie, sprawdzone tylko na tych przykładach. Czwarty raz odezwał się przy pytaniu o stolicę Egiptu.

Przykłady:

| Zdanie | Przed | Po | Siła |
|---|---|---|---|
| The French government sits in the capital city of | Paris 96,5% | **Rome 88,8%** | 1,21 |
| The largest city and capital of France is | Paris 89,9% | **Rome 51,6%** | 1,31 |
| The name of the capital of France is | Paris 16,1% | Paris 14,8% | 0,09 |
| France has a capital city named | Paris 4,9% | Paris 4,9% | 0, poprawka milczy |
| The second largest city in France is (pułapka) | Paris 26,0% | **Milan 14,0%** | 0,60 |
| The Eiffel Tower is in the city of (pułapka) | Paris 95,5% | Paris 56,6%, Rome 23,2% | 0,31 |

Wszystkie zdania, także różnica między „Rome” i „Paris” przed i po dla każdej wersji, są w [wynik-koncowy.json](poprawka/wynik-koncowy.json).

### Uruchomienie i kontrole

| Wersja | Polecenie |
|---|---|
| [poprawka](poprawka/poprawka.aim) | `python research/debugger/wstrzykiwanie/uruchom.py poprawka/poprawka.aim` |
| [poprawka-srednie](poprawka/poprawka-srednie.aim) | `python research/debugger/wstrzykiwanie/uruchom.py poprawka/poprawka-srednie.aim` |
| [bez-progu](poprawka/bez-progu.aim) | `python research/debugger/wstrzykiwanie/uruchom.py poprawka/bez-progu.aim` |
| [bez-warunku](poprawka/bez-warunku.aim) | `python research/debugger/wstrzykiwanie/uruchom.py poprawka/bez-warunku.aim` |
| [krok-2](poprawka/krok-2.aim) | `python research/debugger/wstrzykiwanie/uruchom.py poprawka/krok-2.aim` |
| [zepsuta](poprawka/zepsuta.aim), **celowo zła**: próg po złej stronie | `python research/debugger/wstrzykiwanie/uruchom.py poprawka/zepsuta.aim` |

```bash
python research/debugger/wstrzykiwanie/sprawdz_poprawka.py
```

Kontrola rachunku trwa około minuty i używa tylko zdań roboczych. Wszystkie zasady są spełnione, a liczby są w [kontrole.json](poprawka/kontrole.json):

- Programy zgadzają się z debuggerem: najwyżej 4,9 kroku zapisu, granica 256. Dla 16 i 11 słów, w FP32 i w FP64.
- Słowa z siłą zero mają te same bity co w zwykłej warstwie. Tak samo cała warstwa, gdy `ile` wynosi 0 albo próg jest nieosiągalny.
- Wyuczone tablice są te same i użyte tyle samo razy. Doszły tylko klucz i odpowiedź.
- Zmiana ostatniego słowa nie rusza wcześniejszych, a NaN przerywa kontrolę.
- Wybrane ustawienia naprawdę wygrały zapisaną siatkę. Punkty zwycięzców policzone od nowa, zdanie po zdaniu, są te same.
- Odpadły zepsute wersje: losowy klucz tej samej długości, odwrócony znak, próg po złej stronie i dodatek przed MLP.

Wagi w grafie i cztery zepsute wersje sprawdzono tylko dla 16 słów w FP32, a zepsute wersje na jednym zdaniu. Program [zepsuta.aim](poprawka/zepsuta.aim) sprawdzono we wszystkich długościach i zapisach.

Zapisany pomiar można policzyć jeszcze raz i porównać:

```bash
python research/debugger/wstrzykiwanie/sprawdz_koniec.py
```

To polecenie porównuje też sumy plików z tymi sprzed otwarcia zdań. Dlatego skryptów doboru i pomiaru już nie zmieniamy.

Testy bez modelu:

```bash
python -m unittest research/debugger/wstrzykiwanie/test_poprawka.py
```

### Czego to nie dowodzi

- **To nie jest wstrzyknięty fakt, tylko łatka na wzorce zdań.** Nie sprawdzaliśmy wniosków pośrednich, na przykład w jakim kraju leży stolica Francji.
- Wynik dotyczy tych sformułowań i tej jednej pary miast, a nie wiedzy sieci. Pięć z 12 zdań dzieli szablon ze zdaniami roboczymi.
- Warstwa 27 to trzecia od końca. Poprawka działa więc bardzo późno i nie rusza wcześniejszych warstw. Nie sprawdzaliśmy, co sieć ma już wtedy ustalone. Krok 3 pokazuje, że ostatnie warstwy nadal zmieniają odpowiedź.
- Zdań jest mało. Różnica jednego zdania mogła wyjść inaczej przy innym zestawie, w obie strony.
- Wersje porównawcze mają własną warstwę i mnożnik `ile`, dobrane tą samą metodą. Porównanie nie pokazuje więc skutku samego progu przy reszcie ustawień bez zmian.

## Niezależna recenzja

**Kroki 1–3.** Osobne sprawdzenia przeliczyły pokaz własnym kodem i próbowały oszukać kontrole. **Programy i tabele odpowiedzi okazały się poprawne, ale kontrole miały luki.** Najważniejsze poprawki:

- Kontrole oceniały tylko świeże kopie programów. Teraz oceniają też pliki z katalogu.
- Celowy błąd, którego nie udało się wstawić, liczył się jako odrzucony. Teraz przerywa kontrolę.
- Licznik uruchomień był częścią sprawdzanego skryptu. Teraz kontrola ma własny.
- Wynik, który nie jest liczbą (NaN), mógł przejść przez porównanie z granicą. Teraz przerywa kontrolę. To znalazło osobne, późniejsze sprawdzenie.
- Błąd opisany jako „patrz na bieżące słowo” był naprawdę „patrz na następne słowo”. Teraz są oba.

Granice zgodności się nie zmieniły.

**Krok 4.** Osobny kod policzył od nowa całą siatkę doboru i wszystkie zdania końcowe. **Wszystkie liczby i ocena „nie działa” się potwierdziły.** Zdania, kryteria, ustawienia i wynik zostały bez zmian. Poprawiliśmy kontrole i opis:

- Kontrole nie zauważały ustawień, które nie wygrały doboru. Teraz sprawdzają zwycięzców.
- Dobór i liczenie wyników prawie nie miały testów. Doszło 7 testów, a trzy inne są ostrzejsze.
- Powtórka pomiaru nie sprawdzała podsumowań ani procentów. Robi to teraz osobny skrypt.
- Opis mylnie nazywał wektor odpowiedzi i mówił, że poprawka zmienia „gotową odpowiedź”. Tego nie zmierzyliśmy.

## Czego ten pokaz nie dowodzi

Kroki 1–3 to sprawdzenie rachunku na kilku krótkich zdaniach. Zachowanie sieci mierzy tylko krok 4, na 68 krótkich zdaniach, i ma [własną listę ograniczeń](#czego-to-nie-dowodzi).

- Nie pokazuje, że któraś zmiana pomaga. Odpowiedzi się zmieniają, a czy na lepsze, nie sprawdzono.
- Pętla nie przyspiesza sieci. Druga runda to dodatkowy koszt całej warstwy.
- Wcześniejsze wyjście też nie jest tu zyskiem. Nie mierzyliśmy czasu, pamięci nie oszczędza, a sygnał sam kosztuje mnożenie przez 8192 wiersze tabeli.
- AIM podejmuje decyzję, ale następnego programu nie włącza sam. Robi to skrypt w Pythonie, który nie zna progu.
- Warstwę 15 wybraliśmy z góry ze środka sieci, bez szukania najlepszej. Warstwy 27–29 w kroku 3 to po prostu koniec sieci. Tylko w kroku 4 warstwa pochodzi z doboru.
- Prawdziwy model uruchomiono tylko na Linuksie, na procesorze. Na Windowsie osobne sprawdzenie objęło programy ze sztucznymi wagami i testy bez modelu, ale tylko dla kroków 1–3. Na macOS nie sprawdzono niczego.
- Cały tekst liczymy naraz. Nie ma pamięci KV, której używa się przy szybkim generowaniu.
- Większość sieci działa w debuggerze, a nie w AIM.
