# Puzzle · Plan badania obwodów w małych modelach językowych

Stan: **plan, bez żadnych eksperymentów i bez pobierania modeli.** Metadane modeli odczytano z API Hugging Face 31 grudnia 2026. Punkt odniesienia w AIM: `main` na `f0d2fce`.

## W skrócie

- **Pytanie.** Czy kilka połączonych części modelu tworzy obwód, który da się opisać zrozumiałymi regułami, i czy ten sam obwód jest w różnych modelach?
- **Pierwszy cel.** Obwód „indukcji”: model widział wcześniej `Anna Nowak`, znowu widzi `Anna`, więc podpowiada `Nowak`. Potrzeba do tego co najmniej dwóch współpracujących klocków.
- **Kolejność.** SmolLM2-135M na próbę metody, potem LFM3-1.7B, Nanbeige4.3-3B i K2 Horizon 3.7B.
- **Wynik.** Czytelny opis w AIM dołączony do modelu. Model nadal liczy na swoich wagach, więc jego odpowiedzi nie zmieniają się nawet o bit.
- **Koszt.** SmolLM2: około godziny obliczeń. Trzy większe modele: łącznie 21,9 GB pobierania i orientacyjnie 33–84 godziny pracy laptopa, czyli od kilku do kilkunastu nocy.
- **Hamulec.** Jeśli metoda nie zadziała na SmolLM2, nie pobieramy większych modeli.

Teraz potrzebna jest tylko jedna decyzja: [czy zacząć krok 0 i 1](#decyzje-do-podjęcia).

## 1. Klocek, obwód i opis

| Pojęcie | Znaczenie w tym badaniu |
|---|---|
| **Klocek** | Najmniejsza część, którą wyłączamy osobno: jedna głowica uwagi, jeden neuron MLP albo jeden kanał warstwy splotowej. |
| **Głowica uwagi** | Część, która dla każdego słowa wybiera wcześniejsze słowa i przenosi z nich informację. |
| **Połączenie** | Wynik klocka A trafia do klocka B i zmienia jego działanie. Sama obecność A i B w modelu to za mało. |
| **Obwód** | Mały zestaw połączonych klocków, który razem wykonuje zadanie. Żaden z nich sam go nie wykonuje. |
| **Opis czytelny** | Krótka reguła bez wyuczonych liczb, która przewiduje, na co klocek patrzy, także na nowych tekstach. |

Badamy tylko obwody złożone z najwyżej 6 klocków, po najwyżej 3 w jednej roli. Bez takiego limitu „obwodem” mogłoby zostać pół modelu.

Modele dzielą tekst na tokeny, czyli słowa lub ich kawałki. W tym planie „słowo” oznacza token.

**Co znaczy „dowód na małych przypadkach”.** W matematyce po małych przypadkach potrzebny jest jeszcze krok ogólny. Tutaj trzy zgodne modele dają dobrze sprawdzoną prawidłowość, ale nie dowód dla wszystkich modeli. Namiastką kroku ogólnego będzie prognoza zapisana przed otwarciem ostatniego modelu ([krok 4](#5-kolejność-i-czas)).

## 2. Od czego zaczynamy

Codex zamieniał pojedyncze głowice SmolLM2-135M na stałe wzory. Model ma 30 warstw po 9 głowic. Poniższe wyniki pochodzą z opisu tego zadania. W dokumentach na `main` nie udało się znaleźć tego raportu, więc w kroku 0 trzeba go odszukać i sprawdzić liczby.

| Wynik | Wniosek dla puzzli |
|---|---|
| Każda zamiana pogarszała model. | Opis nie zastępuje wag. Zamiana służy tylko do sprawdzenia, czy opis jest prawdziwy. |
| Tylko głowica 6/8 wygrała z trzema kontrolami. Koszt: +0,0028 nata, około +0,3% perplexity. | Metoda kontroli działa i zostaje. Sama głowica patrzy głównie równomiernie, na pierwsze i na bieżące słowo, więc nie pasuje do indukcji. Posłuży jako przykład klocka spoza obwodu. |
| Głowica 13/1 wypadała lepiej, gdy zamieniano ją tylko przy słowach, które już wystąpiły. | Kandydatka na drugą połowę indukcji. To hipoteza do sprawdzenia. |
| Trzy zamiany razem kosztowały mniej więcej tyle, co suma osobnych. | Wybrano je niezależnie. Teraz szukamy klocków, które od siebie zależą. |

*Nat* to jednostka błędu przewidywania. Im mniej, tym lepiej. *Perplexity* to ten sam błąd w innej skali.

## 3. Jak szukać połączeń tanio, bez GPU

Najpierw tanie wskazówki dla wszystkich klocków, potem drogie testy dla nielicznych.

| Etap | Co robimy | Czego się dowiadujemy | Koszt |
|---|---|---|---|
| 1. Wzorce uwagi | Mierzymy, jaka część uwagi trafia na poprzednie słowo, pierwsze słowo, takie samo słowo i słowo po wcześniejszym powtórzeniu. | Kto może pełnić daną rolę. | Jedno przejście przez model |
| 2. Wpływ na odpowiedź | Sprawdzamy, które słowa klocek bezpośrednio podpowiada (*logit attribution*). | Czy B naprawdę kopiuje. | To samo przejście |
| 3. Zgodność wag | Porównujemy, co A zapisuje, z tym, co B odczytuje. | Które pary warto sprawdzić. To tylko wskazówka. | Bez uruchamiania modelu |
| 4. Wyłączanie | Zastępujemy wynik klocka jego średnią dla danej pozycji (*ablation*). | Czy klocek jest potrzebny. | Część przejścia na klocek |
| 5. Przecięcie połączenia | Podmieniamy tylko to, co B dostaje od A. Reszta zostaje (*path patching*). | Czy A i B są połączone. | Część przejścia na parę |

Etapy 1–3 wybierają kandydatów. O wyniku decydują tylko etapy 4 i 5. Samo „głowica patrzy na poprzednie słowo” nie dowodzi, że model z tego korzysta.

W modelu z 270 głowicami jest ponad 36 tysięcy par. Dlatego sprawdzamy najwyżej 30 klocków i 20 par na model.

**W czym pomaga powtarzalność obliczeń.** Gdy ten sam program na tym samym komputerze daje zawsze te same bity, każda różnica po wyłączeniu klocka pochodzi od tej zmiany. Nie trzeba uśredniać wielu uruchomień. Zostaje jednak przypadkowość doboru tekstów, więc nadal potrzebne są nowe teksty, kontrole i przedziały niepewności. Powtarzalność sprawdzimy, uruchamiając ten sam test dwa razy.

**Jak zmieścić model w około 3 GB wolnej pamięci.** Czytamy z dysku jedną warstwę, liczymy ją dla wszystkich tekstów, zapisujemy wynik i przechodzimy do następnej. Kilka wariantów z wyłączonymi klockami liczymy podczas jednego odczytu. Tabelę słownika czytamy porcjami.

## 4. Jakich obwodów szukamy

### Obwód 1: indukcja

| Rola | Zadanie | Przykład `Anna Nowak … Anna` |
|---|---|---|
| **A, „co było przede mną”** | Przenosi informację o poprzednim słowie. | Przy `Nowak` zapisuje: „przede mną była Anna”. |
| **B, „co było potem”** | Szuka miejsca z notatką o bieżącym słowie i kopiuje stamtąd słowo. | Przy drugim `Anna` znajduje notatkę i podpowiada `Nowak`. |

Pierwszy test to losowe słowa powtórzone dwa razy. Takiego ciągu nie da się zgadnąć ze znajomości języka, więc poprawne przewidywanie drugiej połowy wymaga korzystania z powtórzenia.

W SmolLM2 kandydatów na A szukamy w warstwach przed 13, a 13/1 sprawdzamy jako B razem z innymi głowicami. Głowice tego modelu dzielą odczyt wejścia po trzy, dlatego połączenie testujemy osobno dla głowicy i dla całej trójki.

### Obwód 2, dopiero po pierwszym: „to już było”

Jeden klocek wykrywa, że słowo wystąpiło wcześniej, a późniejszy zmienia przez to szansę jego powtórzenia. Uruchomimy ten test tylko wtedy, gdy obwód 1 zaliczy próbę na SmolLM2. Głowica 13/1 może należeć właśnie tutaj: wtedy patrzyłaby na wcześniejsze `Anna`, a nie na `Nowak`.

### Kiedy obwód w innym modelu jest „ten sam”

Porównujemy **role i połączenie**. Numery warstw, liczba głowic i rodzaj klocka mogą się różnić. We wszystkich modelach obowiązują te same zadania, progi i reguły. Ciągi układamy osobno dla każdego słownika, z całych słów zapisanych jednym tokenem.

| Model | Co może wyglądać inaczej |
|---|---|
| **LFM3** | Warstwa splotowa miesza sąsiednie słowa, więc sama może pełnić rolę A. Sprawdzamy na równych prawach głowice i kanały splotowe. Obwód „splot + głowica” liczy się jako ten sam, jeśli przejdzie te same testy. |
| **Nanbeige i K2 Horizon** | Oba mają własny kod modelu, więc budowę trzeba najpierw odczytać z `config.json` i kodu. Podobieństwo K2 Horizon do Kimi to na razie założenie. Metadane pokazują organizację IFM i zwykłą budowę bez „mieszanki ekspertów” (`num_experts: 0`). |

### Jak wygląda opis w AIM

To szkic reguły dla roli B i tekstu z ośmiu słów. Jako moduł małej sieci z losowymi wagami przeszedł `aim check` i `aim build`. To samo działanie policzone w NumPy wskazało właściwe miejsca na jednym ciągu z powtórzeniami. Szkicu nie porównano jeszcze z żadnym modelem.

```aim-net
# 1 tam, gdzie x jest zerem, i 0 przy każdej innej liczbie całkowitej.
fn jest_zerem(x: [f32; 8, 8], jeden: [f32; 1]) -> [f32; 8, 8] {
    let odleglosc = abs(x)
    let inne = min(odleglosc, jeden)
    let wynik = jeden - inne
    return wynik
}

# Słowo i patrzy na ostatnią pozycję k, przed którą stało to samo słowo co i.
# poprzednie[0, k] to słowo z pozycji k - 1, czyli notatka klocka A.
# numer[i, k] to k + 1 dla 1 <= k <= i i zero dla pozostałych.
fn indukcja(ids: [f32; 1, 8], poprzednie: [f32; 1, 8], numer: [f32; 8, 8], jeden: [f32; 1]) -> [f32; 8, 8] {
    let kolumna = transpose(ids, perm=[1, 0])
    let roznica = kolumna - poprzednie
    let takie_samo = jest_zerem(roznica, jeden)
    let kandydaci = takie_samo * numer
    let ostatni = reducemax(kandydaci, axes=[1], keepdims=1)
    let brakuje = kandydaci - ostatni
    let trafienie = jest_zerem(brakuje, jeden)
    let jest = min(ostatni, jeden)
    let wzor = trafienie * jest
    return wzor
}
```

Opis trafi do osobnego pliku `.aim` obok modelu, razem z listą klocków i wynikiem sprawdzenia. Główny program nadal korzysta z wag. Osobny program kontrolny liczy regułę i porównuje ją z prawdziwym klockiem. Cały model zapisujemy w ten sposób tylko dla SmolLM2, a dla większych wystarczą warstwy z obwodem.

## 5. Kolejność i czas

| Krok | Co powstaje | Praca agenta | Obliczenia na laptopie | Warunek przejścia dalej |
|---|---|---|---|---|
| **0. Przygotowanie** | Narzędzia, pomiar szybkości, zamrożone kryteria i listy tekstów | 1–2 h | kilka minut | Dwa uruchomienia dają te same bity |
| **1. SmolLM2-135M** | Pełna próba obwodu 1 i opis w AIM | 1–2 h | 0,5–1 h | Spełnione kryteria K0–K5 |
| **2. LFM3-1.7B** | Test, czy splot może pełnić rolę klocka A | 1–2 h | 5–13 h | Zapisany wynik, także negatywny |
| **3. Nanbeige4.3-3B** | Trzeci przypadek i prognoza dla K2 Horizon | 1–2 h | 13–32 h | Prognoza zapisana przed pobraniem K2 |
| **4. K2 Horizon 3.7B** | Sprawdzenie prognozy | 1–2 h | 15–39 h | Zapisany wynik |
| **5. Podsumowanie** | Raport i opisy obwodów | do 1 h | kilka minut | Twoja decyzja, co dalej |

LFM3 jest drugi, bo jest najmniejszy i najbardziej różni się budową. Szybko pokaże, czy porównywanie ról ma sens.

**Skąd te godziny.** Zakładamy 50 miliardów działań na sekundę i około 275 tysięcy przeliczonych słów na model, łącznie ze wszystkimi wariantami i kontrolami. Dolna granica wynika z tego rachunku, a górna dodaje 2,5-krotny zapas. To szacunek, nie pomiar. Krok 0 zmierzy prawdziwą szybkość. Jeśli kod modelu używa tych samych warstw wielokrotnie, czas wzrośnie. Praca agenta to też szacunek, bez czekania na zgody i pobieranie.

Obliczenia można dzielić na noce, bo wynik każdej warstwy zostaje na dysku. Po krokach 1, 2 i 3 dostaniesz krótki raport i decydujesz o następnym pobraniu.

## 6. Kryteria zapisane przed pomiarem

Progi poniżej są propozycją. W kroku 0 zamrozimy je w osobnym commicie. Później ich nie zmieniamy, a dodatkowe pomysły opisujemy jako nowe hipotezy.

**Teksty**

| Zestaw | Do wyboru klocków | Do końcowego sprawdzenia |
|---|---|---|
| Powtórzone losowe słowa | 32 ciągi po 64 słowa | 32 nowe ciągi, inne ziarno losowania |
| Zwykły tekst | 32 fragmenty z części `validation` WikiText-2 | 64 fragmenty po 256 słów z części `test` |

Końcowy zestaw otwieramy raz na model, po zapisaniu wybranych klocków i reguł. Modele mogły widzieć te artykuły podczas nauki. Dla nas są nowe w tym sensie, że nie służyły do wyboru obwodu.

**Miary**

- **Zysk z powtórki:** o ile mniejszy jest błąd w drugiej połowie ciągu niż w pierwszej.
- **Szkoda:** o ile rośnie błąd po wyłączeniu klocków.
- **Wyjaśniona część:** ile szkody znika, gdy zamiast wyłączać klocki, każemy im patrzeć według reguły. 100% oznacza, że reguła działa jak oryginał, a 0% że nie jest lepsza od wyłączenia. Reguła zastępuje tylko wybór miejsca. To, co klocek stamtąd przenosi, nadal liczą wagi.

| Kryterium | Próg |
|---|---|
| **K0. Model umie zadanie** | Zysk z powtórki wynosi co najmniej 1 nat na słowo. |
| **K1. Obwód jest ważny** | Jego wyłączenie zabiera co najmniej 20% zysku z powtórki. Szkoda jest większa niż w co najmniej 99 ze 100 losowych zestawów z tych samych warstw. |
| **K2. Klocki są połączone** | Przecięcie samego połączenia A→B daje co najmniej 50% szkody z wyłączenia B i więcej niż w co najmniej 99 ze 100 prób z losowym A. |
| **K3. Dopiero razem tworzą obraz** | Po wyłączeniu obwodu przywrócenie samego A albo samego B naprawia najwyżej 25% szkody. |
| **K4. Opis jest prawdziwy** | Reguły wyjaśniają co najmniej 80% szkody na powtórzonych ciągach i 50% na zwykłym tekście przy słowach, które już wystąpiły. Są lepsze od trzech kontroli: zera, średniej dla pozycji i cudzego wzoru. |
| **K5. Model się nie zmienił** | Po dołączeniu opisu 100% sprawdzonych wyników ma te same bity. Dla większych modeli dotyczy to zapisanych warstw. |

Dla K0–K4 liczy się mniej korzystny koniec 95-procentowego przedziału niepewności. Liczymy go przez wielokrotne losowanie ciągów i całych artykułów. Losowe zestawy mają tyle samo klocków tego samego rodzaju. Jeśli w danych warstwach jest za mało różnych zestawów, sprawdzamy wszystkie i podajemy ich liczbę. Gdy na zwykłym tekście szkoda jest mniejsza niż 0,01 nata, tę część K4 oznaczamy jako „nierozstrzygnięte”.

**Jak odczytamy wynik**

| Wynik | Wniosek |
|---|---|
| K0–K4 w trzech większych modelach | Ten sam obwód działa w trzech różnych modelach. Można planować szersze badanie. |
| K0–K4 w dwóch | Częściowe potwierdzenie. Opisujemy, gdzie reguła zawodzi. |
| K0–K4 w jednym lub żadnym | Brak podstaw do uogólnienia. |
| K0–K3 spełnione, K4 nie | Obwód istnieje, ale nie umiemy go jeszcze prosto opisać. |

Prognoza dla K2 Horizon obejmie rodzaj klocków, ich przybliżone położenie w modelu i oczekiwaną wyjaśnioną część. Trafność prognozy podamy osobno.

## 7. Dane, licencje i pobieranie

**Przy pisaniu planu nie pobrano żadnego pliku modelu.** Pobranie każdego modelu wymaga osobnej zgody. 1 GB oznacza miliard bajtów.

| Model i przypięta rewizja | Liczby w modelu | Oryginalne wagi | Licencja według API |
|---|---:|---:|---|
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) `12fd25f77366fa6b3b4b768ec3050bf629380bac` | 0,135 mld | 0,27 GB | Apache 2.0 |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/7cc1515f8f952461f4b2a4da1ffdeb4df4e4727a) `7cc1515f8f952461f4b2a4da1ffdeb4df4e4727a` | 1,73 mld | 3,46 GB | Własna: `lfm1.0` |
| [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) `1839e48bbb22c1991b1b7ff53122a26d981fc82d` | 4,17 mld | 8,34 GB | Apache 2.0 |
| [K2-Horizon-3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B/tree/be17816c7c029f94a87ffd45602019cc1dfc750c) `be17816c7c029f94a87ffd45602019cc1dfc750c` | 5,06 mld | 10,12 GB | Apache 2.0 |

- Wszystkie oryginalne wagi są w formacie safetensors BF16. Repozytoria nie wymagają zgody autorów na dostęp.
- SmolLM2 w tej rewizji był już używany w projekcie na laptopie. Najpierw sprawdzimy, czy plik nadal tam jest. W repozytorium AIM go nie ma.
- Nazwy „3B” i „3.7B” są mniejsze niż pełna liczba wag. W K2 Horizon ostatni plik ma 2,78 GB, prawdopodobnie głównie na tabele słownika.
- Repozytorium LFM3 zmieniono 31 grudnia 2026. Dlatego używamy pełnego numeru rewizji zamiast „najnowszej wersji”.
- Przed pobraniem LFM3 trzeba przeczytać plik `LICENSE` (10,6 KB), zwłaszcza zasady użycia komercyjnego i publikowania części modelu. Do AIM proponuję dodawać opisy i wyniki, bez wag.

### Który format wybrać

| Model | safetensors | ONNX | GGUF |
|---|---|---|---|
| SmolLM2 | BF16, 0,27 GB | FP32, 0,54 GB | Nie sprawdzano, niepotrzebny |
| LFM3 | BF16, 3,46 GB | [Oficjalny](https://huggingface.co/LiquidAI/LFM3-1.7B-ONNX): FP32 7,18 GB, FP16 3,59 GB, wersje skompresowane od 1,38 GB | [Oficjalny](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF): BF16 3,47 GB, Q8 1,85 GB, Q4_K_M 1,10 GB |
| Nanbeige | BF16, 8,34 GB | Znaleziono tylko [wersję innej osoby](https://huggingface.co/lucasgelfond/Nanbeige4.3-3B-ONNX), Q4, 2,35 GB | [Oficjalny](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF): BF16 8,34 GB, Q8 4,43 GB, Q4_K_M 2,79 GB |
| K2 Horizon | BF16, 10,12 GB | Nie znaleziono | [Oficjalny](https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF): BF16 10,13 GB, Q8 5,39 GB, Q4_K_M 3,16 GB |

**Wybór: safetensors.** Zawiera oryginalne wagi i pozwala czytać je po kawałku. Wersje Q4 i Q8 mają zmienione liczby, więc nie nadają się do sprawdzania zgodności co do bitu.

### Czy laptop wystarczy

| Model | Cały w pamięci, BF16 / FP32 | Przy około 3 GB wolnych |
|---|---:|---|
| SmolLM2 | 0,27 / 0,54 GB | Mieści się w całości |
| LFM3 | 3,46 / 6,91 GB | Warstwa po warstwie |
| Nanbeige | 8,34 / 16,68 GB | Warstwa po warstwie |
| K2 Horizon | 10,12 / 20,23 GB | Warstwa po warstwie, orientacyjnie 0,42 GB FP32 na warstwę |

Wartość dla warstwy K2 Horizon wynika z rozmiarów plików i wymaga potwierdzenia. Celem jest zużycie do 2 GB pamięci. Jeśli krok 0 pokaże więcej, zmniejszamy porcje tekstu.

Trzy większe modele zajmą razem 21,9 GB. Na wyniki pośrednie potrzeba dodatkowego miejsca, dlatego proponuję zarezerwować 40 GB. Można też trzymać na dysku jeden duży model naraz.

### Małe pliki

| Pliki | Rozmiar | Kiedy |
|---|---:|---|
| `config.json`, licencja, opis i kod trzech modeli | poniżej 1 MB | krok 0 |
| `tokenizer.json` trzech modeli | 57 MB | razem z wagami danego modelu |
| [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3), części `validation` i `test`, rewizja `b08601e04326c79dfdd32d625aee71d232d685c3` | 1,4 MB | krok 1, licencje CC BY-SA 3.0 i GFDL |

Losowe ciągi tworzymy lokalnie. Po pobraniu sprawdzamy sumę SHA-256 każdego pliku wag z wartością podaną przez API.

## 8. Co może się nie udać

| Ryzyko | Co wtedy |
|---|---|
| **Model ma klocki zapasowe.** Po wyłączeniu jednego inny przejmuje zadanie. | Sprawdzamy zestawy do 6 klocków. Jeśli to nie wystarcza, obwód jest zbyt rozproszony na prosty opis i to też jest wynik. |
| **Klocek pełni kilka funkcji.** Reguła opisuje tylko jedną. | Podajemy wyjaśnioną część i miejsca, w których reguła zawodzi. |
| **Losowe powtórki to nie zwykły język.** | K4 wymaga także zwykłego tekstu. |
| **Przy wielu próbach coś wygra przypadkiem.** | Limit kandydatów, 100 losowych zestawów i osobne teksty końcowe. |
| **Nasza wersja modelu zawiera błąd.** | Przed badaniem porównujemy wyniki z oficjalnym kodem na krótkim tekście. Bez zgodności nie idziemy dalej. |
| **Kod dołączony do Nanbeige i K2 Horizon jest obcy.** | Najpierw go czytamy. Porównanie uruchamiamy osobno, bez dostępu do sieci i prywatnych plików. |
| **Laptop okaże się za wolny.** | Zmniejszamy zakres przed pomiarem albo kończymy na LFM3. Po obejrzeniu wyników zakresu nie zmieniamy. |
| **Inny komputer da inne bity.** | Zgodność co do bitu deklarujemy tylko dla sprawdzonego komputera i wersji programów. |

**Pomysł upadnie**, jeśli obwody okażą się dużo większe niż 6 klocków, losowe zestawy będą równie ważne albo reguły zadziałają tylko w jednym modelu. Indukcja jest dobrze znanym i prostym przypadkiem. Sukces nie oznacza więc, że równie łatwo opiszemy wiedzę o świecie czy rozumowanie.

Nawet pełny sukces nie przyspieszy modelu ani go nie zmniejszy. Zyskujemy sprawdzony opis tego, jak działa jego fragment.

## Decyzje do podjęcia

Każda zgoda jest osobna. Teraz potrzebna jest tylko pierwsza.

1. **Teraz:** krok 0 i 1. Obejmują małe pliki opisowe (poniżej 1 MB), WikiText-2 (1,4 MB) i SmolLM2, jeśli nie ma go już na laptopie (0,27 GB).
2. **Po wyniku SmolLM2:** LFM3-1.7B, 3,46 GB i słownik.
3. **Po wyniku LFM3:** Nanbeige4.3-3B, 8,34 GB i słownik.
4. **Po zapisaniu prognozy:** K2 Horizon 3.7B, 10,12 GB i słownik.

Plan i późniejsze wyniki pozostają na osobnej gałęzi. Nic nie trafi do `main` bez Twojej zgody. Trwająca ocena raportu o powtarzających się blokach ONNX jest osobnym badaniem i ten plan jej nie dotyka.
