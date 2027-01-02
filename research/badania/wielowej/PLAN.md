# Plan: sieci z kilkoma wejściami i wyjściami w `net`

Stan: plan po trzech niezależnych ocenach, bez kodu i bez PR. Podstawa: `main` e7fd640. Data: 1 stycznia 2027.

## 1. W skrócie

Dziś `net` przyjmuje sieć z jednym wejściem i jednym wyjściem. Proponuję dwa osobne etapy:

1. **Kilka wyjść.** Wejście dalej jest jedno, więc próby zostają takie same jak dziś. Od razu powinny przejść 3 kolejne sieci z laboratorium.
2. **Kilka wejść.** Tu trzeba też ustalić nowe próby, format własnych danych i sposób uruchamiania.

Dla sieci z jednym wejściem i jednym wyjściem nic się nie zmienia: ten sam kod AIM, te same pliki i raporty, bajt po bajcie.

**Czego to nie da.** Żaden z 15 sprawdzonych modeli językowych nie przejdzie od samej tej zmiany. W 14 są działania Microsoftu. Piętnasty, bloom, ma inne działania, których `net` nie zna.

## 2. Co pokazują prawdziwe sieci

Obejrzałem 24 grafy z dysku, bez wag i uruchamiania (`porty.py`, `porty.json`).

| | 9 małych sieci z laboratorium | 15 modeli językowych |
|---|---|---|
| Wejścia | zawsze 1 | od 2 do 99 |
| Wyjścia | 6 sieci ma 1, pozostałe mają 3, 3 i 4 | od 21 do 97 |
| Typ wejść | f32 | bloom: samo i64; pozostałe: i64 i liczby ułamkowe |

- **Porty często wyglądają tak samo.** W modelach językowych większość wejść i wyjść ma taki sam typ i kształt jak jakieś inne. W małych trafia się to raz: `npc_nlg` ma dwa wyjścia `[1, 5]`. Sam kształt nie wykryje więc zamiany miejsc.
- **Wyjście bywa użyte dalej w sieci.** Tak jest w 3 modelach: bloom, falcon i granite.
- **Nazwy często nie pasują do AIM**, np. `present.0.key`. Konwerter zmienia dziś taką nazwę i o tym ostrzega.
- **Wejście podane wprost jako wyjście trafiło się raz**, w tekstowej części Qwen3.5. To stan, który sieć przekazuje bez zmian.
- **Nie wystąpiły:** to samo wyjście dwa razy i waga jako wyjście.

## 3. Zapis

Proponuję zapis, którego `net multi` używa już dla kilku wyjść:

```
net krok(slowo: [f32; 1, 64], pamiec: [f32; 1, 512]) -> ([f32; 1, 64], [f32; 1, 512]) {
    ...
    return (wynik, pamiec2)
}
```

- W starszym planie (`claude-braki`) nazwy wyjść stały przy typach. Wycofuję to. Nazwa wyjścia i dziś pochodzi z `return`.
- Jedno wyjście zapisujemy jak dotąd, bez nawiasów. `net multi` wymaga ich także wtedy i to się nie zmienia. Zwykły `net` odmówi nawiasów przy jednym wyjściu i podpowie poprawny zapis.
- Kolejność wejść i wyjść jest taka jak w pliku ONNX.
- `fn` i gałęzie `if` nadal dają jeden wynik. Działania z kilkoma wynikami, np. `Split`, to osobna, późniejsza zmiana.
- Starszy AIM odmówi takiego programu błędem składni. Stare programy działają w nowym.

## 4. Etap 1: kilka wyjść

### Jak porównujemy

- Każde wyjście jest porównywane osobno, co do bitu. Sieć jest zgodna, gdy zgodne są wszystkie.
- Zwykłe wykonanie liczy wszystkie wyjścia w jednej sesji, na całej sieci. Nie wolno dzielić jej na osobne sieci, po jednej na wyjście. ONNX Runtime optymalizowałby wtedy inny graf niż ten, którego użyje aplikacja.
- Pierwsza różnica podaje numer i nazwę wyjścia.
- Liczniki klas są osobne dla każdego wyjścia, które wygląda jak klasyfikator.

### Wyjście, które się nie zmienia

Są dwa różne przypadki:

- **Zależy od danych, ale we wszystkich próbach wyszło takie samo.** Wynik sprawdzenia jest nierozstrzygnięty, tak jak dziś. Raport podaje nazwę tego wyjścia. Nie wystarczy, że zmieniają się pozostałe.
- **Nie prowadzi do niego żadne wejście**, np. tabela pozycji przepuszczona przez `Identity`. Takie wyjście nie zmieni się nigdy, więc dzisiejsza zasada zablokowałaby dobrą sieć na zawsze. Przyjmujemy je, gdy zgadza się budowa, wagi i wartość, a inne wyjście zależy od danych. Raport je wymienia.

### Zamienione nazwy

Dziś porównanie działa według kolejności, a zmiana nazwy portu daje tylko ostrzeżenie. Przy kilku portach to za mało. Program mógłby dobrze liczyć, ale mieć zamienione nazwy dwóch wyjść. Aplikacja, która czyta wyniki po nazwie, dostałaby złe liczby.

Zasada:

1. Dla każdej pozycji znamy dwie dobre nazwy: oryginalną i tę, którą nadałby konwerter, np. `present.0.key` i `present_0_key`.
2. Jeśli program używa na tej pozycji nazwy należącej do innego portu, to jest **błąd** i kod wyjścia 1.
3. Całkiem nowa nazwa zostaje ostrzeżeniem.
4. Wejścia porównujemy tylko z wejściami, a wyjścia z wyjściami. Przy jednym wejściu i wyjściu zasada nigdy więc nie zadziała i nic się nie zmienia.

Sama nazwa oryginalna nie wystarczy. Recenzent zamienił `present_0_key` z innym portem i pierwsza wersja tej zasady tego nie wykryła.

### Co zmienić

| Plik | Zmiana |
|---|---|
| `syntax.py` | `Net` ma listę wyjść, a czytanie i zapis znają nawiasy |
| `build.py` | szukanie zbędnych działań startuje od wszystkich wyjść; typ każdego wyjścia jest ustalany od nowa; odmowy z rozdziału 6 są w `check_frame`, przez które przechodzą pliki ONNX i programy AIM |
| `branches.py` | odmowa, gdy warunek `if` jest też wyjściem sieci |
| `convert.py` | nazwy wszystkich wyjść są zajęte od początku; `_weight_usage` liczy wagi od wszystkich wyjść |
| `discover.py` | każde wyjście jest potrzebne do końca sieci, więc nie może zniknąć w środku `fn` |
| `memory.py` | pamięć każdego wyjścia liczy się do końca obliczeń |
| `verify.py` | osobne liczniki dla każdego wyjścia, także przy `if`; `_finals` zwraca listę dla każdej próby; `_batch_size` liczy cztery kopie każdego wyjścia |
| `origin.py`, `sizes.py` | `--dim` śledzi zależności od wszystkich wyjść, ustala ich wymiary i porównuje każde |
| `cli.py` | `run`, `inspect`, raport, ostrzeżenia i kod wyjścia |

Do tego dokumentacja: `docs/onnx-net-23.md` oraz `docs/aim-25.md` z wersją angielską.

## 5. Etap 2: kilka wejść

### Próby automatyczne

Dziś AIM ma 16 stałych prób dla jednego wejścia. Nie wystarczy podać ich wszystkim wejściom naraz. Sprawdziłem to na sieciach `x - h` i `h - x`: gdy oba wejścia dostają te same liczby, zamiany nie widać w żadnej z 16 prób.

Proponuję:

- prób nadal jest 16, więc koszt i limity się nie zmieniają;
- pierwsze wejście dostaje dokładnie dzisiejsze liczby;
- każde następne dostaje ciąg z innym ziarnem i przesuniętą kolejnością wzorów;
- każde dwa wejścia o tym samym typie i kształcie różnią się w co najmniej jednej próbie. Wyjątkiem są tak małe wejścia, że brakuje różnych wartości.

Nie można obiecać, że różnią się w każdej próbie. Przy `bool` wzory szybko się powtarzają, a przy więcej niż 16 wejściach zaczyna brakować przesunięć.

**Próby nie są dowodem.** Główną ochroną przed zamianą zostaje porównanie budowy sieci, które już dziś numeruje wejścia według pozycji. Od których wejść zależy każde wyjście, raport odczyta z grafu, a nie z prób.

### Kiedy próby automatyczne nie pasują

Jedna próba z błędem lub NaN przerywa dziś całe sprawdzenie. Przy kilku wejściach zdarzy się to częściej. Oto wyniki z małych sztucznych sieci. Zmieniało się w nich tylko jedno wejście:

| Przypadek | Udane próby z 16 |
|---|---|
| dzielenie przez to wejście, 3 liczby | 14 |
| to samo dzielenie, 512 liczb | 8 |
| maska `bool` przed Softmax, 3 liczby | 13 |
| numery słów przy słowniku na 100 pozycji | 11 |

Nie proponuję po cichu pomijać takich prób, bo zgodność opierałaby się na mniejszej liczbie prób, niż widać. Odmowa ma podać numer próby i odesłać do `--cases`. Z własnymi danymi próby automatyczne i tak są wyłączone.

### Własne dane i uruchamianie

- `--cases slowo=slowo.npy --cases pamiec=pamiec.npy`, po jednym pliku na wejście. Każdy plik ma tyle samo przypadków. Obowiązuje nazwa z oryginalnego modelu, tak jak w `--dim`.
- Brak wejścia, nieznana nazwa i nazwa podana dwa razy to błąd. Dziś druga opcja `--cases` po cichu zastępuje pierwszą. To trzeba zmienić w `aim.py`.
- Przy jednym wejściu cały tekst jest ścieżką, także gdy ma w środku `=`. Tak działa to dziś.
- Nie proponuję archiwum `.npz`. Czytnik celowo odrzuca archiwa, żeby znać rozmiar danych przed zajęciem pamięci.
- `aim run --tensor` przyjmuje obiekt JSON: `{"slowo": [[...]], "pamiec": [[...]]}`. Tu obowiązują nazwy z uruchamianego pliku. Przy kilku wyjściach wynik też jest obiektem z nazwami.

### `--dim`

- Jeden wymiar o danej nazwie ustawia się we wszystkich wejściach, np. `--dim batch=1`. Wymiar bez nazwy podaje się jak dziś: `wejscie:numer`.
- Klucze sprawdzamy dla wszystkich wejść razem. Nieznana nazwa to taka, której nie ma żadne wejście. Klucz pasujący do nazwy wymiaru i do zapisu `wejscie:numer` to błąd.
- Wejście bez wpływu na wynik zostaje w programie, a raport je wymienia. Dotyczy to wejść zbędnych już w oryginale i takich, które służyły tylko do odczytania rozmiaru. ONNX Runtime i tak wymaga podania każdego wejścia.

### Co zmienić

| Plik | Zmiana |
|---|---|
| `origin.py` | **najważniejsze:** `_from_sizes` traktuje dziś jako dane tylko pierwsze wejście. Wartość z drugiego wejścia uznałby za zależną od samego rozmiaru, więc kontrola `--dim` przestałaby je chronić |
| `sizes.py` | typy, wymiary i przywracanie oryginału dla każdego wejścia |
| `syntax.py`, `build.py`, `convert.py` | lista wejść i ich nazw |
| `verify.py` | próby, własne dane, skrót próby ze wszystkich wejść |
| `memory.py` | wszystkie wejścia są w pamięci naraz |
| `cli.py`, `aim.py` | `--cases`, `run`, `inspect`, raport |

## 6. Czego odmawiamy

| Przypadek | Powód | Etap |
|---|---|---|
| wejście podane wprost jako wyjście | nie ma działania, które AIM mógłby zapisać | 1 |
| to samo wyjście dwa razy | jedna nazwa oznaczałaby dwa wyniki | 1 |
| waga podana wprost jako wyjście | nie ma działania, które AIM mógłby zapisać | 1 |
| warunek `if` podany też jako wyjście | w kodzie AIM warunek nie ma nazwy | 1 |
| po użyciu `--dim` wyjście zależy tylko od rozmiaru | tak jak dziś przy jednym wyjściu | 1 |
| więcej niż 256 wyjść albo wejść | limit chroni przed złośliwym plikiem; największa sieć na liście ma 99 wejść | 1 i 2 |

Cztery pierwsze przypadki działają w ONNX Runtime, więc potrzebny jest jasny komunikat. Pierwszy warto kiedyś dopuścić, bo sieci z pamięcią czasem przekazują stan bez zmian. Qwen3.5 i tak zatrzymują dziś inne przeszkody.

## 7. Raport JSON

Przy jednym wejściu i wyjściu nie zmienia się nic. Przy kilku portach stare pole znika, a zastępuje je lista z nazwami. Program, który czyta stary raport, zgłosi wtedy brak pola, a nie uzna sieci za sprawdzoną na podstawie jednego wyjścia.

| Dziś | Przy kilku portach |
|---|---|
| `input`, `output`, także w `inspect` i `run` | `inputs`, `outputs` |
| `verification.final`, `constant_reference`, `classes_checked`, `class_mismatches` | `verification.finals`, po jednym wpisie na wyjście |
| `original.final`, `original.untouched` przy `--dim` | `original.finals`, a w `untouched` osobny wpis na wyjście |
| `renamed_ports`, opisy portów w `missing_metadata` | wpisy z pozycją i nazwą portu |
| `cases_sha256` | skrót dla każdego wejścia |
| – | `swapped_ports`, `independent_outputs`, `unused_inputs` |

## 8. Testy, które rozstrzygają

Kryteria ustalamy przed napisaniem kodu. Każdy etap musi spełnić wszystkie swoje punkty.

**Oba etapy**

1. Obecne testy przechodzą bez zmiany oczekiwanych wyników. Jest jeden wyjątek: `test_input_and_output_cannot_be_silently_discarded`. Wymaga dziś odmowy dokładnie tych sieci, które mamy przyjąć. Testy, które wołają wewnętrzne funkcje, mogą zmienić tylko sposób wywołania. Ich lista trafia do opisu PR.
2. Przy jednym wejściu i wyjściu wszystko jest identyczne bajt po bajcie. Sprawdza to `research/ram-kompilacja/zgodnosc.py`, rozszerzony o `verify --json`, `inspect --json` i `run --json`.
3. Losowe sieci: każda przyjęta daje te same bity na wszystkich wyjściach dla 240 losowych danych.

**Etap 1**

4. Przechodzą `npc_brain`, `npc_nlg` i `chat_pragmatics` (ostatnia z `--dim features:0=1`).
5. Wykryte są celowe błędy: zmiana tylko w ostatnim wyjściu, zamiana dwóch wyjść o tym samym kształcie i jedno wyjście stałe mimo zależności od danych.
6. Wykryte są zamienione nazwy: dwie i trzy naraz, nazwy z kropkami oraz nazwy, które po poprawieniu byłyby takie same, np. `a.b` i `a/b`.
7. Wyjście użyte dalej w sieci pozostaje dostępne, także gdy leży w powtarzającym się fragmencie, z którego powstaje `fn`.
8. Działają: wynik `if` jako jedno z wyjść, wyjścia różnych typów i wyjście niezależne od danych. Waga używana tylko przez drugie wyjście jest poprawnie policzona w raporcie.
9. Każda odmowa etapu 1 z rozdziału 6 ma test i zrozumiały komunikat.

**Etap 2**

10. Zamianę dwóch takich samych wejść wykrywa porównanie budowy i osobno same próby.
11. Test dla `bool`, `u8`, `i64` i `f32` oraz dla 99 wejść potwierdza, że każde dwa takie same wejścia różnią się w co najmniej jednej próbie.
12. Działają wejścia i64, `bool` i f32 w jednej sieci, z własnymi danymi z kilku plików. Złe użycie `--cases` ma jasny komunikat.
13. Kontrola `--dim` sama odrzuca wersję, w której wartość zależną od drugiego wejścia zastąpiono stałą.
14. Działa sieć z dwiema pamięciami o tym samym kształcie i różnych wagach: 20 kroków daje te same bity co oryginał. Dwie próby kontrolne muszą dać inny wynik: z zamienionymi pamięciami i z pamięcią zerowaną w każdym kroku.

## 9. Kolejność i wielkość

| Krok | Wielkość | Zależy od |
|---|---|---|
| Etap 1, osobny PR | średnia: dziesięć plików kodu, najwięcej w `verify.py` | – |
| Etap 2, osobny PR | duża: próby, `--cases`, `aim run`, `--dim` | etapu 1 |
| `Split` i inne działania z kilkoma wynikami | osobny plan | etapu 1 |

Jeden wspólny PR odradzam. Samo `--dim` wymagało trzech rund poprawek, a tu zmienia się więcej miejsc naraz.

## 10. Poza zakresem

- pętle i zmienna długość wewnątrz jednej sieci,
- działania Microsoftu i wagi 4-bitowe w `net`,
- `fn` i gałęzie `if` z kilkoma wynikami,
- zmiany w `net multi`.

## 11. Do decyzji

1. **Zapis wyjść.** Proponuję zapis z `net multi`.
2. **Wejście bez wpływu na wynik.** Proponuję przyjąć i wymienić w raporcie.
3. **Nieudana próba automatyczna.** Proponuję odmowę z odesłaniem do `--cases`, bez pomijania prób.
4. **Wejście podane wprost jako wyjście.** Proponuję na razie odmowę.
