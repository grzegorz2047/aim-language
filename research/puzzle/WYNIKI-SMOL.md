# Puzzle · Wynik próby na SmolLM2-135M

**Obwód jest, ale jego opis działa w pełni tylko na sztucznych tekstach.** Z siedmiu zapisanych wcześniej warunków pięć jest spełnionych, a dwa nie. SmolLM2 nie zalicza więc próby i według [planu](PLAN.md) nie pobieramy na razie większych modeli.

> Poprawiony opis i nowe pomiary: [druga runda](WYNIKI-SMOL-2.md).

## Co znaleźliśmy

Cztery z 270 głowic tworzą obwód indukcji. Zapis 16/0 oznacza warstwę 16 i głowicę 0, licząc od zera.

| Rola | Głowice | Reguła |
|---|---|---|
| **A, „co było przede mną”** | 16/0 | Patrz na poprzednie słowo. |
| **B, „co było potem”** | 17/3, 18/6, 18/7 | Znajdź wcześniejsze wystąpienia bieżącego słowa i patrz na słowa tuż po nich, na każde po równo. Przy nowym słowie patrz na początek tekstu. |

Głowica 13/1, która wcześniej wyglądała na drugą połowę indukcji, nią nie jest. Na powtórzonych ciągach patrzy głównie na początek tekstu (49%) i na poprzednie słowo (29%). Na słowo po wcześniejszym wystąpieniu prawie wcale.

## Wynik według zamrożonych kryteriów

W nawiasach jest 95-procentowy przedział niepewności. [Dokładne definicje](KRYTERIA.md)

| Kryterium | Wynik | Próg | Ocena |
|---|---|---|---|
| **K0. Model umie zadanie** | Zysk z powtórki 8,97 nata (8,37–9,55) | co najmniej 1 | ✅ |
| **K1. Obwód jest ważny** | Wyłączenie zabiera 60% zysku (58–62%). Szkodzi bardziej niż 100 ze 100 losowych zestawów: 5,36 wobec najwyżej 0,40 nata | co najmniej 20% i 99 ze 100 | ✅ |
| **K2. Klocki są połączone** | Przecięcie A→B daje 144% szkody z wyłączenia B (140–149%). To więcej niż dla wszystkich 8 innych głowic warstwy 16 | co najmniej 50% i 99% prób | ✅ |
| **K3. Dopiero razem tworzą obraz** | Samo A naprawia 23,9% szkody (22,6–**25,3%**), samo B nic | górny koniec najwyżej 25% | ❌ o włos |
| **K4. Opis, powtórzone ciągi** | Wyjaśnia 127% szkody (120–135%), lepszy od trzech kontroli | co najmniej 80% | ✅ |
| **K4. Opis, zwykły tekst** | Wyjaśnia 42% szkody (31–52%), lepszy od trzech kontroli | dolny koniec co najmniej 50% | ❌ |
| **K5. Model się nie zmienił** | Identyczne bity dla 96 z 96 tekstów, 911 milionów porównanych liczb | 100% | ✅ |

**Dlaczego ponad 100%.** Po przecięciu połączenia głowice B kopiują niewłaściwe słowa, co szkodzi bardziej niż ich brak. Z kolei reguły na powtórzonych ciągach przewidują lepiej niż oryginalne głowice, bo nigdy się nie wahają. Wynik 127% oznacza więc, że reguła dobrze wykonuje zadanie, a nie że wiernie odtwarza głowicę.

## Co dokładnie zawodzi

Reguły sprawdziliśmy też osobno. Ten podział nie był kryterium, ale pokazuje źródło problemu.

| Dodatkowy błąd w natach | A według reguły | A wyłączone | B według reguły | B wyłączone |
|---|---:|---:|---:|---:|
| Powtórzone ciągi | 0,084 | 5,493 | **−1,438** | 4,076 |
| Zwykły tekst | 0,003 | 0,178 | **0,145** | 0,097 |

- **Opis A jest bardzo dobry.** Na zwykłym tekście kosztuje tylko 0,003 nata zamiast 0,178.
- **Opis B na zwykłym tekście jest zły.** Szkodzi bardziej niż wyłączenie tych głowic. Całe 42% z tabeli wyżej pochodzi z reguły A.
- **Prawdziwe głowice B wybierają ostrożniej.** Na zwykłym tekście kierują tam, gdzie wskazuje reguła, tylko 29% uwagi (17/3), 27% (18/6) i 6% (18/7). Na powtórzonych ciągach jest to 49%, 78% i 41%.

Możliwe wyjaśnienie: przy częstych słowach, takich jak `the` czy przecinek, samo wcześniejsze wystąpienie to słaba wskazówka. Tego jeszcze nie sprawdziliśmy.

## Opis w AIM

[indukcja.aim](aim/indukcja.aim) zawiera obie reguły bez uczonych wag. Program całego modelu liczy je obok głowic i podaje, jaka część uwagi się z nimi zgadza. Odpowiedź modelu nadal powstaje z wag. Reguły w AIM dały te same wzory co kontrolna wersja w NumPy na wszystkich 96 tekstach.

## Ograniczenia

- Obliczenia wykonano w chmurze na 4 rdzeniach CPU, a nie na laptopie. Szybkości laptopa nie zmierzono. Zgodność co do bitu dotyczy tej maszyny i ONNX Runtime 1.29.0.
- Badaliśmy tylko głowice uwagi. Udziału neuronów MLP nie wykluczamy.
- Obliczenia zgadzają się z Transformers na jednym zdaniu z 20 tokenów. Największa różnica wyniku to 0,00004.
- Raportu Codexa z zamiany głowic nie ma na żadnej gałęzi w GitHubie. Jego liczb nie potwierdziliśmy.
- Teksty końcowe są już zużyte. Poprawiona reguła wymaga nowych.

## Co już wiadomo o większych modelach

Pobraliśmy tylko pliki `config.json`, kod dwóch modeli i licencję LFM3, razem 0,15 MB. Kodu nie uruchamialiśmy.

| Model | Budowa | Znaczenie dla planu |
|---|---|---|
| **LFM3-1.7B** | 13 warstw splotowych i 11 warstw uwagi po 16 głowic | Splot rzeczywiście może pełnić rolę A. Licencja pozwala na badania. Użycie komercyjne jest dozwolone przy rocznych przychodach poniżej 10 mln dolarów. |
| **Nanbeige4.3-3B** | 22 warstwy po 48 głowic, **używane dwa razy** (`num_loops: 2`) | Ta sama głowica działa w dwóch miejscach, więc trzeba badać każde użycie osobno. Czas z planu rośnie około 1,6 raza. |
| **K2 Horizon 3.7B** | 36 warstw po 32 głowice, bez mieszanki ekspertów | Zwykła budowa, podobna do SmolLM2. |

## Co dalej

Proponuję drugą rundę na SmolLM2, zanim pobierzemy cokolwiek dużego. Cel: reguła B, która mówi także, **kiedy** głowica ma zaufać powtórzeniu. Potrzebne będą nowe kryteria i nowe teksty końcowe, na przykład część `train` WikiText-2. Jej pobranie wymaga osobnej zgody.

## Powtórzenie

Potrzebne są pakiety z `requirements.txt` oraz `tokenizers` i `pyarrow`. `MODEL` to katalog z `config.json`, `tokenizer.json` i `model.safetensors`, a `WIKI` to katalog z `validation.parquet` i `test.parquet`. Rewizje i sumy podają [plan](PLAN.md) i [kryteria](KRYTERIA.md).

```sh
python research/puzzle/wybor.py MODEL WIKI wyniki
python research/puzzle/rozbudowa.py MODEL WIKI wyniki/wybor-2.json
python research/puzzle/koniec.py ciągi MODEL WIKI research/puzzle/wyniki/wybor.json wyniki/ciagi.json
python research/puzzle/eksport.py MODEL smol
python aim.py convert smol/smol.onnx --multi -o smol/smol.aim
python research/puzzle/opis.py buduj smol
python research/puzzle/opis.py sprawdz smol MODEL WIKI wyniki/k5.json
```

Pozostałe części `koniec.py` to `tekst`, `losowe-obwody` i `losowe-a`. Surowe liczby są w katalogu [wyniki](wyniki).
