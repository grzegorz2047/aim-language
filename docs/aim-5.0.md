# AIM 5.0 • Podziel pracę i sprawdź termin

Masz dwie identyczne drukarki i pięć zamówień. Wydruk zajmie odpowiednio 3, 3, 2, 2 i 2 minuty. Wszystkie prace można rozpocząć od razu. Czy zdążysz w sześć minut?

W katalogu projektu po [instalacji](cli.md) uruchom gotowy [model ONNX](../examples/planning/shop.onnx).

```sh
python aim.py run examples/planning/shop.onnx --jobs 3 3 2 2 2 --deadline 6
```

```text
OPTIMAL (REPAIR)
A · 6 min · zlecenia 3, 4, 5
B · 6 min · zlecenia 1, 2
Czas 6 min · maska 28
```

Na pierwszej drukarce wykonaj trzy prace po 2 minuty, na drugiej dwie po 3 minuty. Krótszy czas jest niemożliwy, bo suma wynosi 12 minut. Słowo `REPAIR` oznacza, że wystarczyła jedna poprawka prostego przydziału. Aby wydrukować harmonogram, dodaj `--json` i wklej wynik do [podglądu offline](../examples/planning/view.html). [Instrukcja podglądu](widok-planu.md) wyjaśnia numerację i sposób wczytywania z pliku.

## 4.1 • Co opisuje źródło

[shop.aim](../examples/planning/shop.aim) jest kompletnym programem dla dwóch stanowisk. Trzy pierwsze deklaracje wyznaczają obsługiwany w tej wersji rodzaj zadania. `jobs 24` oznacza pojemność rekordu.

```text
plan shop {
    jobs 24
    machines 2
    minimize makespan
    mode exact
    workspace 3061
    proposer from "proposer.safetensors"
}
```

```sh
python aim.py check examples/planning/shop.aim
python aim.py build examples/planning/shop.aim --target plan
python aim.py inspect examples/planning/shop.onnx --json
python aim.py verify examples/planning/shop.aim --jobs 1 3 3 3 5 5 --json
```

`check` sprawdza składnię i dane bez uczenia. `build` generuje pliki obok źródła, zastępując wcześniejsze wyniki tej kompilacji. `--target plan` jest opcjonalne. Wagi dołączone przez `proposer from` są kopiowane do obu plików. `verify` porównuje wynik, maskę, ścieżkę i status w ONNX i SafeTensors. Dla ostatniej kolejki model użył wyuczonej propozycji `LEARNED`. Cztery pierwsze prace trafiły na A, dwie ostatnie na B. Obie drukarki skończą po 10 minutach.

**Zakres zadania** obejmuje 0…24 niepodzielne prace po 1…255 całych minut. Na każdej maszynie wykonujemy je w kolejności z wejścia. Termin od 0 do 65 534 minut dotyczy całości. Pomiń `--deadline`, jeśli klient nie podał terminu. Samo `--jobs` przekazuje pustą kolejkę. Program zakłada brak przestojów, dodatkowych ograniczeń i przezbrojeń. Użyj go także np. dla dwóch identycznych pieców po ustaleniu wspólnej jednostki czasu. Inna liczba stanowisk albo inny cel wymaga rozszerzenia kompilatora.

**Nowe zlecenie** dodaj jako kolejny czas na końcu `--jobs`. Przelicz całość przed rozpoczęciem pracy. Gdy maszyny są zajęte, model nie uwzględni ich pozostałego czasu. Dwie wartości 3 to dwa różne zlecenia. Tekst dla operatora liczy pozycje od 1. W interfejsie JSON i Python pola `jobs_a` i `jobs_b` to indeksy od 0. Bit o pozycji i w masce kieruje pracę i do A, jeśli wynosi 1. Brak przydziału rozpoznaj po `verdict`, bo maska 0 jest poprawna dla pustej kolejki.

## 4.2–4.4 • Reguły, pamięć i wersja odniesienia

- Gdy chcesz ocenić własny przydział, [loads.aim](../examples/frames/loads.aim) przyjmuje 24 czasy i 24 oznaczenia maszyny. [Wektory i maski](ramki.md) działają także we własnych programach `frame`. Przykład liczy obciążenie i indeks najdłuższej pracy. Pusta część tablicy jest wyzerowana.
- [direct.aim](../examples/planning/direct.aim) używa `mode reference`. Wyznacza osiągalne sumy bez wyuczonych propozycji. W trybach `reference` i `exact` wymagane jest minimum 3061 pozycji pamięci. Mniejszy budżet zatrzyma kompilację. Przy większym program nadal wykorzysta tylko 3061. Raport `inspect` podaje 24 488 bajtów dla logicznej tablicy i do 24 kroków jej aktualizacji. Dodatkowe bufory zależą od wykonawcy. Tryb `fast` nie potrzebuje tabeli.
- [Porty, algorytm i uzasadnienie poprawności](planista-graf.md) opisują rekord `uint8[27]` oraz surowe wyjścia `output`, `path` i `status`. Można je odczytać z ONNX Runtime poza AIM. CLI przyjmuje jeden rekord również przez `--bytes` i `--stdin`.

### Użycie z Pythona

```python
from pathlib import Path
from safetensors.numpy import load
from aim_lang.planning.planner import plan_jobs, certifies_lower_bound

tensors = load(Path("examples/planning/shop.safetensors").read_bytes())
result = plan_jobs(tensors, [3, 3, 4], deadline=6)
assert result["verdict"] == "OPTIMAL" and result["minutes"] == 6
assert result["jobs_a"] == [2] and result["jobs_b"] == [0, 1]
assert certifies_lower_bound([3, 3, 2, 2, 2], [3, 28, 1]) == [True, True, False]
assert certifies_lower_bound([3, 3, 4], [4], deadline=6) == [False]
```

Szybki tryb szuka dowodu optimum. Nawet przy terminie sześciu minut dla 3, 3, 4 zwraca `UNKNOWN`. Wykonalny podział sam w sobie nie jest takim dowodem. Użyj `exact`, żeby dostać maskę i potwierdzony koszt. Dla 3, 3, 4 dolne ograniczenie wynosi pięć minut. Żaden podział nie osiąga pięciu minut. Ostatnie `False` informuje więc tylko o braku tego konkretnego dowodu. Do rozstrzygnięcia potrzeba tu pełnego obliczenia. [Osobny weryfikator ONNX](../examples/planning/verify.onnx) przyjmuje dowolną liczbę proponowanych masek.

## 4.5 • Naucz program proponowania przydziałów

[fit.aim](../examples/planning/fit.aim) zawiera `train proposer from "train.csv" validate "valid.csv" seed 42`. Umieść po jednej kolejce w wierszu, bez nagłówka i bez zer dopełnienia. Wszystkie permutacje i proporcjonalne przeskalowania tej samej kolejki zachowaj w jednym zbiorze. Na potrzeby własnego wdrożenia zostaw jeszcze osobny zbiór testowy. Pliki źródłowe odwołują się do ścieżek względem swojego katalogu.

```sh
python aim.py check examples/planning/fit.aim
python aim.py train examples/planning/fit.aim
python aim.py build examples/planning/fit.aim
```

`train` tworzy samodzielny plik `fit.proposer.safetensors`. `build` ponownie uczy propozycje i osadza je w dwóch wersjach całego planisty. [Opis treningu](uczenie-planu.md) wyjaśnia, jak program wybiera osiem wektorów priorytetów ze 128 kandydatów na podstawie przykładów rozwiązanych przez dokładnego nauczyciela. Nie ma gwarancji, że dopasowanie wag poprawi czas działania. [Porównanie z bezpośrednimi decyzjami binarnymi](binarne.md) pokazuje remis dwóch podejść po naprawie na walidacji.

## 4.6–4.7 • Trzy wyniki i błąd danych

```sh
python aim.py run examples/planning/fast.onnx --jobs 3 3 4 --deadline 5
python aim.py run examples/planning/shop.onnx --jobs 3 3 4 --deadline 5
python aim.py run examples/planning/shop.safetensors --jobs 3 3 4 --deadline 6
```

| Wynik | Co można zrobić |
|---|---|
| `UNKNOWN` | Szybki wariant nie uzyskał dowodu. Przekaż to samo wejście do `exact` lub `reference`. |
| `INFEASIBLE` | Terminu nie da się spełnić. Poproś o późniejszy termin albo przelicz mniejszą kolejkę. |
| `OPTIMAL` | Przydział jest optymalny dla podanych danych. Jeśli termin był podany, został dotrzymany. |

Każdy z tych trzech werdyktów jest poprawnym wynikiem z kodem procesu 0. Niepoprawny czas, nadmiar prac lub błędne dopełnienie to błąd danych. CLI zgłosi go na stderr i zwróci kod 1. Odbiorca surowego grafu musi najpierw sprawdzić `status`. Planista liczy obciążenia i granicę z wejścia. Sieć odpowiada za propozycje. Zmiana jej wag nie daje jej prawa do zmiany warunku akceptacji.

## 4.8 • Sprawdź poprawę i zachowaj możliwość powrotu

[starter.aim](../examples/planning/starter.aim) ma osiem wierszy przesunięć wypełnionych zerami. Zmierz, co zmieni wstawienie gotowych wag. Własne wagi z poprzedniego kroku możesz podać zamiast `proposer.safetensors`.

```sh
python aim.py improve-plan examples/planning/starter.onnx examples/planning/proposer.safetensors --validate examples/planning/valid.csv
python aim.py audit examples/planning/starter.onnx examples/planning/starter.updated.onnx --model proposer --require-change --json
python aim.py run examples/planning/starter.updated.onnx --jobs 1 3 3 3 5 5
```

W tym przykładzie liczba potwierdzeń bez dokładnej tabeli wzrasta ze 154 do 245 na 256 kolejek. Domyślnie walidacja wymaga 32 różnych grup i zachowania wszystkich wcześniejszych potwierdzeń. Próg 32 to zabezpieczenie przed wnioskowaniem z pojedynczego przykładu. Nie stanowi gwarancji reprezentatywności. Dla małego eksperymentu ustaw np. `--min-groups 8` (minimum 2). Jeśli liczy się poprawa netto, `--max-regressions 1` pozwala stracić jedną kolejkę, ale wymaga wtedy co najmniej dwóch nowych potwierdzeń. `--json` podaje numery utraconych wierszy w `regressions`. Obie wersje wciąż muszą przestrzegać tych samych warunków dowodu. Walidacja mierzy jakość szybkiej ścieżki, nie gwarantuje zmiany czasu wykonania. Dobierając własne wagi, odłóż niezależne dane do odbioru.

Raport wymienia też liczbę różnych grup czasów. AIM odrzuca ten sam plik treningowy oraz kolejki z treningu podane w zmienionej kolejności, jeśli dołączono identyfikatory grup. Obce wagi bez tych metadanych powodują ostrzeżenie. Powtórzone kolejki zwiększają liczbę wierszy i wywołują ostrzeżenie. Sprawdź pochodzenie własnych danych. W trybie `--json` błędy walidacji zwracają obiekt z `ok=false` i polem `error`, a kod procesu wynosi 1.

Nowy model powstaje po sprawdzeniu obu wersji względem wzorca kompilatora oraz zakresu zmian. Wolno zmienić tylko `proposer.weight`. Zmienione reguły, tryb, weryfikator lub graf dokładny zatrzymają operację. Przepisany przez zewnętrzny optymalizator ONNX może zostać odrzucony mimo identycznych obliczeń. Zachowaj oryginalny eksport. Użyj `-o nowy.onnx` przy kolejnym uruchomieniu, istniejące pliki są chronione. Aby wrócić, uruchom `starter.onnx`. Dla SafeTensors podmień rozszerzenia programu i kopii. Same propozycje są zawsze plikiem SafeTensors.

## 4.9–5.0 • Wybór wariantu i migracja

Na [10 000 niezależnych kolejek po 24 prace](pomiar-planu.md) wariant `exact` z uczonymi propozycjami potwierdził 9983 przydziały bez tabeli. Pozostałe 17 rozstrzygnął dokładnie. W pojedynczej próbie propozycje losowe potwierdziły 9963. W [szerszej kontroli z metodą Karmarkara–Karpa i 20 losowymi zestawami wag](kontrola-nauki.md) trzy zestawy co najmniej dorównały wyuczonemu modelowi na tych samych 10 000 kolejek. Tylko dla 23 długich prac model przekroczył wszystkie 20 wyników losowych. Nie przypisujemy więc całego zysku uczeniu. W krótkich kolejkach wynik bez tabeli to 69 ze 128. W pomiarze CPU najszybszy był [algorytm bitowy Pythona](../examples/roadmap/balance.py). Jeśli wymagasz pojedynczego grafu, wybierz `shop.onnx` dla pełnego rozstrzygnięcia lub `fast.onnx`, gdy możesz obsłużyć `UNKNOWN`. W wersji SafeTensors w tym pomiarze najszybszy dokładny wariant to `direct.safetensors`.

Programy 4.0 zachowują porty. Przy migracji **CSV** użyj `line` zamiast `row` jako numeru linii w pliku. Od 5.0 `row` zawsze oznacza indeks od zera, także dla wejścia binarnego. `--rows-json` przy urwanym wejściu publikuje pełne rekordy i zgłasza osobny błąd rozmiaru. Własne oczekiwane odpowiedzi i kody błędów możesz zapisać w [testach programu](test-programu.md). Nowych redukcji wektorowych używaj z wykonawcą 5.0. Deklaracja `plan` stanowi osobny program. Do jego uruchomienia nie przekazuj stanu strumieniowego. [Testy zgodności](../conformance/5.0.md) obejmują starsze wersje i nowe decyzje planisty.

```sh
python -m unittest tests.test_plan_workflow tests.test_plan_view tests.test_planner_graph tests.test_planner_training tests.test_planner_graph_benchmark tests.test_frame_compiler_vectors tests.test_binary_proposals
```
