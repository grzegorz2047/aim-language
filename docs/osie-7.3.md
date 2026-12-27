# Jak AIM przyspiesza wybór w `decide`

W [Skrzyni](../examples/decisions/crate.aim) podajesz limit masy, pojemność i cechy ośmiu przedmiotów. Model ocenia 256 masek i wybiera wykonalny wariant o największej liczbie punktów. Przeliczenie masy z bajtów na liczbę zależy od zamówienia. Wybór bitów zależy od maski. Dopiero suma mas wybranych przedmiotów wymaga obu danych.

AIM 8.0 rozpoznaje te trzy przypadki podczas kompilacji. Dla B rekordów i K kandydatów używa odpowiednio kształtów [B,1], [1,K] i [B,K]. Może też złożyć sumę iloczynów w jedno mnożenie macierzowe. Wtedy sprawdza dokładność iloczynu i zakres sum częściowych wraz z pozostałymi składnikami. Gdy nie może tego zagwarantować, pomija tę zamianę. Zapobiega to przepełnieniu nawet wtedy, gdy ostateczny wynik po odjęciu stałej jest mały.

Od 9.0.1 kompilator wylicza granice sum częściowych w jednym przejściu po planie obliczeń. Długie sumy bez możliwego scalenia nie wymagają ponownego rozłożenia całego prefiksu przy każdym dodawaniu. Własne wyniki sprawdzisz przez `aim verify` i testy opisane w [liście kontroli](../conformance/9.0.1.md).

## Jak pisać regułę

- Oddziel dane rekordu od kandydata, jak w `sum(i in 0..8, r.v[i] * bit(m, i))`. Taka suma staje się iloczynem macierzy.
- `r.v[i] * r.w[i] * bit(m, i)` też jest szybkie, bo `r.v[i] * r.w[i]` zależy tylko od rekordu.
- Duże stałe w sumie, na przykład `- 2000000000`, mogą wyłączyć iloczyn macierzy. Lepiej porównać sumę z taką stałą niż ją odejmować.
- `(r.v[i] + m) * bit(m, i)` miesza rekord z kandydatem przed mnożeniem. Wynik jest poprawny, ale liczony dla każdej pary.
- W `propose m from r.lista limit 8` i `top(model(…), 8)` każdy rekord ma własnych kandydatów. Zysk daje wtedy tylko część zależna od samego rekordu.

Limit partii się nie zmienił. Podaje go pole `max_batch` w wyniku `aim inspect`, a w Pythonie `Artifact.open(…).limit`.

## Sprawdź własne dane

Po [instalacji](cli.md) w katalogu źródeł wykonaj poniższe polecenia. Zrób kopię CSV i zmień w niej limity. Zachowaj układ kolumn. Sprawdź wynik dla jednego zamówienia ręcznie, a potem przestaw wiersze. Wynik powinien zmienić miejsce razem z zamówieniem.

```sh
aim verify examples/decisions/crate.aim --rows examples/decisions/crate.csv --json
python -m unittest tests.test_axes
```

Składnia i porty pozostają te same. Aby zaktualizować stary ONNX, zachowaj kopię i ponownie uruchom `aim build` dla źródła. Pliki SafeTensors zachowują ten sam format. Nowy wykonawca AIM wybiera sposób obliczeń po otwarciu planu. [Testy](../tests/test_axes.py) porównują wyniki także dla pustego zakresu, dużej wartości pośredniej, remisu oraz partii podzielonej na części.

## Pomiar na przykładzie Skrzyni

Claude zmierzył 40 par na przemian z AIM 7.0 na obciążonym komputerze, w jednym wątku. Tabela pokazuje mediany czasu obliczeń całej partii w milisekundach. Nie obejmują wczytania i budowy modelu. Wynik dla C dotyczy osobnej implementacji tego zadania.

| Rekordy | ONNX przed | ONNX po | SafeTensors przed | SafeTensors po | C |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,52 | 0,18 | 0,59 | 0,45 | 0,003 |
| 256 | 55,0 | 1,49 | 73,0 | 3,13 | 0,26 |

W tym zadaniu C wciąż było szybsze. Przy 256 rekordach środkowa połowa ilorazów czasu ONNX przed i po zmianie mieściła się między 31 a 44. Dla kontroli ten sam kod NumPy w obu procesach dał ilorazy od 0,84 do 1,07 w środkowej połowie prób. Nie przenoś tych liczb na inne programy bez pomiaru.

Tabela pochodzi z pierwszego pomiaru, wykonanego [skryptem z wydania 8.0](https://github.com/grzegorz2047/aim-language/blob/v8.0/examples/decisions/axes_bench.py). W wydaniu 9.0 skrypt sprawdza oba porty także w C, zmienia kolejność danych między rundami i wywołuje obie wersje tyle samo razy. Przy porównywaniu wyników zanotuj wersję skryptu i obciążenie komputera. Próba kontrolna z nowym skryptem wykazała duże wahania czasu tego samego kodu NumPy, dlatego nie zastępuje wcześniejszej tabeli.

Aby przeprowadzić własną próbę, rozpakuj [AIM 7.0](https://github.com/grzegorz2047/aim-language/releases/tag/v7.0) obok bieżącej wersji. Potrzebny będzie też kompilator C. Podaj katalog zawierający stare `aim.py` i `examples`.

```sh
python examples/decisions/axes_bench.py --before ../aim-language-7.0 --rounds 40 --output pomiar.json
```

[Dane pomiarowe](../examples/decisions/axes.json) · [Pomysł i autor](pomysly/claude-aim.md) · [Parametry wspólne w batch](partie-7.md) · [Sprawdzenie wydania](../conformance/8.0.md)
