# 6.9. Jak sprawdziliśmy komunikaty drukarni

[Generator](generowanie.md) otrzymał sześć cyfr, czas pracy i ziarno.
Sprawdzaliśmy oddzielnie poprawność pól, wybór sformułowań, przydatność
i koszt obliczeń. [Pełny raport](../examples/generation/results.json)
zawiera także parametry środowiska i liczby odrzuconych rekordów.

## Czy można zaufać polom?

[Skrypt pomiarowy](../examples/generation/study.py) przygotował 10 000
rekordów z ziarnem 7049. W 1000 numerach jedną cyfrę zastąpiliśmy innym
bajtem, w tym spacją, znakiem nowej linii albo wartością 255. Czasy
obejmują m.in. 0 i 65 535 minut oraz przejścia zwiększające liczbę cyfr.
Każdy z siedmiu wariantów wykonał cały zestaw w obu formatach.
Zgodne były bajty wiadomości, dopełnienie, długość, status i źródło.
Osobna kontrola dopuszczonych zdań i kopiowanych wartości **nie wykryła
żadnej nieprawidłowo zaakceptowanej wiadomości**.

| Wariant | Wybór fraz | Szablon | Błędne cyfry | Brak miejsca |
|---|---:|---:|---:|---:|
| 128 bajtów, wyuczone wagi | 9000 | 0 | 1000 | 0 |
| 128 bajtów, losowe wagi | 9000 | 0 | 1000 | 0 |
| 128 bajtów, wszystkie +127 | 9000 | 0 | 1000 | 0 |
| 128 bajtów, wszystkie −127 | 9000 | 0 | 1000 | 0 |
| 128 bajtów, wszystkie 0 | 9000 | 0 | 1000 | 0 |
| 64 bajty, losowe, krótki szablon | 3812 | 5188 | 1000 | 0 |
| 20 bajtów, wyuczone, krótki szablon | 0 | 4996 | 1000 | 4004 |

Przy krótszych limitach użyliśmy szablonu w formie „Nr 003124, 240 min.”.
Każdy rekord z prawidłowymi cyframi otrzymał pełną treść, gdy mieściło
się choć jedno dopuszczone zdanie lub szablon. Nie badamy tu prawdziwości
numeru w systemie drukarni. Dopuszczone przez regułę wartości błędnie
wprowadzone przez operatora również zostaną przepisane.

## Ile daje uczenie?

Na [84 syntetycznych przykładach](../examples/generation/data/train.jsonl)
z 18 rodzin uczyliśmy 334 współczynniki przez 160 epok, ziarno 7.
Do [oceny](../examples/generation/data/valid.jsonl) pozostały 42 wiadomości
z 9 innych rodzin. Rodzina to dokładny zestaw trzech fraz. Nie powtarzamy
żadnej całej trójki między zbiorami. Mechanizm tworzenia próbek wiąże
rejestr językowy z czasem pracy. To sztuczna zależność do ćwiczenia uczenia.

| Metoda | Trafienia następnej frazy na 126 | Entropia krzyżowa w natach |
|---|---:|---:|
| Szablon z pierwszych opcji | 42 | — |
| Bigram z pozycją | 50 | 1,150 |
| Bigram z pozycją i grupą czasu | 67 | 1,239 |
| Sieć z embeddingami | 71 | 1,037 |

Każdy krok dostaje prawidłową poprzednią frazę ze zbioru oceny.
Bigram używa liczników z wygładzaniem +1. Mierzymy pierwszą opcję o najwyższej
ocenie, przed losowaniem. **Żadna z metod nie trafiła całej trójki we wszystkich
trzech krokach choćby dla jednej z 42 wiadomości.** Zysk czterech trafień nad
silniejszym bigramem nie przesądza o przydatności modelu.

## Ocena 100 par

Jeden niezależny recenzent **AI, Antigravity**, otrzymał [100 par](../examples/generation/pairs.csv)
i [pustą kartę](../examples/generation/ballot.csv) bez klucza. Oceniał osobową
formę czasownika, naturalność określenia czasu, pełniejsze zalecenie i unikanie
powtórzeń. [Oddane głosy](../examples/generation/ballot-ag.csv) dały
**51 wygranych generatora, 28 szablonu i 21 remisów**. Recenzent nie zaznaczył
błędów w żadnej wersji. W 21 parach treść obu wiadomości była identyczna.
Powtarzalny styl stałego szablonu można rozpoznać nawet po ukryciu nazwy metody.
Nie przeprowadziliśmy oceny z udziałem ludzi.

Aby powtórzyć badanie, udostępnij recenzentowi jedynie `pairs.csv` i kopię
`ballot.csv`. Ustal kontekst pozytywnej decyzji dla sześciocyfrowego numeru,
czasu pracy w minutach i zalecenia zachowania numeru lub potwierdzenia.
Kolumnę `number` importuj jako tekst. Wpisz `A`, `B` lub `T` (remis) w
`preferred`. W obu polach błędów wpisz `ok` albo połącz znakiem `+`
kody `status`, `number`, `time`, `unit`, `action` lub `language`.
Po zwrocie kompletnej karty uruchom [skrypt oceny](../examples/generation/review.py).
Oznacz faktyczne pochodzenie przez `--origin human` albo `--origin ai`
i podaj identyfikator recenzenta. Zachowaj [klucz](../examples/generation/key.json)
u osoby rozliczającej wyniki.

```sh
python examples/generation/review.py examples/generation/ballot-ag.csv --origin ai --reviewer Antigravity
```

## Czas i pamięć

Jeden wątek CPU, Intel Core Ultra 5 226V, Windows 11, Python 3.14.6,
NumPy 2.5.5, ONNX Runtime 1.32.0 i GCC 16.2.0 z `-O3 -march=native`.
Po pełnym przejściu kontrolnym wykonaliśmy pięć rund po 100 partii,
losując kolejność metod w każdej partii. Wynik obejmuje sprawdzenie cyfr,
decyzje językowe, formatowanie czasu, zapis UTF-8 do bufora i porty diagnostyczne.
Wejścia i sesje były gotowe. ONNX i C korzystały z przypisanych z góry
buforów wyjściowych, NumPy przydzielał wynik podczas obliczeń.

| Metoda | Mediana dla 100 rekordów µs | p95 dla 100 rekordów µs |
|---|---:|---:|
| AIM ONNX | 2382,75 | 7026,98 |
| AIM SafeTensors i NumPy | 1485,70 | 6159,35 |
| C z tymi samymi wagami | 12,40 | 35,00 |
| C z tablicą wyborów sieci | 9,65 | 33,21 |
| C z bigramem i czasem | 6,50 | 29,42 |
| C ze stałym szablonem | 5,70 | 29,41 |

Każda partia zawierała 90 prawidłowych rekordów po trzy decyzje i 10 odmów.
Rozłożenie kosztu całej medianowej partii na 270 wyborów daje około
8,83 µs na wybór w ONNX i 5,50 µs w NumPy, razem z kosztem pozostałych
czynności. [C](../examples/generation/notice.c) korzysta ze znanej struktury
`notice.aim`. Wszystkie frazy mieszczą się przy limicie 128. Dla tej reguły
wystarczy zapamiętać wyniki sieci dla 4 grup czasu i 256 ziaren, razem
3072 bajty oraz 99,3 µs przygotowania. Obie wersje sieci w C odtworzyły każdy
wynik AIM. Bigram i szablon generują własne, osobno sprawdzone warianty.

Gotowe pliki miały 27 908 bajtów ONNX i 3848 bajtów SafeTensors. Pierwsze
utworzenie sesji ONNX z bajtów, wraz z inicjalizacją bibliotek, zajęło
322,87 ms, odczyt SafeTensors z bajtów 0,53 ms, kompilacja C 619,18 ms
i otwarcie biblioteki 30,38 ms. Szczyt pamięci całego procesu skryptu
wyniósł 107 835 392 bajty. Obejmuje wszystkie metody i dane kontrolne.
Wyniki są lokalne. Duża różnica między medianą i p95 pokazuje zmienność
obciążenia komputera.

## Powtórzenie

Po [instalacji](cli.md) i dodaniu GCC do PATH uruchom polecenia z katalogu
AIM. Wybierz wolne nazwy katalogów. Próbę pomiarową możesz skrócić, dodając
`--count 100 --rounds 1`. Pierwsze i drugie polecenie odtwarzają przykłady
w oddzielnych katalogach. Pomiar korzysta z danych dołączonych do repozytorium.

```sh
python examples/generation/corpus.py dist/moje-dane
python examples/generation/review.py --prepare dist/moje-pary
python examples/generation/study.py --output dist/moj-pomiar
python -m unittest discover -s tests -p "test_generation*.py" -v
```
