# AIM Lab 02. Odczyt czterech cyfr z formularza

Cztery pola mogą już czekać obok siebie na zeskanowanym dokumencie. Czy warto przetworzyć je razem? Na naszym CPU dla gotowych cech mediana wyniosła **17,38 µs w ONNX Runtime i 28,41 µs w najszybszym z czterech wariantów NumPy**. Po dodaniu konwersji bajtów na wejściu i ASCII na wyjściu zmierzyliśmy **29,06 µs i 38,26 µs**. Liczby dotyczą całej czwórki.

Przyspieszenie wymaga **eksperymentalnej zmiany rozmiaru partii w klasyfikatorze** wyeksportowanym przez AIM 3.0. Niezmieniony klasyfikator przyjmuje po jednej cyfrze i przegrał z NumPy. Pełny program AIM wykonujący pętlę po bajtach był jeszcze wolniejszy. Trzy różne ścieżki wykonania opisujemy osobno poniżej.

[Dalsza próba z wejściem bajtowym i wyjściem ASCII bezpośrednio w grafie](proba-cyfry.md) wykorzystuje ten sam rysunek i te same parametry sieci.

## Wypróbuj własny rysunek

Po [instalacji zależności](cli.md) uruchom w katalogu repozytorium polecenie z przykładu. Pokaz korzysta z [gotowego ONNX](../examples/lab2/fields.batch4.onnx), działa bez pobierania danych i bez kompilatora.

```powershell
.\.venv\Scripts\python.exe examples/lab2/demo.py
```

[Program demonstracyjny](../examples/lab2/demo.py) odczytuje poniższy [rysunek](../examples/lab2/year.txt).

```text
..+##... ..+##+.. ..+##... ....++..
.+####.. .+#..#+. .+####.. ...##...
.#..##.. .#+..+#. .#..##.. ..##....
...+#... .#+..+#. ...+#... .+#+....
...##... .#+..+#. ...##... .####+..
..##.... .#+..+#. ..##.... .##..#+.
.+####+. .+#..#+. .+####+. .+#..#+.
..+####. ..+##+.. ..+####. ..+##+..

Odczyt 2026
```

Zrób kopię `year.txt` i zmień cyfry. Każdy z ośmiu wierszy zawiera cztery grupy po osiem znaków, oddzielone odstępami. Kropka oznacza tło o wartości 0, plus to pół tonu o wartości 8, a kratka to pełne pokrycie o wartości 16. Podaj plik jako argument.

```powershell
.\.venv\Scripts\python.exe examples/lab2/demo.py moje-cyfry.txt
```

Ten ręcznie narysowany przykład służy wyłącznie do pokazu. Klasyfikator zawsze wybiera jedną cyfrę, również dla pustego pola albo bazgrołu. Jeśli odczyt ma trafić do dokumentu, warto pokazać obraz obok wyniku do sprawdzenia. [Wariant z obsługą pustych pól i progiem pewności](cyfry.md) zawiera dodatkowe reguły.

## Co się wykonuje

1. [Pełny program `fields.aim`](../examples/lab2/fields.aim) czyta strumień. Po każdych 64 bajtach wywołuje model i wypisuje cyfrę ASCII. Przy niedokończonym polu dodaje na końcu `!`. Kompilacja daje `fields.opt.onnx`, zawierający również tę pętlę i formatowanie. Dla pierwszych trzech grup po cztery pola, po jednej rozgrzewce, odczyt trwał 883,86, 868,94 i 829,29 **ms**. Otrzymaliśmy `0113`, `4967`, `8901` przy etykietach `0123`, `4567`, `8901`. Zgodność całego programu z klasyfikatorem sprawdziliśmy tutaj na 12 polach.
2. **Sam klasyfikator AIM 3.0** w `fields.digit.onnx` dostaje macierz float32 o kształcie `[1,64]` i zwraca 10 wyników klas `[1,10]`. Python wybiera indeks największej wartości. Wiersz N = 1 w tabeli wykorzystuje oryginalny eksport bez zmian.
3. **Prototyp przetwarzania partiami** w funkcji `adapt` w [bench.py](../examples/lab2/bench.py) dla N > 1 zmienia tylko pierwsze wymiary obu portów na `[N,64]` i `[N,10]`. Warstwy Gemm i Relu, wagi oraz kolejność klas pozostają takie same. Sprawdza to test porównujący model po cofnięciu zmiany z oryginałem. Powstaje osobny graf dla ONNX Runtime. AIM 3.0 nie oferuje tej opcji w kompilatorze. Do importu z powrotem do AIM używaj pierwotnego modelu z N = 1 albo jego SafeTensors.

Wejściem jest **już wycięte i wyśrodkowane pole**. Z binarnego obrazu 32 × 32 policz w każdym bloku 4 × 4 piksele należące do znaku. Otrzymane 8 × 8 liczb całkowitych od 0 do 16 uporządkuj wierszami od lewej do prawej. Program zakłada, że ten zakres został wcześniej sprawdzony. Nie mierzyliśmy skanowania, odnajdywania pól, oczekiwania na zebranie partii ani transmisji danych.

## Odtwórz trening i pomiar

Przygotuj lokalne `dist/digits/train.csv` i `test.csv` według [kroku 1 instrukcji odczytu cyfr](cyfry.md#1-przygotuj-dane-lokalnie). Jeśli masz je już na dysku, użyj ich ponownie. Z katalogu repozytorium wykonaj w PowerShell poniższe polecenia. W aktywnym środowisku na Linuksie lub macOS użyj `python` zamiast `.\.venv\Scripts\python.exe`.

```powershell
.\.venv\Scripts\python.exe examples/lab2/bench.py --dataset dist/digits --output dist/lab2 --repeats 9
.\.venv\Scripts\python.exe examples/lab2/demo.py --model dist/lab2/fields.batch4.onnx
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_lab2*.py" -v
```

Do powtórki wybierz inną, nieistniejącą ścieżkę `--output`. Powstaną modele wymienione powyżej, klasyfikator `fields.digit.safetensors` oraz raport `results.json` z przebiegiem każdej rundy. Testy jednostkowe działają również bez zbioru UCI i nie zakładają, że konkretna metoda wygra na innym sprzęcie.

Sieć ma 64 wejścia, pięć warstw po 128 neuronów ReLU i 10 wyjść. Architektura została wybrana w trakcie prób czasowych na sztucznych wagach. Na pojedynczym polu próby z siedmioma warstwami o szerokości od 12 do 256 nie dały przekonującej przewagi nad zoptymalizowanym NumPy. Głębokość sieci w tym eksperymencie służy badaniu wydajności i nie jest rekomendacją optymalnej architektury OCR.

AIM trenował przez 120 epok z `learning_rate 0.1` i `seed 42`. Trafił 3792 z 3823 pól treningowych. Na osobnym zbiorze testowym uzyskał **1701 z 1797 poprawnych odczytów, czyli 94,66%**. Każda z pięciu badanych implementacji dała te same decyzje dla wszystkich rozmiarów partii. To także **96 wspólnych pomyłek**. Wyniki liczbowe różniły się od obliczeń kontrolnych float64 maksymalnie o mniej niż 0,000021. Zgodność dotyczy decyzji na tych konkretnych danych, a nie identyczności bitowej.

## Wyniki na CPU

[Pełne wyniki](../examples/lab2/results.json) uzyskaliśmy z AIM 3.0 (`a355312`), Intel Core Ultra 5 226V, Windows 11, Pythonem 3.14.6, ONNX 1.24.0, ONNX Runtime 1.32.0 CPU oraz NumPy 2.5.5 z OpenBLAS 0.3.34.237.2. Oba rozwiązania wywołano z Pythona. Oba korzystają z bibliotek natywnych ograniczonych do jednego wątku. To porównanie dwóch sposobów wykonania tej samej sieci. Nie obejmuje własnego kodu w C.

| Pola w partii | Wejście i wynik | ONNX w µs | NumPy w µs | Najlepszy wariant NumPy | NumPy / ONNX | Rundy wygrane przez ONNX |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 1 | cechy → indeksy | 14,15 | 11,24 | fold_rows | 0,79× | 1/9 |
| 2 | cechy → indeksy | 14,60 | 21,53 | fold_cols | 1,47× | 9/9 |
| 4 | cechy → indeksy | 17,38 | 28,41 | fold_cols | 1,63× | 8/9 |
| 16 | cechy → indeksy | 34,63 | 37,99 | fold_cols | 1,10× | 8/9 |
| 64 | cechy → indeksy | 123,45 | 129,68 | fold_cols | 1,05× | 6/9 |
| 1797 | cechy → indeksy | 3958,30 | 3305,00 | bias_rows | 0,83× | 5/9 |
| 4 | bajty → ASCII | 29,06 | 38,26 | fold_cols | 1,32× | 8/9 |

- W każdej rundzie metody przechodzą przez te same dane w tej samej kolejności, w losowanej kolejności metod. Czas rundy dzielimy przez liczbę wywołań. Tabela pokazuje mediany z dziewięciu takich średnich. Dla N = 4 runda ma 449 wywołań. Niepełna końcówka uczestniczy tylko w ocenie trafności, po uzupełnieniu zerami i odrzuceniu odpowiedzi dla sztucznych pól. Ocena wszystkich próbek rozgrzewa metody przed pomiarem.
- Cechy wejściowe, wagi i wyniki klas mają typ float32. Obie strony zwracają indeksy przez taki sam `argmax`. W ostatnim wierszu obie otrzymują 256 bajtów i zwracają cztery bajty ASCII, łącznie z konwersją w funkcji `read_bytes` w Pythonie. ONNX używa związanych buforów I/O i opłaca w pomiarze kopię do bufora.
- NumPy korzysta z prealokacji, `np.dot(..., out=...)` oraz `np.maximum(..., out=...)`. Warianty `rows` i `cols` przechowują próbki w wierszach lub kolumnach. W `bias` przesunięcia są dodawane osobno. W `fold` dodatkowa współrzędna równa 1 pozwala włączyć przesunięcie do mnożenia. Dla każdego wiersza osobno wybieramy najniższą medianę NumPy.
- Dla N = 4 na gotowych cechach środkowe 50% średnich rund mieściło się w 14,98–18,87 µs dla ONNX i 25,68–30,67 µs dla NumPy. Po konwersji bajtów zakresy wynosiły 27,61–31,10 i 36,00–43,40 µs. To kwartyle w jednej serii. Rozrzut, szczególnie przy większych partiach, nie uzasadnia przenoszenia wyniku na inny komputer. Dla N = 1797 cała runda to pojedyncze wywołanie, więc liczba wygranych rund i porządek median mogą się różnić.

## Kiedy zwróci się przygotowanie

Wspólna kompilacja programu z treningiem trwała 8,67 s. Dodatkowy eksport klasyfikatora do obu formatów trwał 20,66 ms. Osobna optymalizacja i budowa pełnego programu trwały 21,75 ms. Plik ONNX klasyfikatora zajmuje 304 337 B, a pełny program 380 384 B.

Dla czterech gotowych pól utworzenie sesji z adaptacją i buforami zajęło 2,57 ms, przygotowanie `fold_cols` z tych samych wag w pamięci 0,075 ms. Po przypisaniu całego kosztu eksportu klasyfikatora stronie ONNX różnica kosztów przygotowania wynosi około 23,15 ms. Przy oszczędności około 11,03 µs na czwórkę próg wynosi **2099 partii**. Dla osobnej próby od bajtów do ASCII sesja kosztowała 4,61 ms, przygotowanie NumPy 0,136 ms, a próg wyniósł **2732 partie**. To szacunki z jednorazowych czasów przygotowania i median, bez importów Pythona, odczytu plików i rozgrzewki. Przy gotowym modelu na dysku eksport można pominąć.

Jeżeli cztery pola już są dostępne, przy wielu powtórzeniach warto sprawdzić małe partie i utrzymywać jedną sesję. Dla odczytu pojedynczej cyfry oraz pracy na całym archiwum jednocześnie na tym sprzęcie niższą medianę miał NumPy.

## Źródło i warunki użycia

E. Alpaydin i C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI Machine Learning Repository, [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49), licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zachowaliśmy oryginalny podział według osób piszących. Przygotowanie CSV dodaje nagłówki. W repozytorium udostępniamy wytrenowany na części treningowej model z portami na cztery pola, raport, kod i ręcznie narysowany przykład. Pliki zbioru użytkownik pobiera z UCI.
