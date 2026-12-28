# Ocena klasyfikatora i nazwy klas w AIM 1.7

Polecenie `evaluate` porównuje przewidywania zapisanej sieci z etykietami w osobnym zbiorze CSV. Pracuje lokalnie, bez treningu ani zmiany plików. Używa wag wczytanych z SafeTensors lub ONNX oraz tej samej implementacji obliczeń NumPy co środowisko wykonawcze AIM. Jeśli podasz program, oceniana jest wybrana sieć. Kod otaczający wywołanie, np. reguły biznesowe i formatowanie tekstu, sprawdź osobno poleceniami `run` i `verify`.

## Pierwszy raport

W katalogu repozytorium z [zainstalowanymi zależnościami](cli.md) wykonaj poniższe polecenia. W systemie Linux albo macOS zastąp `.\aim.cmd` przez `python aim.py`.

```powershell
.\aim.cmd build examples/quality/evaluate.aim
.\aim.cmd inspect examples/quality/evaluate.rgb.safetensors
.\aim.cmd evaluate examples/quality/evaluate.rgb.safetensors examples/data/colors_test.csv
.\aim.cmd evaluate examples/quality/evaluate.onnx examples/data/colors_test.csv --model rgb --threshold 95 --json
```

[Przykład](../examples/quality/evaluate.aim) trenuje sieć na 48 [próbkach RGB](../examples/data/colors.csv). W osobnym [pliku](../examples/data/colors_test.csv) jest 18 syntetycznych próbek. W teście przykładu sieć rozpoznała wszystkie 18. Wynik opisuje wyłącznie ten zbiór. Ostatnie polecenie sprawdza klasyfikator wewnątrz programu oraz pokazuje, ile decyzji spełniło próg 95%.

Jeżeli program zawiera dokładnie jeden opisany klasyfikator, możesz pominąć `--model`. Gdy działa w nim zespół, wskaż nazwę pojedynczej sieci. Każdego członka zespołu oceniaj oddzielnie. Opcja `--model` dotyczy tylko programu. Do oceny samego klasyfikatora wystarczy jego plik i CSV.

## Własne nazwy

Dodaj listę `classes` w bloku `train`. Kolejność na liście określa znaczenie indeksów od zera. W przykładzie klasa 2 oznacza czerwony.

```aim
model rgb { input 3 hidden 12 relu output 6 }
train rgb from "examples/data/colors.csv" {
    classes ["czarny", "biały", "czerwony", "zielony", "niebieski", "żółty"]
    epochs 250
    learning_rate 0.5
}
print rgb(230, 32, 55)
```
<!-- output: "2" -->

Wynik programu to `2`. Funkcja `rgb` zwraca numer klasy, a `print` wypisuje go dziesiętnie. Lista `classes` pozwala powiązać ten numer z nazwą „czerwony” w raporcie.

Każda nazwa musi być unikalna w swoim zbiorze, mieć od 1 do 128 znaków drukowalnych i nie zawierać skrajnych spacji. Potrzebujesz dokładnie tylu nazw klas, ile wynosi `output`. Pole `classes` wymaga nagłówka CSV. Nazwy cech pochodzą z nagłówka, a ostatnia kolumna `label` zawiera numery klas. Wartość cechy to bajt 0…255. Przykładowy plik testowy może zawierać tylko część klas.

```csv
r,g,b,label
230,32,55,2
42,71,238,4
```

Trening i import zachowują nazwy. Opisane modele w jednym zespole muszą mieć identyczne nazwy w tej samej kolejności, zarówno dla cech, jak i dla klas. Jeśli zmienisz kolejność klas, dostosuj też numery w danych i ponownie wytrenuj sieć. Przy błędzie kolejności cech przestaw w CSV całe kolumny wraz z wartościami. Zmiana samego nagłówka zmienia interpretację danych.

Starsze klasyfikatory bez opisu nadal działają w zespołach złożonych w całości z takich sieci. Można je ocenić bezpośrednio, ręcznie sprawdzając kolejność cech i klas. Do oceny sieci wewnątrz programu potrzebny jest opis. Przebuduj program po dodaniu `classes` i nagłówka CSV.

## Jak odczytać wynik

- Każdy wiersz macierzy pomyłek oznacza prawdziwą klasę. Kolumny to przewidywania. Na przekątnej leżą poprawne decyzje. Macierz uwzględnia wszystkie próbki, również odrzucone.
- *Trafność* to udział prawidłowych decyzji we wszystkich próbkach. *Precyzja* danej klasy mówi, jaka część przewidywań tej klasy była poprawna. *Czułość* mówi, jaką część rzeczywistych przykładów tej klasy rozpoznano.
- `--threshold N` przyjmuje liczby całkowite 0…100, domyślnie 0. Wynik równy progowi jest przyjmowany. Decyzja korzysta z największej wartości softmax pomnożonej przez 100 i zaokrąglonej do liczby całkowitej, z połówkami w górę. Ocena 95% nie gwarantuje 95% poprawnych decyzji.
- Dla macierzy `[[1,1],[1,2]]` trafność wynosi 3/5. Jeżeli próg odrzuci jedną błędną decyzję, trafność przyjętych wzrośnie do 3/4. Sprawdzaj też liczbę odrzuceń. Przy braku mianownika raport pokazuje kreskę, a JSON wartość `null`.
- W trybie `--json` miary jakości są ułamkami od 0 do 1. Pola `confusion_matrix`, `per_class`, `accepted`, `rejected` i `accepted_accuracy` pozwalają porównywać kolejne wersje w skrypcie.

W prawdziwym projekcie rozdziel dane na trzy części. Na pierwszej ucz wagi. Drugą wykorzystuj do walidacji, wyboru architektury i progu. Trzecią zachowaj na niezależny test końcowy. Przykład demonstracyjny używa dwóch części i z góry ustalonych ustawień.

## Zapis w plikach

SafeTensors przechowuje opis jako wektor `uint8` o nazwie `aim.contract` z tekstem JSON w UTF-8. W ONNX ten sam tekst znajduje się w `metadata_props` pod tym samym kluczem. Wersja opisu jest niezależna od wersji języka. Oto przykład dla dwóch klas.

```json
{"version":1,"classifier":{"input":"u8","features":["x","y"],"classes":["tło","znak"]}}
```

Program przechowuje zamiast pola `classifier` listę `models`. Wpis zawiera nazwę z AIM w `name`, numer zestawu tensorów `model.i.*` w `index` oraz ten sam opis cech i klas w `schema`. Do listy trafiają klasyfikatory z opisem rzeczywiście używane w programie, również jako członkowie zespołu.
