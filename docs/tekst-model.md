# Polski model kontekstowy od profilu po ONNX

[Notatnik i CLI](tekst-edytor.md) · [Dostrajanie i powrót](tekst-strojenie.md) · [Porty w przeglądarce](tekst-web.md) · [Skuteczność na niezależnych danych](ocena-9.md)

## 8.1 • Reguły tekstu i dane

[Profil](../aim_lang/text/profile.py) pracuje na oryginale UTF-8. Przygotowuje osobny widok do rozpoznawania słów. Zachowuje źródło bez zmian. Limit jednej notatki wynosi 100 000 znaków, bez NUL. Do modelu notatek Lab 06 oblicza 16 cech w kolejności `FLAGS`. W widoku NFC zamienia duże litery alfabetu a–z i ą ć ę ł ń ó ś ż ź na małe. Godzina lub data wymaga granicy z obu stron. Za część identyfikatora uznaje litery tego alfabetu, cyfry ASCII i podkreślenie.

```python
from aim_lang.text.editor import Editor
from aim_lang.text.profile import flags

dictionary = Editor().features
print(flags("Ż9:00", dictionary)[11])   # 0
print(flags("Ż 9:00", dictionary)[11])  # 1
print(flags("31.02", dictionary)[11])    # 1, jest wzmianka, bez walidacji daty
```

W [milionie syntetycznych wierszy](../examples/text9/profile-results.json) nie było różnic między Pythonem, JavaScriptem i C w żadnej z 16 cech. Próbę wygenerowano z ziarnem 901. Obejmuje słowa słownika, granice cyfr, znaki odstępu, godziny, złożone polskie litery, ich postacie rozłożone i wybrane znaki spoza alfabetu. Kod C jest niezależnym narzędziem testowym dla tego zakresu. Obsługuje wybrane złożenia polskie i é, nie pełne Unicode NFC. Wynik nie mierzy trafności kategoryzacji ani zgodności dowolnych tekstów. Do powtórzenia kontroli potrzebujesz GCC i Node.js.

```sh
python examples/text9/profil.py --count 256
python examples/text9/profil.py
python -m unittest tests.test_text9_profile
```

Ucz model na poprawnych zdaniach UTF-8 po jednym w wierszu. Użyj danych, do których masz prawa. Wiersz powinien obejmować jedną samodzielną wypowiedź. Trening dopuszcza do 32 MiB tekstu w pliku i 199 999 form. Rozdziel autorów i dokumenty przed losowaniem wariantów. Dla par dokumentów po obu stronach podziału wykonaj kontrolę podobieństwa.

```python
from aim_lang.text.profile import unique_lines, check_splits

valid = unique_lines(["Spotkanie w środę."])
train = unique_lines(["Dziś pada.", "SPOTKANIE w srode!", "Dzis pada"], exclude=valid)
check_splits(train, valid)
print(train)  # ['Dziś pada.']
```

`unique_lines` porównuje słowa po NFC, usunięciu polskich znaków, zrównaniu wielkości liter, ujednoliceniu liczb i pominięciu interpunkcji. Od sześciu słów porównuje także warianty po pominięciu jednego wyrazu. Powyżej 128 słów skrócony test usuwa pojedynczy wyraz tylko na początku i końcu. Ten filtr nie rozpoznaje dowolnych parafraz. `check_splits` zatrzymuje trening przy powtórzeniu albo pustej grupie. Przechowuj niezależny zestaw końcowy poza treningiem i walidacją. Profile jakości obejmują oryginał, losowe usunięcie 40% znaków oraz usunięcie wszystkich. Każde uszkodzenie dotyczy tekstu po podziale. [Ocena wydania](ocena-9.md) podaje osobne liczby oraz ograniczenia.

## 8.2 • Okna i zakresy

```python
from aim_lang.text.profile import words

text = "W tej sprawie orzekl sad okregowy."
word = list(words(text))[4]
print(word.start, word.end, word.context)
print(text.encode()[word.start:word.end].decode())
```

Otrzymasz `21 24 ('sprawie', 'orzekl', 'okregowy', '')` oraz `sad`. Sąsiedztwo obejmuje maksymalnie dwa wyrazy po każdej stronie. Kropka, wielokropek, znaki zapytania i wykrzyknienia, koniec wiersza oraz fragmenty chronione przerywają okno. Model otrzymuje indeks 0 dla braku sąsiada, słów spoza słownika i sąsiadów krótszych niż trzy litery. Obliczaj każde okno przed podziałem rekordów na partie. Kolejna notatka zawsze zaczyna własne okno.

Adresy e-mail i typowe URL, nazwy z cyframi lub podkreśleniem, wzmianki, fragmenty między znakami grawisu i słowa ze znakami łączonymi w zakresie U+0300…U+036F są pomijane. Słowo dłuższe niż 80 znaków też stanowi barierę. Nie wszystkie składnie programów, adresów lub nazw własnych są rozpoznawane. Przy kontroli kodu używaj jawnych bloków między potrójnymi znakami grawisu.

## 8.3 • Warianty i metody odniesienia

Oryginał zajmuje pozycję 0. Dalej są słownikowe formy o tych samych literach podstawowych, z przywróconą wielkością liter. Kolejność słownika wyznacza malejąca częstość, pierwszeństwo podstawowej formy przy remisie i porządek leksykalny. Na końcu jest miejsce na unikalną propozycję [Ogonka](laboratorium-7-indeksy.md). Lista ma od 1 do 8 różnych pozycji. Już wpisany znak diakrytyczny musi pozostać bez zmian. Gdy poprawnej pisowni nie ma na liście, żaden ranking jej nie wybierze.

```python
from aim_lang.text.editor import Editor

editor = Editor()
for name, rows in editor.compare("W tej sprawie orzekl sad okregowy.").items():
    word = rows[4]
    print(name, word["choices"], word["scores"], word["suggestion"])
```

| Metoda | Co porównuje |
|---|---|
| `dictionary` | Liczbę wystąpień formy w zbiorze uczącym. |
| `ngram` | Częstość formy plus czterokrotność sumy liczebności jej par z sąsiadami w oknie. Tabele par obejmują hasła wieloznaczne. |
| `ogonek` | Surową propozycję klasyfikatora znakowego Lab 07, z zachowaniem reguł zgodności. |
| `no_context` | Tę samą sieć co `network` przy wyzerowanych sąsiadach. |
| `network` | Wektory uczone na niejednoznacznych słowach i częstość danej formy. |

`seen` zlicza wszystkie wystąpienia hasła po pominięciu polskich znaków. `known` określa liczbę form z listy występujących w słowniku. `winner` to pierwszy zwycięzca przed kontrolą pewności. `suggestion` jest podpowiedzią po kontroli. Przy remisie wybór kierowany jest do REVIEW. Oryginał pozostaje wtedy w `suggestion`. Jeśli dla nieznanego wyrazu nie ma alternatywy, wynikiem jest KEEP.

## 8.4 • Uczenie małego modelu językowego

```sh
python aim.py text build examples/text9/context.aim -o moja-wersja
python aim.py text audit moja-wersja
python aim.py text scan examples/text9/notatka.txt --model moja-wersja --method network --backend safetensors
python aim.py text scan examples/text9/notatka.txt --model moja-wersja --method network --backend onnx
```

[context.aim](../examples/text9/context.aim) jest deklaracją eksperymentalnego polecenia `aim text build`. Deklaracja określa nazwę profilu, ścieżki względem źródła i ziarno uczenia. W tym wydaniu liczba sąsiadów, rozmiar listy, wymiar wektora i próg są stałe. Zmiana np. `margin 32` na `margin 0` zatrzymuje budowę. Do własnych plików możesz użyć polecenia `python aim.py text train moje.txt --valid kontrola.txt --seed 901 -o moje-wagi`. Katalog wynikowy musi być nowy. Dołączone zasoby Lab 06 i 07 można też przekazać przez `--assets examples/text9/model`.

Wersja demonstracyjna korzysta ze [122 autorskich zdań](../examples/text9/train.txt) i [20 oddzielnych wierszy kontroli](../examples/text9/valid.txt). Zawiera 430 form. Na 74 wystąpieniach wieloznacznych słów uczy po dwa wektory o wymiarze 16. Dla każdej pozycji sumuje cztery wektory sąsiadów i oblicza iloczyn skalarny z wektorem kandydata. Dodaje wcześniejszą ocenę `round(64 × ln(1 + liczba_wystąpień))`. Wektory uczone są przez minimalizację straty softmax dla poprawnej formy, w 32 przejściach przez dane. Przy eksporcie współczynniki są mnożone przez 8 i zaokrąglane do liczb całkowitych od −31 do 31. Wybór nie opiera się na prawdopodobieństwie skalibrowanym dla nowych tekstów.

[Graf ONNX](../examples/text9/model/language.onnx) przyjmuje `int32[B,12]`. Pierwsze cztery kolumny oznaczają słowa kontekstu, kolejnych osiem to indeksy przewidzianych wariantów. Indeks 0 oznacza puste osadzenie, −1 dopełnienie na końcu listy. Indeksy słownika zaczynają się od 1 według kolejności `forms` w `lexicon.json`. Podawaj partie od 1 do 4096 okien. Niedozwolony indeks, luka w dopełnieniu albo brak oryginału daje status błędu. Więcej szczegółów zawiera [opis portów](tekst-web.md).

[SafeTensors](../examples/text9/model/language.safetensors) przechowuje trzy otwarte tensory `context`, `spelling` i `prior`. Wykonawca NumPy liczy na int32. W ONNX największa wartość bezwzględna sumy produktów jest ograniczona przez 4 × 16 × 31² = 61 504. Wszystkie częściowe sumy są całkowite i mieszczą się w dokładnym zakresie float32. Po doliczeniu przesunięcia o module do 8192 wynik nadal mieści się w int32. Różnica między dwoma najlepszymi wynikami poniżej 32 daje REVIEW. Pozostałe przypadki dają KEEP dla oryginału albo SUGGEST dla innej formy.

```python
from aim_lang.text.editor import Editor
import numpy as np

editor = Editor(backend="onnx")
row = editor.scan("W tej sprawie orzekl sad okregowy.", method="network")[4]
print(row["scores"], row["state"], row["suggestion"])
scores, best, decision, status = editor.infer(np.array([row["ids"]], dtype=np.int32))
print(int(best[0]), int(decision[0]), int(status[0]))
```

Dla dołączonej wersji wyniki to `[-6, 219] SUGGEST sąd` oraz `1 1 0`. Pythonowe `Editor.scan` domyślnie uruchamia sieć do eksperymentów. Aby odtworzyć standardowy tryb aplikacji, użyj `method="ngram"`. Parametr `--backend` wybiera wykonawcę wag. W trybie `ngram` ranking liczy kod aplikacji, a wybór wykonawcy dotyczy propozycji literowych.

W [jawnych dwunastu parach](../examples/roadmap/kontekst.py) sieć oraz n-gramy trafiły 24 z 24 słów i obie formy w każdej parze. Bez kontekstu, ze słownikiem lub samym modelem znakowym uzyskaliśmy 11 z 24 i ani jednej pełnej pary. To test regresji. Przykłady uczące powstały ze znajomością jawnych kontekstów. Do oceny użyteczności służy [niezależna próba](ocena-9.md).

## 9.0 • Co przenieść między komputerami

Skopiuj cały katalog modelu razem z `manifest.json`, `lexicon.json`, modelami liter, klasyfikatorem notatek i listami słów. Na docelowym urządzeniu z zainstalowanym AIM wykonaj `aim text audit moja-wersja` oraz `aim text scan notatka.txt --model moja-wersja --method network`. Audyt kontroluje rozmiary, zakresy, pliki, zgodność grafu z parametrami i przypięte zasoby. Nie potwierdza autorstwa ani jakości tekstów uczących. Otwieraj pakiety z wiarygodnego źródła.

Sam plik ONNX wykonuje ranking podanych indeksów. Podział tekstu, proponowanie form, walidacja zakresów i zgoda na zastosowanie zmian pozostają w programie obsługującym model. Przejście z Lab 07 wymaga przekazania tekstu do `Editor` lub konsoli. Stary rekord 243 cech i 9 indeksów liter nie jest wejściem nowego grafu. Zapisane poprawki do innej wersji notatki przeanalizuj ponownie.

```sh
python -m unittest tests.test_text9_profile tests.test_text9_graph tests.test_text9_tune tests.test_text9_queue
```
