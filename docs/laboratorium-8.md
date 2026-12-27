# Dublety · AIM Lab 08

Masz kilka wersji tego samego zdjęcia pod różnymi nazwami? **Dublety** pokazują podejrzane pary obok siebie. Porównaj szczegóły, oznacz swoją ocenę i zapisz listę. Program działa lokalnie i nie ma polecenia usuwania, przenoszenia ani nadpisywania zdjęć.

[Przykładowy raport HTML](../examples/lab8/wynik.html) · [Skąd pomysł i co wykrywa program](laboratorium-8-badanie.md) · [Pomiary AIM i C](laboratorium-8-pomiar.md)

![Dublety pokazują dwa kadry z latarnią. Po prawej brakuje żaglówki.](../examples/lab8/studio.png)

## Wypróbuj bez swoich zdjęć

Po [instalacji AIM](cli.md) w Windows uruchom [Dublety.cmd](../examples/lab8/Dublety.cmd). Skrót szuka Pythona w `.venv` projektu, następnie używa polecenia `python`. Możesz też uruchomić `python examples/lab8/studio.py` w aktywnym środowisku AIM z katalogu głównego projektu.

1. Na starcie widać przykład z sześcioma autorskimi ilustracjami. Z piętnastu porównań program wybrał siedem par. Otwiera drugą z nich. **Przyjrzyj się żaglówce**. W prawym kadrze jej brakuje, chociaż model zgłosił podobieństwo.
2. Kliknij łódkę, by powiększyć ten sam fragment obu zdjęć trzykrotnie. Ponowne kliknięcie przywraca pełne kadry. **Mapa różnic ×4** (`M`) zastępuje prawy obraz różnicą kolorów po przeskalowaniu do wspólnego rozmiaru. Jasne miejsca mogą też wynikać z kompresji lub przesunięcia.
3. Wybierz **Różne** (`2`). Strzałką w lewo wróć do pierwszej pary. Tu drugi obraz jest pomniejszoną wersją pierwszego. Wybierz **To samo** (`1`). **Nie wiem** (`3`) oznacza świadome odłożenie decyzji. **Bez oceny** (`0`) kasuje oznaczenie.
4. Filtr **Tylko bez oceny** ukrywa przejrzane pozycje. **Tylko bliskie pary** zostawia zdjęcia, dla których dodatkowa kontrola wykryła małe różnice. Wyłącz ten filtr, by nie przeoczyć kopii po silnym zmniejszeniu.
5. Użyj **Zapisz listę** (`Ctrl+S`). Domyślny HTML można otworzyć w przeglądarce i wydrukować. Wybierz rozszerzenie `.json`, jeśli chcesz później odtworzyć oceny. Program wymaga nowej nazwy pliku.

## Porównaj własne foldery

- **Jeden folder** sprawdza każdą parę jeden raz. Dla 100 zdjęć powstaje 4950 porównań.
- **Dwa foldery** zestawia tylko obrazy z różnych stron. Wskaż najpierw A, np. archiwum, potem B, np. nowe zdjęcia. Dla 100 i 20 zdjęć powstaje 2000 porównań. Nazwa pliku nie decyduje o podobieństwie.
- Przed wyborem folderów zaznacz **Z podfolderami**, jeżeli mają być uwzględnione także katalogi niżej. Wybierz rozłączne drzewa. Podczas skanowania możesz kliknąć **Przerwij**. Bieżące odczyty mogą wymagać chwili.
- Kliknięcie nazwy nad obrazem kopiuje pełną ścieżkę do schowka systemowego. Oceny dotyczą wyłącznie pary. Zaznaczenie **To samo** niczego nie zmienia na dysku.

**Powrót do ocen.** Przeskanuj ten sam zestaw zdjęć w tej samej kolejności folderów, potem kliknij **Wczytaj oceny z JSON**. Raport nie wskazuje programowi, jakie pliki otworzyć. Program sprawdza zgodność listy, w tym nazw względnych, rozmiarów i wyników, zanim przywróci oceny. To nie jest kontrola identyczności oryginalnych bajtów. Przy zmianach w kolekcji sprawdź zdjęcia ponownie. W dostarczonym przykładzie możesz wypróbować [oceny.json](../examples/lab8/oceny.json) z trzema ręcznymi ocenami. Różnice kompresji PNG na innym systemie mogą wymagać zapisania własnego raportu.

Raporty zawierają nazwy plików i ścieżki względem wybranych folderów, wymiary, rozmiary, wskazania i oceny. Nie zawierają samych obrazów, bezwzględnych ścieżek do folderów ani lokalizacji z EXIF. Sprawdź nazwy przed udostępnieniem. Raport obejmuje listę niezależnie od filtrów ekranu.

## Zakres działania i ograniczenia

| Obszar | Co trzeba wiedzieć |
|---|---|
| Formaty | JPG, JPEG, PNG i BMP do 65 megapikseli. Obrazy są wczytywane z białym tłem pod przezroczystością. Odczyt przy większym rozmiarze pomniejsza podgląd do maksymalnie 2200 px na dłuższym boku. |
| Platforma | Okno wymaga Tk. Do zdjęć Windows używa GDI+ przez [dekoder z Lab 05](../examples/lab5/images.py). Na innych systemach do obsługi plików doinstaluj Pillow w środowisku AIM poleceniem `python -m pip install Pillow`. Przykład w pamięci działa bez Pillow. |
| Limit | Do 2000 plików z obsługiwanymi rozszerzeniami łącznie. Przy nadmiarze wybierz mniejszy folder. Uwaga na pominięte pliki, np. uszkodzone obrazy. Ich lista trafia do raportu po udanym skanowaniu. |
| Wyniki | Najwyżej 1000 par o najmniejszej sumie różnic trafia do listy i raportu. Przy większej liczbie wskazań wybierz mniejsze zbiory. |
| Jakość | Warianty po mocnym kadrowaniu, obrocie lub odbiciu mogą zostać pominięte. Obrazy o podobnych barwach i układzie mogą zostać połączone błędnie. Rozdzielczość i wielkość pliku nie przesądzają o jakości. Nie traktuj wyniku jako podstawy do automatycznego kasowania. |

## Jak czytać ocenę

Graf AIM wybiera **Podobna para**, **Zgodna miniatura** albo pominięcie. Zgodność dotyczy jedynie małej siatki 8 × 8. Dwa różne pliki mogą mieć identyczną siatkę. Wartość 255 sygnalizuje wadliwy rekord.

Po wybraniu listy druga kontrola porównuje uśrednione RGB na siatce 32 × 32. Od różnic kanałów odejmuje ich medianę, by ograniczyć wpływ przesunięcia koloru. Program podaje średnią oraz największą bezwzględną różnicę po korekcji. **Bliska para** wymaga średniej do 4, maksimum do 32, przesunięcia koloru do 20 i rozpiętości co najmniej 20 w przynajmniej jednym kanale każdego obrazu. To heurystyka. Etykiety **Sprawdź detale**, **Zmiana barwy** oraz **Mało szczegółów** pomagają zdecydować, gdzie przyjrzeć się uważniej.

[W próbach kontrolnych](laboratorium-8-badanie.md) wszystkie 10 pomniejszonych wersji ilustracji trafiło na listę, ale filtr bliskich par ukrył wszystkie 10. Używaj go tylko do rozpoczęcia przeglądu.

## Wiersz poleceń

W środowisku AIM wykonaj wybrany przykład. Katalog demonstracyjny i pliki raportów muszą mieć nowe nazwy.

```powershell
python examples/lab8/studio.py --demo-dir probne-zdjecia
python examples/lab8/studio.py probne-zdjecia --report przeglad.html
python examples/lab8/studio.py "D:\Zdjęcia" "D:\Do sprawdzenia" --recursive
python examples/lab8/studio.py probne-zdjecia --engine numpy --model safetensors --report lista.json
```

Z `--report` program pracuje bez okna. Pominięcie folderów uruchamia przykład w pamięci. Raport z katalogu demonstracyjnego może mieć inną kolejność par niż pokaz w pamięci, bo wczytywanie katalogu porządkuje pliki według nazw.

Domyślny `--engine auto` łączy kod [C](../examples/lab8/reference.c) przygotowujący pary z [modelem ONNX](../examples/lab8/pairs.onnx). Gdy w PATH jest GCC, start obejmuje kompilację C do tymczasowej biblioteki lokalnej, usuwanej po zakończeniu. W razie braku GCC lub błędu budowy tryb automatyczny korzysta z NumPy. Wybierz `--engine numpy`, żeby pominąć kompilację, lub `--engine native`, żeby wymagać C. W obu wariantach decyzje podejmuje ten sam graf AIM. Użyj `--model safetensors`, aby wybrać [drugi format](../examples/lab8/pairs.safetensors).

## Kod AIM, trening i testy

[Program pairs.aim](../examples/lab8/pairs.aim) dostaje 128 bajtów na parę. Pierwsze 64 to bezwzględne różnice jasności po odjęciu średniej obrazu. Następne 64 to największa z różnic kanałów R, G i B w danym polu. Wartości są ograniczone do 63. Wejście ma typ `uint8[B,128]`, wyjście `uint8[B,1]` oraz `length` i `status` typu `int64[B]`.

Dla zera we wszystkich polach program zwraca 2, dla błędnego zakresu 255. W pozostałych przypadkach wybór 0 lub 1 należy do sieci 128 → 24 → 2 z aktywacją ReLU. [Trening](../examples/lab8/train.py) wykorzystuje 8192 autorskie pary syntetyczne, 28 epok algorytmu Adam i ziarno 804. Po przeskalowaniu wagi przechowują wartości całkowite w float32. Kompilator włącza [te wagi](../examples/lab8/weights.safetensors) do obu artefaktów. Wszystkie operacje na plikach, [porcjowanie par](pomysly/aim-lab.md), dodatkową kontrolę, przegląd i zapis wykonuje aplikacja.

```powershell
python aim.py verify examples/lab8/pairs.aim --rows examples/lab8/pairs.csv --json
python aim.py test examples/lab8/pairs.aim examples/lab8/pairs.test.csv
python -m unittest discover -s tests -p test_lab8_pairs.py -v
python examples/lab8/audit.py
```

Dla czterech wierszy CSV oczekuj kolejno `[2]`, `[1]`, `[0]` i `[255]`. Test integracji z C wymaga GCC, a sprawdzanie folderów wymaga dekodera PNG. Bez tych zależności odpowiednie testy są pomijane.

Jeśli chcesz samodzielnie odtworzyć modele, w kopii repozytorium wykonaj `python examples/lab8/train.py` i `python aim.py build examples/lab8/pairs.aim`. Polecenia nadpisują wagi i pliki wykonawcze. Wahania obliczeń zmiennoprzecinkowych podczas treningu mogą prowadzić do różnic na innym sprzęcie.
