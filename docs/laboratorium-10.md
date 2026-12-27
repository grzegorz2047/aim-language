# AIM Lab 10 · Rysik

Z odręcznych kresek zbudujesz prosty diagram do prezentacji. Szkicujesz jeden znak na raz, sprawdzasz propozycję i zapisujesz czysty plik SVG. Do wyboru jest 12 znaków. Rysik działa lokalnie i nie wymaga konta.

![Przykładowy schemat z dwunastu odręcznych znaków](../examples/lab10/rysunek.svg)

[Wersja w przeglądarce](laboratorium-10-web.md) pozwala od razu narysować i pobrać jedną ikonę. Wersja okienkowa pozwala składać planszę z wielu symboli. [Wyniki porównania z C](laboratorium-10-pomiar.md) obejmują też koszt utworzenia całego pliku.

## Papier i pisak

W środowisku z zainstalowanymi zależnościami AIM i Tk otwórz na Windows [Rysik.cmd](../examples/lab10/Rysik.cmd). Z katalogu głównego projektu możesz też wykonać polecenie

```console
python examples/lab10/rysik.py
```

1. Narysuj poziomą linię, podnieś pisak i dorysuj grot z prawej. Wszystkie kreski od ostatniego zatwierdzenia tworzą jeden znak. **Cofnij kreskę** usuwa jeden ślad, **Esc** porzuca cały bieżący szkic.
2. Naciśnij **Enter**. Sprawdź propozycję i wybierz kolor. Jeśli propozycja jest błędna lub model odmówił, wskaż symbol na liście.
3. Kliknij **Wstaw znak**. Zacznij nowy szkic tam, gdzie ma się znaleźć kolejna ikona. Pomyłkę usuniesz przyciskiem **Cofnij ostatni znak**.
4. Zatwierdź lub porzuć ostatni szkic i wybierz **Nowy plik SVG…**. Podaj nieistniejącą nazwę. Eksport zawiera zatwierdzone znaki i kolory na przezroczystym tle. Rysik nie zapisuje historii ruchów ani nie otwiera ponownie SVG do edycji.

## Przetwarzanie bez okna

Wybierz nowe nazwy wyników. Pierwsze polecenie przetwarza [przykładowe punkty](../examples/lab10/szkic.json) wbudowanego przykładu przez [model ONNX](../examples/lab10/rysik.onnx). Drugie używa [programu SafeTensors](../examples/lab10/rysik.safetensors).

```console
python examples/lab10/rysik.py -o schemat.svg
python examples/lab10/rysik.py --input examples/lab10/szkic.json --engine safetensors -o druga-kopia.svg
```

Aby przygotować własną strzałkę, zapisz poniższy tekst jako `moja.json` i zastąp ścieżkę po `--input`.

```json
[
  [
    [[40,100],[150,100]],
    [[95,50],[150,100],[95,150]]
  ]
]
```

Kolejne poziomy JSON to plansza, znak, ślad i punkt `[x,y]`. Początek układu jest w lewym górnym rogu. X mieści się w zakresie 0…760, Y w 0…520. Dłuższy bok znaku musi mieć co najmniej 8 jednostek. Plik może mieć do 1 MiB i zawierać 1…256 symboli po maksymalnie 8192 punkty. Bardzo zawiłe linie mogą przekroczyć dodatkowy limit 25 000 próbek po skalowaniu. Odrzucony symbol zatrzymuje eksport całej strony. Przed przekazaniem diagramu dalej sprawdź wszystkie znaki.

## Co zwraca AIM

[Program](../examples/lab10/rysik.aim) czyta jeden rekord `uint8[256]` na znak. Aplikacja centruje ślady, skaluje je i mierzy na siatce 16 × 16 ilość tuszu od 0 do 255. Kolejność to wiersze od góry, w każdym od lewej. AIM wybiera najbliższy z 208 prototypów i dzieli jego indeks całkowicie przez 16. Wynik to jeden bajt kodu wraz z długością 1 i statusem 0.

| Kod | Znaczenie |
|---|---|
| 0, 1, 2, 3 | Koło, prostokąt, trójkąt, romb |
| 4, 5, 6, 7 | Strzałka w górę, w prawo, w dół, w lewo |
| 8, 9, 10, 11 | Plus, krzyżyk, potwierdzenie, gwiazda |
| 12 | Nie rozpoznano. To poprawna odpowiedź programu. |

Wbudowane [wagi](../examples/lab10/centers.safetensors) powstały z 3328 sztucznych szkiców wygenerowanych z ziarnem 1010. W obrębie klasy algorytm Lloyda dobiera 16 środków w maksymalnie 10 powtórzeniach. W ostatniej klasie jest 14 środków oraz dwa dodatkowe wzorce kontrolne dla pustej i wypełnionej siatki. Zaokrąglamy środki do wielokrotności 4 w zakresie 0…252. Dla wektora wag `w` prototyp ma postać `4w`. Maksymalizacja `x·w − 2‖w‖²` daje ten sam wybór co minimalizacja kwadratu odległości od `4w`. Remis wygrywa pierwszy indeks.

Wyjście jest propozycją. W próbie trudnych wariantów generatora model poprawnie sklasyfikował 3942 z 4160 znaków. To nie jest pomiar na odręcznych notatkach ludzi. Pojedyncza pozioma kreska potrafi zostać uznana za plus. Model nie rozpoznaje tekstu, nie rozdziela wielu znaków w jednym szkicu i nie poprawia dowolnych ilustracji. Gotowe kontury dla wskazanej klasy oraz ich zapis do SVG realizuje aplikacja.

## Odtworzenie

Poniższe dwa pierwsze polecenia zastępują wygenerowane modele i próbki w katalogu laboratorium. Do normalnej pracy wystarczą dołączone pliki. Testy CLI porównają 14 wejść z oczekiwanymi bajtami w obu formatach.

```console
python examples/lab10/train.py
python examples/lab10/lower.py
python aim.py test examples/lab10/rysik.aim examples/lab10/rysik.test.csv
python -m unittest -v tests.test_lab10_rysik
```

Opcja `--engine integer` wybiera eksperymentalny graf całkowitoliczbowy. Opcja `--engine lowered4` generuje i kompiluje kod C w katalogu tymczasowym na czas uruchomienia. Wymaga GCC i AVX2. Koszt kompilacji przewyższa możliwą oszczędność przy zwykłym szkicowaniu, dlatego domyślnie działa ONNX.
