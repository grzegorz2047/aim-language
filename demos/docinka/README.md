# Docinka · plan cięcia listew

Masz odcinek o długości 910 mm i chcesz zbudować regał. Czy wystarczą dwie nowe listwy, czy trzeba kupić trzy? **[Otwórz Docinkę](Docinka.html)**. Jeśli oglądasz kod na GitHubie, pobierz sam plik `Docinka.html` i otwórz go w przeglądarce z obsługą JavaScript i WebAssembly. Aplikacja działa bez sieci, instalacji, konta i serwera.

## Sprawdź w minutę

1. Zostaw przykład **Domowy regał**. Do wykonania są po dwa elementy 1450, 820 i 450 mm. Nowa listwa ma 2400 mm, a szerokość każdego cięcia wynosi w przykładzie 3,2 mm.
2. Na posiadanym odcinku Z1 o długości 910 mm mieszczą się oba łączniki po 450 mm. Dwa cięcia zabierają 6,4 mm. Zostaje 3,6 mm.
3. Na każdej z dwóch nowych listew N1 i N2 mieszczą się bok oraz półka. Po odjęciu dwóch rzazów pozostaje po 123,6 mm.
4. Usuń Z1 przyciskiem **×**. Liczba nowych listew wzrośnie z dwóch do trzech. Przywróć przykład w polu **Przykłady**.

W drugim przykładzie, **Odcinki na styk**, dwie części po 499 mm mieszczą się na listwie 1000 mm przy jednym rzazie 2 mm. Zmień rzaz na 3 mm. Teraz potrzeba dwóch listew. W przykładzie **Jak zmieścić sześć części?** zerowy rzaz pozwala łatwo sprawdzić wynik na papierze. Odcinki 600 + 200 + 200 oraz 500 + 300 + 200 mieszczą się na dwóch listwach 1000 mm. Gdyby zacząć od 600 + 300 i 500 + 200 + 200, ostatnia część wymagałaby trzeciej listwy.

## Własny projekt

1. Kliknij **Wyczyść**. Dla jednego rodzaju materiału wpisz długość nowej listwy i rzaz. Rzaz to szerokość materiału usuwanego przy jednym cięciu. Ustaw rzeczywistą wartość dla swojego projektu.
2. Jeśli masz już fragmenty o tym samym profilu, wybierz **Dodaj odcinek**. Każdy fizyczny fragment wprowadź raz. Możesz zaznaczyć **Użyj tylko posiadanych odcinków**, aby sprawdzić możliwość wykonania bez zakupów.
3. Wpisz nazwę, długość i liczbę potrzebnych części. Nazwa jest opcjonalna. Przycisk **Dodaj wymiar** tworzy następny wiersz. Na małym ekranie użyj **Zobacz plan**.
4. Liczby obok liter A, B, C odpowiadają wymiarom z formularza. Numeracja 1/2, 2/2 odróżnia kopie tego samego elementu. Z oznacza zapas, N nową listwę. Paski mają wspólną skalę. Ciemna kreska zaznacza rzaz, kreskowane pole pokazuje pozostałość. Wąskie fragmenty odczytasz z liczb pod paskiem.
5. Zaznaczaj gotowe części. Po pierwszym zaznaczeniu aplikacja blokuje edycję, żeby przypadkowo nie zmienić rozkładu. Odznacz wszystkie części albo wybierz **Odblokuj edycję** i potwierdź wyczyszczenie oznaczeń.
6. **Zapisz projekt** pobiera `docinka.json` z wymiarami, układem i oznaczeniami wykonania. **Otwórz projekt** sprawdza poprawność danych i ponownie liczy plan. W przypadku innego przydziału lub długości odrzuca niespójny plik. **Drukuj / PDF** otwiera okno drukowania przeglądarki. Jeśli system oferuje druk do PDF, możesz zachować plan w tej formie.

Program niczego nie wysyła i nie przechowuje zmian po odświeżeniu lub zamknięciu karty. Pobrany projekt jest zwykłym plikiem tekstowym z wpisanymi przez Ciebie nazwami. Nie wpisuj do niego danych, których nie chcesz umieścić na wydruku lub przekazać razem z plikiem.

## Założenia i ograniczenia

- Długości wynoszą od 0,1 do 6553,5 mm, rzaz od 0 do 25,5 mm. Użyj przecinka lub kropki i maksymalnie jednej cyfry po separatorze. Liczba sztuk musi być całkowita.
- Jeden projekt obejmuje do 12 potrzebnych sztuk i do 6 posiadanych odcinków. Dokupywane listwy mają jedną wspólną długość. Nazwa części może mieć do 28 znaków liczonych w jednostkach UTF-16. Limit pliku JSON to 16 KiB.
- Każdy element powstaje z jednej listwy, bez łączenia. Zakładamy proste cięcia i użyteczne końce. **Zaplanuj osobno** ukosy, wykończenie, wady, tolerancje i naddatki. Docinka nie uwzględnia szerokości desek, powierzchni płyt ani cen.
- Dla grupy złożonej z `n` elementów potrzeba co najmniej `n − 1` cięć. Jeśli elementy i te cięcia zajmują całą listwę, kolejne cięcie jest zbędne. W pozostałych przypadkach plan wymaga miejsca na jeszcze jeden pełny rzaz. Odrzuca wariant wymagający usunięcia fragmentu węższego niż rzaz na samym końcu.
- Pozostałości obejmują końcówki z użytych listew. Aplikacja osobno wymienia całe niewykorzystane odcinki zapasu. Krótkie pozostałości mogą nie nadawać się do dalszego użycia.
- Diagram jest poglądowy. Rzaz węższy od piksela może być zaznaczony grubszą linią, a przy zerowym rzazie części oddziela biała kreska. Korzystaj z podanych liczb. Przed zakupem i pracą zweryfikuj rzeczywiste wymiary, profil i warunki wykonania.

## Skąd pomysł

[Kalkulator PoliczRemont](https://policzremont.pl/kalkulatory/kalkulator-listew/) opisuje oszacowanie liczby pełnych listew z obwodu pomieszczenia, otworów i zapasu. [Poradnik AdOperam z 26 października 2026 r.](https://adoperam.com.pl/jak-obliczyc-liczbe-listew-sztukateryjnych-do-pokoju) wskazuje, że przy takim samym metrażu różne zestawy długości mogą wymagać zakupu innej liczby listew. Artykuł jest oznaczony jako sponsorowany. To źródła opisujące praktyczny problem. Wyniki Docinki sprawdzamy osobno. Podane oszczędności dotyczą tylko przyjętych wymiarów i modelu cięcia.

## Co liczy AIM

[listwa.aim](listwa.aim) sprawdza, czy konkretna grupa części mieści się na jednej listwie. Wyznacza liczbę cięć, długość części, materiał zużyty na rzaz, pozostałość i koszt służący do porównania układów. To jawne, deterministyczne reguły. Kompilator tworzy [wagi SafeTensors](listwa.safetensors), [ONNX](listwa.onnx) i [WebAssembly](listwa.wasm) na podstawie planu SafeTensors. Nie ma treningu na projektach użytkowników.

Interfejs podaje długości jako całkowite dziesiąte części milimetra. Wejście ma 30 bajtów. Zawiera 12 długości, maskę wybranych sztuk i długość materiału jako `u16le`, a następnie dwa bajty określające rzaz oraz źródło materiału. Wynik ma 12 bajtów. Kod 0 odrzuca grupę, 1 oznacza dopasowanie na styk, 2 oznacza dodatkowe cięcie na końcu. Dalej są liczba cięć, trzy długości jako `u16le` i czterobajtowy klucz kosztu.

[Planista JavaScript](planner.js) tworzy grupy i wywołuje dla nich moduł AIM w Wasm. Korzystając z programowania dynamicznego, składa rozłączne grupy w kompletny plan. Najpierw rozważa dowolną liczbę nowych listew. Potem dla każdego kolejnego odcinka z zapasu sprawdza wszystkie dopuszczalne sposoby użycia go dokładnie raz albo pominięcia. To uwzględnia każdy podział na listwy w granicach opisanych założeń. Nie ma zastępczej implementacji kryterium dopasowania w interfejsie.

Klucz pojedynczej grupy ma wartość `zakup × 2²⁴ + długość materiału × 16 + liczba cięć`. W całym projekcie powstaje do 12 cięć i do 12 użytych listew po najwyżej 65 535 jednostek. Niższe składniki sumy nie mogą zmienić kolejności wyższych. Dlatego najmniejsza suma kluczy daje kolejno najmniej nowo kupionych listew, najmniejszą długość użytego materiału i najmniej cięć. Równorzędnych układów może być kilka. Zawsze pokazujemy jeden.

## Odtworzenie i testy

W środowisku AIM wykonaj z katalogu projektu podane polecenia. Testy Wasm i całego planisty wymagają Node.js. Do uruchomienia testu przeglądarek użyj Playwright z `site/node_modules` z zainstalowanymi przeglądarkami.

```console
python -B demos/docinka/build.py
python -B -m unittest discover -s demos/docinka -v
node demos/docinka/check.mjs
node demos/docinka/check.mjs --firefox
```

Budowa bez flagi odtwarza trzy pliki modelu i samodzielny HTML. Szablon `page.html` wymaga kompilacji. Dla GitHub Pages można wygenerować samą stronę.

```console
python -B demos/docinka/build.py --output dist/site/docinka.html
node demos/docinka/check.mjs dist/site/docinka.html
node demos/docinka/check.mjs dist/site/docinka.html --firefox
```

[Testy modelu](test_docinka.py) porównują 8198 przypadków z niezależnym liczeniem w Pythonie, w tym wszystkie 4096 masek dla jednego zestawu długości, próby graniczne i błędne wejścia. Dodatkowo porównują 200 małych projektów z osobnym przeglądem wszystkich przydziałów do listew, także bez zakupów i bez rozwiązania. [Test przeglądarkowy](check.mjs) otwiera plik bez sieci, sprawdza m.in. oba rodzaje cięcia końcowego, wczytywanie poprawnego i uszkodzonego projektu, zachowanie oznaczeń, klawiaturę, emulowany dotyk, układ do druku i szerokości 320–1250 px. To testy programu na komputerze. Nie wykonywaliśmy fizycznego cięcia.
