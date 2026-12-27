# Pracownia mozaiki · AIM Lab 05

Zamień zdjęcie w policzony wzór do układania koralików lub haftu krzyżykowego. Wybierz dostępne kolory, popraw szczegóły i wydrukuj osobne arkusze z symbolami. Każde pole odpowiada jednemu elementowi. Program działa lokalnie.

**Chcesz od razu coś ułożyć?** Pobierz [gotowy wzór tukana](../examples/lab5/wzor.html) i otwórz plik HTML w przeglądarce. Otrzymasz listę 21 kolorów i sześć arkuszy na 2352 elementy. Do użycia tego pliku wystarcza przeglądarka.

![Pracownia mozaiki z wzorem tukana i liczbą potrzebnych elementów](../examples/lab5/studio.png)

## Uruchomienie

W Windows kliknij dwukrotnie [Mozaika.cmd](../examples/lab5/Mozaika.cmd) w folderze `examples\lab5`. Skrót korzysta z Pythona w `.venv` projektu albo z polecenia `python`. Program otwiera przykładowego tukana. Możesz też przeciągnąć plik zdjęcia na skrót.

Jeżeli dopiero przygotowujesz środowisko, w katalogu głównym AIM wykonaj w PowerShellu

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\examples\lab5\Mozaika.cmd
```

Okno wymaga Tk. Windows używa systemowego dekodera GDI+ do plików JPG, PNG, GIF i BMP. Na innych systemach uruchom `python examples/lab5/studio.py` z aktywnego środowiska AIM. Do zdjęć JPG i odczytu własnych plików bez okna doinstaluj tam Pillow poleceniem `python -m pip install Pillow`. Przy działającym Tk pliki PNG i GIF można otwierać w oknie również bez Pillow.

## Od zdjęcia do wzoru

1. Kliknij **Otwórz** (`Ctrl+O`) i wskaż zdjęcie. Najlepiej sprawdza się prosty kadr z dużym motywem i kontrastowym tłem. Zdjęcia do 65 megapikseli są obsługiwane w orientacji poziomej i pionowej. Przezroczyste miejsca dostają białe tło.
2. Ustaw **Dłuższy bok** od 24 do 160 pól. Drugi wymiar program dobierze z proporcji obrazu. Przy 56 × 42 polach i rozstawie koralików 5 mm wzór ma około 28 × 21 cm. Porównaj zakładki **Zdjęcie** i **Mozaika**.
3. Zacznij od przejść **Bez**. Przy łagodnym gradiencie wypróbuj **Łagodne** lub **Mocne**. Sąsiednie pola mogą wtedy naprzemiennie przyjmować różne barwy.
4. Klikaj kolory dostępne po prawej, by wyłączyć te, których nie masz. Przynajmniej jeden musi zostać. **Ogranicz do 8** zostawia do ośmiu najczęściej użytych kolorów i ponownie przelicza wzór. To szybka reguła, która może zgubić drobny akcent, np. błysk w oku. Przycisk **Włącz wszystkie** przywraca pełną paletę.
5. Kliknij pole wzoru, a potem aktywny kolor z palety. `Esc` anuluje wybór pola. Prawy przycisk na polu przywraca kolor dobrany przez AIM. Liczby w palecie uwzględniają wszystkie poprawki.
6. **Zapisz PNG** (`Ctrl+S`) zapisuje obraz mozaiki bez siatki. **Arkusze do druku** (`Ctrl+P`) zapisują samodzielny HTML. Otwórz go w przeglądarce, wybierz **Drukuj / PDF**, format A4, układ pionowy i w razie potrzeby wyłącz nagłówki i stopki przeglądarki. Pierwsza strona zawiera legendę i listę materiałów. Kolejne mają po maksymalnie 24 × 24 pola z numeracją całego wzoru. Symbole sprawdzają się też na wydruku czarno-białym.

**Zachowanie poprawek.** Zmiana przejść tonalnych zachowuje poprawki. Wyłączenie koloru usuwa jego poprawki, a zmiana rozmiaru siatki usuwa wszystkie. **Cofnij** (`Ctrl+Z`) przywraca do 32 poprzednich zmian w bieżącej sesji. HTML zawiera podgląd wzoru i nazwę otwartego pliku bez rozszerzenia.

Paleta ma 24 autorskie barwy RGB. Nazwy i kody są orientacyjne. Przed zakupem sprawdź próbki producenta. Liczby dotyczą pól wzoru, do zamówienia dolicz własny zapas. Przy hafcie jedno pole oznacza krzyżyk, a potrzebna długość nici zależy od tkaniny i techniki.

## Jak wrócić do pracy bez oryginalnego zdjęcia

Kliknij **Zapisz projekt** (`Ctrl+Shift+S`) i wybierz plik `.mozaika`. Możesz przenieść go na inny komputer i użyć tam **Otwórz** lub przeciągnąć plik na skrót. Wrócą rozmiar, tryb przejść, dostępne kolory i wszystkie ręczne poprawki. Kropka w tytule okna oznacza niezapisane zmiany. Przed zamknięciem lub zmianą pliku edytor zapyta o ich zapis.

Projekt zawiera uśrednione RGB każdego pola, więc **motyw zdjęcia może pozostać rozpoznawalny**. Nie przechowuje oryginalnego pliku, jego nazwy, ścieżki, danych aparatu ani historii cofania. Po otwarciu widok **Pola RGB** pokazuje zapisaną siatkę przed doborem kolorów. Możesz zmienić jej rozmiar, ale powiększenie nie odzyska szczegółów zdjęcia. Jeśli potrzebujesz dokładniejszego wzoru, ponownie otwórz oryginał.

Format `aim.mozaika/1` to dokument JSON UTF-8 do 512 KiB. Program przed ponownym wyliczeniem kolorów sprawdza schemat, wymiary, zgodność palety, aktywne barwy, długość i kodowanie danych RGB oraz współrzędne i kolory poprawek. Przerwane lub błędne pliki nie zastępują otwartego projektu.

## Eksport bez okna

Z aktywnego środowiska AIM uruchom jeden z poniższych przykładów. Podaj **nowy** katalog na `mozaika.png` i `arkusze.html`. Program odmówi zapisu do istniejącego katalogu.

```powershell
python examples/lab5/studio.py --export dist/lab5-tukan
python examples/lab5/studio.py "C:\Zdjęcia\wakacje.jpg" --edge 72 --level 1 --export dist/lab5-wakacje
python examples/lab5/studio.py projekt.mozaika --export dist/lab5-poprawki
```

Bez pliku program sam tworzy [rysunek tukana](../examples/lab5/art.py). Parametr `--edge` przyjmuje 24, 40, 56, 72, 96, 120 lub 160. Poziomy `--level` to 0, 1 i 2 w kolejności widocznej w oknie. Projekt `.mozaika` używa własnych ustawień, niezależnie od tych dwóch parametrów.

## Co robi AIM

[Program mosaic.aim](../examples/lab5/mosaic.aim) dostaje dla każdego pola 30 bajtów. W rekordzie `Pixel` są trzy składowe RGB, współrzędne x i y od zera, tryb przejść oraz 24 flagi dostępności kolorów. Graf AIM sprawdza maskę i tryb, wylicza lokalną korektę według macierzy Bayera 4 × 4 i wywołuje klasyfikator `swatch`. Polecenie `emit` zwraca bajt od 0 do 23. Pusta maska, flaga większa od 1 lub tryb powyżej 2 dają bajt 255, długość 1 i status 0. To jawny sygnał błędnych danych w samym programie.

Wagi [swatch.safetensors](../examples/lab5/swatch.safetensors) są obliczone z [palety](../examples/lab5/palette.py) według wzoru w [build.py](../examples/lab5/build.py). Model jest liniowy i nie wymaga treningu. Minimalizuje koszt `3·ΔR² + 6·ΔG² + 2·ΔB²`. Każdy kanał przed porównaniem dostaje przesunięcie `(2·Bayer − 15)·tryb` z zakresu od −30 do 30, bez obcinania wartości. Przy identycznym wyniku wygrywa wcześniejszy kolor. Premia 1 000 000 dla aktywnej próbki przewyższa największy możliwy koszt 893 475. Dzięki temu model może bezpiecznie pominąć niedostępne materiały.

[Warstwa w Pythonie](../examples/lab5/mosaic.py) odczytuje i zmniejsza fotografię, grupuje piksele w pola, uruchamia gotowy [graf ONNX](../examples/lab5/mosaic.onnx), nakłada ręczne korekty, liczy materiały i składa wydruki. Program korzysta z jednego wątku obliczeniowego ONNX Runtime. [SafeTensors](../examples/lab5/mosaic.safetensors) jest drugim formatem wykonawczym sprawdzanym przez testy.

## Odtworzenie i sprawdzenie

Gotowe wagi są w repozytorium. Do użycia programu wystarcza uruchomienie go. Po zmianie palety odbuduj wagi i skompiluj program w katalogu głównym AIM.

```powershell
python examples/lab5/build.py
python aim.py build examples/lab5/mosaic.aim
python aim.py test examples/lab5/mosaic.aim examples/lab5/mosaic.test.csv
python -m unittest discover -s tests -p test_lab5_mosaic.py -v
```

W dostarczonej wersji pięć przypadków CSV sprawdza oczekiwane bajty w obu formatach, w tym `[255]`. Testy Pythona weryfikują m.in. różne maski w obrębie jednego obrazu, remisy, edycję i cofanie, pliki do wydruku oraz zgodność z wariantem [AIM 5](../examples/lab5/ascii.aim) kodującym indeks jako dwie cyfry. Próba porównawcza z C wymaga GCC. Bez GCC ten test jest pomijany.

Dla siatki 56 × 42 i pełnej palety standardowy AIM dobierał kolory w 1,49 ms, a najszybsze C w 0,027 ms. To czas samego rozpoznania pól z przygotowanych rekordów. [Metoda pomiaru, koszty przygotowania i wnioski dla AIM](laboratorium-5-pomiar.md).
