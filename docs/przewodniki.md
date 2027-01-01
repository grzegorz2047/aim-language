# Przewodniki i starsze przykłady

Lista zebrana według wydań. Na początek lepsze są [README](../README.pl.md), [kurs](https://grzegorz2047.pl/aim-language/kurs.html) i [katalog przykładów](https://grzegorz2047.pl/aim-language/katalog.html).

**AIM 26.0** · [Nowości i aktualizacja](aim-26.md) · [Funkcje w osobnych plikach](funkcje-net-25.md) · [Nowe nazwy modułów](nazwy-modulow.md)

**AIM 25.0** · [Nowości, pierwsza próba i ograniczenia](aim-25.md) · [Funkcje w kodzie z ONNX](funkcje-net-25.md) · [Krótszy zapis wag](macierz-net-25.md) · [Grafy ze stanem](multi-net-25.md) · [Wybór oferty po indeksie](aim-6.0.md#wybór-oferty-po-indeksie)

**AIM 24.0** · [Spakuj model GGUF bezstratnie albo wyodrębnij pojedynczy filtr jako kod AIM](gguf-24.md). Polecenie `aim gguf pack` porównuje odtworzone bajty z oryginałem. Polecenie `aim gguf extract` tworzy program `net` z wektorami `vector_f32` i testuje go na CPU. W przykładzie wystarcza plik utworzony przez [generator danych](../tools/gguf_demo24.py).

**AIM 23.0** · [Przetłumacz ONNX na edytowalny kod AIM i sprawdź każdą warstwę](onnx-net-23.md). Polecenie `aim convert` generuje program `net`, zapisuje wagi i wskazuje ewentualne fragmenty `graph`. [Przykładowy program napisany ręcznie](../examples/net/energia.aim) oblicza sumę kwadratów trzech próbek. Sieć może też [wybierać jedną z dwóch części warunkiem `if`](onnx-net-23.md#warunek-if). Jedna sieć może dawać [kilka wyników](onnx-net-23.md#kilka-wyjść). Model zapisany dla dowolnej długości zamienisz po [podaniu jej w `--dim`](onnx-net-23.md#sieć-dla-dowolnej-długości).

**AIM 22.2** · [Które testy pominął program?](aim-222.md) · [Testy funkcji i całego programu](test-programu.md)

**AIM 22.1** · [Czy zdążę odebrać przesyłkę?](https://grzegorz2047.pl/aim-language/dojazd221.html) · [Kurs z ćwiczeniem](https://grzegorz2047.pl/aim-language/kurs.html#dojazd221) · [Co się zmieniło](aim-221.md) · [Zbuduj własny formularz offline](pakowanie-221.md)

**AIM 22.0** · [Czy zdążę po paczkę?](https://grzegorz2047.pl/aim-language/paczka22.html) · [Od źródła do decyzji](aim-22.md) · [Poprawianie wiedzy](odswiez-22.md) · [Pomiary uczenia](badanie-22.md)

**AIM 21.0** · [Zwroty w bibliotece](https://grzegorz2047.pl/aim-language/zwroty21.html) · [Zbuduj własnego asystenta](aim-21.md) · [Pola i odczyty](fakty-21.md) · [Testy rozmów](../demos/zwroty21/rozmowy.json)

**AIM 20.0** · [Zapytaj asystenta kursu](https://grzegorz2047.pl/aim-language/kurs20.html) · [Czat, nauka i otwarte wagi](aim-20.md) · [Odświeżanie wiedzy](odswiezanie-20.md) · [Pomiary AIM Lab](semantyka-20.md)

**AIM 19.0** · [Sprawdź termin odbioru w przeglądarce](https://grzegorz2047.pl/aim-language/odbior19.html) · [Decyzje z wielu źródeł i testy](aim-19.md) · [Funkcje i importy](jezyk-18-1.md)

**Nowości AIM 18.0** · [Porównaj ceny paczek](https://grzegorz2047.pl/aim-language/cena-za-kilogram.html) · [Próg temperatury w kursie](https://grzegorz2047.pl/aim-language/kurs.html#prog-temperatury) · [Od JSON do działającego modelu](aim-18.md) · [Zakresy i jednostki](miary-18.md)

**AIM Lab** · [Zaimportuj Qwena i naucz model na podstawie cytatu](nauka-18.md) · [Próby odczytu nagłówków dokumentów](../demos/naglowki18/README.md)

**Wypróbuj nowe prototypy** · [Spacer i rozmowa z Tokio](https://grzegorz2047.pl/aim-language/spacer.html) · [Docinka • rozplanuj listwy](https://grzegorz2047.pl/aim-language/docinka.html) · [Nauka z cytatów i korekt](../demos/uczenie17/README.md)

**[Naucz się AIM w przeglądarce](https://grzegorz2047.pl/aim-language/kurs.html)** · [Podręcznik z wyszukiwarką](https://grzegorz2047.pl/aim-language/kurs.html#poradniki) · [Długie nagrania WAV](https://grzegorz2047.pl/aim-language/nagrania.html)

[Przewodnik 17.0](aim-17.md) · [REST i pliki ustawień](rest-16.md) · [Historia i powtórzenie](historia-16.md) · [Lokalne API modelu](serwer-16.md) · [Eksperymentalna nauka z korekt](nauka-17.md) · [Wyniki 220 prób](../demos/proba17/README.md)

**[Okruch · zaplanuj dwa posiłki](https://grzegorz2047.pl/aim-language/okruch.html)** · [Porównaj tabelę](https://grzegorz2047.pl/aim-language/tabela.html) · [Przejdź od N0 do N2](https://grzegorz2047.pl/aim-language/pokolenia.html) · [Sprawdź 10 błędnych propozycji](https://grzegorz2047.pl/aim-language/lekcje15.html)

**[Przewodnik 15.0](aim-15.md)** · [Własny HTML z CSV](tabela.md) · [Formularze i jednostki](schemat.md) · [Korekty, ocena i cofnięcie](ewolucja.md)

**[Półka · sprawdź stan magazynu](https://grzegorz2047.pl/aim-language/polka.html)** · [Czy wystarczy 17 pomiarów?](https://grzegorz2047.pl/aim-language/nauka.html#obserwacja) · [Plan 14.0](plan-14.0.md) · [Plan 15.0](plan-15.0.md)

**[Zobacz, jak AIM dobiera następne pytanie](https://grzegorz2047.pl/aim-language/nauka.html)** · [Duet z Qwen](https://grzegorz2047.pl/aim-language/lab13.html) · [Przewodnik 13.0](aim-13.md)

**[Napisz program w AIM Playground](https://grzegorz2047.pl/aim-language/playground.html#hello.aim)** · [Porównaj oferty](https://grzegorz2047.pl/aim-language/oferty.html) · [Narysuj ikonę i zapisz SVG](https://grzegorz2047.pl/aim-language/rysik.html)

**[Uruchom dowolny przykład w przeglądarce](https://grzegorz2047.pl/aim-language/katalog.html)** · [AIM Studio](https://grzegorz2047.pl/aim-language/) · [Pobierz wydanie](https://github.com/grzegorz2047/aim-language/releases/latest) · [Instrukcja](strona.md)

[92 przykłady i instrukcja pracy offline](katalog.md) · [Czat z planem podróży](https://grzegorz2047.pl/aim-language/pracownia.html#czat) · [Montaż WAV](https://grzegorz2047.pl/aim-language/pracownia.html#pauza) · [Porównanie zdjęć](https://grzegorz2047.pl/aim-language/pracownia.html#dublety)

[Profilowanie i analiza programów](profilowanie.md) · [Historia wydań](postepy.md)

AIM to język programowania, w którym **program wynikowy zawiera otwarte wagi i graf obliczeń**. Kompilator oblicza wagi sterujące programem bezpośrednio z kodu. W programie sekwencyjnym każdy warunek, zapis flagi i wypisanie bajtu ma odwzorowanie w macierzach. Programy bez bloku `train` kompilują się bez treningu.

AIM pozwala [trenować klasyfikatory na danych CSV](trening.md), [importować gotowe wagi](modele.md) oraz [łączyć wyniki kilku modeli i ustalać próg akceptacji](hybrydy.md). Wagi klasyfikatorów i kodu AIM trafiają do jednego modelu. Język obsługuje również [tablice i pętle](pamiec.md), [liczby i porównania](liczby.md) oraz [funkcje](funkcje.md).

**Dokumentacja 25.0** · [Instalacja i polecenia](cli.md) · [Specyfikacja języka](specyfikacja.md) · [Format i wykonanie modelu](format.md) · [Testy zgodności](../conformance/README.md)

## Porównywanie tabel i symulator magazynu

Z katalogu repozytorium po [instalacji](cli.md) wykonaj

```sh
aim pack --from-csv demos/tabela/spis.csv -o porownaj.html
aim test porownaj.aim porownaj.test.csv
python demos/ewolucja/run.py
```

Otwórz `porownaj.html`. Plik zawiera fikcyjny przykład i reguły. Wczytaj własne dane dopiero w przeglądarce. Ostatnie polecenie sprawdza poprawki w symulatorze magazynu, eksportuje oba formaty w tymczasowym katalogu i cofa dwie zależne wersje. Samodoskonalenie dotyczy jednej decyzji w ustalonym zakresie. Rozpoznawanie wystawcy ze swobodnej notatki pozostaje eksperymentem.

## Wcześniejsze przykłady AIM 13.0

Po [instalacji](cli.md) zamień źródło w samodzielną stronę albo sprawdź, jakie decyzje zmieni poprawka.

```sh
aim pack examples/hello.aim --html -o powitanie.html
aim pack examples/use13/podpowiedz.aim --html -o pole.html
aim devices
aim build examples/use13/odjazd.aim
aim run examples/use13/odjazd.onnx --device cpu --bytes 154 5 168 5 196 5 1
python demos/generations/demo.py
```

Otwórz oba pliki HTML w przeglądarce. Ostatnie polecenie sprawdza każdą propozycję nowych wag, odrzuca nietrafioną i zapisuje kolejne modele w katalogu tymczasowym. Profil `generation packing` i [pakowanie do HTML](pakowanie-html.md) są eksperymentalne. Czat rozpoznaje ograniczone dziedziny z jawnym źródłem danych.

- **12.0** • [Czat i lekcje](czat12.md), [adapter, probe, agree](adaptery.md), [4914 reguł](reguly12.md).
- **12.1–13.0** • [Porównanie modeli](porownanie-13.md), [pokolenia](pokolenia.md), [rozmowa o czasie pakowania](rozmowa-pakowanie.md).
- **Urządzenia** • [Wybór CPU lub GPU w CLI](urzadzenia.md). [Duet](laboratorium-13.md) pozwala wybrać urządzenie dla własnego Qwen w trybie zarządzanym. Na telefonie działa też import propozycji i lokalny planista. [Wyniki pomiarów z C](laboratorium-12.md).

## Co nowego w 11.0

W [Playground](playground.md) zmień `print "hello world"` na własny tekst i wybierz **Kompiluj i uruchom**. Pobierz kod, ONNX i SafeTensors. Kompilator i model działają w przeglądarce. Możesz edytować 42 samodzielne szablony, użyć własnych plików lub uruchomić każdy z 92 gotowych programów w [katalogu](katalog.md).

Po [instalacji](cli.md) zapytaj o fikcyjny wyjazd. Następnie otwórz czat i naucz go własnego określenia noclegu.

```sh
aim chat --ask "Czy jest nocleg w Toruniu?" --ask "Kiedy wracamy do domu?"
aim chat
```

Wpisz kolejno `Kima w Gdańsku?`, `/ucz nocleg`, `/przyjmij` i potwierdź wyświetlonym kodem. Zapytaj o kimę w Toruniu. Polecenie `/źródło` pokazuje cytat. Polecenie `/cofnij` odwołuje ostatnią zmianę. Bez profilu lekcja znika po zamknięciu programu.

- [Pamięć projektu](pamiec-10.1.md) · [Próba następnych wag](kandydat-10.2.md) · [Wersje i przenoszenie](wersje-11.md)
- [Źródło pola](dowody.md) · [Nieznane wartości w decide](braki.md) · [Formularz i rozmowa o abonamencie](oferty.md)
- [Siedem zadań z publicznych zgłoszeń](przyklady-z-sieci.md) · [Rysik i porównanie z C](laboratorium-10-pomiar.md) · [Testy każdego etapu](../conformance/11.0.md)

Czat obsługuje ograniczone pytania o plan podróży. Oferty korzystają z odrębnego zestawu pól. Rozumienie wypowiedzi i uczenie ogólne są eksperymentalne. Brakuje [badania z uczestnikami](proba-11.md), dlatego automatyczna podmiana aktywnego modelu jest zablokowana.

## Więcej zastosowań

- [Czat z planem podróży](czat-podroz.md) uczy się Twojego określenia powrotu. Otwórz okno przez `python examples/roadmap10/okno.py` lub uruchom gotową rozmowę przez `python examples/roadmap10/czat.py --demo`.
- [Nocna zmiana](nocna-zmiana.md) rozlicza przerwę przez północ i potrafi poprosić o brakujące dane.
- [Pauza](laboratorium-9.md) pokazuje proponowane cięcia w lokalnym WAV i pozwala zapisać osobną kopię. [Zobacz porównanie z C](laboratorium-9-pomiar.md).

## Co nowego w 9.0

**[Polski tekst](aim-9.0.md)** • Wklej notatkę, sprawdź sugestie i wyeksportuj listę zadań. [Polecenia tekstowe](tekst-edytor.md) są stabilne. [Notatnik](notatnik.md) i sieć kontekstowa są eksperymentalne. W CLI domyślnie działają n-gramy. [Badanie 3648 wypowiedzi](ocena-9.md) wyjaśnia ten wybór.

```sh
python aim.py text scan examples/text9/notatka.txt
python aim.py text studio
```

**[Dlaczego nie ma rozwiązania?](dlaczego-nie.md)** W programie `decide` sprawdzisz teraz, który warunek odrzuca kandydatów i ile brakuje do jego spełnienia. Wypróbuj `python aim.py why examples/decisions/crate.aim --rows examples/decisions/crate.csv`.

[Zbuduj własny model](tekst-model.md) · [Dostrój i przywróć wersję](tekst-strojenie.md) · [Wypróbuj dwie rundy nauki](pomysly/pokolenia.md) · [Przejdź testy i migrację](../conformance/9.0.md)

## Co nowego w 8.0

**[Pracownia mozaiki](https://grzegorz2047.pl/aim-language/mozaika.html)** zamienia zdjęcie we wzór do ułożenia z koralików. Sprawdź zapasy, zaznacz zrobione rzędy, zapisz projekt i wydrukuj arkusze A4. Wybierz **Pobierz offline**, żeby po zamknięciu karty móc wrócić nawet bez sieci.

[Przewodnik po AIM 8.0](aim-8.0.md) · [Porty i werdykty](porty-7.md) · [Partie, histogramy i top K](partie-7.md) · [Ocena kosztów](koszt-modelu.md) · [Paczki](pakiet.md) · [Testy i migracja](../conformance/8.0.md)

**[Dublety · AIM Lab 08](laboratorium-8.md)** zestawiają podobne zdjęcia i pozwalają zapisać oceny bez usuwania plików. [Pomiary z C](laboratorium-8-pomiar.md) · [Pomysły współautorów](pomysly/README.md)

**[Ogonek · AIM Lab 07](laboratorium-7.md)** przywraca polskie znaki i pozwala poprawić każdą sugestię. W kopii repozytorium z gałęzi `main` po instalacji uruchom `python examples/lab7/ogonek.py`. [Wyniki na 2000 zdaniach](proba-ogonka.md) · [Porównanie z C](laboratorium-7-pomiar.md).

## Co nowego w 7.0

Jeden [program AIM](../examples/pipeline/ticket.aim) oblicza harmonogram, pisze po polsku i rysuje wykres. Zobacz [kartę drukarni](karta.md) albo po [instalacji](cli.md) wykonaj poniższe polecenie i otwórz plik `karta.html`.

```sh
python examples/pipeline/demo.py --jobs 3 3 2 2 2 --deadline 8 --number 003124 --html karta.html
```

[Połącz własne modele](aim-7.0.md) · [Wytrenuj generator](generowanie.md) · [Narysuj obraz](raster.md) · [Uruchom animację](polnoc-7.md) · [Testy i migracja](../conformance/7.0.md)

### Wypróbuj aplikacje AIM Lab

- **[Po spotkaniu](laboratorium-6.md)** porządkuje polskie notatki. Popraw kategorie i zapisz plan działania w Markdown. [Co wiemy o popularności modeli](badanie-modeli.md).
- **[Pracownia mozaiki](laboratorium-5.md)** zamienia zdjęcie w policzony wzór do haftu lub koralików. [Pobierz gotowy wzór tukana](../examples/lab5/wzor.html).

[![Tukan z 21 kolorów w Pracowni mozaiki](../examples/lab5/studio.png)](laboratorium-5.md)

## Co nowego w 6.0

[Zapisz własne reguły i znajdź najlepsze rozwiązanie](aim-6.0.md). Sprawdź, co spakować do skrzyni z limitem masy i objętości. W katalogu projektu po instalacji uruchom polecenie.

```sh
python aim.py verify examples/decisions/crate.aim --rows examples/decisions/crate.csv --json
```

Pierwsza odpowiedź to maska 6 o wartości 8. Drugi rekord nie ma rozwiązania. [Odczyt numerów](odczyt.md) pokazuje inne zastosowanie reguł. To eksperyment wymagający kontroli przez człowieka.

[Zgodność i migracja](../conformance/6.0.md) · [Pomiary skrzyni](pomiar-skrzyni.md) · [Plan 6.0](plan-6.0.md) · [Plan 7.0](plan-7.0.md)

**[Północ • AIM Lab 04](laboratorium-4.md)** generuje ruchome pocztówki i tapety. Po [instalacji](cli.md) w aktywnym środowisku uruchom pokaz. Strzałki zmieniają krajobraz, P zmienia kolory, a spacja zatrzymuje ruch.

```sh
python examples/lab4/north.py --model examples/lab4/raster.onnx
```

[![Animowana zorza i jej odbicie w jeziorze](../examples/lab4/night.png)](laboratorium-4.md)

[Tapeta 1920 × 1080](../examples/lab4/desktop.png) · [Kompilacja całego obrazu do ONNX](eksperyment-raster.md) · [Porównanie z C](pomiar-lab4.md)

## Co nowego w 5.0

[Zaplanuj pracę dwóch drukarek](aim-5.0.md) na podstawie czasów wykonania zleceń. Wystarczy jeden gotowy model. Sprawdź oba polecenia w aktywnym środowisku z katalogu projektu.

```sh
python aim.py run examples/planning/shop.onnx --jobs 3 3 2 2 2 --deadline 6
python aim.py verify examples/planning/shop.aim --jobs 3 3 4 --deadline 5 --json
```

Pierwsza kolejka zajmuje sześć minut. Drugiej nie da się wykonać w pięć. Model weryfikuje przydziały i potrafi sam przeprowadzić dokładne obliczenia. Zakres obejmuje do 24 niepodzielnych prac na dwóch identycznych stanowiskach.

[Podgląd i wydruk planu](widok-planu.md) · [Uczenie propozycji](uczenie-planu.md) · [Pomiary](pomiar-planu.md) · [Nowe funkcje wektorowe](ramki.md)

[Sprawdź własne odpowiedzi](test-programu.md) także wtedy, gdy oba wykonania są ze sobą zgodne.

```sh
python aim.py test examples/frames/ratio.aim examples/frames/ratio.test.csv
```

## Co nowego w 4.0

[Uruchom wiele zapytań w jednym wywołaniu](aim-4.0.md). Jedna ramka drukarni to dwa bajty. Program może także czytać [wiersze CSV](../examples/frames/press.csv). Po instalacji w aktywnym środowisku sprawdź pierwszy przykład.

```sh
python aim.py verify examples/frames/press.aim --bytes 100 0 100 5 100 7
```

Otrzymasz `2`, `4` i `0`. [Składnia i porty](ramki.md) · [Plan rozwoju](plan-4.0.md) · [Planowanie zleceń w 5.0](plan-5.0.md)

[**Ławica świateł**](laboratorium-3.md) to gra 2D ze sterowaniem 32 rybami przez jeden model AIM. Uruchom `python examples/lab3/shoal.py` lub dodaj `--demo`, aby obejrzeć pokaz. Gra wymaga Tk.

[![Ławica świateł](../examples/lab3/preview.png)](laboratorium-3.md)

## Co nowego w 3.0

**[Przejdź od pomyłki do poprawionej wersji programu](aim-3.0.md)**. AIM potrafi skorygować decyzję w trakcie działania grafu ONNX. Wykonaj po [instalacji](cli.md) w katalogu projektu następujące polecenie.

```powershell
.\aim.cmd verify examples/adaptive/calibrate.aim --bytes 100 255 100 1 100 255
```

[Program czujnika](../examples/adaptive/calibrate.aim) odczyta pomiar 100 jako `0`, przyjmie potwierdzoną etykietę `1` i przy kolejnym odczycie odpowie `1`. Zmieniają się parametry ostatniej warstwy klasyfikatora. [Nowa kopia programu](promocja.md) może przejąć te parametry po audycie oraz walidacji.

[Trwała pamięć](wznawianie.md) · [Uczenie na bieżąco](uczenie.md) · [Niezmienne reguły](niezmienne.md) · [Nauczyciel i uczeń](transfer.md) · [Dobór sieci](dobor.md)

## Przykładowe zastosowania AIM

[Jak połączyć reguły i rozpoznawanie w jednym pliku ONNX](zastosowanie.md)

- [AIM Lab 02 • Odczyt czterech cyfr](laboratorium-2.md) porównuje klasyfikator AIM z czterema wersjami NumPy. [Narysuj własne cyfry](../examples/lab2/year.txt) i uruchom `python examples/lab2/demo.py` w środowisku AIM.
- [AIM Lab 01 • Planer drukarni](laboratorium.md) dobiera liczbę stanowisk przy zadanym ryzyku przestojów. Otwórz [kalkulator offline](../examples/lab/press.html) po pobraniu lub uruchom [gotowy model ONNX](../examples/lab/press.opt.stream.onnx).
- [Kalibracja po przesunięciu obrazu](cyfry-uczenie.md) sprawdza naukę na odręcznych cyfrach. Dla 180 przesuniętych pól poprawiło się 51 decyzji, a 16 pogorszyło.
- [Odczyt odręcznych cyfr z pól formularza](cyfry.md) kieruje niepewne przypadki do sprawdzenia. Na 1797 polach UCI program zaakceptował 1574 odczyty, z których 9 było błędnych.
- [Detektor zmian koloru](wskaznik.md) filtruje zakłócenia w strumieniu RGB. [Pomiar](pomiar-wskaznika.md) obejmuje 10 000 ramek.
- [Czytnik znaków 8 × 8](symbole.md) uczy się z CSV i odbiera obrazy w porcjach. Wymień wagi w kopii gotowego programu, zachowując reguły obsługi pustego obrazu i próg akceptacji.
- [Sortowanie 32 bajtów](skalowanie.md) pokazuje generowanie rzadkich sieci bez tworzenia wielkich macierzy. [Porównanie z wersją 1.1](migracja.md) zawiera pomiary pamięci, czasu i rozmiarów plików.
- [Kalkulator](operatory.md) mnoży, dzieli i oblicza resztę. [Projekt w kilku plikach](moduly.md) przekazuje całą tablicę jako argument funkcji lub klasyfikatora.

[Przejście z 1.0](migracja.md) · [Wagi rzadkie](rzadkie-wagi.md) · [Strumienie](strumienie.md) · [Ocena klasyfikatora](ocena.md) · [Wymiana wag](wymiana.md) · [Audyt zmian](audyt.md)
