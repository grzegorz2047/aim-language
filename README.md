# AIM Language 25.0.0.dev6

AIM kompiluje programy do modeli z otwartymi wagami ONNX i SafeTensors. Możesz też spakować program jako formularz działający w przeglądarce bez internetu.

**Wersja rozwojowa 25.0** · [Odkryj powtarzalne funkcje podczas konwersji ONNX](docs/funkcje-net-25.md) i [zobacz, jak AIM odtwarza macierze wag](docs/macierz-net-25.md). Polecenie `aim convert` wydziela lokalne funkcje `fn`, szuka krótszego zapisu wag FP32 i porównuje wynik z oryginałem. Opcja `--flat` zachowuje osobne kroki i oryginalne tablice.

**Dev6.7** · [Jak odróżnić podobne fragmenty modelu](docs/funkcje-aimonnx-25.md) i [jak sprawdzić SmolLM2 na GPU](docs/tekst-smol-25.md). Domyślnie działa oryginalny ONNX. W języku AIM możesz [wybrać ofertę po indeksie](docs/aim-6.0.md#wybór-oferty-po-indeksie) i [spakować formularz z przykładami JSON](docs/pakowanie-html.md).

**Eksperyment 25.0.dev6** · [Wspólna baza i odwracalny zapis wag](docs/grupy-25.md). Porównujemy siedem sposobów zapisu projekcji ekspertów Q4_K, Q5_K i Q6_K. [Dopasowanie neuronów SwiGLU](docs/neurony-25.md) sprawdza, czy dwaj eksperci realizują podobne obliczenia mimo innej kolejności neuronów.

[Podprzestrzenie FFN w pięciu modelach](docs/podprzestrzenie-25.md) pokazują, ile informacji o wagach powtarza się w sąsiednich warstwach i między ekspertami. [Pełny SmolLM2 na Intel Arc](docs/smol-25.md) sprawdza odwracalne archiwum ONNX i generację ze wspólnym buforem KV.

**Eksperyment 25.0.dev5** · [Bufor ekspertów z limitem RAM](docs/bufor-25.md). Porównaliśmy [osiem kroków Qwen4](docs/trasy-25.md) z natywnym llama.cpp na CPU. Osobno sprawdziliśmy [powtarzalność mnożenia macierzy na Intel Arc](docs/matmul-25.md). Optymalizacja pozostaje wyłączona.

**Eksperyment 25.0.dev4** · [Grafy z wieloma wejściami i stanem generacji](docs/multi-net-25.md). Polecenie `aim convert --multi` zapisuje kod i sprawdza odtworzenie grafu ONNX, także przy brakujących plikach wag. Osobna próba DirectML porównuje kolejne kroki na GPU. Sama konwersja nie włącza optymalizacji.

**Eksperyment 25.0.dev3** · [Ładowanie ekspertów Qwen4 na żądanie](docs/eksperci-25.md). Jeden mechanizm obsługuje projekcje wybrane przez router, odtwarza oryginalne bloki GGUF i przekazuje je do jąder CPU llama.cpp. Narzędzie badawcze wymaga osobnego mostu dla Windows.

**AIM 24.0** · [Spakuj model GGUF bezstratnie albo wyodrębnij pojedynczy filtr jako kod AIM](docs/gguf-24.md). Polecenie `aim gguf pack` porównuje odtworzone bajty z oryginałem. Polecenie `aim gguf extract` tworzy program `net` z wektorami `vector_f32` i testuje go na CPU. W przykładzie wystarcza plik utworzony przez [generator danych](tools/gguf_demo24.py).

**AIM 23.0** · [Przetłumacz ONNX na edytowalny kod AIM i sprawdź każdą warstwę](docs/onnx-net-23.md). Polecenie `aim convert` generuje program `net`, zapisuje wagi i wskazuje ewentualne fragmenty `graph`. [Przykładowy program napisany ręcznie](examples/net/energia.aim) oblicza sumę kwadratów trzech próbek.

## Pierwszy program · ile kosztuje dostawa?

Przyjmijmy, że dostawa paczki do 500 g włącznie kosztuje 9 zł, a cięższej 15 zł. Kalkulator, który za chwilę zrobisz, poda cenę dla wpisanej masy.

**Zanim zaczniesz,** [pobierz AIM i zainstaluj polecenie `aim`](docs/cli.md#instalacja-polecenia-aim). Polecenie `aim --version` powinno wypisać numer wersji. W tym samym oknie terminala utwórz pusty katalog i przejdź do niego.

```sh
mkdir dostawa
cd dostawa
```

Zapisz w nim dwa pliki w UTF-8. W Notatniku wybierz przy zapisie typ **Wszystkie pliki**, bo inaczej powstanie `dostawa.aim.txt`.

**1. Zapisz regułę w `dostawa.aim`.** Pole `masa_g` przyjmuje liczbę całkowitą od 1 do 5000. Blok `frame` wylicza odpowiedź dla jednej paczki, a `output 8` pozwala na odpowiedź do 8 bajtów.

```aim-record
record Paczka {
    masa_g: u16le in 1..=5000
}
frame p: Paczka output 8 {
    if p.masa_g <= 500 {
        print "9 zł"
    } else {
        print "15 zł"
    }
}
```

**2. Sprawdź granicę ceny.** W `dostawa.test.csv` zapisz trzy pary danych wejściowych i oczekiwanych odpowiedzi, bez nagłówka.

```csv
{"masa_g":499},"9 zł"
{"masa_g":500},"9 zł"
{"masa_g":501},"15 zł"
```

```sh
aim test dostawa.aim dostawa.test.csv
```

Oczekiwany wynik to `3/3 zgodne`. Podaj obie nazwy plików. Samo `aim test` szuka [testów innego rodzaju](docs/aim-222.md) i zakończy się tu błędem.

**3. Utwórz formularz offline.**

```sh
aim pack dostawa.aim --examples dostawa.test.csv -o dostawa.html
```

AIM jeszcze raz porówna odpowiedzi z testami i zapisze formularz z przykładowymi wejściami. Gdy któraś się nie zgadza, plik nie powstanie. Otwórz `dostawa.html` w przeglądarce. Zobaczysz pierwszy przykład z masą `499` g. Wpisz `500`, a potem `501` i obserwuj zmianę ceny z `9 zł` na `15 zł`. Do przekazania kalkulatora innej osobie wystarczy sam plik HTML.

**4. Zmień cennik.** Popraw granicę i ceny w `dostawa.aim`. W `dostawa.test.csv` zmień masy i oczekiwane odpowiedzi. Gdy granica przesuwa się na przykład na 2000 g, sprawdź 1999, 2000 i 2001 g. **Testy ze starymi masami mogą przejść, choć nowa granica jest błędna.** Odpowiedzi wpisz z cennika, a nie z wyniku programu.

Potem powtórz `aim test` i `aim pack`. W `-o` podaj nową nazwę, np. `dostawa-2.html`, bo AIM nie nadpisuje istniejącego pliku. Otwórz nowy formularz i sprawdź w nim te same trzy masy.

**Pliki modelu.** Kalkulator ich nie potrzebuje. Do użycia modelu w innym programie `aim build dostawa.aim` zapisuje `dostawa.onnx` i `dostawa.safetensors`. Te pliki nie zmieniają się same, więc po każdej zmianie w `dostawa.aim` powtórz `aim build`.

[Jak działa formularz](docs/pakowanie-html.md) · [Dodaj jednostki i wybór między g a kg](docs/miary-18.md#przyjmij-gramy-lub-kilogramy) · [Sprawdź, które testy wykonano](docs/aim-222.md)

## Przetwarzanie tekstu w przeglądarce

[Otwórz filtr tekstowy](https://grzegorz2047.pl/aim-language/kurs.html#filtr), wpisz `A 1 2` i wybierz **Wypróbuj kod**. Otrzymasz `A12`. Po otwarciu edytora ten sam przycisk ma napis **Uruchom**.

```aim
import "std:text"

let kod = remove_spaces(input)
print kod
```
<!-- output: "A12" -->
<!-- input: "A 1 2" -->

Wyrażenie `remove_spaces(input)` usuwa zwykłe spacje. Dopiero `print kod` wypisuje wynik. Po [instalacji](docs/cli.md) sprawdź funkcje i cały program w katalogu repozytorium.

```sh
aim test demos/tekst17/tekst.test.aim
aim test demos/tekst17/filtr.aim demos/tekst17/filtr.test.csv
```

Obie komendy powinny wypisać `8/8 zgodne`. [Napisz własny test](docs/test-programu.md) · [O bibliotece standardowej](docs/std-text.md) · [Uporządkuj odstępy](https://grzegorz2047.pl/aim-language/kurs.html#odstepy) · [Wybierz cyfry](https://grzegorz2047.pl/aim-language/kurs.html#cyfry)

## Własne funkcje tekstowe i testy

[Połącz numer zamówienia rozbity na dwa wiersze](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia). Funkcja zwraca wartość. Wywołujący decyduje, gdzie jej użyć.

```aim
import "std:text"

fn scal_numer(kopia: text) -> text {
    return remove_spaces(normalize_spaces(kopia))
}

print scal_numer(input)
```
<!-- output: "ZAM-0073/Ł" -->
<!-- input: "ZAM-00\n 73/Ł" -->

[Zobacz testy tej funkcji](demos/tekst172/numery.test.aim). Każdy wiersz tabeli sprawdza wynik i to, czy ponowne czyszczenie zostawia go bez zmian. W katalogu repozytorium uruchom `aim test demos/tekst172` (12 asercji) lub `aim test` (wszystkie pliki `*.test.aim`). Polecenie `aim test demos/tekst172 -k numery --json` wybiera test po nazwie i tworzy raport dla CI.

[Jak pisać własne funkcje](docs/funkcje.md) · [Lekcja o asercjach](https://grzegorz2047.pl/aim-language/kurs.html#testy-funkcji)

## Kiedy wybrać które narzędzie?

| Chcę | Od czego zacząć | Jak sprawdzić wynik |
|---|---|---|
| Oczyścić tekst | [`std:text`](docs/std-text.md) | [Testy funkcji](docs/test-programu.md) |
| Odpowiadać na pytania i doprecyzowywać daty | [Asystent](docs/aim-21.md) | [Testy rozmów](demos/zwroty21/rozmowy.json) |
| Wykonać obliczenie na podstawie faktów i danych od użytkownika | [Rekord i wiązanie](docs/aim-221.md) | [Testy decyzji i dowodów](docs/testy-wiazan-221.md) |
| Porównać dwie kolumny tabeli | [`aim pack --from-csv`](docs/cli.md) | Otwórz wynikowy HTML i sprawdź różnice w wierszach |

## Przykłady i przewodniki

**AIM 22.2** · [Które testy pominął program?](docs/aim-222.md) · [Testy funkcji i całego programu](docs/test-programu.md)

**AIM 22.1** · [Czy zdążę odebrać przesyłkę?](https://grzegorz2047.pl/aim-language/dojazd221.html) · [Kurs z ćwiczeniem](https://grzegorz2047.pl/aim-language/kurs.html#dojazd221) · [Co się zmieniło](docs/aim-221.md) · [Zbuduj własny formularz offline](docs/pakowanie-221.md)

**AIM 22.0** · [Czy zdążę po paczkę?](https://grzegorz2047.pl/aim-language/paczka22.html) · [Od źródła do decyzji](docs/aim-22.md) · [Poprawianie wiedzy](docs/odswiez-22.md) · [Pomiary uczenia](docs/badanie-22.md)

**AIM 21.0** · [Zwroty w bibliotece](https://grzegorz2047.pl/aim-language/zwroty21.html) · [Zbuduj własnego asystenta](docs/aim-21.md) · [Pola i odczyty](docs/fakty-21.md) · [Testy rozmów](demos/zwroty21/rozmowy.json)

**AIM 20.0** · [Zapytaj asystenta kursu](https://grzegorz2047.pl/aim-language/kurs20.html) · [Czat, nauka i otwarte wagi](docs/aim-20.md) · [Odświeżanie wiedzy](docs/odswiezanie-20.md) · [Pomiary AIM Lab](docs/semantyka-20.md)

**AIM 19.0** · [Sprawdź termin odbioru w przeglądarce](https://grzegorz2047.pl/aim-language/odbior19.html) · [Decyzje z wielu źródeł i testy](docs/aim-19.md) · [Funkcje i importy](docs/jezyk-18-1.md)

**Nowości AIM 18.0** · [Porównaj ceny paczek](https://grzegorz2047.pl/aim-language/cena-za-kilogram.html) · [Próg temperatury w kursie](https://grzegorz2047.pl/aim-language/kurs.html#prog-temperatury) · [Od JSON do działającego modelu](docs/aim-18.md) · [Zakresy i jednostki](docs/miary-18.md)

**AIM Lab** · [Zaimportuj Qwena i naucz model na podstawie cytatu](docs/nauka-18.md) · [Próby odczytu nagłówków dokumentów](demos/naglowki18/README.md)

**Wypróbuj nowe prototypy** · [Spacer i rozmowa z Tokio](https://grzegorz2047.pl/aim-language/spacer.html) · [Docinka • rozplanuj listwy](https://grzegorz2047.pl/aim-language/docinka.html) · [Nauka z cytatów i korekt](demos/uczenie17/README.md)

**[Naucz się AIM w przeglądarce](https://grzegorz2047.pl/aim-language/kurs.html)** · [Podręcznik z wyszukiwarką](https://grzegorz2047.pl/aim-language/kurs.html#poradniki) · [Długie nagrania WAV](https://grzegorz2047.pl/aim-language/nagrania.html)

[Przewodnik 17.0](docs/aim-17.md) · [REST i pliki ustawień](docs/rest-16.md) · [Historia i powtórzenie](docs/historia-16.md) · [Lokalne API modelu](docs/serwer-16.md) · [Eksperymentalna nauka z korekt](docs/nauka-17.md) · [Wyniki 220 prób](demos/proba17/README.md)

**[Okruch · zaplanuj dwa posiłki](https://grzegorz2047.pl/aim-language/okruch.html)** · [Porównaj tabelę](https://grzegorz2047.pl/aim-language/tabela.html) · [Przejdź od N0 do N2](https://grzegorz2047.pl/aim-language/pokolenia.html) · [Sprawdź 10 błędnych propozycji](https://grzegorz2047.pl/aim-language/lekcje15.html)

**[Przewodnik 15.0](docs/aim-15.md)** · [Własny HTML z CSV](docs/tabela.md) · [Formularze i jednostki](docs/schemat.md) · [Korekty, ocena i cofnięcie](docs/ewolucja.md)

**[Półka · sprawdź stan magazynu](https://grzegorz2047.pl/aim-language/polka.html)** · [Czy wystarczy 17 pomiarów?](https://grzegorz2047.pl/aim-language/nauka.html#obserwacja) · [Plan 14.0](docs/plan-14.0.md) · [Plan 15.0](docs/plan-15.0.md)

**[Zobacz, jak AIM dobiera następne pytanie](https://grzegorz2047.pl/aim-language/nauka.html)** · [Duet z Qwen](https://grzegorz2047.pl/aim-language/lab13.html) · [Przewodnik 13.0](docs/aim-13.md)

**[Napisz program w AIM Playground](https://grzegorz2047.pl/aim-language/playground.html#hello.aim)** · [Porównaj oferty](https://grzegorz2047.pl/aim-language/oferty.html) · [Narysuj ikonę i zapisz SVG](https://grzegorz2047.pl/aim-language/rysik.html)

**[Uruchom dowolny przykład w przeglądarce](https://grzegorz2047.pl/aim-language/katalog.html)** · [AIM Studio](https://grzegorz2047.pl/aim-language/) · [Pobierz wydanie](https://github.com/grzegorz2047/aim-language/releases/latest) · [Instrukcja](docs/strona.md)

[92 przykłady i instrukcja pracy offline](docs/katalog.md) · [Czat z planem podróży](https://grzegorz2047.pl/aim-language/pracownia.html#czat) · [Montaż WAV](https://grzegorz2047.pl/aim-language/pracownia.html#pauza) · [Porównanie zdjęć](https://grzegorz2047.pl/aim-language/pracownia.html#dublety)

[Profilowanie i analiza programów](docs/profilowanie.md) · [Historia wydań](docs/postepy.md)

AIM to język programowania, w którym **program wynikowy zawiera otwarte wagi i graf obliczeń**. Kompilator oblicza wagi sterujące programem bezpośrednio z kodu. W programie sekwencyjnym każdy warunek, zapis flagi i wypisanie bajtu ma odwzorowanie w macierzach. Programy bez bloku `train` kompilują się bez treningu.

AIM pozwala [trenować klasyfikatory na danych CSV](docs/trening.md), [importować gotowe wagi](docs/modele.md) oraz [łączyć wyniki kilku modeli i ustalać próg akceptacji](docs/hybrydy.md). Wagi klasyfikatorów i kodu AIM trafiają do jednego modelu. Język obsługuje również [tablice i pętle](docs/pamiec.md), [liczby i porównania](docs/liczby.md) oraz [funkcje](docs/funkcje.md).

**Dokumentacja 22.2** · [Instalacja i polecenia](docs/cli.md) · [Specyfikacja języka](docs/specyfikacja.md) · [Format i wykonanie modelu](docs/format.md) · [Testy zgodności](conformance/README.md)

## Porównywanie tabel i symulator magazynu

Z katalogu repozytorium po [instalacji](docs/cli.md) wykonaj

```sh
aim pack --from-csv demos/tabela/spis.csv -o porownaj.html
aim test porownaj.aim porownaj.test.csv
python demos/ewolucja/run.py
```

Otwórz `porownaj.html`. Plik zawiera fikcyjny przykład i reguły. Wczytaj własne dane dopiero w przeglądarce. Ostatnie polecenie sprawdza poprawki w symulatorze magazynu, eksportuje oba formaty w tymczasowym katalogu i cofa dwie zależne wersje. Samodoskonalenie dotyczy jednej decyzji w ustalonym zakresie. Rozpoznawanie wystawcy ze swobodnej notatki pozostaje eksperymentem.

## Wcześniejsze przykłady AIM 13.0

Po [instalacji](docs/cli.md) zamień źródło w samodzielną stronę albo sprawdź, jakie decyzje zmieni poprawka.

```sh
aim pack examples/hello.aim --html -o powitanie.html
aim pack examples/use13/podpowiedz.aim --html -o pole.html
aim devices
aim build examples/use13/odjazd.aim
aim run examples/use13/odjazd.onnx --device cpu --bytes 154 5 168 5 196 5 1
python demos/generations/demo.py
```

Otwórz oba pliki HTML w przeglądarce. Ostatnie polecenie sprawdza każdą propozycję nowych wag, odrzuca nietrafioną i zapisuje kolejne modele w katalogu tymczasowym. Profil `generation packing` i [pakowanie do HTML](docs/pakowanie-html.md) są eksperymentalne. Czat rozpoznaje ograniczone dziedziny z jawnym źródłem danych.

- **12.0** • [Czat i lekcje](docs/czat12.md), [adapter, probe, agree](docs/adaptery.md), [4914 reguł](docs/reguly12.md).
- **12.1–13.0** • [Porównanie modeli](docs/porownanie-13.md), [pokolenia](docs/pokolenia.md), [rozmowa o czasie pakowania](docs/rozmowa-pakowanie.md).
- **Urządzenia** • [Wybór CPU lub GPU w CLI](docs/urzadzenia.md). [Duet](docs/laboratorium-13.md) pozwala wybrać urządzenie dla własnego Qwen w trybie zarządzanym. Na telefonie działa też import propozycji i lokalny planista. [Wyniki pomiarów z C](docs/laboratorium-12.md).

## Co nowego w 11.0

W [Playground](docs/playground.md) zmień `print "hello world"` na własny tekst i wybierz **Kompiluj i uruchom**. Pobierz kod, ONNX i SafeTensors. Kompilator i model działają w przeglądarce. Możesz edytować 42 samodzielne szablony, użyć własnych plików lub uruchomić każdy z 92 gotowych programów w [katalogu](docs/katalog.md).

Po [instalacji](docs/cli.md) zapytaj o fikcyjny wyjazd. Następnie otwórz czat i naucz go własnego określenia noclegu.

```sh
aim chat --ask "Czy jest nocleg w Toruniu?" --ask "Kiedy wracamy do domu?"
aim chat
```

Wpisz kolejno `Kima w Gdańsku?`, `/ucz nocleg`, `/przyjmij` i potwierdź wyświetlonym kodem. Zapytaj o kimę w Toruniu. Polecenie `/źródło` pokazuje cytat. Polecenie `/cofnij` odwołuje ostatnią zmianę. Bez profilu lekcja znika po zamknięciu programu.

- [Pamięć projektu](docs/pamiec-10.1.md) · [Próba następnych wag](docs/kandydat-10.2.md) · [Wersje i przenoszenie](docs/wersje-11.md)
- [Źródło pola](docs/dowody.md) · [Nieznane wartości w decide](docs/braki.md) · [Formularz i rozmowa o abonamencie](docs/oferty.md)
- [Siedem zadań z publicznych zgłoszeń](docs/przyklady-z-sieci.md) · [Rysik i porównanie z C](docs/laboratorium-10-pomiar.md) · [Testy każdego etapu](conformance/11.0.md)

Czat obsługuje ograniczone pytania o plan podróży. Oferty korzystają z odrębnego zestawu pól. Rozumienie wypowiedzi i uczenie ogólne są eksperymentalne. Brakuje [badania z uczestnikami](docs/proba-11.md), dlatego automatyczna podmiana aktywnego modelu jest zablokowana.

## Więcej zastosowań

- [Czat z planem podróży](docs/czat-podroz.md) uczy się Twojego określenia powrotu. Otwórz okno przez `python examples/roadmap10/okno.py` lub uruchom gotową rozmowę przez `python examples/roadmap10/czat.py --demo`.
- [Nocna zmiana](docs/nocna-zmiana.md) rozlicza przerwę przez północ i potrafi poprosić o brakujące dane.
- [Pauza](docs/laboratorium-9.md) pokazuje proponowane cięcia w lokalnym WAV i pozwala zapisać osobną kopię. [Zobacz porównanie z C](docs/laboratorium-9-pomiar.md).

## Co nowego w 9.0

**[Polski tekst](docs/aim-9.0.md)** • Wklej notatkę, sprawdź sugestie i wyeksportuj listę zadań. [Polecenia tekstowe](docs/tekst-edytor.md) są stabilne. [Notatnik](docs/notatnik.md) i sieć kontekstowa są eksperymentalne. W CLI domyślnie działają n-gramy. [Badanie 3648 wypowiedzi](docs/ocena-9.md) wyjaśnia ten wybór.

```sh
python aim.py text scan examples/text9/notatka.txt
python aim.py text studio
```

**[Dlaczego nie ma rozwiązania?](docs/dlaczego-nie.md)** W programie `decide` sprawdzisz teraz, który warunek odrzuca kandydatów i ile brakuje do jego spełnienia. Wypróbuj `python aim.py why examples/decisions/crate.aim --rows examples/decisions/crate.csv`.

[Zbuduj własny model](docs/tekst-model.md) · [Dostrój i przywróć wersję](docs/tekst-strojenie.md) · [Wypróbuj dwie rundy nauki](docs/pomysly/pokolenia.md) · [Przejdź testy i migrację](conformance/9.0.md)

## Co nowego w 8.0

**[Pracownia mozaiki](https://grzegorz2047.pl/aim-language/mozaika.html)** zamienia zdjęcie we wzór do ułożenia z koralików. Sprawdź zapasy, zaznacz zrobione rzędy, zapisz projekt i wydrukuj arkusze A4. Wybierz **Pobierz offline**, żeby po zamknięciu karty móc wrócić nawet bez sieci.

[Przewodnik po AIM 8.0](docs/aim-8.0.md) · [Porty i werdykty](docs/porty-7.md) · [Partie, histogramy i top K](docs/partie-7.md) · [Ocena kosztów](docs/koszt-modelu.md) · [Paczki](docs/pakiet.md) · [Testy i migracja](conformance/8.0.md)

**[Dublety · AIM Lab 08](docs/laboratorium-8.md)** zestawiają podobne zdjęcia i pozwalają zapisać oceny bez usuwania plików. [Pomiary z C](docs/laboratorium-8-pomiar.md) · [Pomysły współautorów](docs/pomysly/README.md)

**[Ogonek · AIM Lab 07](docs/laboratorium-7.md)** przywraca polskie znaki i pozwala poprawić każdą sugestię. W kopii repozytorium z gałęzi `main` po instalacji uruchom `python examples/lab7/ogonek.py`. [Wyniki na 2000 zdaniach](docs/proba-ogonka.md) · [Porównanie z C](docs/laboratorium-7-pomiar.md).

## Co nowego w 7.0

Jeden [program AIM](examples/pipeline/ticket.aim) oblicza harmonogram, pisze po polsku i rysuje wykres. Zobacz [kartę drukarni](docs/karta.md) albo po [instalacji](docs/cli.md) wykonaj poniższe polecenie i otwórz plik `karta.html`.

```sh
python examples/pipeline/demo.py --jobs 3 3 2 2 2 --deadline 8 --number 003124 --html karta.html
```

[Połącz własne modele](docs/aim-7.0.md) · [Wytrenuj generator](docs/generowanie.md) · [Narysuj obraz](docs/raster.md) · [Uruchom animację](docs/polnoc-7.md) · [Testy i migracja](conformance/7.0.md)

### Wypróbuj aplikacje AIM Lab

- **[Po spotkaniu](docs/laboratorium-6.md)** porządkuje polskie notatki. Popraw kategorie i zapisz plan działania w Markdown. [Co wiemy o popularności modeli](docs/badanie-modeli.md).
- **[Pracownia mozaiki](docs/laboratorium-5.md)** zamienia zdjęcie w policzony wzór do haftu lub koralików. [Pobierz gotowy wzór tukana](examples/lab5/wzor.html).

[![Tukan z 21 kolorów w Pracowni mozaiki](examples/lab5/studio.png)](docs/laboratorium-5.md)

## Co nowego w 6.0

[Zapisz własne reguły i znajdź najlepsze rozwiązanie](docs/aim-6.0.md). Sprawdź, co spakować do skrzyni z limitem masy i objętości. W katalogu projektu po instalacji uruchom polecenie.

```sh
python aim.py verify examples/decisions/crate.aim --rows examples/decisions/crate.csv --json
```

Pierwsza odpowiedź to maska 6 o wartości 8. Drugi rekord nie ma rozwiązania. [Odczyt numerów](docs/odczyt.md) pokazuje inne zastosowanie reguł. To eksperyment wymagający kontroli przez człowieka.

[Zgodność i migracja](conformance/6.0.md) · [Pomiary skrzyni](docs/pomiar-skrzyni.md) · [Plan 6.0](docs/plan-6.0.md) · [Plan 7.0](docs/plan-7.0.md)

**[Północ • AIM Lab 04](docs/laboratorium-4.md)** generuje ruchome pocztówki i tapety. Po [instalacji](docs/cli.md) w aktywnym środowisku uruchom pokaz. Strzałki zmieniają krajobraz, P zmienia kolory, a spacja zatrzymuje ruch.

```sh
python examples/lab4/north.py --model examples/lab4/raster.onnx
```

[![Animowana zorza i jej odbicie w jeziorze](examples/lab4/night.png)](docs/laboratorium-4.md)

[Tapeta 1920 × 1080](examples/lab4/desktop.png) · [Kompilacja całego obrazu do ONNX](docs/eksperyment-raster.md) · [Porównanie z C](docs/pomiar-lab4.md)

## Co nowego w 5.0

[Zaplanuj pracę dwóch drukarek](docs/aim-5.0.md) na podstawie czasów wykonania zleceń. Wystarczy jeden gotowy model. Sprawdź oba polecenia w aktywnym środowisku z katalogu projektu.

```sh
python aim.py run examples/planning/shop.onnx --jobs 3 3 2 2 2 --deadline 6
python aim.py verify examples/planning/shop.aim --jobs 3 3 4 --deadline 5 --json
```

Pierwsza kolejka zajmuje sześć minut. Drugiej nie da się wykonać w pięć. Model weryfikuje przydziały i potrafi sam przeprowadzić dokładne obliczenia. Zakres obejmuje do 24 niepodzielnych prac na dwóch identycznych stanowiskach.

[Podgląd i wydruk planu](docs/widok-planu.md) · [Uczenie propozycji](docs/uczenie-planu.md) · [Pomiary](docs/pomiar-planu.md) · [Nowe funkcje wektorowe](docs/ramki.md)

[Sprawdź własne odpowiedzi](docs/test-programu.md) także wtedy, gdy oba wykonania są ze sobą zgodne.

```sh
python aim.py test examples/frames/ratio.aim examples/frames/ratio.test.csv
```

## Co nowego w 4.0

[Uruchom wiele zapytań w jednym wywołaniu](docs/aim-4.0.md). Jedna ramka drukarni to dwa bajty. Program może także czytać [wiersze CSV](examples/frames/press.csv). Po instalacji w aktywnym środowisku sprawdź pierwszy przykład.

```sh
python aim.py verify examples/frames/press.aim --bytes 100 0 100 5 100 7
```

Otrzymasz `2`, `4` i `0`. [Składnia i porty](docs/ramki.md) · [Plan rozwoju](docs/plan-4.0.md) · [Planowanie zleceń w 5.0](docs/plan-5.0.md)

[**Ławica świateł**](docs/laboratorium-3.md) to gra 2D ze sterowaniem 32 rybami przez jeden model AIM. Uruchom `python examples/lab3/shoal.py` lub dodaj `--demo`, aby obejrzeć pokaz. Gra wymaga Tk.

[![Ławica świateł](examples/lab3/preview.png)](docs/laboratorium-3.md)

## Co nowego w 3.0

**[Przejdź od pomyłki do poprawionej wersji programu](docs/aim-3.0.md)**. AIM potrafi skorygować decyzję w trakcie działania grafu ONNX. Wykonaj po [instalacji](docs/cli.md) w katalogu projektu następujące polecenie.

```powershell
.\aim.cmd verify examples/adaptive/calibrate.aim --bytes 100 255 100 1 100 255
```

[Program czujnika](examples/adaptive/calibrate.aim) odczyta pomiar 100 jako `0`, przyjmie potwierdzoną etykietę `1` i przy kolejnym odczycie odpowie `1`. Zmieniają się parametry ostatniej warstwy klasyfikatora. [Nowa kopia programu](docs/promocja.md) może przejąć te parametry po audycie oraz walidacji.

[Trwała pamięć](docs/wznawianie.md) · [Uczenie na bieżąco](docs/uczenie.md) · [Niezmienne reguły](docs/niezmienne.md) · [Nauczyciel i uczeń](docs/transfer.md) · [Dobór sieci](docs/dobor.md)

## Przykładowe zastosowania AIM

[Jak połączyć reguły i rozpoznawanie w jednym pliku ONNX](docs/zastosowanie.md)

- [AIM Lab 02 • Odczyt czterech cyfr](docs/laboratorium-2.md) porównuje klasyfikator AIM z czterema wersjami NumPy. [Narysuj własne cyfry](examples/lab2/year.txt) i uruchom `python examples/lab2/demo.py` w środowisku AIM.
- [AIM Lab 01 • Planer drukarni](docs/laboratorium.md) dobiera liczbę stanowisk przy zadanym ryzyku przestojów. Otwórz [kalkulator offline](examples/lab/press.html) po pobraniu lub uruchom [gotowy model ONNX](examples/lab/press.opt.stream.onnx).
- [Kalibracja po przesunięciu obrazu](docs/cyfry-uczenie.md) sprawdza naukę na odręcznych cyfrach. Dla 180 przesuniętych pól poprawiło się 51 decyzji, a 16 pogorszyło.
- [Odczyt odręcznych cyfr z pól formularza](docs/cyfry.md) kieruje niepewne przypadki do sprawdzenia. Na 1797 polach UCI program zaakceptował 1574 odczyty, z których 9 było błędnych.
- [Detektor zmian koloru](docs/wskaznik.md) filtruje zakłócenia w strumieniu RGB. [Pomiar](docs/pomiar-wskaznika.md) obejmuje 10 000 ramek.
- [Czytnik znaków 8 × 8](docs/symbole.md) uczy się z CSV i odbiera obrazy w porcjach. Wymień wagi w kopii gotowego programu, zachowując reguły obsługi pustego obrazu i próg akceptacji.
- [Sortowanie 32 bajtów](docs/skalowanie.md) pokazuje generowanie rzadkich sieci bez tworzenia wielkich macierzy. [Porównanie z wersją 1.1](docs/migracja.md) zawiera pomiary pamięci, czasu i rozmiarów plików.
- [Kalkulator](docs/operatory.md) mnoży, dzieli i oblicza resztę. [Projekt w kilku plikach](docs/moduly.md) przekazuje całą tablicę jako argument funkcji lub klasyfikatora.

[Przejście z 1.0](docs/migracja.md) · [Wagi rzadkie](docs/rzadkie-wagi.md) · [Strumienie](docs/strumienie.md) · [Ocena klasyfikatora](docs/ocena.md) · [Wymiana wag](docs/wymiana.md) · [Audyt zmian](docs/audyt.md)

## Pierwszy program

Plik [examples/hello.aim](examples/hello.aim) zawiera jedną linię.

```aim
print "hello world"
```
<!-- output: "hello world" -->

W systemie Windows z zainstalowanym Pythonem otwórz PowerShell w katalogu repozytorium lub rozpakowanej paczki, obok pliku `aim.cmd`. Przykłady przetestowano na Pythonie 3.14. Przy pierwszym uruchomieniu utwórz środowisko i zainstaluj zależności z [requirements.txt](requirements.txt).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Skompiluj program i uruchom model. Skrypt `aim.cmd` korzysta z lokalnego środowiska `.venv`. Po aktywacji środowiska można też wywołać kompilator przez `python aim.py`.

```powershell
.\aim.cmd build .\examples\hello.aim
.\aim.cmd run .\examples\hello.onnx
```

Wynik to dokładnie `hello world`, bez dodatkowego znaku końca wiersza. Kompilacja zapisuje obok źródła dwa niezależne pliki i zastępuje ich poprzednie wersje.

| Plik | Zawartość | Wykonanie |
|---|---|---|
| [hello.safetensors](examples/hello.safetensors) | Cztery jawne tensory, 552 parametry float32 | Ogólna funkcja `infer` z [runtime.py](runtime.py) i NumPy |
| [hello.onnx](examples/hello.onnx) | Te same wagi, graf obliczeń i pętla wejścia/wyjścia | ONNX Runtime, jedno wywołanie |

Żaden z tych plików nie wymaga źródła, drugiego pliku ani dostępu do sieci. SafeTensors przechowuje wyłącznie liczby i opis tensorów. ONNX zawiera również sposób ich użycia. Oba formaty pozwalają odczytać i zmienić wagi.

## Sprawdzenie programu przed zapisaniem

Polecenie `check` sprawdza składnię, typy, limity, modele i CSV bez treningu. Polecenie `verify` kompiluje program w pamięci i porównuje wynik na danym wejściu w obu formatach, z optymalizacją i bez niej. [Przewodnik po sprawdzaniu](docs/sprawdzanie.md) pokazuje też, jak odczytać błędy.

```powershell
.\aim.cmd check .\examples\train.aim
.\aim.cmd verify .\examples\sort.aim --bytes 7 0 2 255 3 80 7 1
```

## Mniejsze pliki wynikowe

Opcja `-O` zapisuje mniejszy program jako `.opt.onnx` i `.opt.safetensors`. Dla sortowania rozmiar pliku ONNX spadł z 2 431 485 do 608 991 bajtów. Kompilator zachowuje wyuczone parametry klasyfikatorów. [Instrukcja optymalizacji](docs/optymalizacja.md) opisuje sposób zapisu wag i porównanie rozmiarów.

```powershell
.\aim.cmd build -O .\examples\sort.aim
.\aim.cmd run .\examples\sort.opt.onnx --bytes 7 0 2 255 3 80 7 1
```

## Trening z pliku CSV

Zapisz ten przykład w katalogu głównym repozytorium. Klasyfikator uczy się sześciu kolorów z trzech składowych RGB. Dla czerwonego piksela zwróci indeks klasy `2`.

```aim
model classifier {
    input 3
    hidden 12 relu
    output 6
}

train classifier from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
    validate "examples/data/colors_test.csv"
}

print classifier(230, 32, 55)
```
<!-- output: "2" -->

[Gotowy program](examples/train.aim) czyta kolejne piksele z wejścia. Polecenie `build` uczy klasyfikator na CPU i tworzy program z wbudowanymi wagami. Osobno zapisuje także klasyfikator do ponownego użycia. Polecenie `train` zapisuje wyłącznie klasyfikatory. Przykład działa lokalnie i nie wymaga pobierania danych.

```powershell
.\aim.cmd build .\examples\train.aim
.\aim.cmd run .\examples\train.onnx --bytes 230 32 55 42 71 238
.\aim.cmd inspect .\examples\train.classifier.safetensors
```

Wynikiem są liczby `2` i `4` w osobnych wierszach. [Przewodnik po treningu](docs/trening.md) opisuje format CSV, walidację na oddzielnym zbiorze i użycie zapisanych wag w kolejnym programie.

## Kiedy program odpowiada „nie wiem”

Oba klasyfikatory w tym przykładzie znają sześć kolorów. Dla szarego piksela każdy wskazuje inną klasę. Program przyjmie odpowiedź zespołu tylko wtedy, gdy wynik wybranej klasy osiągnie 80%. Zapisz przykład w głównym katalogu repozytorium.

```aim
model neural from "examples/models/color.onnx"
model linear from "examples/models/color_alt.safetensors"
ensemble colors = [neural, linear]

let (id, score) = colors(128, 128, 128)
if score >= 80 {
    print id
} else {
    print "nie wiem"
}
```
<!-- output: "nie wiem" -->

[Pełny przykład](examples/hybrid.aim) czyta kolejne piksele z wejścia i dodaje ocenę procentową. Możesz go uruchomić w obu formatach.

```powershell
.\aim.cmd build .\examples\hybrid.aim
.\aim.cmd run .\examples\hybrid.onnx --bytes 230 32 55 128 128 128 42 71 238
.\aim.cmd run .\examples\hybrid.safetensors --bytes 230 32 55 128 128 128 42 71 238
```

```text
czerwony 98%
nie wiem 33%
niebieski 99%
```

Wynik procentowy pochodzi z ocen modeli. Jego zgodność z rzeczywistą trafnością trzeba sprawdzić na danych z docelowego zastosowania. [Przewodnik po decyzjach hybrydowych](docs/hybrydy.md) pokazuje sposób obliczania wyniku, dobór progu i ponowne użycie zmiennych w pętli.

## Wywołanie wytrenowanego modelu

Zapisz ten przykład w głównym katalogu repozytorium. Klasyfikator przyjmuje trzy liczby z zakresu 0–255, po jednej dla każdej składowej koloru RGB. Klasa 2 oznacza czerwony.

```aim
model color from "examples/models/color.safetensors"

if color(230, 32, 55) == 2 {
    print "czerwony"
} else {
    print "inny kolor"
}
```
<!-- output: "czerwony" -->

Pełny przykład [color.aim](examples/color.aim) odczytuje kolejne trójki bajtów. Dla poniższych sześciu liczb zwróci kolejno `czerwony` i `niebieski`, każdy w osobnym wierszu.

```powershell
.\aim.cmd inspect .\examples\models\color.safetensors
.\aim.cmd build .\examples\color.aim
.\aim.cmd run .\examples\color.onnx --bytes 230 32 55 42 71 238
.\aim.cmd run .\examples\color.safetensors --bytes 230 32 55 42 71 238
```

W katalogu [examples/models](examples/models) znajdziesz wytrenowany klasyfikator, a w [examples](examples) cały skompilowany program. Do wykonania wystarczy jeden plik wynikowy oraz odpowiednie środowisko. W [przewodniku](docs/modele.md) znajdziesz instrukcje importu z SafeTensors i ONNX, powtórzenia treningu na CPU oraz przygotowania własnych wag.

## Pamięć i pętle

Każda komórka poniższej tablicy przechowuje jedną liczbę. Program zaczyna od jej długości i przed odczytem zmniejsza indeks o jeden. Wynikiem jest `247`.

```aim
let values: [u8; 3] = [7, 4, 2]
let i: u8 = len(values)
while i > 0 limit 3 {
    i = wrap(i - 1)
    print values[i]
}
```
<!-- output: "247" -->

Gotowy [sort.aim](examples/sort.aim) sortuje przez wstawianie do ośmiu liczb od 0 do 255. [histogram.aim](examples/histogram.aim) zlicza wystąpienia wartości 0, 1, 2 i 3. Każde uruchomienie zaczyna od nowej pamięci.

```powershell
.\aim.cmd --version
.\aim.cmd build .\examples\sort.aim
.\aim.cmd run .\examples\sort.onnx --bytes 7 0 2 255 3 80 7 1
.\aim.cmd run .\examples\histogram.safetensors --bytes 2 0 2 3
```

Sortowanie zwróci `0 1 2 3 7 7 80 255`. Histogram zwróci `1 0 2 1`, bo liczba 2 wystąpiła dwukrotnie, a liczba 1 ani razu. [Przewodnik po pamięci](docs/pamiec.md) pokazuje sposób sprawdzania indeksów i dobierania limitu pętli.

## Funkcje

Funkcja `larger` otrzymuje dwa bajty i zwraca większy. W pętli porównujemy kolejne bajty z największą wartością odczytaną do tej pory. Dla tekstu `ABC` model wypisze `67`, czyli wartość bajtu odpowiadającego literze `C`.

```aim
fn larger(a: u8, b: u8) -> u8 {
    if a > b { return a }
    return b
}

fn main() {
    let best: u8 = 0
    for b in input {
        best = larger(best, b)
    }
    print best
}
```
<!-- output: "67" -->
<!-- input: "ABC" -->

Pełny przykład [functions.aim](examples/functions.aim) oblicza minimum, maksimum i rozstęp. Aby go uruchomić, wpisz w PowerShellu poniższe polecenia.

```powershell
.\aim.cmd build .\examples\functions.aim
.\aim.cmd run .\examples\functions.onnx --bytes 12 4 25 9
.\aim.cmd run .\examples\functions.safetensors --bytes 12 4 25 9
```

W obu przypadkach wynik to `min = 4, max = 25, rozstęp = 21`. [Przewodnik po funkcjach](docs/funkcje.md) pokazuje też argumenty logiczne, zmienne lokalne, procedury oraz obsługę błędów.

## Kalkulator

Ten program wypisuje sumę, spację i różnicę. Wynik może przekroczyć 255 lub zejść poniżej zera.

```aim
let a: u8 = 10
let b: u8 = 250
print a + b
print " "
print a - b
```
<!-- output: "260 -240" -->

Gotowy [calc.aim](examples/calc.aim) czyta pary bajtów podczas wykonania. Skompiluj go raz i uruchom z różnymi liczbami.

```powershell
.\aim.cmd --version
.\aim.cmd build .\examples\calc.aim
.\aim.cmd run .\examples\calc.onnx --bytes 10 250           # 260 -240
.\aim.cmd run .\examples\calc.safetensors --bytes 255 1    # 256 254
```

Opcja `--bytes` przekazuje każdą liczbę od 0 do 255 jako jeden bajt. Argument tekstowy `10` przekazuje dwa bajty UTF-8 odpowiadające cyfrom `1` i `0`. Zobacz [przykłady obliczeń i obsługi przepełnienia](docs/liczby.md) oraz [opis działania układu arytmetycznego](docs/arytmetyka.md).

## Program z pamięcią

[parity.aim](examples/parity.aim) odpowiada na pytanie, czy w tekście wystąpiła nieparzysta liczba znaków `1`. Flaga zmienia wartość przy każdym takim znaku. Pozostałe bajty niczego w niej nie zmieniają.

```aim
let odd = false
for b in input {
    if b == "1" {
        odd = !odd
    }
}
if odd {
    print "nieparzysta"
} else {
    print "parzysta"
}
```
<!-- output: "parzysta" -->
<!-- input: "101" -->

```powershell
.\aim.cmd run .\examples\parity.onnx 101           # parzysta
.\aim.cmd run .\examples\parity.onnx 111           # nieparzysta
.\aim.cmd run .\examples\greet.safetensors "Łucja" # Cześć, Łucja!
.\aim.cmd run .\examples\spaces.onnx "a    b   c"  # a b c
.\aim.cmd run .\examples\count.onnx BANANA         # 3
.\aim.cmd run .\examples\hello.safetensors --trace
```

Oba wejścia testu parzystości mają tę samą długość i ten sam ostatni znak. Wynik zależy od stanu zapamiętanego w trakcie czytania. Opcja `--trace` dla SafeTensors pokazuje na stderr numer kroku, pozycję wejścia, indeksy aktywnych składowych stanu i zdarzenie. Zwykły wynik trafia na stdout. Zamiast argumentu tekstowego można podać `--stdin`, żeby czytać bajty aż do końca strumienia.

## Składnia

| Zapis | Działanie |
|---|---|
| `print "tekst"` | Wypisuje bajty UTF-8. Napisy obsługują sekwencje JSON, w tym `\n` i `\"`. |
| `let seen = false` | Deklaruje flagę logiczną na najwyższym poziomie. Wartość początkowa to `true` lub `false`. |
| `let x: i8 = -3` | Deklaruje liczbę ze znakiem. Typy bez znaku mają przedrostek `u`. |
| `let sum = x + 5` | Dobiera liczbę bitów do zakresu wyniku. |
| `x = wrap(x - 1)` | Zapisuje tylko bity mieszczące się w typie zmiennej. |
| `if x >= 0 { print x }` | Porównuje liczby i wypisuje wynik dziesiętnie. |
| `fn inc(x: u8) -> u9 { return x + 1 }` | Definiuje funkcję z jednym argumentem i wynikiem liczbowym. |
| `let y = inc(255)` | Zapisuje wynik wywołania w zmiennej. |
| `fn show(x: u8) { print x }` | Definiuje procedurę. Wywołaj ją osobną instrukcją, np. `show(7)`. |
| `fn main() { … }` | Opcjonalny punkt wejścia. Można też pisać instrukcje na poziomie pliku i pominąć `main`. |
| `model color from "models/color.onnx"` | Wczytuje klasyfikator przy kompilacji. Ścieżka jest względna wobec pliku źródłowego. |
| `model color { input 3 hidden 12 relu output 6 }` | Definiuje klasyfikator do treningu w AIM. |
| `train color from "colors.csv" { epochs 250 learning_rate 0.5 }` | Uczy model z danych CSV podczas budowania. |
| `let id = color(42, 71, 238)` | Zapisuje numer klasy o najwyższym wyniku. Przy remisie wybiera najniższy numer. |
| `ensemble colors = [neural, linear]` | Łączy klasyfikatory o zgodnych wejściach i klasach, uśredniając osobno wyniki softmax dla każdej klasy. |
| `let (id, score) = colors(42, 71, 238)` | Tworzy dwie zmienne na numer klasy i ocenę od 0 do 100. Działa też z pojedynczym modelem. |
| `(id, score) = colors(r, g, b)` | Aktualizuje dwie istniejące zmienne liczbowe po jednym wywołaniu. |
| `seen = !seen` | Przypisuje wynik wyrażenia logicznego. |
| `if seen { … } else { … }` | Wybiera blok. Część `else` jest opcjonalna. Warunki można zagnieżdżać. |
| `for b in input { … }` | Przechodzi raz po bajtach wejścia. Dozwolona jest jedna taka pętla na najwyższym poziomie. |
| `let a: [u8; 4] = [0; 4]` | Tworzy cztery liczniki z wartościami początkowymi 0. |
| `a[i] = 5`, `print a[i]` | Zapisuje i odczytuje komórkę o indeksie `i`. Pierwszy indeks to 0. |
| `len(a)` | Zwraca długość tablicy. |
| `while i < len(a) limit 4 { … }` | Sprawdza warunek przed każdym obrotem. Bez `limit` dopuszcza do 256 obrotów. |
| `print b` | Kopiuje bieżący bajt. Działa również dla danych binarnych. |
| `b == "1"`, `b != 49` | Znak `1` ma kod 49, więc `b == "1"` i `b == 49` są równoważne. Warunek `b == 1` sprawdza inny bajt. |
| `# komentarz` | Pomija resztę wiersza. Średniki po instrukcjach są opcjonalne. |

Teksty mogą zawierać dowolne znaki UTF-8, lecz pętla odczytuje po jednym bajcie. Na przykład `ą` ma dwa bajty, więc `print "ą"` jest poprawne, a `b == "ą"` powoduje błąd kompilacji.

## Jak kod staje się wagami

1. [Analizator składni](syntax.py) zbiera nagłówki funkcji. [Kompilator](compiler.py) rozwija każde wywołanie w miejscu użycia i rozkłada program na kroki. Każdy bajt literału ma własny krok, a warunek wskazuje dwie możliwe kontynuacje. Pętla `for` przechodzi do następnego bajtu. Pętla `while` wraca do sprawdzenia warunku. Na końcu jest krok STOP.
2. Wektor stanu `h` zawiera jedną aktywną pozycję programu, flagi, bity liczb i tablic, liczniki pętli i robocze cyfry dziesiętne. Wejście `x` to osiem bitów bieżącego bajtu od najmłodszego do najstarszego oraz znacznik końca wejścia.
3. Gdy program wywołuje klasyfikator lub zespół, sieci wyliczają wyniki klas z argumentów. Bity numeru zwycięskiej klasy i opcjonalnie siedem bitów oceny trafiają na koniec `x`. W pozostałych krokach te miejsca zawierają zera.
4. W każdym kroku sieć liczy te same dwie warstwy sterujące. Symbol `@` oznacza mnożenie macierzowe, a `ReLU` zastępuje liczby ujemne zerem.

```text
h = h0
r = ReLU(concat(h, x) @ W + b)
z = r @ V
z = [następny stan h | 8 bitów bajtu | wypisz | przesuń wejście | stop]
```

Przykładowo neuron `ReLU(p + f - 1)` przyjmuje wartość 1 dokładnie wtedy, gdy aktywny jest krok `p` i ustawiona jest flaga `f`. Projekcja `V` kieruje wynik do odpowiedniej pozycji następnego stanu. Dla porównania bajtu neuron sprawdza jednocześnie osiem bitów. Wagi kodują również wyjście i zatrzymanie.

| Tensor | Kształt | Rola |
|---|---|---|
| `h0` | `[H]` | Początkowa pozycja i wartości flag |
| `W` | `[H + 9 + P, R]` | Połączenia stanu, wejścia i predykcji z neuronami ReLU |
| `b` | `[R]` | Przesunięcia progów |
| `V` | `[R, H + 11]` | Projekcja na następny stan, dane i trzy sygnały sterujące |
| `steps_per_token` | skalar int64 | Opcjonalny budżet kroków dla modeli z pętlą `while` lub zmiennym indeksem |
| `model.i.layers.j.weight`, `model.i.layers.j.bias` | `[wyjścia, wejścia]`, `[wyjścia]` | Wagi i przesunięcia warstwy `j` klasyfikatora `i` |
| `model.i.steps`, `model.i.inputs` | `[K]`, `[K, cechy, 8]` | Pozycje `K` wywołań i adresy bitów ich argumentów |
| `model.i.members` | wektor int64 | Indeksy klasyfikatorów zespołu. Zespół i osobne wywołania tego samego klasyfikatora współdzielą wagi. |
| `model.i.percent` | skalar float64 | Skala 100 dla predykcji, które zwracają także ocenę procentową |

`H` oznacza długość stanu, a `R` liczbę neuronów warstwy ukrytej. `P` to łączna szerokość pól na numery klas i oceny wywoływanych modeli i zespołów. W `hello.aim` mamy `H = R = 12` oraz `P = 0`. Model wykonuje 11 kroków wypisujących i jeden krok STOP. Dwie kolejne litery `l` powstają w różnych stanach. Wykonanie modelu nie wymaga parsera ani kodu źródłowego AIM. [Eksporter ONNX](onnx_export.py) umieszcza w grafie tę samą komórkę z obsługą wejścia i wyjścia.

## Uruchomienie modelu bez AIM

Skopiuj sam `hello.onnx` do katalogu z poniższym skryptem. Wystarczą NumPy i ONNX Runtime. Dla modelu z wejściem zamień `b""` na wybrane bajty.

```python
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession("hello.onnx", providers=["CPUExecutionProvider"])
data = np.frombuffer(b"", dtype=np.uint8)
result, = model.run(["output"], {"input": data})
print(result.tobytes().decode("utf-8"))
```

W modelach z pętlą `while` lub dynamicznym dostępem do tablic ONNX zwraca także kod `status`. Sprawdź go przed użyciem wyniku. Kod 0 oznacza sukces. [Instrukcja uruchomienia i lista błędów](docs/pamiec.md#uruchamianie-modelu-poza-aim) zawiera też przykład dla ONNX Runtime. Polecenie `aim run` sprawdza kod automatycznie.

## Eksperyment z wagami

Uruchom poniższy kod w katalogu repozytorium. Zmiana jednego współczynnika w pamięci zamienia pierwsze `h` (104) w `i` (105).

```python
from safetensors.numpy import load_file
from runtime import infer

w = load_file("examples/hello.safetensors")
print(infer(w))                        # b'hello world'
w["V"][0, w["h0"].size] = 1            # najmłodszy bit pierwszego bajtu
print(infer(w))                        # b'iello world'
```

## Granice wykonania

Część sterująca jest siecią rekurencyjną ze skończoną pamięcią. Wejście może mieć zmienną długość, ale rozmiar stanu jest ustalony przy kompilacji. Funkcje mają statycznie przydzielone miejsce w modelu. AIM nie obsługuje stosu, nieograniczonych liczników ani rekurencji.

Trening i import obejmują małe klasyfikatory o 1–8 warstwach w pełni połączonych z ReLU między warstwami. Dane wejściowe to liczby całkowite od 0 do 255. Klasyfikator może się mylić także po korekcie. Przy bardzo bliskich wynikach klas zaokrąglenia `float32` mogą wpłynąć na wybór klasy lub wynik procentowy. AIM nie obsługuje dowolnych grafów ONNX ani dużych modeli językowych.

Dla `N` bajtów wykonanie zajmuje najwyżej `B × (N + 1)` kroków. Wartość `B` to `steps_per_token`, a w modelach bez tego pola długość stanu `H`. Kompilator uwzględnia limity zagnieżdżonych pętli. ONNX gromadzi wyniki kroków przed odfiltrowaniem pustych. W [trybie strumieniowym](docs/strumienie.md) dotyczy to jednej porcji. Kompilator może wygenerować do 32 768 neuronów przy zachowaniu [budżetów zasobów](docs/skalowanie.md). Domyślnie powyżej 2048 neuronów przechodzi na zapis rzadki.

## Testy

[Zestawy zgodności 1.0 i 2.0](conformance/README.md) oraz [zestaw 3.0](conformance/3.0.md) obejmują łącznie 67 przypadków. Pliki [cases.json](conformance/cases.json), [cases-2.0.json](conformance/cases-2.0.json) i [cases-3.0.json](conformance/cases-3.0.json) możesz wykorzystać przy tworzeniu własnego kompilatora lub środowiska wykonawczego AIM. Poniższe polecenie uruchamia ten zestaw wraz z pozostałymi testami.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Testy porównują wykonanie modeli SafeTensors i ONNX, uruchamiają je po usunięciu tymczasowego źródła i wag importowanych, sprawdzają każdy możliwy bajt i modyfikują wagi bez ponownej kompilacji. Obejmują też ponowny trening obu klasyfikatorów RGB w katalogu tymczasowym oraz porównanie decyzji zespołu z obliczeniami w NumPy. Bloki `aim` w tym pliku i w przewodnikach są kompilowane i wykonywane w obu formatach.

Dłuższe testy sprawdzają sumy i różnice wszystkich 65 536 par bajtów oraz sortowanie wszystkich 511 ciągów złożonych z wartości 0 i 255 o długości do ośmiu bajtów. Po zmianie kompilatora należy najpierw przebudować modele.

```powershell
.\aim.cmd build .\examples\calc.aim
.\.venv\Scripts\python.exe tests\verify_u8.py
.\aim.cmd build .\examples\sort.aim
.\.venv\Scripts\python.exe tests\verify_sort.py
```

### Dodawanie kolejnych funkcji

Do każdej nowej funkcji języka dołącz przykład użycia z oczekiwanym wynikiem, test poprawnego działania w obu formatach i testy przypadków granicznych. Jeśli zmiana wprowadza nowe błędy kompilacji, pokaż też, jak poprawić kod użytkownika.

W pliku README lub w przewodniku w `docs/` oznacz blok kodu jako `aim`. Bezpośrednio pod nim dopisz komentarz `<!-- output: "wynik" -->`, a dla programów z wejściem także `<!-- input: "tekst" -->`. Wartości są napisami JSON. Znak końca wiersza zapisuj jako `\n`. Testy dokumentacji wykonują każdy blok osobno i porównują dokładne bajty.

## Licencja

Copyright 2026 grzegorz2047. Projekt jest udostępniany na licencji [Apache License 2.0](LICENSE). Zbiór cyfr UCI pobierasz osobno. Ma on własną licencję CC BY 4.0, opisaną w [przewodniku po cyfrach](docs/cyfry.md).
