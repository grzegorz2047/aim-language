# Uruchamianie dowolnego przykładu AIM na GitHub Pages

[Otwórz katalog](https://grzegorz2047.pl/aim-language/katalog.html). Wybierz jeden z ponad 60 programów i zmień dane. Aby zmienić sam program, użyj **Edytuj kod** i przejdź do [edytora](playground.md). Katalog działa na telefonie i komputerze z aktualną przeglądarką obsługującą moduły JavaScript, Web Workers i WebAssembly SIMD. Nie potrzebujesz konta, Pythona, klucza API ani własnego serwera.

## Pierwsze trzy minuty

1. Otwórz [Hello world](https://grzegorz2047.pl/aim-language/katalog.html#hello.aim) i naciśnij **Uruchom**. Przy pierwszej próbie trzeba pobrać silnik WebAssembly. Wynikiem jest `hello world`. Źródło nie odczytuje danych, więc ten wynik będzie zawsze taki sam.
2. W [Powitaniu](https://grzegorz2047.pl/aim-language/katalog.html#greet.aim) wpisz `Łucjo`. Naciśnij **Ctrl + Enter** lub **Uruchom**. Model zwróci `Cześć, Łucjo!`. Wybierz **Edytuj bajty**, żeby sprawdzić, ile miejsca zajmują polskie znaki. **Edytuj tekst UTF-8** przywraca widok tekstu.
3. W [Nocnej zmianie](https://grzegorz2047.pl/aim-language/katalog.html#roadmap10/zmiana/zmiana.aim) policz czas od 22.00 do 6.00 z półgodzinną przerwą. Na początku dostaniesz 450 min. W polu **Czy była przerwa?** wybierz **Nie wiadomo (2)** i ponownie uruchom program. Zobaczysz pytanie i obie odpowiedzi, 450 i 480 min. **Przywróć dane** cofa edycję.

Wyszukiwarka przyjmuje również nazwy plików, np. `sort`, i wyrazy bez polskich znaków. Zachowuje filtry przy powrocie do listy. Przycisk **Kopiuj link** udostępnia wybrany przykład z danymi startowymi. Link nie zawiera zmian w formularzu. Skopiuj wynik lub zapisz obraz przed przejściem do kolejnego programu.

## Co wypróbować dalej

Jeśli obok opisu widzisz **Otwórz pracownię**, możesz przejść od wejścia liczbowego do narzędzia, które samo przygotowuje dane dla modelu.

| Chcę | Otwieram | Próba |
|---|---|---|
| Porównać opakowania | [Koszyk na jednostkę](https://grzegorz2047.pl/aim-language/katalog.html#use11/koszyk.aim) | Porównaj 6 zł za 300 g z 9 zł za 500 g. W drugim sklepie 100 g kosztuje 1,80 zł. |
| Wybrać abonament | [Porównanie abonamentów](https://grzegorz2047.pl/aim-language/katalog.html#offers/porownaj.aim) | Zmień ósmy bajt z 27 na 28. Cena routera wzrośnie z 795 do 796 gr miesięcznie. Sprawdź zmianę wyniku. |
| Narysować ikonę | [Rysik](https://grzegorz2047.pl/aim-language/katalog.html#lab10/rysik.aim) | Uruchom przykład z siatką 16 × 16. Program rozpozna strzałkę w prawo. W pracowni narysuj własny znak. |
| Otrzymać obraz | [Zorza nad jeziorem](https://grzegorz2047.pl/aim-language/katalog.html#raster/north_raster.aim) | Zmień pierwszą liczbę ze 157 na 20. Pobierz PNG. |
| Połączyć kilka modeli | [Karta zlecenia](https://grzegorz2047.pl/aim-language/katalog.html#pipeline/ticket.aim) | Zmień termin ze 120 na 90 (przedostatnia liczba). Program odmówi, bo tej kolejki nie da się skończyć na czas. |
| Przetworzyć kilka wierszy | [Dzielenie](https://grzegorz2047.pl/aim-language/katalog.html#frames/ratio.aim) | Uruchom `8 2 6 3 8 0`. Dwa wyniki to 4 i 2, a dzielenie przez zero psuje tylko swój wiersz. |
| Nauczyć czat własnego słowa | [Plan podróży](https://grzegorz2047.pl/aim-language/pracownia.html#czat) | Zapytaj o Gdańsk, a potem „Kiedy zawijamy?”. Naucz słowa poleceniem `/ucz powrot`, sprawdź propozycję i wybierz `/przyjmij`. Wypróbuj `/cofnij`. |
| Pracować na własnym pliku | [Pauza](https://grzegorz2047.pl/aim-language/pracownia.html#pauza), [Dublety](https://grzegorz2047.pl/aim-language/pracownia.html#dublety), [Mozaika](https://grzegorz2047.pl/aim-language/mozaika.html) | Zacznij od wbudowanego przykładu, następnie otwórz swój plik. Przeczytaj [instrukcję pracowni](pracownia-web.md) i [poradnik mozaiki](strona-mozaika.md). |

### Oferty • kiedy brakuje ceny routera

W [aplikacji Oferty](https://grzegorz2047.pl/aim-language/oferty.html) wybierz **Porównaj**. Przy stałych stawkach z przykładu obecny abonament przez 24 miesiące kosztuje 1896 zł, a nowy z aktywacją co najmniej 2185 zł. Puste pole routera oznacza brak danych. Jeżeli wiesz, że router jest bezpłatny, podaj 0.

Wybierz **Przykładowa poprawka**, potem **Wyślij**. Po zmianie nowej stawki na 69 zł i wskazaniu płatności miesięcznej za router rozstrzygnięcie zależy od jednego grosza. Wpisz kolejno 7,95 i 7,96 w polu **Cena routera** i po każdej zmianie wybierz **Porównaj**. Rozwiń **Pokaż źródła i obliczenia**. W formularzu WWW podajesz złote. Przy wklejaniu dokumentu wpisuj kwoty w całkowitych groszach, wybierz **Sprawdź pola** i porównaj cytaty przed kliknięciem **Potwierdzam**.

W katalogu graf ONNX dostaje kompletny rekord liczbowy. Aplikacja Oferty korzysta z lokalnego wykonania AIM w SafeTensors i potrafi zbadać również niewiadome. Obliczenia dotyczą stałych stawek bez dodatkowych kar i rabatów. [Zakresy pól i założenia przykładu](oferty.md).

### Rysik • od szkicu do SVG

W [Rysiku](https://grzegorz2047.pl/aim-language/rysik.html) wybierz **Wyczyść**, a następnie narysuj plus dwiema kreskami. Sprawdź podgląd, wybierz kolor i kliknij **Pobierz SVG**. Do wyboru jest 12 kształtów. Przy nierozpoznanym szkicu użyj **Cofnij** lub wypróbuj wzór pod płótnem. SVG zawiera gotowy kontur rozpoznanego znaku. Szkic znika po odświeżeniu strony. [Jak działa Rysik](laboratorium-10-web.md).

## Dane i wyniki

W programach z prostą deklaracją rekordu możesz przełączać widoki **Pola** i **Surowe bajty**. W [Skrzyni](https://grzegorz2047.pl/aim-language/katalog.html#decisions/crate.aim) ustaw limit masy na 2 kg. Najlepszy zestaw będzie wart 4 punkty. Podnieś wymagane minimum do 300 i sprawdź, dlaczego żaden zestaw go nie spełnia. Wybierz **Surowe bajty**, żeby zobaczyć, jak liczba 300 została zapisana jako `44 1`. Zmiany działają w obie strony. Przycisk **+ Powiel ostatni wiersz** pozwala porównać dwa warianty przy jednym uruchomieniu.

Pole `uint8` przyjmuje liczby całkowite od 0 do 255. Oddziel je spacjami, przecinkami lub znakami nowego wiersza. Dla `uint8[B × 8]` każdy kolejny zestaw ośmiu liczb stanowi wiersz. Dane `shared` są wspólne dla całej partii. Wartość `u16le` zapisz dwoma bajtami. Dla 301 są to `45 1`, gdyż 45 + 256 × 1 = 301. Sieć kontekstowa `text9/context.aim` używa identyfikatorów słów i osobnej instrukcji przy polu.

**Szczegóły techniczne** pod wynikiem zawierają wartości wszystkich portów. `length` podaje liczbę użytych bajtów, a `status` pozwala rozpoznać problemy lub potrzebę sprawdzenia wyniku. Kod zależy od [rodzaju modelu](porty-7.md). Czas nad wynikiem obejmuje otwarcie sesji ONNX i wykonanie grafu w wątku roboczym. Pobranie pliku i start samego wątku odbywają się wcześniej.

Katalog pozwala na 4096 bajtów w strumieniu albo do 64 pełnych wierszy dla zmiennej partii. Programy mogą mieć własne, mniejsze limity. Przeglądarka przerywa obliczenia po 30 sekundach. **Anuluj** pozwala je zatrzymać wcześniej. Przy błędzie przywróć dane startowe lub spróbuj krótszego wejścia.

## Co jest wykonywane

Każdy program w katalogu ma własny adres. Pliki pomocnicze, np. importowane moduły i warianty do testów, wymienia [pages_hidden.json](../tools/pages_hidden.json). GitHub Actions przygotowuje modele przy publikacji. Strona pobiera wybrany graf ONNX wraz z wagami, sprawdza jego skrót i wykonuje go lokalnie. Odpowiedzi powstają z bieżących danych. W samym katalogu dane pozostają w przeglądarce. W [Duecie](laboratorium-13.md) możesz osobno wysłać notatkę do Qwen na swoim urządzeniu.

Dla przykładów treningowych uruchamiasz model po treningu. W katalogu zobaczysz część AIM większych aplikacji. Widoki pracowni obsługują również wczytywanie danych, obróbkę plików i interakcję. Informacje o [budowie każdego wariantu](kompilacja-strony.md) przydadzą się do odtworzenia go lokalnie.

**Kod .aim** pobiera pokazany plik źródłowy, który może wymagać dodatkowych danych lub importów z repozytorium. **Model .onnx** pobiera samodzielny graf gotowy do obliczeń. Przycisk **Edytuj kod** otwiera źródło z danymi startowymi w [Playground](playground.md). Lista w edytorze zawiera programy, które nie potrzebują dodatkowych plików. Przy programach wymagających kilku wejść, zależności w podkatalogach lub wieloetapowego treningu skorzystaj z [kompilatora AIM](cli.md).

## Praca bez sieci

U dołu katalogu wybierz **Pobierz offline** i zaczekaj na **Gotowe offline**. Zapisz zakładkę do wybranego przykładu. Pakiet zajmuje około 37 MiB. Obejmuje wszystkie modele z katalogu, kurs z podręcznikiem, Playground z kompilatorem, Oferty, Rysik, Pracownię i Mozaikę. Przed wyjazdem odłącz sieć i ponownie otwórz zakładkę w tej samej przeglądarce i profilu. Przy kolejnych wizytach wybierz **Sprawdź aktualizację** z dostępem do sieci. Po usunięciu danych witryny pobierz pakiet ponownie. Pakiet zawiera aplikacje i dane demonstracyjne. Własne wyniki zapisz osobno, a lekcje czatu w przeglądarce znikną po odświeżeniu. [Lokalny profil czatu](pamiec-10.1.md) jest dostępny w wersji terminalowej.
