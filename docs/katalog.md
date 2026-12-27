# Uruchamianie dowolnego przykładu AIM na GitHub Pages

[Otwórz katalog](https://grzegorz2047.pl/aim-language/katalog.html). Działa na telefonie i komputerze z aktualną przeglądarką obsługującą moduły JavaScript, Web Workers i WebAssembly SIMD. Nie potrzebujesz konta, Pythona, klucza API ani własnego serwera.

## Pierwsze trzy minuty

1. Otwórz [Hello world](https://grzegorz2047.pl/aim-language/katalog.html#hello.aim) i naciśnij **Uruchom**. Przy pierwszej próbie trzeba pobrać silnik WebAssembly. Wynikiem jest `hello world`. Źródło nie odczytuje danych, więc ten wynik będzie zawsze taki sam.
2. W [Powitaniu](https://grzegorz2047.pl/aim-language/katalog.html#greet.aim) wpisz `Łucjo`. Naciśnij **Ctrl + Enter** lub **Uruchom**. Model zwróci `Cześć, Łucjo!`. Przełącz widok na bajty, żeby sprawdzić, ile miejsca zajmują polskie znaki.
3. W [Nocnej zmianie](https://grzegorz2047.pl/aim-language/katalog.html#roadmap10/zmiana/zmiana.aim) policz czas od 22.00 do 6.00 z półgodzinną przerwą. Na początku dostaniesz 450 min. W polu **Czy była przerwa?** wybierz **Nie wiadomo (2)** i ponownie uruchom program. Zobaczysz pytanie i obie odpowiedzi, 450 i 480 min. **Przywróć dane** cofa edycję.

Wyszukiwarka przyjmuje również nazwy plików, np. `sort32`, i wyrazy bez polskich znaków. Zachowuje filtry przy powrocie do listy. Przycisk **Kopiuj link** udostępnia wybrany przykład z danymi startowymi. Twoje zmiany pozostają w otwartej karcie.

## Co wypróbować dalej

| Chcę | Otwieram | Próba |
|---|---|---|
| Otrzymać obraz | [Zorza nad jeziorem](https://grzegorz2047.pl/aim-language/katalog.html#raster/north_raster.aim) | Zmień fazę z 157 na 20. Pobierz PNG. |
| Połączyć kilka modeli | [Karta zlecenia](https://grzegorz2047.pl/aim-language/katalog.html#pipeline/ticket.aim) | Zmień ostatnią cyfrę numeru z 52 na 53. Porównaj potwierdzenie, plan i wykres. |
| Przetworzyć kilka wierszy | [Dzielenie](https://grzegorz2047.pl/aim-language/katalog.html#frames/ratio.aim) | Wprowadź `8 2 6 3`. Wyniki to 4 i 2. Dopisz `8 0` i odczytaj status ostatniego wiersza. |
| Nauczyć czat własnego słowa | [Plan podróży](https://grzegorz2047.pl/aim-language/pracownia.html#czat) | Zapytaj o Gdańsk, a potem „Kiedy zawijamy?”. Naucz słowa poleceniem `/ucz powrot`, sprawdź propozycję i wybierz `/przyjmij`. Wypróbuj `/cofnij`. |
| Pracować na własnym pliku | [Pauza](https://grzegorz2047.pl/aim-language/pracownia.html#pauza), [Dublety](https://grzegorz2047.pl/aim-language/pracownia.html#dublety), [Mozaika](https://grzegorz2047.pl/aim-language/mozaika.html) | Zacznij od wbudowanego przykładu, następnie otwórz swój plik. Przeczytaj [instrukcję pracowni](pracownia-web.md) i [poradnik mozaiki](strona-mozaika.md). |

## Dane i wyniki

Dla 13 programów ze zdefiniowanym rekordem zobaczysz podpisane pola. W [Skrzyni](https://grzegorz2047.pl/aim-language/katalog.html#decisions/crate.aim) ustaw limit masy na 2 kg. Najlepszy zestaw będzie wart 4 punkty. Podnieś wymagane minimum do 300 i sprawdź, dlaczego żaden zestaw go nie spełnia. Przełącz widok na bajty, żeby zobaczyć, jak liczba 300 została zapisana jako `44 1`. Zmiany działają w obie strony.

Pole `uint8` przyjmuje liczby całkowite od 0 do 255. Oddziel je spacjami, przecinkami lub znakami nowego wiersza. Dla `uint8[N × 8]` każdy kolejny zestaw ośmiu liczb stanowi wiersz. Dane `shared` są wspólne dla całej partii. Wartość `u16le` zapisz dwoma bajtami. Dla 301 są to `45 1`, gdyż 45 + 256 × 1 = 301. Sieć kontekstowa `text9/context.aim` używa identyfikatorów słów i osobnej instrukcji przy polu.

**Dane wyjściowe modelu** zawierają wartości wszystkich portów. `length` podaje liczbę użytych bajtów, a `status` pozwala rozpoznać problemy lub potrzebę sprawdzenia wyniku. Kod zależy od [rodzaju modelu](porty-7.md). Czas nad wynikiem obejmuje otwarcie sesji ONNX i wykonanie grafu w wątku roboczym. Pobranie pliku i start samego wątku odbywają się wcześniej.

Katalog pozwala na 4096 bajtów w strumieniu albo do 64 pełnych wierszy dla zmiennej partii. Programy mogą mieć własne, mniejsze limity. Przeglądarka przerywa obliczenia po 30 sekundach. **Anuluj** pozwala je zatrzymać wcześniej. Przy błędzie przywróć dane startowe lub spróbuj krótszego wejścia.

## Co jest wykonywane

Każdy z 75 plików `.aim` w katalogu `examples/` ma własny adres. GitHub Actions przygotowuje modele przy publikacji. Strona pobiera wybrany graf ONNX wraz z wagami, sprawdza jego skrót i wykonuje go lokalnie. Odpowiedzi powstają z bieżących danych. Dane wpisane w formularzach i pliki otwierane w narzędziach pozostają w przeglądarce.

Moduły bez punktu wejścia korzystają ze wskazanego w opisie programu importującego. Dla przykładów treningowych uruchamiasz model po treningu. W katalogu zobaczysz część AIM większych aplikacji. Widoki pracowni obsługują również wczytywanie danych, obróbkę plików i interakcję. Informacje o [budowie każdego wariantu](kompilacja-strony.md) przydadzą się do odtworzenia go lokalnie.

**Kod .aim** pobiera pokazany plik źródłowy, który może wymagać dodatkowych danych lub importów z repozytorium. **Model .onnx** pobiera samodzielny graf gotowy do obliczeń. Aby zmienić kod lub ponowić trening, skorzystaj z [kompilatora AIM](cli.md). W przeglądarce edytujesz dane.

## Praca bez sieci

U dołu katalogu wybierz **Pobierz offline** i zaczekaj na **Gotowe offline**. Zapisz zakładkę do wybranego przykładu. Pakiet zajmuje około 19 MiB i zawiera też trzy narzędzia oraz mozaikę. Przy kolejnych wizytach wybierz **Sprawdź aktualizację** z dostępem do sieci. Po usunięciu danych witryny pobierz pakiet ponownie. Pakiet zawiera aplikacje i dane demonstracyjne. Własne wyniki zapisz osobno, a lekcje czatu znikną po odświeżeniu.
