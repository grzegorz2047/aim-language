# Rozwój AIM Language

## AIM 18.0 • Zakresy, jednostki i modele z importu

[Przewodnik po etapach](aim-18.md) obejmuje dane po nazwach i diagnostykę w 17.3, obiekty JSON w testach programu w 17.4, ograniczenia wierszy w 17.5 oraz dokładne progi, jednostki i pakowanie formularza w 18.0. [Porównywarka](../demos/oferty18/README.md) działa jako strona offline. W AIM Lab dostępne są [nauczyciel lokalny i odwracalne lekcje](nauka-18.md). Osobna [próba nagłówków](../demos/naglowki18/README.md) wykazała, że skuteczność odczytu spada przy zmianie układu dokumentu.

## AIM 17.2 • Własne funkcje tekstowe i zestawy testów

[Uporządkuj numer zamówienia z PDF](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia) i [napisz testy](test-programu.md). Funkcja może przyjąć tekst, przefiltrować go i zwrócić przez `return`. Polecenie `aim test` znajduje pliki `*.test.aim` w podkatalogach. Każdy test może mieć tabelę argumentów i kilka asercji. Opcje `-k` i `--json` pozwalają wybrać testy i zapisać szczegóły wszystkich błędów.

Weryfikacja obejmuje `tests/test_text_functions.py`, `tests/test_parameterized.py`, `tests/test_discovery.py` i [gotowy zestaw dla numerów zamówień](../demos/tekst172/numery.test.aim). Kurs uruchamia sześć prób programu w ONNX. Lokalnie CLI porównuje także SafeTensors.

## AIM 17.1 • Tekst, liczby i testy funkcji

`let kod = remove_spaces(input)` nadaje nazwę wynikowi filtra, a `print kod` decyduje o wypisaniu. [Napisz testy funkcji](test-programu.md) w osobnym pliku `.test.aim` albo sprawdź cały program, wpisując tekst po obu stronach wiersza CSV. Oba tryby `aim test` sprawdzają ONNX i SafeTensors. Zobacz też `tests/test_unit_cases.py`, `tests/test_program_cases.py` i `tests/test_course_docs.py`.

[Filtruj tekst](std-text.md) za pomocą wbudowanego modułu `std:text`. W [kursie](https://grzegorz2047.pl/aim-language/kurs.html#filtr) wpisujesz tekst, a w dziewięciu przykładach liczbowych otrzymujesz pola z nazwami i jednostkami. Bajty możesz obejrzeć po przełączeniu formatu. Testy obejmują `tests/test_std_text.py`, `node --test site/kurs-liczby.test.mjs`, `node site/check-kurs.mjs` i `node site/check-playground.mjs` po zbudowaniu witryny.

## AIM 16.0 i 17.0 • Narzędzia, korekty i kurs

[Przewodnik z testami każdego etapu](aim-17.md) prowadzi od pierwszego zapytania do API przez zapis odpowiedzi, lokalny serwer i dwie zatwierdzone lekcje. [Kurs](https://grzegorz2047.pl/aim-language/kurs.html) pozwala uruchomić kod i pobrać wagi na stronie. [AIM Lab](../demos/lab17/README.md) wyszukuje fragmenty z dźwiękiem w długich plikach WAV. Nauka z korekt wymaga włączenia w projekcie. [Pomiar](../demos/proba17/README.md) wykazał zbyt wiele dodatkowych pytań, czekamy również na pilotaż z użytkownikami.

## AIM 15.0 • Sprawdź zmianę przed włączeniem

[Wersje 14.1–15.0](ewolucja.md) rozdzielają poprawienie sprawy, zgodę na naukę i zmianę odpowiedzi. Porównanie sprawdza skutki dla każdego zamówienia. Możesz cofnąć N1 wraz z N2. [Próba z notatkami](../demos/lekcje/README.md) ujawniła 10 nowych błędów. Otwarty tekst pozostał w obserwacji.

## AIM 14.0 • Od tabeli do aplikacji

[Wersje 13.1–14.0](aim-15.md) wprowadzają `else if`, `u24le`, [kontrolę CSV](kolumny.md), [jednostki i formularze](schemat.md) oraz [kreator samodzielnego HTML](tabela.md). [Okruch](../demos/okruch/README.md) liczy dwa dania z jednego zapasu.

## AIM 13.0 • Pokolenia i uruchamianie lokalne

[Etapy 11.0.2–13.0](aim-13.md) obejmują testy i ćwiczenia w przeglądarce. [Czat](czat12.md) odróżnia godzinę od czasu trwania. [Adapter](adaptery.md) wskazuje dwie klasy i wkład cechy. [Zgodność reguł](reguly12.md) pozwala wstrzymać decyzję i wybrać pytanie.

[Porównywanie modeli](porownanie-13.md), [kontrolowane zmiany wag](pokolenia.md) i [rozmowa o pomiarach](rozmowa-pakowanie.md) działają na skończonych dziedzinach. Własny model zapakujesz do [HTML](pakowanie-html.md). Zobacz [DirectML i CUDA](urzadzenia.md), [Duet z Qwen](laboratorium-13.md) oraz [pomiar z C](laboratorium-12.md).

## Propozycja po 11.0.1 • od korekty do następnej wersji

[Plan 12.0](plan-12.0.md) i [plan 13.0](plan-13.0.md) wraz z [próbami fraz](proba-fraz-12.md), [reguł](proba-regul-12.md), [zmiany współczynników](paczki-13.md), [wyboru pomiaru](proba-terminu-13.md) oraz [dostrajania Rysika](laboratorium-11.md). Przykłady są badaniami na sztucznych danych. Wydany kompilator pozostaje w wersji 11.0.1.

## AIM 11.0.1 • kontrola nad danymi po zmianie zegara

[Otwórz przykład](zegar.md). Gdy po korekcie czasu wpis ma datę w przyszłości, czat pozwala przejrzeć zgody, usunąć lekcję, wycofać zgodę lub usunąć cały profil. Testują to `python -m unittest tests.test_memory_forget tests.test_zegar`.

## AIM 11.0 • wagi po korekcie i kompilator w przeglądarce

[Playground](playground.md) tworzy dwa formaty otwartych wag. [Oferty](oferty.md) obliczają próg przy nieznanej cenie. [Czat](pamiec-10.1.md) zapamiętuje pojedyncze lekcje i pozwala je cofać. [Tryb N+1](kandydat-10.2.md) pozostaje eksperymentalny. Zespół nie ma jeszcze danych z [próby z uczestnikami](proba-11.md). [Rysik](laboratorium-10.md) rozpoznaje 12 kształtów i eksportuje SVG. [Testy i instrukcje dla wersji 9.0.1–11.0](../conformance/11.0.md).

## Po 9.0 • propozycje

[Plan 10.0](plan-10.0.md) i [plan 11.0](plan-11.0.md) wraz z [przykładami z publicznych próśb](przyklady-z-sieci.md). Nowe próby w repozytorium to [uczący się czat](czat-podroz.md), [zmiana przez północ](nocna-zmiana.md), [obliczanie progów](../examples/roadmap10/progi.py) i [montaż pauz w nagraniu](laboratorium-9.md).

## AIM 9.0

[Etapy 8.1–9.0](../conformance/9.0.md) obejmują profil tekstu, sprawdzanie proponowanych zmian, wersjonowane uczenie oraz kolejkę. Stabilne CLI wykorzystuje domyślnie n-gramy. [Notatnik](notatnik.md) i [sieć kontekstowa](tekst-model.md) są eksperymentalne. [Wyniki oceny](ocena-9.md) i [otwarta próba użytkowników](proba-uzytkownikow.md).

## AIM 8.0

[Etapy 7.0.1–8.0](../conformance/8.0.md) obejmują nazwane porty, długości, mapowanie partii, histogramy, ocenę kosztu i przenoszenie modeli. [Mozaika](strona-mozaika.md) działa po ponownym otwarciu bez sieci. [Dublety](laboratorium-8.md) porównują zdjęcia.

## Po wydaniu 7.0

[AIM Lab 07](laboratorium-7.md) dostarcza model znakowy i lokalny edytor. [Ocena na zewnętrznym zbiorze](proba-ogonka.md) i [pomiar z C](laboratorium-7-pomiar.md) posłużyły do przygotowania [propozycji 8.0](plan-8.0.md) i [propozycji 9.0](plan-9.0.md). Przykłady Lab 07 są dostępne w gałęzi głównej. Archiwum wydania 7.0 pozostaje bez zmian.

## AIM 7.0

[Etapy 6.1–7.0](../conformance/7.0.md) umożliwiają połączenie planisty, komunikatu i wykresu w jeden model. [AIM Lab 05](laboratorium-5.md) tworzy wzory ze zdjęć, a [AIM Lab 06](laboratorium-6.md) porządkuje polskie notatki. [Strona](strona.md) pozwala wypróbować pięć programów offline po wczytaniu.

## AIM 6.0

[Etapy 5.0.1–6.0 i testy](../conformance/6.0.md) obejmują wznawianie pracy, rekordy, kontrolę propozycji i wybór optymalnego rozwiązania w małej dziedzinie. [Czytnik](odczyt.md) wymaga potwierdzenia przez człowieka.

[Plan wersji 2.0](plan-2.0.md) · [Bieżące testy Windows i Linux](https://github.com/grzegorz2047/aim-language/actions) · [Instrukcja uruchomienia](cli.md) · [Zastosowania i ograniczenia](zastosowanie.md)

| Etap | Co można sprawdzić |
|---|---|
| 1.0 | [Język i 25 przypadków zgodności](../conformance/README.md) |
| 1.1 | [Inspekcja, pomiar czasu i pamięci w osobnych procesach](profilowanie.md) |
| 1.2 | [Wykonanie rzadkich wag i wybór układu](rzadkie-wagi.md) |
| 1.3 | [Większe sieci i sortowanie do 32 bajtów](skalowanie.md) |
| 1.4 | [Mnożenie, dzielenie, reszta i warunki logiczne](operatory.md) |
| 1.5 | [Moduły, tablice jako argumenty i całe wektory wejściowe modeli](moduly.md) |
| 1.6 | [Strumienie, jawny stan i obsługa EOF w ONNX](strumienie.md) |
| 1.7 | [Etykiety cech, klasy, pomiar trafności i odrzuceń](ocena.md) |
| 1.8 | [Wymiana zgodnego klasyfikatora w kopii programu](wymiana.md) |
| 1.9 | [Czytnik znaków 8 × 8 i wymiana wyuczonej części](symbole.md) |
| 2.0 | [Specyfikacja języka](specyfikacja.md), [format programu 2](format.md) i [migracja z 1.0](migracja.md) |
| 2.1 | [Ostrzeżenia o cyfrach i diagnostyka parametrów funkcji](sprawdzanie.md) |
| 2.2 | [Detektor koloru](wskaznik.md) i [pomiar 10 000 ramek](pomiar-wskaznika.md) |
| 2.3 | [Odczyt cyfr z pól formularzy i pomiar błędów na danych UCI](cyfry.md) |
| 2.4 | [Kontrola zakresu aktualizacji wag w ONNX i SafeTensors](audyt.md) |
| 2.5 | [Trwały stan i wznawianie w kolejnych procesach](wznawianie.md) |
| 2.6 | [Uczenie na bieżąco](uczenie.md) i [aktualizacja w samym ONNX](onnx-uczenie.md) |
| 2.7 | [Niezmienne funkcje i klasyfikatory oraz ochrona wcześniejszych warstw](niezmienne.md) |
| 2.8 | [Przekazywanie decyzji nauczyciela lub zespołu uczniowi](transfer.md) |
| 2.9 | [Automatyczny dobór architektury na walidacji](dobor.md) |
| 3.0 | [Samouczący się program](aim-3.0.md), [zapis wyuczonych wag](promocja.md) i [pomiar na cyfrach UCI](cyfry-uczenie.md) |
| 3.1 | [Pomiar przed zmianą wykonawcy](baseline.md) |
| 3.2–3.6 | [Ramki, klasyfikacja partii, ONNX i SafeTensors, statusy](ramki.md) |
| 3.7–3.9 | [Wznawianie, wymiana, pomiary całych programów](aim-4.0.md) |
| 4.0 | [Zgodność](../conformance/4.0.md) i [AIM Lab 03, gra 2D i porównanie z C](laboratorium-3.md) |
| 4.1 | [Rekord planowania dla dwóch stanowisk](aim-5.0.md) |
| 4.2 | [Wycinki, redukcje i maski](ramki.md) |
| 4.3–4.4 | [Budżet pamięci, przydział i rozwiązanie dokładne](planista-graf.md) |
| 4.5 | [Dobór ośmiu propozycji](uczenie-planu.md) i [porównanie z decyzjami binarnymi](binarne.md) |
| 4.6–4.7 | [Weryfikacja, odmowa i pełne przeliczenie w grafie](planista-graf.md) |
| 4.8 | [Walidacja i audyt nowych propozycji](aim-5.0.md) |
| 4.9 | [Wyniki 10 000 kolejek i trudniejszych przypadków](pomiar-planu.md) i [20 kontroli](kontrola-nauki.md) |
| 5.0 | [Testy użytkownika](test-programu.md), [instrukcja planisty](aim-5.0.md), [podgląd i wydruk](widok-planu.md) oraz [zgodność](../conformance/5.0.md) |

## Założenia projektowe

| Propozycja | Eksperyment wstępny |
|---|---|
| [3.1–4.0](plan-4.0.md) | [Pełne rekordy w jednym grafie ONNX](proba-ramki.md) i [testy wszystkich par](../tests/test_roadmap_frames.py) |
| [4.1–5.0](plan-5.0.md) | [Podział kolejki między dwie drukarki](../examples/roadmap/balance.py) i [niezależna kontrola przez pełny przegląd](../tests/test_roadmap_balance.py) |
| [5.1–6.0](plan-6.0.md) | [Odczyt sześciu cyfr z kontrolą sumy](proba-numeru.md) oraz [pakowanie skrzyni z dwoma limitami](../examples/roadmap/crate.py) |
| [6.1–7.0](plan-7.0.md) | [Plan i potwierdzenie w jednym ONNX](../examples/roadmap/dispatch.py) oraz [graf generujący cały obraz](eksperyment-raster.md) |

## AIM Lab

[Północ](laboratorium-4.md) generuje animowane krajobrazy, pocztówki i tapety. [Porównanie z C](pomiar-lab4.md) obejmuje zwykły program pikselowy i wariant rastrowy.

[Ławica świateł](laboratorium-3.md) to gra 2D z rybami sterowanymi modelem AIM.

[Odczyt czterech cyfr](laboratorium-2.md) oraz [eksperymentalny graf od bajtów do tekstu](proba-cyfry.md) zawierają model, pokaz z rysunkiem użytkownika, testy i pomiary porównawcze z czterema wersjami NumPy.

[Planer drukarni](laboratorium.md) pokazuje, jak przenieść kosztowne obliczenia do etapu przygotowania wag. Zawiera kalkulator offline, gotowe modele, pomiary czasu i testy wszystkich 4096 kombinacji.
