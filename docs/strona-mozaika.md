# Pracownia mozaiki w przeglądarce

Otwórz [Pracownię mozaiki](https://grzegorz2047.pl/aim-language/mozaika.html) albo wybierz **Mozaika** na stronie AIM. Na początek zobaczysz tukana. Przy domyślnych ustawieniach ma 56 × 42 pola, 2352 koraliki i 21 kolorów. Możesz od razu poprawić pole, wpisać zapasy i wydrukować wzór.

## 7.8 · Jak przygotować się do pracy bez internetu

1. Przy włączonej sieci wybierz **Pobierz offline**. Pozostaw kartę otwartą do chwili, gdy zobaczysz **Gotowe offline** z rozmiarem i numerem wersji.
2. Zapisz stronę w zakładkach. Jeżeli pojawi się **Zainstaluj**, możesz też użyć tego przycisku i zaakceptować instalację w przeglądarce. Na urządzeniach udostępniających taką opcję możesz dodać stronę do ekranu głównego.
3. Wyłącz sieć, zamknij kartę i wróć przez tę samą zakładkę w tym samym profilu. Otwórz zdjęcie lub projekt. Logo AIM prowadzi do [pięciu przykładów](strona.md), które należą do pakietu. Odsyłacze do GitHuba wymagają sieci.
4. Od czasu do czasu połącz się z siecią i wybierz **Sprawdź aktualizację**. Zapisz zmiany w projekcie. Po udanym pobraniu odśwież kartę, aby otworzyć nową wersję.

**Przed wyjazdem sprawdź ponowne otwarcie.** Samo wyświetlenie strony i dodanie skrótu nie potwierdza zapisania plików. Jest to osobna operacja. Do pełnej instalacji potrzebne są HTTPS lub serwer lokalny, obsługa Service Worker i zgoda przeglądarki na przechowywanie danych witryny. Uruchomienie wymaga także JavaScript, WebAssembly SIMD, modułowych Web Workerów i OffscreenCanvas.

Pakiet zajmuje około 14,5 MiB przed kompresją. Podczas aktualizacji zostaw miejsce na drugą kopię i narzut pamięci przeglądarki. Jeśli pobieranie się przerwie, zwolnij miejsce lub wróć do sieci i ponów próbę. Ostatnia kompletna wersja pozostaje aktywna po nieudanej aktualizacji. Wyczyszczenie danych witryny, działanie w prywatnym oknie lub usunięcie pamięci przez przeglądarkę może wymagać ponownego pobrania. Pliki użytkownika zapisuj osobno.

## 7.9 · Ze zdjęcia do wzoru

1. Wybierz **Wczytaj zdjęcie** albo przeciągnij na stronę jeden plik PNG lub JPEG. Dozwolone jest do 32 MiB i 65 megapikseli. Obraz dekoduje przeglądarka, przezroczystość trafia na białe tło. Dłuższy bok zdjęcia roboczego ma najwyżej 2200 pikseli.
2. Ustaw **Dłuższy bok** w polach. Do wyboru masz 24, 40, 56, 72, 96, 120 i 160. Proporcje obrazu wyznaczają drugi wymiar. Maksymalna siatka to 25 600 pól. Obliczenia przebiegają w tle. **Anuluj** zatrzymuje obrabianie obrazu i zachowuje ostatni gotowy wynik.
3. Porównaj **Pola RGB** z widokiem **Wzór**. Sprawdź łagodne lub mocne **Przejścia tonalne**. Wyłącz niedostępne kolory w palecie. **Ogranicz do 8** wybiera do ośmiu najczęściej używanych kolorów i ponownie wylicza cały wzór. Musi pozostać co najmniej jeden kolor.
4. Kliknij pole wzoru, a potem symbol na pasku pod nim. **Przywróć** lub prawy przycisk myszy cofa pojedynczą korektę do propozycji AIM. **Cofnij** pozwala odtworzyć do 32 poprzednich zmian. Zmiana rozmiaru usuwa wszystkie ręczne poprawki, wyłączenie koloru usuwa tylko poprawki wykorzystujące ten kolor. Przy utracie poprawek aplikacja poprosi o potwierdzenie.
5. Zaznacz **Symbole**, by czytać wzór także bez rozróżniania kolorów. Użyj przycisków powiększenia i dopasowania. W widoku **Układanie** możesz [zaznaczać gotowe rzędy i podświetlić jeden kolor](pomysly/studio.md).

### Klawiatura

| Czynność | Klawisze |
|---|---|
| Przejdź do wzoru i wybierz pierwsze pole | Tab do wzoru, następnie Enter |
| Zmień wybrane pole | Strzałki, Home i End w obrębie rzędu |
| Popraw kolor | Wpisz symbol z palety albo użyj Enter i wybierz przycisk pod wzorem |
| Przywróć propozycję AIM, zakończ wybór | Delete, następnie Esc |
| Otwórz projekt, zapisz, cofnij, drukuj | Ctrl+O, Ctrl+S, Ctrl+Z, Ctrl+P. Można też użyć klawisza Command |
| Przejdź do innego rzędu i zaznacz go w trybie układania | Strzałki góra i dół oraz spacja na wzorze |

### Plik do dalszej edycji

Wybierz **Zapisz projekt** i sprawdź, czy przeglądarka pobrała plik `.mozaika`. Otwórz go przyciskiem **Otwórz projekt** lub w [aplikacji na komputerze](laboratorium-5.md). W drugą stronę użyj na komputerze **Zapisz projekt** i otwórz plik w przeglądarce. Uszkodzony dokument pozostawia poprzedni wzór bez zmian.

Format `aim.mozaika/1` obejmuje wymiary, poziom przejść, paletę 24 kolorów, maskę dostępności, poprawki i uśrednione pola RGB. Plik JSON w UTF-8 może mieć do 512 KiB. Przy ponownym otwarciu pola trafiają do modelu bez dekodowania zdjęcia. Oryginał zachowaj oddzielnie. Ponowne otwarcie samego zdjęcia na innym urządzeniu może dać nieco inne RGB przez dekoder, skalowanie i zaokrąglenia.

**Prywatność.** Zdjęcia, projekty, stany magazynowe i treści notatek są przetwarzane na urządzeniu. Pobrany projekt może zawierać rozpoznawalny motyw zdjęcia. Plik nie zawiera fotografii źródłowej, historii cofania, zapasów ani ukończonych rzędów. Aplikacja nie zapisuje go automatycznie. Zapamiętanie rzędów jest opcjonalne i dotyczy tylko tej wersji projektu w danym profilu.

### Lista zakupów i druk

Wpisz ilości w kolumnie **Mam**. **Brak** oznacza, ile dokupić w danym kolorze. Nadwyżka jednego koloru nie pokrywa braków innego. Zapasy można też wczytać przez **Wczytaj zapasy CSV**. Przykładowy plik UTF-8 z przecinkami wygląda tak.

```csv
symbol,mam
A,120
B,20
2,65
```

Użyj do 24 wierszy danych, po jednym na symbol. Ilości to liczby całkowite od 0 do 999999, rozmiar pliku do 16 KiB. Pominięte kolory mają zapas 0. Niepoprawny plik pozostawia poprzednie zapasy. **CSV** pobiera zestawienie wszystkich 24 kolorów z kolumnami `symbol,nazwa,rgb,potrzeba,mam,brak`. Możesz je wczytać ponownie. Zmiana projektu w otwartej karcie zachowuje zapasy. Przed zamknięciem karty pobierz je osobno.

**Pobierz PNG** zapisuje kolorowy podgląd. **Drukuj A4** otwiera okno drukowania. Ustaw pion, wyłącz nagłówki i stopki przeglądarki. Jeśli masz taką opcję, wybierz zapis PDF. Pierwsza strona zawiera legendę i braki. Pozostałe dzielą wzór na bloki do 24 × 24 pól, z numeracją całego wzoru od 1. Na czarno-białej drukarce kieruj się symbolami. Tukan zajmuje 7 stron wraz z legendą. **Przed zakupem sprawdź próbki producenta.** Barwy są poglądowe.

## Jak działa model i pamięć offline

[Program AIM](../examples/lab5/mosaic.aim) z Lab 05 i [gotowy ONNX](../examples/lab5/mosaic.onnx) realizują dobór kolorów. [Moduł obliczeniowy](../site/mosaic-worker.mjs) przetwarza partie do 1024 pól w osobnym wątku przy użyciu ONNX Runtime Web. Każdy 30-bajtowy rekord zawiera RGB, kolumnę, wiersz, poziom przejść i 24 flagi. Dla każdego pola sprawdzane są typy, wymiary, długość 1, status 0 i dozwolony indeks koloru. Tylko kompletny wynik trafia do edytora. Obsługę zdjęć, korekt, sumowania materiałów i druku wykonuje aplikacja w JavaScript.

[Skrypt budowania](../site/build.mjs) tworzy dwa opisy o różnych zadaniach.

- `manifest.webmanifest` opisuje aplikację, położenie startowe i ikony instalacji.
- `offline.json` zawiera nazwy, rozmiary i skróty SHA-256 plików. Wersja to skrót tej listy. Limit 25 MiB obejmuje także sam dokument.

[Service worker](../site/sw.js) pobiera nową wersję do osobnej pamięci podręcznej. Sprawdza pliki przed zapisem i ponownie odczytuje cały zestaw. Dopiero wtedy przełącza aktywną wersję. Sprawdzenie skrótów wykrywa niespójny zestaw, opiera się na zaufaniu do serwera dostarczającego listę. Instalacja ma limit czasu, przy wolnym łączu może być potrzebna kolejna próba.

## Testy lokalne

W katalogu AIM po [instalacji narzędzi Pythona](cli.md) i Node.js 24 przygotuj [witrynę](publikacja.md). Pełny test instalacji korzysta z Chromium w tymczasowym profilu. Na Linuksie możesz potrzebować `npx playwright install --with-deps chromium firefox`.

```sh
cd site
npm ci --ignore-scripts
npm run build
npx playwright install chromium firefox
npm test
npm run test:studio
npm run test:firefox
cd ..
python -m unittest discover -s tests -p test_web_mosaic.py -v
python tests/test_web_mosaic.py --browser
python tests/test_web_mosaic.py --browser --firefox
python examples/roadmap/porty.py
node --test tools/check_pages.test.mjs
node tools/pages_smoke.mjs
```

Po pobraniu zależności próby korzystają z lokalnego serwera. Do ręcznego sprawdzenia uruchom `npm start` w katalogu `site` i wybierz **Mozaika** pod podanym adresem.

### Wyniki kontrolne

Próba lokalna na Windows, Intel Core Ultra 5 226V. Build miał **42 pliki i 15 254 891 bajtów** przed kompresją. Liczba bajtów może się zmienić wraz z zakończeniami wierszy tekstu.

- [Test w przeglądarce](../site/check-studio.mjs) sprawdził układ od 320 do 1366 px, obsługę klawiaturą, PNG i JPEG, 160 × 160 pól, anulowanie, edycję, zapasy, wznowienie rzędów i ponowne otwarcie offline. Po utracie połączenia, braku pliku, uszkodzeniu modelu i niekompletnej liście w obu przeglądarkach działał poprzedni pakiet. Po poprawnej aktualizacji widoczny był nowy plik. Po usunięciu danych próba ponownej instalacji powiodła się.
- W Chromium dodatkowo wymuszono brak miejsca i sprawdzono wymogi instalacji w osobnym profilu. Test nie klika systemowego potwierdzenia. Porównano 2352 symbole z PNG i wymiary stron. Wygenerowany PDF miał 7 stron A4. Nie testowano fizycznej drukarki.
- [Wymiana plików](../tests/test_web_mosaic.py) przechodzi od klasy `Project` z pulpitu do przeglądarki i z powrotem. W Chrome i Firefoksie 1080 pól PNG przed zmianą i 1080 po zmianie zgadzało się z wersją desktopową. Po dwóch korektach na pulpicie, jednej w przeglądarce i zmianie poziomu przejść oba programy utworzyły identyczne bajty projektu. Sprawdzono także RGB i liczniki. To test konkretnej siatki, bez automatyzacji okna Tk.

### Tysiąc wywołań modelu

Jeden worker wykonał kolejno 1000 partii po 432 pola tukana (24 × 18), cyklicznie zmieniając poziom przejść. Mierzony fragment zaczynał się po przygotowaniu RGB i uruchomieniu sesji. Obejmował budowę rekordów, wykonanie grafu, kontrolę odpowiedzi i wyliczenie liczników. Wątek główny odbierał komunikaty i rejestrował odstępy między wywołaniami `requestAnimationFrame`. Pomiar nie obejmuje pełnego renderowania 1000 zmian widoku.

| Silnik | Mediana | p95 | Utworzone / zwolnione tensory | Największy odstęp między klatkami | Zadania interfejsu powyżej 50 ms |
|---|---:|---:|---:|---:|---:|
| Chrome 159.0.8154.113 | 1,0 ms | 1,4 ms | 4000 / 4000 | 8,5 ms | 0 |
| Firefox 162.0.1 | 2,0 ms | 5,0 ms | 4000 / 4000 | 17,4 ms | Brak licznika w tej próbie |

Licznik obejmuje wywołania `dispose()` na wejściu i trzech wyjściach każdej partii. Nie mierzy całej pamięci przeglądarki ani wewnętrznych buforów WebAssembly. Wyniki opisują tę próbę i obciążenie komputera w chwili pomiaru.
