# Publikowanie AIM Studio

Strona [AIM Studio](https://grzegorz2047.pl/aim-language/) działa w katalogu projektu `/aim-language/`. Zasoby strony są lokalne względem tego katalogu. Strona główna wczytuje pięć modeli. [Katalog](katalog.md) pobiera na żądanie wybrany z 92 grafów ONNX. [Playground](playground.md) pozwala skompilować własny program i zawiera 42 samodzielne szablony. Po publikacji wystarczy statyczny serwer plików. Kompilację i wykonanie obsługuje urządzenie użytkownika.

W lokalnej budowie z 92 przykładami naliczono **183 pliki, 38 023 767 bajtów** z manifestem, czyli około 36 MiB. To rozmiar plików przed ewentualną kompresją HTTP. Kolejne rewizje, wersje zależności i zakończenia wierszy mogą go zmienić. Budowa, walidator i instalacja offline mają wspólny limit **48 MiB**.

## Uruchomienie lokalne

W katalogu AIM użyj Pythona 3.12, Node.js 24 i npm. Budowa automatycznie wykrywa środowisko `.venv` w katalogu projektu. Zmienna `AIM_PYTHON` pozwala wskazać inny interpreter. Instalacja npm pobiera zależności wskazane w `site/package-lock.json`. Przy pierwszej budowie [skrypt Playground](../tools/pages_playground.py) pobiera brakujące pakiety NumPy, protobuf i SafeTensors dla Pyodide z jsDelivr. Przed użyciem sprawdza ich SHA-256 według `pyodide-lock.json`. Gotowa strona wczytuje te pliki z własnej domeny. Playwright korzysta z Chromium i Firefoksa. Na Linuksie możesz użyć `npx playwright install --with-deps chromium`, aby doinstalować również biblioteki systemowe.

```sh
python -m pip install -r requirements.txt pillow
python -m unittest tools.pages_compile_test
cd site
npm ci --ignore-scripts
npm run build
npx playwright install chromium firefox
npm test
npm run test:studio
npm run test:firefox
npm run test:katalog
npm run test:pracownia
npm run test:playground
npm run test:rysik
npm run test:13
node ../demos/polka/check.mjs ../dist/site/polka.html
node ../demos/polka/check.mjs ../dist/site/polka.html --firefox
cd ..
python -m unittest discover -s demos/polka
python -m unittest discover -s demos/shadow
node tools/check_pages.mjs
node --test tools/check_pages.test.mjs
node tools/pages_smoke.mjs
```

Aby obejrzeć stronę po kompilacji, w katalogu `site` wykonaj `npm start` i otwórz wyświetlony adres, domyślnie `http://127.0.0.1:4177/aim-language/`. Użyj HTTP, ponieważ przeglądarka pobiera moduły, WebAssembly i pliki modeli. Samo otwarcie pliku HTML z dysku nie obsłuży tych żądań.

### Próba offline

Na dole [Playground](https://grzegorz2047.pl/aim-language/playground.html), katalogu, Ofert lub [Pracowni mozaiki](strona-mozaika.md) wybierz **Pobierz offline**. Poczekaj na **Gotowe offline**. Odłącz sieć, otwórz stronę ponownie w tym samym profilu, zmień kod i skompiluj go. Otwórz też Rysik i wypróbuj inny kształt. Zewnętrzne linki, pierwszy zapis i **Sprawdź aktualizację** wymagają połączenia. Przeglądarka musi obsługiwać service workers i pamięć witryny w bezpiecznym kontekście, np. na HTTPS lub lokalnym adresie testowym.

[Mechanizm offline](../site/sw.js) sprawdza listę, rozmiar i skróty plików. Kontroluje też zgodność modeli z katalogiem i obecność pakietów Pythona według pliku wersji Pyodide. Przed przełączeniem na nową wersję sprawdza zapisane zasoby. Podczas aktualizacji potrzeba miejsca na dotychczasową i nową kopię. Nieudana aktualizacja zachowuje poprzednią aktywną kopię. Własny kod, wagi i wyniki zapisz oddzielnie.

## Pliki trafiające na stronę

[Skrypt budowania](../site/build.mjs) tworzy katalog `dist/site`. [Niezależna kontrola](../tools/check_pages.mjs) sprawdza listę dozwolonych plików i zgodność katalogu z każdym źródłem `.aim` w `examples/`, porównuje kopie bajt po bajcie i odtwarza treść licencji. Wykrywa dodatkowe pliki, w tym ukryte, brakujące zasoby, dowiązania oraz typowe lokalne ścieżki użytkownika w treści strony i modeli. Pliki w `vendor/` i `fonts/` są porównywane bajt po bajcie ze składnikami budowy, bez przeszukiwania ich zawartości pod kątem ścieżek.

| Grupa | Zakres |
|---|---|
| Aplikacja | HTML, CSS, moduł JavaScript, ikona, podgląd Północy, licencje |
| Pracownia mozaiki | Drugi widok, moduły projektu i wydruku, obliczenia w tle, źródło, model, wagi, tukan, ikony, manifest i pamięć offline |
| Katalog | Opisy, źródła i przykładowe dane w `catalog.json`, po jednym ONNX na program, widok użytkownika, wątek roboczy |
| Pracownia | Czat, Pauza i Dublety, modele ONNX, przykładowe zdjęcie i tabela podróży |
| [Półka](../demos/polka/README.md) | Samodzielny HTML z dwoma programami WebAssembly i przykładowymi danymi. |
| [Nauka i Duet](aim-13.md) | Dwa widoki, przykłady, modele i ich parametry. Pliki modelu Qwen pozostają poza stroną. |
| Playground | Edytor, wątek kompilatora, `vendor/aim-compiler.zip` z wybranymi modułami Pythona, adapterem i schematem ONNX, plik `runtime-licenses.txt` |
| [Oferty](oferty.md) | Formularz, rozmowa i import dokumentu. Aplikacja używa wątku Pyodide i wykonawcy SafeTensors. |
| [Rysik](laboratorium-10-web.md) | Płótno, wybór i eksport konturu SVG. Model ONNX jest pobierany z katalogu. |
| Silniki | ONNX Runtime Web z WASM oraz Pyodide z biblioteką standardową, plikiem wersji, NumPy, protobuf i SafeTensors |
| Czcionki | Manrope i JetBrains Mono w dwóch zakresach znaków |
| Przykłady | Pary `.aim` i `.onnx` dla Północy, skrzyni, drukarni, notatek i Hello world |
| Zależności przykładów | `writer.safetensors`, `intent.safetensors`, `features.json` |

Nowy rodzaj zasobu wymaga sprawdzenia list w obu skryptach i mechanizmie offline. Przy zmianach w kompilatorze przejrzyj także listę `MODULES` w `tools/pages_playground.py`. Kod tych modułów będzie dostępny publicznie w archiwum ZIP. Kontrola ścieżek nie wykrywa dowolnych danych osobowych. Przed zmianą przykładów przejrzyj także źródła i metadane. Publiczność repozytorium i zawartość strony to osobne sprawy. Ograniczony zestaw plików Pages nie ukrywa historii publicznego repozytorium.

## Jak dodać przykład

1. Dodaj plik `.aim` i publiczne zależności w `examples/`. Przygotuj opis i grupę w [catalog-labels.json](../site/catalog-labels.json) oraz dane startowe w [pages_catalog.py](../tools/pages_catalog.py). Przy nowym sposobie kompilacji dodaj jego obsługę i testy zgodnie z [poradnikiem](kompilacja-strony.md).
2. Uruchom powyższe testy. Brak danych, opisu albo modelu zatrzyma budowę. Po każdej zmianie źródła uruchom ponownie `npm run build` w `site`. Komunikat `Stale catalogue entry` oznacza rozbieżność źródła, pliku modelu lub skrótu z katalogiem. Stare, wycofane pliki w `dist/site` zostaną odrzucone przez walidator. Do odtworzenia czystej budowy możesz użyć świeżej kopii repozytorium.
3. W `dist/pages-catalog` powstają grafy i katalog. Python uruchamia każdy graf na dwóch wejściach. Zapisuje typy, kształty i skróty odpowiedzi w `dist/pages-cases.json`, poza publikowanym katalogiem. Testy Playwright po instalacji offline wykonują wszystkie formularze oraz porównują każdy port wynikowy w Chromium i Firefoksie z obliczeniami Pythona.
4. [Test Playground](../site/check-playground.mjs) odłącza sieć po instalacji, uruchamia wszystkie szablony i sprawdza import modułu, błędny kod oraz Oferty. Dla zmodyfikowanego powitania porównuje obie pobrane wersje bajt po bajcie z wynikiem kompilatora na komputerze. [Test Rysika](../site/check-rysik.mjs) korzysta z lokalnych plików i po pierwszym odczycie modelu blokuje kolejne żądania. Dodatkowy przebieg w Firefoksie uruchom z katalogu głównego przez `node site/check-rysik.mjs --firefox`.
5. Upewnij się, że strona poprawnie opisuje program, w szczególności zależności, wejścia i znaczenie odpowiedzi. Każde następne wydanie ma też [przykład zgłoszonej potrzeby użytkownika](przyklady-z-sieci.md).

## GitHub Actions

Właściciel repozytorium wybiera w **Settings → Pages → Build and deployment → Source** opcję **GitHub Actions** zgodnie z [instrukcją GitHub](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site). [Workflow](../.github/workflows/pages.yml) reaguje na zmiany wskazanych plików na `main`. Można go także uruchomić ręcznie z `main` przez **Actions → AIM Studio on GitHub Pages → Run workflow**.

Etap budowy działa z prawem odczytu. Po testach sprawdza ponownie zawartość i przekazuje wyłącznie `dist/site`. Etap publikacji korzysta ze środowiska `github-pages` i uprawnień `pages: write` oraz `id-token: write`. W ustawieniach środowiska warto ograniczyć wdrożenia do gałęzi `main`. Szczegóły opisuje [dokumentacja własnych procedur Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

## Kontrola po publikacji

Po zakończeniu wdrożenia zbuduj lokalnie tę samą rewizję i uruchom z katalogu AIM poniższe polecenie.

```sh
node tools/pages_smoke.mjs --live
node site/check-katalog.mjs --live
node site/check-playground.mjs --live
```

1. [Kontrola publikacji](../tools/pages_smoke.mjs) sprawdza wszystkie pliki pod docelowym adresem, manifest oraz typy MIME modułów i WebAssembly. Dla tekstu dopuszcza różnicę LF i CRLF między komputerem a serwerem. Wymaga zgodności manifestu z rzeczywistymi bajtami na serwerze. W Chromium kontroluje też pięć przykładów na stronie głównej i dostępność mozaiki po instalacji offline.
2. [Test katalogu](../site/check-katalog.mjs) uruchamia wszystkie formularze oraz porównuje odpowiedzi na dwóch wejściach z lokalnymi wynikami ONNX.
3. [Test Playground](../site/check-playground.mjs) pobiera opublikowany pakiet offline. Sprawdza w nim ponowną kompilację i Oferty, również przy szerokości ekranu 390 pikseli. Do kontroli pobranych modeli potrzebuje lokalnego Pythona z zależnościami projektu.

Bez flagi `--live` skrypty korzystają z serwera lokalnego pod tym samym prefiksem adresu. Jeżeli publiczne pliki są starsze od lokalnych, sprawdź rewizję ostatniego wdrożenia i poczekaj na odświeżenie pamięci podręcznej.
