# Publikowanie AIM Studio

Strona [AIM Studio](https://grzegorz2047.pl/aim-language/) działa w katalogu projektu `/aim-language/`. Zasoby strony są lokalne względem tego katalogu. Strona główna wczytuje pięć modeli, a [katalog](katalog.md) pobiera wybrane modele na żądanie. W [Pracowni mozaiki](strona-mozaika.md) wybierz **Pobierz offline**, aby zapisać całość do ponownego otwarcia. Instalacja, aktualizacja oraz przejście do GitHuba wymagają sieci.

## Uruchomienie lokalne

W katalogu AIM użyj Pythona 3.12, Node.js 24 i npm. Budowa automatycznie wykrywa środowisko `.venv` w katalogu projektu. Zmienna `AIM_PYTHON` pozwala wskazać inny interpreter. Instalacja pobiera zależności wskazane w `site/package-lock.json`. Playwright korzysta z Chromium. Na Linuksie możesz użyć `npx playwright install --with-deps chromium`, aby doinstalować również biblioteki systemowe.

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
cd ..
node tools/check_pages.mjs
node --test tools/check_pages.test.mjs
node tools/pages_smoke.mjs
```

Aby obejrzeć stronę po kompilacji, w katalogu `site` wykonaj `npm start` i otwórz wyświetlony adres. Użyj HTTP, ponieważ przeglądarka pobiera moduły, WebAssembly i pliki modeli. Samo otwarcie pliku HTML z dysku nie obsłuży tych żądań.

## Pliki trafiające na stronę

[Skrypt budowania](../site/build.mjs) tworzy katalog `dist/site`. [Niezależna kontrola](../tools/check_pages.mjs) sprawdza listę dozwolonych plików i zgodność katalogu z każdym źródłem `.aim` w `examples/`, porównuje kopie bajt po bajcie i odtwarza treść licencji. Wykrywa dodatkowe pliki, w tym ukryte, brakujące zasoby, dowiązania oraz typowe lokalne ścieżki użytkownika w treści strony i modeli.

| Grupa | Zakres |
|---|---|
| Aplikacja | HTML, CSS, moduł JavaScript, ikona, podgląd Północy, licencje |
| Pracownia mozaiki | Drugi widok, moduły projektu i wydruku, obliczenia w tle, źródło, model, wagi, tukan, ikony, manifest i pamięć offline |
| Katalog | Opisy, źródła i przykładowe dane w `catalog.json`, po jednym ONNX na program, widok użytkownika, wątek roboczy |
| Pracownia | Czat, Pauza i Dublety, modele ONNX, przykładowe zdjęcie i tabela podróży |
| Silnik | Dwa moduły ONNX Runtime Web i plik WASM z zainstalowanej paczki |
| Czcionki | Manrope i JetBrains Mono w dwóch zakresach znaków |
| Przykłady | Pary `.aim` i `.onnx` dla Północy, skrzyni, drukarni, notatek i Hello world |
| Zależności przykładów | `writer.safetensors`, `intent.safetensors`, `features.json` |

Dodatkowy plik danych wymaga jawnej zmiany list w obu skryptach oraz przeglądu jego treści. Kontrola ścieżek nie wykrywa dowolnych danych osobowych. Przed zmianą przykładów przejrzyj także źródła i metadane. Publiczność repozytorium i zawartość strony to osobne sprawy. Ograniczony zestaw plików Pages nie ukrywa historii publicznego repozytorium.

## Jak dodać przykład

1. Dodaj plik `.aim` i publiczne zależności w `examples/`. Przygotuj opis i grupę w [catalog-labels.json](../site/catalog-labels.json) oraz dane startowe w [pages_catalog.py](../tools/pages_catalog.py). Przy nowym sposobie kompilacji dodaj jego obsługę i testy zgodnie z [poradnikiem](kompilacja-strony.md).
2. Uruchom powyższe testy. Brak danych, opisu albo modelu zatrzyma budowę. Stare, wycofane pliki w `dist/site` zostaną odrzucone przez walidator. Do odtworzenia czystej budowy możesz użyć świeżej kopii repozytorium.
3. W `dist/pages-catalog` powstają grafy i katalog. Python uruchamia każdy graf na dwóch wejściach. Zapisuje typy, kształty i skróty odpowiedzi w `dist/pages-cases.json`, poza publikowanym katalogiem. Testy Playwright po instalacji offline wykonują wszystkie formularze oraz porównują każdy port wynikowy w Chromium i Firefoksie z obliczeniami Pythona.
4. Upewnij się, że strona poprawnie opisuje program, w szczególności zależności, wejścia i znaczenie odpowiedzi. Każde następne wydanie ma też [przykład zgłoszonej potrzeby użytkownika](przyklady-z-sieci.md).

## GitHub Actions

Właściciel repozytorium wybiera w **Settings → Pages → Build and deployment → Source** opcję **GitHub Actions** zgodnie z [instrukcją GitHub](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site). [Workflow](../.github/workflows/pages.yml) reaguje na zmiany wskazanych plików na `main`. Można go także uruchomić ręcznie z `main` przez **Actions → AIM Studio on GitHub Pages → Run workflow**.

Etap budowy działa z prawem odczytu. Po testach sprawdza ponownie zawartość i przekazuje wyłącznie `dist/site`. Etap publikacji korzysta ze środowiska `github-pages` i uprawnień `pages: write` oraz `id-token: write`. W ustawieniach środowiska warto ograniczyć wdrożenia do gałęzi `main`. Szczegóły opisuje [dokumentacja własnych procedur Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

## Kontrola po publikacji

Po zakończeniu wdrożenia zbuduj lokalnie tę samą rewizję i uruchom z katalogu AIM poniższe polecenie.

```sh
node tools/pages_smoke.mjs --live
node site/check-katalog.mjs --live
```

[Test przeglądarkowy](../tools/pages_smoke.mjs) sprawdza treść wszystkich plików pod adresem witryny oraz typy MIME modułów i WebAssembly. W plikach tekstowych toleruje różnice końców wierszy między platformami. Drugi test uruchamia wszystkie przykłady z publicznej witryny i porównuje odpowiedzi z lokalnymi wynikami ONNX. W Chromium otwiera widok o szerokości 390 pikseli, kontroluje ładowanie zasobów pod ścieżką projektu i po odłączeniu sieci uruchamia pięć przykładów. Bez flagi `--live` używa miejscowego serwera z tym samym prefiksem adresu. Jeżeli publiczne pliki są starsze od lokalnych, sprawdź rewizję ostatniego wdrożenia oraz poczekaj na odświeżenie pamięci podręcznej.
