# Publikowanie AIM Studio

Strona [AIM Studio](https://grzegorz2047.pl/aim-language/) działa w katalogu projektu `/aim-language/`. Zasoby strony są lokalne względem tego katalogu. Po pierwszym wczytaniu modeli możesz przełączać przykłady i obliczać wyniki w otwartej karcie bez sieci. W [Pracowni mozaiki](strona-mozaika.md) wybierz **Pobierz offline**, aby zapisać całość do ponownego otwarcia. Instalacja, aktualizacja oraz przejście do GitHuba wymagają sieci.

## Uruchomienie lokalne

W katalogu AIM użyj Node.js 24 i npm. Instalacja pobiera zależności wskazane w `site/package-lock.json`. Playwright korzysta z Chromium. Na Linuksie możesz użyć `npx playwright install --with-deps chromium`, aby doinstalować również biblioteki systemowe.

```sh
cd site
npm ci --ignore-scripts
npm run build
npx playwright install chromium firefox
npm test
npm run test:studio
npm run test:firefox
cd ..
node tools/check_pages.mjs
node --test tools/check_pages.test.mjs
node tools/pages_smoke.mjs
```

Aby obejrzeć stronę po kompilacji, w katalogu `site` wykonaj `npm start` i otwórz wyświetlony adres. Użyj HTTP, ponieważ przeglądarka pobiera moduły, WebAssembly i pliki modeli. Samo otwarcie pliku HTML z dysku nie obsłuży tych żądań.

## Pliki trafiające na stronę

[Skrypt budowania](../site/build.mjs) tworzy katalog `dist/site`. [Niezależna kontrola](../tools/check_pages.mjs) sprawdza zamkniętą listę 42 plików, porównuje kopie bajt po bajcie i odtwarza treść licencji. Wykrywa dodatkowe pliki, w tym ukryte, brakujące zasoby, dowiązania oraz typowe lokalne ścieżki użytkownika w treści strony i modeli.

| Grupa | Zakres |
|---|---|
| Aplikacja | HTML, CSS, moduł JavaScript, ikona, podgląd Północy, licencje |
| Pracownia mozaiki | Drugi widok, moduły projektu i wydruku, obliczenia w tle, źródło, model, wagi, tukan, ikony, manifest i pamięć offline |
| Silnik | Dwa moduły ONNX Runtime Web i plik WASM z zainstalowanej paczki |
| Czcionki | Manrope i JetBrains Mono w dwóch zakresach znaków |
| Przykłady | Pary `.aim` i `.onnx` dla Północy, skrzyni, drukarni, notatek i Hello world |
| Zależności przykładów | `writer.safetensors`, `intent.safetensors`, `features.json` |

Dodatkowy plik danych wymaga jawnej zmiany list w obu skryptach oraz przeglądu jego treści. Kontrola ścieżek nie wykrywa dowolnych danych osobowych. Przed zmianą przykładów przejrzyj także źródła i metadane. Publiczność repozytorium i zawartość strony to osobne sprawy. Ograniczony zestaw plików Pages nie ukrywa historii publicznego repozytorium.

## GitHub Actions

Właściciel repozytorium wybiera w **Settings → Pages → Build and deployment → Source** opcję **GitHub Actions** zgodnie z [instrukcją GitHub](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site). [Workflow](../.github/workflows/pages.yml) reaguje na zmiany wskazanych plików na `main`. Można go także uruchomić ręcznie z `main` przez **Actions → AIM Studio on GitHub Pages → Run workflow**.

Etap budowy działa z prawem odczytu. Po testach sprawdza ponownie zawartość i przekazuje wyłącznie `dist/site`. Etap publikacji korzysta ze środowiska `github-pages` i uprawnień `pages: write` oraz `id-token: write`. W ustawieniach środowiska warto ograniczyć wdrożenia do gałęzi `main`. Szczegóły opisuje [dokumentacja własnych procedur Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

## Kontrola po publikacji

Po zakończeniu wdrożenia zbuduj lokalnie tę samą rewizję i uruchom z katalogu AIM poniższe polecenie.

```sh
node tools/pages_smoke.mjs --live
```

[Test przeglądarkowy](../tools/pages_smoke.mjs) sprawdza treść wszystkich plików pod adresem witryny oraz typy MIME modułów i WebAssembly. W plikach tekstowych toleruje różnice końców wierszy między platformami. W Chromium otwiera widok o szerokości 390 pikseli, kontroluje ładowanie zasobów pod ścieżką projektu i po odłączeniu sieci uruchamia pięć przykładów. Bez flagi `--live` używa miejscowego serwera z tym samym prefiksem adresu. Jeżeli publiczne pliki są starsze od lokalnych, sprawdź rewizję ostatniego wdrożenia oraz poczekaj na odświeżenie pamięci podręcznej.
