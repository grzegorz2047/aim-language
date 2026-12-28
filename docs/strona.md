# Wypróbuj AIM w przeglądarce

[Katalog wszystkich przykładów](https://grzegorz2047.pl/aim-language/katalog.html) pozwala znaleźć program, zmienić dane i uruchomić model lokalnie. Sprawdź [jak korzystać z katalogu](katalog.md) oraz [jak pracować z czatem, nagraniami i zdjęciami](pracownia-web.md).

## Zacznij od własnego tekstu

1. W [lekcji o wejściu](https://grzegorz2047.pl/aim-language/kurs.html#wejscie) zastąp imię w polu **Tekst wejściowy** swoim imieniem. Kliknij **Wypróbuj kod**. Dla `Ewa` zobaczysz `[Ewa]`.
2. W [lekcji o filtrowaniu](https://grzegorz2047.pl/aim-language/kurs.html#filtr) wpisz `Ł 0 7`. Wybierz **Edytuj kod**, jeśli chcesz zmienić przykład. Uruchom program. Bez zmian w kodzie otrzymasz `Ł07`. Po zmianie danych w trakcie pracy kurs przerwie poprzednie obliczenia. Wybierz **Uruchom** ponownie.
3. W [Playground](playground.md) możesz otworzyć własny plik, dołączyć zależności i pobrać wagi. Szczegóły działania filtrów znajdziesz w [podręczniku](std-text.md).

## Pięć programów na stronie głównej

Otwórz [interaktywne przykłady AIM](https://grzegorz2047.pl/aim-language/).
Do korzystania ze strony wystarczy aktualna przeglądarka z obsługą
JavaScript i WebAssembly SIMD. Przy pierwszym otwarciu poczekaj,
aż przy wyniku pojawi się zielony wskaźnik **ONNX · lokalnie**.
Strona wczytuje wszystkie pięć gotowych modeli i ONNX Runtime Web.
Największy plik, środowisko WebAssembly, zajmuje około 15 MB przed kompresją.

Od tej chwili można w otwartej karcie przełączać przykłady, zmieniać
wartości i pobierać modele także po odłączeniu sieci. Przeładowanie strony
lub otwarcie nowej karty może ponownie wymagać połączenia. Repozytorium i pliki wydań znajdziesz na GitHubie. Kurs oraz podręcznik są częścią witryny. Dane wpisane w przykładach
służą do obliczeń w przeglądarce. Strona nie wysyła ich do usługi modelowej.

## Zainstaluj przykłady do pracy offline

W [Pracowni mozaiki](strona-mozaika.md) kliknij **Pobierz offline**. Po potwierdzeniu zamknij kartę i otwórz stronę ponownie. Pakiet zawiera również stronę główną, cały katalog, kurs, podręcznik, Playground i narzędzia pracowni. Aby zaktualizować zapisaną wersję, po połączeniu z siecią wybierz **Sprawdź aktualizację** na dole strony [Playground](https://grzegorz2047.pl/aim-language/playground.html). Zapisz własny kod i po zakończeniu pobierania ponownie otwórz lekcję. Zachowaj pliki projektów oddzielnie. Usunięcie danych witryny może wymagać ponownej instalacji.

## Pięć prób

| Przykład | Co zrobić | Co sprawdzić |
|---|---|---|
| Północ | Przesuń suwak fazy lub zmień ziarno przyciskiem z kostką. | Obraz pochodzi z [modelu rastrowego](raster.md). Przyciskiem z aparatem pobierzesz wybraną klatkę PNG. |
| Skrzynia | Ustaw 4 kg i 3 litry. Zwiększ oba limity do 12. | W pierwszej próbie wygrywają śpiwór i kuchenka warte razem 8 punktów. W drugiej wejdą wszystkie cztery przedmioty za 20 punktów. |
| Drukarnia | Wpisz sześć cyfr, np. 003124, ustaw 240 minut i ziarno 9. Wybierz **Generuj tekst**. | [Generator](generowanie.md) zachowuje zera na początku i przepisuje czas z jednostką. Zmieniaj ziarno, żeby porównać sformułowania. |
| Notatki | Wpisz po jednym zdaniu w wierszu, maksymalnie 32. Wybierz **Uporządkuj**. | „Zamów wodę do piątku.” to zadanie z wzmianką o terminie. „Kto odbierze klucze?” to pytanie. Klasyfikator może się pomylić. |
| Hello world | Wybierz **Uruchom**. | Plik ONNX zwraca bajty napisu `hello world`. Licznik rośnie przy każdym wykonaniu. |

Każdy przykład uruchamia się po wybraniu zakładki. Na telefonie wynik jest
nad kodem. Na komputerze zobaczysz oba obok siebie. Zakładki obsługują
strzałki w lewo i w prawo oraz klawisze Home i End. W razie ustawionego
ograniczenia ruchu animacja zaczyna się od nieruchomej klatki.
W każdym momencie możesz wstrzymać odtwarzanie.

## Zmień program na własnym komputerze

Przycisk kopiowania przenosi źródło do schowka. Możesz także pobrać pliki
**Kod .aim** i **Model .onnx**. Dla Drukarni i Notatek pobierz dodatkowo
**Wagi** i zostaw je obok pliku źródłowego pod oryginalną nazwą.
Są potrzebne przy ponownej kompilacji. Plik ONNX zawiera już parametry.

Po [instalacji kompilatora](cli.md) otwórz folder z pobranym kodem,
zmień instrukcję w `hello.aim`, a następnie wykonaj poniższe polecenia.
Jeśli masz już własny plik wynikowy o tej nazwie, użyj nowej nazwy źródła.

```sh
aim build hello.aim
aim run hello.onnx
```

Pięć przykładów na stronie głównej uruchamia wcześniej skompilowane programy. Kurs i Playground mogą też skompilować zmieniony kod w przeglądarce. JavaScript przygotowuje
wejścia i prezentuje odpowiedzi. W Północy przypisuje indeksom kolory,
w Skrzyni opisuje przedmioty wskazane przez maskę planu. W Notatkach
zamienia zdanie w 16 cech według [słownika](../examples/lab6/features.json).
O kategorii i obecności wzmianki czasu decyduje program ONNX.
Wyniki klasyfikacji i generowania warto sprawdzić przed ich użyciem.

## Lokalna wersja witryny

Do budowy strony potrzebujesz Node.js 24, npm oraz [Pythona z zależnościami AIM](cli.md). Skrypt budowania użyje Pythona z `.venv` w katalogu repozytorium lub polecenia `python`. Możesz wskazać inny interpreter przez zmienną środowiskową `AIM_PYTHON`. Z katalogu głównego projektu
uruchom poniższe polecenia. W PowerShell w razie blokady skryptów npm
użyj `npm.cmd` i `npx.cmd`.

```sh
cd site
npm ci --ignore-scripts
npm run build
npm start
```

Wejdź na [lokalną stronę](http://127.0.0.1:4177/aim-language/).
Do obsługi modułów JS i WebAssembly potrzebny jest serwer HTTP.
Zatrzymasz go przez Ctrl+C. Katalog `dist/site` w głównym folderze
repozytorium zawiera statyczne zasoby witryny. [Skrypt budowania](../site/build.mjs)
kopiuje wybrane źródła, pliki ONNX, zależności modeli, podgląd obrazu,
czcionki i środowisko wykonawcze. Nie pobiera modeli z zewnętrznego API.

## Testy i publikacja

W katalogu `site` przygotuj Chromium i uruchom [test przeglądarkowy](../site/check.mjs).
Na Linuksie możesz potrzebować `npx --no-install playwright install --with-deps chromium`.

```sh
npx --no-install playwright install chromium
npm test
cd ..
node tools/check_pages.mjs
node --test tools/check_pages.test.mjs
node tools/pages_smoke.mjs
```

Testy przełączają przeglądarkę w tryb offline po starcie, uruchamiają modele,
sprawdzają piksele obrazu, pobrane pliki, szerokości ekranu od 320 do 1366 px
oraz nawigację klawiaturą. [Osobna kontrola](../tools/check_pages.mjs)
porównuje zawartość katalogu publikacji z listą dozwolonych plików.
[GitHub Actions](../.github/workflows/pages.yml) buduje i testuje witrynę
na gałęzi `main`. Do GitHub Pages trafia wyłącznie `dist/site`.
