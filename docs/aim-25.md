# AIM 25.0 · Co nowego i jak zacząć

[English](en/aim-25.md) · **Polski**

Programy z AIM 24.0.1 działają bez zmian. Nowa wersja pomaga czytać modele ONNX jako kod i wybierać najlepszą pozycję z listy. Przejście na 25.0 nie wymaga wymiany działającego silnika ONNX. Zachowaj oryginalne modele i dane.

## Poprawki w 25.0.1

### Które pliki ONNX zbudować ponownie

Sprawdź programy, które mnożą wynik dzielenia całkowitego, np. `1 / x * 6`. Dla `x=2` dzielenie daje 0, więc wynik to 0. Przy domyślnej optymalizacji ONNX Runtime 1.32.0 na CPU mógł zamienić to wyrażenie na `6 / x` i zwrócić 3.

- W `frame`, także z wejściem typu `record`, błąd występował po ustawieniu wymiaru partii `B=1` przy tworzeniu sesji. Samo podanie jednego wiersza przy dynamicznym `B` nie ustala rozmiaru partii na stałe.
- W `raster` i `decide` błąd występował również w zwykłej sesji **bez ustawiania `B=1`**. Wejście programu `raster` nie ma wymiaru partii.

Uwzględnij też wyrażenia, w których między dzieleniem a mnożeniem występuje `+ 0`, `- 0`, `/ 1` lub suma jednoelementowa, np. `sum(i in 0..1, 1 / (p.a + 1)) * p.b`. Optymalizator może najpierw usunąć działanie, które nie zmienia wartości, a potem połączyć dzielenie z mnożeniem.

Jeśli Twój program zawiera takie obliczenia, zachowaj poprzednie pliki i skopiuj źródła do osobnego katalogu. W tym katalogu uruchom `aim build program.aim` w AIM 25.0.1 lub nowszym, zastępując `program.aim` nazwą swojego pliku. Sprawdź nowy plik ONNX w aplikacji z jej zwykłymi ustawieniami sesji. Sama aktualizacja AIM nie zmienia wcześniej wyeksportowanych plików.

### Pozostałe poprawki

- **Wynik sieci.** `aim run --tensor` sprawdza typ i wymiary wyniku przed jego wypisaniem. Przy rozbieżności kończy się kodem 1. Z opcją `--json` zwraca `ok=false` i opis błędu bez pola `output`.
- **Formularze HTML.** Jeśli pojedynczy próg sugerowałby wybór dla wartości wykluczonych przez `require`, formularz prosi o uzupełnienie pola. Ponów `aim pack` z nową nazwą pliku, aby zaktualizować formularz.
- **Duże pliki CSV.** Dla programów `frame` polecenie `aim verify --rows` porównuje modele partiami. Po przekroczeniu 1 MiB bufor odpowiedzi korzysta z pliku tymczasowego. Błędny wiersz CSV nadal wstrzymuje publikację całego wyniku.
- **Testy HTML.** Testy czekają na wynik uruchomienia WebAssembly, również przy wolniejszym starcie.

## Pierwsza próba

Uruchom polecenia w katalogu repozytorium, w aktywnym środowisku Pythona 3.10 lub nowszego. Użyj nowego katalogu na wyniki. Polecenia konwersji i budowy odmawiają nadpisania plików.

```sh
python -m pip install .
aim --version
mkdir proba-25
aim convert examples/lab2/fields.batch4.onnx --strict -o proba-25/pola.aim
aim build proba-25/pola.aim
aim verify proba-25/pola.safetensors --against examples/lab2/fields.batch4.onnx --json
```

`aim --version` wypisuje `AIM Language 26.0.0` lub nowszy numer. Otwórz `pola.aim`. Cztery warstwy wywołują jedną funkcję `gemm_relu`, każda z własnymi wagami. W pliku `pola.report.json` sprawdź `discovery.functions`, `weight_encoding`, `structure.exact` i `verification.exact`.

Na CPU z ONNX Runtime 1.32.0 ten przykład przeszedł 16 automatycznych prób bit po bicie dla 11 operacji i wyniku końcowego. Kod z plikiem wag zajmował 272 824 B, przy `--flat` 304 953 B. Rozmiar zależy m.in. od nazwy programu. Są to rozmiary plików. Rzeczywiste użycie pamięci wymaga osobnego pomiaru.

**Próba błędu.** W źródle `pola.aim` zmień `relu(v1)` na `identity(v1)`. Sprawdź edytowane źródło poleceniem `aim verify proba-25/pola.aim --against examples/lab2/fields.batch4.onnx --json`. Oczekuj kodu wyjścia 1, `structure.exact = false` i wskazania pierwszej różnicy w `verification.first_mismatch`. Wcześniejszy plik SafeTensors zachowuje poprzednią wersję funkcji.

## Co robią nowe funkcje i gdzie są ich granice

| Funkcja | Co sprawdzamy | Granice wyniku |
|---|---|---|
| [Funkcje w kodzie `net`](funkcje-net-25.md) | Konwerter wydziela powtórzenia i porównuje strukturę, wagi oraz obliczenia na próbkach. | Jedno wejście o stałych wymiarach i jedno wyjście, a po wydaniu 26.0 także [kilka wyjść](onnx-net-23.md#kilka-wyjść). Sugestia nazwy opisuje strukturę. Do ustalenia roli wyuczonej funkcji potrzebny jest eksperyment. |
| [Odtwarzanie macierzy FP32](macierz-net-25.md) | AIM sprawdza wszystkie bity, w tym znak zera. Przy braku oszczędności zachowuje pełne tablice. | Po zbudowaniu ONNX macierze mają pełny rozmiar. `--flat` wyłącza też wydzielanie funkcji. |
| [Graf ze stanem i wieloma portami](multi-net-25.md) | `--multi` sprawdza odtworzenie grafu. `source_bytes_exact` dotyczy bajtów pliku ONNX. Zmiana chronionego zakresu wag blokuje budowę. | Bez wag można obejrzeć kod. Po uzupełnieniu wag ponów konwersję. `inference_verified` i `optimization_enabled` pozostają fałszywe. |
| [Indeks oferty](aim-6.0.md#wybór-oferty-po-indeksie) i [formularze HTML](pakowanie-html.md) | Sprawdzamy zakres indeksu, remisy, brak dopuszczalnej opcji i zgodność przykładów JSON z wynikiem programu. | Obowiązują zadeklarowane granice tablic. Błędna odpowiedź w przykładach blokuje zapis strony. |

Próbki do weryfikacji własnego modelu dodaj przez [`--cases` i `--with-probes`](onnx-net-23.md). Jeżeli weryfikacja wykryje rozbieżność lub brakuje możliwości porównania, zachowaj oryginalny ONNX jako podstawę obliczeń.

## Sprawdzenie obu paczek

Po instalacji z bieżącego katalogu wykonaj poniższe polecenia. Test uruchamia zainstalowany moduł i archiwum `.pyz` w oddzielnych katalogach tymczasowych z izolacją Pythona. Sprawdza wersję, listę modułów wykonawczych, konwersję i wykrycie zmiany funkcji, odtworzenie bajtów ONNX przez `--multi` oraz spakowanie formularza.

```sh
python tools/package_aim.py
python -I tools/check_distribution25.py
python -m unittest tests.test_net_functions25 tests.test_matrix25 tests.test_net_multi25 tests.test_net_external25 tests.test_proposal_index25 tests.test_pack
aim test examples/decisions/delivery-index.aim examples/decisions/delivery-index.test.csv
aim pack examples/decisions/delivery-index.aim --examples examples/decisions/delivery-index.test.csv -o proba-25/oferty.html
```

Te same testy uruchamia [CI](../.github/workflows/test.yml) na Windows i Linuksie. Zachowujemy testy regresji z 24.0.1 dla dużych kosztów, losowania fraz z limitem bajtów i pustych partii danych.

## Co nadal badamy

Opcja `--lower-op` pozostaje [eksperymentalna](multi-net-25.md#rozwinięcie-jednego-operatora). Wymaga jawnego wyboru przy konwersji z `--multi`. Zmiana operatorów może zmienić zaokrąglenia.

Badania nad [Qwen4](eksperci-25.md), [SmolLM2 na Intel Arc](tekst-smol-25.md) i [większymi fragmentami grafów](funkcje-aimonnx-25.md) są dostępne w repozytorium. Paczki CLI pomijają folder `tools/`, w tym moduły eksperymentalne z `tools/qwen4`. AIM 25.0 nie daje gwarancji oszczędności RAM, tempa generacji ani wykonania pełnego Qwen4 na GPU lub NPU.
