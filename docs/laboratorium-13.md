# Duet · AIM i lokalny Qwen

Duet pomaga dwóm osobom podzielić pracę. Wpisz listę ręcznie lub poproś lokalny Qwen o odczytanie notatki. Sprawdź propozycję. Program AIM znajduje najkrótszy możliwy czas ukończenia listy. Zaznaczaj zrobione czynności i zapisz plan jako tekst.

## Pierwsze uruchomienie

Otwórz [Duet](https://grzegorz2047.pl/aim-language/lab13.html) w przeglądarce na komputerze lub telefonie. Na ekranie startowym widzisz pięć przykładowych zadań i wynik **24 minuty**. Do ręcznego planowania wystarczy sama strona.

1. Wybierz **Wyczyść**, wpisz nazwę i czas, następnie **Dodaj zadanie**. Możesz podać od 1 do 24 zadań, każde po 1–255 całych minut. Pozostaw puste pole limitu, aby poznać najlepszy wynik bez terminu.
2. Kliknij **Podziel pracę**. Przy zbyt krótkim limicie wybierz **Policz bez limitu** albo sprawdź, o ile trzeba skrócić konkretną czynność.
3. Po podaniu limitu wybierz zadanie pod planem i kliknij **Sprawdź**. Duet znajdzie najdłuższy dopuszczalny czas, maksymalnie 255 minut. Dopuszcza przy tym zmianę całego przydziału. [Jak to obliczamy](laboratorium-12.md).
4. Odhaczaj gotowe pozycje. **Kopiuj** i **Zapisz TXT** uwzględniają aktualny stan. Zmiana listy lub ponowne planowanie zeruje postęp. **Cofnij zmianę** przywraca poprzednią listę po usunięciu lub zastąpieniu zadań. Listę i postęp przechowujemy tylko w otwartej karcie.

Obie osoby rozpoczynają jednocześnie, są równie szybkie i mogą wykonać każde zadanie. Zadania nie dzielą się i nie zależą od siebie. Jeśli przygotowanie kanapek wymaga wcześniejszych zakupów, zaplanuj te etapy oddzielnie. Plan nie uwzględnia przerw i dojazdów.

## Notatka z Qwen

Rozwiń **Dodaj zadania z notatki** i wybierz **Wstaw przykład**. Wpisz jednoznaczne czasy, np. „Kanapki 20 min. Napoje 5 min. Pakowanie 10 min.”. Połączenie z Qwen wymaga osobnego lokalnego modelu. Dostępne są trzy sposoby.

- **Własny plik GGUF** w uruchomionym lokalnie Duecie pozwala wybrać CPU lub GPU. Instrukcja poniżej.
- **Istniejący serwer** na tym samym urządzeniu. Wybierz llama.cpp z modelem o aliasie `qwen` na porcie 8080 albo Ollama z lokalnym `qwen2.5:0.5b` lub `qwen2.5:3b` na porcie 11434. Kliknij **Zapytaj Qwen**. Ustawieniami sprzętu zarządza wtedy serwer.
- **Ręczne przekazanie** na telefonie lub komputerze. Wybierz **Pokaż polecenie**, skopiuj tekst do własnej lokalnej aplikacji z Qwen, wklej odpowiedź w pole JSON i wybierz **Sprawdź odpowiedź**. Skorzystaj z tej ścieżki także wtedy, gdy przeglądarka odmawia połączenia z serwerem lokalnym. Nie trzeba wyłączać zabezpieczeń przeglądarki.

Przykład odpowiedzi, którą można wkleić samodzielnie

```json
{"tasks":[{"name":"Kanapki","minutes":20},{"name":"Napoje","minutes":5},{"name":"Pakowanie","minutes":10}]}
```

Porównaj każdy wpis z notatką, także gdy nie ma ostrzeżenia. Model może zgubić zadanie lub zmienić czas. Duet sprawdza, czy nazwa i czas występują razem w prostym zapisie „Kanapki 20 min” albo „20 min na kanapki”. Oddzielaj zadania przecinkiem, średnikiem, kropką lub nowym wierszem. Inne sformułowanie może wywołać ostrzeżenie mimo poprawnego odczytu. Zmiana notatki lub nowe zapytanie usuwa poprzednią odpowiedź z pola JSON.

Wybierz **Zastąp listę tymi zadaniami**. Popraw nazwy i liczby. Zero oznacza brak czasu i pozostawi puste pole. Po zatwierdzeniu przez **Podziel pracę** plan dla podanego przykładu trwa 20 minut.

## Komputer z własnym Qwen na CPU lub GPU

Jeśli masz już przygotowany lokalny pakiet Windows w `dist/duet-local`, otwórz **start.cmd** i poczekaj na adres. Przejdź do [lokalnego Duetu](http://127.0.0.1:4179/duet/lab13.html). Okno programu pozostaw otwarte. Aby zakończyć serwer, wciśnij Ctrl+C. Katalog lokalny nie należy do repozytorium i nie jest potrzebny do ręcznego planowania na stronie.

Przy własnej instalacji na Windows, Linux lub macOS przygotuj Node.js 22 lub nowszy, środowisko AIM, zaufany plik [Qwen2.5-0.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) i właściwą dla sprzętu [wersję llama.cpp](https://github.com/ggml-org/llama.cpp/releases). Wariant GPU wymaga odpowiedniej kompilacji, np. Vulkan. Z katalogu głównego projektu przygotuj stronę tylko raz.

```console
npm --prefix site ci
npm --prefix site run build
```

Wystartuj lokalny serwer poniższym poleceniem. Zastąp ścieżki własnymi, na Windows wskaż plik `llama-server.exe`.

```console
node tools/lab13-local.mjs --llama "/path/to/llama-server" --gguf "/path/to/qwen.gguf"
```

Wybierz **Qwen · własny plik GGUF** i urządzenie. Serwer przy każdym zapytaniu uruchamia odrębny proces, przekazuje notatkę i zamyka proces po odpowiedzi. Nie przestawia działających usług. Bez argumentów polecenie `node tools/lab13-local.mjs` obsługuje istniejący serwer i pozwala korzystać z lokalnej aplikacji bez połączenia z witryną.

| Wybór | Faktyczne wykonanie |
|---|---|
| CPU | Proces uruchamiany z `--device none -ngl 0 --no-kv-offload --no-op-offload`. |
| GPU | Pierwsze rozpoznane urządzenie z `--list-devices`, np. `--device Vulkan0 -ngl all`. Wymagane potwierdzenie przeniesienia warstw w logu. Duet pokazuje liczbę warstw. Część pracy może nadal wykonywać CPU. |
| Brak obsługi GPU | Duet odmawia użycia GPU i prosi o ręczny wybór CPU. Nie stosuje automatycznego przełączenia. |
| Serwer zewnętrzny względem Duetu | Duet nie wykrywa akceleracji tego serwera i nie zmienia jego ustawień. |
| Planista AIM | Zawsze lokalny ONNX Runtime Web w WebAssembly na CPU, niezależnie od urządzenia wybranego dla Qwen. |

[Opcje serwera llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) mogą zależeć od wydania. Sprawdzono Windows 11 z [wydaniem b13735](https://github.com/ggml-org/llama.cpp/releases/tag/b13735). Wersja eksperymentalna akceptuje identyfikatory Vulkan, CUDA, ROCm, Metal, SYCL i HIP. Serwer nie potwierdzi dostępności nierozpoznanego urządzenia. Ollama korzysta ze [strukturalnych odpowiedzi JSON](https://docs.ollama.com/capabilities/structured-outputs).

## Telefon i prywatność

Przed wyjściem z sieci kliknij **Pobierz offline**, zaczekaj na potwierdzenie i otwórz stronę ponownie w trybie samolotowym. Na Androidzie możesz skorzystać z **Zainstaluj**, jeśli pojawi się ta opcja. Na iOS użyj polecenia dodania witryny do ekranu początkowego i sprawdź stan offline również w otwartej ikonie. Pamięć witryny może zostać usunięta przez system.

Pakiet offline zapisuje programy AIM i witrynę. Pobranie Qwen jest oddzielne. Adres 127.0.0.1 na telefonie oznacza telefon. Nie kieruje ruchu do komputera. Jeśli telefon nie uruchamia lokalnego Qwen, nadal możesz ręcznie wypełnić listę lub wkleić JSON. Automatyczny wybór wykonawcy Qwen w przeglądarce telefonu nie jest dostępny bez lokalnego serwera Duetu.

Planista pracuje w przeglądarce. Notatka jest przekazywana do wskazanego serwera wyłącznie po kliknięciu **Zapytaj Qwen**. Używaj zaufanego programu z lokalnymi wagami. Inny serwer może rejestrować zapytania lub korzystać z usług zewnętrznych. Pliki TXT i schowek pozostają poza kontrolą aplikacji. Limit notatki to 800 znaków, czas oczekiwania 60 sekund. W razie pomyłki lub przerwania odpowiedzi dotychczasowa lista nie zostaje zastąpiona.

## Co sprawdziliśmy

[Próba ośmiu notatek](../examples/lab13/results.json) z Qwen2.5 0.5B Instruct Q4_0 na CPU dała pięć dokładnych list po usunięciu brzegowych spacji i ujednoliceniu wielkości liter. W trzech innych model uznał nagłówek za zadanie, pominął „kurz” lub powtórzył „pranie” zamiast „przygotowanie sali”. To mała próba syntetyczna, obejmująca również przykład z aplikacji. Nie opisuje ogólnej jakości modelu. JSON wymusza format, lecz nie gwarantuje prawdziwości zawartości.

[Próba dwóch urządzeń](../examples/lab13/devices.json) z tą samą notatką dała zgodne wyniki. Intel Arc 130V przez Vulkan potwierdził 25/25 warstw. Pojedyncze czasy zawierają start procesu, ładowanie modelu i interakcję z przeglądarką na współdzielonym komputerze, więc nie rozstrzygają przewagi GPU. Wykorzystano oficjalny plik `qwen2.5-0.5b-instruct-q4_0.gguf` o rozmiarze 428 730 208 bajtów, rewizja `9217f5db79a29953eb74d5343926648285ec7e67`. Test z wersją CPU bez GPU potwierdził potrzebę ręcznego wyboru. Nie testowano fizycznego telefonu, macOS ani działającej usługi Ollama. Dotyk sprawdzono w Playwright.

Po zbudowaniu strony i przygotowaniu Playwright uruchom

```console
python -m unittest -v tests.test_lab12_limit tests.test_lab13_duet
node tools/lab13-check.mjs
node tools/lab13-check.mjs --firefox
node tools/lab13-offline.mjs
node tools/lab13-check.mjs --managed "/path/to/llama-server" "/path/to/qwen.gguf" --report moj-sprzet.json
```

Dwa podstawowe testy przeglądarki korzystają z prawdziwego modelu AIM i kontrolowanej odpowiedzi Qwen. Test offline pobiera lokalny pakiet w osobnym profilu, odcina sieć i ponownie ładuje plan. Test z `--managed` uruchamia prawdziwe wagi Qwen. Do powtórzenia ośmiu notatek uruchom osobno `llama-server -m "/path/to/qwen.gguf" -a qwen --host 127.0.0.1 --port 8080 -c 2048 -np 1 -t 2 -tb 2 -ngl 0 --no-webui --cache-ram 0`, a w drugim oknie `node tools/lab13-qwen.mjs moje-notatki.json`. Raport wymaga nowej nazwy pliku.
