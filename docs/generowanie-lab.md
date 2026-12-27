# 6.8. Sprawdź decyzję generatora i odtwórz szkic lokalnego modelu

Zacznij od [opisu programu i formatu danych](generowanie.md). Z katalogu
AIM wykonaj poniższe polecenia.

```sh
python aim.py writer trace examples/generation/notice.aim --row 48 48 51 49 50 52 240 0 9
python aim.py writer audit examples/generation/notice.safetensors examples/generation/notice.onnx
```

## Ślad i audyt

`trace` pokazuje najkrótszą wersję i dodatkowy budżet w bajtach. W tym
rekordzie minimum wynosi 64 bajty, limit 128. Pole `extra` podaje o ile dłuższa
jest dana opcja od najkrótszej w tym samym kroku. Wiersz z `allowed=false`
odpada przed wyborem bez względu na ocenę `score`. W trybie losowania
`selected` może różnić się od opcji z najwyższą oceną. Po odmowie lub użyciu
szablonu ślad zawiera tylko kontrolę wstępną oraz wynik końcowy.

`audit` porównuje gotowe generatory z zaufanym wzorcem podanym jako pierwszy
argument. Sprawdza typy, limity, treści reguł i awaryjny szablon.
Dla ONNX porównuje także operacje i stałe z ponownie zbudowanym grafem.
Dopuszcza zmiany pięciu tablic `writer.*` w granicach kontraktu.
Dodaj `--require-change`, jeśli odrzucasz również identyczne wagi.
Odmowa audytu kończy polecenie z błędem. Samodzielne wykonanie pliku
nie zastępuje porównania z zaufanym wzorcem.

## AIM Lab. Lokalny model przez zapis szkiców

Wariant laboratoryjny pozwala sprawdzić odpowiedzi większego modelu
działającego na Twoim komputerze. Zachowuje ten sam numer, czas i składnię
co generator. Działa offline. Przykład niżej używa skrótu dołączonych małych
wag jako identyfikatora oraz dwóch **ręcznie przygotowanych** odpowiedzi
i czasów. To test weryfikatora.

```sh
python aim.py writer replay examples/generation/notice.aim examples/generation/local.json --weights examples/generation/writer.safetensors --row 48 48 51 49 50 52 240 0 9
```

W [zapisie prób](../examples/generation/local.json) pierwszy tekst podaje
godziny zamiast minut. Wynik zawiera `["GRAMMAR", "ACCEPTED"]`, decyzję
`ACCEPTED` oraz treść drugiej próby. Zadeklarowane czasy 500 i 375 ms
mieszczą się łącznie w 1000 ms.

1. Wskaż lokalny plik wag. Polecenie `request` jedynie odczytuje jego bajty
   do obliczenia SHA-256. Zapisz JSON do nowego pliku UTF-8.
2. Przekaż obiekt `request` swojemu lokalnemu adapterowi. Poproś o połączenie
   po jednym elemencie kolejnych list `alternatives`, bez dodatkowych słów
   i formatowania. Adapter sam wywołuje model, ustawia ziarno i przerywa pracę
   po przekroczeniu czasu. Wypełnia `drafts` kolejnymi obiektami
   `{"elapsed_ms":125,"text":"..."}`. Mierz czas pojedynczej próby w ms.
   Nie zmieniaj obiektu `request`.
3. Uruchom `replay` z tym samym rekordem i parametrami. Wskaż zapisany plik
   i te same wagi. Zmiana numeru, ziarna, reguły, limitu lub pliku wag
   blokuje odtworzenie.

```sh
python aim.py writer request examples/generation/notice.aim --weights lokalny.gguf --row 48 48 51 49 50 52 240 0 9 --attempts 3 --timeout-ms 1000
python aim.py writer replay examples/generation/notice.aim moje-proby.json --weights lokalny.gguf --row 48 48 51 49 50 52 240 0 9 --attempts 3 --timeout-ms 1000
```

Obowiązuje limit 1…8 prób i 1…60 000 ms na całość oraz 64 KiB na plik
z zapisem. `TOO_LONG` odrzuca zbyt wiele bajtów UTF-8, `GRAMMAR` także
dodatkową cyfrę, inny numer lub jednostkę. Weryfikator zatrzymuje się
na pierwszej akceptacji albo po przekroczeniu łącznego czasu (`TIMEOUT`).
Po wyczerpaniu dostarczonych prób zwraca `EXHAUSTED`. Pokazuj treść jedynie
przy `decision="ACCEPTED"`. Sprawdzenie zapisanych czasów nie dowodzi
ich autentyczności. Eksperyment odtwarza decyzję weryfikatora. Sam model
zewnętrzny nie jest częścią eksportowanego grafu.

```sh
python -m unittest discover -s tests -p test_generation_lab.py -v
```


## Uruchomienie adaptera z limitem czasu

Polecenie `local` uruchamia wskazany skrypt w osobnym procesie Pythona. Uruchamiaj wyłącznie swój lub sprawdzony kod. Skrypt ma uprawnienia bieżącego użytkownika. Do [przykładu](../examples/generation/adapter.py) wystarcza dołączony, mały model ONNX. Ani klucz, ani połączenie z usługą nie są potrzebne.

```sh
python aim.py writer local examples/generation/notice.aim moja-proba.json --adapter examples/generation/adapter.py --weights examples/generation/notice.onnx --row 48 48 51 49 50 52 240 0 9 --timeout-ms 10000
python aim.py writer replay examples/generation/notice.aim moja-proba.json --weights examples/generation/notice.onnx --row 48 48 51 49 50 52 240 0 9 --timeout-ms 10000
```

Wybierz nową nazwę logu. Za każdym razem odczytaj `decision`. Do użycia kwalifikuje się tylko `ACCEPTED`. Log zawiera rekord i szkice, więc traktuj go tak samo jak dane wejściowe.

Aby zastosować większy model, zmień funkcję `draft` we własnej kopii adaptera. Jako pierwszy argument skrypt otrzyma ścieżkę wag. Na standardowym wejściu odczyta JSON z polami `request` i `attempt` (od 1). Użyj `request.seed`, `request.alternatives` i limitu `request.max_bytes`. Na standardowe wyjście wypisz jeden napis JSON o rozmiarze do 4096 bajtów wraz z kodowaniem. Diagnostykę kieruj na stderr. AIM mierzy łączny czas uruchamiania adapterów wraz z ładowaniem modelu. Po przekroczeniu budżetu kończy proces adaptera i zapisuje `TIMEOUT`. Odczyt skrótu wag i zapis pliku są poza tym pomiarem. Stosuj adapter, który wykonuje obliczenia bezpośrednio we własnym procesie.
