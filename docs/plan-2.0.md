# AIM Language • Propozycja rozwoju od 1.0 do 2.0

**Cel wersji 2.0**
Autor pisze reguły w plikach `.aim`, dołącza wytrenowane klasyfikatory i dostarcza jeden model z jawnymi wagami. Ten sam program obsługuje długi strumień danych porcjami. Autor może później wymienić zgodny klasyfikator, pozostawiając reguły bez zmian.

Punktem odniesienia jest [AIM 1.0](https://github.com/grzegorz2047/aim-language/tree/v1.0). Wszystkie nowe polecenia, nazwy plików i cele liczbowe poniżej są propozycjami. Plan nie zmienia zachowania wersji 1.0.

## Jak użytkownik sprawdzi, że osiągnęliśmy cel

Przykładem przewodnim będzie czytnik znaków `+`, `−` i `×` z obrazów w skali szarości. Obraz 8 × 8 zajmuje 64 bajty, po jednym na piksel, wierszami od lewej do prawej. Program składa obraz z kolejnych porcji wejścia, rozpoznaje znak i wypisuje jeden wiersz na obraz. Przy ocenie poniżej ustalonego progu wypisuje `?`. Niekompletną ostatnią ramkę zgłasza osobnym komunikatem.

1. Użytkownik trenuje małą sieć na lokalnym zestawie CSV i buduje czytnik.
2. Przenosi tylko plik ONNX do środowiska z ONNX Runtime. Do wykonania nie są potrzebne źródła, pliki CSV, kompilator ani usługa sieciowa. Alternatywą jest SafeTensors z ogólnym środowiskiem wykonawczym AIM.
3. Uruchamia ten sam zestaw obrazów w całości i porcjami, również z podziałem wewnątrz obrazu. Dostaje te same bajty i status końcowy.
4. Trenuje lepszy klasyfikator na trudniejszych przykładach, wymienia jego wagi w kopii gotowego programu i porównuje wyniki obu wersji. Reguła progu, obsługa wejścia i macierze sterujące pozostają identyczne.

## Dlaczego zaczynamy od reprezentacji wag

W [AIM 1.0](https://github.com/grzegorz2047/aim-language/blob/v1.0/docs/format.md) rozmiar stanu jest ustalany przy kompilacji, a warstwa sterująca ma limit 2048 neuronów. Opcja `-O` pakuje wagi, ale podczas wykonania odtwarzane są pełne macierze. W `sort.aim` jedynie 5533 z 606 060 pozycji macierzy `W` i `V` są niezerowe przed optymalizacją. Wariant sortowania z tablicą 32 bajtów, licznikami `u8` i limitami pętli 32 przekracza obecny limit.

Poniższy eksperyment wykonałem w pamięci na pięciu przykładach z wersji 1.0. Po standardowym `-O` zapisałem macierze `W` i `V` w formacie CSR. Dla każdej macierzy przechowałem wartości, indeksy kolumn, początki wierszy i kształt. Indeksy oraz kształt mają typ `int32`. Pozostałe tensory zachowałem. Po odtworzeniu obie macierze były identyczne z wejściowymi.

| Przykład | SafeTensors po `-O` | Próbny zapis CSR | Korzystniejszy zapis |
|---|---:|---:|---|
| `hello` | 836 B | 1 240 B | Gęsty |
| `calc` | 136 968 B | 12 441 B | CSR |
| `functions` | 736 713 B | 24 707 B | CSR |
| `hybrid` | 460 605 B | 21 408 B | CSR |
| `sort` | 607 472 B | 36 101 B | CSR |

To pomiar rozmiaru serializacji. Nowy format może wymagać dodatkowych metadanych. Czasy wykonania, zużycie RAM i rozmiar ONNX wymagają oddzielnych pomiarów. Sam zapis CSR nie usuwa limitu neuronów.

## Kolejność wydań i kryteria odbioru

### 1.1 • Ile kosztuje mój program?

- Rozszerzyć `aim inspect` na całe programy. Pokazać rozmiar stanu, liczbę neuronów i niezerowych wag, rozmiar pliku i budżet kroków. Dodać raport JSON i pomiary czasu kompilacji, startu, wykonania i szczytowej pamięci.
- Uruchamiać istniejące testy automatycznie na Windows i Linuksie. Zachować próbki plików wersji 1.0 do sprawdzania zgodności z nowym wykonawcą.
- **Odbiór.** Dla pięciu programów z tabeli użytkownik odtwarza pomiar jednym poleceniem. Raport podaje wersje bibliotek, sprzęt, dane wejściowe i liczbę powtórzeń. Poradnik wyjaśnia, jak odróżnić rozmiar pliku od pamięci procesu.

### 1.2 • Mniejsze modele

- Dodać opcjonalny zapis rzadki do SafeTensors i prototyp samodzielnego grafu ONNX. Zachować wariant gęsty. Wyboru dokonywać osobno dla każdego formatu, uwzględniając narzut indeksów.
- **Odbiór.** Dla `sort.aim` celem jest SafeTensors poniżej 64 KiB, dla `hello.aim` pozostaje dostępny mały wariant gęsty. Sprawdzić błędne indeksy, puste wiersze, zgodność wyników i błędów oraz odczyt starych modeli. Opisać, jak wymusić wariant do porównań.

### 1.3 • Większe programy

- Generować listy połączeń bez tworzenia wielkich macierzy tymczasowych. Wykonywać rzadkie operacje także w ONNX przy użyciu standardowych operatorów. Ustalić budżety liczby połączeń, stanu, pamięci i kroków przed rozszerzeniem limitów.
- **Odbiór.** Skompilować `sort32.aim` i porównać oba formaty z niezależnym sortowaniem dla pustego wejścia, duplikatów, wartości 0 i 255 oraz 1000 losowych ciągów do 32 bajtów. Bajt 33 ma spowodować status 1 i pusty wynik. Opublikować profil czasu i RAM oraz instrukcję diagnozowania przekroczeń limitu.

### 1.4 • Obliczenia i warunki

- Dodać `&&`, `||` z pomijaniem zbędnej prawej strony oraz mnożenie, dzielenie całkowite i resztę. Zacząć od operandów `u8`. Iloczyn dwóch `u8` wymaga `u16`. Przed implementacją ustalić priorytety, zakres wyniku i osobny status dzielenia przez zero.
- **Odbiór.** Sprawdzić wszystkie 65 536 par bajtów dla każdego działania, w tym zerowy dzielnik, oraz warunki pomijające niedozwolony odczyt. Dostarczyć kalkulator i tabelę reguł typowania.

### 1.5 • Biblioteki AIM i praca na tablicach

- Dodać lokalne moduły z jawnym importem, funkcje przyjmujące tablice stałej długości do odczytu i wywołanie klasyfikatora całym wektorem `u8`. Użytkownik przekaże 64 piksele jednym argumentem.
- **Odbiór.** Zbudować program z modułu odczytu ramki i modułu decyzji. Po usunięciu źródeł oba modele nadal działają. Przetestować cykle importów, kolizje nazw i niezgodne długości. Dołączyć przewodnik po projekcie wieloplikowym.

### 1.6 • Dane przetwarzane porcjami

- Zdefiniować jawne wejście i wyjście stanu oraz sygnał końca danych. Zakończenie porcji nie może uruchamiać kodu kończącego program. Zachować jednorazowe uruchomienie z 1.0. Wersja strumieniowa ma obsłużyć ten sam model przez wielokrotne wywołania.
- **Odbiór.** Porównać wynik i status dla wszystkich miejsc podziału krótkich wejść, pustych porcji, przerwanej ramki i błędu w ostatniej porcji. Zmierzyć pamięć przy rosnącej długości wejścia i stałym rozmiarze porcji. Opisać dwie opcje odbioru wyjścia. Tryb zgodny z 1.0 zatwierdza wynik po sukcesie, w razie potrzeby używając pliku tymczasowego. W trybie na żywo odbiorca zachowuje bajty przekazane przed błędem.

### 1.7 • Ocena modeli i opis klas

- Zapisać w programie nazwy i kolejność cech, kolejność klas oraz wymagania dotyczące wejścia. Dodać `aim evaluate` z macierzą pomyłek i wynikami dla poszczególnych klas. Przy progu odrzucenia pokazywać, ile decyzji odrzucono i ile zaakceptowanych było trafnych.
- **Odbiór.** Sprawdzić raport na ręcznie policzonym przykładzie. Zamieniona kolejność klas w zespole ma wywołać czytelny błąd. Instrukcja wyjaśni podział danych na trening, walidację i niezależny test. Ocena softmax nie gwarantuje prawdopodobieństwa poprawnej odpowiedzi.

### 1.8 • Wymiana części uczonej

- Zaproponować `aim replace` zapisujące nową kopię programu z innymi wagami wskazanego klasyfikatora. Pierwsza wersja wymaga zgodności architektury, typów, kolejności cech i klas. Parametry normalizacji włączone w wagi są wymieniane razem z nimi.
- **Odbiór.** Podmienić klasyfikator w obu formatach bez źródeł AIM. Porównać wszystkie tensory sterujące przed zmianą i po niej, sprawdzić współdzielenie wag w zespole oraz odmowę podmiany przy niezgodności. Udokumentować porównanie jakości i powrót do poprzedniego pliku.

### 1.9 • Kandydat do wydania

- Dostarczyć przykładowy czytnik znaków z generatorem syntetycznych obrazów, dwoma zestawami wag i testami rozdzielającymi błędy algorytmu od jakości klasyfikacji. Zamrozić format oraz składnię przed publikacją 2.0.
- **Odbiór.** Dla tych samych obrazów porównać oba formaty, optymalizację, wykonanie w porcjach i całości. Przetestować obrazy przesunięte, zaszumione, puste i niepełne. Podać wyniki na osobnym zbiorze testowym, ze wskazaniem, że pochodzą z danych syntetycznych. Dołączyć instrukcję uruchomienia poza repozytorium.

### 2.0 • Stabilny format i przenośne programy

- Opublikować specyfikację języka, układu tensorów i interfejsu strumieniowego, zestaw zgodności, kompilator, przykładowe modele i poradnik migracji z 1.0. Oznaczyć wersję źródeł i wersję formatu niezależnie.
- **Odbiór.** W czystych środowiskach Windows i Linux przejść istniejące 25 przypadków zgodności 1.0 i nowe przypadki 2.0. Odczytać zachowane modele 1.0, uruchomić sam ONNX bez AIM oraz SafeTensors bez kompilatora. Powtórzyć pomiary z 1.1 i opisać regresje przed wydaniem.

## Co obowiązuje w każdym wydaniu

Każda funkcja otrzymuje działający przykład, oczekiwany wynik, test poprawnego użycia, przypadki graniczne, błąd z instrukcją naprawy i rozdział dokumentacji po polsku. Kod w instrukcjach ma być uruchamiany automatycznie. Dla funkcji wykonawczych porównujemy dokładne bajty i statusy w obu formatach, z optymalizacją i bez niej. W przypadku klasyfikatorów osobno oceniamy zgodność wykonania tych samych wag oraz jakość predykcji.

Jeśli profilowanie wykaże, że rzadki ONNX jest wolniejszy dla konkretnego modelu, zachowujemy wybór formatu i publikujemy pomiary. Jeśli większy program wymaga zbyt dużo pamięci, najpierw poprawiamy generowanie i wykonanie. Samo podniesienie limitu nie spełnia celu 1.3.

Poza zakresem tego planu pozostają nieograniczona pamięć, rekurencja bez ustalonego limitu, dowolne grafy modeli zewnętrznych oraz trenowanie dużych modeli językowych. Przy takim zakresie całą ścieżkę od źródła do wykonania można sprawdzać lokalnie na CPU.
