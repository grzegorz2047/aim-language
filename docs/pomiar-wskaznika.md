# Ile trwa odczyt jednej ramki RGB?

[Detektor wskaźnika](wskaznik.md) przyjmuje trzy bajty RGB na ramkę. [Skrypt pomiarowy](../examples/indicator/bench.py) mierzy czas jednego wywołania `Stream.feed` z taką ramką w już uruchomionej sesji ONNX Runtime. Przy każdej ramce sprawdza dokładne bajty odpowiedzi, także brak komunikatu. Przykład służy do demonstracji na danych syntetycznych. Nie używaj go w systemach bezpieczeństwa ani do sterowania procesami krytycznymi.

## Powtórzenie pomiaru

Po [instalacji zależności](cli.md) otwórz PowerShell w katalogu AIM. Zbuduj plik strumieniowy i wykonaj krótką próbę. Ostatnie polecenie uruchamia pełny pomiar 10 000 ramek.

```powershell
.\aim.cmd build -O --stream --layout auto examples\indicator\indicator.aim
.\.venv\Scripts\python.exe examples\indicator\bench.py --frames 40 --warmup 20
.\.venv\Scripts\python.exe examples\indicator\bench.py
```

W systemach Linux i macOS w aktywnym środowisku Pythona zastąp `.\aim.cmd` przez `python aim.py`, a `.\.venv\Scripts\python.exe` przez `python`. Do testu innego wariantu tego samego detektora podaj ścieżkę po `--model`. Skrypt wymaga grafu ONNX zbudowanego z `--stream`.

## Co obejmuje test

- Po 100 domyślnych ramkach rozgrzewki skrypt przywraca stan początkowy programu. Zachowuje tę samą sesję ONNX Runtime. Później każda porcja zawiera jeden piksel i zachowuje stan z poprzedniej ramki.
- W każdym cyklu 20 ramek występują krótkie zakłócenia oraz seria słabych odczytów. W ramkach 3 i 17 oczekiwany jest komunikat o słabym sygnale, w 6 potwierdzenie czerwieni, w 13 potwierdzenie zieleni. Numeracja zaczyna się od 1. Pozostałe ramki nie powinny emitować bajtów. Dla 40 ramek oczekuj 8 zdarzeń, dla 10 000 ramek 2000.
- Skrypt kończy pomiar błędem przy rozbieżności odpowiedzi, przedwczesnym zatrzymaniu lub nieprawidłowym zakończeniu strumienia. Po sukcesie wypisuje JSON.
- `p50_ms` i `p99_ms` oznaczają medianę i 99. percentyl czasu obsługi ramki w milisekundach. `feed_seconds` sumuje czasy wywołań dla mierzonych ramek. Kompilacja, otwarcie sesji, rozgrzewka, sprawdzenie odpowiedzi i ostatnia pusta porcja kończąca strumień są poza pomiarem czasu.
- `peak_process_bytes` obejmuje szczytową pamięć rezydentną całego procesu skryptu, wraz z Pythonem, bibliotekami, modelem, rozgrzewką i tablicą pomiarów. `model_bytes` to rozmiar samego pliku ONNX.

## Przykładowy wynik

Pomiar na Windows 11, Intel Core Ultra 5 226V, Python 3.14.6 i ONNX Runtime 1.32.0, jeden wątek CPU, 100 ramek rozgrzewki.

| Miara | Wynik |
|---|---:|
| Ramki zgodne z oczekiwaniem | 10 000 / 10 000 |
| Zdarzenia | 2000 |
| Mediana czasu na ramkę | 3,54 ms |
| 99. percentyl | 8,36 ms |
| Suma czasów obsługi | 39,006 s |
| Szczytowa pamięć procesu | 64,1 MiB |
| Rozmiar modelu | 26 665 B |

Wynik zależy od komputera i jego obciążenia. Zmiana koloru wymaga trzech kolejnych zgodnych odczytów. Do opóźnienia wykrycia zmiany dochodzi więc czas oczekiwania na następne pomiary czujnika. Skrypt nie mierzy akwizycji danych ani jakości klasyfikacji rzeczywistych zdjęć.

## Testy skryptu

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_indicator_bench.py" -v
```

Testy sprawdzają reset po rozgrzewce, niepełny cykl 26 ramek, raport percentyli oraz odrzucenie zerowej liczby próbek i niezgodnego wyjścia.
