# Migracja z AIM 1.0 do 2.0

## Zacznij od istniejącego modelu

Zachowaj działające pliki. Po [instalacji](cli.md) w nowym środowisku możesz uruchomić program ONNX lub SafeTensors z 1.0. Nie musisz odtwarzać treningu. W repozytorium pozostawiliśmy oryginalne binaria 1.0 jako próbki zgodności.

```powershell
.\aim.cmd run examples/hello.onnx
.\aim.cmd run examples/hello.safetensors
.\aim.cmd inspect examples/sort.opt.onnx --json
.\aim.cmd verify examples/sort.aim --bytes 7 0 2
```

Dwa pierwsze polecenia zwracają `hello world`. Ostatnie powinno zwrócić `0 2 7`. Weryfikuj własny kod na reprezentatywnych wejściach i przypadkach granicznych. `verify` może ponownie trenować sieć, jeśli źródło zawiera `train`.

## Wybierz ustawienia zgodne z odbiorcą

| Czego potrzebujesz | Co zrobisz |
|---|---|
| Odbiorca oczekuje jednego wejścia `input` | Zbuduj zwykły ONNX bez `--stream`. Przy wyjściu `status` sprawdź je przed użyciem wyniku. |
| Odbiorca SafeTensors zna tylko W i V z 1.0 | Zachowaj stare pliki lub wymuś `--layout dense` w granicach budżetu. Dla statusu dzielenia przez zero i nowych opisów użyj aktualnego wykonawcy. |
| Zależy Ci na rozmiarze | Dodaj `-O --layout auto`. Polecenie porówna dostępne warianty. Małe programy często zyskują na zapisie gęstym. |
| Strumień przekracza pamięć | Skorzystaj z [porcji wejścia](strumienie.md). Eksportuj ONNX przez `--stream`. Stare pliki SafeTensors obsłuży nowa biblioteka. |
| Chcesz aktualizować klasyfikator | Przed pierwszym wydaniem programu zapisz nagłówki cech i listę `classes`. Do wcześniejszych modeli bez opisu nie da się wiarygodnie przypisać nazw po samych liczbach. Zobacz [ocenę](ocena.md) i [wymianę](wymiana.md). |

Nowszy kompilator nadal rozpoznaje źródła 1.0. Podczas kompilacji domyślnie zastępuje wcześniejszy wynik o tej samej nazwie. Opcje `--layout` nie dopisują sufiksu, `-O` dodaje `.opt`, a `--stream` dodaje `.stream`. Uważaj na eksport dodatkowych klasyfikatorów przy treningu. Pracuj na kopii katalogu, jeżeli zamierzasz porównać dwie wersje.

## Porównanie pomiarów

Ponownie uruchomiono [polecenie dla pięciu programów](profilowanie.md) na źródłach w wersji 1.1 (commit `56f6b87`) i 2.0, z `-O`, wejściem 7, 0, 2 i trzema powtórzeniami po rozgrzewce. Warunki to Windows 11, CPU Intel x64, Python 3.14.6, NumPy 2.5.5, ONNX 1.24.0, ONNX Runtime 1.32.0 i SafeTensors 0.8.0. Wersję 2.0 zmierzono oddzielnie z `--layout dense` i `--layout sparse`. W tabeli dla 2.0 pokazano mniejszy wariant, gęsty dla `hello` i rzadki dla pozostałych.

| Przykład | SafeTensors 1.1 → 2.0, B | ONNX 1.1 → 2.0, B | Mediana ONNX 1.1 → 2.0, ms | Szczyt procesu 1.1 → 2.0, MiB |
|---|---:|---:|---:|---:|
| hello | 836 → 868 | 2198 → 2215 | 0,196 → 0,202 | 88,0 → 87,6 |
| calc | 136 968 → 9989 | 138 331 → 11 662 | 3,59 → 2,71 | 89,4 → 88,2 |
| functions | 736 713 → 19 267 | 738 068 → 20 925 | 35,89 → 14,83 | 97,9 → 89,1 |
| hybrid | 460 605 → 17 152 | 467 726 → 24 576 | 14,02 → 5,94 | 95,2 → 90,5 |
| sort | 607 472 → 30 453 | 608 991 → 32 275 | 19,88 → 15,64 | 95,8 → 89,1 |

Są to krótkie pomiary przy współdzielonym obciążeniu CPU. Czasy pracy mogą się zmieniać. Wzrost rozmiaru najmniejszego modelu wynika z metadanych wersji formatu. Dla kalkulatora gęste SafeTensors działało w 2.0 odrobinę szybciej niż rzadkie (1,23 wobec 1,40 ms), mimo większego pliku.

### Pomiar pamięci strumienia

Uruchom poniższe polecenia w środowisku z zależnościami AIM. Każde uruchomienie tworzy program kopiujący bajty i od razu sprawdza każdą porcję. Zmiana liczby porcji z 16 na 2048 zwiększa ilość danych ze 1024 do 131 072 bajtów przy porcji 64 B.

```powershell
python tests/verify_stream_memory.py onnx 16
python tests/verify_stream_memory.py onnx 2048
python tests/verify_stream_memory.py safetensors 16
python tests/verify_stream_memory.py safetensors 2048
```

Szczyt pamięci procesu dla ONNX wyniósł odpowiednio 90 398 720 i 90 755 072 bajty. Dla SafeTensors oba pomiary dały 50 073 600 bajtów. Wyniki dotyczą odbiorcy na bieżąco zużywającego wyjście modelu.
