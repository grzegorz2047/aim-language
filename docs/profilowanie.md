# AIM 1.1 • Ile kosztuje mój program?

Otwórz PowerShell w katalogu AIM po [instalacji](cli.md). Komenda `inspect` odczytuje strukturę całego programu lub warstw klasyfikatora. Do pomiaru czasu potrzebujesz pliku źródłowego.

```powershell
.\aim.cmd inspect examples/hello.onnx
.\aim.cmd inspect examples/sort.opt.safetensors --json
.\aim.cmd profile -O examples/hello.aim examples/calc.aim examples/functions.aim examples/hybrid.aim examples/sort.aim --bytes 7 0 2 --repeat 3 --json
```

Dla opublikowanego `hello.onnx` zobaczysz 12 pól stanu, 12 neuronów i 80 niezerowych połączeń spośród 528 pozycji macierzy W i V. Raport nie sprawdza poprawności obliczeń dowolnego grafu ONNX. Do próby programu na konkretnym wejściu użyj [verify](sprawdzanie.md).

`profile` wczytuje źródło, kompiluje program i eksportuje go w pamięci. Bloki `train` oznaczają trening. Pliki na dysku pozostają bez zmian. Każdy program otrzymuje osobny proces. Bez `--json` zobaczysz skrót. W JSON każdy element listy odpowiada jednemu źródłu.

| Pole | Interpretacja |
|---|---|
| `program` | Liczba neuronów, długość stanu, budżet na bajt lub EOF, liczba wag sterujących i parametrów wyuczonych |
| `compile_ms` | Czas jednej kompilacji, łącznie z treningiem i optymalizacją, po załadowaniu bibliotek |
| `file_bytes`, `export_ms` | Rozmiar serializacji i czas jej utworzenia dla każdego formatu |
| `load_ms` | Wczytanie SafeTensors lub utworzenie sesji ONNX Runtime z bajtów w pamięci |
| `median_ms`, `samples_ms` | Mediana i wszystkie czasy wykonania po jednej rozgrzewce. SafeTensors obejmuje przygotowanie wykonawcy. ONNX używa tej samej sesji. |
| `peak_process_bytes` | Szczyt fizycznej pamięci całego procesu dla jednego programu, włącznie z Pythonem, bibliotekami, kompilacją i oboma wykonawcami |

Raport zawiera także profil CPU, system, wersje Pythona i bibliotek, liczbę powtórzeń i dokładne wejście w zapisie szesnastkowym. Przy udostępnianiu raportu pamiętaj o zawartości wejścia. Porównuj tę samą maszynę, dane i liczbę powtórzeń. Rozmiar pliku i RAM mogą się znacznie różnić. Powtórzenia dotyczą wykonania. Jeśli otrzymasz błąd zakresu, podaj `--repeat` od 1 do 1000. Jeśli wykonawcy zwrócą różne bajty, polecenie przerywa pomiar z błędem. `profile` i `tune` obsługują programy sekwencyjne. Dla ramek i planów zgłoszą to wprost.

Od wersji 1.2 dodaj do `profile` opcję `--layout dense` lub `--layout sparse`, aby [porównać obie reprezentacje](rzadkie-wagi.md). Pole `layout` wskazuje zmierzony wariant.
