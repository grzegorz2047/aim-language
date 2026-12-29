# Dev6.7 · SmolLM2 na DirectML z opcjonalnym układem oszczędnym

[generate_smol.py](../tools/qwen4/generate_smol.py) służy do lokalnego uzupełniania tekstu przez SmolLM2-135M-Instruct w FP32. Domyślnie działa na oryginalnym grafie ONNX. Tylko jawne podanie `--memory-saving` z katalogiem C włącza układ przygotowany przez AIM. Nie zmieniamy konfiguracji innych poleceń, w tym `aim.py`.

## Uruchomienie na laptopie testowym

Przykład zakłada katalog źródłowy AIM i środowisko Pythona z ONNX Runtime DirectML i tokenizers. Pierwsze polecenie generowania nie wymaga pakietu C. Jeśli tworzysz własny katalog z plikami C, użyj [instrukcji przygotowania z AIMMAP](warstwa-smol-25.md) i narzędzia [smol_external_dml.py](../tools/qwen4/smol_external_dml.py). Zapisuje ono osobny pakiet do nowego katalogu, z kontrolą sumy przed publikacją. Nie zastępuje źródłowego ONNX.

```powershell
$hf = 'E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac'
$bundle = 'E:/AIM/work/dev6/SmolLM2-dev65-fp32'
$native = "$hf/onnx/model.onnx"
$opts = @('--tokenizer', "$hf/tokenizer.json", '--prompt', 'The capital of France is', '--steps', '8')
python tools/qwen4/generate_smol.py @opts --model $native
python tools/qwen4/generate_smol.py @opts --memory-saving $bundle
python tools/qwen4/generate_smol.py @opts --memory-saving $bundle --model $native --check-original
```

Każde polecenie działa niezależnie. Wybierz pierwsze dla oryginalnego ONNX, drugie dla jednej sesji C, a trzecie do porównania obu wariantów. **W drugim poleceniu plik oryginału jest zbędny.** Jeśli mimo to dodasz `--model`, program ostrzeże, że odczyta cały wskazany plik do sprawdzenia jego sumy. W raporcie oznaczy to przez `original_file_checked`. Porównanie wygenerowanych odpowiedzi wymaga `--check-original`.

Powtórz `--prompt`, aby obsłużyć kilka niezależnych wejść w tej samej sesji. Każde żądanie zeruje pamięć KV. Model wybiera największy logit w każdym z 2–64 kroków. Obowiązuje limit 256 pozycji łącznie, liczonych jako długość wejścia + liczba kroków − 1. Tekst kończy się przed pierwszym tokenem EOS. Tryb pojawia się na strumieniu błędów, a tekst na standardowym wyjściu. Opcja `--report nowy.json` zapisuje lokalnie m.in. identyfikatory wejść i odpowiedzi, tekst oraz skróty logitów. Raport może zawierać dane prywatne.

## Zakres sprawdzenia

Tryb oszczędny ograniczyliśmy do używanego w próbach zestawu Intel Arc 130V (8 GB), sterownik 32.0.101.8860, ONNX Runtime 1.24.4 oraz przypiętych skrótów modelu, tokenizera i pakietu. Brak pliku, inny skrót, nieobsługiwane środowisko lub różnica bitów w kontroli przerywa polecenie. Aby wrócić do oryginału, pomiń opcję `--memory-saving`.

Przed pierwszym zapytaniem w trybie oszczędnym sesja C generuje trzy kroki dla ustalonego wejścia 32-tokenowego. Porównuje identyfikatory wejścia, trzy kolejne tokeny oraz skróty SHA-256 pełnych logitów FP32 z zapisanym wzorcem oryginalnego ONNX. Pierwszy skrót obejmuje wszystkie 32 pozycje, kolejne po jednej. Raport `preflight` wskazuje też sumę profilu źródłowego. Po zgodnej próbie ta sama sesja obsługuje zapytania. Kontrola dotyczy tylko próbki.

Przy `--check-original` program po zwolnieniu sesji C otwiera oryginał i powtarza próbę kontrolną oraz wszystkie zapytania. Porównuje identyfikatory wejścia, tokeny, skróty logitów z każdego kroku i wynikowy tekst. Dopiero zgodność całego zestawu ustawia `verified_against_original` i pozwala wypisać odpowiedzi. Przy rozbieżności program kończy pracę bez odpowiedzi i bez raportu.

Na tym laptopie potwierdziliśmy otwarcie jednej sesji w drugim wariancie i dwóch kolejnych w trzecim. Dla pięciu wejść o długości 5, 5, 1, 32 i 200 tokenów uzyskaliśmy zgodność wszystkich 40 kroków, łącznie ze skrótami logitów i tekstem. Pierwsze dwa wejścia to `The capital of France is` i `The blue car crossed the`. Wyniki porównaliśmy też z wcześniejszymi wynikami samego ONNX. ONNX Runtime zgłosił, że część operacji na kształtach wykonuje CPU. Do obliczeń modelu wybrano DirectML.

W [osobnym pomiarze układu C](serie-smol-25.md) największa próbkowana wartość pamięci współdzielonej GPU spadła średnio o około 15% dla wejścia 32-tokenowego. **Nie potwierdziliśmy obniżenia szczytu dla całego polecenia z kontrolą wstępną** ani zgodności czasu z tolerancją 1%. [Krótki test szybkości](szybki-smol-25.md) opisuje osobny układ trzech aktywnych sesji.
