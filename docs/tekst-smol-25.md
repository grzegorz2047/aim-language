# Dev6.7 · SmolLM2 na DirectML z opcjonalnym układem oszczędnym

[generate_smol.py](../tools/qwen4/generate_smol.py) służy do lokalnego uzupełniania tekstu przez SmolLM2-135M-Instruct w FP32. Domyślnie działa na oryginalnym grafie ONNX. Tylko jawne podanie `--memory-saving` z katalogiem C włącza układ przygotowany przez AIM. Nie zmieniamy konfiguracji innych poleceń, w tym `aim.py`.

## Uruchomienie na laptopie testowym

Przykład zakłada katalog źródłowy AIM i środowisko Pythona z ONNX Runtime DirectML i tokenizers. Pierwsze polecenie generowania nie wymaga pakietu C. Jeśli tworzysz własny katalog z plikami C, użyj [instrukcji przygotowania z AIMMAP](warstwa-smol-25.md) i narzędzia [smol_external_dml.py](../tools/qwen4/smol_external_dml.py). Zapisuje ono osobny pakiet do nowego katalogu, z kontrolą sumy przed publikacją. Nie zastępuje źródłowego ONNX.

```powershell
$hf = 'E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac'
$bundle = 'E:/AIM/work/dev6/SmolLM2-dev65-fp32'
$opts = @('--model', "$hf/onnx/model.onnx", '--tokenizer', "$hf/tokenizer.json",
          '--prompt', 'The capital of France is', '--steps', '8')
python tools/qwen4/generate_smol.py @opts
python tools/qwen4/generate_smol.py @opts --memory-saving $bundle
```

Powtórz `--prompt`, aby obsłużyć kilka niezależnych wejść w tej samej sesji. Każde żądanie zeruje pamięć KV. Model wybiera największy logit w każdym z 2–64 kroków. Obowiązuje limit 256 pozycji łącznie, liczonych jako długość wejścia + liczba kroków − 1. Tekst kończy się przed pierwszym tokenem EOS. Tryb pojawia się na strumieniu błędów, a tekst na standardowym wyjściu. Opcja `--report nowy.json` zapisuje lokalnie m.in. identyfikatory wejść i odpowiedzi, tekst oraz skróty logitów. Raport może zawierać dane prywatne.

## Zakres sprawdzenia

Tryb oszczędny ograniczyliśmy do używanego w próbach zestawu Intel Arc 130V (8 GB), sterownik 32.0.101.8860, ONNX Runtime 1.24.4 oraz przypiętych skrótów modelu, tokenizera i pakietu. Brak pliku, inny skrót, nieobsługiwane środowisko lub różnica bitów w kontroli przerywa polecenie. Aby wrócić do oryginału, pomiń opcję `--memory-saving`.

Przed pierwszym zapytaniem w każdym procesie trybu oszczędnego program otwiera oryginał, generuje trzy kroki dla ustalonego wejścia 32-tokenowego i zwalnia sesję. Następnie wykonuje tę samą próbę w C. Porównuje identyfikatory tokenów i skróty pełnych logitów FP32, w tym dla całego wejścia. Po zgodnej kontroli obsługuje podane zapytania już tylko w C. Taka kontrola dotyczy próbki. Nie weryfikuje z góry odpowiedzi dla każdego możliwego tekstu.

Na tym laptopie obie ścieżki zwróciły identyczne tokeny, skróty logitów i tekst dla dwóch dodatkowych wejść po pięć tokenów i ośmiu kroków na wejście. Były to `The capital of France is` i `The blue car crossed the`. ONNX Runtime zgłosił, że część operacji na kształtach wykonuje CPU. Do obliczeń modelu wybrano DirectML.

W [osobnym pomiarze układu C](serie-smol-25.md) największa próbkowana wartość pamięci współdzielonej GPU spadła średnio o około 15% dla wejścia 32-tokenowego. Próbne załadowanie oryginału w tym narzędziu kosztuje czas i pamięć. **Nie potwierdziliśmy obniżenia szczytu dla całego polecenia z kontrolą wstępną** ani zgodności czasu z tolerancją 1%. [Krótki test szybkości](szybki-smol-25.md) opisuje osobny układ trzech aktywnych sesji.
