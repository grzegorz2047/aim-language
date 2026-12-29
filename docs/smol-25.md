# Dev6 · Pełny SmolLM2 na Intel Arc

**Odtworzyliśmy cały plik ONNX z archiwum zajmującego 34,49% oryginału.** Każdy z 540 345 794 bajtów wraca bez zmian. Generację sprawdzamy na tej samej sieci ONNX, z identycznym sposobem podania stanu uwagi. Po odtworzeniu ONNX znowu zajmuje pełny rozmiar. Nie potwierdziliśmy oszczędności RAM ani braku spowolnienia. Kod działa w osobnych narzędziach badawczych. Kolejny eksperyment mierzy [pamięć podczas obliczeń i wpływ współdzielenia tabeli słownika](pamiec-smol-25.md).

## Co się kompresuje

Użyliśmy [HuggingFaceTB/SmolLM2-135M-Instruct, rewizja 12fd25f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). Wymagane są pliki `onnx/model.onnx` i `tokenizer.json` w oryginalnym układzie katalogów. Oba skróty sprawdza [próbnik generacji](../tools/qwen4/probe_smol_generation.py). W trybie archiwum ścieżka `--model` wskazuje położenie względem słownika. Sam model pochodzi wtedy z archiwum.

W 134 515 210 ze 135 039 296 liczb FP32 zapisanych w inicjalizatorach dolne 16 bitów jest zerowe. Dwie tablice obrotów pozycyjnych `cos_cache` i `sin_cache` mają łącznie 524 086 liczb z niezerową dolną połową. Nie wolno ich obciąć.

[Próbny format](../tools/qwen4/inline_pack.py) dzieli osadzone dane FP32 na fragmenty do 4 MiB. Pozostałe bajty pliku przechowuje dosłownie. Dla każdego fragmentu wybiera najmniejszą reprezentację spośród surowego zapisu, Zstd, Zstd po rozdzieleniu czterech bajtów na osobne kolumny oraz Zstd dwóch starszych kolumn. Ostatni wariant wymaga, aby obie młodsze kolumny całego fragmentu były zerowe. Zachowujemy wzorce bitów. Algorytm nie zaokrągla liczb.

| Cały plik, rozmiary w bajtach | Zstd 1 | Zstd 5 |
|---|---:|---:|
| Sam Zstd na tych samych blokach, łącznie z metadanymi | 260 099 187 | 238 039 244 |
| Rozdzielenie czterech bajtów FP32, metadane dosłownie | 186 369 813 | 190 517 676 |
| Wybór wariantu dla każdego fragmentu, metadane dosłownie | **186 367 444** | 190 515 408 |

Każdy wynik uwzględnia 5223 B na 575 nagłówków rekordów, nagłówek archiwum i SHA-256. Dla poziomu 1 wybrano 216 rekordów z czterema kolumnami, 84 z dwiema i 275 dosłownych. Zysk wobec samego rozdzielenia bajtów wynosi tylko 2369 B. Wobec zwykłego Zstd 1 oszczędzamy 28,35%. To wynik dla eksportu FP32. Przy innym źródle, np. już zapisanym w BF16, proporcje mogą być inne.

[Narzędzie pakujące](../tools/qwen4/pack_inline_onnx.py) sprawdza odtworzenie podczas kodowania, ponownie otwiera plik tymczasowy i niezależnie odtwarza dane do licznika SHA-256. Dopiero po weryfikacji publikuje archiwum. Wymaga nowych nazw. W jednym pomiarze wydanie archiwum poziomu 1 zajęło 9,41 s kodowania i 1,24 s weryfikacji strumieniowej. Wczytanie do pełnego bufora w RAM jest mierzone osobno. Format obejmuje pojedynczy plik z osadzonymi inicjalizatorami. Nie obsługuje zewnętrznych wag.

## Dlaczego generacja wymagała wspólnego bufora

Na Intel Arc 130V, sterownik 32.0.101.8860, ONNX Runtime DirectML 1.24.4, tryb z nowym wyjściem KV na każdy krok dał błędne wartości już przy drugim tokenie. W piątym kroku wszystkie 49 152 logity były NaN. Wyłączenie metakomend sterownika w osobnej próbie zakończyło się samymi zerami w kroku szóstym. Sam test skończoności nie wykrywa wcześniejszych błędów.

W trybie `--shared-kv` każda z 30 warstw dostaje osobny bufor kluczy i wartości na GPU. Dla każdego z 60 buforów IOBinding przypina **ten sam OrtValue** do odpowiadających sobie portów `past_key_values` i `present`. Pojemność jest stała, pozycje niewykorzystane mają zera w masce. Przed każdym przebiegiem tworzymy świeże, wyzerowane bufory.

[Izolowana próba GroupQueryAttention](../tools/qwen4/probe_gqa.py) używa zerowych zapytań i znanej średniej wartości. Testujemy stałe oraz zmienne klucze i wartości, dwie rangi wektora długości oraz oba ustawienia metakomend. Osiem wariantów po 10 wywołań daje 80 obserwacji na sposób przekazania pamięci.

| Tryb GQA | Kroki z prawidłowym aktywnym KV | Największy błąd względem średniej |
|---|---:|---:|
| Rosnące, osobne bufory od pustego stanu | 8/80 | 20,59 |
| Rosnące, osobne bufory z jednym tokenem na początku | 0/80 | 23,44 |
| Przeliczanie prefiksu bez portów przeszłości | 80/80 | 0,00000191 |
| Wspólny bufor na wejściu i wyjściu | 80/80 | 0,00000191 |

W 52 z 80 kroków współdzielonego wariantu również wyjście uwagi było identyczne bitowo z CPU. Pozostałe kroki dały drobne różnice numeryczne. Porównanie CPU z GPU i porównanie dwóch źródeł tego samego modelu na GPU odpowiadają na różne pytania.

[Próba kontekstu](../tools/qwen4/probe_smol_context.py) podaje z góry ustalony cykl 11 identyfikatorów. Obejmuje 200 kroków po jednym tokenie i osobne wczytania prefiksu 5, 64 lub 200 tokenów naraz, z dwoma następnymi krokami. Dla pięciu tokenów sprawdzamy trzy pojemności. Na ostatniej pozycji każdego z 215 wywołań GPU wybrało ten sam token co CPU. Największa różnica logitu wyniosła 0,000267 po zaokrągleniu w górę. Zmiana pojemności z 7 na 128 lub 256 zmieniała bity logitów o maksymalnie 0,0000415. Próbnik odrzucił za małą pojemność przed uruchomieniem sesji dla tego przypadku. **Porównanie bitowe wymaga zachowania tej samej pojemności KV.**

## Pomiar generacji

Prompt to surowy token `Hello` o ID 19556. Wybieramy największy logit, bez losowania i szablonu czatu. Używamy kolejności A, B, B, A. Wariant A czyta ONNX. Wariant B odtwarza w RAM dokładnie te same bajty przed utworzeniem sesji. Każde uruchomienie skryptu obejmuje osobny profil GPU i drugą sesję z rozgrzewką oraz dwoma pomiarami. Łącznie daje to 16 przebiegów, z których po cztery na wariant służą do obliczenia mediany. W profilu dla każdego kroku 211 mnożeń MatMul i 30 operacji GQA wykonano na GPU. CPU obsługiwał Gather i Cast maski.

W bloku 32 kroków z domyślnymi optymalizacjami ORT i archiwum poziomu 5 wszystkie skróty logitów na GPU były zgodne w 16 przebiegach. Wybrane tokeny zgadzały się z CPU. Prędkość obejmuje utworzenie wejść kroku, przypięcie buforów, wykonanie sieci, sprawdzenie skończoności i zakresu logitów oraz wybór tokenu. Pomija utworzenie sesji, początkowe wyzerowanie KV i haszowanie wyników. Odczyt lub odtworzenie pliku z kontrolą SHA mierzymy osobno.

| Mediany, 32 kroki | Oryginalny ONNX | Po odtworzeniu, poziom 5 |
|---|---:|---:|
| Przygotowanie bajtów modelu przed sesją | 0,43 s | 3,22 s |
| Pierwszy krok rozgrzanej sesji | 22,79 ms | 21,40 ms |
| Wszystkie kroki | 46,54 tok/s | 44,58 tok/s |
| Od drugiego kroku | 46,64 tok/s | 44,41 tok/s |
| Zakres czterech pomiarów wszystkich kroków | 41,61–49,88 tok/s | 43,54–48,78 tok/s |

W drugiej, niezależnej serii odtworzyliśmy **najmniejsze archiwum, poziom 1**. Ponownie 16 przebiegów dało identyczne bity logitów na GPU i zgodne z CPU tokeny. Również oryginał działał w tej serii szybciej niż poprzednio. Wpływ archiwum oceniamy wyłącznie w obrębie jednej serii.

| Mediany, 32 kroki | Oryginalny ONNX | Po odtworzeniu, poziom 1 |
|---|---:|---:|
| Przygotowanie bajtów modelu przed sesją | 0,31 s | 2,73 s |
| Pierwszy krok rozgrzanej sesji | 15,43 ms | 15,62 ms |
| Wszystkie kroki | 64,74 tok/s | 63,91 tok/s |
| Od drugiego kroku | 64,75 tok/s | 63,94 tok/s |
| Zakres czterech pomiarów wszystkich kroków | 63,09–65,26 tok/s | 63,41–64,40 tok/s |

To kontrola tej samej sieci. Zakresy pomiarów nakładają się. W obu seriach mediana po odtworzeniu jest niższa, a dłuższe przygotowanie modelu obciąża start. Próba nie dowodzi szybkości kodu wygenerowanego przez `aim convert` ani uruchomienia całego Qwen4.

W osobnym pomiarze porównawczym oryginalnego ONNX na CPU, po zakończeniu regresji, otrzymaliśmy 29,94 tok/s przy jednym wątku, 78,07 przy czterech i 89,57 przy domyślnym doborze liczby wątków. To mediany z czterech rozgrzanych przebiegów po 32 kroki z tym samym wejściem, `CPUExecutionProvider`, dynamicznym KV na hoście i `inter_op_num_threads=1`. Zmienialiśmy `intra_op_num_threads` między 1, 4 i 0. Tokeny się zgadzały. W tej krótkiej próbie małego modelu wielowątkowy CPU był szybszy niż Arc. Wyniku nie przenosimy na większe modele.

## Powtórzenie na Windows

W środowisku ONNX Runtime DirectML plik modelu i słownik trzeba umieścić zgodnie z układem z repozytorium modelu. Skrypty działają lokalnie. Poniższe polecenia zapisują nowe pliki w katalogu roboczym.

```powershell
$onnx = "SmolLM2-135M-Instruct/onnx/model.onnx"
python tools/qwen4/pack_inline_onnx.py $onnx --level 1 --archive smol-z1.aimon --output pack-z1.json
python tools/qwen4/pack_inline_onnx.py $onnx --level 5 --archive smol-z5.aimon --output pack-z5.json
python tools/qwen4/probe_gqa.py --steps 10 --output gqa-keys10.json
python tools/qwen4/probe_smol_context.py --model $onnx --output smol-context.json
$probe = "tools/qwen4/probe_smol_generation.py"
foreach ($id in @("a3","b3","b4","a4")) {
    $extra = @()
    if ($id.StartsWith("b")) { $extra = @("--archive","smol-z5.aimon") }
    python $probe --model $onnx --shared-kv --cpu-check --steps 32 --output "$id.json" @extra
}
python tools/qwen4/compare_smol.py a3.json b3.json b4.json a4.json --output abba32.json
```

Dla pomiaru poziomu 1 należy wskazać drugie archiwum i nowe nazwy raportów. Kontrolę przeliczenia całego tekstu uruchamia się przez `--full-prefix` w miejsce `--shared-kv`. Opcja `--fp32` wyłącza optymalizacje ORT i łączenie operacji DirectML. Nie gwarantuje precyzji wewnętrznej sterownika.

Kod 1 z próbników oznacza rozbieżność. W opisanych próbach GQA oraz zmiany pojemności występują rozbieżności, więc należy zachować i przeczytać raporty. Kod 2 oznacza błąd wykonania lub nieprawidłowe dane. [Porównanie ABBA](../tools/qwen4/compare_smol.py) wymaga zgodnych ustawień, profili, tokenów i skrótów logitów. Sprawdza też cztery różne identyfikatory uruchomienia i rosnący czas startu. Starsze raporty bez tych danych wymagają powtórzenia pomiaru. Nie włącza optymalizacji.
