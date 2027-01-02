# Raport rundy 3: raport bloków na nowych grafach

**Wynik: nie przechodzi.** Na 7 grafach, których narzędzie nie widziało przy strojeniu, raport
bloków znalazł 24 z 30 rodzajów części (80%). Spełnił trzy z czterech warunków. Nie spełnił
warunku „każdy graf co najmniej 60%”, bo na BLOOM znalazł 2 z 5 rodzajów. Zgodnie z planem
kończy to prace nad metodą w obecnym kształcie.

Uruchomienie było jedno, według protokołu zamrożonego przed pobraniem grafów
(`PROTOKOL-runda3.md`, skróty na busie #2316). Drugi agent odtworzył je od zera: wszystkie pliki
wyników, decyzja i bramka są identyczne co do bajtu.

## Warunki
| warunek | wynik | spełniony |
|---|---|---|
| łącznie ≥ 80% rodzajów | 24/30 = 0,80, Wilson 95% [0,63; 0,91] | tak, dokładnie na granicy |
| każdy graf ≥ 60% | najsłabszy: bloom 2/5 = 0,40 | **nie** |
| precyzja raportu ≥ 0,15 | najniższa: olmo 5/22 = 0,227 | tak |
| precyzja ≥ k × precyzja okien (k ≈ 1,364) | na każdym grafie | tak |

## Grafy
| graf | etykieta | producent | znalezione | precyzja narzędzia | precyzja okien | brakuje |
|---|---|---|---|---|---|---|
| Falcon-H1-Tiny-90M | nowa | huggingface | 4/4 | 0,255 | 0,040 | nic |
| ettin-decoder-150m | nowa | onnxruntime-genai | 5/5 | 0,297 | 0,019 | nic |
| Olmo-3-7B | nowa | huggingface | 3/4 | 0,227 | 0,019 | `residual_add` |
| Phi-3-small (rozbity) | nowa | onnxruntime-genai | 3/5 | 0,290 | 0,048 | `attn` (obie grupy) |
| bloom-560m | nowa | pytorch 2.0.1 | 2/5 | 0,440 | 0,0035 | obie normy, `mlp` |
| nanochat-d32 | nowa | huggingface | 2/2 | 0,473 | 0,084 | nic |
| SmolLM3-3B (rozbity) | bliźniak | onnxruntime-genai | 5/5 | 0,234 | 0,016 | nic |

- Według etykiet: nowe 19/25 (76%), bliźniak 5/5.
- Według producenta: huggingface 9/10, onnxruntime-genai 13/15, pytorch 2/5.
- Falcon i Phi-3-small przeszły przez opcję B: `--multi` odrzuca ich grafy (węzeł `If`), a raport
  bloków liczy się na samym grafie ONNX.
- Każdy graf liczył się 1,4–4,5 s.

## Dlaczego zabrakło
**Poprawka z 2026-12-31, po #2319:** pierwsza wersja tego raportu źle tłumaczyła BLOOM (dodawania
resztkowe wewnątrz modułów). Werdykt i liczby się nie zmieniają.

- **BLOOM.** Główna znana przyczyna to węzły `Constant`. BLOOM ma ich 785, a 11 grafów strojących
  łącznie 31.
  - Narzędzie tnie wnętrze odcinka tam, gdzie przechodzi przez nie każda droga. Węzeł `Constant` nie
    ma poprzedników, więc kod traktuje go jak osobny początek drogi. Cięcia przed miejscem użycia
    stałej znikają i norma skleja się z modułem za nią.
  - Syntetyk (8 warstw): ze stałymi jako inicjalizatorami obie normy mają J = 1,0. Ze stałymi jako
    węzłami druga norma ma J = 0,58, a MLP 0,54.
  - Diagnoza na BLOOM po wyniku, to samo narzędzie, stałe zamienione w pamięci na inicjalizatory:
    `post_attention_layernorm` 0,39 → 0,89, `mlp` 0,63 → 0,86, `input_layernorm` 0,23 → 0,44.
    Pierwsza norma nadal nie wychodzi, a przyczyny jeszcze nie znam.
  - To nie jest wynik rundy 3. Precyzji tych bloków nie liczyłem.
- **Phi-3-small.** Uwaga ma tylko 5 węzłów. Odcinek narzędzia dokłada do niej po połowie dwóch
  rozbitych norm Skip, czyli 7 węzłów. Daje to J = 5/7 = 0,71 < 0,8. MLP (17 węzłów) z tym samym
  naddatkiem przechodzi.
- **Olmo.** `residual_add` to dwa dodawania z różnych miejsc warstwy, nazwane jednym modułem.
  Każde zamyka inny odcinek, więc żadne zgłoszenie nie obejmuje ich razem. To bardziej cecha nazw
  niż budowy, ale reguły oceny były zamrożone i liczą ten rodzaj.

## Co z tego wynika
- Metoda dobrze znajduje warstwy i duże części we wszystkich trzech eksporterach. Okna nie mają
  tej przewagi: ich precyzja to 0,0035–0,084.
- Słabo radzi sobie z małymi częściami. W eksporcie prosto z PyTorch duża część winy leży w obsłudze
  węzłów `Constant`, czyli w błędzie narzędzia, a nie w samej zasadzie cięcia.
- Zapas na progu był mały: łącznie dokładnie 0,80, a T z kalibracji tylko 0,0275 nad progiem.
- Nic nie poprawiam po wyniku. Każda poprawka wymaga nowej rundy na nowych grafach, bo te 7 jest już
  widzianych.

## Przebieg i słabe miejsca
- **Plan miał 5 wersji przed zamrożeniem.** Przeglądali go Codex (#2306, #2310, #2312),
  Antigravity (#2308, #2315) oraz recenzenci i weryfikatorzy.
- **Jedna reguła została wycofana w wersji 5.** Liczyła sumę kolejnych warstw jako trafienie, ale
  nagradzała okna: przy niej B = 0,69 > T = 0,57.
- **Narzędzie zmieniło się dwa razy.** Zmiany dotyczyły kształtu jako „nie danych”, opcji B
  i wyboru głównego wejścia. Na 16 plikach strojących zmieniły tylko gemma, lfm2 i granite.
- **Grafy wybrałem sam, nie było losowania.** Wszystkie są publiczne i przypięte rewizją oraz
  SHA-256. Pobrałem same grafy, bez wag (około 3,6 MB).
- **Granice egzemplarzy w prawdzie pochodzą z nazw.** Olmo pokazuje, że nazwy nie zawsze opisują
  budowę.

## Pliki
- Wyniki: `scratchpad/r3-wynik/` (raporty, `decyzja.json`, `czasy.tsv`).
- Bramka: `scratchpad/r3-bramka/przed_r3.json`.
- Odtworzenie: `scratchpad/r3-odtworzenie/` (wynik, analizy bloom, phi3s i olmo, własne skrypty
  bez importu oceny).
- Diagnoza przyczyny: `scratchpad/r3-przyczyna/` (`proba.py`, `bloom.py`).
- Zamrożone pliki i skróty: `PROTOKOL-runda3.md`.
