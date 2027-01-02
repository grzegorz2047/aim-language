# Etap 0: oczekiwane bloki, spisane przed otwarciem grafów (2026-12-31 ~07:00)

Źródła: `config.json` i kod modeli (`modeling_lfm2.py` z transformers main, `modeling_lfm3.py` z repozytorium LFM3-1.7B).
Do chwili zapisania tego pliku sprawdziłem tylko rozmiar i SHA-256 obu plików grafów, bez ich otwierania.

## Jak liczę trafienie

- **Egzemplarz** to jedno wystąpienie bloku w modelu, na przykład norma przed MLP w warstwie 3.
- **Prawda odniesienia.** Jeśli nazwy węzłów niosą ścieżkę modułu (na przykład `/model/layers.3/...`), węzeł należy do modułu z nazwy. Jeśli nie, przypisuję węzły ręcznie i opisuję to w wyniku.
- **Rodzaj bloku jest znaleziony**, gdy raport ma jeden powtarzany wzór, który spełnia oba warunki:
  - występuje co najmniej tyle razy, ile jest egzemplarzy (albo dokładnie w tych egzemplarzach, gdy rodzaj dzieli się na kilka wzorów),
  - każde jego wystąpienie pokrywa ≥ 80% węzłów egzemplarza i ma ≤ 20% węzłów spoza niego (Jaccard ≥ 0,8 liczony po węzłach obliczeniowych, bez stałych).
- **Rodzaj podzielony na dwa wzory** (na przykład norma z innym epsilon) liczy się jako znaleziony, jeśli raport mówi, że oba wzory to ten sam rodzaj z innym argumentem.
- **Próg z propozycji:** co najmniej 80% rodzajów znalezionych, liczone osobno dla prawdziwych grafów (LFM2.5, LFM3) i dla sztucznych (K2, Nanbeige).

## LFM2.5-230M (14 warstw, filtr przy 0,1,3,5,7,9,11,13 = 8; pełna uwaga przy 2,4,...,12 = 6)

| Rodzaj bloku | Egzemplarze |
|---|---:|
| RMSNorm 1024 (operator_norm, ffn_norm, końcowa embedding_norm) | 14+14+1 = 29 |
| RMSNorm głowicy 64 (q_layernorm, k_layernorm) | 6×2 = 12 |
| RoPE na Q i K | 6 (albo 12, gdy Q i K osobno) |
| Rdzeń uwagi (GQA 16/8, softmax) | 6 |
| Blok filtra: in_proj → B·x → filtr 3 ze stanem → C·(.) → out_proj | 8 |
| MLP SwiGLU 1024→2560→1024 | 14 |
| Cała warstwa z filtrem | 8 |
| Cała warstwa z uwagą | 6 |

To 8 rodzajów bloków. Bez normy wokół bloku (sandwich), bez bramki głowicy, bez okna.

## LFM3-1.7B (24 warstwy: filtr 13, pełna uwaga 6 przy 2,6,10,14,18,22; okno 256 przy 4,8,12,16,20 = 5)

| Rodzaj bloku | Egzemplarze |
|---|---:|
| RMSNorm 2048 (4 na warstwę: operator, post_operator, ffn, post_ffn; plus końcowa) | 96+1 = 97 |
| RMSNorm głowicy 128 (Q i K) | 11×2 = 22 |
| RoPE: pełna uwaga częściowe (theta 1e6), okno pełne (theta 1e4) | 6 + 5 |
| Bramka głowicy sigmoid(gate_proj(x)) × wynik głowicy | 11 |
| Rdzeń uwagi pełnej (GQA 16/4) | 6 |
| Rdzeń uwagi w oknie 256 | 5 |
| Blok filtra 7 ze stanem | 13 |
| MLP SwiGLU 2048→7680→2048 | 24 |
| Warstwa z filtrem / z pełną uwagą / z oknem | 13 / 6 / 5 |

To 11 rodzajów bloków (RoPE liczone jako jeden rodzaj z dwoma argumentami; trzy rodzaje warstw osobno).

## Sztuczne grafy (budowane przeze mnie, więc liczone osobno)

- **K2 (pomniejszony, 36 warstw):** RMSNorm na 2 grupach (73), RoPE (36), rdzeń uwagi GQA (36), MLP SwiGLU (36), cała warstwa (36). Razem 5 rodzajów.
  Druga wersja jak 0.9B, ze zwykłą RMSNorm (1 grupa). Te normy **nie** mogą dostać wspólnego wzoru z wersją 2-grupową.
- **Nanbeige (pomniejszony, 22 warstwy × 2 przejścia, wspólne wagi):** RMSNorm (89 = 22×2×2 + 1, końcowa norma użyta 2 razy), RoPE, rdzeń uwagi, MLP, cała warstwa (44 wywołania). Razem 5 rodzajów.
  Do tego raport wspólnych wag ma pokazać:
  - 22 zestawy wag warstw użyte po 2 razy,
  - końcową normę użytą 2 razy,
  - osadzenia i głowicę wyjścia (bez wspólnej macierzy) użyte po 1 razie.

## Pytania pomiarowe etapu 0

1. Ile węzłów, ile na warstwę, jakie operatory i domeny.
2. Czy węzły mają nazwy ze ścieżką modułu.
3. Czy są notatki przy węzłach (`metadata_props`, `doc_string`).
4. Jak zapisano filtr: `Conv`, `CausalConvWithState` czy inaczej.
5. Jak zapisano okno 256 i bramkę głowicy.
6. Czy `aim convert --multi` przyjmuje graf bez plików wag.
7. Co mówią `aimonnx_patterns`, `aimonnx_roles` i `aimonnx_sharing`.
8. Ile wzorów jest przemieszanych.
