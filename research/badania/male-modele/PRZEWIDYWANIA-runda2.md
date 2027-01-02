# Runda 2: przewidywania przed uruchomieniem narzędzia

2026-12-31, ok. 08:55. Grafy są pobrane za zgodą użytkownika („Tak, pobierz 4”). Narzędzia bloków na
nich nie uruchamiałem. Odczytałem tylko metadane, histogram operatorów i prawdę z nazw, czyli funkcję
`references()` zamrożonej oceny (`etap1a/przed_r2.py`). Pełny zapis jest w
`etap1a/prawda-runda2.json`, SHA-256 `4f48443796e3a5788e11d4155f58b2e411cb0a62382c4fd489535b90129eb75d`.
Obowiązuje `PROTOKOL-runda2.md` o SHA-256 `11733554…b1c22a`.

## Grafy
| graf | SHA-256 | bajty | producent | opset | węzły | nazwy | rozbijane Skip |
|---|---|---|---|---|---|---|---|
| gemma | `56adf096be205ed53d9a1c59180ab2bdd47649a385705c7ab6a64f12d93e06b4` | 184936 | huggingface | ai.onnx 21, com.microsoft 1 | 421 | 0,943 | 0 |
| granite | `df4529081daa60f7f68c8daa2bd27d008dbf6ff81f9928d40dc2370a8e044145` | 1767393 | huggingface | ai.onnx 21, com.microsoft 1 | 845 | 0,967 | 64 |
| llama | `3002ec321434a9ac3e6e9b5e05b1e9e6eb751a2b560ecb898538f9cf7c1ae203` | 107708 | huggingface | ai.onnx 21, com.microsoft 1 | 220 | 0,950 | 32 |
| lfm2 | `cfcfc8049ebc7dc76007a9c9a12c8464fb62d2259f11c46bd93345f21be9cc78` | 141116 | huggingface | ai.onnx 21, com.microsoft 1 | 378 | 0,918 | 1 |

- Wszystkie cztery są do oceny, bo nazwy warstw ma co najmniej 90% węzłów.
- Producent „huggingface” jest spoza `liquidonnx` i `onnxruntime-genai`. W rozumieniu protokołu to
  więc inny eksporter niż przy grafach strojących.
- Pomiar rozbity (dodatkowy) dotyczy granite i llama. lfm2 ma tylko 1 rozbijany węzeł, a gemma żadnego.

## Rodzaje z prawdy (≥ 2 węzły w egzemplarzu) i przewidywanie miary ścisłej
Przewiduję na podstawie nazw i doświadczenia z grafami strojącymi, bez uruchamiania narzędzia.

**gemma** (4 rodzaje, nowa architektura, 18 warstw):
- `mlp` (5 węzłów ×18): ✓.
- `norma głowicy` (3 ×36): ✓.
- `attn` (11 ×18): ✗. Gemma-3 łączy uwagę z oknem i pełną uwagę pod jedną nazwą. Narzędzie poda dwa
  rodzaje, tak jak w lfm3.
- warstwa (22 ×18): ✗, z tego samego powodu.
- Przewidywanie: 2/4 = 50%, poniżej progu 60% dla jednego grafu.

**granite** (6 rodzajów, nowa architektura: 28 warstw mamba i 4 warstwy uwagi, połączone Skip…Norm):
- `attn` (5 ×4): ✓.
- `mamba` (17 ×28): ✓, ale z niepewnością. W warstwie są węzły If z podgrafami, a ich podgrafy
  wchodzą do podpisu tylko jako skrót bez nazw.
- `mlp` (6 ×32): ✓.
- `residual_mul` (2 ×32): ✗. To dwa mnożenia w różnych miejscach warstwy, nie jeden spójny blok.
- warstwa mamba (27 ×28): ✗. Warstwa 0 ma zwykłą normę zamiast Skip…Norm, tak jak SmolLM2.
- warstwa uwagi (15 ×4): ✓, o ile żadna warstwa uwagi nie jest warstwą 0.
- Przewidywanie: 4/6. Rozbity: 5/6, bo warstwa mamba przechodzi.

**llama** (3 rodzaje, bliźniak SmolLM2, połączone Skip…Norm):
- `attn` (5 ×16): ✓.
- `mlp` (6 ×16): ✓.
- warstwa (13 ×16): ✗, z tego samego powodu co w SmolLM2 (warstwa 0).
- Przewidywanie: 2/3. Rozbity: 3/3.

**lfm2** (6 rodzajów, bliźniak LFM2.5, inny eksporter):
- `attn` (11 ×6): ✓.
- `conv` (12 ×10): ✓.
- `mlp` (6 ×16): ✓.
- `norma głowicy` (3 ×12): ✓, ale z niepewnością.
- warstwa uwagi (21 ×6): ✓.
- warstwa konwolucji (22 ×10): ✓.
- Przewidywanie: 6/6, a jeśli coś zawiedzie, to raczej norma głowicy albo pierwsza warstwa.

## Przewidywanie zbiorcze
- Łącznie: 14/19 = 74%. To poniżej 80%, a gemma jest poniżej 60%.
- Precyzję raportu ≥ 0,15 przewiduję we wszystkich czterech grafach. Najmniej pewny jest granite.
- **Przewidywana decyzja: nie przechodzi**, głównie przez regułę nazw przy dwóch rodzajach uwagi
  w Gemma-3 i przez połączone Skip…Norm w warstwie 0.
