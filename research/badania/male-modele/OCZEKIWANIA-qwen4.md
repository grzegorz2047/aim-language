# Oczekiwania dla grafu sprawdzającego (Qwen4-35B-A3B, text.onnx od AMD)

Spisane 2026-12-31 ok. 07:15, zanim narzędzie bloków zostało uruchomione na tym grafie.
Narzędzie zamrożone: `aim_lang/net/blocks.py` sha256 ac0a5fa6be648fa2a6d82237d13a4a1371b6c28667a870eb10f607ab93907125.
Ten plik grafu leży od 29.12 w E:/AIM/models (pobrany wcześniej przez Codexa), czytany tylko do odczytu.

Uwaga uczciwości: narzędzie poprawiałem trzy razy po zobaczeniu wyników na LFM2.5, LFM3 i grafach
sztucznych (małe stałe zmiennoprzecinkowe jako wagi; granica warstwy od pierwszego powtarzanego
odcinka; szukanie znanych bloków w kilku odcinkach pnia). Tamte wyniki są więc wynikami strojenia.
Ten graf jest pierwszym sprawdzianem bez strojenia.

## Co wiem z samych nazw węzłów (bez uruchamiania narzędzia)
- 2062 węzły, 40 warstw `/model/layers.N/` + jedna końcowa grupa `final_hyper_connection`.
- 30 warstw z liniową uwagą (`linear_attn`, GatedDeltaNet), 10 warstw z rzadką uwagą (`attn`,
  DynamicSparseAttention). Jedna warstwa liniowa ma dodatkowo moduł `ple` (65 węzłów zamiast 47).
- W każdej warstwie: dwa połączenia „hyper connection” (przed uwagą i przed MLP; kilka strumieni
  zamiast jednej ścieżki resztkowej), wspólny ekspert (`mlp`), MoE (`moe`: router, QMoE, GatedAdd),
  bramka wspólnego eksperta.
- Własne operatory com.microsoft-podobne: HyperConnectionPreMix/PostMix, BranchwiseRMSNorm,
  ScaledSiLU, QMoE, GatedDeltaNet, CausalConvWithState, MatMulNBits (wagi int4).

## Rodzaje do znalezienia (zasada oceny jak w OCZEKIWANIA-etap0.md: Jaccard >= 0,8 dla każdego
egzemplarza, liczba wystąpień >= liczba egzemplarzy)
Prawda = grupy węzłów o tej samej ścieżce `/model/layers.N/<moduł>/`, rodzaj = nazwa modułu;
`attn/q_norm` i `attn/k_norm` razem jako norma głowicy; warstwy podzielone na liniowe i rzadkie
(warstwa z `ple` wyłączona, bo jest jedna).

Przewiduję przed uruchomieniem:
- znajdzie: `mlp` (40), `moe` (40), `shared_expert_gate` (40), `linear_attn` (30), norma głowicy (20).
- niepewne: `attn` rzadkiej uwagi (10; wewnątrz indeksator i bramka), dwa rodzaje hyper connection (40+40;
  mogą wyjść jako jeden rodzaj, co ocena przyjmuje przez wspólny szablon).
- prawdopodobnie NIE znajdzie warstw: przy kilku strumieniach resztkowych może nie być pojedynczego
  węzła, przez który przechodzi każda droga, więc pień nie podzieli się na warstwy. To byłoby
  ważne ograniczenie metody, nie błąd oceny.

Próg: >= 80% rodzajów. Wynik zapiszę bez względu na to, czy próg przejdzie.
