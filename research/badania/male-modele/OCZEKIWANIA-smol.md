# Oczekiwania dla drugiego grafu sprawdzającego (SmolLM2-135M-Instruct, onnx/model.onnx)

Spisane 2026-12-31 ok. 07:16, zanim jakakolwiek wersja narzędzia bloków została uruchomiona na tym grafie.
Narzędzie zamrożone (wersja 2): `blocks.py` sha256 05bff7acf64a761fb06c1616f3630d4ce89d5303baae1d2196e48bcd51d7e0fe.
Wersja 2 była strojona na LFM2.5, LFM3, grafach sztucznych i Qwen4 text.onnx (tam po strojeniu 6/10).

Plik leży od 29.12 w E:/AIM/models (pobrany wcześniej). Do pomiaru robię kopię bez wag (dane wag
zastąpione odnośnikiem do brakującego pliku), bo graf ma 540 MB wag w środku.

Z nazw: 460 węzłów, 30 warstw po 15 węzłów (input_layernorm 1, attn 7, post_attention_layernorm 1,
mlp 6), końcowa norma w `/model/layers.30/final_norm_layernorm`. Ten sam styl eksportu co LFM
(GroupQueryAttention, SimplifiedLayerNormalization), więc to słabszy sprawdzian niż Qwen4.

Prawda: grupy `/model/layers.N/<moduł>/`; warstwa = wszystkie węzły N; grupa złożona tylko
z modułów `final_*` nie jest warstwą (ta sama zasada co „40 warstw + końcowa grupa” przy Qwen4;
poprawka oceny wpisana przed uruchomieniem).

Przewiduję: wszystkie rodzaje znalezione (attn, mlp, obie normy, warstwa). Próg >= 80%.
