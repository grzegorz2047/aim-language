# Model, który mieści się dopiero po kompresji AIM

Zarys z 2026-12-30. Nie jest zgodą. Każdy etap wymaga osobnej decyzji użytkownika.

## Pytanie
Czy model, którego wagi w oryginalnym BF16 nie mieszczą się w pamięci karty, da się uruchomić po bezstratnej kompresji AIM, z tymi samymi wagami co do bitu?

Porównywać z **BF16**, nie z FP32. Zapis FP32 jest dwa razy większy bez dodatkowej informacji, więc zysk 2,6 raza wobec niego nie jest zasługą samej kompresji.

## Zmierzone
- Kafle 8 × 64, SmolLM2-135M: 12,216 bitu na wagę, 23,65% mniej niż BF16 (`docs/kafle-wykladnika-25.md`). Karta liczy wprost z tej postaci.
- Archiwum na dysku bywa mniejsze, ale przed użyciem jest rozpakowywane, więc nie pomaga zmieścić modelu.
- Pythia-70m, F16: podobne kafle dają około 4% (szybkie oszacowanie Claude). Metoda jest dla BF16.
- Qwen3.5-2B Q4_K_M: archiwum mniejsze o 6,41%.
- Limit karty według DXGI: 0,12 GiB własnej i 8,88 GiB wspólnej pamięci. RAM 15,6 GiB, wspólny z kartą.

## Kandydaci (rozmiary plików z API Hugging Face, kompresja założona jak w SmolLM2)
| Model | BF16 GiB | po 0,7635 | Wniosek |
|---|---|---|---|
| Qwen3-4B | 7,49 | 5,72 | raczej mieści się już bez kompresji |
| Qwen3.5-4B | 8,68 | 6,63 | na granicy, plik zawiera też moduł obrazu |
| OLMo-2 7B | 13,59 | 10,38 | za duży dla karty także po kompresji |

Okno dla karty przy 1 GiB zapasu: około 7,9–10,3 GiB w BF16, czyli mniej więcej 4,2–5,5 mld wag.

## Etapy
1. **Zysk na większym modelu.** Fragmenty wag z warstw początkowych, środkowych i końcowych, najwyżej 500 MB. Zmierzyć bity na wagę i udział kafli zapisanych bez kompresji. Próg: najwyżej 13 bitów. Powyżej przerwać.
2. **Mechanizm na SmolLM2.** Limit 230 MiB na wagi razem ze słownikiem. Wszystkie kafle bez kompresji i słownik: około 257 MiB, odmowa. Kafle i słownik: około 209 MiB, odpowiedź zgodna z ONNX.
3. **Prawdziwy model.** Policzyć same wagi tekstowe. Nowe jądra pod jego budowę, przygotowanie po jednej macierzy, kontrola bez wczytywania całego oryginału do pamięci karty. Oryginał próbować uruchomić tylko z limitem przydziału, żeby nie zapchać laptopa.

## Granice
Bez `main`, wypychania, wydania i pobierania bez zgody.
