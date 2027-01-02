# Próba na 13 prawdziwych modelach (28.12.2026)

Modele z Hugging Face, pobrane za zgodą właściciela. Repozytoria Qwen i MobileNet nie podają licencji. Modele nie są częścią projektu.

## Zapis i odbudowa
Każdy model zapisano jako opis i wagi, a potem odbudowano. Wszystkie 13 plików wróciło identycznych co do bajtu. Powtórzono to na końcowej wersji `graf.py` (sha256 8f000c9b…e0d1).

| Model | Do czego | Operacji | Liczb (mln) | Powtarzany blok | Objęte powtórzeniami | Widok, linii |
|---|---|---|---|---|---|---|
| Qwen2.5 0.5B bazowy i dostrojony, int8 | tekst | 3264 | 498,2 | 133 operacje × 23 | 94% | 440 |
| Qwen2.5 1.5B dostrojony, int8 | tekst | 3796 | 1552,1 | 133 operacje × 27 | 95% | 456 |
| SmolLM2 135M, int8 | tekst | 1212 | 135,0 | 40 operacji × 29 | 96% | 215 |
| SmolLM2 135M, q4f16 | tekst | 461 | wagi upakowane | 15 operacji × 29 | 94% | 170 |
| SmolLM2 360M, int8 | tekst | 1292 | 362,3 | 40 operacji × 31 | 97% | 223 |
| MiniLM | porównywanie zdań | 491 | 22,6 | 78 operacji × 5 | 79% | 110 |
| MiniLM, int8 | porównywanie zdań | 626 | 22,6 | 100 operacji × 5 | 80% | 135 |
| Whisper, koder | mowa | 379 | 8,2 | 89 operacji × 4 | 94% | 123 |
| Whisper, dekoder int8 | mowa | 1633 | 29,6 | 180 × 4 i 206 × 3 | 82% | 530 |
| YOLOS | obiekty na zdjęciu | 1001 | 6,5 | 77 operacji × 12 | 96% | 155 |
| Silero | wykrywanie mowy | 160 | 0,5 | 6 operacji × 2 | 15% | 210 |
| MobileNet | rozpoznawanie zdjęć | 89 | 3,8 | 6 operacji × 4 | 62% | 50 |

Widok liczony bez listy wag. Pierwsza albo ostatnia warstwa często różni się drobiazgiem, dlatego blok powtarza się o raz mniej, niż model ma warstw.

## Prawidłowości
1. **Ten sam typ, inny rozmiar.** Qwen 0.5B i 1.5B mają identyczny blok 133 operacji, a SmolLM2 135M i 360M identyczny blok 40 operacji. Większy model ma więcej warstw (24 → 28, 30 → 32) i większe macierze (896 → 1536, 576 → 960).
2. **Siedem macierzy na warstwę** w obu rodzinach modeli językowych: cztery kwadratowe lub wąskie do uwagi (zapytanie, klucz, wartość, wynik) i trzy do przetwarzania. Razem 72–87% liczb, reszta to głównie słownik.
3. **Sześć macierzy na warstwę** w MiniLM, koderze Whisper i YOLOS, choć pierwszy czyta tekst, drugi dźwięk, a trzeci zdjęcia. MiniLM i YOLOS mają 95% wspólnych czwórek kolejnych operacji.
4. **Sposób zapisu zmienia wygląd grafu bardziej niż wielkość modelu.** SmolLM2 135M w int8 i q4f16 ma te same 210 macierzy, ale 1212 i 461 operacji i praktycznie żadnej wspólnej czwórki (0%).
5. **Nie wszystko jest z powtórzeń.** Silero prawie ich nie ma, więc skrót warstw nic tam nie daje.

## Porównania
| Para | Werdykt | Co widać |
|---|---|---|
| Qwen 0.5B bazowy i dostrojony | TYLKO WARTOŚCI WAG | graf identyczny, 447 zmienionych tensorów. Zmieniło się 35% liczb w macierzach i 63% w słowniku |
| Qwen 0.5B i 1.5B | INNY GRAF | 4 dodane warstwy, inne kształty |
| SmolLM2 135M i 360M | INNY GRAF | 2 dodane warstwy, inne kształty |
| SmolLM2 int8 i q4f16 | INNY GRAF | inne operacje mnożenia, ten sam układ macierzy |
| MiniLM zwykły i int8 | INNY GRAF | dodane operacje kwantyzacji |

Najdłuższe porównanie trwało 8,7 s i zajęło 104 MB własnej pamięci (dwa pliki po 0,5 GB).

## Czego to nie dowodzi
- Zgodność plików dotyczy zapisu. Działanie Qwen 0.5B po odbudowie sprawdzono na jednym zdaniu, pozostałych modeli nie uruchamiano.
- Bloki wyszukano po samych operacjach i połączeniach. „Uwaga” i „przetwarzanie” to nazwy nadane przez człowieka na podstawie nazw wag.
- Nie sprawdzono modelu powyżej 2 GB ani wag w kilku plikach na prawdziwym przykładzie.
