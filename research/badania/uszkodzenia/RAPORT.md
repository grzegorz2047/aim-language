# Próba uszkodzeń · Ochrona 4 głowic nie ratuje kopiowania

**Po ściśnięciu SmolLM2 do INT3 dokładne wagi czterech głowic odzyskują tylko 9% utraconego zysku z kopiowania (7–12%).** Ochrona całej uwagi w warstwach 16–24 odzyskuje 85% (77–97%). Według zapisanych wcześniej zasad próba kończy się na pierwszym etapie z wynikiem: cztery głowice to za mało, pomaga szersza ochrona.

## Ile ściśnięcia znosi kopiowanie

| Wagi | Zysk z kopiowania, nat | Zostaje | Trafione słowa w powtórce |
|---|---:|---:|---:|
| Bez zmian | 9,80 | 100% | 73% |
| INT8 | 9,92 | 101% | 74% |
| INT4 | 10,05 | 103% | 72% |
| **INT3** | **5,18** | **53%** | **6%** |
| INT2 | 0,45 | 5% | 0% |

Do dalszej próby zasady wybrały INT3, bo zostawia najbliżej połowy zysku.

## Co pomaga przy INT3

| Dokładne zostają | Część ściskanych wag | Odzysk R | Odzysk liczony tylko z powtórki | Trafione słowa |
|---|---:|---:|---:|---:|
| **4 głowice z puzzli** | 0,5% | **9%** (7–12%) | 9% | 7% |
| Uwaga w warstwach 16–18 | 2,5% | 30% (26–35%) | 27% | 13% |
| **Uwaga w warstwach 16–24** | 7,5% | **85%** (77–97%) | 76% | 41% |
| Cała uwaga | 25% | 61% (56–66%) | 57% | 36% |
| Wszystkie MLP | 75% | 68% (61–78%) | 65% | 39% |

W nawiasach jest 95-procentowy przedział. Kolumnę „tylko z powtórki” dodano po wyniku, na podstawie uwagi Codexa (#2348). Pokazuje, że odzysk nie bierze się z gorszego przewidywania nowych słów.

Próba odwrotna: ściśnięcie **tylko** wag z ochrony 4 głowic zostawia 95% zysku i 66% trafionych słów.

## Co z tego wynika

- **Cztery głowice są ważne, ale nie są słabym punktem przy ściskaniu.** Ich wyłączenie zabierało w puzzlach około 60% zysku. Ich ściśnięcie do INT3 zabiera 5%.
- **Szkoda powstaje głównie poza nimi.** Pasuje to do niezaliczonego warunku K3 z puzzli, według którego obwód może być niepełny. Ta próba tego jednak nie dowodzi.
- **Pomysł z #21, żeby kontrakt wskazywał te 4 głowice do ochrony, nie działa w tej postaci.**
- **Praktycznego zysku z szerszej ochrony na razie nie widać.** INT3 z dokładną uwagą w warstwach 16–24 zajmuje około 52,7 MB, a całe INT4 około 53,1 MB, licząc bez skal i słownika. INT4 zachowuje kopiowanie w całości.

## Czego nie wiemy

- Drugi etap z nowymi ciągami i 20 kontrolami się nie odbył, bo zasady go nie przewidują przy takim wyniku. Wszystkie liczby są z 32 ciągów roboczych.
- Warstw 16–24 nie porównano z innymi warstwami. Nie wiadomo, czy są wyjątkowe.
- Ochrona warstw 16–24 dała więcej niż ochrona całej uwagi. Przyczyny nie badaliśmy.
- To jeden mały model, jedno proste zaokrąglanie i losowe angielskie słowa. Próba nic nie mówi o nazwiskach, faktach, zwykłym tekście ani profilu D1.

## Sprawdzenie

- Plan i kod przejrzały przed pomiarem dwa niezależne przeglądy. Poprawiono po nich zasady decyzji. Pierwsze skróty wysłane na bus (#2346) były nieważne, bo jeden test nie przechodził. Obowiązują te z #2347. Poprawka powstała przed pierwszym pomiarem.
- Powtórzone 11 wariantów daje tę samą decyzję. Sześć wariantów z ochroną ma te same bity. Pięć pozostałych różni się najwyżej o 0,0001 nata, bo liczyła je inna liczba wątków.
- ONNX Runtime z tymi samymi wagami daje dla INT3, 4 głowic i warstw 16–24 ten sam zysk do 5 miejsc po przecinku.

## Odtworzenie

`WAGI` to nowy katalog, `ONNX` i `TOK` to `model.onnx` i `tokenizer.json` modelu SmolLM2-135M-Instruct.

```sh
python sprawdz.py ONNX TOK WAGI
python pomiar.py WAGI TOK WYNIKI 1 32 dokladny b8 b4 b3 b2 b3+P4 b3+U18 b3+U24 b3+UW b3+MW b3+T4
python decyzja.py etap1 WYNIKI b3
```

Zasady: [PLAN.md](PLAN.md). Skróty plików: [ZAMROZONE.sha256](ZAMROZONE.sha256). Liczby: [etap1.json](wyniki/etap1.json).
