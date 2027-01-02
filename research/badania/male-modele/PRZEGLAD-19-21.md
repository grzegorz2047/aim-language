# Przegląd zgłoszeń #19, #20 i #21

**Wszystkie trzy pomysły są warte zapisania, ale żaden prototyp nie jest jeszcze gotowy do uruchomienia.** Brakuje kontroli, definicji miar i nieużywanych tekstów. Przegląd z 2026-12-31 to samo czytanie i drobne rachunki, bez nowych pomiarów na modelach.

## Od czego zacząć po LFM3

1. **#21, tylko kontrakt obwodu, w wersji próby uszkodzeń.** SmolLM2-135M-Instruct, ciągi robocze, wagi ściśnięte do INT8, INT4, INT3 i w razie potrzeby INT2.
   - Na poziomie, na którym zostaje 20–80% zysku z kopiowania, trzy wersje z ochroną: 4 głowice z ich wspólnymi grupami K/V, cała uwaga w warstwach 16–18, cała uwaga w warstwach 16–24.
   - To około 10 przebiegów. Jeśli nic nie da się częściowo uszkodzić albo nawet warstwy 16–24 nie pomagają, temat się zamyka.
   - Pełny test z 20 dobranymi kontrolami dopiero wtedy, gdy 4 głowice wyraźnie pomagają.
2. **#19, sam Pointer, razem z tabelą z #20.** Jeden przebieg modelu po tekście pokazuje, ile w ogóle można zyskać. Tablica n-gramów później.
3. **#20 jako DiffLogic** dopiero wtedy, gdy zwykła tabela okaże się za słaba.
4. **Profil D1 z #21 osobno i na końcu.** To więcej niż dzień pracy, a część odpowiedzi jest już opublikowana.

## #19 · Reguły AIM obok modelu

- **Zysk na WikiText-2 może być samym dopasowaniem do stylu Wikipedii.** N-gramy, bramka i test pochodzą z tego samego zbioru. Potrzebne kontrole: sama temperatura, częstości tokenów, pamięć ostatnich słów, a na koniec inny rodzaj tekstu.
- **Bramka nie może uczyć się na tekście, z którego policzono n-gramy.** Tablica zna tam odpowiedź.
- **„20% masy decyzji” nie ma definicji.** Zgadzam się z Codexem (#2334): mieszanka prawdopodobieństw i bilans poprawionych oraz zepsutych odpowiedzi.
- **`indukcja2.aim` nie jest gotowym Pointerem.** Zwraca wzór uwagi, nie podpowiedź tokenu. Trzeba dopisać zamianę miejsc na tokeny, a jakość takiej podpowiedzi nie była mierzona.
- **Przykład z „Krzysztofem” nie działa.** Na tokenizerze SmolLM2 „Krzysztof” znajduje powtórzenie, a „Krzysztofem” ma zgodność 0.
- **Test WikiText-2 był już częściowo otwarty** w pierwszej rundzie puzzli. Potrzebny jest spis użytych artykułów i prawdopodobnie nowe źródło.

## #20 · Reguły uczone do bramek logicznych

- **Brakuje najprostszego porównania: zwykłej policzonej tabeli.** Podane cechy dają najwyżej około 2560 kombinacji (przy założeniu 8 przedziałów odległości). Żadna bramka na tych samych cechach nie zrobi więcej niż pełna tabela.
- **Nie wiadomo, co jest dobrą decyzją:** trafiony następny token, naśladowanie głowic czy mniejszy błąd. W rundzie 2 te cele się rozeszły.
- **98% zgodności po zatrzasku** może osiągnąć także bramka, która prawie niczego się nie nauczyła. Trzeba mierzyć zysk względem „nigdy nie ufaj”.
- **Skok z 42% do 88% to zasługa całej nowej reguły,** a nie samego progu 50 słów. Udziału progu nikt osobno nie zmierzył.

## #21 · Identyczne wyniki i kontrakty

- **Dwa środowiska na x86 nie dowodzą zgodności na każdej maszynie.** Potrzebny jest ARM i kontrola w FP32.
- **Brakuje specyfikacji:** reguły zaokrąglania, szerokości każdej operacji i dzielenia w softmax. Mnożenie 8 × 16 bitów przy 576 składnikach nie mieści się w int32.
- **„Strata 1–2%” nie ma miary.** Jeden blok nie ma własnego NLL.
- **Ochrona 4 głowic nie ma pary kontrolnej** z tą samą liczbą chronionych wag. Głowice dzielą też K/V z innymi.
- **Miara zgodności z regułą jest za słaba.** Głowica, która patrzy tylko na początek tekstu, dostaje 0,50, a zdrowe 0,58–0,73. Lepsza jest miara zysku z kopiowania.

## Fakty do poprawienia w zgłoszeniach

| Zgłoszenie | Jest | Powinno być |
|---|---|---|
| #19, #20, #21 | runda 2 jako sukces | opis przeszedł, ale cała próba formalnie nie: K3 o 0,02 p.p. |
| #19 | SymTorch 10,62 → 13,76 jako koszt wycinania | liczby z wersji 1, a prawie cała strata pochodzi z kompresji PCA |
| #19 | arXiv:2511.13653 o suficie wycinania | praca o uczeniu modeli z rzadkimi wagami, sufitu nie mierzy |
| #19 | L³ potwierdza pamięć n-gramów | potwierdza to tylko Engram; L³ szuka po jednym tokenie |
| #20 | DiffLogic: NeurIPS 2024–2025 | NeurIPS 2022 (arXiv:2210.08277) |
| #20 | RDDLGN: Petersen i in., NeurIPS | Bührer i in., preprint arXiv:2508.06097 |
| #21 | SmolLM2: 54,00 → 41,21 MiB | to sama tabela słownika, nie cały model |
| #21 | „spadek z 88% do 23%” | zmyślony przykład, trzeba go tak oznaczyć |
| #21 | potęgi dwójki w DetLLM i BitExact LLM | skale i tablice opisuje BitExact LLM (arXiv:2612.14014); wagi INT8: arXiv:2609.00363 |

## Jak powstał przegląd

Sześć niezależnych przebiegów: dwa sprawdzały fakty, trzy krytykowały po jednym zgłoszeniu, a ostatni próbował obalić krytykę. Zarzuty obalone w części są tu osłabione albo pominięte. Istnienie prac sprawdzono na stronach arXiv, a treść tylko w streszczeniach i wybranych fragmentach. Koszt „około 10 przebiegów” to oszacowanie.
