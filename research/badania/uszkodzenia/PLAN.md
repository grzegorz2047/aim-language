# Próba uszkodzeń · Czy ochrona 4 głowic ratuje kopiowanie?

Zapisane 2026-12-31, **przed pierwszym pomiarem ściśniętego modelu**. Po zamrożeniu progów, tekstów i kodu nie zmieniamy.

Wcześniej sprawdzono tylko narzędzie na modelu bez zmian. Wagi z pliku ONNX są dokładnymi liczbami BF16. Zysk z kopiowania na ciągach roboczych wynosi 9,7974 nata, tak jak w pierwszej rundzie puzzli. ONNX Runtime daje te same najlepsze tokeny, z różnicą wyników najwyżej 0,0009.

## Pytanie

Puzzle znalazły w SmolLM2-135M-Instruct cztery głowice, które odpowiadają za kopiowanie z tekstu: 16/0, 17/3, 18/6 i 18/7. Czy po mocnym ściśnięciu całego modelu wystarczy zostawić dokładne wagi tych czterech głowic, żeby kopiowanie wróciło?

## Co mierzymy

- **Teksty:** ciągi `<|endoftext|>`, 32 losowe słowa i te same 32 słowa jeszcze raz.
- **Zysk z kopiowania G:** średni błąd słów 2–32 w pierwszej połowie minus ten sam błąd w drugiej.
- **Zostaje:** G ściśniętego modelu / G modelu bez zmian.
- **Odzysk R:** (G z ochroną − G ściśniętego) / (G bez zmian − G ściśniętego). 0 oznacza brak pomocy, 1 pełny powrót.
  Jeżeli ochrona pogarsza pierwszą połowę, jej błąd liczy się najwyżej do większej z dwóch wartości: modelu bez zmian i modelu ściśniętego. Bez tego gorsze przewidywanie nowych słów udawałoby kopiowanie.
- G to różnica błędów, a nie odsetek skopiowanych słów. Dlatego obok decyzji podajemy też oba błędy i odsetek trafień.
- **Przedział:** 10 000 losowań całych ciągów, ziarno 5, 95%.
- Pomocniczo, bez wpływu na decyzję: błąd obu połówek osobno i odsetek trafionych słów w powtórce.

## Ściskanie

- Zwykłe zaokrąglenie symetryczne, bez dostrajania. Osobna skala na każde 32 kolejne wagi wiersza („b”).
- Ściskamy macierze Q, K, V, O i MLP we wszystkich 30 warstwach. Słownik i normy zostają dokładne. Obliczenia są w FP32.
- Poziomy: INT8, INT4, INT3, INT2. INT2 ma tylko wartości −1, 0 i 1 razy skala.
- Jeżeli żaden poziom „b” nie zostawia od 20% do 80% zysku, ta sama drabinka idzie z jedną skalą na cały wiersz („w”).

## Co chronimy

| Wariant | Dokładne zostają | Wag |
|---|---|---:|
| P4 | wiersze Q i kolumny O czterech głowic oraz ich grupy K/V | 516 096 (0,49% ściskanych) |
| U18 | cała uwaga w warstwach 16–18 | 2 654 208 |
| U24 | cała uwaga w warstwach 16–24 | 7 962 624 |
| UW | cała uwaga | 26 542 080 |
| MW | wszystkie MLP | 79 626 240 |

Grupa K/V jest wspólna dla trzech głowic, więc P4 chroni też część wejść pięciu sąsiednich głowic. Osobno mierzymy T4: ściśnięte są tylko wagi z P4, a cała reszta zostaje dokładna. U18, UW, MW i T4 to opis, decyzja z nich nie korzysta.

## Etap 1, ciągi robocze (ziarno 1, 32 ciągi)

1. Model bez zmian i drabinka „b”, w razie potrzeby także „w”.
2. Wybór poziomu: zostaje od 20% do 80% zysku, najbliżej 50%. Najpierw „b”, potem „w”.
3. Na tym poziomie P4, U18, U24, UW, MW i T4.

| Wynik etapu 1 | Co dalej |
|---|---|
| Żaden poziom nie pasuje | Koniec: tym sposobem nie da się tego sprawdzić. |
| Dolny koniec przedziału R(P4) powyżej 0,10 | Etap 2. |
| Górny koniec R(P4) poniżej 0,20 i dolny koniec R(U24) co najmniej 0,20 | Koniec: cztery głowice to za mało, pomaga szersza ochrona warstw 16–24. |
| Górne końce R(P4) i R(U24) poniżej 0,20 | Koniec: ochrona uwagi w warstwach 16–24 nie pomaga przy tym ściśnięciu. |
| Reszta | Koniec: nierozstrzygnięte. |

Zakończenie na etapie 1 to wynik tylko na ciągach roboczych. Na tych samych ciągach wybrano kiedyś cztery głowice.

## Etap 2, nowe ciągi (ziarno 21, 64 ciągi)

Ten sam poziom. P4 i 20 zestawów kontrolnych. Kontrola to 4 inne głowice z tych samych warstw (jedna z 16, jedna z 17, dwie z jednej grupy z 18), z innymi grupami K/V. Chroni dokładnie tyle samo wag. Takich zestawów jest 216, 20 wybiera ziarno 22.

| Dolny koniec R(P4) | Górny koniec R(P4) | R(P4) większe niż w każdej z 20 kontroli | Wynik |
|---|---|---|---|
| co najmniej 0,50 | dowolny | tak | **ochrona 4 głowic ratuje kopiowanie** |
| od 0,20 do 0,50 | dowolny | tak | **pomaga częściowo** |
| co najmniej 0,20 | dowolny | nie | pomaga, ale swoistości nie wykazano |
| poniżej 0,20 | co najmniej 0,20 | dowolnie | nierozstrzygnięte |
| od 0 do 0,20 | poniżej 0,20 | tak | efekt swoisty, ale za mały |
| w pozostałych przypadkach | poniżej 0,20 | | nie działa |

Obok wyniku zawsze podajemy R z przedziałem, najlepszą i środkową kontrolę oraz liczbę kontroli nie gorszych od P4. „Więcej niż w każdej kontroli” dotyczy 20 sprawdzonych zestawów, a nie wszystkich głowic. Zestaw, który niczym się nie wyróżnia, byłby najlepszy raz na 21 prób.

Jeżeli na nowych ciągach ściśnięty model zostawia mniej niż 20% albo więcej niż 80% zysku, wynik jest nieważny.

## Czego ta próba nie pokaże

- Dotyczy jednego małego modelu, jednego sposobu ściskania i losowych angielskich słów. Nie mówi nic o nazwiskach, faktach ani zwykłym tekście.
- Nie sprawdza profilu D1 ani zgodności między maszynami.
- Progi 0,10, 0,20 i 0,50 to wybór autora, nie wynik innych badań.

Wszystko liczy CPU laptopa. Niczego nie pobieramy. Plan i kod sprawdziły przed zamrożeniem dwa niezależne przeglądy, bez pomiaru ściśniętego modelu.
