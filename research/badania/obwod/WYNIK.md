# Próba 15→16→17 na SmolLM2: wynik

1 stycznia 2027, plan 3.2.1, jeden przebieg, 64 angielskie teksty. Technicznie poprawny (sumy, zamrożenie, zgodność z ONNX), obaj oceniacze zgodni.

**Werdykt: NIE** (wiersz 1 planu). Podmiana trzech głowic 15/H6, H7 i H8 na średnie zmienia zapis głowicy 17/H0 przez Q o 2,06% jej zmienności, przedział 95% od 1,85% do 2,31%. Próg wynosił 5%.

## Liczby opisowe, bez werdyktu
| Co podmieniamy | Zmiana 17/H0 przez Q | jako część Var |
|---|---|---|
| H6–8, średnia | 2,69 | 2,06% |
| H6–8, dawca | 4,57 | 3,50% (w dokumentacji 4,53%, bez przedziałów) |
| H0–2, średnia | 2,66 | 2,04% |
| H3–5, średnia | 3,51 | 2,69% |
| H6–8 przez Q, K i V | 5,65 | 4,34% |

- Badana trójka nie wyróżnia się wielkością wpływu. Sąsiednie trójki dają podobny.
- **Części się znoszą.** Sama zmiana niesiona przez warstwę 16 daje 4,37, sama zmiana z jej pominięciem 4,58, a obie razem tylko 2,69. Liczniki F i R są ujemne dla średniej i dawcy we wszystkich trzech rodzajach tekstu.
- Znoszą się też głowice: H6+H7 daje 7,75, a po dołączeniu H8 tylko 2,69. H7 4,57, H8 3,03, H7+H8 2,02.
- Podobne znoszenie części widać przy trójce H3–5, więc nie jest to cecha wyłącznie H6–8.

## Czego to nie znaczy
- Nie mówi nic o odpowiedziach modelu. Mierzyliśmy zapis jednej głowicy.
- Nie mówi, że głowice 15/H6–8 są zbędne. Mogą działać na inne miejsca.
- Znoszenie to trop z pomiarów pobocznych. Nie wiemy, czy to celowe wyrównywanie, czy zwykła geometria zapisów. Wymaga osobnej próby z progiem ustalonym z góry.
