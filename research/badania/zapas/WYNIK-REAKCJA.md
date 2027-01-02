# Czynny zapas czy błąd miary: wynik, 1.01.2027

Plan i zasady nazw: PLAN-REAKCJA.md, zapisane przed biegiem. Jeden bieg, sesja session_015JReFXDvNQudEmbmfYWMzL, 64 nowe ciągi (ziarno 31002), 444 s, szczyt 2,5 GB.
Skrypt `skrypty/reakcja.py` SHA-256 361dd43b…, `reaction.json` effe85c2b56ef83ec79ad447339681043d11bb7b3e3ca43e691b33607f67df8b (tylko w sesji). Wszystkie kontrole zgodne dokładnie (0).

Wartości to przewaga właściwego słowa, ± błąd średniej. „Odrobione” = R / (f00 − freeze).

| zestaw | część | nazwa | R | F (stała skala) | P | odrobione | R ≥ 0,2 |
|---|---|---|---|---|---|---|---|
| 1 | L23.MLP | pierwsza, kontrola | 0 | 0 | 1,427 | – | 0/64 |
| 1 | L27.MLP | czynny | 0,393±0,021 | 0,260±0,019 | 2,180 | 5% | 56/64 |
| 1 | L28.MLP | czynny | 1,703±0,045 | 1,767±0,052 | 3,048 | 25% | 64/64 |
| 1 | L29.MLP | czynny | 2,557±0,189 | 2,695±0,186 | 1,509 | 41% | 64/64 |
| 2 | L11.MLP | pierwsza, kontrola | 0 | 0 | 4,357 | – | 0/64 |
| 2 | L23.H0 | skala (na granicy, F=0,190) | 0,236±0,022 | 0,190±0,023 | 0,121 | 2% | 34/64 |
| 2 | L28.MLP | czynny | 1,553±0,075 | 2,515±0,099 | 2,382 | 17% | 64/64 |
| 2 | L29.H2 | czynny | 0,756±0,026 | 0,962±0,029 | 0,441 | 6% | 64/64 |
| 2 | L29.MLP | czynny | 5,715±0,290 | 5,018±0,250 | 0,785 | 64% | 64/64 |

Inne części wyłączone zamiast zestawu: R od −0,268 do 0,141, nazwy bierny, bierny, nierozstrzygnięte, bierny. To porównanie nie jest wyrównane: strata po ich wyłączeniu to około 1, a po wyłączeniu reszty zestawów 3,2–12,4.

Podejrzany pomiar (K = L28.MLP):
| wyłączone | wzrost zapisu, zwykła skala | zamrożona skala | stan wejściowy większy | R | nazwa |
|---|---|---|---|---|---|
| L2.MLP | 2,6±0,9 | 1289±433 | 14,6 raza | 0,387, w 17 z 64 ciągów ujemne | skala |
| L0.H5 | 0,1±0,2 | 44±30 | 1,5 raza | −0,166 | błąd miary |
| L9.MLP | 0,4±0,2 | 8,9±3,6 | 1,3 raza | −0,044 | błąd miary |

Wnioski według planu:
- Oba zestawy to czynny zapas. Najwięcej robi L29.MLP. Zapas jest częściowy: model bez reszty zestawu nadal traci 3,2–12,4.
- Obok reakcji działa część bierna P. W zestawie 1 przy L27 i L28 oraz w zestawie 2 przy L28 jest większa niż R.
- Dawne 704 to błąd zamrożonej skali: stan rośnie wielokrotnie, a stała skala wpuszcza go w całości. Trzy początki wybrane tą miarą są fałszywe, więc wybór początków w `zapas` trzeba poprawić.
- Zakres: kopiowanie w losowych ciągach, wyłączanie zerem, jeden model.

Audyt Codexa (#2974, z `wynik/reakcja.log`): odtworzone 16 z 16 nazw i 176 z 176 bilansów. Kolumna „R ≥ 0,2” dotyczy tylko zwykłej skali. Przy stałej skali log nie ma licznika; z samej średniej i błędu wynika, że F ≥ 0,2 dla L29.MLP w co najmniej 48 (zestaw 1) i 55 (zestaw 2) z 64 ciągów. W #2969 błędnie napisałem „64 z 64, także przy stałej skali”.

**Swoistość jest otwarta.** Nie wiadomo, czy L29.MLP reaguje na brak akurat tych części, czy na każdą równie słabą odpowiedź. Kontrole w tym biegu szkodziły za mało, a zestawy znaleziono właśnie po wzroście L29.MLP (#2979, #2980).
