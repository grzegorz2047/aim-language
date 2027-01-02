# Drugie szukanie zapasu w SmolLM2, poprawiona miara. Plan, 1.01.2027, przed wynikiem

Zgoda właściciela: „Jeden bieg w chmurze poprawioną wersją, na nowych tekstach. Bez PR”.

- **Kod:** 6f23b2c z GitHuba i `backups.py` z lokalnego bb0529c (SHA f05c0d3a…). Na czterech sieciach próbnych, w tym trzech z zapasem, wynik co do bitu jak w bb0529c.
- **Dane:** 64 **nowe** losowe ciągi z powtórzeniem, ziarno 31003. Połowa do szukania, połowa do sprawdzenia. Wyłączanie zerem.
- **Jeden bieg**, szukanie ogólne, bez wskazywania części. Progi i liczba początków bez zmian. Limit 6 GB i 3 godziny. Bez powtórki po zobaczeniu wyniku.
- **Podajemy** wszystkie zestawy, także niepotwierdzone, i liczbę pominiętych początków.

Porównanie z biegiem 1, ustalone teraz:
- zestaw **wrócił**, gdy jest potwierdzony i ma te same części; **wrócił częściowo**, gdy dzieli z dawnym co najmniej dwie; inaczej **nie wrócił**
- zestaw **nowy**, gdy jest potwierdzony i dzieli z dawnymi najwyżej jedną część
- podajemy, po których częściach wzrost z biegu 1 zniknął (L2.MLP, L0.H5) i od czego teraz zaczynały się łańcuchy

Zmieniły się naraz miara i ciągi. Różnicy wobec biegu 1 nie przypisujemy więc samej mierze.

Ograniczenia: wynik dotyczy kopiowania w losowych ciągach. „Czynny” znaczy, że część więcej pisze, a nie że to pomaga ani że wie o braku. Brak zestawu nie dowodzi braku zapasu.
