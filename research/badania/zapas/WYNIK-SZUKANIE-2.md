# Drugie szukanie zapasu w SmolLM2, poprawiona miara: wynik, 1.01.2027

Plan i zasady porównania: PLAN-SZUKANIE-2.md, zapisane przed biegiem. Jeden bieg, sesja session_015JReFXG27Z11jAsn86r74U: 64 nowe ciągi (ziarno 31003), 428 przebiegów, 1584 s, szczyt 3,06 GB, bez przerwania.
Sumy obu plików zgodne z planem. `run1.json` 9bc2d72c… jest tylko w sesji. Pełny zapis programu: `wynik/szukanie2.log`, przepisany programem z zapisu sesji.

**Jeden zestaw, potwierdzony, „czynny”: L23.MLP + L27.MLP + L28.MLP + L29.H1 + L29.MLP.** Niepotwierdzonych nie ma. Teksty sprawdzające, razem strata 12,300:

| część | sama | gdy brak reszty | pokrycie | pisze zwykle | pisze bez reszty |
|---|---|---|---|---|---|
| L23.MLP | 0,952 | 2,419 | 0,606 | 0,311 | 0,311 |
| L27.MLP | 0,559 | 3,141 | 0,822 | 0,358 | 0,403 |
| L28.MLP | 1,096 | 6,360 | 0,828 | 0,739 | 0,995 |
| L29.H1 | 0,805 | 1,614 | 0,501 | 1,493 | 1,095 |
| L29.MLP | 2,925 | 8,087 | 0,638 | 2,680 | 5,142 |

Nazwa „czynny” wynika tylko z L29.MLP. L29.H1 ledwo przechodzi próg pokrycia 0,5 i bez reszty pisze mniej.

## Porównanie z biegiem 1, według zasad z planu
- **Zestaw 1 (L23, L27, L28, L29.MLP): wrócił częściowo.** Nowy zestaw zawiera go w całości i dokłada L29.H1.
- **Zestaw 2 (L11.MLP, L23.H0, L28.MLP, L29.H2, L29.MLP): formalnie też częściowo**, bo wspólne są L28.MLP i L29.MLP. Trzy części, które go odróżniały, nie wróciły. L11.MLP był jednym z początków.
- Nowych zestawów nie ma.
- Fałszywe wzrosty zniknęły: po L2.MLP 704 → 2,3 (L2 nadal jest pierwszym początkiem), po L0.H5 84 → poniżej 0,2, po L9.MLP 7,3 → 0,3. Początków jest 29 zamiast 44, pominięto 17 zamiast 32.
- Miara i ciągi zmieniły się naraz, więc różnicy nie przypisujemy samej mierze.

## Nowa wada szukania
9 z 12 początków (L0.H1, L0.H2, L0.H3, L0.H8, L1.MLP, L1.H0, L1.H7, L2.H3, L2.H8) to części, **po których wyłączeniu odpowiedź się poprawia**, o 2,6 do 3,7. Nie ma tam straty do pokrycia, więc nie są to początki zapasu, a zajęły miejsca innym. W biegu 1 L0.H2, L0.H3, L0.H8 i L1.MLP też poprawiały wynik o 2,3 do 3,4, więc to nie jest przypadek tych ciągów. Przyczyny nie znamy.

Ograniczenia: kopiowanie w losowych ciągach, wyłączanie zerem, jeden model. Bieg nie sprawdza, czy reakcja pomaga ani czy jest swoista dla zestawu.
