# simplify

Prototyp poza AIM. Bierze program AIM złożony z sum `liczba * waga` i usuwa powtarzającą się pracę. Wynik jest taki sam co do bitu dla każdego wejścia.

```
python simplify.py PROGRAM.aim WYNIK.aim                 najkrótszy zapis, odmowa, gdy nie jest krótszy
python simplify.py PROGRAM.aim WYNIK.aim --bez-mnozen    tylko dodawanie, odejmowanie i mnożenie przez potęgi dwójki
python dowod.py STARY.aim NOWY.aim                       samo sprawdzenie zgodności
```

## Jak działa

1. Jeśli dwie kolumny wag są podobne, liczy drugą jako pierwszą plus poprawkę: `a·5 + b·6` to `(a + b)·5 + b`.
2. Rozbija wagi na potęgi dwójki, np. `x * 5` to `x * 4 + x`.
3. Szuka pary składników, która występuje w wielu sumach, także przesunięta albo z odwróconym znakiem. Liczy ją raz jako `wsp0`, podstawia wszędzie i szuka dalej.
4. Drugi sposób dzieli każdą sumę na nawiasy mnożone przez tę samą potęgę dwójki i szuka wspólnych par tylko w nawiasach. Kierunek podpowiedział Codex.
5. Próbuje kilkunastu zapisów i zostawia najkrótszy.
6. Osobny program `dowod.py` rozwija nowy zapis z powrotem do wag i porównuje je ze starymi. Oba programy musi też przyjąć kompilator AIM, który pilnuje zakresów liczb. Bez tego plik nie powstaje.

`dowod.py` przyjmuje tylko prosty zapis: jeden rekord z bajtami, jedna ramka, w niej `let`, `print` i komentarze. Resztę odrzuca.

## Wyniki na sieci od cyfr

Zgodność co do bitu dotyczy programu z już zaokrąglonymi wagami. Samo zaokrąglenie zmienia sieć, co pokazuje trafność na 1797 obrazkach. Działania to mnożenia, przesunięcia i dodawania w tekście programu, a węzły to operacje w skompilowanym modelu.

| Wagi | Trafność | Działań przed | Samo grupowanie | Po | Węzłów przed | Węzłów po |
|---|---|---|---|---|---|---|
| 2 bity | 86,1% | 1175 | 1007 | 630 | 1402 | 1027 |
| 3 bity | 95,3% | 2048 | 1459 | 1042 | 1882 | 1461 |
| 4 bity | 95,8% | 2481 | 1818 | 1400 | 2281 | 1822 |
| 5 bitów | 95,4% | 2703 | 2157 | 1780 | 2667 | 2222 |
| 6 bitów | 95,7% | 2826 | 2461 | 2152 | 2977 | 2583 |
| 8 bitów | 95,5% | 2934 | 2818 | 2776 | 3450 | 3254 |
| 10 bitów | 95,5% | 2956 | 2923 | 2923 | 3938 | 3906 |

- Samo grupowanie to zamiana `5·a + 5·b` na `5·(a + b)`. Daje dużą część zysku, a kompilator AIM już wcześniej łączył powtórzone iloczyny, dlatego węzłów ubywa mniej niż działań.
- Program wybiera zapis według działań w tekście. Przy 3, 5 i 6 bitach poprzedni sposób, bez nawiasów, dawał o 1–2% mniej węzłów (1433, 2192 i 2528).
- Szersze wagi prawie się nie upraszczają, bo jedno mnożenie liczymy jako jedno działanie, a waga rozpisana na przesunięcia i dodawania ma ich kilka.
- Czas na procesorze spada o około 15–20% dla 2–6 bitów (mediana z 60 powtórzeń na zajętym komputerze).
- Porównanie z literaturą: dla losowych macierzy 16×16 o wagach 129…255 potrzeba średnio 344,6 dodawania. Narzędzie da4ml podaje 343,4 dla macierzy 8-bitowych tej wielkości.

## Czy w wagach jest ukryty porządek

`tasuj.py` porównuje prawdziwe wagi z przetasowanymi. „3 bity” to tutaj wagi od −7 do 7. Dla nich, z poprawkami kolumn: prawdziwe 1092, przetasowane w warstwie 1170, przetasowane z zachowaniem wierszy i kolumn 1135 (średnie z 12 prób). Porządek jest więc słaby, ale widoczny. `sasiedzi.py` sprawdza jedno wyjaśnienie, podobieństwo sąsiednich pikseli. Nie potwierdziło się.

## Ile jeszcze można zyskać

`granica.py` liczy, ilu dodawań wymaga prawie każde przetasowanie tych wag. Dla 3 bitów jest to co najmniej 208, a simplify używa od 860 do 960, zależnie od sposobu. Codex sprawdził tę granicę niezależnie. Granica jest ostrożna i nie mówi, że 208 da się osiągnąć. Znalezienie najkrótszego programu jest w ogólności problemem NP-trudnym.

## Źródła

- C. Sun i in., da4ml: Distributed Arithmetic for Real-time Neural Networks on FPGAs, ACM TRETS 19(1), 2026, https://arxiv.org/abs/2507.04535. Poprawki kolumn i zachłanne pary.
- J. Arpe, B. Manthey, Approximability of Minimum AND-Circuits, 2006, https://eccc.weizmann.ac.il/report/2006/045/. Teoria zachłannego łączenia par.
- S. Jukna, I. Sergeev, Complexity of Linear Boolean Operators, 2013, https://web.vu.lt/mif/s.jukna/Knizka/linear.pdf. Granice z liczenia programów.
- J. Boyar, P. Matthews, R. Peralta, Logic Minimization Techniques with Applications to Cryptology, J. Cryptology 26(2), 2013. Trudność problemu.
