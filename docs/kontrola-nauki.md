# Ile zyskujemy dzięki uczeniu kolejności zleceń?

**Wyuczone wagi pobiły wszystkie 20 losowych zestawów tylko w grupie 23 długich zleceń.**
Dały tam 13 dodatkowych potwierdzeń względem najlepszej próby losowej. W pozostałych
dwóch grupach część losowych zestawów dorównała modelowi lub go wyprzedziła.
Próg 85% i poprawa o 10 punktów procentowych względem LPT z jedną poprawką
oceniają cały algorytm. Żeby ocenić wkład uczenia, trzeba też dać losowym wagom
ten sam budżet ośmiu dodatkowych kolejności.

## Wyniki

W każdej komórce podajemy **potwierdzone / osiągalne**. Kolejka jest osiągalna,
jeśli dokładny podział z [programu referencyjnego](../examples/roadmap/balance.py)
osiąga dolne ograniczenie czasu z [weryfikatora](planista-graf.md).
Jeśli minimum przekracza tę granicę, nawet optymalna maska nie uzyska potwierdzenia
w trybie `fast`. Takie kolejki pozostają w liczbie wszystkich prób (`rows`),
ale wypadają z mianownika (`attainable`). Termin 65 535 minut nie ogranicza podziału.

| Metoda | 24 zlecenia, 10 000 prób | 9–14 zleceń, 3000 prób | 23 długie, 3000 prób |
|---|---:|---:|---:|
| LPT | 1797/10000 | 244/2510 | 0/2938 |
| LPT z jedną poprawką | 6645/10000 | 740/2510 | 0/2938 |
| Karmarkar–Karp, jedna maska | 9794/10000 | 1389/2510 | 0/2938 |
| Wyuczone wagi | 9983/10000 | 2174/2510 | 781/2938 |
| Losowe, minimum | 9969/10000 | 2122/2510 | 569/2938 |
| Losowe, mediana | 9975,5/10000 | 2154,5/2510 | 660/2938 |
| Losowe, maksimum | 9984/10000 | 2184/2510 | 768/2938 |
| Dodatkowe losowe wagi (placebo) | 9970/10000 | 2137/2510 | 637/2938 |

Spośród 20 zestawów wynik co najmniej tak dobry jak wyuczony miały odpowiednio
3, 4 i 0. Mediana jest średnią dwóch środkowych liczników.
W grupie długich zleceń wyuczone wagi potwierdziły tylko 26,58% osiągalnych
kolejek. Jeśli potrzebujesz rozstrzygnięcia każdej kolejki, użyj trybu `exact`.

## Jak odtworzyć wynik

Z katalogu głównego repozytorium uruchom polecenia w środowisku AIM.

```sh
python examples/planning/controls.py
python examples/planning/controls.py --proposal moje-wagi.safetensors --count 100 --other 30
python -m unittest discover -s tests -p test_plan_controls.py
```

Pierwsze polecenie wypisuje [pełny raport JSON](../examples/planning/controls.json)
dla dołączonego pliku `proposer.safetensors`. Drugie skraca pomiar własnych
[wag](uczenie-planu.md) do 100, 30 i 30 kolejek. Pole `proposal_sha256` identyfikuje
plik. Skrypt porównuje kolejki, także po permutacji, z dołączonymi zbiorami
`train.csv` i `valid.csv`. Przy własnym treningu sprawdź też rozłączność
z użytymi przez siebie danymi.

- `uniform24` losuje 24 czasy po 1–255 minut z ziarnem 501.
- `medium9_14` najpierw losuje liczbę zleceń od 9 do 14, a potem czasy po 1–255 minut z ziarnem 502.
- `long23` losuje 23 czasy po 200–255 minut z ziarnem 503.

Kolejki generuje `random.Random`. Każdy z 20 zestawów losowych powstaje
przez `numpy.random.default_rng(seed).integers(0, 256, (8, 24))` dla ziaren 0–19.
`random.counts` podaje liczniki w tej samej kolejności. Ziarno 2026 służy wyłącznie
do dodatkowej próby placebo. Każdy zestaw korzysta z LPT, jednej poprawki
(przeniesienie lub zamiana) oraz ośmiu własnych kolejności z taką samą poprawką.
Metoda Karmarkara–Karpa wielokrotnie zastępuje dwa największe czasy ich różnicą
i przypisuje odpowiadające im grupy do przeciwnych drukarek. Sprawdzamy jedną
odtworzoną maskę bez dodatkowych poprawek.

`consistent_advantage.candidate` ma wartość `true` wyłącznie po ścisłym przekroczeniu
najlepszego wyniku losowego w każdej grupie. To kryterium opisowe. Pojedynczy
trening i trzy konkretne rozkłady nie rozstrzygają istotności statystycznej.
Wynik dla wyuczonych wag i dla placebo to `false`. Test podstawia także plik
z losowymi wagami jako oceniany model i sprawdza brak deklarowanej przewagi.

Skrypt pracuje na CPU z limitem jednego wątku. Wektorowo sprawdza, czy pojedyncza
poprawka może osiągnąć docelową różnicę obciążeń. Test porównuje te decyzje
z maskami wykonawcy AIM. [Pomiar szybkości obu formatów](pomiar-planu.md)
pozostaje osobnym doświadczeniem.
