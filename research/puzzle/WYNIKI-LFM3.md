# Puzzle · Wyniki dla LFM3-1.7B

**W LFM3 jest obwód, który działa tak samo jak w SmolLM2, choć jeden z jego klocków jest zbudowany inaczej.** Opis przeniesiony z SmolLM2 bez poprawek dobrze wyjaśnia powtórzone ciągi (94%). Na zwykłym tekście wyjaśnia około połowy działania i trzech progów nie spełnia. Cała próba nie jest więc zaliczona.

## Znaleziony obwód

| Rola | SmolLM2-135M | LFM3-1.7B |
|---|---|---|
| **A: co było przede mną** | głowica 16/0 | **splot** w warstwie 13, część sięgająca jedno słowo wstecz (13/s1) |
| **B: co było potem** | głowice 17/3, 18/6 i 18/7 | głowice 14/5 i 22/14 |

LFM3 ma warstwy splotowe, które z samej budowy łączą sąsiednie słowa. Rolę A gra tu właśnie splot. Przecięcie jego połączenia z głowicami B kosztowało na tekstach roboczych 3,83 nata, a następnego z 19 kandydatów 0,05.

## Wynik według zamrożonych kryteriów

W nawiasach jest 95-procentowy przedział niepewności, a ocenia się jego mniej korzystny koniec. [Kryteria zapisane przed pomiarem](KRYTERIA-LFM3.md)

| Kryterium | Wynik | Próg | Ocena |
|---|---|---|---|
| **K0. Model umie zadanie** | Zysk 12,53 nata (12,44–12,61) | co najmniej 1 | ✅ |
| **K1. Obwód jest ważny** | Wyłączenie zabiera 39% zysku (37–40%) i szkodzi bardziej niż 100 ze 100 losowych zestawów | co najmniej 20% i 99 ze 100 | ✅ |
| **K2. Klocki są połączone** | Przecięcie daje 78% szkody z wyłączenia B (75–81%), więcej niż dla 6 z 6 innych odległości splotu | co najmniej 50% i 99% prób | ✅ |
| **K3. Dopiero razem tworzą obraz** | Samo A naprawia 18% szkody (16–19%), samo B 16% (14–19%) | górny koniec najwyżej 25% | ✅ |
| **K4a. Obwód, ciągi** | Opis wyjaśnia 94% (94–95%) | co najmniej 80% | ✅ |
| **K4b. Obwód, zwykły tekst** | Opis wyjaśnia 54% (47–61%) | co najmniej 50% | ❌ |
| **K4c. Samo B, zwykły tekst** | Opis wyjaśnia 50% (43–58%) | co najmniej 50% | ❌ |
| **K4d. Wierność B, zwykły tekst** | Opis usuwa 41% rozbieżności z modelem (35–48%) | co najmniej 50% | ❌ |
| **K4e. Kontrole** | Lepszy od zera, średniej, cudzego wzoru i starej reguły | lepszy od każdej | ✅ |
| **K5. Model się nie zmienił** | Identyczne bity dla 128 ze 128 tekstów | 100% | ✅ |

K3, które w SmolLM2 nie przeszło o włos, tutaj przechodzi z zapasem.

## Co się powtórzyło, a co nie

- **Powtórzyły się** obie role, ich połączenie i to, że dopiero razem dają pełny efekt.
- **Powtórzył się opis ciągów.** Reguła B zmniejsza szkodę z 3,98 do 0,27 nata.
- **Częściowo powtórzył się opis zwykłego tekstu.** Reguła B zmniejsza szkodę z 0,131 do 0,065 nata. W SmolLM2 wyjaśniała 73%, tu 50%.

Uwaga głowicy 14/5 pokrywa się z regułą średnio w 50% na ciągach i w 35% na zwykłym tekście. Dla 22/14 to 31% i 20%. Reguła gorzej pasuje więc do głowicy 22/14. Możliwe, że potrzebuje ona osobnego opisu, ale tego nie sprawdziliśmy.

## Ograniczenia

- **Opis A jest tu łatwiejszy niż w SmolLM2.** Splot 13/s1 zawsze bierze poprzednie słowo, więc nic nie zgadujemy. K4a i K4b mierzą w praktyce regułę B, a A podnosi ich wynik za darmo. Uczciwszą miarą opisu są K4c i K4d.
- Opis A dotyczy jednej z 7 odległości splotu. Daje ona 28–29% tego, co splot zbiera, licząc wielkości bez znaku. Pozostałych odległości nie opisujemy.
- Plan mówił o pojedynczych kanałach splotu. Zmiana na odległości zapadła przed pomiarem i jest uzasadniona w kryteriach.
- Obwód odpowiada za 39% zysku z powtórzeń. Reszty nie szukaliśmy.
- Dla K2 istniało tylko 6 innych odległości do porównania.
- Tekstów końcowych było po 64, w drugiej rundzie po 128, więc przedziały są tu szersze. K4d nie przechodzi jednak także bez przedziału.
- K5 obejmuje warstwy 13–22, w których leży obwód, a nie cały model. Program AIM różni się od obliczeń w NumPy najwyżej o 0,0000004 największej wartości w tekście.
- Zbadaliśmy tylko angielską Wikipedię i losowe słowa. Liczyliśmy w chmurze na 4 rdzeniach CPU. Laptopa nie sprawdzano.

## Co dalej

**Proponuję drugą rundę opisu B na LFM3**, bez pobierania czegokolwiek. Cel to jedna reguła, która przechodzi na zwykłym tekście w obu modelach, sprawdzona na nowych tekstach. Potem ta reguła idzie bez zmian do Nanbeige4.3-3B, a przed K2 Horizon zapisujemy przewidywanie.

Od razu do Nanbeige też można przejść, ale tam opis zwykłego tekstu prawdopodobnie znów byłby najsłabszym miejscem.

## Powtórzenie

`MODEL` to katalog z `config.json`, `tokenizer.json` i `model.safetensors` LFM3, a `WIKI` jak w drugiej rundzie. Katalog `l3` musi istnieć. Potrzeba około 10 GB wolnej pamięci.

```sh
python research/puzzle/lfm_test.py licz MODEL WIKI l3 research/puzzle/wyniki/lfm3-wybor.json
python research/puzzle/lfm_test.py podsumuj l3 l3/wynik.json
python research/puzzle/eksport_lfm.py MODEL lfm3 13 22
cd lfm3 && python ../aim.py convert smol.onnx --multi -o smol.aim && cd ..
python research/puzzle/opis_lfm.py buduj lfm3
python research/puzzle/opis_lfm.py zapisy MODEL WIKI lfm3
python research/puzzle/opis_lfm.py sprawdz MODEL WIKI lfm3 l3/k5.json
```

Opis w AIM: [indukcja_lfm3.aim](aim/indukcja_lfm3.aim). Surowe liczby: [lfm3.json](wyniki/lfm3.json) i [lfm3-k5.json](wyniki/lfm3-k5.json).
