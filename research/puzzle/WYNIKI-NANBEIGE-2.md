# Puzzle · Wyniki drugiej rundy na Nanbeige4.3-3B

> **Szkic.** Czeka na niezależne sprawdzenie liczb i na porównanie bitów.

**Na powtórzonych ciągach jedna reguła „co było potem” zastępuje 80 klocków naraz i usuwa 97% szkody z ich wyłączenia. Nie opisuje jednak większości z nich osobno: próg przeszedł 1 klocek z 80. Na zwykłym tekście jedna reguła nie wystarcza.** Nie przeszły warunki C5, C7, T2 i T3.

**Obraz z puzzli:** wyjęliśmy 80 elementów i w każde miejsce włożyliśmy taki sam, nowy element. Na ciągach obrazek wyszedł prawie ten sam. Oryginalne elementy mają jednak inne kształty niż nasz, i to prawie wszystkie. Na zwykłym tekście obrazek się nie zgadza.

> **Słowniczek.** *Głowica* to mała część modelu, która wybiera, na które wcześniejsze słowa patrzeć. *Klocek* to głowica w jednym z dwóch przejść przez model. *Ciągi* to losowe słowa powtórzone dwa razy. *Zysk* mówi, o ile mniej model myli się w powtórce. *Nat* to jednostka błędu. *Wyłączenie* zastępuje wynik klocka jego średnią, a *szkoda* to wzrost błędu po takiej zmianie. *Naprawa* to część szkody, która znika dzięki regule. *Rozbieżność* mówi, jak bardzo podpowiedzi różnią się od podpowiedzi oryginału, a *wierność* to jej część, która znika dzięki regule.

## Reguła

Wszystkie 80 klocków dostaje ten sam wzór patrzenia, zależny tylko od tekstu. Gdy bieżące słowo było już wcześniej, reguła patrzy na słowo, które stało po nim. Im dłuższy zgodny fragment, tym mocniej. Wspólne liczby to **100** za początek tekstu, **10** za zgodne miejsce i **1** za ważne słowo, czyli bez premii. Reguła mówi, gdzie patrzeć. Co stamtąd przekazać, nadal decydują oryginalne wagi.

## Ciągi: razem tak, osobno nie

W nawiasach jest 95-procentowy przedział niepewności, a ocenia się jego mniej korzystny koniec. W C5 i C7 decydują same wartości. [Kryteria zapisane przed pomiarem](KRYTERIA-NANBEIGE-2.md)

| Warunek | Wynik | Próg | Ocena |
|---|---|---|---|
| **C1. Zestaw jest ważny** | Wyłączenie zabiera 50% zysku (48–51%), a każdy z 20 losowych zestawów najwyżej 2% | co najmniej 20% i więcej niż każdy losowy | ✅ |
| **C2. Naprawa** | 97% (96–98%). Szkoda spada z 6,34 do 0,19 nata | od 80% do 110% | ✅ |
| **C3. Wierność** | 95% (94–96%). Rozbieżność spada z 5,39 do 0,27 | co najmniej 80% | ✅ |
| **C4. Wierność tam, gdzie model się myli** | 70% (60–78%), 311 miejsc | co najmniej 50% | ✅ |
| **C5. Sam wzór nie wystarcza w innych głowicach** | W 4 z 20 losowych zestawów reguła naprawia 35–51% szkody | w żadnym powyżej 25% | ❌ |
| **C6. Kontrole** | Reguła jest bliżej oryginału niż każda z 6 kontroli | bliżej niż każda | ✅ |
| **C7. Reguła pasuje do klocków osobno** | Próg przechodzi **1 z 80**. Średnia zgodność to 40% | co najmniej 60 z 80 | ❌ |
| **C8. Reguła działa w słabszej połowie** | Wierność 71% (67–74%). Szkoda z wyłączenia: 0,50 nata | co najmniej 50% | ✅ |

**Ocena według kryteriów:** jedna reguła zastępuje 80 klocków razem, ale nie opisuje większości z nich osobno. Pasuje do jednego, 43/10.

- **C7 nie przeszło wyraźnie.** Zgodność z regułą wynosi od 27% do 52%, a wymagaliśmy 50%. Próg 45% przeszłoby 20 klocków. Premia za powtórzenie jest jednak dobrym kierunkiem: z nią wzór pasuje lepiej niż bez niej do wszystkich 80 klocków, średnio 40% wobec 24%.
- **C5 osłabia wynik.** Sam wzór potrafi wywołać część powtarzania także w głowicach, których nie wybraliśmy. W pozostałych 16 losowych zestawach naprawa nie przekracza 24%, a w 12 jest ujemna, czyli reguła szkodzi. Na tych samych 16 ciągach w wybranych klockach naprawa wynosi 98%. Wybór klocków ma więc znaczenie, ale części efektu nie można przypisać właśnie im.

## Zwykły tekst: jedna reguła nie wystarcza

| Warunek | Wynik | Próg | Ocena |
|---|---|---|---|
| **T0. Zestaw jest tu ważny** | Wyłączenie szkodzi o 0,20 nata (0,15–0,26) | co najmniej 0,01 | ✅ |
| **T1. Naprawa** | 64% (50,1–81%). Szkoda spada z 0,20 do 0,07 nata | od 50% do 150% | ✅ ledwo |
| **T2. Wierność** | 7% (1–13%). Rozbieżność spada z 0,47 tylko do 0,43 | co najmniej 50% | ❌ |
| **T3. Wierność tam, gdzie model się myli** | 0% (od −5% do 4%), 3571 miejsc | co najmniej 50% | ❌ |
| **T4. Kontrole** | Bliżej oryginału niż każda z 6, ale od zwykłej średniej tylko o 0,03 (0,005–0,066) | bliżej niż każda | ✅ |

**T1 i T2 razem mówią coś ważnego.** Z regułą model zgaduje następne słowo prawie tak dobrze jak oryginał, ale **robi to po swojemu**. Sama naprawa błędu wyglądałaby tu na sukces. Dlatego mierzymy też wierność.

Do wiadomości: premia za powtórzenie prawie nie zmienia zgodności z klockami na zwykłym tekście, 33,7% wobec 33,1%. Żaden klocek nie przekracza tam 50%. W 3 losowych zestawach reguła nie naprawia niczego, tylko szkodzi.

## Przewidywanie i wynik

| Zapisane przed pomiarem | Wynik |
|---|---|
| C1–C4 przejdą | tak |
| C7 jest zagrożone | nie przeszło, i to dużo wyraźniej, niż sugerowało słowo „zagrożone” |
| T1–T3 nie przejdą | T2 i T3 nie przeszły, ale T1 przeszło na samej granicy |
| O C5 nic nie zapisaliśmy | nie przeszło |

## Dodatkowe porównania

Nie zmieniają ocen.

| Co wstawiono w 80 klocków | Wierność, ciągi | Wierność, zwykły tekst |
|---|---:|---:|
| **Jedna wspólna reguła** | 95% | 7% |
| Reguła z osobnymi liczbami dla każdego klocka | 92% | 35% |
| Te osobne liczby losowo zamienione między klockami | 84% | 19% |
| Prawdziwe wzory modelu losowo zamienione między klockami | 66% | 22% |
| Reguła bez premii za powtórzenie | 8% | −17% |

- **Klocki nie są jednakowe.** Gdy zamienimy ich prawdziwe wzory między sobą, na ciągach znika 66% rozbieżności, a nie prawie cała. Różnią się więc tym, gdzie patrzą albo co przekazują.
- **Na zwykłym tekście osobne liczby pomagają**, ale 35% to nadal za mało. Brakuje więc czegoś w samej postaci reguły, a nie tylko w jej liczbach.
- **Mocniejsza połowa, klocki 1–40:** naprawa 92%, wierność 92%.

<!-- GDZIE -->

<!-- BITY -->

## Ograniczenia

- Reguła opisuje tylko, **gdzie** klocki patrzą, a nie co przekazują.
- Klocki wybraliśmy za to, że patrzą na słowo po wcześniejszym wystąpieniu. Samo trafienie w to miejsce nie jest odkryciem.
- Wyłączenie 80 klocków zabiera połowę zysku. Druga połowa zostaje nieopisana.
- Zgodne miejsce dostało liczbę 10, najmniejszą, jaką sprawdzaliśmy. Mniejsza mogłaby pasować lepiej.
- C5 i losowe zestawy z C1 policzyliśmy na 16 z 64 ciągów, a na zwykłym tekście na 16 z 48 fragmentów.
- Zbadaliśmy tylko angielską Wikipedię i losowe ciągi. Liczyliśmy w chmurze na 4 rdzeniach CPU. Laptopa nie sprawdzano.
- Pomiar końcowy przerwał raz limit 2 godzin na program w tle. Wznowiliśmy go od ostatniego zapisu z tymi samymi liczbami i tekstami. Jeden niedokończony przebieg policzył się od nowa, zanim ktokolwiek zobaczył wyniki.

## Co dalej

Na tych tekstach niczego już nie dobieramy. Są dwie drogi:

1. **Zakończyć Nanbeige tutaj** i zapisać przewidywanie dla K2 Horizon 3.7B: powtarzanie będzie rozłożone na wiele klocków, a jedna reguła zastąpi je razem tylko na ciągach. Pobranie wag K2 wymaga osobnej zgody. **Tę drogę polecam**, bo sprawdza, czy obraz powtarza się w innym modelu.
2. **Poszukać lepszej reguły dla zwykłego tekstu** na Nanbeige, z nowymi kryteriami i nowymi tekstami.

## Powtórzenie

`MODEL` i `WIKI` jak w [pierwszej rundzie](WYNIKI-NANBEIGE.md), a `nan` to jej katalog ze średnimi. Potrzeba 16 GB pamięci, około 13 GB dysku na program AIM i około 4 godzin na 4 rdzeniach.

```sh
python research/puzzle/nan_wiele.py dobierz MODEL WIKI nan
python research/puzzle/nan_wiele.py licz MODEL WIKI nan
python research/puzzle/nan_wiele.py podsumuj nan nan/wiele.json
python research/puzzle/nan_gdzie.py MODEL WIKI
python research/puzzle/eksport_nan.py MODEL aim-nan2 2 43
cd aim-nan2 && python ../aim.py convert smol.onnx --multi -o smol.aim && cd ..
python research/puzzle/opis_wiele.py buduj aim-nan2
python research/puzzle/opis_wiele.py sprawdz MODEL WIKI aim-nan2 nan/wiele-bity.json
```

Pierwsze polecenie zapisuje wybór na nowo w `wyniki/nanbeige-wiele-wybor.json`. Żeby powtórzyć sam pomiar, zacznij od `licz`.

Opis w AIM: [indukcja3.aim](aim/indukcja3.aim). Surowe liczby: [nanbeige-wiele.json](wyniki/nanbeige-wiele.json), [nanbeige-wiele-bity.json](wyniki/nanbeige-wiele-bity.json), [nanbeige-wiele-wybor.json](wyniki/nanbeige-wiele-wybor.json) i [nanbeige-gdzie.json](wyniki/nanbeige-gdzie.json).
