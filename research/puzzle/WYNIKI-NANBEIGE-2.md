# Puzzle · Wyniki drugiej rundy na Nanbeige4.3-3B

**Na powtórzonych ciągach jedna reguła „co było potem” zastępuje wzory patrzenia 80 klocków naraz i usuwa 97% szkody z ich wyłączenia. Osobno pasuje jednak tylko do 1 klocka z 80.** Ten sam wzór wstawiony w losowe głowice też czasem naprawia do połowy szkody. Dobry wynik razem nie dowodzi więc, że reguła opisuje te klocki. **Na zwykłym tekście jedna reguła nie wystarcza.** Nie przeszły warunki C5, C7, T2 i T3.

**Obraz z puzzli:** każdy z 80 elementów ma kształt, czyli gdzie patrzy, i nadruk, czyli co przekazuje. Nadruki zostawiliśmy, a wszystkim elementom daliśmy ten sam kształt. Na ciągach obrazek wyszedł prawie taki sam, choć prawdziwe kształty prawie wszystkich elementów wyraźnie różnią się od naszego. Na zwykłym tekście obrazek się nie zgadza.

## Słowniczek

- **Głowica** to mała część modelu, która wybiera, na które wcześniejsze słowa patrzeć. **Klocek** to głowica w jednym z dwóch przejść przez model.
- **Ciągi** to losowe słowa powtórzone dwa razy. **Zysk** mówi, o ile mniej model myli się w powtórce.
- **Wyłączenie** zastępuje wynik klocka jego średnią. **Szkoda** to wzrost błędu po takiej zmianie, w natach. **Naprawa** to część szkody, która znika dzięki regule.
- **Rozbieżność** mówi, jak bardzo podpowiedzi zmienionego modelu różnią się od podpowiedzi oryginału. **Wierność** to jej część, która znika dzięki regule.
- **Zgodność** mówi, jaka część uwagi klocka pokrywa się ze wzorem reguły.
- **Losowy zestaw** to 80 innych głowic wylosowanych z tych samych użyć warstw.
- **Kontrole** to sześć prostszych albo celowo błędnych zamienników, na przykład sama średnia albo premia o jedno miejsce obok.
- **Słabsza połowa** to klocki 41–80, które słabiej patrzą na słowo po wcześniejszym wystąpieniu.

## Reguła

Wszystkie 80 klocków dostaje ten sam wzór patrzenia, zależny tylko od tekstu. Każde wcześniejsze miejsce dostaje punkty, a uwaga dzieli się według nich:

- **100** punktów ma początek tekstu,
- **10** razy więcej punktów ma słowo, które stało po wcześniejszym wystąpieniu bieżącego słowa. Im dłuższy zgodny fragment, tym więcej, a przy bardzo pospolitym słowie mniej,
- **1** to mnożnik dla ważnego słowa, czyli brak premii.

Reguła mówi tylko, gdzie patrzeć. Co stamtąd przekazać, nadal decydują oryginalne wagi.

## Ciągi: razem tak, osobno nie

W nawiasach jest 95-procentowy przedział niepewności, a ocenia się jego mniej korzystny koniec. W C5 i C7 decydują same wartości. [Kryteria zapisane przed pomiarem](KRYTERIA-NANBEIGE-2.md)

| Warunek | Wynik | Próg | Ocena |
|---|---|---|---|
| **C1. Zestaw jest ważny** | Wyłączenie zabiera 50% zysku (48–51%), a każdy z 20 losowych zestawów najwyżej 2% | co najmniej 20% i więcej niż każdy losowy | ✅ |
| **C2. Naprawa** | 97% (96–98%). Szkoda spada z 6,34 do 0,19 nata | od 80% do 110% | ✅ |
| **C3. Wierność** | 95% (94–96%). Rozbieżność spada z 5,39 do 0,27 | co najmniej 80% | ✅ |
| **C4. Wierność tam, gdzie model się myli** | 70% (60–78%), 311 miejsc. Rozbieżność spada tam z 1,70 do 0,50 | co najmniej 50% | ✅ |
| **C5. Sam wzór nie wystarcza w innych głowicach** | W **4 z 20** losowych zestawów reguła naprawia 35–51% szkody, z wiernością 35–50%. Zostaje 3,0–4,0 z 6,17 nata szkody i 2,7–3,4 z 5,30 rozbieżności | w żadnym powyżej 25% | ❌ |
| **C6. Kontrole** | Reguła jest bliżej oryginału niż każda z 6. Najbliższa kontrola, reguła bez premii za powtórzenie, ma rozbieżność większą o 4,68 (4,47–4,88) | bliżej niż każda, cały przedział powyżej zera | ✅ |
| **C7. Reguła pasuje do klocków osobno** | Próg przechodzi **1 z 80**. Średnia zgodność to 40% | co najmniej 60 z 80 | ❌ |
| **C8. Reguła działa w słabszej połowie** | Wierność 71% (67–74%). Rozbieżność spada z 0,33 do 0,10, a szkoda z 0,50 nata do zera | co najmniej 50% | ✅ |

**Ocena według kryteriów: jedna reguła zastępuje 80 klocków razem, ale nie opisuje większości z nich osobno.** Pasuje do jednego, 43/10. O tej ocenie decyduje C7. Nie przeszło też C5, więc nie wiadomo, na ile reguła opisuje te klocki, a na ile sama wywołuje powtarzanie.

- **C7 wyraźnie nie przeszło.** Zgodność wynosi od 27% do 52%, a wymagaliśmy co najmniej 50%. Drugi najlepszy klocek, 42/10, ma 49,98%. Nawet próg 45% przeszłoby tylko 20 klocków. Z premią za powtórzenie wzór pasuje lepiej niż bez niej do wszystkich 80, średnio 40% wobec 24%. To nie jest odkrycie, bo właśnie za patrzenie w to miejsce je wybraliśmy.
- **C5:** w pozostałych 16 losowych zestawach naprawa nie przekracza progu 25%, a w 12 jest ujemna, czyli reguła szkodzi. W wybranych klockach na tych samych 16 ciągach wynosi 98%. Wybór klocków ma więc znaczenie, ale sama dobra naprawa nie dowodzi, że reguła je opisuje.

Zgodność każdego z 80 klocków jest w [nanbeige-wiele.json](wyniki/nanbeige-wiele.json), w części „zgodność klocka z regułą”. Pierwsza liczba to wzór z premią, druga bez premii.

## Zwykły tekst: jedna reguła nie wystarcza

| Warunek | Wynik | Próg | Ocena |
|---|---|---|---|
| **T0. Zestaw jest tu ważny** | Wyłączenie szkodzi o 0,20 nata (0,15–0,26) | co najmniej 0,01 | ✅ |
| **T1. Naprawa** | 64% (50,1–81%). Szkoda spada z 0,20 do 0,07 nata | od 50% do 150% | ✅ ledwo |
| **T2. Wierność** | 7% (1–13%). Rozbieżność spada z 0,47 tylko do 0,43 | co najmniej 50% | ❌ |
| **T3. Wierność tam, gdzie model się myli** | 0% (od −5% do 4%), 3571 miejsc. Rozbieżność się nie zmienia: 0,44 i 0,44 | co najmniej 50% | ❌ |
| **T4. Kontrole** | Bliżej oryginału niż każda z 6, ale od zwykłej średniej tylko o 0,03 (0,005–0,066) | bliżej niż każda, cały przedział powyżej zera | ✅ |

- **T1 to niepewne zaliczenie.** Przeszło z ustalonym wcześniej ziarnem losowania. Przy 8 z 60 innych ziaren dolny koniec wypada tuż poniżej 50%. Oceny zwykłego tekstu to nie zmienia.
- **T1 i T2 trzeba czytać razem.** Z regułą błąd wraca w około dwóch trzecich do poziomu oryginału, ale podpowiedzi różnią się od oryginału prawie tak samo jak po wyłączeniu klocków. Pierwsza podpowiedź jest ta sama w 74% miejsc z regułą i w 73% po wyłączeniu. Mniejszy błąd nie znaczy więc, że reguła odtwarza działanie modelu. Dlatego mierzymy też wierność.

Do wiadomości: żaden klocek nie ma tu zgodności 50%. Średnia to 34% z premią za powtórzenie i 33% bez niej. W 3 losowych zestawach reguła tylko szkodzi.

## Przewidywanie i wynik

| Zapisane przed pomiarem | Wynik |
|---|---|
| C1–C4 przejdą | tak |
| C7 jest zagrożone | nie przeszło, i to wyraźnie |
| T1–T3 nie przejdą | T2 i T3 nie przeszły. **Co do T1 pomyliliśmy się:** przeszło, choć na samej granicy |
| O C5, C6, C8, T0 i T4 nic nie zapisaliśmy | C5 nie przeszło, pozostałe przeszły |

## Dodatkowe porównania

Nie zmieniają ocen. Przy każdej wierności podajemy, ile szkody i rozbieżności zostało.

| Jaki wzór dostało 80 klocków | Ciągi: wierność | Zostało | Zwykły tekst: wierność | Zostało |
|---|---:|---:|---:|---:|
| **Jedna wspólna reguła** | 95% | 0,19 / 0,27 | 7% | 0,07 / 0,43 |
| Reguła z osobnymi liczbami dla każdego klocka | 92% | 0,53 / 0,45 | 35% | 0,03 / 0,30 |
| Te osobne liczby losowo zamienione między klockami | 84% | 1,00 / 0,84 | 19% | 0,05 / 0,38 |
| Prawdziwe wzory modelu losowo zamienione między klockami | 66% | 2,25 / 1,83 | 22% | 0,17 / 0,37 |
| Reguła bez premii za powtórzenie | 8% | 5,98 / 4,95 | −17% | 0,18 / 0,55 |

- **Klocki nie patrzą jednakowo.** Gdy zamienimy między nimi prawdziwe wzory, na ciągach znika tylko 66% rozbieżności. Gdyby wszystkie wzory były takie same, zamiana niczego by nie zmieniła.
- **Na ciągach osobne liczby wypadają trochę gorzej niż wspólne**, o 3 punkty. Dobieraliśmy je do każdego klocka z osobna, a wspólne wybraliśmy po próbach w modelu. To kolejny znak, że dobry wynik razem nie mówi, jak dobrze opisany jest pojedynczy klocek.
- **Na zwykłym tekście osobne liczby pomagają**, o 28 punktów (23–33), ale 35% to nadal za mało. Możliwe, że brakuje czegoś w samej postaci reguły. Nie wiemy tego na pewno, bo osobnych liczb nie próbowaliśmy w modelu przed pomiarem.
- **Mocniejsza połowa, klocki 1–40:** naprawa 92% (szkoda spada z 3,38 do 0,28 nata), wierność 92% (rozbieżność z 2,75 do 0,22).

## Gdzie klocki patrzą inaczej niż reguła

Sprawdziliśmy to po pomiarze końcowym, na 16 ciągach i 16 fragmentach **roboczych**. To wskazówka, a nie wynik według kryteriów.

| Dokąd idzie uwaga | Ciągi: reguła | Ciągi: klocki, średnio | Tekst: reguła | Tekst: klocki, średnio |
|---|---:|---:|---:|---:|
| Słowo po wcześniejszym wystąpieniu | 33% | 32% | 6% | 7% |
| Początek tekstu | 46% | 13% | 43% | 18% |
| Pozostałe miejsca | 21% | 55% | 50% | 76% |

- **W ważne miejsce klocki patrzą średnio tak samo mocno jak reguła**, ale każdy inaczej: na ciągach od 15% do 92%. Może to tłumaczyć, dlaczego razem wychodzi dobrze, a osobno nie. Tego wyjaśnienia nie sprawdzaliśmy.
- **Resztę uwagi klocki kładą gdzie indziej niż reguła.** Reguła odkłada ją głównie na początek tekstu. Klocki rozkładają ją po pozostałych miejscach. Każdy z 80 patrzy na początek słabiej niż reguła.

## Bity: model się nie zmienił

**B1 przeszło ✅.** Program AIM z opisem i bez niego dał te same bity na **112 ze 112** tekstów końcowych, czyli w 50,7 miliona porównanych liczb. Program obejmuje użycia warstw od 2 do 43, a nie cały model. Wzór w AIM jest identyczny ze wzorem z NumPy. Opis dokłada do programu ten wzór i 80 miar zgodności, a niczego nie podmienia.

## Ograniczenia

- Reguła opisuje tylko, **gdzie** klocki patrzą, a nie co przekazują.
- Klocki wybraliśmy za to, że patrzą na słowo po wcześniejszym wystąpieniu. Samo trafienie w to miejsce nie jest odkryciem.
- Wyłączenie 80 klocków zabiera połowę zysku. Skąd bierze się reszta, ta runda nie sprawdza.
- Na ciągach działają tylko dwie z trzech liczb, początek i zgodne miejsce. Zwykły tekst nie przeszedł, więc nie można mówić, że klocki mają trzy wspólne liczby.
- Zgodne miejsce dostało liczbę 10, najmniejszą, jaką sprawdzaliśmy. Tak samo jest w 48 z 80 zestawów osobnych liczb. Mniejsza mogłaby pasować lepiej.
- C5 i losowe zestawy z C1 policzyliśmy na 16 z 64 ciągów, a na zwykłym tekście na 16 z 48 fragmentów.
- Zbadaliśmy tylko angielską Wikipedię i losowe ciągi. Liczyliśmy w chmurze na 4 rdzeniach CPU. Laptopa nie sprawdzano.
- Pomiar końcowy przerwał się raz, bo minął limit 2 godzin na jedno uruchomienie. Wznowiliśmy go z tymi samymi liczbami i tekstami. Gotowe wyniki zostały bez zmian, a od nowa policzył się tylko jeden niedokończony przebieg. Podsumowanie zrobiliśmy dopiero po zakończeniu całości.

## Co dalej

Na tych tekstach niczego już nie dobieramy. Są dwie drogi:

1. **Zakończyć Nanbeige tutaj** i przed pobraniem wag zapisać przewidywanie dla K2 Horizon 3.7B, osobno dla każdego pytania: czy powtarzanie jest rozłożone na wiele klocków, czy jedna reguła zastąpi je razem na ciągach, czy ten sam wzór zadziała w losowych głowicach i do ilu klocków pasuje osobno. **Tę drogę polecam**, bo sprawdza, czy wynik powtarza się w innym modelu. W LFM3 mały obwód odpowiadał za 39% zysku, więc jeden model nie wystarcza do przewidywania. Pobranie wag K2 wymaga osobnej zgody.
2. **Poszukać lepszej reguły dla zwykłego tekstu** na Nanbeige, z nowymi kryteriami i nowymi tekstami.

## Powtórzenie

`MODEL` i `WIKI` jak w [pierwszej rundzie](WYNIKI-NANBEIGE.md), a `nan` to jej katalog ze średnimi. Potrzeba 16 GB pamięci, około 13 GB dysku na program AIM i około 5 godzin na 4 rdzeniach.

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
