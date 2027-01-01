# Raport: kilka wyjść w zwykłym `net`, etap 1

Gałąź `claude/net-wyjscia`, od `main` = `e7fd640`.
Opis dla użytkownika: [Kilka wyjść](../../docs/onnx-net-23.md#kilka-wyjść).
Kryteria zapisane przed próbami końcowymi: [KRYTERIA.md](KRYTERIA.md).

## Wniosek

Działa. Sieć ONNX z jednym wejściem i od 1 do 256 wyjść zamienia się na zwykły program `net`. AIM porównuje każde
wyjście osobno, co do bitu. Przy jednym wyjściu jest jedna zmiana, zlecona
po etapie 1: AIM odrzuca [sieć z `if`, która dawała inne bity](#poprawiony-błąd-przy-jednym-wyjściu).

```
net glowy(x: [f32; 1, 330]) -> ([f32; 1, 13], [f32; 1, 15]) {
    ...
    return (zamiar, obiekt)
}
```

## Wyniki względem kryteriów

Linux, Python 3.13, ONNX 1.24, ONNX Runtime 1.32, o ile nie zaznaczono inaczej.

| Kryterium | Wynik |
|---|---|
| 1. Obecne testy | Cały zestaw: 3246 testów, 1 błąd, ten sam co na `main`. To `test_atomic_overwrite_read_only_target_and_source_protection`: próby szły z konta root, które może pisać do plików tylko do odczytu. Lista zmienionych testów jest niżej. |
| 2. Jedno wyjście jak w `main` | Brak różnic poza dozwolonym wyjątkiem, także po poprawce dla jednego wyjścia. `zgodnosc.py` porównał m.in. 5662 wyniki poleceń (kody, komunikaty, raporty, pliki) i 3354 sztuczne sieci: 0 różnic. W testach `net` są 2 różnice na 1494 przypadki, obie w jedynym teście ze zmienionym wynikiem. Pozostałe różnice (65, 6 i 24) dotyczą sieci z liczbą wyjść inną niż jeden. |
| 3. Losowe sieci | 6000 sieci: 4915 przyjętych, 1085 odrzuconych. Każda przyjęta daje te same bity na wszystkich wyjściach dla 240 danych, po kolejności i po nazwie. Wykryto wszystkie 4087 celowych uszkodzeń. Powody odmów są niżej. |
| 4. Kształty z laboratorium | Trzy sztuczne sieci o podanych kształtach działają, trzecia z `--dim`. Prawdziwych sieci tu nie było. |
| 5. Różnice | Wykryte: zmiana tylko w ostatnim wyjściu, zamiana dwóch wyjść o tym samym kształcie. Wyjście stałe mimo zależności od danych daje „nierozstrzygnięte" z nazwą. |
| 6. Zamienione nazwy | Wykryte: dwie, trzy w kółko, nazwy z kropkami i nazwy takie same po poprawieniu. Przy jednym wyjściu zasada nigdy nie działa. |
| 7. Wyjście użyte dalej | Działa, także wewnątrz `fn`. |
| 8. Pozostałe połączenia | Działają `if`, różne typy, wyjście niezależne, `--names`, `--flat`, `--cases`. Waga drugiego wyjścia jest policzona w raporcie. |
| 9. Odmowy | Każda ma test. Każda zepsuta sieć najpierw przechodzi niezepsuta. |
| 10. Czas i pamięć | Bez widocznej zmiany, tabela niżej. |

## Zmienione testy

Oczekiwany wynik zmienił się tylko w jednym teście: `test_net_convert.py`,
`test_input_and_output_cannot_be_silently_discarded`. Część o drugim wejściu jest bez zmian. Część o drugim wyjściu
sprawdza teraz, że oba wyjścia zostają w programie.

W pozostałych zmienił się tylko sposób wywołania wewnętrznych funkcji, bo `Net` ma pole `outputs` zamiast `output`,
a funkcje porównania dostają listę wyjść:

- `test_net_memory25.py`: `test_pin_output…`, `test_retained_input…`, `test_scalar_input…`,
  `test_shared_activation…`, `test_unused_input…`,
- `test_net_build.py`: `test_constant_and_shared_weight`, `test_digest_and_weight_contract`,
  `test_graph_boundary_and_inlining`,
- `test_net_syntax.py`: `test_graph_weights_and_types`,
- `test_net_if.py`: `test_batches_grow_when_sessions_are_expensive`,
  `test_cost_counts_every_own_sample_only_for_large_copies`,
  `test_kept_results_do_not_hold_the_memory_of_a_session`.

## Losowe sieci

`losowe.py 6000 6000`, na końcowym kodzie. Wcześniejszy przebieg na innych 6000 sieci, przed poprawkami z przeglądu, też
nie miał błędów (4867 przyjętych).

| Przyjęte według liczby wyjść | 1 | 2 | 3 | 4 i więcej |
|---|---:|---:|---:|---:|
| Sieci | 375 | 1819 | 1306 | 1415 |

697 przyjętych sieci ma wyjście niezależne od wejścia.

| Powód odmowy | Sieci |
|---|---:|
| Wyjście zależne od danych, ale stałe we wszystkich próbach | 392 |
| ONNX Runtime nie zamienia rozmiaru na stałą (`--dim`) | 133 |
| Wyjście zależne tylko od rozmiaru (`--dim`) | 129 |
| NaN lub nieskończoność we wzorcu | 116 |
| Warunek `if` jako wyjście | 105 |
| `Reshape` nie pasuje do podanych wymiarów (`--dim`) | 81 |
| ONNX Runtime inaczej optymalizuje oryginał (`--dim`) | 80 |
| Nieobsługiwane działanie | 49 |

Uszkodzenia, wszystkie wykryte: zamienione nazwy 907, zgubione wyjście 897, zmieniona waga 859, zmienione działanie 761,
zamienione wyniki 663.

## Czy testy pilnują nowych kontroli

`mutacje.py` wyłącza po kolei 53 nowe kontrole. Testy zauważyły każde wyłączenie.

Te same próby dla starszych funkcji: `net-warunek` 101 z 101, `net-dim` 132 z 133. Niewykryta zmiana „osobne nazwy wag
w gałęziach" jest tak samo niewykryta na `main`. Trzy fragmenty w `research/net-warunek/mutacje.py` nie pasowały do
kodu już na `main`. Poprawiłem je.

## Czas i pamięć przy jednym wyjściu

Pomiar na sieci z dużymi wagami, po 8 uruchomień na przemian. Czas to mediana, pamięć to najmniejszy i największy
szczyt.

| Polecenie | `main` | Po zmianie |
|---|---|---|
| `convert` | 4,98 s, 536–600 MiB | 5,01 s, 536–632 MiB |
| `verify` | 1,54 s, 447–496 MiB | 1,53 s, 459–496 MiB |

Przy małej sieci różnic nie widać: `convert` 0,27 s i 99 MiB, `verify` 0,25 s i 97 MiB przed zmianą i po niej.
To sieci bez `if`. Pomiar zrobiono przed poprawkami z przeglądu, które dodają porównanie tylko dla sieci z `if`.

Sieci z `if` i jednym wyjściem, bez `--dim`, mierzone po tych poprawkach. Całe polecenia, mediana z 5 uruchomień,
a w ostatnim wierszu z 3:

| Sieć | `verify`, `main` | `verify`, teraz | `convert`, `main` | `convert`, teraz |
|---|---|---|---|---|
| Jeden duży `if`, waga 64 MiB | 3,64 s | 4,36 s | 8,39 s | 9,02 s |
| 40 warunków, waga 4 MiB | 3,14 s | 3,32 s | 3,38 s | 3,56 s |
| 200 małych warunków | 1,18 s | 1,30 s | 1,20 s | 1,31 s |

Dodatkowy czas to porównanie obu sieci po optymalizacji. Szczyt pamięci jest w granicach rozrzutu: 484, 182 i 130 MiB
albo mniej dla `verify` i 555, 178 i 133 MiB dla `convert`.

## Niezależny przegląd kodu

Osobny agent szukał sieci, którą AIM przyjmie, choć aplikacja dostanie inne liczby. Sprawdził też 12 800 własnych
losowych sieci i 22 446 poleceń dla jednego wyjścia na starym i nowym kodzie, bez różnic. Robił to na `0aa7f67`, czyli
przed poprawkami z tej listy.

- **Błędne przyjęcie, poprawione.** W gałęzi `if` na f16 ONNX Runtime dopisuje własną nazwę i nie
  sprawdza, czy jest wolna. Gdy program ma tensor o tej nazwie, wynik dla wejść powyżej 1000 był inny, a 16 prób tego nie
  widziało. AIM porównuje teraz obie sieci po optymalizacji i odmawia.
- **Wyjścia zamienione razem z kształtami** dawały kod 2. Teraz dają kod 1 i `swapped_ports`.
- **Różnica w działaniu, która dotarła do wyjścia w późniejszej próbie,** nie podawała nazwy wyjścia. Teraz podaje.
- **Mylący powód odmowy** dla rozmiaru wagi podanego jako wyjście przy `--dim`. Komunikat jest teraz dokładny.
- **Bardzo długa lista w `return`** była czytana powoli. Teraz czytanie kończy się po 256 nazwach.
- **Opis `inspect`** sugerował, że można podać oryginalny plik ONNX z kilkoma wyjściami. Poprawiony.

## Poprawiony błąd przy jednym wyjściu

Pierwszy błąd z listy wyżej jest też w `main` dla sieci z jednym wyjściem i `if`, bez `--dim`. Właściciel zlecił poprawkę
po etapie 1, więc ta sama kontrola działa teraz także tutaj. To jedyne celowe odstępstwo od zasady „jedno wyjście bez zmian".
Zgodne sieci dają te same pliki, raporty i komunikaty co w `main`.

- Sieć z przeglądu jest odrzucana z kodem 2, w `convert` i w `verify`. Test sprawdza ją z jednym i z dwoma wyjściami.
- `jeden_if.py 3000 1000`: 2804 sieci przyjęte, każda z tymi samymi bitami na 60 danych od 0,1 do 30 000. 196 odmów
  ma dawne powody: wynik stały we wszystkich próbach 112, NaN lub nieskończoność 82, NaN w warunku 2. Nowa kontrola nie
  odrzuciła żadnej sieci.
- `zgodnosc.py` i cały zestaw testów uruchomiono ponownie, z wynikami jak w tabeli na początku.

## Czego nie sprawdzono

- Trzech prawdziwych sieci z laboratorium.
- Windows sprawdziły tylko testy na GitHubie, bez losowych sieci i pomiarów.
- macOS, karty graficznej i najstarszych obsługiwanych wersji ONNX i ONNX Runtime.
