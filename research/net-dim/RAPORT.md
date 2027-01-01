# Raport: podawanie długości przy konwersji, `--dim`

Gałąź `claude/net-dim`, od `main` = `66490044`.
Opis dla użytkownika: [Sieć dla dowolnej długości](../../docs/onnx-net-23.md#sieć-dla-dowolnej-długości).
Kryteria zapisane przed próbami końcowymi: [KRYTERIA.md](KRYTERIA.md).

## Wniosek

Działa. Plik ONNX zapisany dla dowolnej długości zamienia się na zwykły program `net` dla jednej
długości, zgodny co do bitu z oryginałem z wpisaną długością. Język AIM się nie zmienił.

```sh
aim convert model.onnx --dim seq_len=32 -o siec.aim
aim verify siec.aim --against model.onnx --dim seq_len=32
```

## Co jest porównywane

**O** to nietknięty plik, **A** to O z wpisanymi wymiarami wejścia, **B** to A po policzeniu tego, co
zależy tylko od rozmiarów, **C** to program AIM.

| Para | Kontrola | Różnica oznacza |
|---|---|---|
| C i B | dotychczasowe `structure` i `compare`, bez zmian | kod 1 |
| B i A | budowa, osobny kod w `origin.py`, bez danych z przygotowania | kod 2 |
| C i A | wynik z optymalizacją, a bez niej także wyniki pośrednie i policzone stałe | kod 1 |
| C i O bez optymalizacji | wynik | kod 1 |
| C i O z optymalizacją | wynik | nic, raport podaje różnicę |

**Nietknięty plik w zwykłym użyciu może dać inne ostatnie bity niż program.** ONNX Runtime nie zna
wtedy długości i inaczej łączy działania. Typowa różnica to 1,2e-7 względnie. W losowych sieciach
mediana wynosi około 2e-7, ale dla wyników bliskich zera zdarzyło się względnie 0,6 przy
różnicy bezwzględnej 6e-8. Dlatego `ok` nie zależy od tej różnicy, a raport zawsze ją podaje.

## Wyniki względem kryteriów

Linux, Python 3.13, ONNX 1.24, ONNX Runtime 1.29, o ile nie zaznaczono inaczej.

| Kryterium | Wynik |
|---|---|
| Sztuczne sieci 1–9, po co najmniej 3 długości, w tym 1 | spełnione, `tests/test_net_dims.py` |
| Losowe sieci, co najmniej 1000 | 3000 sieci z ziaren 0–2999, także z `if`: 2969 zgodnych co do bitu, 31 odmów, 0 błędów |
| Losowe uszkodzenia B albo B i C | 2802, wszystkie wykryte |
| Celowe błędy 1–6 | wszystkie wykryte, testy `Differences` i `DeliberateFaults` |
| Wyłączanie kontroli po kolei | 99 zmian, wszystkie wykryte przez testy |
| Sześć pułapek jako testy | spełnione |
| Zgodność wstecz | 40 624 przypadki, zero różnic poza dopisanym zdaniem o dynamicznym wejściu |
| Przykłady `net` przez zwykłe polecenia | 24 polecenia, te same kody, raporty i pliki |
| Pamięć i czas bez `--dim` | bez zmian, tabela niżej |
| Cały zestaw testów AIM | 3147 testów w 337 plikach. Nie przechodzą te same dwa pliki co na `main`: `test_persistence` (wymaga konta innego niż root) i `test_roadmap_propose` (ONNX Runtime kończy proces) |
| Najstarsze wersje (Python 3.12, ONNX 1.17, ONNX Runtime 1.20) | 389 testów `net` przechodzi, 2 pominięte. 800 losowych sieci: 790 zgodnych, 10 odmów z tego samego powodu |
| Niezależny przegląd | zero fałszywych „zgodne”, potwierdzone uwagi poprawione, opis niżej |

Każda odmowa w losowych sieciach ma ten sam powód: różnica tylko po optymalizacji. ONNX Runtime nie
zamienia na stałą działania `Size` ani porównań `<=` i `>=` sprzed opsetu 16. Oryginał z wpisaną
długością zostaje wtedy z dodatkowymi działaniami i jest łączony inaczej niż program. Bez optymalizacji
bity są te same. AIM takiej różnicy nie przyjmuje i mówi o tym wprost.

### Pamięć i czas bez `--dim`

Szczyt pamięci procesu. Duży model ma 64 MiB wag. Mediana z 24 (`verify`) i 8 (`convert`) uruchomień
dla dużego oraz 9 dla małego. Czas dużego modelu to mediana z 3 uruchomień na przemian.

| Polecenie | Pamięć przed | Pamięć po | Czas przed | Czas po |
|---|---:|---:|---:|---:|
| mały `convert` | 96 MiB | 96 MiB | 0,30 s | 0,29 s |
| mały `verify` | 94 MiB | 94 MiB | 0,29 s | 0,30 s |
| duży `convert` | 557 MiB | 534 MiB | 6,28 s | 6,66 s |
| duży `verify` | 474 MiB | 466 MiB | 2,00 s | 2,12 s |

Pojedyncze pomiary dużego modelu różnią się o 30–90 MiB i 0,1–1 s, więc różnice w tabeli to rozrzut.
Z `--dim` szczyt jest taki sam jak dla tej samej sieci ze stałym wymiarem (635 MiB w próbie z 50
dużymi wynikami pośrednimi), a czas dłuższy, 11,1 s zamiast 7,9 s, bo porównań jest więcej.

## Co znalazł przegląd

Przegląd robiła osobna sesja, która dostała kod bez wniosków autora. Uwagi dotyczyły commita `8f6550f`.

| Uwaga | Stan |
|---|---|
| `Conv` ze zbyt krótkim przesunięciem, potrzebny tylko dla rozmiaru, omijał zwykłą kontrolę i mógł zakończyć cały proces | poprawione, kontrole obejmują każde działanie oryginału |
| Zły typ argumentu kończył się śladem Pythona | poprawione, zwykła odmowa z kodem 2 |
| Pojedyncza liczba zamiast listy wymiarów w `Reshape` kończyła się śladem Pythona | poprawione |
| `<=` i `>=` sprzed opsetu 16 zawsze odrzucane | poprawione, także dla ONNX 1.17 |
| Porównanie z oryginałem brało dwa razy więcej pamięci niż potrzeba | poprawione, 1154 → 635 MiB w tej samej próbie |
| Wymiar o nazwie takiej jak własny numer (`x:0`) nie dawał się podać | poprawione |
| `Shape` z końcem równym największej liczbie i64 odrzucany | poprawione |
| Opis znikającego wyniku inny niż tensor dawał niejasny komunikat | poprawione |

Po poprawkach generator uszkodzonych sieci z przeglądu dał 1101 sieci bez awarii i bez fałszywego
„zgodne”. Same poprawki nie przeszły drugiego niezależnego przeglądu.

## Decyzje

- Działań na samych stałych AIM nie usuwa i nie zastępuje. Liczy je tylko jako argument działania
  zależnego od rozmiaru, na przykład `-1` zapisane jako `Neg(1)`.
- Dzielenie liczb całkowitych sprawdzamy przed policzeniem. ONNX Runtime kończy cały proces, gdy dzieli
  najmniejszą liczbę i64 przez -1.
- `Range` z liczbami powyżej 2^53 to odmowa, bo ONNX może źle ustalić jego długość.

## Ograniczenia

- Jeden program to jedna długość. Kilka wejść lub wyjść, `Slice`, `Split` i `Pad` na danych, pętle i
  `Shape` w gałęzi `if` nadal dają odmowę.
- `f16`: sieci z tabelą położeń z `Sin` lub `Cos` są zwykle odrzucane. ONNX Runtime pomija część
  zaokrągleń między działaniami i gotowa tabela ma inne bity.
- Sieć z `Size` bywa odrzucana z powodu optymalizacji, jak wyżej.

## Czego nie sprawdzono

- Modeli z prawdziwych programów uczących. Nic nie było pobierane, wszystkie sieci są sztuczne.
- Windows i macOS oraz innych procesorów niż x86_64.
- Wyników oryginału na kilku wątkach. Raport i dokumentacja mówią, że mogą się różnić.
- Wag bliskich 2 GiB.

## Powtórzenie

```sh
git worktree add --detach ../aim-przed 66490044
python research/net-dim/losowe.py 3000
python research/net-dim/mutacje.py
python research/net-dim/wstecz.py ../aim-przed .
python research/ram-kompilacja/zgodnosc.py ../aim-przed .
```

Ostatni skrypt wypisze jako różnice także dopisane zdanie o `--dim` i nowy plik testów.
Wynik 0 różnic jest z kopii, która to zdanie pomija. `wstecz.py` czyta `/proc`, więc działa tylko na Linuksie.
