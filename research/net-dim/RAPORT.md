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
| C i A po optymalizacji | cała sieć zapisana przez ONNX Runtime: działania, atrybuty, połączenia, bajty wag | kod 2 |
| C i A | wynik z optymalizacją, a bez niej także wyniki pośrednie i policzone stałe | kod 1, a tylko po optymalizacji kod 2 |
| C i O bez optymalizacji | wynik | kod 1 |
| C i O z optymalizacją | wynik | nic, raport podaje różnicę |

**Nietknięty plik w zwykłym użyciu może dać inne ostatnie bity niż program.** ONNX Runtime nie zna
wtedy długości i inaczej łączy działania. Typowa różnica to 1,2e-7 względnie. W losowych sieciach
mediana wynosi około 1e-6, ale dla wyników bliskich zera zdarzyło się względnie 0,67.
Dlatego `ok` nie zależy od tej różnicy, a raport zawsze ją podaje.

## Wyniki względem kryteriów

Linux, Python 3.13, ONNX 1.24, ONNX Runtime 1.29, commit `7130753`, o ile nie zaznaczono inaczej.

| Kryterium | Wynik |
|---|---|
| Sztuczne sieci 1–9, po co najmniej 3 długości, w tym 1 | spełnione, `tests/test_net_dims.py` |
| Losowe sieci, co najmniej 1000 | 6000 sieci z ziaren 0–5999: 4418 przyjętych, 1582 odmowy, 0 błędów. Opis niżej |
| Losowe uszkodzenia B albo B i C | 3997, wszystkie wykryte |
| Celowe błędy 1–6 | wszystkie wykryte, testy `Differences` i `DeliberateFaults` |
| Wyłączanie kontroli po kolei | 134 zmiany, wszystkie wykryte przez testy |
| Sześć pułapek jako testy | spełnione |
| Zgodność wstecz | 40 624 przypadki, zero różnic poza dopisanym zdaniem o dynamicznym wejściu i nowym komunikatem, gdy zmienny wymiar ma program |
| Przykłady `net` przez zwykłe polecenia | 24 polecenia, te same kody, raporty i pliki |
| Pamięć i czas bez `--dim` | bez zmian, tabela niżej |
| Cały zestaw testów AIM | 3170 testów w 337 plikach. Nie przechodzą te same dwa pliki co na `main`: `test_persistence` (wymaga konta innego niż root) i `test_roadmap_propose` (ONNX Runtime kończy proces) |
| Najstarsze wersje (Python 3.12, ONNX 1.17, ONNX Runtime 1.20) | 410 testów `net` przechodzi, 2 pominięte. 2000 losowych sieci: 1507 przyjętych, 493 odmowy, 0 błędów |
| Najnowszy ONNX Runtime 1.32 (Python 3.13, ONNX 1.24) | 412 testów `net` przechodzi. 2000 losowych sieci: 1466 przyjętych, 534 odmowy, 0 błędów |
| Windows, Python 3.14, ONNX Runtime 1.32 | sprawdzone commity `f7757ef`, `3cb89f4` i `0a64e66`, opis niżej. Później zmieniło się tylko jedno zdanie komunikatu |
| Niezależny przegląd | w pierwszej rundzie zero fałszywych „zgodne”, w drugiej znalezione i poprawione, opis niżej. Poprawki z trzeciej rundy sprawdziła osobna sesja na Windows |

### Gdy ONNX Runtime optymalizuje oryginał inaczej niż program

Do commita `f7757ef` AIM odmawiał tylko wtedy, gdy różnicę po optymalizacji pokazała któraś z 16 prób. To był
błąd: część sieci przechodziła z opisem „te same bity”, a na innych danych dawała inne. Znamy trzy przyczyny:

1. ONNX Runtime nie zamienia działania na stałą, na przykład `Size` albo `<=` i `>=` sprzed opsetu 16.
2. Zamienia wszystko, ale na inne liczby. `(1/n)*t` przekształca najpierw w `t/n`. W tabeli położeń zmienia to
   ostatni bit, a przy liczbach całkowitych nawet całą wartość, na przykład 2 zamiast 0.
3. Zamienia wszystko na te same liczby, ale o krok później niż w programie. Dalsze działania łączą się wtedy w
   innej kolejności albo ONNX Runtime kończy optymalizację wcześniej.

Teraz decydują same sieci, a nie próby. ONNX Runtime zapisuje A i C po optymalizacji, a AIM porównuje je w
całości. Różnica to odmowa z kodem 2 i nazwą działania. Jeśli liczby różnią się już bez optymalizacji, zostaje
kod 1 ze wskazaniem miejsca, jak dotąd.

W 6000 losowych sieci było 940 takich odmów. W 353 różnicę widziały też zwykłe próby. W 46 pokazały ją dopiero
dodatkowe wejścia, więc commit `f7757ef` przyjąłby te sieci. W pozostałych 541 żadne wejście nie dało
innych bitów, ale sieci po optymalizacji naprawdę się różnią i nic nie dowodzi zgodności. Następne 372 odmowy to
sieci, które liczą NaN lub nieskończoność w próbie, a 270 to sieci z kształtem niepasującym do długości. Udział odmów nie mówi nic o prawdziwych modelach, bo generator
celowo często używa takich wzorców.

Każdą z 4418 przyjętych sieci `losowe.py` uruchamia na 205 własnych wejściach w zwykłych sesjach. Porównuje też
postać po optymalizacji własnym kodem, niezależnym od `origin.py`. Bity i postać zawsze były te same. Sieci typu
transformer z 4, 12 i 24 warstwami, maską i kształtami liczonymi z wejścia są przyjmowane.

### Pamięć i czas bez `--dim`

Szczyt pamięci procesu. Duży model ma 64 MiB wag. Mediana z 24 (`verify`) i 8 (`convert`) uruchomień
dla dużego oraz 9 dla małego. Czas dużego modelu to mediana z 3 uruchomień na przemian.

| Polecenie | Pamięć przed | Pamięć po | Czas przed | Czas po |
|---|---:|---:|---:|---:|
| mały `convert` | 96 MiB | 96 MiB | 0,30 s | 0,29 s |
| mały `verify` | 94 MiB | 94 MiB | 0,29 s | 0,30 s |
| duży `convert` | 557 MiB | 534 MiB | 6,28 s | 6,66 s |
| duży `verify` | 474 MiB | 466 MiB | 2,00 s | 2,12 s |

Tabela pochodzi z pierwszej rundy. Na `7130753` po 3 uruchomienia dały ten sam obraz: pamięć w granicach 40 MiB,
czas w granicach 0,5 s.

Pojedyncze pomiary dużego modelu różnią się o 30–90 MiB i 0,1–1 s, więc różnice w tabeli to rozrzut.
Z `--dim` szczyt jest taki sam jak dla tej samej sieci ze stałym wymiarem (635 MiB w próbie z 50
dużymi wynikami pośrednimi), a czas dłuższy, 10,4 s zamiast 6,8 s, bo porównań jest więcej.

## Co znalazł przegląd

Przegląd robiła osobna sesja, która dostała kod bez wniosków autora. Uwagi dotyczyły commita `8f6550f`.

| Uwaga | Stan |
|---|---|
| `Conv` ze zbyt krótkim przesunięciem, potrzebny tylko dla rozmiaru, omijał zwykłą kontrolę i mógł zakończyć cały proces | poprawione, kontrole obejmują każde działanie oryginału |
| Zły typ argumentu kończył się śladem Pythona | poprawione, zwykła odmowa z kodem 2 |
| Pojedyncza liczba zamiast listy wymiarów w `Reshape` kończyła się śladem Pythona | poprawione |
| `<=` i `>=` sprzed opsetu 16 zawsze odrzucane z błędnym powodem | AIM ustala już ich wymiary. W drugiej rundzie doszła odmowa z prawdziwym powodem, opis wyżej |
| Porównanie z oryginałem brało dwa razy więcej pamięci niż potrzeba | poprawione, 1154 → 635 MiB w tej samej próbie |
| Wymiar o nazwie takiej jak własny numer (`x:0`) nie dawał się podać | poprawione |
| `Shape` z końcem równym największej liczbie i64 odrzucany | poprawione |
| Opis znikającego wyniku inny niż tensor dawał niejasny komunikat | poprawione |

Po poprawkach generator uszkodzonych sieci z przeglądu dał 1101 sieci bez awarii i bez fałszywego
„zgodne”.

### Druga runda

Sprawdzenie commita `f7757ef` na Windows (Python 3.14, ONNX 1.24, ONNX Runtime 1.32), także przez osobną sesję:
3159 testów AIM i 32 testy dokumentacji przechodzą, 300 losowych sieci bez błędów, około 12 500 uruchomień z
uszkodzonymi działaniami bez śladów Pythona, 4191 poleceń bez `--dim` bez różnic poza dopisanym zdaniem,
29 ręcznych podmian B i C odrzuconych. Znalezione uwagi:

| Uwaga | Stan |
|---|---|
| Fałszywe „te same bity”, gdy ONNX Runtime nie zamienia rozmiaru na stałą, a próby tego nie widzą | poprawione, opis wyżej |
| Gałąź `if` z wynikiem bez opisu typu odrzucana tylko z `--dim` | poprawione |
| Komunikat o danych, gdy rozmiar przechodzi przez działanie spoza listy, np. `ReduceMax` | poprawione, podaje nazwę działania |
| Podpowiedź o `--dim`, gdy zmienny wymiar ma program, a nie oryginał | poprawione |

Same poprawki sprawdziły jeszcze dwie osobne sesje, druga z nich dwa razy:

| Commit | Co znalazł przegląd | Stan |
|---|---|---|
| `f0c2740` | trzy rodzaje przyjętych sieci z innymi bitami, choć ONNX Runtime zamienił wszystkie rozmiary na stałe | poprawione, porównujemy całe sieci po optymalizacji |
| `f0c2740` | niesłuszna odmowa, gdy rozmiar jest czytany z wyniku `if`, i zła nazwa działania w komunikacie | poprawione |
| `e005313` | przyjęta sieć z innym wynikiem, gdy ONNX Runtime policzył inaczej kształt w `Reshape` | poprawione, kształt mierzymy w zapisanej sieci |
| `e005313` | niesłuszna odmowa przy pominiętych wartościach domyślnych w gałęzi `if` | poprawione |
| `91428a1` | żadnej przyjętej sieci z innymi bitami, ponad 6000 przyjętych sieci z kilku generatorów | |
| `91428a1` | dwie niesłuszne odmowy: waga utworzona w gałęzi `if` oraz sieć działająca tylko dla danych z `--cases` | poprawione w `f15fb48` |

### Trzecia runda

Sprawdzenie commita `3cb89f4` na Windows (Python 3.14, ONNX 1.24, ONNX Runtime 1.32) przez tę samą osobną
sesję: 3179 testów AIM i 32 testy dokumentacji przechodzą, 300 losowych sieci bez błędów, 1626 przyjętych sieci
z osobnego generatora bez różnic bitów, każda na 240 wejściach. 978 zmienionych sieci z równym skrótem bez
pomyłek. Nie zostają pliki tymczasowe. 1858 poleceń bez `--dim` bez różnic poza dopisaną podpowiedzią.
Znalezione uwagi:

| Uwaga | Stan |
|---|---|
| Niesłuszna odmowa przy `if` i `Reshape`, bo ONNX Runtime tak samo nazywa wynik w gałęzi i poza nią | poprawione, kopia do pomiaru ma w gałęziach własne nazwy |
| Zajęta nazwa dodatkowego wyniku w kopii do pomiaru | poprawione |
| Nieudany pomiar opisany jako błąd oryginału, ze ścieżką tymczasową | poprawione. Bez pomiaru wystarcza też równość sieci tak, jak są zapisane |
| Nieprawdziwe zdanie przy kodzie 1, gdy pierwsza różnica dotyczy nietkniętego pliku | poprawione w dwóch krokach. Komunikat mówi tylko, co zmierzono: w zwykłym użyciu te same bity co oryginał z wymiarami, a bez optymalizacji inne niż nietknięty plik. W sieciach `f16` odstaje wtedy program, a oba oryginały dają to samo |

`losowe.py` tworzy teraz także sieci z `if` i `Reshape`: `f16` oraz `f32` ze splotami. Na 250 takich sieciach
commit `3cb89f4` niesłusznie odrzucał 130 z 131 sieci `f16` i 59 ze 119 sieci `f32`. Teraz przyjmuje wszystkie,
bez różnic bitów.

Ta sama osobna sesja sprawdziła potem na Windows poprawiony commit `0a64e66`: 3182 testy AIM i 32 testy
dokumentacji przechodzą, 300 losowych sieci bez błędów (226 przyjętych). Z 95 niesłusznie odrzucanych sieci
92 są przyjęte z tymi samymi bitami na 240 wejściach, a 3 mają odmowę z prawdziwym powodem. Osobny generator
dał około 2670 przyjętych sieci bez różnic bitów, każda na 220–240 wejściach. Nie zostają pliki tymczasowe.

## Decyzje

- Działań na samych stałych AIM nie usuwa i nie zastępuje. Liczy je tylko jako argument działania
  zależnego od rozmiaru, na przykład `-1` zapisane jako `Neg(1)`.
- Dzielenie liczb całkowitych sprawdzamy przed policzeniem. ONNX Runtime kończy cały proces, gdy dzieli
  najmniejszą liczbę i64 przez -1.
- `Range` z liczbami powyżej 2^53 to odmowa, bo ONNX może źle ustalić jego długość.

## Ograniczenia

- Jeden program to jedna długość. Kilka wejść lub wyjść, `Slice`, `Split` i `Pad` na danych, pętle i
  `Shape` w gałęzi `if` nadal dają odmowę.
- `f16`: sieci z tabelą położeń z `Sin` lub `Cos` są zwykle odrzucane. ONNX Runtime liczy ją w `f32` i
  pomija część zaokrągleń, więc gotowa tabela ma inne bity. Odrzucane są też zwykle maski z `Where`.
- Sieci, w których policzona stała zależy od `Size`, są prawie zawsze odrzucane, podobnie `<=` i `>=` na
  rozmiarach sprzed opsetu 16. Wiele z nich dałoby te same bity, ale próby tego nie dowodzą.
- Odrzucana bywa tabela położeń z `(1/n)*t`. Przy `t/n` ten problem nie występuje.
- ONNX Runtime 1.20 przerywa cały proces przy otwieraniu niektórych oryginałów z `(1/n)*t`. Dzieje się to także
  bez AIM.

## Możliwe późniejsze ulepszenie

Przed liczeniem skrótu można policzyć działania, które mają same stałe wejścia. Ubyłoby wtedy ostrożnych odmów,
na przykład dla masek z `Where` w `f16` i z `<=` sprzed opsetu 16. Dziś ONNX Runtime zostawia takie działania
w sieci, a AIM widzi w tym różnicę.

## Czego nie sprawdzono

- Modeli z prawdziwych programów uczących. Nic nie było pobierane, wszystkie sieci są sztuczne.
- macOS i innych procesorów niż x86_64.
- Wyników oryginału na kilku wątkach. Raport i dokumentacja mówią, że mogą się różnić.
- Wag bliskich 2 GiB.

## Powtórzenie

```sh
git worktree add --detach ../aim-przed 66490044
python research/net-dim/losowe.py 6000
python research/net-dim/mutacje.py
python research/net-dim/wstecz.py ../aim-przed .
python research/ram-kompilacja/zgodnosc.py ../aim-przed .
```

Ostatni skrypt wypisze jako różnice także dopisane zdanie o `--dim` i nowy plik testów.
Wynik 0 różnic jest z kopii, która to zdanie pomija. `wstecz.py` czyta `/proc`, więc działa tylko na Linuksie.
