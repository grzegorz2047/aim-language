# Raport: warunek `if` w programie `net`

Gałąź `claude/net-warunek`, od `main` = `4662387`, z dołączonym `main` = `f90c553`.
Opis dla użytkownika: [Warunek if](../../docs/onnx-net-23.md#warunek-if).
Projekt i uzasadnienie składni: [PROJEKT.md](PROJEKT.md).

## Wniosek

Warto. Jedna sieć w jednym pliku wybiera drogę sama, a niewybrana gałąź nic nie liczy. Wszystkie
wymagane kontrole udało się utrzymać bez osłabiania obecnych. Programy bez `if` dają te same bajty,
decyzje i komunikaty. Ograniczenia są na końcu.

## Co działa

```
let wynik = if pewnosc > prog { szybki } else { reszta(stan, a, b, g) }
```

| Polecenie | Stan |
|---|---|
| `check`, `build`, `run`, `inspect` | działa, także z `.safetensors` |
| `verify` | działa, podaje liczbę prób w każdej gałęzi |
| `convert` | działa dla zapisu „porównanie, a zaraz po nim `If`” |

- Porównania `>` `>=` `<` `<=` `==`. Obie gałęzie dają ten sam typ i wymiary.
- W gałęzi wolno używać `let`, funkcji `fn`, fragmentów `graph` i wcześniejszych nazw. Kilka `if`
  jeden po drugim też działa.
- Wagi zostają poza gałęziami. Próg to waga albo `vector_f32`.

## Co odmawia

`if` w `if`, `if` w `fn`, stała w gałęzi, liczba wprost w warunku, warunek złożony (na przykład
„i”, „lub”), brak `else`, `If` z warunkiem innym niż porównanie tuż przed nim, kilka wyników `If`.
`convert` nie wydziela funkcji `fn` w programie z `if`, więc odmawia `--names` i `--names-template`.
Każda odmowa ma własny komunikat.

## Jak działa `verify` z `if`

1. **Struktura.** Porównuje działania, atrybuty, wagi i źródła argumentów, także w obu gałęziach.
   Zmiana wagi użytej tylko w `else` jest wykrywana, choćby każda próba szła w `then`.
2. **Liczby.** Dla każdej próby liczy warunek, obie gałęzie i koniec niezmienionej sieci. Kopia
   diagnostyczna ma znacznik wybranej gałęzi, bo dwie gałęzie mogą dać te same liczby.
3. **Pokrycie.** Pisze, ile prób weszło w każdą gałąź. Zero to „Brak pełnego pokrycia”. Kod
   zakończenia pozostaje 0, bo struktura, wagi i osobno policzone wyniki są zgodne. Z opcją
   `--require-branches` brak próby daje kod 2. Różnica między sieciami zawsze daje kod 1.

NaN („to nie liczba”) w warunku:

- `verify` zatrzymuje się z komunikatem, także gdy NaN powstał w środku sieci.
- `run` zachowuje zasadę ONNX. Każde porównanie z NaN jest fałszywe, więc sieć idzie w `else`.

`verify` liczy na siłę też gałąź, której sieć nie wybrała. Taka gałąź może wtedy na przykład dzielić
przez zero. Raport liczy to osobno i nie traktuje jako błędu. Jeśli jednak oba modele dadzą wtedy
różne wyniki, `verify` to zgłosi.

## Pokaz

[`pokaz/siec.aim`](pokaz/siec.aim) to sztuczna sieć: 2 bloki i szybka odpowiedź, a gdy pewność
nie przekracza 0,5, kolejne 22 bloki. Wynik skryptu `pokaz.py`:

```
Python 3.13.18, ONNX Runtime 1.29.0, 1 wątek, x86_64
Działania: główne 17, w then 1, w else 113
Pliki ONNX: siec 42722 B, krotka 36106 B, pelna 41791 B

Zgodność co do bitu z osobnymi programami, pełna optymalizacja: 200 z 200 wejść (krótka ścieżka 147, pełna 53)
verify z sobą samym: struktura True, liczby True, próby [(4, 4)], pełne pokrycie True

Czas w ms. 10 serii, każda z nowymi sesjami i po 500 uruchomień na przemian. Mediana z serii [najmniejsza, największa]:
  ścieżka krótka: sieć z if 0.125 [0.086, 0.164], osobny program 0.120 [0.084, 0.159], różnica 0.004 [0.002, 0.007]
  ścieżka pełna: sieć z if 1.574 [0.856, 1.593], osobny program 1.531 [0.834, 1.548], różnica 0.041 [0.021, 0.046]

Profil ONNX Runtime, działania uruchomione w jednym przebiegu:
  krótka, optymalizacja wyłączona: główne 16, then 1, else 0, mnożenia macierzy 5
  krótka, optymalizacja pełna: główne 12, then 1, else 0, mnożenia macierzy 3
  pełna, optymalizacja wyłączona: główne 16, then 0, else 113, mnożenia macierzy 50
  pełna, optymalizacja pełna: główne 12, then 0, else 69, mnożenia macierzy 26
```

Najważniejsze są zera w profilu: na krótkiej ścieżce żadne ze 113 działań `else` nie ruszyło.
Krótka ścieżka jest 10–13 razy szybsza od pełnej.

Sam `if` kosztuje niewiele, ale nie zero. Trzy uruchomienia pokazu na Linuksie, różnica względem
osobnego programu:

| Ścieżka | Mediany różnicy | Rozrzut pojedynczych serii |
|---|---|---|
| krótka | 0,002, 0,002 i 0,004 ms | 0,002–0,007 ms |
| pełna | 0,022, 0,021 i 0,041 ms (2,5–2,7%) | 0,020–0,046 ms |

Trzecie uruchomienie, zapisane wyżej, trafiło na zmienną szybkość maszyny. Na obciążonym Windowsie
starsza wersja pomiaru, bez uruchomień na przemian, dała w czterech próbach 0,002–0,009 ms na
krótkiej i 0,03–0,33 ms na pełnej ścieżce (przy około 1,0–1,5 ms). To może być szum, ale nie zostało
to rozstrzygnięte.

## Pamięć `verify`

Dawniej wszystkie sesje działały naraz i każda gałąź miała własne kopie wag. Teraz sesje powstają
jedna po drugiej, więc naraz istnieje najwyżej jedna kopia. Przyrost szczytu pamięci ponad to, co
proces zajmował przed porównaniem, mediana z 5 uruchomień na przemian:

| Sieć | Szczyt dawniej | Szczyt teraz | Czas dawniej | Czas teraz |
|---|---:|---:|---:|---:|
| Jeden `if`, waga 64 MiB w obu gałęziach | 1931 MiB | 270 MiB | 4,74 s | 4,85 s |
| 40 `if`, wspólna waga 4 MiB | 2002 MiB | 57 MiB | 4,62 s | 3,59 s |
| 120 `if`, wspólna waga 1 MiB | 1355 MiB | 59 MiB | 2,37 s | 1,73 s |
| 200 małych `if` | 148 MiB | 38 MiB | 1,12 s | 0,88 s |
| Mały `if`, 20 000 własnych prób | 12 MiB | 32 MiB | 2,05 s | 2,22 s |

Powtórzenie pomiaru. `0e92220` to ostatni commit ze starym sposobem:

```sh
git worktree add --detach ../aim-przed 0e92220
python research/net-warunek/pamiec.py ../aim-przed .
```

Skrypt czyta pamięć z `/proc`, więc działa tylko na Linuksie.

**Kiedy jest wolniej.** Gdy jedna próba daje dziesiątki lub setki megabajtów wyników pośrednich,
16 prób nie mieści się w jednej porcji i sesje powstają wielokrotnie. Zmierzone przypadki:

| Przypadek | Dawniej | Teraz |
|---|---:|---:|
| 290 MiB wyników na próbę, 2 `if` z wagą 60 MiB, 40 własnych prób | 10,6 s i 3,3 GiB | 31,7 s i 1,6 GiB |
| 4000 drobnych wag w każdej gałęzi | 5,9 s i 611 MiB | 12,0 s i 449 MiB |
| Jedna waga użyta 200 razy w gałęzi | 9,1 s i 395 MiB | 14,6 s i 425 MiB |

Tu podano cały szczyt procesu, a każdy przypadek zmierzono raz.

**Złośliwy plik.** Najcięższy zbadany plik tuż pod limitem (130 `if` z wagą 61 MiB) liczył się
5 minut i zajął 509 MiB ponad stan początkowy. Cięższy dostaje odmowę przed utworzeniem sesji.
Limit nie obejmuje czasu tworzenia całej sieci. Dla pliku 2 MB z 50 `if` i tysiącami drobnych wag
przegląd oszacował przed ostatnią poprawką około 25 minut. Sieć bez `if` też potrafi liczyć się tak
długo, więc dla cudzych plików nadal potrzebny jest limit czasu procesu.

## Sprawdzone

Kod z commita `2e02aae`, Linux, Python 3.13, ONNX 1.24, ONNX Runtime 1.29, o ile nie zaznaczono inaczej.

| Kontrola | Wynik |
|---|---|
| Pełny zestaw testów | 3072 testy, w tym 69 nowych. Nie przechodzą tylko 2 pliki, te same co na czystym `main` |
| CI na Windowsie i Ubuntu | przechodzi |
| Testy `net` na najstarszych wersjach (ONNX 1.17, ONNX Runtime 1.20, Python 3.12) | 156, wszystkie przechodzą |
| Programy bez `if`, `main` kontra ta gałąź (`zgodnosc.py`) | 40 044 przypadki, 0 różnic w bajtach, decyzjach i komunikatach |
| `verify` z sesjami po kolei kontra wszystkie naraz (`kolejno.py`) | 2397 par sieci, 11 985 porównań, każde w 3 wielkościach porcji, 0 różnic w raporcie i komunikatach |
| Wyłączanie nowych kontroli po kolei (`mutacje.py`) | 101 ze 101 zauważonych przez testy |
| Losowe sieci z `if` kontra program bez `if` (`losowe.py`, dwa zestawy) | 3000 sieci, 18 000 przebiegów, 0 różnic |
| Losowe uszkodzenia tych sieci | 36 000, z tego 164 nic nie zmieniały, a wszystkie pozostałe wykryto lub odrzucono |
| Przykład z dokumentacji | test wykonuje polecenia i porównuje wypisany tekst |

Porównania `kolejno.py` obejmują NaN, nieskończoność, błędy wykonania, uszkodzone modele oraz
wstrzyknięte błędy budowy sesji i przebiegu.

Dwa pliki, które nie przechodzą także na `main`: `test_persistence` wymaga konta innego niż root,
a w `test_roadmap_propose` ONNX Runtime przerywa pracę na pustej paczce danych. Pozostałe 11 testów
z tego drugiego pliku przechodzi.

Wcześniejszy commit `0e92220` inna sesja sprawdziła na Windowsie z Pythonem 3.14 i ONNX Runtime 1.32.
Przeszło 55 testów `if` i 79 testów pamięci, limitów i dokumentacji. `losowe.py` dał 1500 sieci,
9000 przebiegów i 18 000 uszkodzeń bez niezgodności, a pokaz zgodność 200 z 200. Jej 5 celowych zmian
w kodzie też zostało wykrytych.

### Przeglądy nastawione na obalenie kontroli

Żaden z trzech przeglądów nie znalazł fałszywego „zgodne”, innego wyniku ani dwóch sesji naraz.
Znalazły inne błędy. Wszystkie poniższe są poprawione i mają testy.

Pierwszy przegląd, przed liczeniem gałęzi po kolei:

1. `verify` odrzucał poprawną sieć, gdy gałąź używała stałej z głównego grafu.
2. To samo działo się przy liczbach f16 i kilku działaniach w gałęzi.
3. Uszkodzona nazwa gałęzi kończyła się surowym błędem Pythona zamiast odmową.
4. Mały plik z wieloma `if` mógł zająć w `verify` ogromną ilość pamięci.
5. „Górna granica” szczytu aktywacji była za niska.
6. `convert` odrzucał cudze modele z samym opisem tekstowym przy `If`.

Drugi i trzeci przegląd, po tej zmianie:

1. Gdy oba modele zawodziły w różnych próbach, komunikat podawał późniejszą z nich.
2. Limit liczył małe liczby całkowite według rozmiaru w pliku, do 8 razy za mało.
3. Duże wyniki pośrednie dawały porcje po jednej próbie i nawet 10 razy dłuższy czas.
4. Gałąź z `identity(...)` po własnym `let` gubiła to działanie przy zapisie. `build` i `convert`
   odmawiały. Błąd był w prototypie od początku.
5. Komunikat `--require-branches` nie wspominał o próbach, których wybór zmieniła optymalizacja.
6. Odmowy dla zagnieżdżonego `If` i dla opcji użytej poza `net` podawały mylący powód.

## Rozmiar

W `aim_lang` i `aim.py` przybyło 1048 wierszy, ubyło 76. Z tego 208 to nowy plik `branches.py`,
a najwięcej z reszty trafiło do `verify.py`.

## Czego nie sprawdzono

- Prawdziwych modeli i danych oraz GPU. Sieci były małe i sztuczne.
- Trafności. Pokaz dowodzi, że wybór działa, a nie że wcześniejsza odpowiedź jest dobra.
- Cudzych plików ONNX z `If`, na przykład z PyTorch. Wiele z nich ma stałe w gałęziach lub inny
  zapis warunku i dostanie odmowę.
- Innych procesorów, na przykład ARM. `verify` wymaga, żeby graf pomocniczy dał co do bitu to samo
  co prawdziwa gałąź. Inne zaokrąglenia oznaczałyby niepotrzebną odmowę, a nie fałszywe „zgodne”.
- Zgłoszenia microsoft/onnxruntime#32131. Wagi używane tylko w gałęzi mają własne testy na
  wszystkich poziomach optymalizacji.

## Ograniczenia, które zostają

- **Cudze modele.** `convert` przyjmuje tylko porównanie, a zaraz po nim `If`. Modele z innych
  narzędzi często mają stałe w gałęziach lub warunek złożony i dostają odmowę z powodem.
- **Brak pokrycia domyślnie nie jest błędem.** Kod 2 daje dopiero `--require-branches`.
- **Czas `verify`** przy ogromnych wynikach pośrednich, opisany wyżej. Stałe trzymanie wszystkich
  sesji byłoby szybsze, ale wróciłoby dawne zużycie pamięci.
- **`if` w `if`, w `fn` i w `net multi`** nie jest obsługiwane.
