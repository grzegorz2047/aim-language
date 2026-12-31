# Raport: warunek `if` w programie `net`

Prototyp na gałęzi `claude/net-warunek`, od `main` = `4662387`. Bez PR, scalania i wydania.
Projekt i uzasadnienie składni: [PROJEKT.md](PROJEKT.md).

## Wniosek

Warto. Jedna sieć w jednym pliku wybiera drogę sama, a niewybrana gałąź nic nie liczy. Wszystkie
wymagane kontrole udało się utrzymać bez osłabiania obecnych. Programy bez `if` dają te same bajty,
decyzje i komunikaty. Przed wydaniem zostają sprawy z listy na końcu.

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
   zakończenia pozostaje 0, bo struktura, wagi i osobno policzone wyniki są zgodne.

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

## Sprawdzone

Kod z commita `786b835`, Linux, Python 3.13, ONNX 1.24, ONNX Runtime 1.29, o ile nie zaznaczono inaczej.

| Kontrola | Wynik |
|---|---|
| Pełny zestaw testów | 3058 testów, w tym 55 nowych. Nie przechodzą tylko 2 pliki, te same co na czystym `main` |
| Nowe testy na najstarszych wersjach (ONNX 1.17, ONNX Runtime 1.20, Python 3.12) | przechodzą |
| Programy bez `if`, stary kod kontra nowy | 40 044 przypadki, 0 różnic w bajtach, decyzjach i komunikatach |
| Wyłączanie nowych kontroli po kolei (`mutacje.py`) | 65 z 65 zauważonych przez testy |
| Losowe sieci z `if` kontra program bez `if` (`losowe.py`, dwa zestawy) | 3000 sieci, 18 000 przebiegów, 0 różnic |
| Losowe uszkodzenia tych sieci | 36 000, z tego 173 nic nie zmieniały, a wszystkie pozostałe wykryto lub odrzucono |
| RAM bez `if`, 6 poleceń przy 64 MiB wag | `verify` 4 MiB mniej, pozostałe 0,1–0,2 MiB więcej na 276–515 MiB |

Te 0,1–0,2 MiB to sam większy kod: tyle samo przybywa zaraz po jego wczytaniu, przed pracą z siecią.

Dwa pliki, które nie przechodzą także na `main`: `test_persistence` wymaga konta innego niż root,
a w `test_roadmap_propose` ONNX Runtime przerywa pracę na pustej paczce danych. Pozostałe 11 testów
z tego drugiego pliku przechodzi.

Na Windowsie (Python 3.14, ONNX Runtime 1.32) inna sesja sprawdziła wcześniejszy commit `7f1455d`:
51 nowych testów i 49 testów pamięci i limitów przeszło, pokaz dał zgodność 200 z 200. Późniejszych
poprawek na Windowsie nie sprawdzono.

### Przegląd nastawiony na obalenie kontroli

Osobny agent nie znalazł sposobu na fałszywe „zgodne” ani na obejście kontroli budowy grafu.
Odtworzył za to sześć innych błędów. Wszystkie są poprawione, a testy je obejmują:

1. `verify` odrzucał poprawną sieć, gdy gałąź używała stałej z głównego grafu.
2. To samo działo się przy liczbach f16 i kilku działaniach w gałęzi. W obu przypadkach graf
   pomocniczy zaokrąglał inaczej niż prawdziwa gałąź.
3. Uszkodzona nazwa gałęzi w pliku ONNX kończyła się surowym błędem Pythona zamiast odmową.
4. Mały plik z wieloma `if` mógł zająć w `verify` ogromną ilość pamięci. Teraz jest limit.
5. „Górna granica” szczytu aktywacji była za niska, bo ONNX Runtime trzyma argumenty do końca `If`.
6. `convert` odrzucał cudze modele z samym opisem tekstowym przy `If`.

## Rozmiar

W `aim_lang` przybyło 883 wierszy, ubyło 69. Z tego 207 to nowy plik `branches.py`, a najwięcej
z reszty trafiło do `verify.py`. Testy mają 906 wierszy.

## Czego nie sprawdzono

- Prawdziwych modeli i danych oraz GPU. Sieci były małe i sztuczne.
- Trafności. Pokaz dowodzi, że wybór działa, a nie że wcześniejsza odpowiedź jest dobra.
- Cudzych plików ONNX z `If`, na przykład z PyTorch. Wiele z nich ma stałe w gałęziach lub inny
  zapis warunku i dostanie odmowę.
- Innych procesorów, na przykład ARM. `verify` wymaga, żeby graf pomocniczy dał co do bitu to samo
  co prawdziwa gałąź. Inne zaokrąglenia oznaczałyby niepotrzebną odmowę, a nie fałszywe „zgodne”.
- Zgłoszenia microsoft/onnxruntime#32131. Wagi używane tylko w gałęzi mają własne testy na
  wszystkich poziomach optymalizacji.

## Przed PR

1. **Decyzja: czy brak pokrycia ma być błędem.** Dziś `verify` bez żadnej próby w jednej gałęzi pisze
   „Brak pełnego pokrycia”, ale kończy się kodem 0. Skrypt CI tego nie zauważy. Propozycja: zostawić
   0 domyślnie i dodać opcję, na przykład `--require-branches`, która wtedy daje kod 2. JSON już dziś
   ma pole `branches_complete`.
2. **Pamięć `verify` przy dużych sieciach z `if`.** Każda gałąź ma własne kopie wag, a wszystkie sesje
   działają naraz. Limit to 1 GiB kopii i 256 warunków. Tuż pod limitem proces zajął 2,5 GB. Większe
   sieci dostają odmowę, także w `convert`. Docelowo gałęzie trzeba liczyć po kolei.
3. **Cudze modele.** Zdecydować, czy przyjmować stałe w gałęziach i inne warunki. Bez tego `convert`
   przyda się głównie do plików zbudowanych przez AIM.
4. **Dokumentacja języka** i opis składni po polsku i angielsku. Teraz jest tylko ten katalog.
5. **Windows i Python 3.10–3.12** na ostatecznym kodzie, w CI.
6. Osobna zgoda na PR. `main` prowadzi Codex.
