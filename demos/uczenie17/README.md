# Kto wystawił dokument?

[Wyniki niezależnej próby](WYNIKI.md) · [Poprzednie ćwiczenie AIM 15.0](../lekcje/README.md) · [Kod czytnika](reader.py) · [Wygenerowany program AIM](model/issuer.aim)

To eksperyment do planu rozwoju języka. Sprawdza, czy z kilku zgód można zbudować mały model, który odróżnia wystawcę faktury od jej odbiorcy. **Używaj go wyłącznie do podglądu.** W niezależnej próbie dwukrotnie pomylił „Alfa Druk-Serwis” z „Alfa Druk”. Program niczego nie księguje, nie przenosi dokumentów i nie uczy się z własnych odpowiedzi.

## Zacznij od czterech fikcyjnych lekcji

Uruchom polecenia w katalogu repozytorium z aktywnym środowiskiem Pythona dla AIM. Do ćwiczenia wystarczą zwykłe zależności projektu i procesor CPU. Praca odbywa się lokalnie.

```sh
python -X utf8 demos/uczenie17/pracownia.py --confirm-demo
```

Opcja `--confirm-demo` w tym ćwiczeniu oznacza zgodę na cztery [fikcyjne lekcje](pracownia.py) i dwa wycofania. Przyjrzyj się zdaniu „Faktura od Alfy Druk za kalendarze”.

1. Po dwóch zgodach na nazwę „Alfa Druk” program nadal pyta o wystawcę.
2. Trzecia odrębna notatka włącza propozycję `ALFA`. Zobaczysz dosłowny cytat „Alfy Druk” z nowego zdania i jego zakres bajtów UTF-8. Pierwszy bajt należy do cytatu, ostatnia granica jest wyłączna.
3. Dla „Dokument dla Alfa Druk” zobaczysz pytanie, bo wskazano odbiorcę.
4. Czwarta lekcja celowo łączy tę samą nazwę z `BETA`. Sprzeczność blokuje podpowiedź nawet przy trzech głosach na `ALFA`.
5. Cofnięcie czwartej zgody przywraca `ALFA`. Po cofnięciu trzeciej pozostają dwie zgody i program znowu pyta.

## Dodaj własne przykłady

```sh
python -X utf8 demos/uczenie17/pracownia.py
```

Nazwij projekt i wybierz **2. Dodaj lekcję**. Wpisz kolejno notatkę, dokładny cytat z dwóch słów i symbol firmy. Po sprawdzeniu podglądu wpisz `TAK`. Każda inna odpowiedź pomija lekcję.

| Notatka | Cytat | Symbol |
|---|---|---|
| Otrzymaliśmy dokument Gamma Biuro | Gamma Biuro | BETA |
| Faktura od Gamma Biuro | Gamma Biuro | BETA |
| Dostawca to Gamma Biuro | Gamma Biuro | BETA |

Wybierz **1. Zapytaj** i wpisz „Wystawca: Gamma Biuro.”. Zobaczysz propozycję `BETA`. Teraz wybierz **3. Cofnij zgodę**, wpisz numer lekcji i potwierdź przez `TAK`. Zadaj to samo pytanie. Model ponownie potrzebuje potwierdzenia wystawcy. Opcja **0. Koniec** zamyka notes.

- Zgoda dotyczy powiązania cytatu z symbolem. Sam fakt, że nazwa pojawiła się w przelewie dla klienta, nie czyni z niego dostawcy.
- Cytat musi wystąpić dokładnie raz jako pełne słowa. Rozróżniane są dwa symbole firm i maksymalnie osiem nazw. Zmiana numeru dokumentu w tej samej notatce nie daje dodatkowego głosu.
- W pamięci pozostają skróty wzorców, identyfikatory zgód, znormalizowane nazwy i symbole. Ukończenie sesji usuwa notes. Cofnięcie zgody przebudowuje model przed kolejnym zapytaniem. Wcześniej wyeksportowane kopie i raporty pozostają u posiadacza plików.
- Używaj fikcyjnych notatek. Tekst wpisany w terminalu może pozostać w jego historii przewijania. Kod zgody służy powiązaniu lekcji z podglądem, projektem i wersją notesu. Nie uwierzytelnia człowieka.

## Co rzeczywiście wykonują wagi?

Python znajduje cytat i opisuje kontekst według ręcznie zapisanych reguł językowych. Uwzględnia niektóre polskie odmiany, zwroty typu „wystawca” i „nabywca”, część negacji i sygnały niepewności. Nie wszystkie konstrukcje rozpoznaje poprawnie.

W trakcie kompilacji każde powiązanie nazwy z symbolem potrzebuje co najmniej trzech różnych potwierdzeń i żadnego sprzecznego. Kod nazwy wynika z porządku alfabetycznego. Na przykład w notesie z jedną nazwą „Gamma Biuro” ma ona kod `1`, lecz potwierdzone lekcje mogą nadać jej wynik `2`.

Program AIM zapisuje zatwierdzone powiązania i warunki decyzji w [SafeTensors](model/issuer.safetensors) i [ONNX](model/issuer.onnx). Otrzymuje cztery bajty opisujące dowody. Za każdym razem oba formaty muszą zwrócić identyczne dane i status.

| Bajt | Znaczenie |
|---|---|
| `phrase` | Kod nazwy z [wykazu](model/vocab.json), `0` przy braku dopasowania lub kolizji form |
| `role` | `0` brak roli, `1` wystawca, `2` źródło dokumentu, `3` nadanie, `4` nagłówek, `5` odbiorca |
| `risk` | `0` bez wykrytego problemu, pozostałe wartości blokują propozycję |
| `hits` | Liczba kandydatów po wyłączeniu jawnych odbiorców, `2` oznacza co najmniej dwóch |

Poniższe polecenia korzystają z gotowego modelu z 20 publicznych zgód. W pierwszym przypadku wystawca daje wynik `[1]`, czyli `ALFA`. W drugim odbiorca daje `[0]`, czyli `ASK`. Wynik `[2]` oznacza `BETA`. Surowe bajty pomijają analizę notatki.

```sh
python aim.py run demos/uczenie17/model/issuer.onnx --bytes 1 1 0 1 --rows-json
python aim.py run demos/uczenie17/model/issuer.safetensors --bytes 1 5 0 0 --rows-json
```

## Odtwórz pomiar

W skrypcie `ocena.py` opcja `--confirm-demo` zatwierdza jedynie 20 cytatów „Alfa Druk” i „Beta Papier” w [jawnych notatkach uczących](../lekcje/train.jsonl). Odpowiedzi ze sprawdzianu nie zasilają notesu. Podaj nową nazwę katalogu dla `--export` i nową nazwę pliku dla `--out`. Możesz pominąć obie opcje, jeśli wystarczy podsumowanie w terminalu.

```sh
python -X utf8 demos/uczenie17/ocena.py --confirm-demo --export moje-wagi
python -X utf8 demos/uczenie17/ocena.py --confirm-demo --input demos/uczenie17/proby/antigravity.jsonl demos/uczenie17/proby/claude.jsonl --details --out wynik.json
python -m unittest demos.uczenie17.test_uczenie17
```

**Regresja.** Reguły przygotowano po obejrzeniu 95 znanych zdań. Wynik na nich pokazuje zachowanie na starych przypadkach. Do sprawdzenia nowych sformułowań służy [osobny pomiar 124 przykładów](WYNIKI.md).

| Wariant na 95 znanych notatkach | Trafny wybór | Błędny wybór | Potrzebne pytanie | Zbędne pytanie |
|---|---:|---:|---:|---:|
| Katalog N0 | 0 | 0 | 56 | 39 |
| Słownik pełnych zdań | 0 | 0 | 56 | 39 |
| Kandydat AIM 15.0, N1 | 19 | 10 | 46 | 20 |
| Prototyp z potwierdzonymi cytatami | 37 | 0 | 56 | 2 |

W dwóch znanych notatkach zabrakło jednoznacznego sygnału roli. Pierwsza zawierała nazwę i wzmiankę o wizytówkach, druga dotyczyła reklamacji.

**Własne dane.** Utwórz plik UTF-8 z jednym obiektem JSON na wiersz. Zanim uruchomisz skrypt, zdecyduj, kiedy poprawnym wynikiem jest pytanie. Podaj plik po `--input`. Czytnik otrzyma wyłącznie pole `text`.

```jsonl
{"text":"Rachunek wystawiła Alfa Druk.","expected":"ALFA","group":"wystawca"}
{"text":"Nabywca Beta Papier.","expected":"ASK","group":"odbiorca"}
```

Raport `regression` dotyczy znanych 95 zdań. `evaluation.raw` liczy wszystkie dodatkowe wiersze. `evaluation.unique` odrzuca powtórki szablonów liczbowych w kolejności nauki, regresji i podanych plików. `excluded` zawiera numery plików i wierszy liczone od jedynki. To filtr tekstowy, więc podobne znaczeniowo parafrazy mogą pozostać w zbiorze. Opcja `--details` włącza pełną treść notatek, cytaty i decyzje do raportu lub wydruku.

`passes_numeric_check` wymaga co najmniej 25% mniej pytań niż N0, mniej pytań niż słownik oraz braku nowych błędnych wyborów wobec N0. Wynik nie uruchamia automatycznego wdrożenia. Sprawdzenie 1280 kombinacji cech w obu formatach dotyczy decyzji po rozpoznaniu tekstu. Nie wykryje pomyłki czytnika przy wyznaczaniu granicy nazwy.

[Manifest](freeze.json) zawiera skróty SHA-256 źródeł eksperymentu oraz poprzednich danych po zamianie końców wierszy CRLF na LF. Skrót manifestu w chwili zamrożenia to `85eb45fb83b15898b3c2df4de0bc6999a2d454585d6b9d8c0c8cb95d5985ebea`. Później zmieniły się w nim tylko [nazwy modułów](../../docs/nazwy-modulow.md#zamrożone-próby) i skróty trzech plików, które ich używają. Testy osobno sprawdzają skróty nowych prób i odtwarzają również dwie znane pomyłki. Zmiana reguł wymaga kolejnej wersji eksperymentu oraz nowych, niezależnych zdań.
