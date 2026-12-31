# Porównaj dwie oferty abonamentu

Ile może kosztować router, żeby zmiana oferty nadal się opłacała?
[Program AIM](../examples/offers/porownaj.aim) porównuje łączny koszt obecnej
i nowej oferty w tym samym okresie. Opłata za aktywację i router dotyczą
wyłącznie nowej oferty. Ceny w przykładzie są fikcyjne. Przyjmujemy stałe
miesięczne stawki, jeden router i brak innych opłat, rabatów czy kar.

## 1. Wypróbuj formularz

Po [instalacji](cli.md) użyj `aim` albo `python aim.py` z katalogu repozytorium.
W formularzu podaj wszystkie kwoty w **całkowitych groszach**.

```sh
aim offers --values '{"current":7900,"proposed":6900,"months":24,"activation":4900,"router":null,"monthly":1}' --why
```

| Pole | Znaczenie | Zakres |
|---|---|---|
| `current` | Obecna stawka miesięczna | 0–65 535 gr |
| `proposed` | Nowa stawka miesięczna | 0–65 535 gr |
| `months` | Liczba pełnych miesięcy | 1–255 |
| `activation` | Jednorazowa opłata za aktywację | 0–65 535 gr |
| `router` | Kwota za router | 0–16 383 gr, może być nieznana |
| `monthly` | Jak nalicza się kwotę za router | 0 jednorazowo, 1 miesięcznie, może być nieznane |

`null` lub pominięcie pola oznacza brak informacji. Użyj `0` przy potwierdzonym
braku opłaty. Program dopyta o brakującą stawkę, czas lub aktywację.
Dla dwóch ostatnich pól potrafi przejść po wszystkich dozwolonych wartościach.

Wynik `SPLIT` oznacza tu dwa przedziały. W ciągu 24 miesięcy obecna oferta
kosztuje 1896 zł, a nowa przed opłatami za router 1705 zł. Za router po
7,95 zł miesięcznie zapłacisz jeszcze 190,80 zł, więc nowa kosztuje
1895,80 zł. Przy 7,96 zł miesięcznie kosztuje już 1896,04 zł.
Wynik możesz sprawdzić, zastępując `null` najpierw przez `795`, potem `796`.

Jeśli powłoka zmienia cudzysłowy, zapisz obiekt JSON jako `dane.json`
w UTF-8 i użyj `aim offers --values @dane.json --why`.

## 2. Przeprowadź lokalną rozmowę

Rozmowa jest eksperymentalna. Rozpoznaje jawne zwroty, kwoty i jednostki.
Jedno wywołanie CLI to jedna sesja. Każde `--ask` dodaje kolejną wypowiedź.

```sh
aim offers --ask "Dzisiaj płacę 79 zł miesięcznie. W nowej ofercie jest 89 zł miesięcznie przez 24 miesiące i 49 zł aktywacji. Nie wiem, ile za router." --ask "Poprawka, w nowej jest 69 zł, a router płatny co miesiąc." --ask "Nie wiem, zostaw oba warianty."
```

1. **SURE.** Przy stawce 89 zł nowa oferta kosztuje co najmniej 2185 zł.
   Obecna jest tańsza o co najmniej 289 zł. Cena routera nie zmieni wyboru.
2. **SPLIT.** Po poprawce do 69 zł i wskazaniu płatności miesięcznej pojawia
   się granica 7,95 zł i 7,96 zł. Stary próg lub wcześniejsze zalecenie tracą
   ważność po zmianie danych.
3. **Pozostawienie wariantów.** Polecenie „Nie wiem” zachowuje oba przedziały
   w bieżącym porównaniu. Gdy bez ceny i sposobu płatności potrzebne byłoby
   pytanie `ASK`, program potrafi wyświetlić wariant jednorazowy i miesięczny
   obok siebie z wynikiem `VARIANTS`.

Możesz łączyć formularz z rozmową, na przykład przez
`aim offers --values @dane.json --ask "Router 7,95 zł" --ask "Dlaczego?"`.
Dla kwoty w rozmowie wymagana jest jednostka `zł`, `PLN` lub `gr`.
Dozwolone są m.in. „Aktywacja 49 zł”, „Bez opłaty aktywacyjnej”,
„Przez 24 miesiące”, „Router bezpłatny”, „Router jednorazowo” i
„Router 7,95 zł miesięcznie”. Zwroty „Pokaż źródło” i „Dlaczego?”
pomagają sprawdzić wynik.

`CONFLICT` oznacza sprzeczne wartości. Wpisz jednoznaczną korektę,
np. „Poprawka, router 796 gr”. Nieznany fragment lub zła jednostka powodują
`REFUSE` dla całej wypowiedzi. W obu przypadkach zachowane zostają ostatnie
zaakceptowane dane. „Wyczyść” usuwa je razem z oczekującym importem i wcześniejszymi
turami z raportu CLI. Nie usuwa tekstu polecenia z historii powłoki.

## 3. Wczytaj dane z zewnętrznego tekstu

Plik `oferty.txt` w UTF-8 może zawierać dane obu ofert. Użyj jednego wiersza
na pole. Etykiety są identyczne jak w formularzu, a kwoty też podaje się
w groszach. Każda etykieta powinna wystąpić najwyżej raz.

```text
current: 7900
proposed: 6900
months: 24
activation: 4900
monthly: 1
```

```sh
aim offers --document oferty.txt --json
aim offers --document oferty.txt --ask "Potwierdzam" --why
```

Pierwsze wywołanie zwraca `REVIEW`. Sprawdź propozycje `pending` i cytaty
`pending_evidence`. Drugie wczytuje plik ponownie i zatwierdza jego bieżącą
treść. Upewnij się, że plik nie zmienił się pomiędzy wywołaniami.
Tekst „Potwierdzam”, „Wyczyść” albo „Poprawka” wewnątrz pliku nie może
uruchomić polecenia. Wiersze bez znanych etykiet nie stają się polami.
Wklejając dane w aplikacji Pythona, użyj `document(text)` lub
`ask(text, origin="external")`. Pochodzenie nadaje aplikacja.

## 4. Sprawdź wynik i pochodzenie

`--json` zwraca ostatnią odpowiedź i wcześniejsze tury w `turns`.
Wartości w `values` są przeliczone na jednostki formularza. W `evidence`
zobaczysz rolę pola, pochodzenie, identyfikator dokumentu, skrót wersji, cytat,
wiersz i przedział bajtów UTF-8 `[start,end)`. Dowód rozmowy wskazuje oryginalną
wypowiedź. Przy `--document` dotyczy oryginalnych bajtów pliku. Przy `--values`
dotyczy znormalizowanej postaci formularza, po jednym wierszu na podaną liczbę.

`report` zawiera [rozstrzygnięcie braków](braki.md). Wybór 0 oznacza ofertę
obecną, 1 nową. `choices` zachowuje wspólne remisy, `why.ties` podaje opłaty
dające dokładnie równy koszt. Różnice `why.difference_min` i
`why.difference_max` to koszt nowej oferty pomniejszony o koszt obecnej.
Wartość ujemna oznacza oszczędność. `alternatives` zawiera zwięzłe porównanie
wariantów. Gdy dane są kompletne, `why.decide` podaje też wynik `aim why`.

```python
from aim_lang.records.offers import Offers, verify_fact

session = Offers(backend="safetensors")
line = "Płacę 79 zł. Nowa 69 zł przez 24 miesiące i 49 zł aktywacji."
answer = session.ask(line)
proof = answer["evidence"]["current"]
verify_fact(proof, line, field="current", value=7900, origin="user", document="user-1")
print(session.ask("Router płatny co miesiąc.")["report"]["threshold"])  # 796
print(session.ask("Router 795 gr")["why"]["difference_min"])           # -20
session.clear()
```

`Offers().form(dict)` zastępuje cały formularz. `ask` aktualizuje tylko pola
z rozpoznanej wypowiedzi. Dane pozostają w pamięci sesji. Zmiana żadnego
pola nie aktualizuje wag.

Domyślnie CLI porównuje dwa wykonania, ONNX i SafeTensors. Możesz wybrać
`--backend onnx` lub `--backend safetensors`. Reguła wyboru i obie kwoty
pochodzą z modeli AIM. Dla kosztu każdej z ofert kompilator zawęża `check`
do jej numeru. Python rozpoznaje wypowiedzi, rejestruje dowody, porównuje
wyniki i formatuje komunikat. Sesja SafeTensors działa bez ONNX Runtime.

[Testy](../tests/test_offers.py) uruchom poleceniem
`python -m unittest tests.test_offers tests.test_resolve`. Obejmują m.in.
zgodność formularza i rozmowy, granicę jednego grosza, remisy, ponowne
przeliczenie po korekcie, odrzucanie sprzeczności oraz tekst ze znakami CRLF.
