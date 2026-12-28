# AIM 21.2 · Zmień instrukcję zwrotu i cofnij lekcję

Wrzutnię przeniesiono pod bramę ogrodu. Asystent zna już słowo „książkę”. Zmianę miejsca zapisz w źródle, a wyuczoną odmianę zostaw w prywatnej pamięci.

| Co chcesz poprawić | Polecenie | Co zmieni się po potwierdzeniu |
|---|---|---|
| Forma „książkę” | `form` | Pole rzecz otrzyma wartość ksiazka |
| Pytanie „dokąd zanieść” | `learn` | Asystent wybierze cel gdzie |
| Nowe miejsce i data obowiązywania | `add-source` | Zmieni się aktywna wersja tabeli i dowód w odpowiedzi |

## 1. Pracuj na kopii

Skopiuj folder [zwroty21](../demos/zwroty21) pod nazwą `moje-zwroty`. Wykonuj polecenia z katalogu zawierającego kopię. W czystym projekcie zapytaj o książkę po zamknięciu.

```sh
aim assistant ask moje-zwroty/zwroty.aim "Gdzie oddać książkę po zamknięciu?" --scope rynek --day 2027-01-15
aim assistant form moje-zwroty/zwroty.aim "książkę" --field rzecz --value ksiazka
```

W pierwszej odpowiedzi asystent poprosi o wskazanie przedmiotu. Drugie polecenie pokaże proponowaną lekcję. Sprawdź pole i wartość. Jeśli się zgadzają, powtórz polecenie `form` z dopiskiem `--confirm KOD`, zastępując KOD bieżącym polem `token`. Ponów pytanie. Powinna pojawić się instrukcja o wrzutni przy wejściu.

Osobno możesz nauczyć asystenta innego sposobu pytania o miejsce.

```sh
aim assistant learn moje-zwroty/zwroty.aim "dokąd zanieść" --intent gdzie
```

Na potrzeby kolejnych kroków pozostaw ten dodatkowy podgląd bez potwierdzenia. Dzięki temu ostatnią zapisaną lekcją będzie odmiana „książkę”.

## 2. Przygotuj pełną tabelę

Utwórz osobną kopię `moje-zwroty/instrukcje.json` pod nazwą `styczen.json` obok katalogu `moje-zwroty`. W kopii odszukaj wpis I3. Zmień jego dwa pola, zachowując wszystkie pozostałe wpisy. Zapisz plik w UTF-8.

```json
{
  "start": "2027-01-15",
  "value": "Filia Rynek. Wrzutnia działa przy bramie ogrodu."
}
```

Ten fragment pokazuje tylko zmieniane pola. Zastępujesz pełną wersję dokumentu. Jeśli potrzebujesz odpowiedzi także dla wcześniejszych dat, zachowaj poprzedni wpis z końcem obowiązywania 2027-01-14 i nadaj nowemu osobny identyfikator. W uproszczonym ćwiczeniu 14 stycznia zabraknie potwierdzonej instrukcji.

## 3. Sprawdź podgląd i zatwierdź wersję

```sh
aim assistant add-source moje-zwroty/zwroty.aim instrukcje --file styczen.json --rank 5 --days 7
```

Identyfikator `instrukcje` już istnieje, więc polecenie proponuje zamianę. Obejrzyj `previous`, `source`, `changes` oraz listę `rows`. W przykładzie zmienia się wyłącznie I3, a ranga pozostaje równa 5. Parametr `--days` określa okres ważności weryfikacji dokumentu. Daty `start` i `end` wyznaczają obowiązywanie konkretnego wpisu. Kontrola ważności dokumentu i data pytania są niezależne.

Jeśli podgląd jest prawidłowy, powtórz wywołanie z jego kodem.

```sh
aim assistant add-source moje-zwroty/zwroty.aim instrukcje --file styczen.json --rank 5 --days 7 --confirm KOD
aim check moje-zwroty/zwroty.aim
aim assistant ask moje-zwroty/zwroty.aim "Gdzie oddać książkę po zamknięciu?" --scope rynek --day 2027-01-15 --json
```

Po zapisie sprawdź `saved` oraz dowody R3 i I3. I3 powinien zawierać nowy cytat i skrót. AIM kopiuje dokument pod nazwą zależną od jego zawartości i podmienia manifest. Pierwotny plik pozostaje dostępny. Zmiana pliku po podglądzie unieważnia kod. Wtedy wykonaj nowy podgląd.

## 4. Cofnij tylko lekcję

```sh
aim assistant history moje-zwroty/zwroty.aim
aim assistant undo moje-zwroty/zwroty.aim
```

Po sprawdzeniu podglądu ponów `undo` z `--confirm KOD`. Słowo „książkę” będzie znów wymagało wyboru. Wskaż „książka”, a instrukcja o bramie ogrodu pozostanie aktualna. Aby usunąć konkretną lekcję, użyj `aim assistant forget moje-zwroty/zwroty.aim "książkę"` i zatwierdź jej własny podgląd.

Przywrócenie pierwotnego dokumentu wymaga oddzielnej operacji `add-source` z tym samym identyfikatorem i plikiem `moje-zwroty/instrukcje.json`. Jeśli udostępniasz asystenta w pliku HTML, wygeneruj go ponownie po aktualizacji dokumentów.

Testy całego ćwiczenia uruchomisz w katalogu repozytorium poleceniem `python -m unittest discover -s tests -p test_replace22.py`.
