# AIM 12.0 • Które wiadomości warto sprawdzić?

`aim agree` pokazuje, jak na podstawie kilku potwierdzonych przykładów wyeliminować niepasujące reguły. Możesz prześledzić każdy wybór, odwołać lekcję i wskazać sprzeczne przykłady. Program pracuje na czterech liczbach. Nie czyta poczty, nie łączy się z serwerem i niczego nie wysyła. Wszystkie polecenia w tej instrukcji działają także z `python aim.py` zamiast `aim` w katalogu repozytorium.

## Pierwsze dwie lekcje

Załóżmy, że chcesz oznaczać wybrane wiadomości do przejrzenia. Każdy rekord składa się z czterech liczb w stałej kolejności.

| Pozycja | Co oznacza | Dopuszczalne liczby |
|---|---|---|
| 1 | Nadawca oznaczony lokalnym numerem | 0–5 |
| 2 | Przedział rozmiaru wiadomości, od najmniejszego do największego | 0–11 |
| 3 | Jest załącznik | 0 lub 1 |
| 4 | Wiadomość z weekendu | 0 lub 1 |

W lekcji podajesz jeszcze piątą liczbę. **1** oznacza „oznacz do sprawdzenia”, **0** oznacza „pomiń”. Nie zastępuj nieznanego pola zerem. Nawet wiadomość bez załącznika wymaga podania wszystkich pozostałych liczb.

W poniższym przykładzie oznaczasz wiadomości od nadawcy 3 z plikiem w dni robocze, w przedziałach wielkości 4 i 7. Pytasz następnie o przedział 5 i o innego nadawcę.

```sh
aim agree --learn 3 4 1 0 1 --learn 3 7 1 0 1 --ask 3 5 1 0 --ask 2 6 1 0
```

- **AGREE 1** dla `3 5 1 0`. Wszystkie 200 pozostałych reguł wskazuje „oznacz”. Przyjęliśmy z góry jeden ciągły zakres wielkości. Reguła obejmująca 4 i 7 obejmuje też 5 i 6.
- **ASK** dla `2 6 1 0`. Po 100 reguł wskazuje każdy z dwóch wyborów. Brakuje rozstrzygnięcia, czy ograniczenie nadawcy ma znaczenie.
- Na 288 możliwych wiadomości 4 mają już jednomyślną decyzję, 284 wymagają doprecyzowania. Na końcu otrzymasz propozycję następnego pytania. Wybieramy największą z mniejszych grup głosów, by dowolna odpowiedź wykluczyła możliwie wiele reguł. Remis rozstrzyga kolejność czterech liczb.

Jeżeli potwierdzisz pomijanie niektórych wiadomości, kolejne wyniki mogą zawierać również **AGREE 0**. Poniżej trzecia lekcja ogranicza nadawcę do numeru 3. Sprawdź innego nadawcę.

```sh
aim agree --learn 3 4 1 0 1 --learn 3 7 1 0 1 --learn 2 6 1 0 0 --ask 0 5 1 0
```

## Co robić, gdy zgody brakuje

Gdy wybierzesz 4 i 7, a wykluczysz 5 przy tej samej reszcie danych, żadna reguła z jednym przedziałem nie spełnia wszystkich warunków.

```sh
aim agree --learn 3 4 1 0 1 --learn 3 7 1 0 1 --learn 3 5 1 0 0 --ask 3 5 1 0
```

Wynik **CONFLICT** dotyczy wszystkich 288 możliwości. Sprawdź wskazane w raporcie lekcje 1, 2 i 3. Jeżeli któraś była pomyłką, wycofaj ją. Jeżeli wszystkie były poprawne, być może potrzebujesz rozłącznych przedziałów albo dodatkowej cechy, której cztery liczby nie oddają. Dwa różne maile mogą być dla programu identyczne.

```sh
aim agree --learn 3 4 1 0 1 --learn 3 7 1 0 1 --learn 3 5 1 0 0 --ask 3 5 1 0 --forget 3 --ask 3 5 1 0
```

Pierwsze pytanie daje **CONFLICT**, drugie ponownie **AGREE 1**. Reguły są odtwarzane wyłącznie z pozostałych lekcji. W czasie konfliktu dodawanie lekcji jest zablokowane. Otrzymujesz jeden zestaw sprzecznych lekcji, z którego nie można usunąć żadnego elementu bez usunięcia tej sprzeczności. Mogą istnieć inne sprzeczności. Sprawdź wynik ponownie po każdej korekcie.

`--learn`, `--ask`, `--forget ID` i `--undo` działają w kolejności wpisania w ramach **jednego wywołania**. `--undo` usuwa ostatnią nadal aktywną lekcję. Powtórzenie tej samej lekcji z identyczną etykietą zwraca dotychczasowy numer. Nowa lekcja otrzymuje kolejny numer. Cofnięcie nie przywraca usuniętej lekcji. Program nie tworzy trwałego pliku. Argumenty mogą zostać w historii terminala, dlatego używaj przykładów bez danych osobowych.

## Skontroluj również jednomyślne decyzje

```sh
aim agree --budget 1 --audit-percent 100 --learn 3 4 1 0 1 --ask 3 4 1 0 --ask 3 4 1 0
```

Pierwsze pytanie daje **AUDIT** i wymaga niezależnego sprawdzenia. Drugie daje **AGREE 1** po wyczerpaniu budżetu. Kontrola sama nie tworzy etykiety. Użytkownik może dostarczyć sprawdzoną etykietę przez osobne `--learn`. Jeśli wynik zaprzeczy dotychczasowej regule, program zatrzyma naukę.

- `--budget` określa limit dodatkowych kontroli od 0 do 20. Domyślna wartość to 0.
- `--audit-percent` określa szansę kontroli wśród jednomyślnych odpowiedzi, od 0 do 100 procent. Domyślnie wynosi 10 procent. Losowanie działa jedynie z dostępnym budżetem.
- **ASK** i **CONFLICT** pozostają w mocy bez względu na budżet. Nie zużywają losowych kontroli.
- `--all` pokazuje 288 końcowych stanów bez dodatkowego losowania. `--json` wypisuje również przebieg kroków i numery aktywnych lekcji. Raport pozostaje niezależną kopią. Zawarte w dzienniku wcześniejsze pytania mogą dotyczyć wycofanych lekcji.

Jednomyślność jest warunkowa. [Eksperyment Claude’a](proba-regul-12.md) pokazał błędy również przy zgodnych głosach, kiedy właściwej reguły brakowało w rodzinie. Zgoda reguł nie uprawnia do rzeczywistego przenoszenia ani usuwania poczty.

## Python i AIM

```python
from aim_lang.records.agreement import Agreement

trial = Agreement()
trial.learn((3, 4, 1, 0), 1)
trial.learn((3, 7, 1, 0), 1)
assert trial.ask((3, 5, 1, 0)).value == 1
bad = trial.learn((3, 5, 1, 0), 0)
assert trial.remaining == 0
print([r.id for r in trial.conflict()])
trial.forget(bad)
assert len(trial.inspect()) == 288
print(trial.report()["counts"])
```

[Implementacja](../aim_lang/records/agreement.py) buduje 4914 reguł. Reguła dopuszcza jednego lub wszystkich nadawców, jeden z 78 ciągłych przedziałów rozmiaru, dowolną z trzech opcji dotyczących załącznika oraz jedną z trzech opcji dotyczących weekendu. Dla ostatnich dwóch pól można wymagać zera, jedynki albo pominąć cechę. Zatwierdzona lekcja usuwa wszystkie reguły, które na jej wejściu głosowały inaczej.

Python przygotowuje głosy i niezależnie sprawdza ich liczbę. Poniższy program AIM przeprowadza głosowanie w grupach po 32 wejścia. Działa w obu formatach wag.

```text
record Inbox { votes: [u8; 32] }
frame q: Inbox output 2 {
    let a = agree(q.votes)
    emit a.state
    emit a.value
}
```

W języku `255` oznacza brak głosu. `state` ma wartość 0 przy braku reguł, 1 przy jednomyślności i 2 przy rozbieżności. Wartość `value` wynosi 255 poza jednomyślnością. W tej aplikacji głosy są binarne, dlatego w kolejnej rundzie grupę sprzeczną reprezentują **oba głosy 0 i 1**. Przekazanie samego 255 zgubiłoby wcześniejszą rozbieżność. Powtarzamy redukcję, aż zostanie jeden wynik. Każda runda musi być zgodna w SafeTensors i ONNX.

[Testy](../tests/test_agreement12.py) sprawdzają między innymi wszystkie 288 wyników, oba możliwe rozstrzygnięcia, brak reguł, kolejność i odtwarzanie lekcji, granice grup głosowania oraz wyczerpanie limitu.

```sh
python -m unittest tests.test_agreement12
```
