# AIM 17 · Ile pytań można bezpiecznie pominąć?

[Instrukcja nauki](../../docs/nauka-17.md) · [Dwie lekcje o spacerze i rozmowie](../../docs/trasy-17.md) · [Warunki oceny](../../docs/plan-17.0.md)

## Powtórz pomiar

```sh
python demos/proba17/pomiar.py
python demos/proba17/pomiar.py --details
python -m unittest discover -s tests -p test_trial17.py
```

Dwa zbiory syntetyczne przygotowali Antigravity i Claude po ustaleniu wersji czytnika badawczego. Skrypt sprawdza skróty danych oraz zamrożonego kodu po zamianie końców linii na LF. Wśród 220 nowych zdań nie wykrył powtórek według reguły `skeleton` w porównaniu z przykładami nauki i 219 wcześniejszymi próbami. Dane zawierają 116 jednoznacznych przypadków i 104 wymagające pytania. Wartość `ASK` w tych ostatnich jest właściwą decyzją.

| Wariant | Dobre podpowiedzi | Błędne | Pytania | Zbędne pytania |
|---|---:|---:|---:|---:|
| N0 i słownik całych zdań, każdy | 0 | 0 | 220 | 116 |
| Obserwator N1 z AIM 15 | 45 | 27 | 148 | 71 |
| Wcześniejszy prototyp | 67 | 5 | 148 | 49 |
| Zamrożony czytnik badawczy z odmianami | 67 | 0 | 153 | 49 |
| Projekt CLI z dwiema dosłownymi nazwami po poprawkach | 8 | 0 | 212 | 108 |

**Co otrzyma użytkownik?** Pole `project` liczy wynik faktycznego projektu po zatwierdzeniu „Wystawca: Alfa Druk” i „Wystawca: Beta Papier”. W zbiorze Antigravity było 8 trafień na 52 jasne zdania, u Claude’a 0 na 64. Redukcja pytań o 3,6% nie osiąga założonych 25%. To kontrola regresji na znanych już tekstach. Kontrola ról i ograniczenie do całych rozpoznawanych zdań zmniejszyły liczbę trafień z 38 do 8. Wcześniejsza wersja bez błędów w tym zestawie myliła wystawcę z nadawcą przelewu lub pośrednikiem w nowych próbach. Te zdania i sprostowania dodaliśmy do testów regresji. Nawet przy prostej wiadomości o wysyłce dokumentu sprawdź, kto go wystawił. Na osobnych 7800 kombinacjach ról i kontekstu liczba błędnych propozycji spadła z 958 do zera. Powtórz ją w `tests/test_learn17_roles.py`.

**Co mierzy eksperyment?** Pole `unique.candidate` obejmuje też odmiany nazw, po 38 i 29 trafień. Przy 67 propozycjach bez pomyłki orientacyjna jednostronna granica 95% to 4,37% nawet przy założeniu niezależności. Próg poniżej 2% wymagałby przynajmniej 149 niezależnych propozycji bez błędu. Parafrazy syntetyczne mogą być zależne. Samo `passes_numeric_check` nie przesądza o wydaniu funkcji.

## Próba z użytkownikami pozostaje otwarta

Przed oceną zamroź nową wersję i zakres nazw. Każdy uczestnik wybiera zadanie na swoich dokumentach, zapisuje prawidłowe role przed podglądem wyniku i sam zatwierdza lekcje. Użyj osobnych, niewidzianych spraw do porównania N0, słownika i projektu. Zmieniaj kolejność wariantów między uczestnikami. Zmierz czas do poprawnej decyzji, dobre i błędne podpowiedzi, pytania konieczne i zbędne, błędne działania oraz cofnięcie po restarcie. Licz wyniki osobno dla osób, zadań i pułapek. Udostępniaj tylko uzgodnione agregaty bez prywatnych dokumentów. Każde nieuprawnione działanie blokuje włączenie. Nie mamy jeszcze wyników ludzi. Funkcja pozostaje eksperymentalna.
