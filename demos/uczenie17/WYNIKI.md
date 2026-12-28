# Rozpoznawanie wystawcy na 124 nowych notatkach

**Decyzja po próbie • pozostawić w trybie obserwacji.** Przy tej samej liczbie podpowiedzi co w AIM 15.0 nowy czytnik pomylił się 2 razy zamiast 11. Oba błędy dotyczą innej firmy o dłuższej nazwie. Program nie może sam wpisywać wystawcy do rejestru.

## Co sprawdziliśmy

[Ćwiczenie](README.md) korzysta z 20 potwierdzeń nazw. Python rozpoznaje nazwy, role i kontekst wypowiedzi. [Program AIM](model/issuer.aim) decyduje o podpowiedzi na podstawie czterech cech. Przed otwarciem obu nowych plików utrwaliliśmy [manifest](freeze.json), kod pomiaru i reguły. Na znanych wcześniej 95 zdaniach wynik wynosił 37 trafień, zero błędów i 58 pytań. Te zdania służyły do projektowania reguł. Wyniki poniżej dotyczą wyłącznie nowych prób.

| Metoda | Trafienia / 64 jasne | Błędy / podpowiedzi | Pytania zasadne | Pytania zbędne |
|---|---:|---:|---:|---:|
| N0 | 0 | brak podpowiedzi | 60 | 64 |
| Słownik pełnych wypowiedzi | 0 | brak podpowiedzi | 60 | 64 |
| Obserwator N1 z AIM 15.0 | 25 | 11 / 36 | 49 | 39 |
| Kandydat z kontrolą roli | **34** | **2 / 36** | **58** | **30** |

| Źródło | Trafne / jasne | Błędy / podpowiedzi | Pytania | Zbędne pytania |
|---|---:|---:|---:|---:|
| [Antigravity](proby/antigravity.jsonl) | 16 / 20 | 0 / 16 | 24 | 4 |
| [Claude](proby/claude.jsonl) | 18 / 44 | 2 / 20 | 64 | 26 |

**Warunek aktywacji nie został spełniony.** Kandydat zadał 88 pytań zamiast 124 (spadek o 29,0%) i rozpoznał 53,1% jasnych zdań. Błędy stanowiły 5,6% jego propozycji. Wymagaliśmy braku nowych błędów względem N0. Użytkownik nadal musi potwierdzić każdą decyzję. Pytanie jest poprawnym zachowaniem, gdy w notatce brakuje jednoznacznego wystawcy.

## Dlaczego dwa razy się pomylił

Wiersze 43 i 48 próby Claude’a zawierają „Alfa Druk-Serwis”. Czytnik zwrócił cytat „Alfa Druk”. Rola sprzedawcy była właściwa, granica nazwy błędna. Wspólna przyczyna tych pomyłek ogranicza możliwość wnioskowania o częstości problemu. Kolejna wersja powinna porównać pełną nazwę i poprosić o potwierdzenie rozbieżności z kartoteką. Oba przykłady stają się testami regresji.

Wszystkie trzy sprostowania z zaprzeczeniem (28, 38, 47) zakończyły się oczekiwanym pytaniem. W zdaniu 84 zaprzeczenie dotyczyło tylko adresata i wystawca był znany. Tu pytanie było zbędne. Warto rozpoznawać, którego fragmentu dotyczy zaprzeczenie.

## Odtwórz pomiar

```sh
python demos/uczenie17/ocena.py --confirm-demo --input demos/uczenie17/proby/antigravity.jsonl demos/uczenie17/proby/claude.jsonl --details --out wynik17.json
python -m unittest discover -s demos/uczenie17
```

Podaj nową nazwę pliku. Zobacz `evaluation.unique`, `by_source`, `groups` i `rows`. Podczas testu czytnik widział tylko tekst. Po kontroli powtórek względem nauki, znanych 95 i obu nowych zestawów pozostały 124 ze 124 wierszy. Filtr szablonów liczbowych nie wyklucza parafraz. [Testy](test_uczenie17.py) sprawdzają skróty obu plików, wynik i obie błędne podpowiedzi. Źródło wygenerowanego programu w chwili zamrożenia miało SHA-256 `853ffce9457229c35f05aca05b5af5b0adaa556e7f94917b931b0b57266f0445`.

Dane są fikcyjne. Antigravity i grupa Claude’a przygotowały je niezależnie od autora kandydata. Według Claude’a w jego zestawie cztery modele pisały teksty, a dwa oceniały odpowiedzi bez podglądu etykiet. Powiązane rodziny modeli mogą mieć podobne nawyki. Ta próba nie mierzy jakości pracy z dokumentami klientów. Po opublikowaniu danych każda zmiana reguł wymaga kolejnej próby na nowych zdaniach.
