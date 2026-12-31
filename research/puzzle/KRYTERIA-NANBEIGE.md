# Puzzle · Zamrożone kryteria dla Nanbeige4.3-3B

Zapisane 31 grudnia 2026, **przed pierwszym pomiarem obwodu w Nanbeige**. Definicje, których tu nie zmieniamy, są w [pierwszych](KRYTERIA.md), [drugich](KRYTERIA-2.md) i [trzecich](KRYTERIA-3.md) kryteriach.

## Pytanie

Czy w trzecim modelu jest ten sam obwód „co było przede mną” → „co było potem” i czy opisuje go **ta sama postać reguły B**, której nie dopasowywaliśmy do tego modelu?

## Narzędzie

[nanbeige.py](nanbeige.py) liczy model w NumPy na oryginalnych wagach z rewizji `1839e48bbb22c1991b1b7ff53122a26d981fc82d`. Sumy SHA-256 obu plików wag są w tym pliku. Kod autorów przeczytaliśmy i uruchomiliśmy bez sieci i bez podglądu plików. Na dwóch tekstach, z 18 i 65 tokenów, oba programy dały te same najlepsze podpowiedzi, z różnicą wyników najwyżej 0,00011. Dwa przebiegi dały te same bity.

## Klocki w Nanbeige

Model ma 22 warstwy po 48 głowic, ale **przechodzi przez nie dwa razy**. Ta sama głowica w pierwszym i w drugim przejściu to dwa osobne klocki, bo może robić co innego. Zapis `27/3` to 28. użycie warstwy, czyli warstwa 5 w drugim przejściu, głowica 3. Użyć jest 44, od 0 do 43. Wagi obu użyć są te same, więc klocków może być więcej niż różnych głowic. Do wiadomości, bez progu, zmierzymy na ciągach wyłączenie tych samych głowic w drugim z dwóch przejść.

Po każdym przejściu działa norma końcowa. Gdy przecinamy połączenie między przejściami, wkład A przechodzi przez tę normę ze skalą tego samego przebiegu.

## Reguły

- **A:** patrz na poprzednie słowo. Bez zmian.
- **B:** [postać z trzeciej rundy](KRYTERIA-3.md) bez zmian, razem z liczbami 2, 4 i 1/8. Trzy liczby własne głowicy dobieramy na tekstach roboczych.
- **Tabele słów** powstają tak samo jak wcześniej, na słowniku Nanbeige: 47 pospolitych i 52 770 ważnych tokenów. Suma SHA-256 obu tabel: `c2b61b8fd4edc0b867023218a5aabfced4d309b4235f239b03e08f1249b84afc`. Lista: [pospolite-nanbeige.json](wyniki/pospolite-nanbeige.json).
- **Cudzy wzór w kontrolach:** B patrzy na poprzednie słowo, a A dostaje regułę B z drugiej rundy. Reguła z drugiej rundy korzysta z pełnej listy 50 pospolitych tokenów.

## Teksty

| Zestaw | Zawartość | SHA-256 tokenów |
|---|---|---|
| Ciągi robocze, ziarno 21 | 32 ciągi | `5df7976a26f7e5c188a8e5d9e62b1ba23bc330a31948dc7bc6a2a7fcae980722` |
| Tekst roboczy | 32 fragmenty, początki artykułów 1–300 części `train` | `10344046b9893cd67a1059f09d78f2848694e50ccb83800ace2be0e8fc8f924a` |
| Ciągi końcowe, ziarno 22 | 64 ciągi | `3ab75de56c029ee4682c4b43ec6b948b1054d3c371a69bb929d6cfcd0390afc3` |
| Tekst końcowy | 96 fragmentów, każdy z innego artykułu | `f501d527f6bf7e78f5dd1a1e21b9d065b5e33a1360d9e8ecacdd2a38eaf2295e` |

Tekst końcowy to trzecia część artykułów `train` od 301. do 397., czyli tokeny 513–768. Z tych artykułów druga runda użyła tylko początków, a pozostałe rundy ich nie dotknęły. Fragmenty na siebie nie zachodzą. Całkiem nieużytych artykułów z `train` zostały 22, za mało na ten pomiar. Dwa z 96 fragmentów powtarzają zdania ze starszych tekstów końcowych. Żaden nie powtarza dłuższych zdań z artykułów 1–300, na których powstała postać reguły.

## Wybór klocków

Tylko na ciągach roboczych. Uwagę i średnie do wyłączania liczymy na wszystkich 32, a szkodę na pierwszych 16, bo model jest duży. K1–K3 to tu same wartości, bez przedziałów i losowych zestawów.

1. **Na B:** 20 klocków z największą uwagą na słowie po wcześniejszym wystąpieniu. Każdy wyłączamy osobno. Zostają 4 najważniejsze.
2. **Na A:** 16 klocków z największą uwagą na poprzednim słowie, które leżą przed ostatnim z tych 4 i same do nich nie należą. Dla każdego przecinamy połączenie z nimi. Zostają 3 najważniejsze.
3. **Zestawy:** od najmniejszych, najwyżej 3 klocki w roli, razem najwyżej 98 zestawów. Gdy któryś spełnia wszystkie warunki K1–K3, większych już nie liczymy. Wygrywa zestaw spełniający najwięcej warunków, przy remisie mniejszy, potem ten z większym K1. Idzie do pomiaru końcowego także wtedy, gdy nie spełnia wszystkich warunków.

## Dobór trzech liczb

Dla każdej głowicy B sprawdzamy 245 zestawów: początek 30–30000, zgodne miejsce 10–10000, ważne słowo 1–20. Wygrywa zestaw, który najlepiej odtwarza wynik głowicy, licząc po równo ciągi i zwykły tekst. Potem mierzymy reguły w prawdziwym modelu na tekstach roboczych i porównujemy wartości, bez przedziałów, z progami K4a–K4d.

Jeśli któraś wartość jest poniżej progu, wolno sprawdzić najwyżej 10 innych prób. Jedna próba to liczby dla wszystkich głowic B naraz, wyłącznie z tej siatki. Wygrywa próba, której najsłabszy wynik ma największą nadwyżkę nad progiem. Wszystkie próby zapisujemy. Pomiar końcowy robimy bez względu na ich wynik.

## Progi

Takie same jak dotąd. Liczy się mniej korzystny koniec 95-procentowego przedziału.

| Kryterium | Warunek |
|---|---|
| **K0. Model umie zadanie** | Zysk z powtórki co najmniej 1 nat. |
| **K1. Obwód jest ważny** | Wyłączenie A i B zabiera co najmniej 20% zysku i szkodzi bardziej niż co najmniej 99 ze 100 losowych zestawów. |
| **K2. Klocki są połączone** | Przecięcie daje co najmniej 50% szkody z wyłączenia B i więcej niż w co najmniej 99% prób z losowym A. Przy jednym klocku A jest tylko 47 takich prób, więc musi wygrać ze wszystkimi. |
| **K3. Dopiero razem tworzą obraz** | Samo A i samo B naprawiają najwyżej po 25% szkody. |
| **K4a. Obwód, ciągi** | Reguły A i B wyjaśniają co najmniej 80% szkody. |
| **K4b. Obwód, zwykły tekst** | Reguły A i B wyjaśniają co najmniej 50% szkody. |
| **K4c. Samo B, zwykły tekst** | Reguła B wyjaśnia co najmniej 50% szkody. |
| **K4d. Wierność B, zwykły tekst** | Reguła B usuwa co najmniej 50% rozbieżności z modelem. |
| **K4e. Kontrole** | Na obu rodzajach tekstów reguły A i B są lepsze od zera, średniej i cudzego wzoru. Na zwykłym tekście to samo dotyczy samej reguły B. |
| **K4f. Stara reguła B, zwykły tekst** | Reguła B jest lepsza od reguły z drugiej rundy. |
| **K5. Bity** | Moduł AIM z opisem nie zmienia ani jednego bitu wyniku na wszystkich 160 tekstach końcowych, w użyciach warstw od pierwszego do ostatniego klocka obwodu. Wzory zgadzają się z NumPy z dokładnością do 0,000001. |

Szkoda A i B poniżej 0,01 nata oznacza wynik nierozstrzygnięty. Ta sama zasada dotyczy szkody samego B w K4c i K4d. Liczy się wartość, bez przedziału. Losowe zestawy liczymy na pierwszych 16 ciągach końcowych. Zestaw losowy zawiera inne głowice z tych samych użyć warstw.

Obwód uznajemy za **ten sam**, gdy spełnione są wszystkie warunki. Jeśli część zawiedzie, napiszemy dokładnie, co się powtórzyło, a co nie. Wynik każdej głowicy na zwykłym tekście podamy jako informację.

Zaliczenie oznacza „ta sama postać, liczby dopasowane do modelu”, a nie jedną regułę z tymi samymi liczbami. K5 sprawdzą [eksport_nan.py](eksport_nan.py) i skrypt opisu, który powstanie po wyborze klocków.

Pomiar końcowy robimy raz. Nie poprawiamy na nim klocków ani liczb.

## Dopisane po wyborze klocków, przed otwarciem tekstów końcowych

Wybór na ciągach roboczych: **A = 36/33**, **B = 38/27**, oba w drugim przejściu. To głowica 33 z warstwy 14 i głowica 27 z warstwy 16.

- Policzyliśmy 92 zestawy. Żaden nie spełnił więcej niż jednego z warunków K1–K3, więc przy remisie wygrał najmniejszy z największym K1.
- Wybrana para zabiera 3,7% zysku, a największy z zestawów, z 6 klocków, 10,5%. **Spodziewamy się więc, że K1 i K3 nie przejdą.**
- Liczby reguły B dla 38/27: początek 100, zgodne miejsce 100, ważne słowo 1.
- Na roboczym zwykłym tekście wyłączenie pary nie szkodzi: błąd zmienia się o −0,002 nata. **Spodziewamy się więc wyniku „nierozstrzygnięte” w K4b–K4d.** Dodatkowych prób liczb nie robiliśmy, bo nie zmieniają one szkody z wyłączenia.

Wybór zapisuje [nanbeige-wybor.json](wyniki/nanbeige-wybor.json), SHA-256 `ec6f272d5458aee03afef5e2f3c178e01895744590a0b35cb2f0ebf6180a1b29`.
