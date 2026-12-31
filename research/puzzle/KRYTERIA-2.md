# Puzzle · Zamrożone kryteria drugiej rundy

Zapisane 31 grudnia 2026, **przed otwarciem nowych tekstów końcowych**. [Pierwsza runda](WYNIKI-SMOL.md) pokazała, że reguła dla klocka B nie mówi, kiedy ufać powtórzeniu. Definicje, których tu nie zmieniamy, są w [pierwszych kryteriach](KRYTERIA.md).

## Co sprawdzamy

Te same głowice: A to 16/0, B to 17/3, 18/6 i 18/7. Reguła A bez zmian.

**Nowa reguła B, jedna dla trzech głowic:**

1. Znajdź miejsca, przed którymi stało to samo co teraz. Porównaj najwyżej 4 słowa wstecz i wybierz miejsca z najdłuższą zgodnością.
2. Skieruj na nie połowę uwagi, po równo. Drugą połowę skieruj na początek tekstu.
3. Jeśli bieżące słowo należy do 50 najpospolitszych tokenów, wymagaj co najmniej 2 zgodnych słów.
4. Bez dobrego miejsca skieruj całą uwagę na początek.

Lista pospolitych tokenów jest jawna: [pospolite.json](wyniki/pospolite.json), SHA-256 `096eb693808b273e22ee176504727f82e2a07b1f654d027b471f02bddd618650`. Zapis reguły: [regula2.py](regula2.py) i [indukcja2.aim](aim/indukcja2.aim).

## Jak powstała reguła

Korzystaliśmy wyłącznie z ciągów o ziarnie 1 i 48 fragmentów z pierwszych 300 artykułów części `train` WikiText-2. Z tych 300 artykułów policzono też listę tokenów. Porównaliśmy 23 warianty reguły oraz 3 długości porównywania wstecz. Wybrana reguła wyjaśniała na tekstach roboczych 66–72% roli B i 85–90% całego obwodu. To wynik na danych użytych do wyboru, więc nie jest dowodem.

## Nowe teksty końcowe

| Zestaw | Zawartość | SHA-256 tokenów |
|---|---|---|
| Ciągi, ziarno 7 | 128 ciągów: 32 słowa i ich powtórzenie | `f0f85609575d463e307cbb29a012284f00cb685251d82ec6168ab9e0aa6ce6c2` |
| WikiText-2 `train`, artykuły od 301. | 128 fragmentów po 256 tokenów, każdy z innego artykułu | `b6481488aa32522bc05c5e06afdb60e658e5872163acae630829d77dd40c0d3e` |

Średnie potrzebne do wyłączania głowic pochodzą z tych samych tekstów co w pierwszej rundzie. Losowe zestawy głowic liczymy na pierwszych 32 ciągach, żeby skrócić pomiar.

## Progi

| Kryterium | Warunek |
|---|---|
| **K0–K3** | Te same progi co w pierwszej rundzie. |
| **K4a. Obwód, ciągi** | Reguły A i B wyjaśniają co najmniej 80% szkody. |
| **K4b. Obwód, zwykły tekst** | Reguły A i B wyjaśniają co najmniej 50% szkody. |
| **K4c. Samo B, zwykły tekst** | Nowe. Reguła B wyjaśnia co najmniej 50% szkody po wyłączeniu samych głowic B. |
| **K4d. Wierność B, zwykły tekst** | Nowe. Reguła B usuwa co najmniej 50% rozbieżności z oryginalnym modelem, która powstaje po wyłączeniu B. |
| **K4e. Kontrole** | Na obu rodzajach tekstów reguły A i B są lepsze od zera, średniej i cudzego wzoru. Na zwykłym tekście sama reguła B jest lepsza od tych trzech kontroli i od starej reguły B. |
| **K5** | Program AIM z opisem i bez niego daje te same bity na wszystkich 256 tekstach. |

W K0–K4 liczy się mniej korzystny koniec 95-procentowego przedziału. Próbę zalicza spełnienie wszystkich warunków.

- **K4c** zamyka lukę z pierwszej rundy. Dobry opis A ukrywał tam to, że opis B szkodził bardziej niż wyłączenie głowic.
- **K4d** mierzy różnicę między przewidywaniami dwóch modeli (dywergencja KL). Reguła, która tylko poprawia model, a nie naśladuje głowic, tu nie wygra.
- **K3** w pierwszej rundzie nie przeszło o włos: wynik 23,9%, górny koniec 25,3%. Próg zostaje, ale ciągów jest cztery razy więcej, więc przedział będzie węższy. Ułatwia to zaliczenie, jeśli prawdziwa wartość leży poniżej 25%.
