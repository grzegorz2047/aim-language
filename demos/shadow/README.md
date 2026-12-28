# Ile pytań wystarczy do zmiany decyzji?

W symulacji pytanie o **17 zamiast 26 zamówień** wystarczyło tylko dzięki dodatkowej własności procesu. Jeden gotowy zestaw złamał tę własność. Odpowiedzi na wszystkie 17 pytań były nadal identyczne.

[Spróbuj w przeglądarce](https://grzegorz2047.pl/aim-language/nauka.html#obserwacja) · [Eksport modelu](EXPORT.md) · [Plan 15.0](../../docs/plan-15.0.md)

## Uruchomienie

Z głównego katalogu repozytorium z zależnościami AIM 13.0 wykonaj

```sh
python demos/shadow/shadow.py
python demos/shadow/shadow.py --details
python -W error demos/shadow/test_shadow.py
```

Pierwsze polecenie zwraca podsumowanie JSON. Drugie pokazuje każde pytanie i listę decyzji, które z niego wynikają. [Sześć testów](test_shadow.py) obejmuje też brak odpowiedzi, równy termin, wyjątek i rozdzielenie pytań od końcowego audytu.

## Co sprawdzamy

[Skrypt](shadow.py) tworzy prywatny profil tymczasowy. AIM oblicza poprawkę po pomiarze trzech kruchych paczek w 9 minut. Program N0 szacuje 2 minuty za każdą sztukę. Kandydat N1 proponuje odpowiednio 2, 3 i 2 minuty za paczkę zwykłą A, kruchą B i prezentową C. Grafy w ONNX i SafeTensors liczą prognozy dla wszystkich 342 niepustych zamówień po 0–6 sztuk każdego typu. Profil bez pełnych kontroli pozostaje na N0, a katalog znika po próbie.

Python sprawdza **wyłącznie decyzję o terminie 15 minut włącznie**. Dla 26 zamówień N0 mówi „tak”, N1 „nie”. Gdy brakuje dowodu, obowiązuje N0. Nie zmieniamy prognozy minut, nie zapisujemy aktywacji ani nie zmniejszamy wymagań AIM 13.0 wobec pełnego modelu.

1. W trybie bezpośrednim pomiar ponad 15 minut uzasadnia zmianę tylko dla zmierzonego zamówienia.
2. Przy monotoniczności dodanie paczek bez ubywania innych nie skraca pracy. Przekroczenie limitu dla mniejszego zamówienia obejmuje wtedy każde większe składowo. Obie strategie najpierw pytają o przypadek, który mógłby objąć najwięcej nierozstrzygniętych zmian. Remisy rozstrzygają liczba sztuk i kolejność A, B, C.
3. Po zakończeniu pytań Python wykorzystuje również ukryte wyniki, żeby ocenić błędy. W podstawowym symulatorze czas wynosi `2A + 3B + 4C` plus minuta za komplet trzech rodzajów. Wyjątek zmienia tylko (0,4,3) z 24 na 14 minut. Pierwsze pytanie (0,4,2) nadal daje 20 minut.

## Wynik

| Scenariusz i metoda | Pytania | Odpowiedzi wspierające N1 | Naprawy | Pogorszenia | Błędy na 342 |
|---|---:|---:|---:|---:|---:|
| Zwykły, bezpośrednio | 5 | 5 | 5 | 0 | 62 |
| Zwykły, monotoniczność | 5 | 5 | 14 | 0 | 53 |
| Zwykły, bezpośrednio | 26 | 26 | 26 | 0 | 41 |
| Zwykły, monotoniczność | 17 | 17 | 26 | 0 | 41 |
| Wyjątek, bezpośrednio | 5 | 5 | 5 | 0 | 61 |
| Wyjątek, monotoniczność | 5 | 5 | 13 | 1 | 54 |
| Wyjątek, bezpośrednio | 26 | 25 | 25 | 0 | 41 |
| Wyjątek, monotoniczność | 17 | 17 | 25 | 1 | 42 |

Gdyby zastosować N1 wszędzie, liczba błędów na zmienionych decyzjach spadłaby z 26 do 0, a z wyjątkiem z 25 do 1. **Wśród pozostałych 316 zamówień obie wersje mylą się 41 razy**, zawsze obiecując zbyt krótki termin. Na całej dziedzinie daje to 67 → 41 błędów oraz 66 → 42 z wyjątkiem.

To fikcyjna próba bez szumu, ze stałym progiem i jednym odczytem na pytanie. Nie dowodzi monotoniczności prawdziwego procesu. Bez niezależnej gwarancji tej własności bezpieczniejsza jest zmiana wyłącznie w potwierdzonych przypadkach. Do kontroli wspólnych błędów trzeba pytać także tam, gdzie modele są zgodne.
