# Ile pytań oszczędza jednomyślność reguł?

To hipoteza do planu AIM 12. Claude zaproponował metodę `agree` i przygotował pierwotną
symulację `reguly.py`. [Wersja do odtworzenia](../examples/roadmap12/agree.py)
porównuje ją z zapamiętywaniem odpowiedzi. Jest samodzielnym eksperymentem w Pythonie
poza składnią AIM. Używa wyłącznie fikcyjnych danych i nie wykonuje działań na poczcie.

W katalogu głównym repozytorium, w środowisku z NumPy, uruchom

```console
python examples/roadmap12/agree.py
python -m unittest tests.test_roadmap12_agree -v
```

## Jak decyduje program

Wyobraź sobie regułę „oznacz do sprawdzenia wiadomości od nadawcy 3, z załącznikiem,
o rozmiarze w przedziałach 4–7, w dowolny dzień”. Wiadomość opisują nadawca
(6 możliwości), przedział rozmiaru wiadomości (12), obecność załącznika (2)
i weekend (2). Daje to 288 różnych rekordów. Reguła wskazuje jednego nadawcę
lub wszystkich, obejmuje jeden ciągły zakres rozmiaru i może pominąć każdy
z dwóch warunków tak/nie. Stąd 7 × 78 × 3 × 3 = 4914 różnych reguł.

* **Pamięć** pyta przy pierwszym spotkaniu rekordu. Przy powtórce odtwarza etykietę.
* **agree** zaczyna ze wszystkimi regułami. Jeżeli choć dwie przewidują różne
  odpowiedzi, pyta. Po odpowiedzi odrzuca każdą sprzeczną z nią regułę.
  Przy jednomyślności odpowiada samodzielnie, także dla nowego rekordu.
* **agree z kontrolą** dodatkowo losuje każde jednomyślne rozstrzygnięcie
  z prawdopodobieństwem 10% do sprawdzenia przez użytkownika. Jeśli odpowiedź
  wykluczy wszystkie reguły, program do końca strumienia używa pamięci.
  Przechowuje w niej tylko ostatnie odpowiedzi użytkownika dla danego rekordu.

Bez kontroli konfliktu nie da się wykryć. Pytanie pada tylko przy rozbieżności,
więc dla każdej z dwóch możliwych odpowiedzi zostanie co najmniej jedna reguła.

## Jak odtworzyć porównanie

W każdym wariancie powstaje 150 niezależnie losowanych strumieni po 400 wiadomości.
Losowanie rekordów jest jednostajne ze zwracaniem. Wszystkie trzy metody dostają te
same strumienie. Odsetek rekordów oznaczonych do sprawdzenia wśród 288 możliwości
musi być większy niż 8% i mniejszy niż 60%. Ziarna generatora NumPy `default_rng`
określają wariant.

1. Prawidłowa odpowiedź wynika z jednej dostępnej reguły.
2. Odpowiedź wynika z sumy zbiorów dwóch reguł. Odrzucamy pary dające się zastąpić
   jedną regułą z tabeli.
3. Znów wystarcza jedna reguła, ale każda odpowiedź użytkownika, także przy kontroli,
   ma 5% szans na odwrócenie etykiety.

Losowania w trakcie rozmowy mają ziarno równe numerowi strumienia od 0 do 149.
Metody pytają w różnych momentach, więc pomyłki użytkownika mogą dotyczyć innych wiadomości.

## Wyniki na 400 wiadomości

**Cichy błąd** oznacza błędną odpowiedź automatyczną. Pomyłka człowieka trafia
do tej statystyki dopiero wtedy, gdy później powoduje błędną automatyczną decyzję.
Pytania obejmują kontrole. Pytania, błędy i błędy w drugiej połowie to średnie
na strumień. P95 to zaokrąglony 95. percentyl liczby cichych błędów.
Ostatnia kolumna liczy strumienie, w których wyczerpano zbiór reguł.

| Wariant | Metoda | Pytania | Ciche błędy | P95 | Błędy w pozycjach 201–400 | Konflikty na 150 |
|---|---|---:|---:|---:|---:|---:|
| Jedna reguła | Pamięć | 216,6 | 0,00 | 0 | 0,00 | 0 |
| Jedna reguła | agree | 14,2 | 0,00 | 0 | 0,00 | 0 |
| Jedna reguła | agree + 10% | 52,8 | 0,00 | 0 | 0,00 | 0 |
| Poza klasą | Pamięć | 216,3 | 0,00 | 0 | 0,00 | 0 |
| Poza klasą | agree | 15,1 | 19,53 | 76 | 10,04 | 0 |
| Poza klasą | agree + 10% | 133,0 | 5,45 | 17 | 1,50 | 95 |
| Szum 5% | Pamięć | 216,1 | 9,35 | 17 | 6,48 | 0 |
| Szum 5% | agree | 13,7 | 28,03 | 106 | 14,58 | 0 |
| Szum 5% | agree + 10% | 175,4 | 9,01 | 22 | 4,91 | 139 |

Jeżeli właściwa reguła jest w tabeli i wszystkie odpowiedzi są poprawne,
nigdy jej nie odrzucimy. Każda jednomyślna decyzja musi wtedy zgadzać się
z tą regułą. W drugim wariancie założenie o regule zawodzi. Kontrola wykryła
sprzeczność w 95 ze 150 strumieni i kosztowała średnio 117,9 dodatkowego pytania.

Przy szumie kontrola dała średnio 9,01 cichego błędu wobec 9,35 dla pamięci,
ale P95 wyniósł 22 wobec 17. Ten niewielki zysk średni nie dowodzi przewagi.
Wyniki zależą od sztucznej rodziny reguł, rozkładu powtórek i modelu pomyłek.
Nie mierzono czasu użytkownika, zmiany jego preferencji ani skutków działań
w prawdziwej skrzynce. Jednomyślność sama nie wystarcza do zgody na takie działania.
