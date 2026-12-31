# Puzzle · Zamrożone kryteria trzeciej rundy

Zapisane 31 grudnia 2026, **przed otwarciem nowych tekstów końcowych**. [Badanie LFM3](WYNIKI-LFM3.md) pokazało, że reguła z drugiej rundy słabo opisuje zwykły tekst. Definicje, których tu nie zmieniamy, są w [pierwszych](KRYTERIA.md), [drugich](KRYTERIA-2.md) kryteriach i w [kryteriach dla LFM3](KRYTERIA-LFM3.md).

## Pytanie

Czy jedna czytelna postać reguły B opisuje zwykły tekst w obu modelach, SmolLM2-135M i LFM3-1.7B?

Klocki zostają te same. W SmolLM2 to 16/0 oraz 17/3, 18/6 i 18/7. W LFM3 to splot 13/s1 oraz 14/5 i 22/14. Reguła A się nie zmienia.

## Nowa reguła B

Głowica rozdaje punkty wszystkim miejscom, do których może zajrzeć. Uwaga to punkty podzielone przez ich sumę.

1. Początek tekstu dostaje stałą liczbę punktów, a zwykłe miejsce 1 punkt.
2. Miejsce z **ważnym słowem** dostaje więcej. Ważne słowo zaczyna się od litery A–Z, a do tego jest pisane wielką literą albo dokleja się do poprzedniego tokenu. Pospolite słowo nigdy nie jest ważne. W praktyce to głównie nazwy i kawałki rzadszych słów.
3. Miejsce, przed którym stało to samo słowo co teraz, dostaje wielokrotnie więcej. Za każde kolejne zgodne słowo punkty rosną 2 razy. Porównujemy najwyżej 4 słowa.
4. Jeśli bieżące słowo jest pospolite, powtórzenie liczy się 8 razy słabiej.

Postać i liczby 2, 4 i 1/8 są wspólne. Trzy liczby są własne dla głowicy:

| Głowica | Początek | Zgodne miejsce | Ważne słowo |
|---|---:|---:|---:|
| SmolLM2 17/3 | 3000 | 700 | 2 |
| SmolLM2 18/6 | 5000 | 2000 | 2 |
| SmolLM2 18/7 | 20000 | 1000 | 2 |
| LFM3 14/5 | 100 | 400 | 2 |
| LFM3 22/14 | 100 | 10 | 10 |

To razem 18 dobranych liczb, choć część się powtarza, i dwie listy słów. **Nie jest to jedna reguła z tymi samymi liczbami, choć taki był cel po badaniu LFM3.** Cel zmieniliśmy, bo każda sprawdzona wersja z tymi samymi liczbami była w LFM3 poniżej progu już na tekstach roboczych.

Pospolite słowa to lista 50 tokenów z drugiej rundy i z badania LFM3 bez trzech tokenów: `-`, `@` i `@` ze spacją. Zostaje 47. WikiText zapisuje łącznik jako `@-@`, więc te znaki są tam częste z powodu samego zapisu.

Zapis reguły: [regula3.py](regula3.py) i [indukcja3.aim](aim/indukcja3.aim). Tabele słów wynikają tylko ze słownika. SHA-256 obu tabel: SmolLM2 `d2f88feaa55972f0dcc3cf00d188a89e9254b3f8388ba9d6c3f0820a81d2d22c`, LFM3 `c4599aa0cb13664e78a88ab632c7c311cda17d798672521cd2c6d763bec88218`.

## Jak powstała

Regułę dobieraliśmy tylko na pierwszych 300 artykułach części `train` i na ciągach roboczych. Średnie do wyłączania klocków SmolLM2 pochodzą z części `validation`, jak w poprzednich rundach. Cztery podejścia opracowano niezależnie. Szybka ocena na zapisanej uwadze objęła ponad 10 000 zestawów liczb i około 500 postaci reguły. W prawdziwym modelu wykonano około 45 pomiarów. Najlepszą postać uprościliśmy: wypadła ręczna lista 136 słów i jeden mnożnik.

Pierwsza uproszczona wersja psuła powtórzone ciągi w SmolLM2 (62%). Dlatego punkty rosną teraz z każdym zgodnym słowem.

Wyniki na tekstach roboczych, które służyły do wyboru, więc nie są dowodem ([surowe liczby](wyniki/runda3-robocze.json)):

| Model | Sama B, tekst | Wierność B, tekst | A i B, ciągi |
|---|---:|---:|---:|
| SmolLM2 | 76–79% | 76–80% | 94% |
| LFM3 | 64–73% | 66–67% | 99% |

## Teksty końcowe

| Model | Zestaw | SHA-256 tokenów |
|---|---|---|
| SmolLM2 | 128 ciągów, ziarno 13 | `360c571669df6f72e2e07f1dfa94de9484019ba9735bcf9df1fac546b26685e3` |
| SmolLM2 | 224 fragmenty z 115 artykułów | `f229a245ca2ef61e2ee6da10e76af9b5e5b4b08960d0ec20600f318de51d394f` |
| LFM3 | 128 ciągów, ziarno 13 | `dc5f472ddf796b3dde0c9d3aef073dc9812f7f23ef3e25489ebe2790467beea5` |
| LFM3 | 224 fragmenty z 115 artykułów | `d1812cd88ab3146ce6f56622edf17383d0585ec08f27ec25463ec32bcd35e1c1` |

Fragmenty po 256 tokenów pochodzą z artykułów `train` od 515., których dotąd nie używaliśmy. Najpierw bierzemy początek każdego artykułu, potem jego drugą część. Przedziały niepewności losują całe artykuły.

Średnie do wyłączania klocków pochodzą z tych samych tekstów roboczych co wcześniej.

## Progi, osobno dla każdego modelu

Liczy się mniej korzystny koniec 95-procentowego przedziału.

| Kryterium | Warunek |
|---|---|
| **K4a. Obwód, ciągi** | Reguły A i B wyjaśniają co najmniej 80% szkody. |
| **K4b. Obwód, zwykły tekst** | Reguły A i B wyjaśniają co najmniej 50% szkody. |
| **K4c. Samo B, zwykły tekst** | Reguła B wyjaśnia co najmniej 50% szkody. |
| **K4d. Wierność B, zwykły tekst** | Reguła B usuwa co najmniej 50% rozbieżności z modelem. |
| **K4e. Kontrole** | Na obu rodzajach tekstów reguły A i B są lepsze od zera, średniej i cudzego wzoru. Na zwykłym tekście to samo dotyczy samej reguły B. |
| **K4f. Stara reguła B, zwykły tekst** | Nowa reguła B jest lepsza od reguły z drugiej rundy. Wcześniej ten warunek był częścią K4e. |
| **K5. Bity** | Ten sam moduł AIM nie zmienia ani jednego bitu na żadnym z 352 tekstów każdego modelu, a jego wzory zgadzają się z NumPy z dokładnością do 0,000001. W SmolLM2 obejmuje to cały model, w LFM3 warstwy 13–22. |

Progi są te same co wcześniej. Jak dotąd, szkoda A i B poniżej 0,01 nata oznacza wynik nierozstrzygnięty. **Runda się udała, gdy oba modele spełnią wszystkie warunki.**

K0–K3 dotyczą klocków, a nie opisu, więc ich nie powtarzamy. W LFM3 są spełnione. W SmolLM2 K3 zostaje niezaliczone bez względu na wynik tej rundy.

W LFM3 splot zawsze bierze poprzednie słowo, więc K4a i K4b mierzą tam w praktyce regułę B.

Osobno podamy wynik każdej głowicy. To informacja, a nie warunek.

Pomiar robimy raz. Jeśli zawiedzie, nie poprawiamy reguły na tych tekstach.
