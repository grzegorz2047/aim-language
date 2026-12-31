# Puzzle · Wyniki dla Nanbeige4.3-3B

**W Nanbeige są obie role, „co było przede mną” i „co było potem”, i są ze sobą połączone, ale ta para odpowiada tylko za 5% umiejętności powtarzania.** W LFM3 było to 39%. Tu powtarzanie jest rozłożone na wiele głowic. Warunki K1, K3 i K4e nie przeszły, a trzech dalszych nie da się ocenić. Według kryteriów **nie jest to więc ten sam obwód**, a próba nie jest zaliczona.

> **Słowniczek.** *Głowica* to mała część modelu, która wybiera, na które wcześniejsze słowa patrzeć. *Ciągi* to losowe słowa powtórzone dwa razy. *Zysk* mówi, o ile mniej model myli się w powtórce. *Nat* to jednostka błędu zgadywania. *Wyłączenie* zastępuje wynik głowicy jego średnią. *Szkoda* to wzrost błędu po takiej zmianie.

## Znaleziona para

| Rola | Klocek | Gdzie leży |
|---|---|---|
| **A: co było przede mną** | 36/33 | warstwa 14, głowica 33, drugie przejście |
| **B: co było potem** | 38/27 | warstwa 16, głowica 27, drugie przejście |

Nanbeige przechodzi przez te same 22 warstwy dwa razy. Numery w kolumnie „Klocek” liczą oba przejścia, od 0 do 43. Ta sama głowica w każdym przejściu to osobny klocek.

## Wynik według zamrożonych kryteriów

W nawiasach jest 95-procentowy przedział niepewności, a ocenia się jego mniej korzystny koniec. [Kryteria zapisane przed pomiarem](KRYTERIA-NANBEIGE.md)

| Kryterium | Wynik | Próg | Ocena |
|---|---|---|---|
| **K0. Model umie zadanie** | Zysk 12,80 nata (12,56–13,01) | co najmniej 1 | ✅ |
| **K1. Obwód jest ważny** | Wyłączenie zabiera 4,6% zysku (3,8–5,6%), choć szkodzi bardziej niż 100 ze 100 losowych zestawów | co najmniej 20% i 99 ze 100 | ❌ |
| **K2. Klocki są połączone** | Przecięcie daje 68% szkody z wyłączenia B (64–71%), więcej niż w 47 z 47 prób z innym A | co najmniej 50% i wszystkie próby | ✅ |
| **K3. Dopiero razem tworzą obraz** | Samo A naprawia 80% szkody (74–85%), samo B 34% (32–36%) | górny koniec najwyżej 25% | ❌ |
| **K4a. Obwód, ciągi** | Opis wyjaśnia 113% (110–116%) | co najmniej 80% | ✅ |
| **K4b. Obwód, zwykły tekst** | Wyłączenie pary nie szkodzi (−0,006 nata) | szkoda co najmniej 0,01 nata | nierozstrzygnięte |
| **K4c. Samo B, zwykły tekst** | Wyłączenie B nie szkodzi (−0,005 nata) | szkoda co najmniej 0,01 nata | nierozstrzygnięte |
| **K4d. Wierność B, zwykły tekst** | Jak wyżej. Do wiadomości: opis usuwa 26% rozbieżności z modelem (17–33%) | szkoda co najmniej 0,01 nata | nierozstrzygnięte |
| **K4e. Kontrole** | Ciągi: opis lepszy od każdej. Zwykły tekst: samo B lepsze od każdej, ale A i B razem od żadnej | lepszy od każdej | ❌ |
| **K4f. Stara reguła B, zwykły tekst** | Lepsza o 0,004 nata (0,002–0,006) | lepsza | ✅ |
| **K5. Model się nie zmienił** | Identyczne bity, 160 ze 160 tekstów | 100% | ✅ |

- **K3:** im mniej, tym lepiej. Żaden klocek nie powinien wystarczać sam, a tu samo A naprawia prawie wszystko.
- **113% w K4a** oznacza, że model z regułami myli się na ciągach trochę mniej niż oryginał. Opis jest tam też wierny: usuwa 99% rozbieżności z modelem.
- **K4e:** kontrole to zero, średnia i cudzy wzór. Na zwykłym tekście A i B razem są gorsze od zera, a od średniej i cudzego wzoru nie da się ich odróżnić. Wyłączenie pary nie szkodzi tam wcale, więc można tę część czytać także jako „nierozstrzygnięte”. Wybraliśmy surowszą ocenę. Wynik całej próby od tego nie zależy.
- **K4f niewiele znaczy** z tego samego powodu: różnice błędu są tam bardzo małe.
- Głowica B jest jedna, więc jej osobny wynik na zwykłym tekście to K4c i K4d.

## Co się powtórzyło, a co nie

- **Powtórzyły się obie role i ich połączenie.** Samo połączenie jest jednak słabe: jego przecięcie zabiera 0,6% zysku. Wyłączenie samego A zabiera 3,0%, a samego B 0,9%. Większość szkody robi więc A inną drogą niż przez B. Dlatego nie przechodzi K3.
- **Reguła B pasuje do tej głowicy na ciągach.** Usuwa 88% rozbieżności z modelem (79–93%). Dobrana waga ważnego słowa to 1, czyli **ta część reguły z trzeciej rundy jest tu wyłączona**.
- **Nie powtórzyła się ważność.** Żaden z 92 zestawów roboczych, liczących do 6 klocków, nie zabrał więcej niż 10,5% zysku.
- **Opisu zwykłego tekstu nie da się ocenić.** Do wiadomości: samo B usuwa tam 26% rozbieżności z modelem, a A i B razem 58% (51–63%).

## Dlaczego ta para waży tak mało

**Powtarzanie jest rozłożone na wiele głowic.** Tabela pokazuje dodatkowe sprawdzenie na 16 ciągach roboczych, zrobione po wyborze pary. Nie zmienia ocen. Klocki są uszeregowane według tego, jak mocno patrzą na słowo po wcześniejszym wystąpieniu.

| Co wyłączono | Szkoda | Część zysku |
|---|---:|---:|
| 20 klocków „co było potem”, każdy osobno, suma | 0,16 nata | 1% |
| te same 20 naraz | 1,05 nata | 8% |
| 40 naraz | 3,11 nata | 24% |
| 80 naraz | 5,91 nata | 46% |
| 160 naraz | 8,63 nata | 68% |
| 20 klocków „co było przede mną” naraz | 1,46 nata | 11% |

- **Klocki częściowo się zastępują.** Naraz szkodzą dużo bardziej niż osobno. Sześć z 20 klocków wyłączonych osobno lekko poprawia wynik. Bez nich suma to 0,37 nata, więc różnica jest prawie trzykrotna.
- **Dwa przejścia zastępują się tylko w roli A.** 17 klocków A z pierwszego przejścia i 3 z drugiego dają osobno 0,41 i 0,41 nata, a razem 1,46. Dla B jest to 0,47 i 0,51 osobno, a 1,05 razem, czyli prawie zwykła suma.
- **Te same dwie głowice w pierwszym przejściu**, czyli 14/33 i 16/27, robią podobną rzecz słabiej. Ich wyłączenie na ciągach końcowych kosztuje 0,24 nata, czyli 1,9% zysku. Ten pomiar zapowiadały kryteria.
- **Kontrole:** tyle samo losowych głowic z tych samych użyć warstw zabiera najwyżej 0,5% zysku, także przy 160. Dla 40, 80 i 160 klocków było to po jednym losowaniu.

Żeby zabrać tyle zysku, ile w LFM3 zabierają 3 klocki, w Nanbeige trzeba wyłączyć od 40 do 80. To od 28 do 57 różnych głowic, bo część powtarza się w obu przejściach. Mały obwód, do 6 klocków, nie miał tu więc praktycznie szans zaliczyć K1. **Nie wiemy jeszcze, czy reguła B opisuje także te pozostałe głowice.**

## Ograniczenia

- Wybór szukał małych zestawów, do 6 klocków. Kandydatów wskazywała uwaga, więc głowice powtarzające tekst inną drogą mogły nam umknąć. Nawet 160 klocków nie zabiera całego zysku.
- Sprawdzenie wielu klocków naraz zrobiliśmy tylko na ciągach roboczych, bez przedziałów niepewności. To wskazówka, a nie wynik według kryteriów.
- Liczby reguły dla 38/27 dobrano na tekstach roboczych: początek 100, zgodne miejsce 100, ważne słowo 1. Kryteria pozwalały na 10 innych prób, ale ich nie robiliśmy. Nie zmieniłyby K4b i K4c, mogłyby jednak poprawić wierność B i K4e.
- Tekst końcowy to dalsze części artykułów, których początków użyła druga runda. Dwa z 96 fragmentów powtarzają zdania ze starszych tekstów końcowych.
- K5 obejmuje użycia warstw 36–38, w których leży para, a nie cały model.
- Zbadaliśmy tylko angielską Wikipedię i losowe ciągi. Liczyliśmy w chmurze na 4 rdzeniach CPU. Laptopa nie sprawdzano.
- Restarty kontenera przerwały dwa razy obliczenia na tekstach roboczych. Wznowiliśmy je od ostatniego zapisu. Pomiar końcowy przebiegł raz, bez przerwy.

## Co dalej

**Proponuję drugą rundę na Nanbeige**, bez pobierania czegokolwiek. Pytanie: czy jedna reguła „co było potem” opisuje naraz około 40–80 klocków. Kryteria i nowe ciągi zapiszemy przed pomiarem.

Dopiero potem przewidywanie dla K2 Horizon 3.7B. Ten model jest jeszcze większy, więc też może rozkładać pracę na wiele głowic. Pobranie jego wag wymaga osobnej zgody.

## Powtórzenie

`MODEL` to katalog z plikami Nanbeige z rewizji podanej w kryteriach, a `WIKI` jak w poprzednich rundach. Katalog `nan` musi istnieć. Potrzeba 16 GB pamięci i około 4 godzin na 4 rdzeniach.

```sh
python research/puzzle/nan_test.py kandydaci MODEL WIKI nan
python research/puzzle/nan_test.py liczby MODEL WIKI nan
python research/puzzle/nan_test.py proba MODEL WIKI nan
python research/puzzle/nan_test.py licz MODEL WIKI nan
python research/puzzle/nan_test.py podsumuj nan nan/wynik.json
python research/puzzle/nan_dodatkowe.py MODEL WIKI nan
python research/puzzle/eksport_nan.py MODEL aim-nan 36 38
cd aim-nan && python ../aim.py convert smol.onnx --multi -o smol.aim && cd ..
python research/puzzle/opis_nan.py buduj aim-nan
python research/puzzle/opis_nan.py zapisy MODEL WIKI aim-nan
python research/puzzle/opis_nan.py sprawdz MODEL WIKI aim-nan nan/k5.json
```

Trzy pierwsze polecenia zapisują wybór na nowo w `wyniki/nanbeige-wybor.json`. Żeby powtórzyć sam pomiar, zacznij od `licz`.

Opis w AIM: [indukcja3.aim](aim/indukcja3.aim). Surowe liczby: [nanbeige.json](wyniki/nanbeige.json), [nanbeige-k5.json](wyniki/nanbeige-k5.json), [nanbeige-wybor.json](wyniki/nanbeige-wybor.json) i [nanbeige-dodatkowe.json](wyniki/nanbeige-dodatkowe.json).
