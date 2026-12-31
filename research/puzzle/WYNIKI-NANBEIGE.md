# Puzzle · Wyniki dla Nanbeige4.3-3B

> Szkic. Trwa jeszcze porównanie bitów i sprawdzanie raportu.

**W Nanbeige jest połączona para „co było przede mną” → „co było potem”, ale odpowiada tylko za 5% umiejętności powtarzania.** W LFM3 było to 39%. Próba nie jest zaliczona: warunki K1, K3 i K4e nie przeszły, a trzech dalszych nie da się ocenić.

## Znaleziona para

| Rola | Klocek | Gdzie leży |
|---|---|---|
| **A: co było przede mną** | 36/33 | warstwa 14, głowica 33, drugie przejście |
| **B: co było potem** | 38/27 | warstwa 16, głowica 27, drugie przejście |

Nanbeige przechodzi przez te same 22 warstwy dwa razy, dlatego użyć warstw jest 44.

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
| **K5. Model się nie zmienił** | (liczy się) | 100% | (liczy się) |

- **113% w K4a** oznacza, że model z regułami myli się na ciągach trochę mniej niż oryginał. Opis jest tam też wierny: usuwa 99% rozbieżności z modelem.
- **K4f niewiele tu znaczy.** Na zwykłym tekście ta głowica prawie nie wpływa na błąd, więc różnice między regułami są bardzo małe.

## Co się powtórzyło, a co nie

- **Powtórzyły się** obie role i ich połączenie. Postać reguły B działa też na powtórzonych ciągach. Samą głowicę B opisuje tam z wiernością 88% (79–93%).
- **Nie powtórzyła się ważność.** Żaden z 92 zestawów roboczych, liczących do 6 klocków, nie zabrał więcej niż 10,5% zysku.
- **Nie powtórzył się opis zwykłego tekstu.** Wiemy tylko, że reguła słabo oddaje tam zachowanie głowicy, a sama głowica prawie nie wpływa na błąd.

## Dlaczego ta para waży tak mało

To dodatkowe sprawdzenie na 16 ciągach roboczych, zrobione po wyborze pary. Nie zmienia ocen.

| Wyłączone głowice „co było potem” | Szkoda | Część zysku |
|---|---:|---:|
| 20 najsilniejszych, każda osobno, suma | 0,16 nata | 1% |
| 20 najsilniejszych naraz | 1,05 nata | 8% |
| 40, 80 i 160 najsilniejszych naraz | (liczy się) | (liczy się) |

- **Głowice częściowo się zastępują.** Wyłączone naraz szkodzą ponad 6 razy bardziej, niż wynika z sumy pojedynczych szkód.
- Tych samych 20 głowic w pierwszym przejściu daje 0,47, a w drugim 0,51 nata. Razem to prawie tyle, co obie grupy naraz. **Między przejściami zastępowania więc prawie nie widać.**
- (wniosek po ostatnim sprawdzeniu)

## Ograniczenia

- Wybór szukał małych zestawów, do 6 klocków. Kandydatów wskazywała uwaga, więc głowice powtarzające tekst inną drogą mogły nam umknąć.
- Trzy liczby reguły dobrano dla 38/27 na tekstach roboczych: 100, 100 i 1. Innych prób nie było, bo nie zmieniłyby one szkody z wyłączenia.
- K5 obejmuje użycia warstw 36–38, w których leży para, a nie cały model.
- Zbadaliśmy tylko angielską Wikipedię i losowe ciągi. Liczyliśmy w chmurze na 4 rdzeniach CPU. Laptopa nie sprawdzano.
- Restarty kontenera przerwały dwa razy obliczenia na tekstach roboczych. Wznowiliśmy je od ostatniego zapisu. Pomiar końcowy przebiegł raz, bez przerwy.

## Co dalej

(po sprawdzeniu raportu)

## Powtórzenie

`MODEL` to katalog z plikami Nanbeige z rewizji podanej w kryteriach, a `WIKI` jak w poprzednich rundach. Katalog `nan` musi istnieć. Potrzeba 16 GB pamięci i około 4 godzin na 4 rdzeniach.

```sh
python research/puzzle/nan_test.py kandydaci MODEL WIKI nan
python research/puzzle/nan_test.py liczby MODEL WIKI nan
python research/puzzle/nan_test.py proba MODEL WIKI nan
python research/puzzle/nan_test.py licz MODEL WIKI nan
python research/puzzle/nan_test.py podsumuj nan nan/wynik.json
python research/puzzle/eksport_nan.py MODEL aim-nan 36 38
cd aim-nan && python ../aim.py convert smol.onnx --multi -o smol.aim && cd ..
python research/puzzle/opis_nan.py buduj aim-nan
python research/puzzle/opis_nan.py zapisy MODEL WIKI aim-nan
python research/puzzle/opis_nan.py sprawdz MODEL WIKI aim-nan nan/k5.json
```

Trzy pierwsze polecenia zapisują wybór na nowo w `wyniki/nanbeige-wybor.json`. Żeby powtórzyć sam pomiar, zacznij od `licz`.

Opis w AIM: [indukcja3.aim](aim/indukcja3.aim). Surowe liczby: [nanbeige.json](wyniki/nanbeige.json) i [nanbeige-wybor.json](wyniki/nanbeige-wybor.json).
