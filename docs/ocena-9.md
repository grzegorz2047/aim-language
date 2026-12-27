# Ocena polskiej pisowni w AIM 9

**W domyślnym trybie proponujemy n-gramy.** Na 3648 odłożonych wypowiedziach sieć kontekstowa nie spełniła warunku poprawy względem prostszej metody. Użyj `aim text scan notatka.txt --method network`, aby wypróbować jej podpowiedzi. Żadna metoda nie powinna bez nadzoru zastępować poprawnych słów.

## Co zmierzyliśmy

Dodatkowy model badawczy wytrenowano lokalnie na 17 742 zdaniach. Zawierał 52 459 form oraz 27 690 wystąpień treningowych z więcej niż jedną formą. Walidacja obejmowała 2191 zdań. Do repozytorium dołączamy mały model na własnych przykładach. **Wyników z tabeli nie przypisuj temu modelowi demonstracyjnemu.** Dane z zewnątrz oraz uczone na nich wagi pozostają poza paczką.

Przed otwarciem testu zapisaliśmy [protokół](../examples/evaluation9/protocol.json) w rewizji `32b6bdc`. Spośród metod spełniających na walidacji limit szkodliwych zmian wybrano n-gramy dla obu profili z brakami i słownik dla czystego tekstu. Wybrany wariant bez kontekstu dla niejednoznacznych słów to słownik. Test obejmuje wszystkie wiersze po filtracji. Każdy oceniono trzykrotnie. Odmowa i brak poprawnej propozycji są liczone jako nietrafienie przy brakującym znaku. Przy REVIEW użytkownik widzi oryginał. Wyniki dotyczą pierwszej sugerowanej formy przed interwencją człowieka.

| Usunięte znaki | Metoda | Odzyskane słowa | Zbędne zmiany poprawnych słów | Dokładne zdania / 3648 |
|---|---|---:|---:|---:|
| Żadne | Słownik | — | 0,72% | 3403 |
| Żadne | N-gramy | — | 0,69% | 3415 |
| Żadne | Sieć | — | 0,78% | 3387 |
| Losowo 40% | Słownik | 79,61% | 0,79% | 2587 |
| Losowo 40% | N-gramy | 79,73% | 0,75% | 2606 |
| Losowo 40% | Sieć | 79,27% | 0,84% | 2585 |
| Wszystkie | Słownik | 79,81% | 0,91% | 1951 |
| Wszystkie | N-gramy | 80,00% | 0,87% | 1975 |
| Wszystkie | Sieć | 79,89% | 0,98% | 1982 |

W profilu pełnych braków sieć odzyskała 10 055 z 12 586 słów. N-gramy odzyskały 10 069. Sieć zmieniła niepotrzebnie 238 poprawnych wyrazów, a n-gramy 210. Do kolejki REVIEW sieć skierowała 2573 przypadki, w tym 34 poprawne wyrazy z błędnym zwycięzcą rankingu. Podobny koszt przeglądu ma metoda n-gramowa (2485, w tym 0 takich zwycięzców). W [wynikach](../examples/evaluation9/results.json) są także porównania z wersją bez kontekstu i wariantem znakowym Ogonka, liczby nieznanych słów i dostępność poprawnych form.

## Gdzie kontekst pomaga

Dla wszystkich braków w 1462 wypowiedziach o kalendarzu, alarmach, listach i e-mailach sieć poprawiła 83,33% słów, a n-gramy 82,13%. Różnica +1,20 pp ma 95-procentowy przedział od +0,57 do +1,83 pp. Wynik ogólny to −0,11 pp (od −0,35 do +0,12). Przy częściowych brakach wynik ogólny to −0,46 pp (od −0,78 do −0,12). Na 4245 niejednoznacznych wystąpieniach z poprawną formą na liście, w profilu pełnych braków, sieć poprawiła wybór wobec słownika o 0,12 pp (od −0,87 do +1,08). Wymagano +5 pp. Nie zmienialiśmy progów po obejrzeniu wyników.

Jednostka losowania to jedna publiczna wypowiedź, z tymi samymi słowami we wszystkich metodach. Użyto 2000 powtórzeń bootstrapu i ziarna 9081. Przybliżenie dla poprawy wyboru o 5 pp przy mocy 80% i dwustronnym poziomie 5% dało na walidacji 196 dokumentów dla pełnych braków, 303 dla częściowych. To oszacowanie dotyczy jednego kryterium. Nie przesądza o mocy w podgrupach ani o jakości na wielozdaniowych dokumentach. Korpus poleceń to publiczny odpowiednik zadań, w tym zapytania. Nie badano tu osób pracujących z aplikacją ani ich prywatnych notatek.

## Powtórzenie bez publikowania korpusów

1. Przygotuj lokalny katalog `dist/eval9`. Z [UD Polish-PDB r2.19](https://github.com/UniversalDependencies/UD_Polish-PDB/tree/r2.19) pobierz trzy pliki `pl_pdb-ud-{train,dev,test}.conllu` jako odpowiednio `train.conllu`, `dev.conllu` i `test.conllu`. Autorzy to Alina Wróblewska, Daniel Zeman, Jan Mašek i Rudolf Rosa. [Opis zbioru i warunki CC BY-NC-SA 4.0](https://universaldependencies.org/treebanks/pl_pdb/index.html). Wykorzystano pole tekstowe. Słownik to zliczone formy z podziału treningowego, bez dodatkowego słownika morfologicznego.
2. Z [Amazon Science MASSIVE pl-PL](https://huggingface.co/datasets/AmazonScience/massive/tree/c05d5af1ae9e871e9eb510031151d2744151b5ac/pl-PL) (FitzGerald i in., CC BY 4.0) zapisz `test/0000.parquet` oraz `validation/0000.parquet` jako `test.parquet` i `validation.parquet`. Oba służą wyłącznie do testu. Wybrano scenariusze calendar, email, lists, alarm. Do wykluczenia dawnych prób potrzebujesz też [pliku LFG](proba-ogonka.md) pod `dist/aim-89/pl_lfg-ud-train.conllu`. Żaden jego wiersz nie wchodzi do nowego testu.
3. Uruchom polecenia z katalogu projektu. Wymagane są instalacja AIM oraz DuckDB do odczytu Parquet. Porównaj liczebności i skróty z protokołem. Skrypt odrzuca zbliżone wiersze po normalizacji cyfr, znaków diakrytycznych i porównaniu sygnatur z pominięciem jednego wyrazu przy co najmniej sześciu słowach. Heurystyka nie usuwa każdego podobieństwa semantycznego.

```sh
python -m pip install duckdb
python tools/text9_data.py
aim text train dist/eval9/train.txt --valid dist/eval9/dev.txt -o dist/eval9/model
python tools/text9_score.py --model dist/eval9/model --lock dist/eval9/protocol.json
python tools/text9_score.py --model dist/eval9/model --lock dist/eval9/protocol.json --test dist/eval9/results.json
python -m unittest tests.test_evaluation9
```

Skrypt wymaga nowych plików wyjściowych. Dla kolejnej próby modyfikowanych wag potrzebny będzie nowy, odłożony zbiór. Ocenę można odtworzyć, ale używanie jej do strojenia odebrałoby jej niezależność.
