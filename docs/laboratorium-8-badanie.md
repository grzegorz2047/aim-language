# Po co Dublety? Badanie potrzeb i próba jakości

**Odczyt źródeł 27 grudnia 2026 r.** Szukałem pytań osób porządkujących kolekcje zdjęć, zwłaszcza próśb o porównywanie treści mimo różnych rozmiarów, nazw plików i folderów. Wybrałem [lokalną aplikację do przeglądu podobnych zdjęć](laboratorium-8.md). Najważniejsza decyzja projektowa to pokazanie obu obrazów i pozostawienie oceny użytkownikowi.

## Co wynika z pytań użytkowników

| Sygnał | Wpływ na aplikację |
|---|---|
| W marcu 2026 autor [pytania o zestawienie zdjęć obok siebie](https://www.reddit.com/r/DataHoarder/comments/1rqgb28/) opisywał obawę o pomyłki przy dużym zbiorze. | Dwa podglądy, powiększenie tego samego miejsca i mapa różnic. Lista wskazań służy do przeglądu. |
| W lipcu 2026 w [dyskusji o porządkowaniu kopii zapasowych](https://www.reddit.com/r/DataHoarder/comments/1usgq5b/what_do_you_use_to_find_duplicates/) autor doprecyzował, że chce sam wybierać pliki mimo różnej rozdzielczości. | Porównanie pomniejszonych siatek kolorów i kontrola szczegółów. Obok zdjęcia widać jego rozmiar i liczbę pikseli. Program zapisuje wybory i pozostawia pliki na miejscu. |
| W lipcu 2026 [inna osoba chciała porównać archiwum z posegregowanymi folderami](https://www.reddit.com/r/DataHoarder/comments/1uwmxuw/). | Tryb A × B nie porównuje ze sobą plików należących do tego samego zbioru. Można włączyć podfoldery. |
| W [pytaniu na Super User](https://superuser.com/questions/1832812/how-to-find-duplicate-images-possibly-with-different-resolutions) użytkownik pokazał trudność doboru miary przy dwukrotnej różnicy rozdzielczości. W [starszej dyskusji z 2018 r.](https://superuser.com/questions/1313818/how-to-check-for-two-visually-similar-images-in-a-directory-containing-many-sub) pojawił się przypadek kopii o niezgodnych nazwach w różnych podfolderach. | Model ocenia cechy obrazu, a nazwy plików służą do identyfikacji i raportu. |

To celowo dobrane publiczne wypowiedzi z dwóch serwisów. Dowodzą występowania takiej potrzeby, ale nie pozwalają oszacować liczby wyszukiwań ani popytu w Polsce. Nie prowadziłem sondy ani badania płatności. Istnieją dojrzałe rozwiązania. Przykładowo [dokumentacja Czkawki](https://github.com/qarmin/czkawka/blob/master/instructions/FAQ.md) opisuje obsługę wielu formatów i wariantów po obrocie. Dublety mają węższy zakres. Limit 2000 obrazów sprawia, że służą do sprawdzenia niewielkiej części kolekcji, ale nie odpowiadają na potrzebę skanowania całego wielkiego archiwum w jednym przebiegu.

## Jak mierzyłem skuteczność

Oba modele uruchomiłem na identycznych rekordach. [Skrypt próby](../examples/lab8/audit.py) można wykonać poleceniem `python examples/lab8/audit.py`. [Wyniki liczbowe](../examples/lab8/quality.json) dotyczą wyłącznie danych syntetycznych. Nie wykorzystywałem prywatnych folderów.

### Nowe próbki z generatora treningowego

Generator utworzył 4096 par z innym ziarnem niż w treningu, 8888 zamiast 804. Połowa to drobne zmiany jasności, kontrastu, zakłóceń lub barwy jednego obrazu. Druga połowa obejmuje inne sceny, odbicia, wyraźnie zmieniony fragment lub domieszkę obcej sceny. Definicja zgodności pochodzi z reguł generatora. Nie każdy użytkownik uznałby np. odbicie lustrzane za odrębne zdjęcie.

| Prawda według generatora | Pominięte | Pokazane do oceny |
|---|---:|---:|
| Różne obrazy | 2028 | 20 |
| Warianty tego samego obrazu | 0 | 2048 |

Dziewiętnaście z 20 fałszywych wskazań dotyczyło domieszki drugiej sceny. Ten pomiar wykorzystuje ten sam rodzaj danych co trening. Jego wyniku nie można przenieść na albumy fotograficzne. W prawdziwym katalogu liczba różnych par może wielokrotnie przewyższać liczbę faktycznych kopii, więc nawet rzadkie pomyłki mogą dać wiele nietrafionych wskazań.

### Osobna próba ilustracji

[Autorski rysunek latarni](../examples/lab8/harbor.png) ma wiele szczegółów, których nie zawiera generator treningowy. Dla 10 wersji przystani wykonano po dziewięć porównań. Każdy wiersz w tabeli obejmuje 10 par. Kolumna „Bliskie” sprawdza dodatkowy filtr aplikacji na siatce 32 × 32.

| Zabieg lub drugi obraz | Wskazania AIM | Bliskie |
|---|---:|---:|
| Kopia bez zmian | 10 | 10 |
| Pomniejszenie boków o połowę, próbkowanie punktowe | 10 | 0 |
| Zwiększenie jasności o 18 poziomów | 10 | 10 |
| Redukcja liczby poziomów koloru | 10 | 0 |
| Kadrowanie z każdej strony o 1/8 | 0 | 0 |
| Odbicie poziome | 0 | 0 |
| Ta sama ilustracja bez żaglówki | 10 | 0 |
| Inna linia brzegowa i otoczenie | 9 | 0 |
| Rysunek tukana zamiast przystani | 0 | 0 |

**Najważniejsza obserwacja** jest widoczna przy uruchomieniu programu. Warianty z łódką i bez niej trafiają do porównania, choć w jednym brakuje obiektu. Dokładniejsza kontrola zwraca uwagę na szczegóły. Zarazem potrafi ukryć zwykłą pomniejszoną kopię. Dlatego nie jest domyślnym filtrem.

Dodatkowo w Windows sprawdziłem odczyt tej samej ilustracji 800 × 520 w BMP i JPEG. Pliki miały 1 248 054 i 44 324 bajty. Program pokazał jedną bliską parę. To kontrola działania dekodera na jednym przykładzie. Do wiarygodnego oszacowania jakości na zdjęciach potrzebny jest odrębny, opisany zbiór rzeczywistych fotografii uwzględniający m.in. skany, zdjęcia seryjne, tekst, kompresję i kadrowanie.
