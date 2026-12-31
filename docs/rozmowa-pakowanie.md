# AIM 13.0 • Co zmierzyć przed obietnicą terminu?

Model szacuje czas z aktywnych wag. Czat dodatkowo sprawdza **wszystkie wytłumaczenia zgodne z pomiarami** w zadanej małej rodzinie. Dzięki temu może zaproponować inne pytanie niż „zmierz jeszcze raz to samo”.

## Wypróbuj w terminalu

Utwórz nowy projekt na fikcyjnych danych. Jeśli pracujesz bez instalacji, zastąp `aim` przez `python aim.py`.

```sh
aim generation init Paczki --source demos/generations/packing.gen --simulator
aim generation chat Paczki
```

Wpisuj kolejno

```text
Czy zdążę spakować trzy kruche paczki w osiem minut?
Zajęło mi dziewięć minut.
Tak, sprawdź poprawkę.
Pokaż, co się zmieni przy terminie 15 minut.
```

Pierwsza prognoza to sześć minut. Przed pomiarem hipotezy dopuszczają 3–27 minut, więc nie ma podstaw do obietnicy. Potwierdzenie zapisuje skład i czas. Prośba o porównanie sprawdza wariant bez aktywacji. Dopiero `/przyjmij KWIT` z identyfikatorem podanym przez czat uruchomi poprawioną wersję. `OK`, `Tak` i potwierdzenie zakończone pytajnikiem nie udzielają zgody.

To kontrolowany język poleceń. Skróty działają też w `--ask`, które można powtórzyć w jednym wywołaniu.

```sh
aim generation chat Paczki --ask "termin 0 3 0 8" --ask "pytanie" --json
```

- `termin A B C LIMIT` pyta o czas zwykłych, kruchych i prezentowych paczek. Liczby sztuk wynoszą od 0 do 6, co najmniej jedna jest dodatnia. Termin jest w minutach. Możesz pominąć limit i użyć wartości `--deadline`, domyślnie 15.
- `pytanie` sugeruje pomiar dla całego zakresu zamówień. Bez wcześniejszego kontekstu pokazuje także przykład (1,3,1).
- `pomiar A B C MINUTY` przygotowuje próbę. Dopiero następujące bezpośrednio `/sprawdz` lub „Tak, sprawdź poprawkę” zapisuje dane. `/porownaj ID` prosi o ocenę. W prywatnym projekcie dołącz niezależny plik przez [osobne polecenie porównania](pokolenia.md).
- `/pomoc` i `/koniec` pokazują dostępne skróty i kończą rozmowę. Temat oraz niezatwierdzona propozycja nie są przenoszone do kolejnej sesji.

## Jak program wybiera pytanie

Pełny przykład działa bez ręcznego przepisywania identyfikatorów w `python demos/generations/demo.py`. Wykorzystuje cztery fikcyjne pomiary i czasy jednostkowe od 1 do 9 minut. Za obecność wszystkich trzech rodzajów może dochodzić 0–3 minut za całe zamówienie. Hipotez jest 2916. [AIM](../aim_lang/learn/generations_model.py) liczy czasy wszystkich 997 272 par hipoteza–zamówienie w SafeTensors i ONNX. [Python](../aim_lang/learn/generations_chat.py) odrzuca hipotezy niezgodne z pomiarami i wylicza przedziały.

Jeżeli cały przedział mieści się w terminie, werdykt to `YES`. Jeżeli nawet dolny koniec jest za późny, wynik to `NO`. Przedział po obu stronach progu oznacza `UNKNOWN`. Gdy nie pasuje żadna hipoteza, wynikiem jest `CONFLICT`, bez obietnicy i automatycznej zmiany modelu.

Po pierwszej mieszanej obserwacji czat preferuje osobny pomiar rodzaju najliczniejszego w tej partii, jeśli potrafi on rozróżnić hipotezy. Następnie wybiera najkrótszą użyteczną serię, największą rozpiętość prognoz, najmniej sztuk i kolejność A, B, C. Po czterech pomiarach z [próby Claude’a](proba-terminu-13.md) otrzymujemy 46 odpowiedzi „tak”, 290 „nie” i 6 wstrzymań dla terminu 15 minut. Pytanie dotyczy jednej sztuki każdego rodzaju.

```python
from aim_lang.learn.generations_chat import advise

events = [(1, 3, 0, 11), (0, 3, 0, 9), (0, 0, 2, 8), (0, 0, 5, 20)]
print(advise(events)["question"])
print(advise(events, tolerance=1)["question"])
print(advise(events + [(1, 1, 1, 10)])["bonuses"])
```

Przy dokładnym pomiarze kompletu równym 10 minutom zostaje jeden zgodny dodatek, 1 minuta. Gdy żadna hipoteza bez dodatku nie pasuje, czat sugeruje sprawdzenie tej cechy. To jedna przewidziana z góry możliwość. Przykład dla bieżących czasów (2,3,4), kiedy pozostał budżet na aktywację i sposób wybrania pomiaru zależał od wcześniejszej wersji, wygląda tak

```sh
aim generation propose Paczki 1 1 1 10 --extend --derived --confirm
```

Potrzebujesz odrębnych zgód na porównanie i aktywację oraz kontroli. Użyj świeżych danych kontrolnych dla prywatnego procesu. Dołączenie dodatku na podstawie błędnego pomiaru może prowadzić do fałszywych obietnic. Przypadek awarii zaniżonej tolerancji jest objęty testem.

## Gdy stoper się myli

```sh
aim generation chat Paczki --tolerance 1 --scope clock --repeats 2 --minutes 30
```

Tolerancja jest całkowitą liczbą minut 0–165, domyślnie 0. Dotyczy nowych pomiarów i wyboru następnego pytania. Każdy zapisany pomiar zachowuje wcześniejszą tolerancję i źródło rozrzutu. `--repeats` ogranicza liczbę odrębnych zamówień w serii do 1–16, domyślnie do jednego. `--minutes` wyznacza górny budżet prognozowanej pracy.

- `clock` oznacza jeden odczyt na całą serię. Różnica skrajnych czasów serii musi przekroczyć dwukrotność błędu stopera. W przeciwnym razie obie prognozy mogą pasować do tego samego wyniku.
- `process` oznacza zmienność poszczególnych zleceń. Błąd rośnie z liczbą zamówień, a sam dłuższy pomiar nie rozdzieli nakładających się przedziałów.
- `unknown` wstrzymuje obietnice i pytania do ustalenia przyczyny. Czasy są w minutach, mieszane jednostki są odrzucane.

Po pierwszych czterech dokładnych pomiarach i odczycie 10 ±1 min dla kompletu pozostają 3 hipotezy. Możesz sprawdzić `seria 1 1 1 2 20` przy `--repeats 2`. To **dwa osobne zamówienia**, jeden odczyt 20 minut i analiza bez zapisu. Jedno zamówienie (2,2,2) dostałoby dodatek tylko raz. Przy budżecie poniżej 22 minut program nie zaproponuje tej serii. Bez rozstrzygającego pomiaru lub po uzgodnieniu wszystkich decyzji czat kończy automatyczne pytania.

Uruchom `python -W error -m unittest tests.test_generations_chat`. [Testy](../tests/test_generations_chat.py) obejmują dialog, brak dorozumianej zgody, niezgodne odczyty, źródło błędu, różne jednostki i budżet użytkownika. Nie badano trafności na rzeczywistych zamówieniach.
