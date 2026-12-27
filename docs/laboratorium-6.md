# Po spotkaniu · AIM Lab 06

Masz luźne notatki z zebrania rodziców, spotkania klubu albo przygotowań do wyjazdu? Wklej je do okna. Program podzieli wypowiedzi na **zadania, decyzje, pytania i tło**. Sprawdź propozycje, oznacz zakończone sprawy i zapisz listę w Markdown. Każda wypowiedź pozostaje w oryginalnym brzmieniu.

[Przykładowa notatka](../examples/lab6/piknik.txt) · [Wynik do przeczytania](../examples/lab6/piknik.md) · [Co pokazało badanie użytkowania AI](badanie-modeli.md)

![Przegląd przykładowej notatki z zaznaczonym zadaniem zamówienia wody](../examples/lab6/studio.png)

## Uruchomienie

W Windows po [instalacji AIM](cli.md) kliknij dwukrotnie [Po-spotkaniu.cmd](../examples/lab6/Po-spotkaniu.cmd). Skrót szuka Pythona w `.venv` projektu, potem korzysta z polecenia `python`. Możesz przeciągnąć plik TXT na skrót. W aktywnym środowisku AIM z katalogu głównego projektu możesz też wykonać

```powershell
python examples/lab6/notes.py
```

Okno wymaga Tk. Dostarczone modele działają na CPU, bez API, kluczy i dostępu do sieci. Przykład używa autorskich danych. Aplikacja nie wysyła wiadomości, nie ustawia terminów i nie odczytuje automatycznie schowka.

## Praca z własną notatką

1. Kliknij **Wyczyść** i wklej tekst albo użyj **Otwórz TXT** (`Ctrl+O`). Program czyta zwykły tekst UTF-8 do 50 000 znaków i 500 wypowiedzi.
2. Wybierz **Uporządkuj** (`Ctrl+Enter` w polu tekstowym). Każdy wiersz może zawierać kilka zdań. Program rozdziela je po kropce, pytajniku lub wykrzykniku, gdy następne słowo zaczyna się wielką literą. Jeśli skróty powodują błędne podziały, wyłącz **Rozdzielaj zdania w wierszu** i wpisz każdą sprawę osobno.
3. Zacznij od **Wszystko**. Kolumna **W.** wskazuje wiersz tekstu źródłowego. Filtr **Czas** wybiera m.in. wzmianki o dniach tygodnia, datach lub godzinach. Obejmuje również przeszłość. Program nie wyznacza konkretnego terminu ani nie sprawdza poprawności kalendarzowej dat.
4. Kliknij wypowiedź. Pod tabelą zobaczysz jej treść, sugestię AIM i przyciski zmiany kategorii. Przy zadaniu możesz zaznaczyć **Zrobione**. Przeniesienie zadania do innej kategorii wyłącza to oznaczenie. Uważaj na wyróżnione przeczenia oraz na pominięte zadania w **Tle**.
5. Użyj **Kopiuj listę** lub **Zapisz listę .md** (`Ctrl+S`). Eksport obejmuje wszystkie kategorie, także niewidoczne pod filtrem. Zadania mają pola `[ ]` lub `[x]`. Skopiowany tekst trafi do schowka systemowego. Przed przekazaniem komuś pliku sprawdź, czy treść można udostępnić.

Po zmianie źródła eksport wymaga ponownego uporządkowania. Powtórne obliczenie po edycji zastępuje ręczne oznaczenia. Program ostrzega o niezapisanych poprawkach. Zapisany Markdown zawiera uporządkowany wynik. Nie przechowuje historii korekt ani kolejności źródłowej między grupami. Zachowaj osobno wejściowy TXT.

## Bez okna

```powershell
python examples/lab6/notes.py --markdown
python examples/lab6/notes.py moja-notatka.txt --rows --model safetensors --markdown
```

Pierwsze polecenie porządkuje notatkę o pikniku i wypisuje wynik na standardowe wyjście w UTF-8. Drugie traktuje każdy wiersz jako całość i wybiera wykonawcę SafeTensors. Domyślna wersja używa [notes.onnx](../examples/lab6/notes.onnx). Możesz również wybrać [notes.safetensors](../examples/lab6/notes.safetensors) w oknie przez uruchomienie bez `--markdown` z opcją `--model safetensors`.

## Jaką pracę wykonuje AIM?

[Warstwa wejścia](../examples/lab6/organizer.py) zachowuje tekst i numer wiersza, dzieli notatkę i zamienia wypowiedź na wektor 16 bitów zapisanych w osobnych bajtach. Korzysta z [jawnego słownika](../examples/lab6/features.json), końcówek wyrazów i prostych wzorców dat i godzin. Wektor nie zawiera całych słów ani pełnej kolejności wyrazów. Ten klasyfikator ma ograniczony słownik języka polskiego.

| Indeksy od zera | Cechy w kolejności |
|---|---|
| 0–3 | Pytajnik, początkowe słowo pytające, oznaczenie zadania, rozkaz |
| 4–7 | Zapowiedź wykonania, konieczność, decyzja, wybór |
| 8–11 | Zakończenie, przeczenie, słowna wzmianka czasu, godzina lub data liczbowa |
| 12–15 | Możliwy bezokolicznik, prośba, kontekst informacyjny, odwołanie |

[Program notes.aim](../examples/lab6/notes.aim) czyta rekord `Line`. Najpierw odrzuca wartości większe od 1. Pytajnik daje pytanie, a sygnał zakończenia lub odwołania bez pytajnika kieruje wypowiedź do tła. Pozostałe wypowiedzi klasyfikuje wytrenowana sieć liniowa `intent`. Drugim wynikiem jest maksimum obu cech czasu. Graf zwraca dwa bajty, długość 2 i status 0.

| Para bajtów | Przykład |
|---|---|
| `[0,0]` | „Zaproszenia są już gotowe.” |
| `[1,1]` | „Zamów wodę do piątku.” |
| `[2,0]` | „Wybieramy polanę przy stawie.” |
| `[3,0]` | „Kto odbierze klucze?” |
| `[255,0]` | Przynajmniej jedna flaga ma nieprawidłową wartość. |

Pierwszy bajt oznacza kolejno 0 dla tła, 1 dla zadania, 2 dla decyzji i 3 dla pytania. Drugi informuje o wzmiance czasu. Python zaznacza do sprawdzenia zadania zawierające przeczenia, obsługuje korekty i przygotowuje Markdown. Program nie generuje nowych treści i nie dopisuje wykonawców.

### Samodzielne uruchomienie grafu

Wejście modelu ma kształt `uint8[B,16]`, wyjście `uint8[B,2]` oraz `length` i `status` typu `int64[B]`. Przekazuj obliczone cechy. Do tekstu służy powyższa aplikacja. Wygodnie użyć `--json`, bo niektóre surowe bajty są niewidoczne w terminalu.

```powershell
python aim.py run examples/lab6/notes.onnx --bytes 0 0 0 1 0 0 0 0 0 0 1 0 0 0 0 0 --json
python aim.py verify examples/lab6/notes.aim --rows examples/lab6/notes.csv --json
python aim.py test examples/lab6/notes.aim examples/lab6/notes.test.csv
```

Pierwsze polecenie zwraca `"bytes": [1, 1]`. Plik CSV ma po jednym rekordzie na wiersz przykładu o pikniku. Dziesiąty przypadek w pliku testowym sprawdza nieprawidłową flagę.

## Na ile można zaufać wynikom?

Liniowy klasyfikator wytrenowano od początku na [96 autorskich zdaniach](../examples/lab6/train.tsv), po 24 na kategorię. [Oddzielny zbiór kontrolny](../examples/lab6/audit.tsv) zawiera 40 innych zdań tego samego autora, po 10 na kategorię. W całym programie trafna była kategoria **32 z 40 wypowiedzi**. Ten wynik nie mierzy trafności wykrywania czasu. To mała próba przygotowana na potrzeby przykładu i nie pozwala przewidzieć skuteczności dla innych autorów lub języków.

| Oczekiwana kategoria | Wynik Tło | Zadanie | Decyzja | Pytanie |
|---|---:|---:|---:|---:|
| Tło | 9 | 1 | 0 | 0 |
| Zadanie | 3 | 7 | 0 | 0 |
| Decyzja | 2 | 0 | 8 | 0 |
| Pytanie | 1 | 1 | 0 | 8 |

Przykładowo „Ania nie kupi napojów” trafia błędnie do zadań, a „Po spotkaniu wyślijcie podsumowanie” do tła. Różne formy wyrazów i negacja potrafią zmienić znaczenie mimo podobnych cech. Dlatego nie ukrywamy tła i nie wykonujemy automatycznie sugerowanych zadań.

## Testy i trening

```powershell
python examples/lab6/train.py --audit
python -m unittest discover -s tests -p test_lab6_notes.py -v
```

Pierwsze polecenie sprawdza obydwa pliki wynikowe bez treningu i wypisuje pomyłki. Testy porównują świeżą kompilację i dostarczone modele w obu formatach dla wszystkich 65 536 kombinacji binarnych cech. To test zgodności wykonawców. Trafność językową sprawdzamy osobno na zdaniach.

Aby odtworzyć wagi po zmianie przykładów treningowych, wykonaj poniższe polecenia. Nadpiszą lokalne pliki wynikowe w `examples/lab6`.

```powershell
python examples/lab6/train.py
python aim.py build examples/lab6/notes.aim
python examples/lab6/train.py --audit
```

[Trening](../examples/lab6/train.py) stosuje regresję wieloklasową z pełnym gradientem, startem od zer, 1500 krokami i regularyzacją L2. Zapisuje [intent.safetensors](../examples/lab6/intent.safetensors), który kompilator dołącza do programu. Zmiana słownika wymaga zgodnego przygotowania cech w każdym kliencie i ponownego treningu. Testy trafności opisują wyłącznie dostarczoną wersję.
