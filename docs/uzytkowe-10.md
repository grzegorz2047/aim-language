# Trzy codzienne zadania w AIM

**Znajdź zdanie w dokumencie, przelicz przepis na inną formę i wybierz obiad z tego, co masz.** Każdy program jest gotowy w dwóch formatach i działa bez sieci na AIM 9.0. Powstały z [próśb znalezionych w sieci](przyklady-z-sieci.md), sprawdzonych 27 grudnia 2026 r. Wszystkie dane w przykładach są fikcyjne. Autorem programów i testów jest Claude.

Po [instalacji](cli.md) uruchamiaj polecenia z katalogu projektu. Twoje pliki są tylko czytane. Zapisuj je jako tekst UTF-8, a tabele z kolumnami rozdzielonymi tabulatorem.

## Gdzie to napisano?

Punktem wyjścia było [zgłoszenie o numerach stron PDF w Firecrawl](https://github.com/firecrawl/firecrawl/issues/3800). Pusta strona też ma swój numer, więc tekst po niej nie może „przeskoczyć” o stronę wcześniej.

```sh
python examples/use10/uzyj.py gdzie examples/use10/regulamin.txt "zwrot towaru"
```

```text
OK strona 3, wiersz 2
    Masz 14 dni na «zwrot
    towaru» bez podania przyczyny.
```

Druga strona tego [regulaminu](../examples/use10/regulamin.txt) jest pusta. Cytat przechodzi do następnego wiersza, a mimo to zostaje znaleziony. Wielkość liter i liczba odstępów nie mają znaczenia. Spróbuj teraz słowa `dni`. Występuje trzy razy, dlatego program pokaże wszystkie miejsca i zapyta, które masz na myśli.

**Sprawdź później, czy cytat jest aktualny.** Zapisz kartę źródła, a po zmianie pliku uruchom drugie polecenie.

```sh
python examples/use10/uzyj.py gdzie examples/use10/regulamin.txt "zwrot towaru" --zapisz karta.json
python examples/use10/uzyj.py gdzie examples/use10/regulamin.txt --sprawdz karta.json
```

| Odpowiedź | Znaczenie |
|---|---|
| `OK` | Cytat jest w tym miejscu. Przy sprawdzaniu karty znaczy to też, że plik się nie zmienił. |
| `ODŚWIEŻ` | Cytat nadal istnieje, ale plik jest inny. Przeczytaj fragment jeszcze raz i zapisz nową kartę. |
| `CZĘŚĆ SŁOWA` | Znaleziono litery wewnątrz dłuższego słowa, np. `kot` w `kotwica`. |
| `BRAK` | Na żadnej stronie nie ma tego tekstu. |

Karta powstaje tylko po znalezieniu pełnego cytatu i nie zastępuje istniejącego pliku. Przy dużej liczbie trafień zobaczysz pierwsze 20.

Program czyta tekst UTF-8, w którym strony rozdziela znak końca strony (bajt 12). Tak zapisuje je na przykład `pdftotext`. Samego PDF nie otworzy, a skan wymaga wcześniejszego OCR. Cytat ma do 48 bajtów i musi leżeć na jednej stronie. Podobne znaczenie zapisane innymi słowami nie zostanie znalezione.

## Zmień tortownicę

[Pytanie dotyczyło przepisu na formę 8 cali](https://www.reddit.com/r/Baking/comments/1tr6jko/help_with_recipe_scaling/), a w domu była forma 6 cali. Liczy się pole koła, więc zamiast 160 g mąki potrzeba 90 g, nie 120 g.

```sh
python examples/use10/uzyj.py forma examples/use10/ciasto.tsv --z 8 --na 6 --cale
```

```text
Mnożnik 0,56
mąka: 160 → 90 g
masło: 125 → 70,3 g
cukier: 100 → 56,3 g
proszek do pieczenia: 5 → 2,8 g
jajka: 3 → 1,7 szt.
```

Bez `--cale` podajesz centymetry, np. `--z 20 --na 24`. [Plik z przepisem](../examples/use10/ciasto.tsv) możesz edytować w arkuszu i zapisać jako tekst z tabulatorami. Ilości to liczby całkowite, dlatego zamiast 0,5 kg wpisz 500 g. Każda jest liczona dokładnie i zaokrąglana raz, do jednej dziesiątej.

Średnica może mieć od 5 do 60, z jednym miejscem po przecinku. Obie formy muszą być okrągłe, a ciasto tak samo wysokie i z tej samej liczby warstw. Program nie zmienia czasu ani temperatury pieczenia. Mniejsze ciasto może być gotowe wcześniej, więc sprawdź je przed końcem.

## Zużyj zapasy

[Osoba planująca posiłki chciała kupować mniej i nie wyrzucać resztek](https://www.reddit.com/r/MealPrepSunday/comments/1rfmx8q/is_there_actually_a_meal_planning_tool_that/). Wpisz własne dania, zapasy i produkty, które trzeba zużyć szybko.

```sh
python examples/use10/uzyj.py zapasy examples/use10/kuchnia.tsv --osoby 2 --czas 40 --piekarnik
```

```text
Danie „Makaron z serem”. Nic nie kupuj.
Od 45 min: danie „Zapiekanka z cukinią”
```

Druga linia mówi, kiedy dodatkowy czas zmieni najlepszy wybór. Zapiekanka zużyłaby pilne pomidory i cukinię, ale trwa 45 minut. Podaj `--czas 45` i sprawdź. Przy `--czas 20` żadne danie nie pasuje, a program podpowie, że pierwsze zmieści się w 25 minutach.

W [pliku kuchni](../examples/use10/kuchnia.tsv) wiersz `mam` zawiera zapasy, a `pilne` jedynki przy produktach do szybkiego zużycia. W kolumnie `piekarnik` wpisz 1, gdy danie go wymaga, albo 0. Czas dania to od 1 do 255 minut. Dalej jest do sześciu dań i sześciu produktów, z ilościami **na jedną osobę**. Jednostkę wybierasz dla każdego produktu osobno, np. sztuki albo setki gramów.

Kolejność wyboru jest stała.

1. Jak najmniej rodzajów produktów do kupienia.
2. Jak najwięcej pilnych produktów w daniu.
3. Jak najwięcej innych produktów z zapasu.
4. Przy remisie wyższa pozycja na liście. Program napisze, że był remis.

To porównanie Twoich dań, bez wiedzy o alergiach, diecie i świeżości. Ilość pilnego produktu nie wpływa na wynik, liczy się samo jego użycie.

## Co liczy model, a co aplikacja

| Program | Model AIM | Skrypt [uzyj.py](../examples/use10/uzyj.py) |
|---|---|---|
| [gdzie.aim](../examples/use10/gdzie.aim) | Porównuje cytat z jednym miejscem tekstu, odróżnia pełny cytat od części słowa i nowej wersji pliku. Wiele miejsc w jednej partii. | Dzieli tekst na strony, wyrównuje odstępy i litery, rozpoznaje granice słów, zaznacza cytat, zapisuje kartę. |
| [tortownica.aim](../examples/use10/tortownica.aim) | Sprawdza zakres i jednostki, liczy proporcję i zaokrągla. | Czyta przepis i dopisuje nazwy. |
| [zapasy.aim](../examples/use10/zapasy.aim) | Wybiera danie, liczy zakupy i najbliższy próg czasu. | Zamienia numery na nazwy. |

Bezpośrednie wejście do modeli pokazują pliki `*.test.csv`, np. dla tortownicy.

```sh
python aim.py test examples/use10/tortownica.aim examples/use10/tortownica.test.csv
```

## Jak to sprawdzono

```sh
python -m unittest tests.test_use10
```

Oba formaty dają te same odpowiedzi. Porównujemy je z osobnymi obliczeniami. Wyszukiwanie sprawdza wyrażenie regularne na 400 losowych dokumentach, przepisy obliczenia na ułamkach, a wybór dania przegląd każdej minuty do 255 dla 1200 losowych kuchni. Osobne przypadki obejmują pustą stronę, zmianę jednego bajtu cytatu i pliku, remis oraz próg 45 minut.

Pierwsza wersja wyszukiwarki czytała tekst bajt po bajcie. Na 683 bajtach potrzebowała około 22 sekund w ONNX, dlatego obecny program ocenia wiele miejsc naraz. Nie sprawdzaliśmy jeszcze, czy instrukcja jest zrozumiała dla osób spoza zespołu.

[Lista zgłoszonych potrzeb](przyklady-z-sieci.md) · [Nocna zmiana](nocna-zmiana.md) · [Plan 10.0](plan-10.0.md)
