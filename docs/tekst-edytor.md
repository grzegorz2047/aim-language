# Polski tekst w AIM 9.0

[Model i dane](tekst-model.md) · [Uczenie na własnych poprawkach](tekst-strojenie.md) · [Niezależna ocena](ocena-9.md) · [Kontrola WWW](tekst-web.md)

Wklej notatkę do Notatnika AIM. W zdaniu „Za domem rosnie sad jabloniowy” zachowaj **sad**, a w „W tej sprawie orzekl sad okregowy” wybierz **sąd**. Przejrzyj propozycje, zapisz zaakceptowaną wersję i dopiero z niej wyodrębnij zadania. Aplikacja działa lokalnie. Żadne zadanie nie jest wysyłane ani rejestrowane w kalendarzu.

Po [instalacji](cli.md) otwórz `aim text studio`. W Windows możesz uruchomić [Notatnik.cmd](../examples/text9/Notatnik.cmd). Przy pracy z kodem źródłowym poniższe polecenia wykonaj z głównego katalogu repozytorium. Zamiast `python aim.py text` możesz użyć `aim text`.

## 8.5 • Zobacz zmianę, zanim ją zaakceptujesz

W oknie wybierz **Sprawdź**, zaznacz wiersz i wybierz pisownię. **Zostaw oryginał** pomija wskazaną poprawkę. **Cofnij** odwraca poprzedni wybór. Po zmianie oryginalnego tekstu wykonaj analizę jeszcze raz. **Zapisz TXT** tworzy osobny plik. Przycisk **Użyj do nauki** wymaga dodatkowej zgody i nie jest potrzebny do edycji.

W konsoli skorzystaj z [notatki demonstracyjnej](../examples/text9/notatka.txt).

```sh
python aim.py text scan examples/text9/notatka.txt
python aim.py text scan examples/text9/notatka.txt --json -o propozycje.json
python aim.py text scan examples/text9/notatka.txt --method network --backend onnx
```

Domyślna metoda konsoli i kolejki to `ngram`. [Próba na 3648 wypowiedziach](ocena-9.md) wskazała, że eksperymentalna sieć nie uzyskała wymaganej przewagi. Tamten pomiar dotyczył większego modelu badawczego. Dołączony demonstrator zna tylko 430 form. W obu trybach mogą się pojawić błędne podpowiedzi.

| Wynik | Co zrobić |
|---|---|
| KEEP | Zostaw słowo. Bez `--json` konsola pomija te wiersze. |
| SUGGEST | Sprawdź propozycję i świadomie wybierz ją albo odrzuć. |
| REVIEW | Oryginał pozostaje bez zmian. Przyjrzyj się dostępnym formom, ewentualnie wpisz własną pisownię. |

Przy słowie „Kontakt” model literowy podsuwa tu także błędną formę „Końtakt”. Gdy nie ma podstawy do wyboru, stan REVIEW pozostawia „Kontakt”. Numer przed podpowiedzią to zakres półotwarty w **bajtach UTF-8 oryginału**. Różnice końców wierszy między systemami zmieniają pozycje i skrót dokumentu.

Aby wybrać zmiany w konsoli, zachowaj w `propozycje.json` tylko zatwierdzone obiekty SUGGEST. W każdym pozostaw wszystkie pola i dodaj `"replacement"` równy `"suggestion"`. Zapisz listę jako `wybor.json`. Pusta lista `[]` pozostawi oryginał. Dla tej jednej przykładowej notatki możesz też odtworzyć wybór poniższym kodem Pythona.

```python
from pathlib import Path
import json

rows = json.loads(Path("propozycje.json").read_bytes())
approved = {"rośnie", "jabłoniowy", "orzekł", "sąd", "okręgowy", "Zamów", "wodę", "piątku"}
choices = [dict(row, replacement=row["suggestion"]) for row in rows
           if row["state"] == "SUGGEST" and row["suggestion"] in approved]
with Path("wybor.json").open("x", encoding="utf-8") as file:
    json.dump(choices, file, ensure_ascii=False)
```

```sh
python aim.py text accept examples/text9/notatka.txt wybor.json -o zatwierdzone.txt
python aim.py text tasks zatwierdzone.txt -o zadania.md
python aim.py text tasks zatwierdzone.txt --json -o zdania.json
```

Własną pisownię podaj w polu `replacement` i jawnie użyj `accept --manual`. W obu trybach wolno tylko dodać brakujące polskie znaki. Jeśli spróbujesz np. zmienić „sad” w „Sąd”, podmienić adres e-mail albo zaznaczyć ten sam wyraz dwa razy, program odrzuci cały wybór. Program zachowuje wszystkie wpisane wcześniej polskie znaki. Zmiana nawet jednego bajtu źródła po analizie unieważnia stary wybór. Wtedy wygeneruj nową listę. Zapis do istniejącego pliku kończy się odmową, więc podaj nową nazwę.

## 8.8 • Przerwij i wznów kolejkę

Przy zatrzymaniu na granicy `--limit` kolejka nie odczytuje kolejnego rekordu. Wywołaj polecenie ponownie bez limitu, aby dokończyć pracę lub potwierdzić koniec danych. Przygotuj plik UTF-8 TXT, po jednej notatce w wierszu, albo CSV z jedną kolumną `text` i nagłówkiem. W CSV tekst zawierający przecinek lub kilka wierszy obejmij cudzysłowami. Każdy rekord ma własny kontekst. Granica to 100 000 znaków w rekordzie, 100 000 rekordów i 64 MiB na plik.

```sh
python aim.py text queue examples/text9/notatka.txt --work moja-kolejka --limit 2
python aim.py text queue examples/text9/notatka.txt --work moja-kolejka
python aim.py text pending moja-kolejka --review-only -o do-sprawdzenia.jsonl
```

Pierwsze wywołanie zapisze dwa wiersze. Drugie wznowi czytanie i skończy z sześcioma. Postęp jest wypisywany na stderr. Możesz przerwać przez Ctrl+C i ponowić to samo polecenie. SQLite zapisuje kolejne grupy po 32 rekordy i końcową część. Przy nagłym przerwaniu ostatnia niezapisana grupa zostanie obliczona ponownie. Zmiana pliku wejściowego, metody albo wersji modelu blokuje wznowienie. W takim razie zacznij w nowym katalogu. Zrezygnuj z `--review-only`, aby dostać wszystkie wiersze razem z ich podpowiedziami. Każdy obiekt ma pole `id` liczone od 1, `text` i `changes`. Przechowuj katalog pracy i eksport jak własne notatki. Zawierają oryginalny tekst.

W [próbie lokalnej](../examples/text9/queue-results.json) powtarzaliśmy sześć przykładowych notatek z numerami. Zatrzymaliśmy pracę po 137 wierszach i sprawdziliśmy każdy numer oraz tekst po wznowieniu. Razem z inicjalizacją i zapisem 10 000 wierszy TXT zajęło 4,1984 s, a osobny przebieg CSV 2,9989 s. P95 analizy i serializacji wiersza przed zapisem wyniosło odpowiednio 0,3071 i 0,3036 ms. Szczyt zajętości pamięci procesu wyniósł 73 576 448 B łącznie z bibliotekami. Oba przebiegi były kompletne i w prawidłowej kolejności. Są to pojedyncze pomiary krótkich notatek na jednym komputerze, wykonane kolejno. Nie wyciągaj z nich wniosków o wyższości formatu. Powtórz próbę przez `python examples/text9/kolejka.py`.

## 8.9 • Od zatwierdzenia do zadań

**Zapisz listę zadań** korzysta z zaakceptowanej wersji notatki. W CLI plik przekazany do `tasks` jest traktowany jako zaakceptowany. W powyższym przykładzie do zrobienia będzie „Zamów wodę do piątku.”, a „Nie kup kawy.” trafi do sprawdzenia. Wpisy opatrzone przeczeniem i śladem zadania wymagają decyzji człowieka. Heurystyka może przeoczyć inne przeczenia. Klasyfikator rozpoznaje wzmianki czasu, bez obietnicy, że data istnieje.

Zakresy zadań odnoszą się do **zatwierdzonego** tekstu. Aby odnaleźć dokładne zdanie w Pythonie, wywołaj `text.encode()[start:end].decode()`. W JSON każdy wiersz zawiera też `text`, `category`, `timed`, `flags` i `source_hash`. Aplikacja użytkowa może po zaznaczeniu zadania wrócić do wskazanego fragmentu zgodnej wersji źródła.

Do porównania z pracą ręczną użyj [oficjalnego protokołu badania z udziałem użytkowników](proba-uzytkownikow.md). Próby techniczne modeli nie zastępują takiej oceny.

[Testy edycji](../tests/test_text9_graph.py) · [Testy przerwania i zadań](../tests/test_text9_queue.py)
