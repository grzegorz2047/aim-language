# Notatnik • eksperymentalny edytor w AIM 9.0

Etap 8.9 obejmuje działający edytor i [protokół testu z użytkownikami](proba-uzytkownikow.md). Brakuje jeszcze wyników od uczestników. Aplikacja służy do przeglądu polskiej pisowni i tworzenia listy zadań. Pracuje lokalnie. Po [instalacji](cli.md) otwórz w Windows [Notatnik.cmd](../examples/text9/Notatnik.cmd) lub uruchom `aim text studio` w środowisku z Tk. Na Linuxie potrzebna jest obsługa okien oraz pakiet Tk dla używanego Pythona.

1. Wciśnij **Przykład** lub wklej krótką notatkę. Użyj **Sprawdź** albo Ctrl+Enter. Oryginał jest po lewej, a Twoja wersja po prawej. Początkowo oba teksty są takie same.
2. W tabeli zaznacz drugi wyraz „sad”. W zdaniu o sądzie wybierz „sąd” i kliknij **Wybierz**. W zdaniu o drzewach zostaw „sad”. W rozwijanym polu wolno też wpisać wariant, który przywraca tylko polskie znaki w tym samym słowie. **Cofnij** odwraca ostatni wybór.
3. Porównaj obie kolumny. Korekta po lewej, zmiana metody i ponowna analiza zerują wybory. Kliknij **Zapisz TXT**, aby utrwalić aktualną wersję po prawej. Wybierz nową nazwę pliku.
4. Wybierz **Zapisz listę zadań** i zatwierdź tekst. Plik Markdown uwzględnia zdania źródłowe i ich pozycje w bajtach. Sprawdź kategorię każdego zdania, zwłaszcza przy przeczeniach. Narzędzie niczego nie wysyła i nie wykonuje zadań.
5. Tylko jeśli chcesz zachować parę do treningu, wybierz **Użyj do nauki** i potwierdź. Cała notatka w obu wersjach trafi jawnie do wskazanego JSONL. Wybierz nowy dziennik lub dopisz do istniejącego. Ogranicz tekst do fragmentu, który naprawdę chcesz wykorzystać. Wagi nie zmienią się od samego zapisania przykładu.

Domyślnie zobaczysz n-gramy. Opcja „Sieć kontekstowa” wykorzystuje model z otwartymi wagami. Dostarczona wersja zna mały zestaw słów. [Zobacz porównanie na osobnym, większym modelu](ocena-9.md). Dla własnego pakietu albo rejestru wywołaj `aim text studio --model KATALOG`.

Przy pustej tabeli edytor nie znalazł słów z alternatywami. Możesz poprawić oryginał samodzielnie. Przy błędzie zapisu sprawdź, czy pod tą nazwą nie ma już pliku. Zawsze zachowaj własny oryginał, bo wczytywanie TXT normalizuje końce linii. Długie listy przetwarzaj przez `aim text queue`.

Testy akceptacji, cofania, zgody, odmowy nadpisania i okna uruchom poleceniem `python -m unittest tests.test_notebook`. Test okna potrzebuje środowiska graficznego.
