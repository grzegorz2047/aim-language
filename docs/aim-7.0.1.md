# Migracja z AIM 7.0

Poprawki 7.0.1 wchodzą w skład linii 8.0. Nie musisz instalować pośredniej paczki. Skopiuj źródła i modele do osobnego katalogu przed ponowną kompilacją.

- **Nazwa bit.** Jeśli kompilator odrzuci wywołanie własnej funkcji `bit`, nadaj jej inną nazwę, na przykład `highbit`, i popraw wywołania. W starszej wersji kompilator mógł wykonać wbudowaną operację. Sprawdź wynik niezależnym przykładem z oczekiwaną liczbą, np. 128. Sama zgodność dwóch formatów nie wykrywa wspólnego błędu.
- **Decyzje i odczyt.** Przy niezgodnym zakresie przeglądu, wymiarach lub klasach wróć do kompletnej pary artefaktów albo zbuduj ją ponownie z zatwierdzonych źródeł. Nie dopisuj ręcznie brakującego potwierdzenia. [Przewodnik 6.0](aim-6.0.md) opisuje znaczenie odpowiedzi.
- **Stan i dane częściowe.** Sprawdź uprawnienia, miejsce i nazwę pliku stanu. Bez `--live` AIM przygotowuje nowy stan przed wysłaniem odpowiedzi i podmienia plik po przekazaniu wyniku. Nie gwarantuje transakcji z odbiorcą danych. Z `--live` część odpowiedzi może dotrzeć przed błędem. Jeśli odbiorca przyjął tylko część danych, AIM ponawia zapis brakujących bajtów. Dotyczy to również raportów `batch` z `--json` i `--rows-json` przy `python -u`. Przy odmowie odbioru nie zatwierdza stanu. Zachowuj poprzedni model ze stanem i sprawdź liczbę odebranych rekordów przed powtórzeniem danych. [Wznawianie](wznawianie.md).
- **Dzielenie całkowite.** Przy bezpośrednim użyciu ONNX w innym programie zbuduj ponownie rastry i potoki, w których iloraz jest mnożony przez kolejną wartość. Sprawdziliśmy przypadek `(1 / 2) * 6`. Oczekiwany wynik to 0. [Przyczyna i starsze modele](aim-7.0.md).
- **WWW.** [Polskie granice wyrazów](strona-godziny.md) działają tak samo przy rozpoznawaniu godzin i dat.

Po aktualizacji uruchom `python -m unittest tests.test_stable_fixes tests.test_records tests.test_onnx_safety`. Dla własnego programu przygotuj wejście poprawne, błędne i brzegowe. Porównaj `aim verify` z oczekiwanym wynikiem z niezależnego obliczenia.
