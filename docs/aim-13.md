# AIM Language 13.0 • Od pytania do kolejnej wersji

[Uruchom pracownię](https://grzegorz2047.pl/aim-language/nauka.html) · [Duet z Qwen](https://grzegorz2047.pl/aim-language/lab13.html) · [Instalacja](cli.md) · [Historia](postepy.md) · [Co po 13.0?](po-13.md)

## Pierwsze pięć minut

1. Wybierz [Czy zdążę w 15 minut?](https://grzegorz2047.pl/aim-language/nauka.html#paczki). Dla przykładu z pięcioma paczkami prognozy dają 15–18 minut. Wśród 342 zamówień sześć wymaga wyjaśnienia. Program pyta o mniejszy zestaw, bo pozwala rozróżnić cztery możliwe wyjaśnienia.
2. Wybierz **Zmierz w symulatorze**. Otrzymasz 10 minut za komplet i prognozę 16 minut za wybrane zamówienie. Cofnij pomiar i wpisz 9. Pojawią się trzy błędne decyzje. Zmień dokładność zegara. Przy błędzie do minuty zmienia się także pytanie.
3. W [Jak zmieniają się wagi?](https://grzegorz2047.pl/aim-language/nauka.html#wagi) oblicz pierwszą propozycję. Błąd maleje, ale sześć zamówień ma gorsze prognozy. Pomiń pomiar. Dla kolejnych trzech użyj **Oblicz propozycję** i **Przyjmij zmianę**. Sprawdź, co zmieni dodatek za zamówienie ze wszystkimi trzema typami. Cofnij ostatnią wersję.
4. Przeglądarka trzyma te parametry w pamięci karty. Do trwałej wersji, wycofania zgody i eksportu użyj [aim generation](pokolenia.md). Uruchomienie `python demos/generations/demo.py` pozwala powtórzyć ćwiczenie w katalogu tymczasowym.

W obu doświadczeniach modele z wag AIM pracują w WebAssembly. Aplikacja porównuje hipotezy i steruje sesją. Na stronie pobierzesz źródła i modele obliczające czas lub poprawkę. CLI zapisuje niezależne, skompilowane pokolenia. Program ćwiczy na **fikcyjnych danych o pakowaniu**. Dobra odpowiedź na danych kontrolnych nie gwarantuje poprawy w otwartym czacie.

## Siedem etapów i siedem zadań

| Etap | Jak użyć i co sprawdzić | Dalsza instrukcja |
|---|---|---|
| 11.0.2 | [Za ile odjazd?](https://grzegorz2047.pl/aim-language/nauka.html#odjazd) • O 23:54 do odjazdu o 00:08 pozostaje 14 minut. Usuń godzinę przyjazdu. Zniknie tylko czas podróży. | [Czat i rozpoznawanie pytania](czat12.md) |
| 11.1 | [Dwie miary](https://grzegorz2047.pl/aim-language/nauka.html#miary) • Zwiększ 2 porcje do 4. Masło możesz odmierzyć jako 8 łyżek lub 116 g. Wpis bez jednostki zostanie odrzucony. | [Źródła i typy](czat12.md) |
| 11.2 | [Po jednym kroku](https://grzegorz2047.pl/aim-language/nauka.html#krok) • Zapamiętaj „wolne tempo” w projekcie Dom. Przejdź do kroku 2 i odśwież. Zmień projekt, wypróbuj cytat, wycofaj zgodę. | [Adapter i probe](adaptery.md) |
| 12.0 | [Dodane naprawdę?](https://grzegorz2047.pl/aim-language/nauka.html#lista) • Wybierz przerwę po zapisie. Ponów tę samą operację. Powinien pozostać jeden wpis. Zapis na błędnej liście wstrzyma potwierdzenie. | [Reguły i audyt](reguly12.md) |
| 12.1 | [Nocne okno](https://grzegorz2047.pl/aim-language/nauka.html#okno) • Sprawdź wszystkie 13 startów. Przy równych cenach wszystkie są optymalne. Brak ceny oznacz znakiem zapytania. | [aim diff](porownanie-13.md) |
| 12.2 | [Cofnij wykonanie](https://grzegorz2047.pl/aim-language/nauka.html#cofnij) • Wykonaj, cofnij i ponów. Termin ma przejść z 10 na 11, 10 i ponownie 11 lipca. Odśwież i wczytaj dawne podsumowanie po wycofaniu stylu. | [Pokolenia i odwołanie zgody](pokolenia.md) |
| 13.0 | [Rozdziel talie](https://grzegorz2047.pl/aim-language/nauka.html#talie) • Wybierz nowy import dla dwóch spornych grup. Otrzymasz podział 12 i 13 000. Cofnięcie wstrzymuje pobieranie. Po potwierdzeniu pobierzesz kopię TSV z identyfikatorami, treścią i terminami. | [Czat pakowania](rozmowa-pakowanie.md) |

Przykłady posługują się danymi ćwiczeniowymi. Nie modyfikują zewnętrznych aplikacji. Przykład talii nie otwiera rzeczywistych baz Anki. W scenariuszu porównujemy wynik z przypisaniem na podstawie znanego identyfikatora importu, gdy identyfikator jest dostępny. W prawdziwym zbiorze nie wolno wnioskować o pochodzeniu na podstawie samego numeru karty.

Dwa ćwiczenia, **Po jednym kroku** i **Cofnij wykonanie**, używają pamięci lokalnej po działaniu użytkownika. Pierwsze przechowuje numer kroku dla projektu do wycofania lekcji. Drugie pamięta stan zadania i wycofanie stylu do usunięcia danych ćwiczenia. Pozostałe przykłady tej pracowni nie potrzebują trwałego zapisu. Na telefonie możesz je uruchomić przez tę samą stronę. [Pakiet offline](katalog.md) zawiera grafy i wykonawcę. Opcjonalny Qwen wymaga osobnego modelu.

## Narzędzia i ograniczenia

- [aim pack](pakowanie-html.md) tworzy przenośną stronę dla sekwencji bez dodatkowych klasyfikatorów oraz dla obsługiwanych ramek. [CPU i GPU](urzadzenia.md) możesz wybierać dla `aim run` z ONNX.
- [Duet](laboratorium-13.md) przyjmuje szkic listy od Qwen. AIM układa plan pracy i sprawdza limit. Zobacz [porównanie z C](laboratorium-12.md). O wyborze urządzenia dla lokalnego Qwen decydujesz osobno.
- [Deklaracja generation](../demos/generations/packing.gen) obejmuje profil pakowania, trzy czasy i opcjonalny dodatek. Dowolny program samodzielnie zmieniający swoją logikę pozostaje poza tym zakresem. Dla prywatnej aktywacji potrzeba pełnego zbioru kontrolnego. Brakuje jeszcze [badania z ludźmi](proba-11.md).
- [Pomysły źródłowe i zgłoszenia](przyklady-12-13.md), [plan 12.0](plan-12.0.md) i [plan 13.0](plan-13.0.md) opisują pochodzenie propozycji. Wydane interfejsy opisują instrukcje powyżej. Antigravity współtworzył zasady adaptera i usuwania danych. Claude przygotował m.in. kompilator WebAssembly i przykłady niepewnych pomiarów.

## Powtarzanie testów

```sh
python -m unittest tests.test_chat12 tests.test_probe12 tests.test_agreement12 tests.test_use13
python -m unittest tests.test_diff13 tests.test_generations tests.test_generations_chat
python -m unittest tests.test_pack tests.test_pack_seq tests.test_device13
python -m unittest tests.test_lab12_limit tests.test_lab13_duet
```

Po przygotowaniu [strony](publikacja.md) uruchom w katalogu `site` polecenie `npm run test:13`. Testuje ono obie przeglądarki, WebAssembly, tryb offline, zmiany zgód, ponowienie zapisu oraz kompletność eksportu 13 012 kart. Test Qwen używa kontrolowanych odpowiedzi. Sposób wykonania rzeczywistej próby opisuje AIM Lab.
