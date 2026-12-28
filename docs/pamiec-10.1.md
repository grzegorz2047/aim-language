# Co pamięta AIM? • 10.1

W aktualnym czacie możesz też [uczyć dokładnych fraz i porównywać modele w tle](czat12.md).

`aim chat` odpowiada o wyjazd, powrót, nocleg i miejsce zbiórki. Fikcyjny plan podróży jest wbudowany. Nie trzeba pobierać modelu, zakładać konta ani podawać swojego planu. W katalogu repozytorium możesz zastąpić `aim` przez `python aim.py`.

## Wybierz sposób wykonania

AIM buduje obydwa modele i kontroluje zgodność po zmianie lekcji. Domyślnie do samego wyboru pola używa słownika. W lokalnym pomiarze dla 29 słów wszystkie trzy metody odpowiedziały identycznie w 874 przypadkach. Sprawdziliśmy osobno obecność i brak tematu, pojedyncze słowa, wszystkie pary, pusty zbiór i nieznany wyraz. Mediana czasu wyboru pola wyniosła 0,2 µs dla słownika, 134 µs dla ONNX i 140 µs dla SafeTensors. To jeden pomiar na Windowsie bez otwierania pliku, kompilacji, wczytania planu i przygotowania odpowiedzi. Wynik może się różnić na innym sprzęcie.

Aby uruchamiać wybór bezpośrednio na otwartych wagach, podaj wykonawcę.

```sh
aim chat --engine onnx --ask "Czy jest nocleg w Toruniu?"
aim chat --engine safetensors --ask "Czy jest nocleg w Toruniu?"
```

## Zacznij bez zapisu

```sh
aim chat --ask "Czy jest nocleg w Toruniu?" --ask "Kiedy wracamy do domu?"
aim chat
```

Pierwsze polecenie powinno zwrócić **Hostel Nad Wisłą** i **6 lipca o 18:05**. Obie odpowiedzi pochodzą z wiersza 3 [planu](../examples/roadmap10/wyjazdy.tsv). Drugie polecenie otwiera rozmowę w terminalu. Użyj `/pomoc`, aby zobaczyć listę poleceń, i `/koniec`, aby zakończyć. W tym trybie nawet przyjęte lekcje znikają przy zamknięciu programu.

Po odpowiedzi wpisz `/źródło`. Zobaczysz dokładny cytat, pole, wiersz, kolumnę, skrót wersji oryginalnego pliku i zakres bajtów UTF-8. Pierwszy bajt ma numer zero, prawy koniec zakresu jest wyłączony. W Pythonie te same dane udostępnia `chat.evidence`. Przy odmowie zwraca `None`. Dla brakującego noclegu w Krakowie cytatem jest dosłowny znak `-`.

| Cel | Co wpisać w rozmowie | Co zostaje |
|---|---|---|
| Sprostować pomyłkę | `/popraw powrot Toruń` | Toruń jako temat kolejnego pytania. Temat można skasować przez `/nowa`. |
| Wybrać domyślny wyjazd | `/domyslny Gdańsk`, potem `/przyjmij` | Odwołanie do wyjazdu w tym planie. Czat użyje go, gdy nie wskażesz tematu. |
| Nadać słowu jedno znaczenie | `Kiedy zawijamy z Torunia?`, `/ucz powrot`, `/przyjmij` | Jedna prywatna pozycja słownika i zmiana jednej kolumny wag. |
| Pozwolić na odrębną próbę treningu | Pytanie z innym nieznanym słowem, `/przyklad nocleg`, `/zgoda` | Jeden pokazany fragment i oczekiwana etykieta w [dzienniku prób](kandydat-10.2.md). |

W terminalu wpisuj polecenia pojedynczo. **Przy zatwierdzaniu, usuwaniu i treningu przepisz wyświetlony krótki kod**. Chroni to przed przypadkowym wykonaniem całego bloku wklejonych poleceń. Inna odpowiedź anuluje operację. Zwykłe pytanie albo `/nowa` porzuca oczekującą propozycję.

## Wróć do tego samego projektu

Wybierz nową nazwę pliku w swoim prywatnym katalogu. Z nazwą projektu podaj ją przy każdym uruchomieniu.

```sh
aim chat --profile urlop.json --project lato --ttl-days 7
```

1. Wpisz `/domyslny Gdańsk` i `/przyjmij`. Sprawdź propozycję i potwierdź kodem. Na `Kiedy wyjazd?` czat odpowie **12 czerwca o 08:15** i zaznaczy, że użył wartości domyślnej.
2. Zapytaj `Kiedy zawijamy?`. Wpisz `/ucz powrot` i obejrzyj propozycję. Wpisz `/przyjmij`, potem kod. Zmiana dotyczy wszystkich wyjazdów w tym projekcie.
3. Otwórz `/pamiec`. Panel pokazuje projekt, wersję planu, identyfikatory wpisów, źródło, termin ważności w UTC i przyjęte znaczenia. `/stan` pokazuje bieżący temat i wersję modelu.
4. Zakończ przez `/koniec`. Sprawdź działanie po ponownym otwarciu.

```sh
aim chat --profile urlop.json --project lato --ask "A zawijamy z Torunia?"
```

Oczekuj **6 lipca o 18:05**. Lekcja wskazuje pole. Datę czat bierze za każdym razem z odpowiedniego wiersza. Przy `Wyjazd z Torunia?` czat poprosi o rozstrzygnięcie kierunku. W planie pole `wyjazd` opisuje dojazd do miasta. Zasady przygotowania własnego pliku są w [opisie TSV](czat-podroz.md#własny-plan). Plik podajesz przed opcjami, np. `aim chat wyjazdy.tsv --profile jesien.json --project jesien`.

Profil zaczyna istnieć na dysku przy pierwszym potwierdzonym wpisie. Jest przypisany do nazwy projektu oraz wersji planu. Czat wykrywa edycję planu w czasie rozmowy. Zmiana zawartości wymaga nowego profilu albo powrotu do poprzedniego pliku. Zmiana zakończeń wiersza między LF i CRLF oraz dodanie znacznika UTF-8 BOM nie zmieniają tożsamości planu. Dwa projekty wymagają osobnych plików. W każdym słowo może mieć inne znaczenie.

## Korekta, termin ważności i usuwanie

- Aby zastąpić wartość domyślną, powtórz `/domyslny Toruń` i `/przyjmij`. `/zapomnij domyslny` usuwa odwołanie do wyjazdu. Po odrzuceniu zaprzeczenia lub pytania o kilka wyjazdów czat poprosi o nazwę miasta. Aby wznowić używanie ustawienia domyślnego, wpisz `/nowa`.
- `/zapomnij zawijamy` usuwa wskazane słowo nawet ze środka historii. Możesz ponownie nauczyć je innego znaczenia. `/cofnij` usuwa ostatnią zachowaną lekcję i wyświetla jej słowo w odpowiedzi. Nie przywróci wcześniej usuniętej lekcji.
- `/wycofaj ID` usuwa pojedynczy wpis z panelu. `/zgody` pokazuje identyfikatory, działania i daty. Po usunięciu pozostaje informacja o wycofaniu bez treści wpisu. Po usunięciu lekcji AIM usuwa również identyfikatory dawnych wersji słownika, których nie da się już odtworzyć z zachowanych lekcji. Powiązane wpisy pokazują „wersja źródłowa usunięta”. Starszy profil jest z tego powodu aktualizowany przy ponownym otwarciu. Przechowujemy aktywne zgody i maksymalnie 512 zamkniętych par zdarzeń.
- `/wyczysc`, `/usun profil` i przepisanie kodu usuwają cały plik profilu, historię zgód oraz bieżące zmiany w pamięci. Oddzielne kopie i [wcześniejsze eksporty](wersje-11.md) pozostają u ich właścicieli.
- `--ttl-days` przyjmuje 1–365 dni, domyślnie 30. Dotyczy nowych wpisów. Każdy dzień to 86 400 sekund od przyjęcia. Przy otwieraniu i przed kolejną operacją AIM usuwa wygasłe wpisy i odbudowuje wersję. Gdy program jest zamknięty, plik pozostaje na dysku do następnego otwarcia. Liczy się zegar komputera. Cofnięcie go przed datę zdarzenia w historii zgód wstrzymuje odpowiadanie, dalszą naukę i eksport. Od 11.0.1 nadal działają `/pamiec`, `/zgody`, `/zapomnij`, `/wycofaj`, `/cofnij` i usunięcie profilu przez `/wyczysc` oraz `/usun profil`. Przepisz kod potwierdzenia w terminalu. Samo usunięcie lekcji pozostawia datę w historii zgód. Aby ponownie korzystać z zachowanych danych, sprawdź datę i godzinę. W 11.0 otwarcie takiego profilu wymagało najpierw poprawnego czasu. Przy aktualizacji do 11.0.1 zachowaj dotychczasową nazwę projektu i pliku. Nie każdą zmianę zegara da się wykryć.

## Granice i prywatność

Przewidziano jedno pytanie do 300 znaków i jeden wyjazd. Wagi mają 64 kolumny. 29 zajmują słowa bazowe, 35 można przydzielić nowym określeniom. Od 11.2 lekcja może objąć od jednego do trzech słów, po 2–32 litery po normalizacji. „POWRÓT” i „powrot” zajmują tę samą pozycję. Czat nie zmieni znaczenia znanego słowa, nazwy miejscowości ani zastrzeżonej formy.

Plik JSON zawiera jawne wpisy i historię zgód. Wybierz lokalizację dostępną tylko Tobie. Kontrola spójności wykrywa przypadkowe uszkodzenia. Osoba z prawem zapisu pliku mogłaby zmienić jego treść i przeliczyć sumę kontrolną. Czat nie prowadzi pliku z całą rozmową. Terminal, kopie zapasowe i historia poleceń mogą zachować część tekstu. Kompilator na czas przebudowy zapisuje w katalogu tymczasowym samą warstwę liczbową.

Po awarii sprawdź, czy obok profilu pozostał plik `.lock`. To robocza kopia mogąca zawierać dane wpisów. [Instrukcja odzyskiwania](wersje-11.md#kontrola-i-odzyskiwanie) opisuje, jak postąpić bez kasowania cudzych plików.

W integracji programowej używaj `chat.ask(tekst)` lub `--ask` do cudzych danych. Tak samo działa przekierowane standardowe wejście. Polecenia operatora działają przez `chat.send(tekst)` albo powtarzalne `--send`. To jawne, zaufane kanały automatyzacji bez dodatkowego kodu z terminala. Nie podstawiaj do nich treści dokumentu, modelu ani odpowiedzi z sieci.

`ask()` i `send()` zachowują osobne tematy w ramach tego samego projektu. Jeśli operator rozmawia o Gdańsku, pytanie o Toruń przez `ask()` nie przekieruje jego kolejnego pytania na Toruń. `/nowa` zeruje oba tematy. Nowe pytanie z dowolnego kanału anuluje oczekującą propozycję. `chat.evidence` dotyczy ostatniego pytania, także z drugiego kanału.

```sh
python -m unittest tests.test_memory101 tests.test_memory_forget
```

[Osobna próba N+1](kandydat-10.2.md) · [Przenoszenie i odzyskiwanie](wersje-11.md)
