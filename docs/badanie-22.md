# AIM 21.3 i 21.4 · Czy kolejna poprawka pomaga?

**Na 40 nowych pytaniach uczeń trafnie podpowiedział cel 20 razy, a ręczne reguły 27 razy.** Uczeń odtworzył wszystkie 20 zatwierdzonych lekcji. Na osobnej próbie kontrolnej zaczął też mylić pytania o odbiór cudzej paczki i o zamówienie z restauracji. Te błędy zatrzymały podmianę. Dane są syntetyczne. Nie mierzyliśmy czasu pracy ludzi.

## 21.3 · Wypróbuj własne pytanie

W katalogu repozytorium z zainstalowanymi zależnościami AIM uruchom

```console
python demos/poprawki22/badanie.py --question "Gdzie odebrać paczkę dla brata?"
python demos/poprawki22/badanie.py --question "Kiedy odbiór odpadów?" --lessons 5
```

Porównujesz trzy metody. Każda może wskazać najwyżej jeden cel i poprosić o wybór. W polu `suggestion` zobaczysz nazwę celu lub `null`, gdy metoda wstrzymała podpowiedź. Ostatnia opcja w `options` pozwala odpowiedzieć „Żaden z tych celów”. Samo podobieństwo pytania do lekcji nie daje zgody na odczyt danych ani ustalenie uprawnień.

Przykład z bratem pokazuje ryzyko. Uczeń po 20 lekcjach sugeruje `paczka`. Zmieniła się jednak osoba odbierająca. Asystent powinien najpierw ustalić jej sytuację. Dlatego w zwykłej rozmowie [zmiana adresata czyści kontekst](rozmowa-21.md). Ten eksperyment ocenia samą podpowiedź i zawsze zwraca `CLARIFY`.

### Co porównujemy

Obowiązują cztery cele. Dla paczki szukamy miejsca odbioru, dla odpadów terminu odbioru, dla książki lub gry sposobu zwrotu do biblioteki, a dla wysyłki kosztu nadania. Są też pytania wymagające rezygnacji z podpowiedzi.

1. Skrypt odczytuje [20 lekcji](../demos/poprawki22/lekcje.json), w tym cztery zatwierdzone kontrprzykłady z etykietą `null`.
2. Na [24 pytaniach walidacyjnych](../demos/poprawki22/wybor.json) wybiera najlepszą prostą metodę po 20 lekcjach. Trafna wskazówka daje punkt, błędna lub podana na pułapce odejmuje punkt. Brak podpowiedzi daje zero. Przy remisie wygrywa mniej wskazówek na pułapkach, następnie więcej trafień i kolejność metod w skrypcie.
3. Na tym etapie reguły otrzymały 14 punktów, porównanie wspólnych słów BM25 uzyskało 10, dokładne dopasowanie po ujednoliceniu słownika 1, a pierwszy cel w menu według częstości −16. Reguły korzystają z 67 wpisów słownikowych, 8 blokad i 4 warunków wyboru. Działają już przed pierwszą lekcją. To koszt pracy autora, którego czasu tu nie mierzono.
4. Dopiero po wyborze skrypt wczytuje [16 pytań do kontroli regresji](../demos/poprawki22/kontrola.json) i [64 pytania próby końcowej](../demos/poprawki22/proba.json). Porównuje reguły, ucznia `SemanticStudent` i lokalny enkoder TF-IDF oparty na fragmentach wyrazów od 3 do 5 znaków. Wszystkie metody korzystają z tych samych lekcji. W tym porównaniu przewidują cel bez dostępu do dokumentów.

Każdy z czterech plików ma zapisany skrót SHA-256. Edycja pliku przerywa pomiar. Skrypt sprawdza również, czy po normalizacji pytanie nie powtarza się w innym zbiorze. To nie zapewnia niezależności autorów ani rodzin parafraz. Taką niezależność trzeba zapewnić przed badaniem z udziałem ludzi.

## 21.4 · Przeczytaj raport

```console
python demos/poprawki22/badanie.py
python demos/poprawki22/badanie.py --details
python -m unittest discover -s tests -p test_poprawki22.py
```

W `checkpoints` znajduje się pięć etapów. Ostatni jest głównym porównaniem. Wersja `--details` pokazuje podpowiedzi po kolei, zgodnie z plikiem próby końcowej.

| Lekcje | Odtworzone lekcje | Trafne podpowiedzi AIM na 40 | Błędny cel na 40 | Brak wskazówki na 40 | Wskazówki na 24 pułapkach |
|---:|---:|---:|---:|---:|---:|
| 0 | — | 0 | 0 | 40 | 0 |
| 1 | 1/1 | 0 | 1 | 39 | 2 |
| 5 | 5/5 | 13 | 1 | 26 | 7 |
| 10 | 10/10 | 15 | 1 | 24 | 7 |
| 20 | 20/20 | 20 | 2 | 18 | 6 |

| Metoda po 20 lekcjach | Trafienia na 40 | Błędny cel na 40 | Brak wskazówki na 40 | Wskazówki na 24 pułapkach |
|---|---:|---:|---:|---:|
| Reguły | 27 | 0 | 13 | 2 |
| AIM | 20 | 2 | 18 | 6 |
| Lokalny TF-IDF | 9 | 0 | 31 | 8 |

Wiersze 41 i 47 próby pokazują ryzykowne wskazówki AIM. Pierwsze pytanie dotyczy brata. Drugie łączy odbiór paczki ze zwrotem książki. W obu przypadkach potrzebne jest doprecyzowanie.

### Cztery różne efekty

| Co mierzymy | Gdzie spojrzeć | Zaobserwowany wynik |
|---|---|---|
| Pamięć | `checkpoints[].exact` | Wszystkie 20 znanych pytań ma zatwierdzoną etykietę, łącznie z odmowami. |
| Przeniesienie odmiany | `transfer` | Zatwierdzenie „książkę” przy pytaniu „Gdzie oddać…” pozwoliło rozpoznać przedmiot przy „Jak oddać…”. Pytanie o przedłużenie nadal wymaga wyboru celu. Cofnięcie lekcji przywróciło prośbę o potwierdzenie. |
| Uogólnienie | `checkpoints[].trial` | Po 20 lekcjach uczeń trafnie wskazał cel w połowie nowych spraw z odpowiedzią. |
| Aktualność | `document` | W tymczasowej kopii wypożyczalni wrzutnia zmieniła miejsce z wejścia na bramę. Niezatwierdzona zmiana wstrzymała odpowiedź. Po aktualizacji skrótu dokumentu asystent podał nowe miejsce przy tych samych wagach. |

### Kiedy kandydat przegrywa

W `regression.losses` widać numery pogorszonych przypadków kontrolnych, liczone od 1. Trafne rozpoznanie lub właściwa odmowa mają koszt 0. Pominięte pytanie ma koszt 1, błędna wskazówka 2. Kandydat musi odtworzyć wszystkie zatwierdzone lekcje, poprawić przynajmniej jeden przypadek i nie pogorszyć żadnego. Po 20 lekcjach uczeń poprawił siedem przypadków i pogorszył cztery, o numerach 9–12. W symulacji pozostała wersja początkowa. Żaden model użytkownika nie jest zmieniany.

W `verification` sprawdzisz wynik kontroli eksportu. Dla każdego etapu skrypt uruchamia [program AIM](../demos/poprawki22/podpowiedz.aim) z importem wygenerowanych wag na tych samych 124 pytaniach w formatach SafeTensors i ONNX. Sprawdza też klasyfikator w ONNX Runtime na CPU. Po uruchomieniu nowego procesu ponawia pomiar. Następnie cofa po jednej partii i odtwarza wcześniejsze wyniki oraz odciski wag.

## Dlaczego awans pozostaje zablokowany

`promotion.allowed` pozostaje fałszywe nawet przy idealnych wynikach syntetycznych. Nie było rekrutacji, uczestników ani pomiarów czasu. Główne pytanie brzmi, czy po poprawkach człowiek rozwiązuje więcej **nowych spraw w 10 minut**, łącznie z czasem nauki, sprawdzania wskazówek i naprawiania pomyłek.

Protokół przyszłego badania wymaga osobnej zgody na rekrutację i zbieranie danych.

- Minimum 100 nowych spraw z odpowiedzią oraz dodatkowo 60 pułapek od co najmniej 10 autorów innych niż autorzy lekcji. Rozdzielamy osoby, rodziny pytań i dokumenty. Przed otwarciem próby ustalamy wersje programów, kolejność lekcji, najlepszą prostą metodę, progi i sposób oceny.
- Pilotaż z 12 chętnymi osobami. Zmieniamy kolejność metod, przydzielamy równoważne zadania i nie powtarzamy tej samej sprawy u tej samej osoby. Metody mają te same dokumenty i lekcje, najwyżej jedno dodatkowe pytanie o cel i możliwość odrzucenia wskazówki. Po pilotażu ustalamy wielkość badania głównego.
- Wymagamy przynajmniej 15% więcej prawidłowych rozwiązań nowych spraw w 10 minut w porównaniu z wybraną prostą metodą. Przedział ufności 95% dla różnicy musi wykluczać zero z uwzględnieniem grupowania wyników według osób. Dodatkowo wymagana jest mniejsza liczba decyzji na poprawne rozwiązanie lub krótszy czas rozwiązania.
- Obowiązują pełna zgodność lekcji, brak wzrostu błędów po każdej partii i zero błędnych stanowczych odpowiedzi na 60 pułapek. Osobno liczymy odmowy oraz pomyłki niezauważone przez ludzi.
