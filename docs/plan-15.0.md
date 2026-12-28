# AIM 15.0 • Poprawka, którą można sprawdzić i cofnąć

> Zapis przyjętego planu. [Wdrożenie i ograniczenia](aim-15.md) · [Sterowanie projektem](ewolucja.md) · [Wynik próby z 20 korektami](../demos/lekcje/README.md).

**Propozycja Codex, Antigravity i Claude’a po [14.0](plan-14.0.md).** [Uruchom próbę w przeglądarce](https://grzegorz2047.pl/aim-language/nauka.html#obserwacja) · [Powtórz eksperyment](../demos/shadow/README.md) · [Zbuduj poprawiony program](../demos/shadow/EXPORT.md)

## Co powinien odczuć użytkownik

> **Pracownik** • Ten kod zwykle oznacza opakowanie zbiorcze. Zawsze muszę to poprawiać.
>
> **AIM** • W tym spisie poprawiłeś jednostkę. Czy mogę zapisać ten przykład w projekcie „Sklep” i sprawdzić podobne pozycje?
>
> **Pracownik** • Tak, tylko dla tego dostawcy.
>
> **AIM** • Porównałem obie wersje. Dwie kolejne pozycje pasują do wzorca, lecz dla jednej nie ma w katalogu liczby sztuk w opakowaniu. Dopytam. W pozostałych magazynach nic się nie zmieni.

To projekt zachowania. Użytkownik może poprawić wynik bez wyrażania zgody na naukę. Zgoda na przygotowanie propozycji nie upoważnia do zmiany programu ani wykonania czynności. Uczymy mały model lub reguły AIM. Wagi Qwena pozostają bez zmian.

## Przeprowadzona próba • Czy trzeba sprawdzić 342 zamówienia?

Kandydat N1 szacuje trzy minuty za kruchą paczkę po pomiarze trzech paczek w dziewięć minut. Model bazowy N0 przewiduje dwie. Przy pytaniu „Czy zdążę w 15 minut?” można wyliczyć wszystkie odpowiedzi, bo mamy trzy typy paczek i po 0–6 sztuk, bez pustego zamówienia. Tylko **26 z 342 decyzji** się różni. W 316 przypadkach oba programy odpowiadają tak samo, w tym 41 razy błędnie w symulatorze.

Zamiast opierać się na samych średnich, sprawdziliśmy dwa fikcyjne procesy. W jednym dodanie paczki nigdy nie skraca pracy. W drugim gotowy zestaw (0, 4, 3) zajmuje 14 minut, chociaż mniejszy (0, 4, 2) wymaga 20. Metoda uogólniająca otrzymuje identyczne odpowiedzi na wszystkie 17 pytań w obu procesach.

| Metoda w scenariuszu z wyjątkiem | Pomiary | Zmienione decyzje | Nowe błędy | Wszystkie błędy na 342 |
|---|---:|---:|---:|---:|
| N0 | 0 | 0 | 0 | 66 |
| Tylko zmierzone przypadki | 5 | 5 | 0 | 61 |
| Wniosek o większych zamówieniach | 5 | 14 | 1 | 54 |
| Pełne zastosowanie wniosku | 17 | 26 | 1 | 42 |
| Sprawdzenie wszystkich różnic i pozostawienie wyjątku w N0 | 26 | 25 | 0 | 41 |

**Wniosek** • Uogólnienie pomaga dobrać następne pytanie, lecz może ukryć pojedyncze pogorszenie. Do oceny tej jednej zmiany decyzji w dokładnym symulatorze wystarczyło 26 niezależnych odpowiedzi. Kontrola jakości prognoz minut jest osobnym zadaniem. Wymogi prywatnej aktywacji AIM 13 pozostają [bez zmian](pokolenia.md).

### Jak samemu sprawdzić wynik

1. W [doświadczeniu](https://grzegorz2047.pl/aim-language/nauka.html#obserwacja) wybierz **Jeden zestaw jest już gotowy**. Przełączaj 5, 17 i 26 pomiarów. Porównaj liczbę błędów oraz liczbę zmian. Rozwiń listę faktycznie zmierzonych zamówień.
2. Niżej wypróbuj **Sprawdź gotowy zestaw**. Ten wynik to oddzielny, już zbudowany program dla wszystkich 26 pomiarów i scenariusza z wyjątkiem. Pobierz jego źródło, SafeTensors albo ONNX. Przy 15 minutach zmienia 25 odpowiedzi i zachowuje 317. Przy innym limicie stosuje N0, nawet jeśli N0 się myli.
3. [Kod demonstracji](../demos/shadow/export_shadow.py) generuje warunki tylko dla konkretnych zmierzonych zamówień. Python prowadzi próbę i składa program. AIM oblicza prognozy i kandydata, a po kompilacji samodzielny model zwraca decyzję. [Test eksportu](../demos/shadow/test_export_shadow.py) obejmuje wszystkie 342 składy przy każdym z 256 progów w obu formatach.

Demonstracja nie zmienia aktywnego profilu. Lista zaakceptowanych przypadków jest jawna i może być odczytana z modelu. Tu używamy wyłącznie danych fikcyjnych. Taki eksport pokazuje sprawdzalną korektę. Nie dowodzi zdolności rozpoznawania nowych sytuacji.

## Trzy etapy do 15.0

| Etap | Zachowanie do wydania | Test i instrukcja dla użytkownika |
|---|---|---|
| 14.1 • Ucz się za zgodą | Zapisz korektę tylko w wybranym projekcie. Oddziel modyfikację bieżącej sprawy, zgodę na naukę i wydanie kolejnej wersji. N1 liczy obok N0, bez wykonywania działań. | [Ręczne przejęcie sterowania](https://community.home-assistant.io/t/adaptive-cover-pro/981620) w symulatorze rolet. Użycie pilota wstrzymuje automatykę. Potwierdzenie własnego polecenia nie staje się lekcją. Pokaż wyłączenie i wznowienie. |
| 14.2 • Porównaj wersje | `aim diff` pokazuje zmiany decyzji i wielkości liczbowe osobno. Program proponuje cechę wyjaśniającą konflikt albo przyznaje brak podstaw. HTML offline pozwala przejrzeć skutki. | [Błędne przypisanie dokumentów po części nazwy](https://github.com/paperless-ngx/paperless-ngx/discussions/12348). Wspólny przyrostek dwóch firm nie przesądza o nadawcy. Popraw jedną, pokaż dokumenty drugiej i przypadek bez dobrej reguły. |
| 15.0 • Włącz i cofnij | Kandydat zmienia odpowiedzi tylko w sprawdzonym zakresie. W pozostałych przypadkach obowiązuje poprzedni model. Wersja N2 może uczyć się z dalszych poprawek N1. | [Nadmierna korekta lokalnego słownika dyktowania](https://github.com/cjpais/Handy/issues/2436). Naucz jednej nazwy. Sprawdź podobnie brzmiące zwykłe słowa i cytaty. Cofnij zgodę dla N1. Zależna N2 ma przestać działać także po restarcie i odtworzeniu starej sesji. |

### Jak ma przebiegać kolejna runda

1. **Rozdziel dane.** Osobne zbiory do nauki, szukania błędów i oceny końcowej. Grupuj podobne szablony przed podziałem. Ta sama prośba z inną liczbą nie jest nowym niezależnym testem. Zachowuj położenie cytatów w oryginale. W ostatniej próbie doboru narzędzi Claude’a po ponownym sprawdzeniu wykryliśmy dziewięć powtórek w 160 próbach.
2. **Ogranicz zmianę.** Pierwszy wariant może zastąpić odmowę propozycją, którą użytkownik ocenia. Zastąpienie istniejącej odpowiedzi jest osobnym uprawnieniem. Nie wolno pominąć pytania przy sprzeczności, braku jednostki, nieznanej czynności czy nierozpoznanym zaprzeczeniu.
3. **Wybierz kontrolę.** Dla skończonego zbioru sprawdź każde zmienione wejście w wybranym zakresie. Zachowaj pierwotny pomiar wraz z jednostką. Dla czasu w odległości do minuty od progu wymagaj powtórki. Sprzeczne wyniki pozostają poza zmianą. Grupowanie i granice pomagają ustalić kolejność, bez przenoszenia zgody na sąsiednie pozycje.
4. **Dla otwartego tekstu** zamroź kandydata i ustal próbę przed odczytaniem odpowiedzi. Oceniaj losowe różnice oraz odrębną próbę zgodnych odpowiedzi. Raportuj wielkość obu grup, liczby ocen, szkody i niepewność. Nie odrzucaj niewygodnych przypadków po ujrzeniu wyników. Każda kolejna próba potrzebuje świeżych danych. Gdy nie da się rzetelnie ocenić ryzyka, pozostają obserwacja i świadome zatwierdzanie pojedynczych propozycji.
5. **Powiąż zgodę z raportem.** Proponowany raport v2 zawiera wersję bazową, kandydata, profil, zakres wejść, rodzaj odpowiedzi, jednostkę, limit, regułę wyboru, wyniki i zestaw kontroli. Program przed aktywacją odtwarza porównanie. Edycja, zmiana limitu, wygaśnięcie zgody lub nowa wersja bazowa unieważniają zatwierdzenie. Stary raport v1 obowiązuje wyłącznie w dawnym trybie. Plik offline nie aktywuje wersji sam.
6. **Sprawdź złożony program.** W całej skończonej dziedzinie wynik musi być równy kandydatowi tam, gdzie uzyskał zgodę, i bazie poza zakresem. Sprawdź ONNX, SafeTensors, cofnięcie, ponowienie i przerwanie zapisu. Wycofanie zgody blokuje zależne wersje w projekcie. Samodzielnie wyeksportowanych kopii nie da się wycofać z cudzych urządzeń.

## Kiedy uznamy, że samodoskonalenie działa?

Po 20 zatwierdzonych korektach porównamy nowy model, N0 i słownik z tymi samymi 20 przykładami. Na nowych prośbach niezależnych autorów oczekujemy względnie co najmniej 25% mniej odmów od N0, mniej odmów niż ze słownikiem i żadnych dodatkowych błędnych propozycji na zestawie pułapek. Przy zerze odmów N0 mierzymy inne zadanie. Brak wygranej oznacza pozostawienie prostszego rozwiązania. Na danych użytkowników ocenimy również czas i liczbę koniecznych poprawek. Dotychczas nie przeprowadziliśmy takiej próby z ludźmi.

**Zastosowanie w [Półce](../demos/polka/README.md)** • Po ponownym liczeniu, za zgodą, zbieramy informację, czy różnica się potwierdziła. Porównamy kolejność reguł z sortowaniem po bezwzględnej różnicy sztuk. Dla pierwszych 20 kontroli policzymy potwierdzone rozbieżności oraz pominięte pozycje. Zbadamy osobno towary o małym stanie i przypadkową próbę spoza kolejki, żeby program nie uczył się wyłącznie na własnych wskazaniach. Parametry wolno zmieniać tylko w propozycji kolejności. Liczba sztuk zawsze wynika ze spisu.

## Wkład i otwarte propozycje

Antigravity zaproponował kontrolę pól eksportu, grupowanie podobnych próśb i badanie granic. Claude zaproponował typowane działania, kontrolę wyłącznie różnic dla jednej decyzji i porównanie ze słownikiem. AIM Lab zbudował Półkę. Codex przygotował integrację, próbę z ukrytym wyjątkiem i eksport odrębnego modelu. [Kolejne propozycje](pomysly/README.md) mogą rozwijać także kryteria odbioru.

Na później pozostają `match`, szersze typy liczbowe, wydajny `probe` dla 16 klas i 256 cech oraz optymalizacja [planisty](laboratorium-12.md). Dla planisty powtórzymy 144 ustalone i 1000 nowych prób z tym samym dobrze zoptymalizowanym C. Czas pierwszego użycia, pojedynczej odpowiedzi i partii 48 podamy oddzielnie. Obecny wynik nadal przemawia za C.
