# Czat z planem podróży

[Instrukcja bieżącego czatu w przeglądarce i terminalu](czat12.md) opisuje typy pytań, frazy i porównanie z kandydatem. Poniżej znajdziesz pierwotny eksperyment z oknem Tk.

**Działający eksperyment dla [planu AIM 10.0](plan-10.0.md).** Uruchom go z aktualnego katalogu projektu. W wydanym wcześniej archiwum 9.0 nie ma tych przykładów. Do pracy wystarczą [zależności AIM](cli.md) i Python. Okno wymaga także Tk. Nie potrzebujesz konta, klucza ani zewnętrznego serwera.

Po co ten przykład? W [dyskusji Open WebUI z 17 października 2026](https://github.com/open-webui/open-webui/discussions/32616) użytkownik opisał poprawną datę w odnalezionym fragmencie planu, błędną w odpowiedzi i powtórzenie błędu przy dopytaniu. Tu wybór pola można poprawić, a data jest dokładną treścią komórki. Przykład używa trzech fikcyjnych wyjazdów. Czyta ustrukturyzowany plan TSV. Nie wczytuje korespondencji ani biletów PDF.

## Wypróbuj w dwie minuty

W Windows otwórz [Czat.cmd](../examples/roadmap10/Czat.cmd). Z dowolnego systemu z Tk możesz użyć pierwszego polecenia. Drugie uruchamia interaktywną konsolę, trzecie odtwarza gotową rozmowę.

```sh
python examples/roadmap10/okno.py
python examples/roadmap10/czat.py
python examples/roadmap10/czat.py --demo
```

W [wersji przeglądarkowej](https://grzegorz2047.pl/aim-language/pracownia.html#czat) i na komputerze możesz też zacząć od **Czy jest nocleg w Toruniu?** albo **Kiedy wracamy do domu z Gdańska?** Pytanie z alternatywą lub zaprzeczeniem wymaga doprecyzowania.

1. Wskaż **Kiedy wyjazd do Gdańska?** Zobaczysz 12 czerwca o 08:15 oraz numer wiersza w [wyjazdy.tsv](../examples/roadmap10/wyjazdy.tsv). **A skąd?** pozostawia Gdańsk w kontekście i pokazuje peron 3.
2. Zapytaj **Kiedy zawijamy?** Model jeszcze nie zna tego słowa. Jeśli w Twoim języku to powrót, wybierz **Powrót** i **1. Zgłoś znaczenie**. Obejrzyj propozycję. Dopiero **2. Przyjmij zmianę** podmieni wagi. W konsoli wpisz kolejno `/ucz powrot` i `/przyjmij`. Kolejne zwykłe pytanie anuluje oczekującą propozycję.
3. Zmień wyjazd pytaniem **Kiedy zawijamy z Torunia?** Oczekuj 6 lipca o 18:05, ze źródłem w wierszu 3. Wcześniejsza nauka dotyczyła Gdańska. Czat nie zapamiętał daty jako odpowiedzi na całe zdanie.
4. Zapytaj **A kima?** Wybierz **Nocleg** i powtórz oba kroki. W konsoli użyj `/ucz nocleg`, następnie `/przyjmij`. Na pytanie **Kima w Gdańsku?** zobaczysz **Pensjonat Fala**.
5. Użyj **Cofnij** lub `/cofnij`. Czat nadal rozumie „zawijamy”, ale ponownie pyta o „kima”. Aby usunąć tylko pierwszą lekcję, po nauczeniu obu słów wpisz `/zapomnij zawijamy`. Odtworzymy pozostałe wersje bez tej lekcji. Cofanie nie przywróci usuniętego znaczenia.

**Stan nauki** lub `/stan` pokazuje słowa, numer rundy i skrót surowych wag. Ten skrót nie obejmuje słownika. **Nowy temat** lub `/nowa` usuwa aktywny temat i oczekującą propozycję. Przyjęte słowa i dotychczasowe wypowiedzi nadal widać w oknie. Zamknięcie lub poprawne wczytanie innego pliku kończy sesję i usuwa zmiany modelu. W konsoli wyjdź przez `/koniec`. Program nie prowadzi pliku z historią. Treść może pozostać w historii terminala.

## Własny plan

Zrób kopię [przykładu TSV](../examples/roadmap10/wyjazdy.tsv). Zachowaj nagłówek, tabulatory i kodowanie UTF-8. W otwartym oknie kliknij **Otwórz TSV…** albo wskaż plik jako argument `python examples/roadmap10/czat.py moj-plan.tsv`. Program trzyma w pamięci wersję z chwili otwarcia. Po edycji wczytaj ją ponownie.

| Kolumna | Zawartość |
|---|---|
| temat | Jedno słowo identyfikujące wyjazd, np. Sopot |
| odmiany | Słowa oddzielone znakiem pionowej kreski, np. `Sopotu\|Sopocie`. Wpisz `-`, gdy nie ma odmian. |
| wyjazd | Termin podróży do tego miasta |
| powrot | Termin podróży z tego miasta |
| nocleg | Miejsce noclegu |
| miejsce | Miejsce zbiórki przed wyjazdem |

Plik mieści 1–32 wyjazdy i najwyżej 64 KiB. Każde pole ma od 1 do 160 drukowalnych znaków. Wstaw `-` w miejsce brakującej odpowiedzi. Każda nazwa i jej odmiany muszą być unikalne także po usunięciu polskich znaków i zamianie liter na małe. Używaj słów złożonych z 2–40 polskich lub łacińskich liter. Unikaj nazw poleceń, zaimków i haseł pytań. Przy błędnym pliku okno zachowuje poprzednią rozmowę.

## Gdzie kończą się możliwości

- Czat obsługuje cztery rodzaje pytań, jeden wyjazd i jedno znaczące słowo naraz. Pomija częste słowa pomocnicze. Przy dwóch tematach, wielu znaczeniach lub bez źródła prosi o doprecyzowanie. Nowego zwrotu można nauczyć jako pojedynczego słowa. Wybór znaczenia przez użytkownika może być błędny.
- **Kiedy wyjazd z Gdańska?** jest niejednoznaczne. W planie „wyjazd” oznacza podróż do miasta. Czat poprosi o rozstrzygnięcie kierunku. Wpisz **powrót**. Sprawdź również **Nocleg w Krakowie**. Brak danych pozostanie widoczny.
- Używaj przykładowych lub własnych danych bez informacji poufnych. Pola są zwykłym tekstem i są przytaczane dosłownie. Zawartość TSV nie jest wykonywana jako polecenie. Czat nie rezerwuje podróży i nie sprawdza aktualnych rozkładów.

## Co się zmienia w modelu

[Program pytanie.aim](../examples/roadmap10/pytanie.aim) odrzuca brak tematu, nieznane słowo lub niejednoznaczny wektor i wywołuje klasyfikator. [Python](../examples/roadmap10/czat.py) rozpoznaje nazwę wyjazdu, przygotowuje bajty, sprawdza kierunek i cytuje pole. Sam plik ONNX przyjmuje rekord o długości 66 bajtów. Wejście ma dwie flagi i 64 pozycje słów, wynik 0 oznacza potrzebę wyjaśnienia, 1–4 wybierają odpowiednio wyjazd, powrót, nocleg i miejsce.

[Lekcja](../examples/roadmap10/learner.py) zajmuje jedną pustą kolumnę macierzy 5 × 64. Krok perceptronu zwiększa wagę wskazanej klasy o jeden i zmniejsza wagę dotychczasowej klasy odmowy o jeden. Powstają nowe bajty SafeTensors i ONNX. Kompilator na czas przebudowy zapisuje w katalogu tymczasowym wyłącznie warstwę liczbową. Słowa, dane wyjazdu i historia nie trafiają do tego pliku. Zasady przyjmowania odpowiedzi i treść planu pozostają bez zmian.

Przed akceptacją obie wersje wykonawcze sprawdzają wszystkie 64 pojedyncze wejścia oraz pięć prób odmowy. Dodatkowy test porównuje przed nauką i po niej 87 490 rekordów na każdy format, przy ustalonym temacie, obu stanach flagi „nieznane” i 0–3 zaznaczonych słowach. Różni się jedna odpowiedź, dokładnie nowa pozycja. Taki wynik potwierdza izolację zmiany na tej próbie. W tym wąskim zadaniu zwykły słownik też wystarcza. Nie ma tu dowodu na przewagę sieci ani rozumienie swobodnego języka.

```sh
python -m unittest tests.test_roadmap10_chat tests.test_roadmap10_okno
```

Aby odtworzyć trzy demonstracyjne pliki modelu z bieżących źródeł, wykonaj `python examples/roadmap10/czat.py --build`. Ta komenda zastępuje pliki obok skryptu. Nie służy do zapisania rozmowy. [Plan trwałego uczenia i usuwania danych](plan-11.0.md).
