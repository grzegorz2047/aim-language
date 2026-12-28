# AIM 14.0 • Z tabeli do aplikacji offline

> Zapis przyjętego planu. [Zakres wykonania, polecenia i ograniczenia wersji](aim-15.md) · [Kreator CSV](tabela.md).

**Propozycja po [13.0](aim-13.md), przygotowana wspólnie przez Codex, Antigravity i Claude’a.** [Dalszy plan 15.0](plan-15.0.md) · [Otwórz Półkę](https://grzegorz2047.pl/aim-language/polka.html) · [Kod i instrukcja](../demos/polka/README.md)

Chcemy, by kierownik sklepu mógł zamienić wzorcowy CSV w małą aplikację. Pracownik otworzy plik na komputerze lub telefonie, porówna stan z systemu z wynikiem spisu, zobaczy powód każdej różnicy i przygotuje listę do ponownego liczenia. Plik powinien działać bez konta, serwera i modelu językowego. Użytkownik może opcjonalnie włączyć odczyt notatki przez lokalny model.

## Co można sprawdzić już teraz

AIM Lab zbudował [Półkę](https://grzegorz2047.pl/aim-language/polka.html) w AIM 13.0. Sklep odzieżowy Brownie zestawia wyniki cotygodniowego spisu RFID ze stanami ERP według [opisu wdrożenia dostawcy Nedap](https://www.nedap.com/en/retail/inventory-engine/education/case-studies/brownie). [Sortly oferuje podobną kontrolę w płatnych planach](https://help.sortly.com/stock-counts). Półka jest własnym prototypem tego procesu na dwóch plikach CSV. Nie obsługuje RFID ani zapisu do ERP. Nie ma jeszcze danych z użytkowania w sklepie.

1. Na danych przykładowych znajdziesz 11 pozycji, 4 zgodne i 7 do sprawdzenia. W jednoznacznych parach brakuje 6 sztuk, a 3 są nadmiarowe. Zobacz, czym różnią się brak wpisu, stan zero i powtórzenie kodu.
2. Zmień próg liczby sztuk lub procentów. Sprawdź, dlaczego pozycja weszła do kolejki. Oryginalne ilości powinny pozostać bez zmian.
3. Dla kodu `000154` podaj wynik ponownego liczenia równy 3. Zostanie 6 pozycji do sprawdzenia. Cofnij i pobierz raport. Sprawdź, że filtr widoku nie usunął z raportu pozostałych pozycji.

Dwa jawne programy AIM opisują [porównanie stanów](../demos/polka/spis.aim) i [reguły kolejki](../demos/polka/kolejka.aim). JavaScript zajmuje się plikami, kojarzeniem rekordów, kolejnością wyświetlania i interfejsem. Te same programy można uruchomić jako SafeTensors, ONNX i WebAssembly. Przy prostej arytmetyce zwykły kod również wystarcza. Praktyczną zaletą AIM ma być możliwość sprawdzenia i przeniesienia tych samych reguł między aplikacją, terminalem i przeglądarką.

## Trzy etapy do 14.0

| Etap | Zachowanie do wydania | Minimalne testy i instrukcja |
|---|---|---|
| 13.1 • Czytelne reguły | `else if`, wygodny zapis ilości `u24le` i kontrola CSV. Użytkownik wskazuje klucz, kolumny do odczytu i kolumny do zmiany. | Dla 256 wartości bajtu odpowiedź i bufor zgadzają się z zagnieżdżonym zapisem. Liczby 255, 256, 65 535, 65 536, 16 777 215 i przepełnienie. Instrukcja rozpoznawania źle wskazanej kolumny. |
| 13.2 • Jeden opis pól | Z deklaracji rekordu powstaje formularz i `aim schema` dla obsługiwanego podzbioru JSON Schema oraz gramatyki. Projekt opisuje jednostki. Typowane `action`, `propose` i `ask` działają najpierw na rekordach. | To samo wejście w CLI, formularzu i czytniku daje identyczne bajty. Nieznana jednostka powoduje pytanie. Zmiana danych unieważnia zgodę. Instrukcja tworzenia schematu i testowania odmów. |
| 14.0 • Samodzielny pomocnik | Kreator oraz `aim pack --from-csv` tworzą program, testy i HTML. Dostępne reguły `decide` i `resolve` muszą najpierw działać w WebAssembly. Porównanie dwóch wersji działa w trybie obserwacji. | Trzy różne tabele od wejścia po eksport. Podgląd i zapis zgodne wiersz po wierszu. Sprawdzenie odłączenia sieci w Chromium i Firefoksie, dotyku oraz uszkodzenia modułu. Instrukcja udostępnienia pliku i odtworzenia testów. |

### Ćwiczenie do każdej wersji

Przytoczone zgłoszenia opisują doświadczenia użytkowników. Stanowią źródło fikcyjnych prób. Nie orzekamy, czy opisane problemy występują w obecnych wersjach produktów.

- **13.1 • Co naprawdę się zmieni?** [Użytkownik Shopify](https://community.shopify.com/t/inventory-import-via-csv-file-does-not-update-quantities-no-errors/15315/20) wpisał ilości do kolumn, które nie służyły do aktualizacji. W próbie zmiana wyłącznie pola odczytu ma dać „zero zmian” i wskazanie miejsca na nową ilość.
- **13.2 • Karton czy sztuka?** [Zgłoszenie Grocy](https://github.com/grocy/grocy/issues/2865) pokazuje różnicę między jednostką zakupową a magazynową. Jedna paczka po 500 g powinna dać 500 g przez formularz i CSV. Gdy zabraknie przelicznika, aplikacja ma zapytać.
- **14.0 • Zapisz to, co widzę.** [W zgłoszeniu Actual](https://github.com/actualbudget/actual/issues/8464) pominięcie duplikatu wpłynęło na drugi wiersz o tej samej kwocie. W próbie dwa różne SKU mają po 8 sztuk. Odznaczenie pierwszego nie może ukryć drugiego. Zmiana źródeł wymaga świeżego podglądu.

## Co dokładnie trafi do HTML

Domyślnie kreator zapisze nazwy i typy wybranych pól, jawne reguły i sztuczny przykład. Oryginalne dane pozostaną poza stroną. Gdy tabela dostarcza słownika, wzorców lub wag, kreator wypisze liczbę wierszy, pola, ujawniane wartości i pochodzenie reguł. Użytkownik może zmienić zakres przed zatwierdzeniem. Test z unikalną wartością w pominiętej kolumnie sprawdzi stronę, model i pobierane pliki. Otwarte wagi i osadzone reguły dają się odczytać.

W Półce kolejnym usprawnieniem jest **powrót arkusza do przeliczenia**. Każdy wiersz powinien mieć stały identyfikator związany z raportem. Wtedy powtórny spis pięciu produktów nie usunie danych o reszcie. Cudzy raport, dwa wyniki dla tej samej pozycji i zmiana kodu mają wywołać pytanie. Zera wiodące pozostają istotne. Sumowanie powtórzeń wymaga jawnej informacji, że wiersze pochodzą z oddzielnych półek.

## Granica między sugestią a działaniem

Przykładowy zapis z prototypu Claude’a, zgłoszony do oceny

```text
action minutnik(minuty: 1..=180) changes
```

AIM może zaproponować minutnik albo zapytać o liczbę minut. Aplikacja sprawdza typ, zakres, dozwolone działanie i zgodę na dokładnie te parametry. Każda próba dostaje identyfikator. Ponowienie po przerwaniu odczytuje poprzedni wynik. Kliknięcie zgody dwa razy nie uruchamia drugiego minutnika.

Przed dopuszczeniem poleceń ze swobodnego tekstu czytnik ma przejść 10 000 prób Unicode w Pythonie i JavaScripcie. Sprawdzamy położenie cytatów w bajtach oryginalnego tekstu, w tym emoji, znaki łączące i ukrytą negację. Przy „Kanapki 20 min. Napoje 5 min.” zamiana czasów musi zatrzymać propozycję. Wymagamy także odmowy dla zdania „dodaj mi otuchy” skierowanego do listy zakupów.

Qwen pozostanie opcjonalnym czytnikiem z wyborem CPU lub GPU w trybie lokalnym GGUF. Wspólny opis pól umożliwi porównanie formularza, prostych reguł i różnych modeli na 100 nowych notatkach. Ocenimy błędy bez ostrzeżenia, braki, zbędne pytania, czas i pamięć. [Format plików Qwena i ograniczenia importu](po-13.md) opisaliśmy osobno.

**Warunek wydania** • Jeżeli nie przejdzie kontrola poleceń tekstowych, stabilny zakres 14.0 obejmie wyłącznie rekordy i formularze. Żadna wersja eksperymentalna nie uzyska domyślnego prawa zapisu do zewnętrznego systemu. [Pomysły i alternatywy](pomysly/README.md) pozostają otwarte.
