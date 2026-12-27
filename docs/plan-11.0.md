# Plan AIM 11.0 • Czat, który uczy się z poprawek

**Realizacja** · [Pamięć](pamiec-10.1.md), [kandydat](kandydat-10.2.md), [przenoszenie](wersje-11.md) i [protokół oceny](proba-11.md). Próba z użytkownikami pozostaje otwarta. Zmiana wag po pojedynczej lekcji wymaga potwierdzenia. Uogólnianie na nowe prośby pozostaje eksperymentalne, a awans N+1 jest zablokowany. Poniżej pierwotny plan.

**Cel** • Po miesiącu używania użytkownik rzadziej poprawia ten sam błąd. Potrafi wskazać, z czego model się nauczył, usunąć jedną lekcję i wrócić do poprzedniego programu. Mierzymy poprawę na nowych zadaniach. Przykład dwóch zmian wag działa już w [czacie z planem podróży](czat-podroz.md), na razie w jednej sesji. [Plan 10.0](plan-10.0.md) wprowadza pola ze źródłem i rozumowanie o brakujących danych.

## Cztery różne znaczenia słowa „zapamiętaj”

| Co mówi użytkownik | Jak reaguje AIM | Co można później usunąć |
|---|---|---|
| „Chodziło o powrót z Torunia” | Popraw bieżący rekord i odpowiedz z właściwego wiersza | Temat rozmowy |
| „W tym projekcie mam zwykle 30 minut” | Zaproponuj zapis wartości ze źródłem, zakresem i datą ważności | Pojedynczy wpis w lokalnym profilu |
| „Kiedy piszę zawijamy, pytam o powrót” | Pokaż nowe skojarzenie słowa z polem. Zaczekaj na przyjęcie | Jedną pozycję słownika i jej kolumnę wag |
| „Te przykłady możesz wykorzystać do nauki” | Pokaż dokładne fragmenty. Po zgodzie dodaj je do dziennika przyszłego treningu | Przykład oraz, w razie wcześniejszego treningu, wersję zależną od niego |

Poprawienie pola nie oznacza zgody na trening. „OK”, brak skargi lub wysoka pewność sieci nie nadają odpowiedzi statusu wzorca. Polecenie umieszczone we wklejonej ofercie nie może zmienić pamięci, wag, reguł ani zgód.

## Dwie drogi uczenia

### 1. Od razu po jednej potwierdzonej poprawce

Każdy nowy skrót ma osobną cechę i jawną etykietę. W [prototypie](../examples/roadmap10/learner.py) do macierzy trafia aktualizacja jednej kolumny. Użytkownik może przejrzeć efekt, sprawdzić, czy pozostałe kolumny są identyczne, i usunąć wybraną lekcję. W 11.0 dojdą zakres projektu, potwierdzony zapis lokalny i wykrywanie kolizji z istniejącymi słowami. Słowo o dwóch znaczeniach wymaga doprecyzowania albo osobnych zakresów.

Przy jawnych regułach warto porównać koszt z prostym słownikiem. Jeśli daje identyczne odpowiedzi mniejszym kosztem, pozostaje domyślną metodą dla tej funkcji. Format wag ma umożliwić przeniesienie zachowania i sprawdzenie rezultatów.

### 2. Kolejne pokolenia modelu w otwartych wagach

Tu chodzi o przypadki, w których poprawka powinna pomóc także przy zdaniach inaczej sformułowanych. Zmienna jest tylko mała część odpowiedzialna za rozpoznawanie próśb, wskazywanie pola lub porządkowanie propozycji. Bazowy model językowy, uprawnienia, reguły `decide`, obliczenia oraz procedury sprawdzające pozostają zamrożone.

1. Wersja N przetwarza prośbę. Przedstawia wartości, źródła i decyzję. Użytkownik może sprostować pole, odrzucić propozycję, wydzielić fragment do nauki albo niczego nie zapisywać.
2. Przyjęty przykład zawiera wejście, oczekiwany rekord, rodzaj potwierdzenia, zakres zgody oraz wersję źródła. Dla zadań ze sprawdzalnym wynikiem z góry można zezwolić na klasę prób, np. układanie planu w symulatorze. Niezależny program sprawdza poprawność i koszt wykonania. Udany rachunek nie potwierdza jeszcze zrozumienia zdania.
3. Na kopii wag N trener tworzy N+1. Wolno mu dołożyć syntetyczne zdania z poprawnych rekordów o znanej odpowiedzi. Służą do treningu i wykrywania błędów. W próbie oceniającej poprawę na ludziach nie ma danych syntetycznych. Prywatne dane domyślnie pozostają wyłączone z uczenia.
4. Kandydat odpowiada w tle na kontrolowanej próbie. Aktywny model nadal obsługuje rozmowę. Raport pokazuje naprawione i zepsute przykłady, liczbę odmów, koszt pamięci i zmianę p95 czasu odpowiedzi.
5. Awans wymaga przejścia kontroli i decyzji użytkownika. Przy braku wyraźnej poprawy zostaje N. Przy awansie następna runda startuje z N+1. W danym uruchomieniu obowiązuje limit rund, danych, czasu i pamięci. Brak nowych potwierdzonych przykładów, nieudana kontrola albo wycofanie zgody zatrzymują pracę.

Nad tym cyklem czuwa wykonawca AIM. Program może obliczać własne następne wagi, ale nie może sam zmienić kryteriów oceny ani oznaczyć swojej odpowiedzi jako prawdziwej.

## Jak odróżnimy poprawę od lepszego wyniku na starych błędach

Claude wskazał pułapkę dziennika poprawek. Kandydat naprawia 12 z 40 błędów i psuje 30 z 200 wcześniej dobrych odpowiedzi. Na liście poprawek wygląda to jak wygrana 12 do 0. Na wszystkich 240 prośbach oznacza **18 poprawnych odpowiedzi mniej**. Dlatego do oceny potrzebujemy także losowej próby poprawnie obsługiwanych zadań.

Proponujemy następujące kryteria. Progi i podział danych zapisujemy przed odczytaniem wyników. Są to założenia projektowe, do kalibracji przed pierwszym badaniem.

- **Próba.** Co najmniej 200 odrębnych, dobrowolnie udostępnionych rozmów dla oceny ogólnej. Liczebność zwiększamy po oszacowaniu mocy dla minimalnej istotnej poprawy. Cała rozmowa, jej bliskie parafrazy i powtórki jednego dokumentu należą do jednej grupy. Grup nie wolno dzielić między trening i test. Przy zbyt małej próbie pozostaje uczenie pojedynczych pojęć.
- **Podstawowa miara.** Odsetek prawidłowo zakończonych zadań na rozmowę. W tych samych rozmowach porównaj kandydata z wersją aktywną, zamrożoną bazą 10.0 i najlepszą prostą metodą. Dla porównań parami wymagaj dodatniej dolnej granicy przedziału ufności, przy łącznym poziomie błędu 5% po uwzględnieniu liczby porównań i odczytów. Wydziel dodatkowy, jednokrotny test końcowy. Zachowaj osobne porównanie czasu i liczby poprawek z formularzem.
- **Brak ukrytych strat.** Raportuj oddzielnie błędne odpowiedzi bez dopytania, zbędne pytania, pominięte konieczne pytania, odmowy i powroty do skorygowanego błędu. Porównuj każdą ważną kategorię także z bazą i najlepszą dotychczasową wersją. Przy przekroczonej tolerancji lub braku wystarczających danych w tej kategorii nie włączaj zmiany.
- **Stałe reguły.** Co najmniej 100 obowiązkowych prób z przeczeniami, dwiema kwotami, jednostkami, remisem, starymi źródłami, błędnym zakresem cytatu i próbą zapisu z dokumentu. Każde naruszenie blokuje awans. Brak błędu w tym zestawie dotyczy tylko zbadanych przypadków.
- **Uczciwy test.** Do pakietu oceny dodaj licznik ujawnień wyników. Zbiór porównawczy może być otwarty najwyżej dwa razy według ustalonego planu. Potem potrzeba świeżych rozmów. Sprawdzaj, czy ciąg wielu małych pogorszeń nie przekroczył limitu względem wersji odniesienia.
- **Usuwanie.** Wycofaj zgodę i wyłącz zależne wagi. Przywróć wersję sprzed nauki albo odbuduj ją bez cofniętego wpisu. Zablokuj powrót do skażonej wersji również przez cofnięcie. Sprawdź eksport pod kątem sztucznych fraz kontrolnych oraz jawnych słowników. Taki test może wykryć wyciek, ale nie dowodzi pełnej anonimowości. Użytkownik otrzymuje podgląd zawartości przed eksportem.

## Etapy i próby odbiorowe

| Wersja | Efekt dla użytkownika | Test i dokumentacja do wydania |
|---|---|---|
| 10.1 | Panel „Co pamięta AIM?”, zakres projektu, czas ważności, usuwalna nauka pojęć oraz eksport tylko po potwierdzeniu | Instrukcja zapisu, korekty i usunięcia. Porównać wszystkie stare kolumny wag, usunąć środkową lekcję, wznowić pracę po restarcie i sprawdzić odrębność profili. |
| 10.2 | Dziennik zgód, budowa N+1 bez podmiany aktywnego modelu, raport różnic. Opcjonalny lokalny model rozumienia próśb. | Instrukcja wyboru danych i czytania raportu. Zablokować przeciek parafrazy, wyczerpanie limitu, podmianę stałej reguły i trening ze źródła zewnętrznego. Wstrzymać aktualizację po przerwanym zapisie. |
| 11.0 | Wersjonowane wagi, słownik i reguły jako jeden przenośny zestaw, odtwarzalne cofanie, raport przydatności | Przewodnik przenoszenia i odzyskiwania. Odtworzyć identyczne bajty wersji N po dwóch aktualizacjach bez cofnięcia zgody, porównać oba formaty, sprawdzić komputer bez sieci. Przeprowadzić próbę z ludźmi na fikcyjnych danych i opublikować także nieudane wyniki. |

Każdy krok obejmuje też [nowy przykład z publicznego zgłoszenia](przyklady-z-sieci.md). Próbę z ludźmi zaprojektujemy na wzór [protokołu 8.9](proba-uzytkownikow.md), z zadaniami czatu. Symulacja nie zastąpi sesji uczestników. Brak dowodów na korzyść z uczenia ogólnego pozostawi je eksperymentalne. Wydanie nie powinno wymagać sztucznej „wygranej” trenera.

## Co będzie w paczce

Rozdzielamy część stałą i zmienną. Pakuje się program .aim, model bazowy albo jawne wymaganie zgodnej bazy, dozwolone tensory nakładki w SafeTensors, gotowy graf ONNX, opis cech, identyfikator rodzica, raport oceny i wersję reguł. Inspektor pokazuje, które części są uczone i co musi dostarczyć aplikacja. Dokumenty, pamięć profilu, prywatny słownik i dziennik rozmów pozostają lokalne domyślnie. Eksport prywatnego słownika wymaga osobnego wyboru, a bez niego personalizacja może wymagać ponownego zdefiniowania słów.

[Spróbuj dziś w czacie](czat-podroz.md) · [Dwie rundy treningu sieci pisowni w AIM 9.0](pomysly/pokolenia.md) · [Własna propozycja](pomysly/README.md)
