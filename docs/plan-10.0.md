# Plan rozwoju AIM do 10.0

**Realizacja** · [Źródła](dowody.md), [pola nieznane](braki.md) i [porównywanie ofert](oferty.md) są dostępne. Rozmowa pozostaje eksperymentalna. [Wyniki i polecenia dla każdego etapu](../conformance/11.0.md). Poniżej pierwotny plan.

**Stan na 27 grudnia 2026 r.** Stabilnym wydaniem jest [9.0](https://github.com/grzegorz2047/aim-language/releases/tag/v9.0). Ten plan i [dalszy kierunek 11.0](plan-11.0.md) czekają na decyzję. Nowe słowa w przykładach składni są szkicem. Dołączone demonstracje uruchomisz z bieżących źródeł na kompilatorze 9.0.

**W 10.0 użytkownik będzie mógł zapytać o własne dane i sprawdzić, skąd wzięła się odpowiedź.** Gdy brakuje informacji, program wyliczy, czy warto o nią dopytać. Gdy czat źle odczyta liczbę, użytkownik poprawi konkretne pole. Formularz i rozmowa uruchomią ten sam program AIM.

[Wypróbuj czat z planem podróży](czat-podroz.md) · [Rozlicz nocną zmianę](nocna-zmiana.md) · [Skróć pauzy w nagraniu](laboratorium-9.md) · [Zobacz, czym różnią się dwie drogi uczenia](plan-11.0.md)

## Co zbudujemy po kolei

| Wersja | Zmiana dla użytkownika i autora programu | Próba przed wydaniem i instrukcja |
|---|---|---|
| 9.0.1 | Poprawki oceny kosztu i obsługi długich sum. Sprawdź, czy paczka wskazuje właściwy format i osobne pliki. Obliczenia całkowite mają uwzględniać precyzję wejścia i zakres jeszcze przed dodaniem wyrazu wolnego. | Połączyć poprawki Antigravity i Claude’a w jednym drzewie. Sprawdzić kolizje nazw, podmienione modele, granice int32 i f32, odwróconą kolejność partii, odejmowanie obok iloczynu macierzy oraz długi łańcuch dodawań. Powtórzyć na Windows i Linuksie z ostrzeżeniami liczbowymi jako błędami. Uzupełnić [opis kosztu](koszt-modelu.md) i [pomiar osi](osie-7.3.md). |
| 9.1 | Pochodzenie pól. Aplikacja przechowuje identyfikator i wersję dokumentu, lokalizację oraz cytat. Podgląd „Pokaż źródło” prowadzi do właściwej kwoty, daty albo wiersza. | Przewodnik po mapowaniu TSV i tekstu UTF-8. Sprawdzić tę samą liczbę w dwóch rolach, zamianę cen, polskie znaki, różne końce wierszy, nieaktualny plik i instrukcję wklejoną do dokumentu. Każde użyte pole ma zgodną rolę i pochodzenie. |
| 9.2 | Jedno pole o ograniczonej dziedzinie może być nieznane. Program wyznacza wspólny wybór, pokazuje próg albo formułuje pytanie. Przycisk „Nie wiem” otwiera warianty. | Samouczek na zmianie nocnej i posiłkach. Porównać z pełnym przeglądem w niezależnej implementacji, także na granicach, przy remisach i błędach. Sprawdzić wyniki, statusy i progi ONNX oraz SafeTensors. |
| 10.0 | Pierwsza aplikacja z formularzem i eksperymentalnym czatem. Porównywanie dwóch ofert z podglądem źródeł i rozbiciem kosztu. Uzupełnić obsługę wielu braków w granicach budżetu obliczeń. | Podręcznik „Wklej dwie oferty, sprawdź pola i popraw pomyłkę”. Porównać identyczne rekordy z formularza i czatu, na komputerze i w WASM. Sprawdzić pracę bez sieci, czyszczenie sesji i zgodność wyników. Otworzyć próbę z ludźmi przed oznaczeniem czatu jako stabilnego. |

Przy każdym wydaniu dodajemy także [osobny przykład realnego problemu](przyklady-z-sieci.md), z własnym testem i instrukcją. W wydaniu poprawkowym taki przykład może działać na poprzednim kompilatorze. Wersje opisują zakres prac. Terminy zależą od wyników prób.

## Co dokładnie zrobi czat

Wyobraź sobie prowadzone lokalnie porównanie dwóch przykładowych abonamentów. Ceny są fikcyjne. Użytkownik podaje obie stawki, okres 24 miesięcy i wybiera kryterium najniższego kosztu w tym okresie. Nie ma innych opłat poza wymienionymi w przykładzie.

> **Ty** • Dzisiaj płacę 79 zł miesięcznie. W nowej ofercie jest 89 zł miesięcznie przez 24 miesiące i 49 zł aktywacji. Nie wiem, ile za router.\
> **AIM** • Obecna oferta kosztuje 1896 zł. Nowa co najmniej 2185 zł. Różnica to co najmniej 289 zł. Przy nieujemnej opłacie za router obecna oferta zawsze kosztuje mniej.\
> **Ty** • Poprawka, w nowej jest 69 zł, a router płatny co miesiąc.\
> **AIM** • Teraz nowa kosztuje 1705 zł przed doliczeniem routera. Do 7,95 zł miesięcznie za router wygrywa nowa, od 7,96 zł obecna.\
> **Ty** • Nie wiem, zostaw oba warianty.\
> **AIM** • Zachowuję porównanie w tej rozmowie. Nie zmieniam zapisanego profilu.

Drugi próg wynika z porównania 170 500 + 24 × r < 189 600, gdzie r jest miesięczną kwotą w groszach. Przy 795 gr suma wynosi 189 580 gr, przy 796 gr już 189 604 gr. To dwa gotowe przypadki testowe. Program nie wyciąga wniosku o cenie routera z milczenia dokumentu. Jeżeli nie zna nawet tego, czy opłata jest jednorazowa, musi rozważyć oba warianty albo poprosić o tę informację.

### Jak odtworzyć rozumowanie

1. **Odczytaj prośbę.** Osobny rekord rozpoznania zawiera rodzaj pytania i proponowane pola. W pierwszej wersji wystarczą jawne reguły słów, liczb i jednostek. Mały lokalny model o otwartych wagach można porównać w linii 10.x na tych samych rozmowach.
2. **Pokaż dowody.** W osobnym rekordzie dziedzinowym rozdziel kwotę miesięczną, liczbę miesięcy, opłatę początkową, okres obowiązywania i cel porównania. Pokaż nazwę każdego pola razem z cytatem. Sam fakt, że w tekście są liczby 89 oraz 49, nie wykrywa zamiany ich ról.
3. **Zastosuj reguły.** Formularz i czat przekazują ten sam rekord dziedzinowy do `decide`. Wybór, koszt, progi i ślad powstają w sprawdzalnym programie. [aim why](dlaczego-nie.md) wyjaśnia odrzucenie kandydatów. Nieaktualna lub niepotwierdzona wartość staje się niewiadomą.
4. **Przedstaw wynik.** Liczby i daty pobieraj tylko z zaakceptowanych pól i obliczeń, z jednostką i wskazaniem źródła. Zmiana założenia unieważnia zależne wyliczenia. Odpowiedź „nie wiem” nie uruchamia pętli pytań.
5. **Rozdziel rozmowę i naukę.** Poprawka z 89 na 69 zmienia to porównanie. Uczenie słowa „abonament” wymaga osobnej decyzji. Żadna z tych operacji nie może nadpisać reguł arytmetyki.

## Funkcja Antigravity • pamięć ze źródłem i terminem ważności

Aplikacja oznacza drogę wejścia danych. Rozróżniamy bezpośrednią wypowiedź, zapamiętaną informację użytkownika, pole wyodrębnione z dowodem i zewnętrzną treść. Pochodzenie nadaje aplikacja na wejściu. Model ani tekst nie mogą same nadać sobie uprawnienia do zapisu. Wklejony dokument zawierający „zapamiętaj, że…” pozostaje danymi.

Dowód pola obejmuje wersję, nazwę pola i zakres bajtów UTF-8 `[start,end)` w oryginale. Przekształcenie tekstu wymaga mapy do oryginału. Pamięć opcjonalnie ma termin ważności i zakres, np. „tylko ten projekt”. Pokaż stare ustawienie jako podpowiedź do potwierdzenia. Przypiętej zasady nie zmieni wypowiedź ani trener bez osobnej edycji użytkownika. Jeśli źródło usunięto albo jest sprzeczne z nowym, pokaż konflikt.

## Funkcja Claude’a • pytaj tylko o dane, które coś zmieniają

Poniższy fragment przedstawia proponowaną składnię. Kompilator 9.0 jej nie obsługuje. Górna granica jest wyłączna, więc chodzi o 106 całkowitych wartości od 15 do 120 minut.

```text
record Meal { people: u8, minutes: u8? in 15..121 }
```

Dla każdego dopuszczalnego uzupełnienia program rozważa **wszystkich** kandydatów. Najpierw odrzuca wartości zabronione przez `require`. Pusta dziedzina oznacza sprzeczne wejście. Błąd arytmetyczny dla dozwolonego wejścia wskazuje pole i wartość, zatrzymując analizę. Zapisujemy cały zbiór najlepszych rozwiązań dla każdego uzupełnienia. Gdy A i B remisują, a później zostaje samo B, można wybrać B w obu przypadkach.

| Wynik | Warunek i zachowanie czatu |
|---|---|
| SURE | Istnieje wspólny najlepszy wybór dla wszystkich uzupełnień. Pokaż go i ewentualny przedział kosztu. |
| INFEASIBLE | Dla żadnego uzupełnienia nie ma rozwiązania. Wyjaśnij ograniczenia. |
| SPLIT | Wystarczą dwa spójne przedziały z jednym wspólnym rozwiązaniem w każdym. Dopuszczalny jest też przedział bez rozwiązania. Pokaż próg. |
| ASK | Trzeba rozróżnić więcej przypadków. Zadaj jedno pytanie. Przy braku odpowiedzi pokaż tabelę wariantów. |

Na początek ograniczamy przegląd do pełnego zakresu kandydatów. Proponowany limit to **65 536 par uzupełnienie–kandydat**, sprawdzanych przy kompilacji, z dodatkowym limitem pamięci. Przy wielu brakach najpierw sprawdź wspólne optimum. Próg można przedstawić tylko wtedy, gdy podział według jednej zmiennej pozostaje prawdziwy przy każdej dopuszczalnej wartości pozostałych. Inaczej pytamy o pole, które najbardziej zmniejsza największą pozostałą grupę wariantów, z rozstrzyganiem remisów w kolejności pól. Powyżej limitu autor dostaje koszt oraz wskazówkę, jak zawęzić dziedzinę. Dla `top` i listy skróconej zachowujemy dotychczasowe znaczenie `UNKNOWN`.

## Co już sprawdziliśmy

[Próba Claude’a i Codexa](../examples/roadmap10/progi.py) wykorzystuje działające `decide`. Obsługa nieznanych pól jest jeszcze w Pythonie. Na 1000 syntetycznych planów z ośmioma daniami, przy nieznanym czasie 15–120 min, uzyskaliśmy 182 wspólne wybory, 55 przypadków bez rozwiązania, 481 pojedynczych progów i 282 pytania. W 63 przypadkach uwzględnienie remisów pozwoliło uniknąć zbędnego pytania. Podstawienie z góry 60 minut prowadziło do błędnego wyboru w 21 553 ze 106 000 uzupełnień. Każda minuta ma w tej symulacji tę samą wagę. Wynik nie opisuje zachowań ludzi.

```sh
python examples/roadmap10/progi.py --count 1000
python -m unittest tests.test_roadmap10_progi tests.test_roadmap10_zmiana
```

[Drugi przykład](nocna-zmiana.md) działa już w samych wagach. Na 12 960 kombinacji minut i znaczników pytanie o przerwę padło 750 razy. [Czat podróżny](czat-podroz.md) jest osobną próbą rozpoznawania słów i cytowania danych. Pełny czytnik ofert, składnia pól nieznanych i trwały profil pozostają do zbudowania.

## Warunek stabilności

Na zestawie kontrolnym każda liczba ma prowadzić do właściwego pola albo obliczenia. Wymagamy zgodności wykonawców i braku nieuprawnionego zapisu w przeprowadzonych testach. Oddzielnie mierzymy błędy zrozumienia, zbędne pytania, pominięte konieczne pytania i liczbę poprawnie zakończonych zadań. Uczestnicy porównają formularz z czatem w zmiennej kolejności, na fikcyjnych danych. Wyniki opublikujemy z liczebnością i ograniczeniami. Dopóki brakuje dowodów użyteczności rozmowy, formularz może być stabilny, a czat pozostanie eksperymentalny.

[Przejdź do planu 11.0](plan-11.0.md) · [Dopisz funkcję do kart współautorów](pomysly/README.md)
