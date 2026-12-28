# AIM 12.0 • Czat, który potrafi wskazać, czego nie rozumie

> To historyczny plan. [Zobacz wydane interfejsy, działające przykłady i ograniczenia AIM 13.0](aim-13.md).

**Propozycja po [11.0.1](pamiec-10.1.md) przyjęta do realizacji.** Chcemy, aby ten sam krótki program AIM obsługiwał formularz i rozmowę. W obu przypadkach powinien pokazać, które pole zostanie użyte, dlaczego prosi o doprecyzowanie i co zmieni jedna lekcja. Nowe słowa kluczowe poniżej są projektem składni. Dołączone eksperymenty działają dziś.

[Plan 13.0](plan-13.0.md) · [Próba 56 pytań](proba-fraz-12.md) · [Próba 4914 reguł](proba-regul-12.md) · [Rysik po poprawkach](laboratorium-11.md) · [Nowe zadania dla użytkownika](przyklady-12-13.md)

## Jedna rozmowa, trzy różne problemy

| Pytanie lub polecenie | Oczekiwane zachowanie |
|---|---|
| „Kiedy jedziemy do Torunia?” | „3 lipca o 07:40”. Pokaż cytat z kolumny wyjazdu. |
| „Ile jedziemy do Torunia?” | „Znam godzinę wyjazdu. Do obliczenia czasu podróży brakuje mi godziny przyjazdu”. |
| „Ile kosztuje nocleg w Gdańsku?” | „Plan zawiera nazwę noclegu, ale brakuje ceny”. Zaproponuj dodanie pola z ceną. |
| „Kiedy zwijamy obóz w Toruniu?” | Pokaż wyróżnioną frazę i zapytaj, czy chodzi o powrót. Gdy nie ma podstaw do takiej podpowiedzi, pokaż wybór pól. |
| „Tylko tym razem” | Wskaż 6 lipca o 18:05 i cytat. Żaden trwały wpis nie powstaje. |
| „Zapamiętaj tę frazę w projekcie lato” | Pokaż frazę, pole `powrot`, projekt, czas ważności, konflikty i pierwsze przykłady, które zmienią odpowiedź. Zapisz po potwierdzeniu. |
| „To samo, ale o Gdańsk” | Użyj właściwego wiersza. Pokaż osobno źródło rozpoznania frazy i źródło godziny. |

Jeżeli użytkownik zgodził się zapisać tylko dokładną frazę, nowa odmiana nie staje się automatycznie zgodą na uczenie. „Zwiniemy obóz” może oznaczać inną czynność. Współdzielony fragment wyrazu uzasadnia propozycję do potwierdzenia.

## Co już sprawdziliśmy

1. **Błąd 11.0.1.** Odtworzyliśmy w CLI dwie różne prośby „Ile jedziemy do Torunia?” i „Kiedy jedziemy do Torunia?”. Obie dały datę i godzinę wyjazdu. Rozpoznanie rodzaju pytania musi poprzedzać wybór pola, również w dokładnym słowniku.
2. **Prawidłowy cytat bywa błędną odpowiedzią.** Na [56 fikcyjnych prośbach](proba-fraz-12.md) model znakowy trafił 14 z 20 nowych sformułowań. Złamał 10 z 24 wymaganych odmów. Spośród 37 wiernych cytatów 12 źle odpowiadało na pytanie. Zostawiamy go w roli podpowiedzi.
3. **Regułom może brakować właściwej możliwości.** W [symulacji Claude’a](proba-regul-12.md) przy założeniu poprawnej rodziny reguł metoda `agree` potrzebowała średnio 14,2 pytania na 400 wiadomości, przy 216,6 dla zapamiętywania par. Po zmianie warunków poza znaną rodzinę robiła 19,53 błędu bez ostrzeżenia. Sprawdzanie losowych 10% zgodnych odpowiedzi zmniejszyło tę liczbę do 5,45, kosztem wzrostu liczby pytań z 15,1 do 133. Udział 10% jest wariantem eksperymentu. W codziennym czacie potrzebujemy widocznego limitu.

## Plan wydań

| Etap | Funkcja i przykład użytkowy | Co musi przejść przed publikacją |
|---|---|---|
| 11.0.2 | Poprawa rozpoznawania czasu, miejsca, liczby i nieobsługiwanej informacji. „Za ile odjazd?” | Każdy rodzaj pytania × 29 słów × miasto podane lub brak. Dodatkowo „A skąd?”, „Toruń, jaki hotel?”, „jaka cena hotelu?”, „gdzie i kiedy”, odmowa po przeczeniu i odmowa na „Ile zawijamy?” po przyjęciu lekcji „zawijamy → powrót”. To proponowana poprawka, obecne 11.0.1 nadal ma opisany błąd. |
| 11.1 | Typ żądanej odpowiedzi w rekordzie. Wersjonowane zakresy tekstu, odróżnianie ilości od rodzaju jednostki. „Dwie miary” | Źródła UTF-8 z wieloma miarami i identyczną liczbą w dwóch rolach. Każdy istotny fragment ma objaśnienie albo powoduje pytanie. Zmiana dokumentu unieważnia wyliczenia. |
| 11.2 | `adapter` i `probe` w `frame`, dokładne lekcje obejmujące kilka słów i osobny model podpowiedzi. „Po jednym kroku” | Tekst cytowany i zanegowany nie zmienia trybu. Test kolizji, dwóch intencji i odmiany słowa. Niezależne potwierdzenia odpowiedzi, zapisu skrótu i użycia do treningu. Zgodność całego wyjścia w SafeTensors, ONNX i WASM. |
| 12.0 | `agree` dla ograniczonej rodziny reguł, porównanie w tle, działający lokalnie czat i formularz. „Dodane naprawdę?” | Wyczerpujące porównanie 288 rekordów, kolejność i cofanie lekcji, sprzeczności, brakująca cecha, wyczerpanie limitu pytań. Ponowienie zapisu nie tworzy duplikatu. Potwierdzenie wymaga odczytu z właściwej listy. |

Każdy etap zawiera [osobny przykład ze zgłoszenia użytkownika](przyklady-12-13.md), jego działającą wersję WWW, instrukcję po polsku, przykład poprawnej odpowiedzi i przypadek, w którym program ma się zatrzymać.

## Propozycja zmian w języku

Antigravity zaproponował wymienny fragment wag `adapter`, operację `probe` i sprawdzanie pokrycia wypowiedzi. Claude dodał rodzaj oczekiwanej wartości, zgodność reguł i losową kontrolę również wtedy, gdy modele są zgodne. Poniżej szkic wspólnego interfejsu. Nazwy i liczebności są do sprawdzenia na prototypie.

```text
adapter intent from "intent.safetensors" policy suggest
record Question {
    topic: u8
    requested_kind: u8
    conflict: u8
    unknown_terms: u8
    exact_slot: u8
    features: [u8; 128]
}
frame q: Question output 64 {
    if q.topic == 0 || q.conflict != 0 || q.unknown_terms != 0 {
        print "ASK"
    } else {
        if q.exact_slot != 0 {
            if accepts(q.requested_kind, q.exact_slot) {
                print "ANSWER"
            } else {
                print "ASK"
            }
        } else {
            let p = probe intent(q.features)
            if accepts(q.requested_kind, p.first) && p.margin > 0 {
                print "SUGGEST"
            } else {
                print "ASK"
            }
        }
    }
}
```

- **Granica odpowiedzialności.** Zaufany czytnik tworzy rekord, zachowuje zakresy oryginalnego tekstu i wyodrębnia prośbę. Stała funkcja `accepts` sprawdza typ i odrzuca m.in. kod braku pola. Brak danych, dwie różne intencje, negacja oraz pytanie o nieobsługiwaną cechę blokują automatyczną odpowiedź. Znana nazwa hotelu nie spełnia żądania ceny. Przy niezgodnym dokładnym polu można wyłącznie dopytać. W odpowiedzi opartej na danych wykonawca dodatkowo sprawdza temat, wiersz, uprawnienie i cytat.
- **Pokrycie.** Czytnik oznacza osobno słowa pytające, temat, pełną frazę, kwalifikatory i jawnie dopuszczone słowa pomocnicze. Jeśli nie ma dokładnego dopasowania, `unknown_terms` pomija jedną wyodrębnioną frazę badaną przez `probe`. Jej granice muszą wynikać z reguł czytnika. Fraza nie może pochłonąć kwalifikatora lub drugiej intencji. Przy trafieniu dokładnym nie ma tego wyjątku. Pozostawienie choć jednego dodatkowego istotnego słowa bez roli wymaga pytania. Przykład testowy to podpowiedź dla „Kiedy zwijamy obóz w Toruniu?” i wstrzymanie po dodaniu słowa „cena”. Nie wolno dopasować części frazy i zignorować „cena”, „telefon” czy „adres”. Przy „jaki hotel” rodzaj wartości wynika z rzeczownika. W prośbie o dwa pola trzeba rozdzielić zadania albo dopytać.
- **Wynik `probe`.** Dwa najlepsze kody klas, różnica ich punktacji i indeks cechy o największym dodatnim wkładzie w różnicę. Ustalona kolejność klas i cech rozstrzyga kolejność prezentacji. Remis nie daje odpowiedzi. W polu `top_feat: u16le` wartość `65535` oznacza brak dodatniego wkładu. Indeks 0 jest zwykłą cechą. Indeks prowadzi do fragmentu wyłącznie przy jednoznacznym mapowaniu. Margines pomaga ustalić kolejność pytań. Nie jest prawdopodobieństwem ani zgodą.
- **Koszt.** Pierwszy wariant ma całkowite parametry i jawny zakres sum. Kompilator ma odrzucać ryzyko przepełnienia i oszacować rozmiar grafu, liczbę cech i reguł. Wymagamy zgodności wszystkich portów, również przy remisie i pustym wejściu. Czas pierwszego użycia, p95, rozmiar i pamięć mierzymy osobno na CPU i w przeglądarce. Nie zakładamy przewagi nad słownikiem.

## Kiedy reguły wystarczą

Dla małego zbioru cech Claude proponuje eliminować reguły sprzeczne z przyjętymi przykładami. Dla każdej reguły wystarczy zapamiętać, czy nadal pasuje. Ograniczony zapis mógłby wyglądać tak.

```text
rules review: Message -> u8 {
    sender: any or one_of(0..6)
    size: interval(0..12)
    attachment: any or one_of(0..2)
    weekend: any or one_of(0..2)
}
match agree review(message) {
    one(value) => suggest(value)
    many       => ask()
    none       => conflict()
}
```

Wynik `one` znaczy, że na **tym** wejściu wszystkie pozostałe reguły wybierają tę samą wartość. Do samodzielnego użycia w ograniczonej dziedzinie potrzebna jest zatwierdzona polityka. W otwartym tekście wynik pozostaje sugestią. `many` oznacza potrzebę rozróżnienia możliwości. `none` zatrzymuje naukę i pokazuje przykłady, których nie dało się pogodzić.

Dwa zdania, które po obróbce dają identyczny rekord, mogą wymagać różnych odpowiedzi. Pokaż wtedy oba zdania i komunikat „Po przetworzeniu te pytania wyglądają dla mnie tak samo”. Użytkownik może poprawić etykietę lub wskazać brakującą cechę. Dodanie nowej cechy wymaga osobnego sprawdzenia. Więcej powtórek tego samego rekordu nie pomoże.

## Co zobaczy użytkownik

W [Playground](playground.md) chcemy dodać przełącznik **Porównaj z kandydatem**. Po włączeniu obie wersje wykonują odczyt na tych samych wejściach. Tylko aktywna wersja odpowiada użytkownikowi. Kandydat nie może wykonywać zapisów. Wyniki porównania domyślnie pozostają w tej sesji.

Panel pokaże różnicę pól, użyte fragmenty, ostatnie pomyłki i przyciski **Tylko teraz**, **Zapamiętaj frazę**, **Użyj do nauki**, **Pomiń**. Żaden przycisk nie wybiera pozostałych za użytkownika. Przy zgodzie na pytania kontrolne użytkownik ustala ich liczbę na sesję. Część budżetu rezerwujemy na losową próbę zgodnych odpowiedzi. Po wyczerpaniu limitu przestajemy zbierać dodatkowe oceny. Limit audytu nie wyłącza sprawdzania sprzeczności, braków pokrycia i typu odpowiedzi. Wymagane wyjaśnienia nadal obowiązują, a brak odpowiedzi prowadzi do formularza lub wstrzymania zadania.

Panel ma podawać liczebność i metodę doboru kontroli. Nawet przy 20 niezależnie wylosowanych, bezbłędnych kontrolach jednostronna górna granica częstości błędów przy poziomie ufności 95% wynosi około 14% (`1 − 0,05^(1/20)`, model dwumianowy). Przy celowym wyborze najtrudniejszych zadań tego rachunku nie stosujemy.

Do wydania potrzebne będą testy istniejących 128 scenariuszy, wszystkich 24 obowiązkowych odmów z próby fraz i nowych zadań przygotowanych już po zamrożeniu metody. Nie wolno zaliczyć modelu, który odmawia wszystkiego. Chronimy dotychczasowe poprawne odpowiedzi i mierzymy liczbę zadań wykonanych bez korekty, pytania i czas w porównaniu z formularzem. Ocena uczestników pozostaje [osobną próbą](proba-11.md).
