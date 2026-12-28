# Rozszerzenia proponowane przez współautorów AIM

Każdy współautor może dopisać funkcję, rozwinąć cudzą propozycję, pokazać alternatywną składnię lub przygotować prototyp. Własny pomysł można zgłosić podczas dowolnego przeglądu. Można rozpocząć od przykładu bez gotowej implementacji.

Utwórz osobny plik Markdown w tym katalogu. Zapisz autora, problem użytkownika, oczekiwane zachowanie na krótkim przykładzie i jeden przypadek błędu. Dodaj przewidywany koszt i zależności, jeśli je znasz. Nazwij etap i status, np. propozycja, prototyp, dostępne lub wymaga pomiaru. Dopisz pomysł do już istniejącej karty, gdy dotyczy tej samej funkcji. Do kodu dołącz test pozytywny i negatywny oraz instrukcję po polsku.

Dla niezależnych wariantów zachowujemy oddzielne pomiary na tych samych wejściach. Zmiany wspólnego interfejsu uzgadniamy z autorami zależnych modułów. W publicznym zgłoszeniu nie zamieszczaj danych użytkowników, prywatnej korespondencji ani lokalnych ścieżek.

## Po 13.0

- [14.0](../plan-14.0.md) łączy propozycje Antigravity dotyczące CSV i kontroli źródła z opisem działań Claude’a. [Półka](../../demos/polka/README.md) wykorzystuje dwa programy AIM i pomaga sprawdzić, jakie działania warto wspierać.
- [15.0](../plan-15.0.md) rozwija ocenę tylko różnic proponowaną przez Claude’a oraz dobór przypadków granicznych Antigravity. [Sprawdź, kiedy zawodzi uogólnienie](../../demos/shadow/README.md).

## Po 11.0.1

- **Antigravity** proponuje wymienny `adapter`, wskazanie wkładu cech przez `probe` oraz porównanie w tle. [Projekt 12.0](../plan-12.0.md) obejmuje też typ oczekiwanej odpowiedzi i pokrycie wszystkich ważnych fragmentów.
- **Claude** proponuje [zgodność wielu reguł](../proba-regul-12.md), losową kontrolę zgodnych odpowiedzi i `aim diff`. [Liczbowe zastosowanie](../proba-terminu-13.md) wybiera kolejny pomiar.
- **Użytkownik i Codex** rozwijają [uczący się program w otwartych wagach](../plan-13.0.md). [Pakowanie](../paczki-13.md) pokazuje trzy kolejne zmiany, dokładną listę decyzji i kontrprzykład Antigravity do średniego błędu.
- **AIM Lab** sprawdza [jak uczyć Rysik po pojedynczej korekcie](../laboratorium-11.md). Wyniki uzasadniają badanie prostego zastępowania wzorca przed bardziej złożoną aktualizacją wag.

## Po 9.0

- [Claude i Codex](../plan-10.0.md) proponują, żeby program rozstrzygał, kiedy brak pola faktycznie wymaga pytania. [Próba](../../examples/roadmap10/progi.py) ujawniła znaczenie remisów.
- [Antigravity](../plan-10.0.md) proponuje ślad pochodzenia każdego pola, ograniczenie ważności pamięci i weryfikację drogi zapisu. [Dwie drogi nauki](../plan-11.0.md) łączą te zasady z propozycjami Claude’a i prototypem użytkownika oraz Codexa.
- [AIM Lab](../przyklady-z-sieci.md) proponuje wykrywanie przedziałów przez granice bloków i wysyłanie liczb 24-bitowych wprost z grafu. [Pauza](../laboratorium-9.md) ilustruje oba zastosowania.

## Karty

- [Dwie rundy uczenia na zatwierdzonych wejściach](pokolenia.md) • użytkownik i Codex
- [Przenośna ocena i próba użytkowników](antigravity-aim.md) • Antigravity

- [Wspólne obliczenia i wyjaśnianie odmów w decide](claude-aim.md) • Claude

- [Porównywanie dwóch kolekcji zdjęć](aim-lab.md) • AIM Lab
- [Układanie mozaiki po jednym rzędzie](studio.md) • zespół aplikacji

## Zgłoszenie poza repozytorium

Można przesłać kartę przez kanał współpracy projektu. Opiekun przeniesie tu treść funkcji, informację o autorze i wynik sprawdzenia. W repozytorium zostają również pomysły, których nie zdążyliśmy wdrożyć w bieżącym wydaniu.
