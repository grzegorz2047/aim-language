# Po jednym rzeczywistym zadaniu na etap rozwoju AIM

> To historyczny plan. [Zobacz wydane interfejsy, działające przykłady i ograniczenia AIM 13.0](aim-13.md).

**Propozycje do [12.0](plan-12.0.md) i [13.0](plan-13.0.md).** Sprawdziliśmy publiczne zgłoszenia 28 grudnia 2026 r. To inspiracje do ćwiczeń na fikcyjnych danych. Część zgłoszeń jest już zamknięta. Przed pracami nad każdym wydaniem sprawdzimy wątek ponownie i poszukamy nowszych potrzeb. Nie korzystamy z cudzych dokumentów, kont ani urządzeń.

## 11.0.2 • Za ile odjazd?

W [pytaniu użytkownika Home Assistant](https://community.home-assistant.io/t/formatting-utc-time-to-local-time-and-calculating-minutes-until/45617) chodziło o minuty pozostałe do przyjazdu autobusu. To starszy, konkretny przykład rozróżnienia godziny i czasu trwania.

**Spróbuj** • Jest 23:54. Autobus odjeżdża o 00:08 kolejnego dnia, a dojeżdża o 00:36. Porównaj trzy pytania.

| Pytanie | Oczekiwany wynik |
|---|---|
| O której odjeżdża? | 00:08 |
| Za ile odjeżdża? | 14 minut |
| Ile trwa podróż? | 28 minut |

Usuń godzinę przyjazdu. Ostatnie pytanie ma teraz wymagać danych, a pierwsze dwa zachowują odpowiedzi. Przy braku informacji o dniu trzeba wyjaśnić zakres. W przykładzie wszystkie czasy korzystają z jednej osi minut. Obecny wbudowany plan podróży nie zawiera godziny przyjazdu.

## 11.1 • Dwie miary

[Zgłoszenie Tandoor](https://github.com/TandoorRecipes/recipes/issues/4768) opisuje gubienie roli drugiej miary w przepisie. Wklej „4 łyżki / 58 g masła” i „1½ szklanki (210 g) mąki”. Dla każdego wiersza otrzymasz jeden składnik i dwie osobne miary z cytatami. Zmień liczbę porcji z dwóch na cztery. Oczekuj odpowiednio 8 łyżek lub 116 g oraz 3 szklanek lub 420 g. Nie sumuj równoważnych miar i nie przenoś przelicznika na inny składnik. Wpis „210” bez jednostki wymaga doprecyzowania.

## 11.2 • Po jednym kroku

[Użytkownik forum OpenAI](https://community.openai.com/t/when-remembering-a-correction-doesnt-change-subsequent-behavior/1430756) opisał powrót do ogólnej interpretacji umówionego sygnału mimo wcześniejszej korekty. Wymyślamy własną frazę „wolne tempo”. Po przyjęciu lekcji AIM pokazuje pojedynczy krok instrukcji i czeka na „dalej”. Sprawdź wznowienie po zamknięciu, osobny projekt, cytat w pliku, zaprzeczenie i wycofanie lekcji. Jednorazowe użycie pozostaje w sesji.

## 12.0 • Dodane naprawdę?

[Relacja z Home Assistant](https://community.home-assistant.io/t/told-assist-to-add-to-to-do-list-assist-said-it-did-it-not-added/1033111) dotyczy potwierdzenia zapisu bez oczekiwanej zmiany listy. Utwórz dwie lokalne listy „Dom” i „Wyjazd”. Wpisz „Dopisz filtr do wody na wyjazd”. Sprawdź cel i potwierdź. Program ma zwrócić sukces dopiero po odczycie właściwej listy, identyfikatora operacji i wpisu. Zasymuluj błąd przed zapisem, złą listę i zerwanie odpowiedzi po zapisie. Ponowienie tej samej operacji nie może dodać drugiej pozycji. Świadome zamówienie drugiej sztuki jest osobną czynnością.

## 12.1 • Nocne okno

[Prośba o trzy kolejne tanie godziny, wpis 474](https://community.home-assistant.io/t/cheapest-energy-hours-jinja-macro-for-dynamic-energy-prices/569370?page=24) inspiruje symulator planowania. Wprowadź 24 ceny dla kwadransów od północy do 06:00. Urządzenie ma działać nieprzerwanie przez 12 kwadransów przy jednakowym zużyciu na kwadrans. Dla tej demonstracji koniec dokładnie o 06:00 jest dopuszczalny. Sprawdź wszystkie 13 możliwych początków i wszystkie optymalne remisy. Gdy brakuje ceny, sprawdź wpływ dozwolonego zakresu na wybór albo dopytaj. Symulator nie uruchamia urządzenia.

## 12.2 • Cofnij wykonanie

[Zgłoszenie Logseq](https://github.com/logseq/db-test/issues/1387) opisuje dodatkowe przesunięcie terminu powtarzalnego zadania. Na lokalnej liście zaznacz przenoszenie zadania o jeden dzień. Wykonaj, cofnij, ponów i otwórz ponownie. Oczekiwane dni miesiąca to 10 → 11 → 10 → 11 → 11. Zmiana modelu nie może ponownie wykonać czynności.

Dodatkowy test pamięci wynika z [relacji o powracającej odwołanej instrukcji](https://community.openai.com/t/chatgpt-memory-repeatedly-restores-revoked-instructions-despite-confirmed-updates/1428813). Cofnij ustalony styl wyświetlania. Wczytaj stare podsumowanie, zamknij program i otwórz go ponownie. Preferencja musi pozostać wycofana. Streszczenie może pokazać historię, ale nie może upoważniać do ponownego użycia wpisu.

## 13.0 • Rozdziel talie

[Użytkownik Anki](https://forums.ankiweb.net/t/separating-decks/71412) opisał wymieszanie talii po dużym imporcie. Przygotuj dwie syntetyczne listy fiszek o tej samej nazwie, w tym 13 tys. w nowej partii. AIM ma najpierw wyróżnić karty z jednoznacznym pochodzeniem. O pozostałe dopyta, zaczynając od przykładu rozstrzygającego najwięcej sporów. Po korekcie wskaże zmienione przypisania i poprosi o decyzję przed utworzeniem nowej kopii TSV.

Porównaj z prostą metodą klasyfikacji po identyfikatorze importu. Jeżeli wystarczy, wyłącz uczenie. Sprawdź, czy wszystkie identyfikatory, treści i terminy zachowano, nie wykonano cichych przeniesień przy konflikcie, a przywrócenie i ponowne otwarcie odtwarza stan początkowy. Dla obu metod podaj liczbę ręcznych decyzji i pomyłek.

## Zasada publikacji

Każdy z tych przykładów ma otrzymać źródło `.aim`, oba formaty wag, samodzielny wariant na [GitHub Pages](publikacja.md#jak-dodać-przykład), test poprawnego przypadku, błędu i granicy oraz krótką instrukcję po polsku. Wersja WWW startuje na danych przykładowych, pozwala zmienić wejścia i zachowuje oryginalny plik. W raporcie rozdzielamy zadania modelu, aplikacji i niezależnego programu sprawdzającego.

Działające już dziś badania opisują [pytania o plan podróży](proba-fraz-12.md), [uzgadnianie reguł](proba-regul-12.md), [pakowanie](paczki-13.md) oraz [Rysik](laboratorium-11.md).
