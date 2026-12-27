# Dodatkowy program dla każdego wydania AIM

**Zasada od 9.0.1.** Oprócz głównej funkcji języka i prac AIM Lab do wydania dołączamy jeden nowy, uruchamialny przykład na podstawie aktualnie sprawdzonej prośby człowieka. Kandydatów poniżej zweryfikowaliśmy 27 grudnia 2026 r. W dniu rozpoczęcia prac nad daną wersją ponownie sprawdzimy wątek, poszukamy świeższych zgłoszeń i w razie potrzeby zmienimy zadanie. Zamknięte pytanie może być dobrym przykładem do nauki. Nie traktujemy pojedynczego wątku jako badania rynku ani jako dowodu, że inne programy nadal mają tę usterkę.

| Wersja | Program i źródło potrzeby | Jak użyć i co sprawdzić |
|---|---|---|
| 9.0.1 | **[Nocna zmiana](nocna-zmiana.md)**, gotowa na AIM 9.0. [Arkusz z przerwą przez północ](https://www.reddit.com/r/excel/comments/1wg67l6/formulas_with_time_past_midnight/) | Podaj godziny pracy i przerwy. Zmiana 22:00–06:00 z przerwą 23:45–00:15 daje 450 minut. Gdy nie wiadomo, czy wykorzystano przerwę, pokaż 450 i 480 oraz zapytaj. Sprzeczne dane wymagają odmowy. |
| 9.1 | **Gdzie to napisano?** [Pytanie o fizyczne strony PDF w Firecrawl](https://github.com/firecrawl/firecrawl/issues/3800) | Wczytaj tekst z podziałem na strony. Podświetl źródło odpowiedzi. Dokument z pustą drugą stroną ma wskazać stronę 3. Zmiana pliku wymaga odświeżenia cytatu. Dekoder PDF dostarcza aplikacja. |
| 9.2 | **Zmień tortownicę**. [Przeliczanie przepisu z formy 8 na 6 cali](https://www.reddit.com/r/Baking/comments/1tr6jko/help_with_recipe_scaling/) | Dla okrągłych form, tej samej wysokości i tej samej liczby warstw przelicz proporcję pól. Z 160 g powinno wyjść 90 g. Wymagaj dodatnich średnic i zgodnych jednostek. Zaokrąglaj dopiero wynik. |
| 10.0 | **Zużyj zapasy**. [Użytkownik chce mniej dodatkowych zakupów i resztek](https://www.reddit.com/r/MealPrepSunday/comments/1rfmx8q/is_there_actually_a_meal_planning_tool_that/) | Wybierz posiłek ze swojej listy, uwzględnij produkty, liczbę osób, czas i dostępność piekarnika. Testuj brak możliwego dania, remis i zmianę wyboru od 45 minut. [Próba progów](../examples/roadmap10/progi.py) obejmuje już część obliczeń na danych syntetycznych. |
| 10.1 | **Pranie gotowe**. [Fałszywy alarm po połączeniu urządzenia w Home Assistant](https://community.home-assistant.io/t/haier-hon-integration-false-cycle-finished-trigger-when-washing-machine-reconnects/1007964) | Odtwórz historię stanów z pliku. Zniknięcie urządzenia i ponowne połączenie zakończone kodem 7 nie wystarcza do ogłoszenia końca prania. Po potwierdzonej pracy i dwóch komunikatach zakończenia pokaż jeden alarm. Sprawdź również utracone alarmy po restarcie. Mapowanie dotyczy tej integracji. |
| 10.2 | **Tylko ten raport**. [Utrata wybranego źródła po skróceniu rozmowy](https://github.com/odysseus-dev/odysseus/issues/4005) | Przypnij dokument i jego wersję. Po skróceniu historii zapytaj o liczbę, która jest inna w sąsiednim raporcie. Odpowiedź ma prowadzić do przypiętej wersji. Po jej usunięciu program prosi o nowe źródło. |
| 11.0 | **Koszyk na jednostkę**. [Porównanie cen w sklepach wraz z nazwą najlepszego sklepu](https://www.reddit.com/r/googlesheets/comments/1tz1ga6/grocery_price_comparison_help/) | Wczytaj ceny i gramatury. Wskaż nazwę sklepu i cenę za 100 g. Przy 6 zł za 300 g i 9 zł za 500 g wybierz drugi sklep. Nie mieszaj gramów i sztuk. Naucz skrótu opakowania, wycofaj go i sprawdź, czy stare porównania pozostały poprawne. |

Wszystkie siedem programów działa w [katalogu](katalog.md). Zobacz instrukcje dla [zmiany nocnej](nocna-zmiana.md), [9.1–10.0](uzytkowe-10.md) oraz [10.1–11.0](uzytkowe-11.md). Wymienione wartości, kryteria odbioru i ograniczenia są naszymi przykładami testowymi. Na użytkownika nie przenosimy obowiązku dostarczenia swoich plików.

### Poprawka 11.0.1

[Przestawiony zegar i blokada funkcji aplikacji](https://www.reddit.com/r/DreamlightValley/comments/1ytupvo/war_is_over/) zainspirowały [przykład odzyskiwania kontroli nad lokalną pamięcią](zegar.md). To ćwiczenie w Pythonie korzysta z profilu czatu AIM na dysku. Możesz je wykonać bez zmiany zegara systemowego i bez udostępniania własnego profilu.

## Co trafia do repozytorium

1. Bezpośredni odsyłacz do pytania, data sprawdzenia i krótkie wyjaśnienie problemu. Przykład używa autorskich danych. Nie kopiujemy czyichś dokumentów ani nagrań.
2. Źródło `.aim`, odtwarzalne otwarte wagi, polecenie lub okno demonstracyjne, próbka wejścia i oczekiwany wynik. Instrukcja mówi, które obliczenia wykonuje model, a które aplikacja.
3. Test zwykłego przypadku, błędu i granicy. Porównanie ONNX i SafeTensors oraz sprawdzenie z niezależnym wyliczeniem. Dla interfejsu także próba obsługi bez nadpisywania oryginału.
4. Instrukcja w języku polskim, ograniczenia i odnośnik z informacji o wydaniu. Jeśli pojawi się pilna poprawka, przykład można dostarczyć oddzielnie, szybciej publikując samą poprawkę.

## Każdy nowy przykład ma działać na GitHub Pages

Dodając program, przygotuj też [wpis w katalogu i testy przeglądarkowe](publikacja.md#jak-dodać-przykład). W instrukcji wydania dołącz bezpośredni adres przykładu z danymi demonstracyjnymi i pierwszą czynność, którą warto wykonać. Jeśli część programu wymaga natywnej aplikacji, opisz zakres wersji WWW i zaproponuj działający wariant w przeglądarce.

## Równoległy tor AIM Lab

[Pauza](laboratorium-9.md) rozwiązuje [zgłoszony problem skracania ciszy w narracji](https://forum.audacityteam.org/t/truncate-silence-issue-on-macos-26-5-2/153297). To dodatkowy eksperyment poza powyższą listą. W [dwóch seriach](laboratorium-9-pomiar.md) wszystkie warianty wytworzyły identyczny WAV. Szybszy wynik całego montażu zmieniał się między seriami, a wyspecjalizowane C wyraźnie wygrało samą decyzję.

Następna próba Lab powinna przetwarzać próbki i przerwy w jednym przebiegu, pamiętać stan na granicy bloków oraz bezpośrednio emitować dwudziestoczterobitowe indeksy. To propozycje funkcji AIM Lab. Punkt odniesienia to pełna aplikacja w C z optymalizacją dla procesora, osobno mierzona część wspólna i identyczny format wyjścia. Zmieniaj dane i kolejność wykonania. Publikuj surowe czasy, medianę, p95, koszty budowy i startu oraz zużycie pamięci. Przy rozbieżności bajtów wstrzymaj porównanie. Za zwycięstwo uznajemy tylko powtarzalną przewagę na tym samym zadaniu.

[Plan 10.0](plan-10.0.md) · [Plan 11.0](plan-11.0.md) · [Zgłoś własną funkcję](pomysly/README.md)
