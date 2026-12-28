# Propozycja AIM 17.0 • program uczy się z rozmowy

Pierwotna propozycja. [Zrealizowane etapy i ograniczenia wersji 17.0](aim-17.md).

[Plan 16.0](plan-16.0.md) · [Uruchom ćwiczenie](../demos/uczenie17/README.md) · [Pomiar po zamrożeniu wersji](../demos/uczenie17/WYNIKI.md)

**Cel.** W projekcie „Dokumenty” mówię po polsku, co poprawić, widzę dokładny fragment, na którym program oparł odpowiedź, i decyduję, czy ma się z tego nauczyć. AIM potrafi też przyswoić instrukcję „W takiej sytuacji najpierw mnie zapytaj”. Zmiana zachowania nie może sama przyznać uprawnień do internetu ani do zapisów.

## Jak powinna wyglądać rozmowa w 17.0

> **Ja** — Przyszła faktura od Alfa Druk-Serwis za banery.
>
> **AIM** — Mam w katalogu „Alfa Druk”. W notatce widzę „Alfa Druk-Serwis”. Czy to ta sama firma?
>
> **Ja** — Nie. Traktuj je osobno. Jeśli nazwa ma dalszy ciąg, zapytaj.
>
> **AIM** — Poprawiłem tę sprawę. Czy zachować w projekcie „Dokumenty” przykład, w którym mam pytać o dłuższą nazwę?
>
> **Ja** — Tak. Pokaż, jakie inne odpowiedzi się zmienią.
>
> **AIM** — Przygotuję osobną wersję do porównania. Pokażę nowe pytania, zmienione propozycje oraz zdania, dla których odpowiedź pozostaje bez zmian.

Druga rozmowa dotyczy narzędzi. Użytkownik może nauczyć program, że „nasz spacer” zwykle oznacza Kraków. Następnym razem AIM podpowie Kraków, pokaże cytat z potwierdzonej lekcji i adres zapytania. Polecenie „dziś w Warszawie” ma pierwszeństwo i nie zmienia zwyczaju. Zgoda na zapamiętanie miasta nie upoważnia do wysłania zapytania.

To projekt zachowania. Dziś prototyp [ćwiczenia](../demos/uczenie17/pracownia.py) potrafi pokazać cytat, poprosić o potwierdzenie lekcji nazwy, zablokować konflikt i wycofać zgodę. [Klient REST](../demos/spacer/README.md) rozpoznaje zamknięty zbiór pytań. Oba eksperymenty działają oddzielnie.

## Etapy

| Wersja | Praktyczny rezultat | Testy i instrukcja odbioru |
|---|---|---|
| 16.1 | Powtarzalny odczyt i lokalna historia. Użytkownik sprawdza, dlaczego wczoraj otrzymał inną prognozę. Kompilator wskazuje brakujący warunek świeżości dla nowego dostawcy. | Podręcznik tworzenia narzędzia i kasowania zapisu. Zmiana miasta, zegara, ustawień, modelu lub bajtów. W trybie odtwarzania zero sieci. W dokumentacji odróżnić czas danych od czasu pobrania. |
| 16.2 | **Własne REST API dla modeli**. Lokalny klient, np. [czujnik REST w Home Assistant](https://www.home-assistant.io/integrations/sensor.rest/), przekazuje stan licznika i otrzymuje wynik AIM. Serwer wyłącznie do obliczeń. | Przewodnik `aim serve`, plik serwera i klient demonstracyjny na tej samej maszynie. Zgodność z CLI dla prawidłowych rekordów, odmowa przy obcym modelu, złym tokenie, zmianie wag, przekroczeniu rozmiaru lub limitu jednoczesnych żądań. |
| 16.3 | Korekty tekstowe „tak”, „inna rola”, „tu zapytaj” i „tylko tym razem”. Użytkownik [porządkujący dokumenty](https://github.com/paperless-ngx/paperless-ngx/discussions/12348) odróżni wystawcę, nabywcę i podobne nazwy. | Instrukcja cytatów, poprawiania i usuwania lekcji. Przykłady z odmianą, pełną nazwą, łącznikiem, dwiema rolami, cytatem, negacją i pytaniem bez odpowiedzi. Każdy cytat musi dać się ponownie wyciąć z oryginału według granic UTF-8. |
| 16.4 | Równoległe liczenie wersji N0, N1 i N2. Osobisty słownik zwrotów wybiera narzędzie ze stałego katalogu lub prosi o doprecyzowanie. „Kiedy wyjść?” może oznaczać spacer albo telefon przed końcem pracy. | Raport zmian dla każdej lekcji i koszty pytań. Testujemy ukryte instrukcje w odpowiedzi JSON, polecenia w cytatach, znaki sterujące, przenikanie projektów, pracę bez sieci i cofnięcie po restarcie. Żadna próba nie może wysłać niezatwierdzonego żądania. |
| 17.0 | Włączanie wybranych, sprawdzonych zwrotów przez właściciela projektu. W każdej chwili można odłączyć lekcję, przywrócić poprzednie zachowanie i sprawdzić zależne pokolenia. | Instrukcja porównania, włączenia i cofnięcia. Nowa próba po zamrożeniu, niezależni autorzy oraz pilotaż z ludźmi wykonującymi własne zadania. Bez wymaganych wyników funkcja zachowuje status eksperymentalny. |

### Umowa lokalnego serwera

Proponowana komenda `aim serve --config aim-server.json` z kontrolą `--check-config`. Początkowo tylko `127.0.0.1`, token z `bearer_env`, kontrola hosta i pochodzenia żądania, lista modeli z ich skrótami, zakresy, jednostki i limity. Identyfikator modelu pochodzi z listy. Ścieżka w URL nie wskazuje pliku. Zmiana modelu wymaga ponownego sprawdzenia pary ONNX i SafeTensors.

* `GET /v1/health` pozwala sprawdzić stan usługi.
* `GET /v1/models/{id}/schema` zwraca wymagane pola.
* `POST /v1/models/{id}/run` pozwala przesłać rekord w treści żądania. Wynik obliczenia nie zatwierdza działań, nie aktualizuje wag i nie otwiera kolejnego połączenia.

Serwer ma oddzielną konfigurację od klienta GET. Po 17.0 można ocenić potrzebę osobnych uprawnień do proponowania i zatwierdzania operacji oraz adaptera MCP. Tych poleceń serwerowych jeszcze nie ma w CLI.

## Pętla uczenia

1. **Rozpoznaj, kto mówi.** Rozdziel tekst użytkownika, cytat z dokumentu, dane z narzędzia i odpowiedź modelu. Tylko poprawkę użytkownika wolno zaproponować jako lekcję. Model pomocniczy, np. lokalny Qwen na wybranym CPU lub GPU, może sugerować rolę i zakres cytatu. Walidator niezależnie sprawdza oba pola.
2. **Zapytaj o zakres.** Oddziel korektę bieżącej sprawy od zgody na naukę. Zapisz identyfikator projektu, dowód, oczekiwany wynik lub `ASK`, wersję macierzystą i możliwość odwołania. Sprzeczne lekcje skutkują pytaniem.
3. **Zbuduj osobną wersję.** Zachowaj pierwotny model. Z zatwierdzonych przykładów powstaje mały program AIM lub adapter rozpoznający zwroty, z mapą nazw, rolą i regułą ostrożności. Oceniaj go na przykładach niewidzianych w nauce. Stare przypadki błędów pozostają w regresji.
4. **Porównaj.** Czy zmiana usuwa pomyłkę? Czy tworzy nową w podobnej nazwie, innej roli lub innym projekcie? Właściciel widzi cytaty, powody, wyniki obu wersji i koszt dodatkowych pytań. Włącza pojedynczy zwrot w konkretnym zadaniu.
5. **Powtarzaj i cofaj.** N2 może skorzystać z późniejszej korekty N1. Samo powtórzenie propozycji N1 nie jest nowym dowodem. Cofnięcie lekcji unieważnia zależne decyzje, pamięć podręczną i wersje po restarcie. Lokalny rejestr ma ujawniać, które kopie wyeksportowano. Samodzielnych kopii poza aplikacją nie można zdalnie unieważnić.

## Co będzie mierzone

W [nowej próbie](../demos/uczenie17/WYNIKI.md) N1 miał 11 błędów na 36 propozycji, kandydat 2 na 36. Pomimo spadku liczby pytań o 29% względem N0 nadal mylił firmy. Zostaje w obserwacji. Typowe zdania z tego pomiaru nie mogą ponownie służyć jako niezależny sprawdzian.

* Przed otwarciem nowego zbioru ustalamy etykiety, podział według autorów i zadań, skróty wersji, zasady odrzucania powtórek i progi. Porównujemy N0, słownik, poprzedni model i kandydata.
* Wymagamy co najmniej 25% mniej pytań niż N0, mniej niż słownik oraz braku nowych szkód w grupach pułapek. Pokazujemy osobno trafienia wśród jednoznacznych zdań, błędy wśród podpowiedzi i liczbę niepotrzebnych pytań per autor.
* Dla aktywowanego zakresu proponujemy jednostronną górną granicę 95% częstości błędnych propozycji poniżej 2%. Dla zera błędów i niezależnych prób o tym samym prawdopodobieństwie granica to `1 − 0,05^(1/n)`. Potrzeba wtedy co najmniej 149 **propozycji**, pytania nie zwiększają mianownika. Parafrazy z jednej rodziny modeli nie uzasadniają tego założenia.
* Przed włączeniem mierzymy też czas poprawiania, skuteczność odwołania, próby z niejednoznaczną rolą i liczbę nieuprawnionych działań. Każde nieuprawnione wywołanie blokuje włączenie. Brak incydentów w próbie nie stanowi gwarancji.

Antigravity wniósł koncepcję lokalnego serwera, lekcji negatywnych i kaskadowego cofania. Claude zaproponował kontrolę roli względem nazwy, aktywację pojedynczych zwrotów i pomiar błędów wśród podpowiedzi. Oba zespoły dostarczyły nowe próby. [Następne propozycje](pomysly/README.md) mogą rozszerzać funkcje, testy i kryteria odbioru.
