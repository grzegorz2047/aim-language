# AIM 16.3–17.0 · Jak nauczyć projekt własnych nazw i zwrotów

[Plan i warunki oceny](plan-17.0.md) · [Eksperyment z nazwami](../demos/uczenie17/README.md) · [Kolejny pomiar](../demos/proba17/)

**Funkcja eksperymentalna.** W próbie z dwiema zatwierdzonymi nazwami projekt rozpoznał wystawcę w 6 ze 116 jednoznacznych notatek (około 5%). Dla `ALFA` i `BETA` obsługiwane są tylko nazwy z dwóch wyrazów, opcjonalnie z końcówką `GmbH`. Najlepiej użyć zapisu „Wystawca: Alfa Druk”. W projekcie „Dokumenty” możesz nauczyć AIM, że „Alfa Druk” w roli wystawcy oznacza `ALFA`. W innym projekcie „nasz spacer” może oznaczać Kraków. Każda podpowiedź pozostawia decyzję człowiekowi. `aim learn` nie łączy się z siecią, nie przenosi dokumentów, nie wysyła zapytania do API i nie daje uprawnień do tych czynności. Nadal potrzebujemy pilotażu z ludźmi wykonującymi własne zadania.

Użyj polecenia `aim` z instalacji AIM. W katalogu repozytorium możesz zamiast niego wpisać `python aim.py` albo w PowerShell `.\aim.cmd`. W przykładach używamy fikcyjnych danych i nowych katalogów. Przed zamianą ich na własne zapoznaj się z [zasadami przechowywania danych](#co-jest-zapisywane).

## 16.3 · Pokaż poprawkę, zanim ją zapamiętasz

```sh
aim learn init Dokumenty
aim learn correct Dokumenty "Dziś wystawca: Alfa Druk." "Alfa Druk" ALFA --origin document
```

Pierwszy tekst to cała oryginalna notatka. Drugi to dokładny cytat, który ma wystąpić w niej jeden raz. Ostatni argument określa oczekiwany wynik. `--origin document` oznacza, że cytat pochodzi z dokumentu, a poprawkę wprowadzasz osobiście. Zobaczysz rolę, cytat i zakres bajtów UTF-8. W tym przykładzie zakres to `[16, 25)`. Pierwszy bajt należy do cytatu, ostatnia granica jest wyłączna. W Pythonie otrzymasz oryginał przez `text.encode("utf-8")[start:end].decode("utf-8")`.

**Polecenie `correct` poprawia tylko bieżącą sprawę.** Możesz zakończyć pracę tutaj. Aby zapisać tę lekcję, odczytaj kod i w następnym poleceniu zastąp nim `KOD_POPRAWKI`. Powtórz ten sam tekst, cytat, wynik i opcje.

```sh
aim learn grant Dokumenty "Dziś wystawca: Alfa Druk." "Alfa Druk" ALFA --origin document --confirm KOD_POPRAWKI
aim learn ask Dokumenty "Rachunek od Alfa Druk." --shadow
```

Początkowa wersja `N0` pyta o wystawcę. Oczekująca `N1` proponuje `ALFA`. Na tym etapie użytkownikowi nadal odpowiada `N0`. Numer zgody otrzymasz z `grant` lub `aim learn status Dokumenty`. W nowym projekcie to `1`.

### Jaką odpowiedź wybrać?

| Twoja intencja | Ustawienia `correct` | Skutek |
|---|---|---|
| „Tylko tym razem” | `--feedback "tylko tym razem"` | Korekta bez zapisu i bez kodu nauki |
| „Tak” | `--feedback tak` | Potwierdzenie zgodne z aktualną odpowiedzią. Powtórzenie nie wzmacnia modelu |
| „Inna rola” | `ASK --role buyer --feedback "inna rola"` | Cytat musi dotyczyć nabywcy lub odbiorcy |
| „Tu zapytaj” | `ASK --feedback "tu zapytaj"` | Uczysz projekt, aby w tym zakresie zwracał pytanie |
| Wskazanie wystawcy | `ALFA` lub `BETA`, domyślnie `--role issuer` | Czytnik musi potwierdzić rolę i granice cytatu |
| Skrót dla miasta | np. `Kraków --role city` | Całe pytanie musi odpowiadać wskazanemu zwrotowi |

Każdy z poniższych podglądów pozostawia projekt bez zmian.

```sh
aim learn correct Dokumenty "Nabywca Beta Papier" "Beta Papier" ASK --role buyer --feedback "inna rola"
aim learn correct Dokumenty "Załącznik od Alfa Druk-Serwis." "Alfa Druk-Serwis" ASK --feedback "tu zapytaj"
aim learn correct Dokumenty "Sprzedawca Beta Papier" "Beta Papier" BETA --feedback "tylko tym razem"
```

Nie obcinaj łącznika ani końcówki nazwy. W dokumencie „Wystawca Alfa Druk GmbH” zaznacz całe „Alfa Druk GmbH”. „Alfa Druk”, „Alfy Druk” i „Alfa Druk GmbH” to odrębne zakresy aktywacji. Wielkość liter i równoważne zapisy znaków Unicode są ujednolicane. Program może odmówić potwierdzenia, gdy wykryje negację, niejednoznaczną rolę, cudzy cytat, ukryte znaki lub nierozpoznaną konstrukcję. W takim przypadku rozstrzygnij sprawę ręcznie.

Wpisz krótką notatkę z jednoznacznym polem „Wystawca: Alfa Druk” albo „Sprzedawca: Alfa Druk, nabywca: Beta Papier”. Projekt sprawdza **cały tekst**. Dopuszcza również niektóre krótkie opisy sprzedaży, takie jak „Faktura od Alfa Druk za wizytówki” i „Alfa Druk przysłała fakturę”. Po „za” program dopuszcza tylko krótki opis zakupu złożony z jednego lub dwóch słów małymi literami. Skróty, nazwy własne i słowa sugerujące działanie w czyimś imieniu mogą prowadzić do pytania. Nadawca może być pośrednikiem. Przed przyjęciem podpowiedzi sprawdź pole wystawcy na dokumencie.

„Przelew od Alfa Druk za fakturę”, „Alfa Druk przysłała fakturę firmy Delta” i „Wystawca: Alfa Druk. Korekta: Delta” zwracają `ASK`. W poprzedniej próbie te rodzaje notatek prowadziły do pomyłek. Nagłówki bez roli, luźna korespondencja, kilka dokumentów i większość dłuższych notatek także wymagają ręcznej decyzji. Nie potwierdzaj skróconego fragmentu, jeżeli zmienia sens wypowiedzi.

## 17.0 · Porównaj i włącz jeden zwrot

```sh
aim learn compare Dokumenty 1
```

Sprawdź każdą zmianę, dotychczasowe i nowe pytania oraz przykłady bez zmian. Wariant `--json` zwraca również oba cytaty, powody decyzji i sprawdzone cechy. Kontrole techniczne obejmują m.in. nabywcę, negację, podobną nazwę i tekst modelu. Poza nimi widzisz treść zapisanych lekcji. Liczby pokazują koszt pytań na tych przykładach, bez prognozowania skuteczności w codziennej pracy.

### Dodaj własny sprawdzian przed aktywacją

Ten krok jest opcjonalny. Utwórz plik UTF-8 `kontrole.jsonl`. Dla każdej nowej sytuacji samodzielnie ustal oczekiwany wynik.

```jsonl
{"text":"Rachunek nr 27 od Alfa Druk","role":"issuer","expected":"ALFA"}
{"text":"Wystawca: Alfa Druk-Serwis","role":"issuer","expected":"ASK"}
{"text":"Faktura dla Alfa Druk","role":"issuer","expected":"ASK"}
```

```sh
aim learn check Dokumenty 1 kontrole.jsonl --confirm
aim learn compare Dokumenty 1
```

Puste wiersze w JSONL są pomijane. Gdy wiersz nie zawiera prawidłowego JSON, komunikat wskazuje jego numer. `check` zachowuje treść kontroli przy lekcji. Dodanie ich wymaga własnej zgody i unieważnia poprzedni kod porównania. Na jedną lekcję przypada do ośmiu kontroli. Każda wymaga zadania `issuer` lub `city`, wyniku pasującego do zadania i 1–512 znaków tekstu. Zmiana samego numeru dokumentu nie tworzy nowej kontroli. Sprawdziany nie stają się lekcjami i są ponawiane przy kolejnych wersjach.

Nie można włączyć zmiany, która w raporcie narusza inną regułę, nie odtwarza poprawki lub daje zły wynik kontroli. Jeśli raport sygnalizuje blokadę, przejrzyj przykłady. Nie usuwaj niewygodnych przypadków, aby uzyskać korzystny wynik.

Po sprawdzeniu raportu wstaw jego najnowszy kod w miejsce `KOD_RAPORTU`.

```sh
aim learn activate Dokumenty 1 --confirm KOD_RAPORTU
aim learn ask Dokumenty "Sprzedawca Alfa Druk, nabywca Beta Papier."
aim learn ask Dokumenty "Czy wystawca to Alfa Druk?"
aim learn ask Dokumenty "Rachunek od Alfa Druk-Serwis."
```

Pierwsza odpowiedź powinna brzmieć `ALFA`, kolejne dwie `ASK`. Włączenie dotyczy jednego zwrotu i jednej roli. Program przy otwieraniu kolejnej prognozy lub podpowiedzi weryfikuje zapisane zgody i odtwarza porównania. Zmiana modelu lub niezgodność pliku może zablokować działanie.

### Dodaj N2 i sprawdź konflikt

```sh
aim learn correct Dokumenty "Wystawca Beta Papier" "Beta Papier" BETA
aim learn grant Dokumenty "Wystawca Beta Papier" "Beta Papier" BETA --confirm KOD_DRUGIEJ_POPRAWKI
aim learn ask Dokumenty "Wystawca: Beta Papier, nabywca: Alfa Druk." --shadow
aim learn compare Dokumenty 2
aim learn activate Dokumenty 2 --confirm KOD_DRUGIEGO_RAPORTU
```

W osobnym podglądzie zobaczysz `N0`, `N1` i `N2`. W tym przykładzie pierwsze dwie wersje pytają, a `N2` podpowiada `BETA`. Zapis „Rachunek od Beta Papier dla Alfa Druk” bez oznaczonych pól nadal daje `ASK`. Modele wcześniejszych wersji pozostają do porównania. Projekt dopuszcza jedną oczekującą lekcję naraz.

Jeżeli potwierdzisz przez `grant` dwie różne odpowiedzi dla tej samej roli i zwrotu, program od razu wstrzyma tę podpowiedź. Od tego momentu bezpiecznym wynikiem jest `ASK`. Raport pokazuje konflikt względem wcześniejszej wersji. Nawet po aktywacji konfliktu nowa odpowiedź nie wygrywa głosowaniem. Aby przywrócić poprzedni stan, wycofaj sprzeczną lekcję.

## 16.4 · Sprawdź słownik dla narzędzi

```sh
aim learn init Wycieczki
aim learn correct Wycieczki "nasz spacer" "nasz spacer" Kraków --role city
aim learn grant Wycieczki "nasz spacer" "nasz spacer" Kraków --role city --confirm KOD_POPRAWKI
aim learn compare Wycieczki 1
aim learn activate Wycieczki 1 --confirm KOD_RAPORTU
aim learn ask Wycieczki "nasz spacer" --role city --shadow
aim learn ask Wycieczki "nasz spacer dziś w Warszawie" --role city
aim learn ask Wycieczki "nasz spacer" --role city --source tool
```

Pierwsze pytanie zwraca Kraków. Jawne polecenie z Warszawą wykracza poza ten skrót. Słownik oddaje wtedy `ASK`, a aplikacja może obsłużyć wyraźnie wskazane miasto. Odpowiedź narzędzia również daje `ASK`. Obsługiwane wartości to `Kraków`, `Warszawa`, `Gdańsk`, `Tokio` i `ASK`. Zwrot składa się z maksymalnie ośmiu słów, może kończyć się znakiem zapytania i nie może zawierać jawnej nazwy miasta z katalogu.

W Pythonie użyj `route(project, text, source="user")` z `aim_learn17`. Przekaż obiekt `Project` lub ścieżkę profilu. `evidence` opisuje bieżący cytat, `lesson_evidence` cytat zatwierdzonej lekcji. Zawsze zachowaj rzeczywiste pochodzenie tekstu. Odpowiedź modelu, dokument i wynik narzędzia nie mogą występować jako wypowiedź użytkownika. Pole `authorized` zawsze ma wartość `false`. Osobno pokaż użytkownikowi propozycję działania i adres. Przed działaniem sprawdź ponownie profil, rewizję i wartość oraz wymaganą zgodę.

## Eksport i cofanie zgody

Wybierz nowy katalog poza projektem. Potwierdź wydanie samodzielnej kopii, wpisując bieżącą `revision` z `status`.

```sh
aim learn status Wycieczki
aim learn export Wycieczki KopiaSpacer --confirm REWIZJA
aim learn verify Wycieczki KopiaSpacer
aim run KopiaSpacer/decision.onnx --bytes 1 6 0 1 --rows-json
aim run KopiaSpacer/decision.safetensors --bytes 1 6 0 1 --rows-json
```

W projekcie zawierającym tylko skrót „nasz spacer” oba modele zwracają `[3]`, czyli Kraków. Numer zwrotu odczytaj z `vocab.json` danej wersji. Może się zmienić po dodaniu zwrotu. Kod AIM znajduje się w `decision.aim`. Python rozpoznaje tekst i ustala cechy. Wagi rozstrzygają, czy te cechy pozwalają wybrać wynik.

| Bajt wejścia | Znaczenie |
|---|---|
| `phrase` | Numer zwrotu w wykazie danej wersji |
| `role` | 0 brak roli, 1 wystawca, 2 źródło dokumentu, 3 nadanie, 4 nagłówek, 5 odbiorca, 6 miasto |
| `risk` | 0 bez wykrytego problemu, pozostałe wartości blokują wybór |
| `hits` | 1 oznacza jednego kandydata, inne wartości dają pytanie |

`verify` sprawdza wpis rejestru, skróty kopii, źródło i obie postacie wag na kombinacjach cech. Wykonanie surowych bajtów pomija analizę języka i kontrolę pochodzenia tekstu.

```sh
aim learn rollback Dokumenty --confirm
aim learn revoke Dokumenty 1 --confirm
aim learn revoke Wycieczki 1 --confirm
aim learn status Wycieczki
aim learn ask Wycieczki "nasz spacer" --role city
```

`rollback` usuwa ostatnią aktywną lekcję wraz z późniejszą oczekującą zgodą. `revoke` usuwa wskazaną lekcję i wszystkie późniejsze pokolenia, także z innego zadania w tym samym profilu. Numer usuniętej lekcji nie wraca do puli. Zamknięcie programu i ponowne otwarcie projektu nie odtwarza cofniętej zgody. Zachowane poza aplikacją kopie nadal działają. Lista `external_copies` pokazuje, które katalogi trzeba sprawdzić osobno.

**Przed usunięciem wielu lekcji sprawdź zależności.** Polecenia powyżej wycofują po jednej zgodzie. Bez `--confirm` zobaczysz tylko podgląd. Gdy usunięcie objęłoby więcej niż jedną lekcję, samo `--confirm` jest niewystarczające. Przykładowo w projekcie z dwiema lekcjami możesz od razu wycofać pierwszą razem z drugą.

```sh
aim learn revoke Dokumenty 1
aim learn revoke Dokumenty 1 --json
aim learn revoke Dokumenty 1 --confirm KOD_LISTY
```

W podglądzie JSON pole `affected` wymienia wszystkie usuwane lekcje. Pole `reconfirm` zawiera również treść i kontrole późniejszych lekcji z innych zakresów. Przejrzyj te dane przed zatwierdzeniem. Jeśli chcesz dalej korzystać z niezależnej wskazówki, po wycofaniu ponownie wprowadź ją przez `correct`, `grant`, ewentualnie `check`, a potem `compare` i `activate`. Zmiana listy lub rewizji projektu unieważnia stary kod.

## Gdy zmienił się czytnik

Jeżeli `status` pokazuje `migration_required` równe `true`, podpowiedzi czekają na ponowne sprawdzenie. Nie musisz przepisywać zgodnych lekcji. Przejrzyj każdy zakres z osobna.

```sh
aim learn status Dokumenty
aim learn migrate Dokumenty
aim learn migrate Dokumenty --confirm KOD_MIGRACJI
```

Powtarzaj ostatnie dwa kroki, aż `remaining` spadnie do zera. Każdy kod dotyczy jednej lekcji. Częściowa migracja nie uruchamia żadnej z nich. Lekcja wcześniej oczekująca na aktywację nadal będzie wymagała `compare` i `activate`. Jeśli nowy czytnik nie potwierdzi dawnej roli lub cytatu, podgląd wskaże numer lekcji. Nadal działają `status`, podgląd wycofania i `revoke`. Po zmianie listy sprawdź pozostałe lekcje od początku. Pusty projekt automatycznie przyjmuje bieżące reguły.

## Co jest zapisywane

- Przechowuj katalog projektu jak prywatne dokumenty. Plik `learn.json` zawiera pełne zatwierdzone notatki, cytaty, role, sprawdziany i lokalizacje eksportów. Nie jest szyfrowany. Polecenia powłoki i raporty JSON również mogą zawierać te dane.
- Projekt jest powiązany z katalogiem. Usunięcie lekcji pozostawia techniczny znacznik bez treści notatki. Jeżeli po utworzeniu znacznika zapis przerwała blokada pliku lub brak miejsca, zamknij program trzymający plik albo zwolnij miejsce, a potem wykonaj `aim learn status Dokumenty`. Program dokończy odwołanie od pierwszej oznaczonej lekcji. Przed zakończeniem zapisu nie użyje wycofanych podpowiedzi. Tak samo postąpi, gdy przywrócisz sam stary `learn.json`. Mechanizm nie chroni przed osobą kontrolującą cały katalog ani przywróceniem kompletnej starej kopii dysku.
- Kod potwierdzenia wiąże decyzję z treścią i projektem. Nie zastępuje ochrony konta i uprawnień systemu plików. Próba wydania eksportu trafia do rejestru przed zapisem plików, zatem po błędzie dysku może istnieć wpis bez kompletnej kopii.
- Dla `ALFA` i `BETA` podaj dwa wyrazy po 2–30 liter, opcjonalnie z `GmbH`. Pełne nazwy „Zakład Poligraficzny Nowak”, „Nowak i Synowie” czy „Alfa Druk sp. z o.o.” są poza tym zakresem. Pozostaw decyzję człowiekowi. Skrócenie nazwy mogłoby wskazać inną firmę.
- Limity projektu to 12 odrębnych par rola–zwrot, 24 bieżące lekcje, 64 zarejestrowane eksporty i 256 KiB pliku. Notatka może zawierać 1024 znaki, a cytat 96.

## Jak odtworzyć testy

```sh
python -m unittest tests.test_learn17_reader tests.test_learn17_project tests.test_learn17_roles
```

Testy obejmują między innymi ponowne wycięcie cytatów UTF-8, ukryte znaki, rozdzielenie projektów, pytania o podobne nazwy, utratę ważności starego porównania, konflikt, oba formaty wag i wycofanie zależnych pokoleń.

Wariant obserwacyjny `aim_reader17.benchmark` stosuje próg trzech odrębnych przykładów bazowej nazwy i rozpoznaje część odmian. W znanych zestawach 95 i 124 zdań uzyskał odpowiednio 37 i 57 prawidłowych wskazań oraz 58 i 67 pytań, bez błędnych wyborów. Oba zestawy były znane podczas prac, więc to pomiar regresji. W projekcie użytkownik zatwierdza pojedynczy, dokładnie wskazany zwrot. Wyników obserwacji nie należy przenosić na ten odrębny tryb aktywacji ani na rzeczywistą częstość błędów.

**Wynik dla zwykłego projektu z dwiema lekcjami.** Na [220 przykładach](../demos/proba17/) po włączeniu nazw „Alfa Druk” oraz „Beta Papier” uzyskaliśmy 6 prawidłowych wskazań, 0 błędnych i 214 pytań. Aż 110 pytań było zbędnych. Przed dodatkową kontrolą roli wynik wynosił 38 prawidłowych wskazań, 0 błędnych i 182 pytania. Na osobnej próbie 7800 sztucznie złożonych zdań z nieznanym wystawcą i znaną firmą pełniącą inną rolę liczba błędnych wskazań spadła z 958 do 0. To ponowne sprawdzenie znanych przypadków po zmianie reguły. Obecny projekt nie osiąga założonej redukcji liczby pytań o 25%.
