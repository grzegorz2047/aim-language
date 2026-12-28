# AIM 14.1–15.0 • Czy zdążę w 15 minut?

Wpisujesz trzy liczby paczek. Program odpowiada, czy zdążysz spakować zamówienie. Możesz poprawić jedną odpowiedź, sprawdzić nową wersję w tle i wybrać, które sprawdzone odpowiedzi wolno zastąpić. Gdy cofasz zgodę, projekt usuwa też zależne wersje.

[Plan i doświadczenie z wyjątkiem](plan-15.0.md) · [Dawny model prognozy minut](pokolenia.md) · [Kod przykładu](../demos/ewolucja/run.py) · [Testy](../tests/test_evolve.py)

## Pierwsza próba bez własnych danych

W katalogu repozytorium po [instalacji zależności](cli.md) wykonaj

```sh
python demos/ewolucja/run.py
```

Skrypt tworzy tymczasowy fikcyjny magazyn. Tylko w tej próbie sam potwierdza kolejne kroki. Uruchamia N0, N1 i N2, sprawdza eksport, wycofuje pierwszą zgodę i otwiera ponownie projekt. Na końcu usuwa dane demonstracji. Aby zachować własny projekt, wykonaj poniższe polecenia. Jeśli pracujesz bez instalacji pakietu, zamień `aim` na `python aim.py`.

## 14.1 • Popraw jeden wynik i zdecyduj o nauce

A, B i C oznaczają paczki zwykłe, kruche i prezentowe. Każdego rodzaju możesz podać od 0 do 6 sztuk. Razem musi być przynajmniej jedna paczka. Przy 342 składach można sprawdzić całą dziedzinę. Wybierz nowy katalog.

```sh
aim evolve init Sklep --simulator --deadline 15
aim evolve predict Sklep 0 4 2
aim evolve correct Sklep 0 4 2 20 --unit min
aim evolve predict Sklep 0 4 2
```

N0 zakłada po dwie minuty za sztukę. Początkowa odpowiedź brzmi „Tak”. Podajesz rzeczywiste 20 minut i jednorazowo otrzymujesz „Nie”. Kolejne pytanie ponownie daje „Tak”. Polecenie `correct` niczego nie dopisuje do lekcji.

Teraz w fikcyjnym magazynie mierzysz trzy kruche paczki. Zajęły dziewięć minut. Jeśli zgadzasz się zapisać ten pomiar w projekcie, wykonaj

```sh
aim evolve propose Sklep 0 3 0 9 --unit min --confirm
aim evolve predict Sklep 0 4 2 --shadow
aim evolve status Sklep --json
```

Zachowaj identyfikator propozycji `ID1` z pierwszego polecenia. Zastępuj nim napis `ID1` w dalszych przykładach. Masz jeden oczekujący wariant. Graf AIM proponuje wzrost czasu jednej kruchej paczki z dwóch do trzech minut. W tym zamówieniu daje to 16 minut. Aktywne N0 nadal mówi „Tak”. `--shadow` pokazuje także odpowiedź próbną „Nie”. Żadna odpowiedź nie wysyła zamówienia ani nie uruchamia urządzenia.

Obserwację możesz przerwać w dowolnej chwili. W trakcie przerwy nadal zadasz zwykłe pytanie i poprawisz bieżący wynik. Wstrzymanie unieważnia oczekujący kwit, zachowuje lekcję i dotychczasowe kontrole. Wznowienie wymaga potwierdzenia.

```sh
aim evolve pause Sklep
aim evolve resume Sklep --confirm
```

Jeśli nie chcesz kontynuować próby, użyj `aim evolve revoke Sklep ID1 --confirm`. Aby przejść do następnego kroku, pozostaw lekcję w projekcie.

## 14.2 • Sprawdź prognozy, decyzje i wyjątki

```sh
aim diff --project Sklep
aim diff --project Sklep --limit 100 --json
aim evolve review Sklep ID1 --simulate --confirm
aim diff --project Sklep --html porownanie.html
```

Druga komenda celowo kończy się kodem 2, sygnalizując częściowy podgląd. `diff` nie dopisuje pomiarów i nie wydaje kwitu. Jak przy każdym otwarciu profilu, wygasłe zgody są usuwane. Przy `review` dajesz osobną zgodę na ocenę. `--simulate` uzupełnia pomiary i powtórki według znanej reguły fikcyjnego magazynu. W profilu prywatnym ta opcja jest zablokowana.

Wynik `review` zawiera **kwit v2**. Zachowaj go jako `KWIT1`. Zwykły podgląd `diff` pozostawia ten kwit bez zmian. Otwórz lokalnie nowy plik `porownanie.html`. Tabela działa bez sieci, skryptów i połączenia z projektem. Na początku zobaczysz zamówienia, dla których zmienia się decyzja.

| Wynik pierwszej rundy | Jak go czytać |
|---|---|
| 294 zmienione prognozy minut | Każde zamówienie z kruchą paczką ma inną szacowaną długość pracy. |
| 26 zmienionych decyzji | Tyle składów przechodzi przez próg 15 minut. |
| 29 odczytów | Dla każdej różnicy uzyskano pomiar. Wyniki bliskie progu wymagały powtórek. |
| 25 potwierdzonych zmian | Dla tylu składów kontrola przemawia za N1. |
| 1 zachowana odpowiedź | Gotowy zestaw `0 4 3` zajmuje 14 minut. Mniejszy `0 4 2` wymaga 20. |

Program proponuje sprawdzenie, czy większy zestaw był już przygotowany. Tę hipotezę można zobaczyć tylko przy odpowiednich pomiarach. Samo podobieństwo zamówień pomaga wybrać kolejne pytanie. Każda zmiana nadal wymaga własnego potwierdzenia. Więcej szczegółów znajdziesz w `aim diff --project Sklep --json`.

- `rows[].effects` rozkłada zmianę prognozy na poszczególne typy i ewentualny dodatek `full` za komplet. `masked` wskazuje, że aktywna decyzja różniła się od poprzedniej prognozy porównanej z terminem.
- `next` wskazuje następną powtórkę lub skład do pomiaru. W pierwszej rundzie zacznij od `0 4 2`. `hypothesis` podaje parę świadków albo informację o braku podstaw.
- `accepted` liczy pozycje z potwierdzeniem propozycji. Cała próba musi być także `eligible`. `blocks` zawiera powody blokady. Wyłącznie `review` może wydać `receipt`.
- Po aktywacji i przed kolejną lekcją `diff` pokazuje ostatnie porównanie jako archiwalne. Raport HTML nie zawiera identyfikatorów pomiarów ani kwitu. Zawiera jednak składy i czasy. Zachowaj go prywatnie.

## 15.0 • Zastosuj dokładnie sprawdzony zakres

```sh
aim evolve activate Sklep --confirm KWIT1 --replace
aim evolve predict Sklep 0 4 2
aim evolve predict Sklep 0 4 3
aim evolve predict Sklep 0 4 2 --deadline 14
```

Wstaw właściwy kwit. `--replace` wyraża osobną zgodę na zastąpienie już istniejącej odpowiedzi. Wyniki po kolei to „Nie”, „Tak”, „Tak”. Trzeci ilustruje granicę zgody. Przy innym terminie obowiązuje N0, nawet jeśli przewidywanie jest błędne. Jeżeli potrzebujesz innego progu, utwórz nowy projekt z własnym `--deadline`.

Włącz N2 na podstawie kolejnego pomiaru, tym razem dwóch paczek prezentowych w osiem minut. Użyj nowego identyfikatora oraz nowego kwitu.

```sh
aim evolve propose Sklep 0 0 2 8 --unit min --confirm
aim evolve review Sklep ID2 --simulate --confirm
aim evolve activate Sklep --confirm KWIT2 --replace
aim evolve status Sklep --json
```

Druga runda zaczyna od współczynników N1. Zmienia 23 z 24 proponowanych decyzji, a gotowy zestaw pozostaje wyjątkiem. Po dwóch rundach 48 z 342 odpowiedzi dla 15 minut różni się od N0. To kontrolowane doświadczenie na fikcyjnych danych. Do oceny jakości prognoz minut służy osobny, dotychczasowy [profil generation](pokolenia.md). Profil `evolve` aktualizuje tylko decyzję o terminie.

### Eksport i cofnięcie

Wstaw w miejsce `REWIZJA` bieżące `revision` ze stanu projektu. Wybierz wolną nazwę katalogu poza profilem.

```sh
aim evolve export Sklep Program --confirm REWIZJA
aim evolve verify Sklep Program
aim evolve revoke Sklep ID1 --confirm
aim evolve status Sklep
aim evolve predict Sklep 0 4 2
```

Katalog zawiera `deadline.aim`, `deadline.onnx` i `deadline.safetensors`. Przed aktywacją i eksportem program porównuje oba formaty z oczekiwaną decyzją dla 342 składów przy wszystkich 256 progach. To 87 552 poprawne wejścia na format. Dodatkowo sprawdza odmowy. `verify` odtwarza tę kontrolę i porównuje pliki bajt po bajcie z wynikiem zbudowanym dla obecnego projektu.

Model odbiera bajty `a b c deadline`. Zwraca pojedynczy bajt 1 albo 0. Niepoprawny skład daje długość zero. Wyeksportowany plik można uruchomić bez projektu. W źródle i wagach można rozpoznać, dla których składów zmieniono odpowiedzi. Eksport wymaga osobnego potwierdzenia właśnie ze względu na niezależność kopii.

Wycofanie `ID1` usuwa N1, zależną N2 i powiązane dane. Po ponownym otwarciu programu działa N0. Żeby zachować N1, wycofaj wyłącznie `ID2`. Kopia w katalogu `Program` działa dalej. Po wycofaniu zgody `verify` zgłosi różnicę z aktualnym modelem. Przejrzyj samodzielne kopie i raporty, także w kopiach zapasowych.

## Własne kontrole w minutach lub sekundach

Utwórz nowy projekt bez opcji symulacji. Poniższe wartości pokazują format. Do własnej analizy używaj rzeczywistych, niezależnych odczytów oraz identyfikatorów wolnych od danych osobowych.

```sh
aim evolve init Pracownia --ttl-days 7
aim evolve propose Pracownia 0 3 0 540 --unit s --confirm
aim diff --project Pracownia
aim evolve measure Pracownia ID 0 4 2 1200 --unit s --sample pomiar-A --confirm
aim evolve review Pracownia ID --measured-only --confirm
```

Tu `ID` pochodzi z nowego projektu. `--measured-only` świadomie ogranicza zakres do potwierdzonych różnic. Przy jednym pomiarze spoza strefy powtórki można zatwierdzić dokładnie jedną zmianę. Bez tej opcji brak kontroli lub brak wymaganej powtórki zatrzymuje całą aktywację. Także w ograniczonym trybie AIM porównuje pełne 342 składy. Niekompletne porównanie nigdy nie wydaje kwitu.

Możesz dopisać odczyty z pliku UTF-8. Użyj dokładnego nagłówka i przecinków, po jednym pomiarze w wierszu. Przykład dwóch niezależnych odczytów tego samego wyniku przy granicy powtórki wygląda tak.

```csv
id,a,b,c,value,unit
proba-B,0,4,3,14,min
proba-C,0,4,3,840,s
```

```sh
aim evolve review Pracownia ID --checks kontrole.csv --measured-only --confirm
aim diff --project Pracownia --html wynik.html
```

- Lekcja dla grafu aktualizacji wymaga całkowitego czasu w minutach. Możesz podać sekundy podzielne przez 60. Przy odległości do minuty od terminu włącznie dołącz `--repeat` z drugim pomiarem w tej samej jednostce. Opcjonalne `--extend` prosi o dodatek za zamówienie zawierające wszystkie trzy rodzaje paczek, zgodnie z regułą [kroku AIM](pokolenia.md).
- Kontrola przyjmuje pełne sekundy lub minuty, maksymalnie dobę. W profilu pozostaje liczba z oryginalną jednostką. Dla 15 minut od 840 do 960 sekund włącznie potrzeba dwóch niezależnych, zgodnych odczytów z różnymi identyfikatorami. Czas równy terminowi oznacza „Tak”.
- Zgodność oceniamy dla decyzji o terminie. Przy 15 minutach odczyty 1300 i 1301 sekund zgodnie wskazują przekroczenie czasu. Odczyty 900 i 901 sekund są sprzeczne i wykluczają zmianę dla tego składu. Ta sama granica obowiązuje przy powtórce lekcji. Pierwotna lekcja oraz wcześniejsze odczyty mogą ujawnić konflikt. Kontrola nowej rundy musi pochodzić ze świeżego pomiaru. Odpowiadasz za jego niezależność.
- `--checks` dopisuje kopię odczytów do profilu. Powtórne wczytanie tych samych identyfikatorów jest błędem. Kolejne `review` wykonaj bez pliku, jeżeli nie dodajesz nowych danych. Edycja zewnętrznego CSV nie zmienia zapisanej kopii. Aby usunąć pomyłkę, wycofaj zgodę na tę rundę i przygotuj ją ponownie.

## Odtwarzanie i ograniczenia

Raport v2 wiąże profil i rodzica, pomiar z jednostką, kandydata, zakres, termin i limit obliczeń, regułę, wyniki, zestaw kontroli oraz ważność zgody. Każda nowa ocena ma własny identyfikator. Przed aktywacją AIM odtwarza zatwierdzoną historię oraz pełne porównanie. Dodanie kontroli, kolejna ocena, wstrzymanie, cofnięcie lub wygaśnięcie zgody unieważniają poprzedni kwit. Plik HTML i dawny kwit `generation` nie służą do aktywacji.

Do sprawdzenia innego terminu użyj `aim diff --project Sklep --deadline 20`. Również `review` dla terminu innego niż termin projektu zwraca jedynie podgląd. Dotychczasowy kwit pozostaje ważny. W tym trybie nie da się dopisać pomiarów. Próba użycia kwitu dla innej wersji lub cofniętego kwitu ze starego pliku profilu zostanie odrzucona. Pole `revision` w wyniku `predict --json` pozwala porównać zapamiętaną odpowiedź z aktualnym `status --json`. W API `revoke` odświeża nieaktualny stan przed cofnięciem wskazanej zgody w tym samym projekcie. Po błędzie równoczesnego zapisu otwórz profil ponownie i sprawdź stan.

Profil przyjmuje do czterech aktywacji łącznie z cofniętymi i do 2048 zachowanych odczytów. Limit pliku profilu i pojedynczego CSV to 256 KiB. Zgoda trwa domyślnie 30 dni od zapisania propozycji. Możesz wybrać 1–365 dni. Wygaśnięcie skutkuje usunięciem zależności przy kolejnym otwarciu lub użyciu. Po cofnięciu zegara lub zmianie środowiska nadal można sprawdzić stan i wycofać zgodę.

Jeśli zegar komputera wskazywał przyszłość i wrócił do właściwej daty, profil może pozostawać zablokowany. Najpierw sprawdź datę. **Poniższe polecenie usuwa wszystkie pozostałe zgody, aktywne poprawki i oczekującą lekcję.** Przyjmuje obecny zegar i wraca do N0. Nie odnawia wygasłych zgód ani budżetu aktywacji.

```sh
aim evolve reset-clock Sklep --confirm
```

Chroń cały katalog. Profil `evolve.json` zawiera jawne dane i sumę kontrolną. `history.guard` umożliwia wykrycie przerwanego zapisu. Po awarii uruchom `aim evolve status Sklep`. Poprzedni niedokończony zapis zostanie odrzucony. Wycofanie zostawia w katalogu `retired` znacznik o losowym identyfikatorze, bez pomiarów. Zapobiega on przywróceniu wycofanej wersji ze starego pliku profilu. Nie usuwaj tych znaczników. Projekt jest przypisany do swojego katalogu. Zastąpienie całego katalogu starszą kopią, włącznie ze znacznikami, wykracza poza tę ochronę.

### Testy etapów

```sh
python -W error -m unittest tests.test_evolve.Consent141
python -W error -m unittest tests.test_evolve.Comparison142
python -W error -m unittest tests.test_evolve.Release150
```

Pierwszy zestaw sprawdza osobne zgody i izolację projektów. Drugi obejmuje źródło różnicy, powtórki, sprzeczności i HTML. Trzeci uruchamia oba formaty, wycofuje zależne zgody, przywraca starą sesję oraz przerywa osobny proces tuż przed podmianą profilu.
