# AIM 20.0 • asystent, który uczy się z poprawek

[Uruchom Asystenta kursu w przeglądarce](https://grzegorz2047.pl/aim-language/kurs20.html). Wybierz grupę B i zapytaj „Gdzie jest pracownia?”. W planie była sala 12. Komunikat na 11 stycznia zmienia ją na salę 7 tylko dla grupy B. Przełącz grupę albo przywróć plan bazowy. [Ćwiczenie w przeglądarce](../demos/kurs20/README.md) działa lokalnie i zachowuje lekcje do przeładowania strony. Do trenowania i eksportowania własnych wag użyj CLI.

## Pierwsza rozmowa

Po [instalacji](cli.md) wybierz nową nazwę katalogu i uruchom polecenia. Jeśli używasz archiwum, zamiast `aim` wpisuj `python aim-20.0.pyz`. Wszystkie dane kursu są przykładowe.

```sh
aim assistant init MojKurs
aim assistant chat MojKurs
```

W menu możesz wpisać nazwę, etykietę lub numer z `#`. Przy wyborze celu AIM pokazuje etykietę oraz identyfikator, jeśli się różnią. Gdy wpis pasuje do dwóch celów, podaj numer z `#`. Przy wyborze grupy nazwa ma pierwszeństwo. Jeśli grupy nazywają się `2` oraz `3`, wpisz `2` dla grupy 2 lub `#2` dla drugiej pozycji. Pusty wiersz pomija wybór. Po błędnym kodzie zgody lub zbyt długim pytaniu możesz kontynuować rozmowę. W potoku używaj UTF-8. Gdy nie można odczytać projektu lub zdekodować wejścia, rozmowa kończy się kodem 2.

1. Wpisz **Gdzie mamy warsztaty?**. Wybierz grupę **B** i cel **Sala**. Przy nowym sformułowaniu program proponuje wybór, zanim pokaże fakt. Odpowiedź zależy od aktualnej wersji źródeł.
2. Aby zapisać dokładne pytanie, wybierz `t` i sprawdź podgląd. Porównaj cel, zakres, datę, odpowiedź i źródło. Przepisz kod z pola `confirm`. Sam wybór sali nie daje zgody na naukę.
3. Zadaj to samo pytanie ponownie. W grupie B program rozpozna je bez wybierania celu. Wpisz `/zakres`, powtórz pytanie i wybierz **A**. W tej grupie trzeba ponownie podać cel.
4. Zakończ przez `/koniec`. Ponownie otwórz projekt. Wagi i zatwierdzone pytania zostały zapisane w `MojKurs/memory.aimzip`. CLI nie zapisuje pełnej rozmowy.

Polecenie jednorazowe zwraca jedną z [czterech decyzji AIM 19](aim-19.md). W odpowiedzi JSON znajdziesz `student_sha256` (identyfikator specyfikacji ucznia), a po ustaleniu celu także `policy_sha256`, `manifest_sha256` i cytaty z `evidence`.

```sh
aim assistant ask MojKurs "Gdzie jest pracownia?" --scope B --json
aim assistant ask MojKurs "Gdzie jest pracownia?" --scope B --day 2027-01-12
aim assistant ask MojKurs "Ile kosztuje kurs?" --scope A
```

## 19.1 i 19.2 • sprawdź, czy uczeń uogólnia

```sh
aim assistant ask MojKurs "Gdzie znajdę salę?" --scope B --shadow --json
```

Przy nierozpoznanym pytaniu uczeń może zwrócić `suggestion` z propozycją celu lub `null`. Ten tryb jest eksperymentalny. Uczeń porównuje słowa po normalizacji Unicode, pominięciu wielkości liter i scaleniu odstępów. Interpunkcja ma znaczenie. Gdy brakuje zatwierdzonego sformułowania, program zatrzymuje się przed udzieleniem odpowiedzi. Wyniki porównania sześciu metod, nauka kontrastowa i [łączenie miejsca zajęć z przystankiem](semantyka-20.md) są w przewodniku AIM Lab.

**Dlaczego pozostaje dopytanie?** Na zamkniętej próbie odbioru odpadów uczeń po 20 lekcjach rozpoznał 12 z 33 właściwych pytań. Jeden cel pomylił, na 20 pytaniach odmówił, a na 15 pułapkach dwukrotnie wskazał cel. Reguły dziedzinowe uzyskały 19 z 33 trafień, bez pomylenia celów, również z dwiema odpowiedziami na pułapki. Osobna próba kursu dała uczniowi 4 z 12 trafień. Wyniki dotyczą syntetycznych pytań. Próg 50% pokrycia i przewagi nad prostą metodą nie został spełniony. [Drugi wariant eksperymentu](../demos/role20/README.md) sprawdza, czy pomaga osobne rozpoznanie czynności.

## 19.3 • sprawdź lekcję przed przyjęciem

Przykład poniżej używa grupy A i nowych sformułowań. W razie potrzeby wybierz nowe zdania. Powtórz polecenie z kodem, który wyświetlił Twój podgląd. Nie używaj dosłownie napisu `KOD`.

```sh
aim assistant learn MojKurs "Gdzie się spotykamy?" "Która sala?" --scope A --intent sala
aim assistant learn MojKurs "Gdzie się spotykamy?" "Która sala?" --scope A --intent sala --confirm KOD
aim assistant history MojKurs
```

- Możesz podać od 1 do 5 nowych sformułowań jednego celu dla tej samej grupy, daty i warunku. `--omit 2` usuwa drugą propozycję przed przeliczeniem. Powtórz ten sam wybór przy zatwierdzeniu. Po dwóch kolejnych zapisach z ponad 20% pominiętych propozycji dostępne są pojedyncze lekcje. Przyjęcie pojedynczej bez pominięć przywraca możliwość zapisu grupowego.
- Sprawdź wartości `before`, `after`, `answer` i `guards`. Program porównuje zatwierdzone pytania i zdefiniowane pułapki. Pytania kontrolne są także przykładami odmowy w treningu. Ta kontrola wykrywa regresje na znanych zdaniach. Jakość rozpoznawania nowych pytań oceniaj osobno. Podczas zapisu generuje wagi i weryfikuje import obu formatów. Niezgodność, wycofane źródło albo zmiana wersji między podglądem i zatwierdzeniem zatrzymuje zapis.
- Błędne przypisanie znanego zdania poprawiaj osobno, z flagą `--replace`. Wtedy zobaczysz również poprzednią odpowiedź lub prośbę o doprecyzowanie poprzedniego celu. Nowy cel musi dać potwierdzony wynik. Program odrzuca zdefiniowane kontrprzykłady oraz wybrane zwroty z negacją, liczbami, grupą i czasem. Ta kontrola nie rozumie całej polszczyzny. Dbaj o zgodność celu z pytaniem. Grupę, datę i warunki podawaj osobno w `--scope`, `--day` i `--condition`.
- Zatwierdzenie wiąże sformułowanie z celem w danym zakresie. Nie utrwala sali, ceny ani daty. Te wartości AIM przy każdym zapytaniu pobiera z aktualnego zestawu dokumentów.

### Cofnięcie i usunięcie

```sh
aim assistant undo MojKurs
aim assistant forget MojKurs "Która sala?" --scope A
```

Każde polecenie najpierw wyświetla podgląd. Wybierz jedną operację i powtórz ją z `--confirm KOD`. `undo` usuwa ostatnią grupę lekcji również wtedy, gdy nie można odczytać dokumentów. W takim przypadku `current_source` wskazuje błąd lub brak odpowiedzi. `forget` usuwa wskazane pytanie także z historii zmian oraz kolejki w wybranym zakresie i odbudowuje wagi. Jeśli pytanie było w początkowym słowniku, pole `restored_default` pokaże przywrócony cel. Żadna operacja nie cofa aktualizacji dokumentów. Oddzielne kopie i wcześniejsze eksporty pozostają u ich właściciela.

### Uczenie z powtarzających się trudności

```sh
aim assistant note MojKurs "Gdzie będzie wykład?" --scope B
aim assistant note MojKurs "Gdzie będzie wykład?" --scope B --confirm KOD
aim assistant suggest MojKurs --scope B
```

Dodawaj wyłącznie pytania, które chcesz trwale zapisać. `suggest` szereguje je według częstości i pokazuje eksperymentalną sugestię ucznia. Sprawdź ją poleceniem `learn`. Przyswojone pytania znikają z kolejki. Po zmianie ucznia ponownie uruchom `suggest`, aby zobaczyć aktualne propozycje dla pozostałych pytań.

## 19.4 • aktualizuj wiedzę

[Odśwież źródło lokalne albo REST](odswiezanie-20.md). Jest to niezależna operacja z osobnym podglądem. Zmiana sali nie wymaga treningu.

## 20.0 • nauczyciel, eksport i przenoszenie

Opcjonalnie skonfiguruj [Qwen3.5-2B w LM Studio](nauka-18.md). Wybierz `cpu` albo `gpu`. Polecenie przekazuje lokalnemu procesowi jedno zaakceptowane pytanie i prosi o dwie parafrazy. Sprawdź, czy zachowują sens. Błędną propozycję pomiń. Nauczyciel nie zatwierdza swoich wypowiedzi. Pytanie może być widoczne w argumentach procesu. Nie przekazuj sekretów.

```sh
aim assistant mentor MojKurs "Gdzie jest pracownia?" --scope B --device cpu
aim assistant export MojKurs ModelGrupyB --scope B
```

Nowy lub pusty katalog eksportu zawiera `intencje.safetensors`, `intencje.onnx` i `manifest.json`. Przechowuj je razem. Model służy do wyboru celu. Przy przenoszeniu całego asystenta skopiuj katalog projektu razem z dokumentami i prywatnym archiwum. Archiwum zawiera tekst zgód i kolejkę. Eksport wag zawiera cechy i skróty przykładów, więc również nie traktuj go jako anonimowego. System zwalnia blokadę po zakończeniu procesu. Puste pliki blokad w katalogu projektu mogą pozostać. Nie usuwaj ich ręcznie. Po awarii ponów podgląd i zapis. Przy zapisie AIM sprząta własne przerwane pliki tymczasowe, które mogły zawierać kopię pamięci.

### Własny projekt

Skopiuj `assistant.json`, `sources.json` i wskazane dokumenty do nowego folderu, bez `memory.aimzip`. Przygotuj [źródła w formacie 19](zrodla-19.md) i dopasuj ustawienia. W `scopes` podaj od 1 do 16 zakresów. W `routes` nazwij maksymalnie 32 cele. Każdy ma etykietę `label`, typ faktu `intent` i przedmiot `subject`. Dodaj początkowe pytania w `lessons`. Wartość `intent: null` oznacza odmowę. W `guards` wpisz przynajmniej trzy pułapki. Sprawdź aktualność `day` i dokumentów. Uruchom `aim assistant start MojProjekt`. Wynik `start` zawiera `warnings` dla dokumentów wymagających sprawdzenia. `STALE_SOURCE` oznacza, że dziś jest przed datą sprawdzenia lub po upływie ważności. Sprawdź dokument przed odświeżeniem. Możesz zmienić samą etykietę `label`. W projektach z testowych wersji 20.0 wykonaj najpierw jeden zatwierdzony zapis z dotychczasowymi etykietami, aby uaktualnić format pamięci. Gdy zmieniasz przypisanie celu do faktu, zakresy, wzorce lub pytania kontrolne, uruchom `start` w osobnej kopii projektu bez `memory.aimzip`. Zachowaj oryginał. Nowy projekt nie odziedziczy zapisanych lekcji. Historia może zawierać do 256 grup lekcji. Zmianę źródeł przeprowadzaj osobno. Każdy zakres może mieć do 128 wzorców łącznie z pułapkami.
