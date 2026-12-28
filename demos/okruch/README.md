# Okruch · Co dziś ugotować?

Otwórz **[Okruch.html](Okruch.html)**. Na GitHubie pobierz plik przyciskiem pobierania i uruchom go w przeglądarce z obsługą JavaScript i WebAssembly. Cała aplikacja mieści się w tym pliku. Możesz go przenieść na drugi komputer i otworzyć bez internetu, konta ani serwera.

Wybierasz zapasy, liczbę osób i czas. Dostajesz przepis albo **dwa różne posiłki ze wspólną listą zakupów**. Okruch nie policzy tej samej kromki dwa razy.

## Pierwszy plan w minutę

1. Zostaw przykładowe zapasy dla dwóch osób. Okruch zaproponuje grzanki z pomidorem i jabłko z chrupką posypką. Każda osoba dostanie porcję każdego dania.
2. Otwórz kafelek dania i zaznaczaj zrobione kroki. Przycisk **Wróć do planu** zamyka przepis. Na telefonie **Pokaż propozycję** przewija stronę z zapasów do wyników.
3. W polu **Zawsze w planie** wskaż grzanki. Strzałkami przejrzysz warianty drugiego posiłku. Wróć do **Dowolne danie** i zwiększ liczbę osób do trzech.
4. Zaznacz **Bez zakupów**. Jeśli nic nie pasuje, Okruch to powie. Wybierz **Pokaż też z zakupami**, aby zobaczyć brakujące ilości. Pole **Sprawdź zużycie i pozostałe ilości** szczegółowo rozlicza składniki planu.
5. **Pobierz plan TXT** zapisuje pełne zapotrzebowanie na zakupy, oba przepisy i bilans wybranych produktów. Możesz otworzyć go w Notatniku lub przesłać samodzielnie drugiej osobie. Lista w pliku zawsze obejmuje też odhaczone zakupy.

## Własne produkty i ustawienia

- Kliknij **Wyczyść**, a następnie **Dodaj produkty**. Możesz wybrać kilka naraz. Wpisz np. `swiezy szpinak` bez polskich znaków. Po dodaniu popraw proponowane ilości zgodnie z rzeczywistymi zapasami.
- Wpisuj od 0 do 9999 całych jednostek. Zwróć uwagę, czy chodzi o sztuki, kromki, ząbki, mililitry czy gramy. Dla strączków z puszki podaj masę po odsączeniu. Brak produktu na liście zapasów oznacza ilość zero.
- Oznacz **★** przy produktach, na których zużyciu zależy Ci najbardziej. Gwiazdka wpływa na kolejność propozycji. W trybie **Bez zakupów** cały plan musi się zmieścić w zapasach.
- Ustaw od jednej do ośmiu osób. Czas dotyczy każdego dania osobno. Przy większych porcjach przygotowanie może potrwać dłużej. Jeśli masz kilka odpowiednich planów, pole **Zawsze w planie** ogranicza je do konkretnego przepisu. Po zmianie warunków sprawdź, czy przepis nadal pasuje.
- **Zapisz zapasy** pobiera plik JSON. **Wczytaj** odtwarza produkty, gwiazdki, liczbę osób i posiłków, limit czasu oraz ustawienie **Bez zakupów**. Wybór konkretnego przepisu, pozycja na liście i odhaczone kroki są tymczasowe. Zmiana warunków ponownie dobiera plan. Zaznaczenie zakupu lub kroku nie zmienia zapasów.
- Plik zapasów ma limit 16 KiB. Błędne dane nie zastępują bieżącej zawartości. Okruch niczego sam nie zapisuje. Odświeżenie albo zamknięcie karty usuwa zmiany, więc przed wyjściem pobierz potrzebne pliki.

## Jak Okruch wybiera

Katalog zawiera 22 autorskie przepisy i 18 produktów. Przy dwóch posiłkach Okruch porównuje 231 niepowtarzających się par. Każdy proponowany plan korzysta z przynajmniej jednego produktu z domu. Najpierw obowiązują limit czasu i włączone filtry. Dalej o kolejności decydują kolejno

1. mniej **rodzajów** produktów do dokupienia,
2. więcej produktów z gwiazdką wykorzystanych do końca,
3. więcej produktów z gwiazdką wykorzystanych choć częściowo,
4. więcej różnych produktów wziętych z domu,
5. krótszy łączny czas.

Ostateczny remis rozstrzyga kolejność w [katalogu](kuchnia.json). Jeżeli przepis zużywa 4 kromki, a drugi także 4, przy zapasie 5 kromek w zakupach pojawią się **3 kromki**. Na liście widać dokładne braki, bez zaokrąglania do opakowań. Zawartość bilansu dotyczy składników planu.

**Granice zastosowania.** Woda, olej, sól i pieprz są traktowane jako dostępne. Wymiary produktów liczonych w sztukach mogą się różnić. Przepisy to kulinarne pomysły, także na przekąski. Aplikacja nie ocenia świeżości, wartości odżywczych ani alergenów i nie sprawdza wyposażenia kuchni. Korzystaj z odpowiednich dla siebie produktów i sprawdzaj ich etykiety. Okruch nie porównuje cen ani nie szacuje oszczędności.

## Dlaczego taki problem

W publikacji z 8 grudnia 2026 r. [Diety NFZ](https://diety.nfz.gov.pl/porady/zdrowe-nawyki/zdrowe-swietowanie-bez-marnowania-jedzenia) proponują, by przed zakupami sprawdzić zawartość kuchni i zaplanować ilości dla konkretnej liczby osób. [Narodowe Centrum Edukacji Żywieniowej](https://ncez.pzh.gov.pl/abc-zywienia/dieta-zero-waste/) opisuje planowanie na podstawie posiadanych produktów i wykorzystanie wcześniejszych zakupów w pierwszej kolejności. Stąd pomysł wspólnego bilansu i gwiazdek. Instytucje te nie oceniały programu ani przepisów. Nie prowadziliśmy pomiaru ograniczenia marnowania jedzenia w gospodarstwach domowych.

## Program AIM i sprawdzenie

[menu.aim](menu.aim) przyjmuje jedną 44-bajtową ramkę dla dania albo pary. Dla maksymalnie ośmiu produktów dostaje stany jako liczby 16-bitowe od najmłodszego bajtu, ilości na osobę w obu przepisach i gwiazdki. Ostatnie cztery bajty to liczba dodatkowych porcji od 0 do 7, dwa czasy i limit. Program zwraca 72 bajty. Osiem pierwszych zawiera informację o przekroczeniu czasu, cztery liczniki i trzybajtowy klucz kolejności. Następnie dla każdego produktu zwraca cztery liczby 16-bitowe z ilościami na pierwsze i drugie danie, brakującym zakupem oraz pozostałym zapasem.

Kompilator tworzy [otwarte wagi SafeTensors](menu.safetensors), [ONNX](menu.onnx) oraz [moduł WebAssembly](menu.wasm) na podstawie planu SafeTensors. To deterministyczne reguły bez uczenia na danych użytkownika. W przeglądarce JavaScript zestawia składniki według identyfikatorów, przekazuje dane do Wasm, filtruje i porządkuje zwrócone wyniki oraz wyświetla przepisy. Moduł AIM liczy ilości, braki, priorytet i klucz kolejności. Gdy moduł nie działa, strona sygnalizuje problem zamiast podawać plan.

W środowisku AIM uruchom poniższe polecenia z katalogu projektu. Node.js służy do wykonania testu Wasm. Testy interfejsu używają Playwright z `site/node_modules` oraz odpowiednich przeglądarek.

```console
python -B demos/okruch/build.py
python -B -m unittest discover -s demos/okruch -v
node demos/okruch/check.mjs
node demos/okruch/check.mjs --firefox
```

Komenda bez flagi odtwarza wszystkie trzy artefakty i samodzielny HTML. Szablon `page.html` jest przeznaczony do kompilacji. Przy budowie strony można zapisać tylko wybrany plik.

```console
python -B demos/okruch/build.py --output dist/site/okruch.html
node demos/okruch/check.mjs dist/site/okruch.html
```

Testy liczą niezależnie 3576 rekordów. Obejmują wszystkie dania i pary przy jednej i ośmiu porcjach, 70 przypadków granicznych i 3000 powtarzalnych losowań. Sprawdzają ilości oraz zgodność porządku propozycji z kryteriami. Osobno porównują bajty między trzema wykonawcami. Test przeglądarkowy otwiera plik bez sieci, sprawdza import i eksport, odrzucanie błędnych danych, klawiaturę, emulowany dotyk, szerokości 320–1150 px oraz blokadę zmienionego skryptu przez CSP. Jest to test na komputerze, bez pomiarów na fizycznym telefonie.
