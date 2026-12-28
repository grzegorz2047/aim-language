# Zapisz projekt jako formularz offline

[Otwórz gotowy przykład](https://grzegorz2047.pl/aim-language/dojazd221.html). Wpisz `17:40` i `35`, naciśnij **Oblicz** i rozwiń cytat przy terminie. Możesz utworzyć taki formularz z własnego [wiązania rekordu](paczka-22.md). Osoba otwierająca plik potrzebuje przeglądarki obsługującej WebAssembly.

Własne podpisy dodasz do pól w `binding.json`. Na przykład `"wyjscie": {"label": "Godzina wyjścia", "user": true, "type": "minute"}`. Opcjonalne `label` zmienia tekst na stronie. W terminalu i testach nadal używaj nazwy `wyjscie`.

## 1. Sprawdź, co udostępnisz

Z katalogu repozytorium po [instalacji](cli.md) wykonaj poniższe polecenie.

```sh
aim pack demos/dojazd221/binding.json --include przesylka --include punkt --include zmiany --title "Czy zdążę?" --preview
```

Każde źródło z zakresu projektu wymień raz. Podgląd sprawdza daty, skróty i powiązania. Podaje też kod potwierdzenia. Dopisz `--json`, żeby sprawdzić wartości, cytaty i komunikaty w polu `published` oraz odczytać kod z `confirm`. Przy braku słownika `results` strona wyświetli bajty odpowiedzi.

**Każdy z kopią HTML może odczytać zawartość pliku.** Znajdą się tam tytuł, zakres, przedmiot, daty, identyfikatory i skróty, pola formularza ze słownikami użytkownika, opisy wyników, wybrane fakty z dowodami, pominięcia, zastąpienia i program Wasm. Sprawdź cytaty oraz nazwy przed publikacją. Program nie dołącza całych tabel, sąsiednich dokumentów ani wcześniejszych odpowiedzi użytkowników.

## 2. Zapisz sprawdzoną wersję

Wstaw kod z podglądu w miejsce `KOD`. Wybierz wolną nazwę pliku.

```sh
aim pack demos/dojazd221/binding.json --include przesylka --include punkt --include zmiany --title "Czy zdążę?" --confirm KOD -o dojazd.html
```

Jeśli zmienisz tytuł, program, wiązanie, manifest lub źródło, wykonaj podgląd ponownie. Kod obejmuje również treść formularza i dzień jego przygotowania. Polecenie nie nadpisze istniejącego pliku. Przy `STALE_SOURCE` najpierw [zaktualizuj źródło](aktualizacja-221.md).

## 3. Sprawdź działanie bez sieci

Otwórz `dojazd.html` z dysku. Wpisz `17:40` i `35`. Otrzymasz `[1,1]` oraz wiadomość o udanym odbiorze. Przy `17:55` i `35` wynik zmieni się na `[4,1]`. Wprowadź `035`. Poprzedni wynik zniknie, a formularz po próbie obliczenia wskaże `INVALID_INTEGER`.

Strona używa **ustalonego dnia sprawy i ustalonego zestawu faktów**. Przy każdym obliczeniu sprawdza datę w strefie z wiązania według zegara urządzenia. Po wygaśnięciu źródeł potrzebna jest nowa kopia. Formularz nie pobiera późniejszych poprawek ani nie synchronizuje zegara. Gdy dzień sprawy już minął, traktuj obliczenie jako symulację historyczną.

W dniu zmiany czasu wiązanie zwraca `CLOCK_CHANGE`. Własny projekt musi zawierać samodzielny program `record` z `frame`, bez zewnętrznych modeli. Jeśli kompilator nie obsługuje któregoś działania w Wasm, zgłosi to przed zapisem. [Sprawdź przykłady testów własnego projektu](testy-wiazan-221.md).
