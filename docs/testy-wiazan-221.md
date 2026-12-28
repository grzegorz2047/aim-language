# AIM 22.1 · Czy zdążę po pracy? Sprawdź dojazd i dowody

Wychodzisz o 17:40. Dojazd zajmuje 35 minut, więc na Rynku 8 będziesz o 18:15. W pierwszej wiadomości termin odbioru to 19:30. Nowsze powiadomienie skraca go do 18:30. Sprawdź, czy program zauważy zmianę, gdy wyjdziesz kwadrans później.

Ćwiczenie korzysta z [fikcyjnego projektu Dojazd](../demos/dojazd221). Wszystkie godziny dotyczą 15 stycznia 2027 r. w strefie Europe/Warsaw. Po zainstalowaniu AIM wykonaj polecenia w katalogu repozytorium.

## Sprawdź projekt, potem decyzję

```sh
aim bind demos/dojazd221/binding.json --check
aim bind demos/dojazd221/binding.json --set wyjscie=17:40 --set dojazd=35
aim bind demos/dojazd221/binding.json --set wyjscie=17:55 --set dojazd=35 --json
```

Pierwsze wywołanie sprawdza wiązanie, program, manifest, wszystkie źródła i odwołania `replaces`, również poza aktualnym zakresem. Nie podawaj wtedy `--set`. W trybie `--json` status `READY_TO_READ` potwierdza gotowość źródeł do odczytu. Raport nie zawiera decyzji ani wyniku programu. Pusty plik CSV z poprawnym nagłówkiem może być gotowy do odczytu, choć zabraknie w nim odpowiedzi.

Drugie wywołanie daje wynik `[1, 1]`. Zdążysz. Trzecie daje `[4, 1]`, ponieważ przyjazd dokładnie o 18:30 oznacza spóźnienie. Drugi bajt wskazuje punkt odbioru. Obie decyzje mają status `HIT`, bo w obu przypadkach AIM uzyskał wiarygodne dane do obliczeń.

## Godzina i czas trwania

W [programie AIM](../demos/dojazd221/dojazd.aim) oba pola mają jednostkę `min` w skali 1. Sposób podania wartości określa [wiązanie](../demos/dojazd221/binding.json).

| Pole | Typ wiązania | Wartość od użytkownika | Minuty w rekordzie |
|---|---|---|---|
| wyjscie | `minute` | `17:40` | 1060 od północy |
| dojazd | `integer` | `35` | 35 minut drogi |

Wewnątrz `frame` w pliku `dojazd.aim` obliczenie przyjazdu zajmuje jeden wiersz.

```text
let przyjazd = raw(p.wyjscie) + raw(p.dojazd)
```

Gdy jesteś już na miejscu, wpisz `--set dojazd=0`. Dla dojazdu użyj cyfr od 0 do 9, bez znaku, spacji i zer wiodących. Wartości `00:35`, `035` i `35 min` wymagają poprawy. Limit 600 minut pochodzi z tego rekordu. Przyjazd od północy następnego dnia daje kod 5 i wymaga sprawdzenia nowego dnia. Program nie przenosi dzisiejszych godzin na jutro.

W AIM 22.1 typ `integer` z jednostką `min` przyjmuje wyłącznie pole `user: true`. Dla liczby dni pozostaje jednostka `days`. Nie zmieniaj jednostki w manifeście na `min`. Czas trwania podajesz samodzielnie.

## Sprawdź, dlaczego program wybrał te godziny

- **Zamknięcie**. Wpis R3 podaje 19:00. Wpis R2 z godziną 20:00 pochodzi ze źródła o niższej randze. Znajdziesz go w `evidence.zamkniecie.omitted`.
- **Termin odbioru**. Wpis T2 z godziną 18:30 jawnie zastępuje T1. W `evidence.termin.replaced` zobaczysz T1 i listę `by` zawierającą T2. Powiązanie dotyczy tej samej przesyłki i tego samego punktu.

Program decyzji porównuje minuty. Odczyt plików, kontrola wersji i przygotowanie pól należą do środowiska AIM. Historia pochodzenia pozwala odróżnić dwa poprawne wyniki obliczone na podstawie różnych dokumentów.

## Zapisz pierwszy test

Utwórz plik `moja-proba.json` w katalogu repozytorium i wklej poniższą zawartość.

```json
{
  "tests": [
    {
      "name": "Dojazd po pracy",
      "today": "2027-01-15",
      "inputs": {"wyjscie": "17:40", "dojazd": "35"},
      "expect": {
        "decision": "HIT",
        "reason": "EXECUTED",
        "field": null,
        "output": [1, 1],
        "claims": {
          "punkt": ["P1"],
          "otwarcie": ["R1"],
          "zamkniecie": ["R3"],
          "termin": ["T2"]
        },
        "omitted": {"zamkniecie": ["R2"]},
        "replaced": {"termin": ["T1"]}
      }
    }
  ]
}
```

```sh
aim test demos/dojazd221/binding.json moja-proba.json
aim test demos/dojazd221/binding.json demos/dojazd221/przypadki.json
aim test demos/dojazd221/binding.json demos/dojazd221/przypadki.json -k termin --json
```

Oczekuj odpowiednio 1, 12 i 2 zaliczonych przypadków. Teraz w swojej kopii zmień godzinę wyjścia na `17:55`, pozostawiając wynik `[1, 1]`. Pierwszy test powinien wskazać różnicę. Potwierdź termin T2 w źródle i zmień oczekiwanie na `[4, 1]`. Uruchom test ponownie.

## Jak czytać oczekiwanie

Każdy przypadek wymaga osobnej nazwy, daty `today`, obiektu `inputs` i pełnego `expect`. Data `today` służy do sprawdzania aktualności dokumentów w symulacji. Dzień odbioru pochodzi z wiązania. Wartości wejściowe zapisuj jako tekst. Możesz pominąć pole, żeby sprawdzić reakcję na brak danych.

| Klucz w expect | Co sprawdza |
|---|---|
| decision | HIT, ASK, CLARIFY lub CONFLICT |
| reason | Dokładny kod przyczyny, np. EXECUTED lub INVALID_INTEGER |
| field | Nazwa pola wymagającego poprawy lub null |
| output | Dokładna lista bajtów albo null przy wstrzymanym obliczeniu |
| claims | Wszystkie odczytane pola źródłowe i identyfikatory zwycięskich wpisów |
| omitted, replaced | Opcjonalne porównanie wyłącznie wymienionych pól |

Listy identyfikatorów uporządkuj rosnąco i usuń powtórzenia. Pola użytkownika nie mają dowodów źródłowych. Przy przeterminowanym źródle odczyt może zatrzymać się już na pierwszym polu. Wtedy `"claims": {"punkt": []}` znaczy, że AIM próbował odczytać punkt, ale nie otrzymał potwierdzenia. Dalszych pól jeszcze nie odczytano. Wymaganie `"omitted": {"termin": []}` byłoby w takim teście błędem oczekiwania.

Filtr `-k` wybiera fragment nazwy bez rozróżniania wielkości liter. AIM sprawdza poprawność całego pliku przed wyborem i uruchomieniem testów. Użyj UTF-8 i jednej listy `tests` z 1–1000 przypadków w pliku do 1 MiB.

| Kod procesu | Co dalej |
|---|---|
| 0 | Wszystkie wybrane testy przeszły |
| 1 | Porównaj `expected` i `actual` w raporcie |
| 2 | Sprawdź pliki, pola, daty i filtr. Pusty wybór również daje kod 2 |

Zobacz [gotowy zestaw](../demos/dojazd221/przypadki.json), w tym brak czasu dojazdu, pomylone formaty i nieaktualne dokumenty. Szczegóły wiązania znajdziesz w [przykładzie Paczki](paczka-22.md).
