# Dlaczego AIM wybrał ten wpis?

W [projekcie Dojazd](../demos/dojazd221) punkt potwierdza zamknięcie o 20:00. Osobny komunikat na 15 stycznia podaje 19:00. Sprawdź, który wpis wygrał i dlaczego.

```sh
aim sources ask demos/dojazd221/manifest.json --scope miasto --intent zamkniecie --subject "Rynek 8" --day 2027-01-15
aim sources ask demos/dojazd221/manifest.json --scope miasto --intent termin --subject paczka-a --condition "Rynek 8" --day 2027-01-15
```

- **Zamknięcie**. Wygrywa R3, czyli 19:00. R2 ma niższą rangę. Ranga w manifeście oznacza pierwszeństwo źródła, które ustala autor projektu.
- **Odbiór**. T2 wprost zastępuje T1. Wartość zmienia się z 19:30 na 18:30. Uprawnienie `can_replace` i skrót źródła chronią przed zastąpieniem innej wersji.

## Sprawdź wszystkie pola

```sh
aim bind demos/dojazd221/binding.json --set wyjscie=17:40 --set dojazd=35 --json
```

W raporcie otwórz `evidence.zamkniecie` i `evidence.termin`. Dla pojedynczego pytania dopisz `--json` do `aim sources ask`.

| W wiązaniu pod wybranym polem | W pojedynczym pytaniu | Co zawiera |
|---|---|---|
| `claims` | `evidence` | Wszystkie wpisy, które wygrały wybór, wraz z cytatami |
| `replaced` | `replaced` | Zastąpione wpisy oraz listę `by` z identyfikatorami ich bezpośrednich następców |
| `omitted` | `omitted` | Pozostałe pasujące wpisy i pierwszy powód przegranej |
| `slots` | `slots` | Identyfikatory porównywanych wpisów po zastąpieniach |

Pole użytkownika ma `origin` równe `user`. Nie wymaga cytatów. Każda lista jest uporządkowana według identyfikatorów wpisów.

## Jak odczytać powód

AIM bierze pod uwagę zakres, cel, przedmiot, dzień sprawy i warunek. Oba końce okresu obowiązywania wliczają się do niego. Od wersji 22.1 wpis, który danego dnia już nie obowiązuje, nie pojawia się też wśród zastąpionych.

Po usunięciu zastąpionych wpisów decydują kolejno wyższa ranga (`LOWER_RANK`), późniejszy początek obowiązywania (`EARLIER_START`) i dopasowanie konkretnego warunku przed ogólnym `*` (`GENERAL_RULE`). Bez wskazanego warunku ostatnie kryterium odpada. Wiązanie z `when` wymaga bezpośredniego potwierdzenia warunku. Sama reguła ogólna może wygrać wybór, ale wtedy pole otrzyma `ASK NO_CLAIM`.

`conflicting` jest prawdziwe, gdy pominięta wartość różni się od co najmniej jednego zwycięzcy. Dotyczy też anulowania `!cancel`. Terminal pokazuje takie pominięcia oraz każde jawne zastąpienie. JSON pokazuje także pominięcia z taką samą wartością.

Przy więcej niż czterech wpisach do porównania AIM zwraca `TOO_MANY_CLAIMS` i wymienia identyfikatory. Zachowuje listę zastąpień. Nie przyznaje zwycięstwa ani nie tworzy powodów przegranej. Przy nieważnym źródle najpierw [odśwież dane](aktualizacja-221.md).
