# Asystent w AIM • Od wyniku do obu cytatów

Na kursie ceramiki grupa B wyjątkowo zmienia salę 12 stycznia. Chcesz wysiąść na właściwym przystanku. Otwórz [program Dojazd](../demos/dojazd21/dojazd.aim) i uruchom go w katalogu repozytorium z zainstalowanym AIM.

```sh
aim check demos/dojazd21/dojazd.aim
aim assistant ask demos/dojazd21/dojazd.aim "na którym przystanku wysiąść" --scope B --day 2027-01-12
```

Wynik to **Stawowa**. Pierwszy cytat, `B7` z [korekty](../demos/dojazd21/zmiana.csv), wskazuje salę 7. Drugi cytat, `SB7` z [dojazdów](../demos/dojazd21/dojazd.csv), łączy tę salę ze Stawową. Zmień `B` na `A` albo przesuń datę o jeden dzień i porównaj oba dowody.

| Grupa | Dzień | Sala i wpis | Przystanek i wpis |
|---|---|---|---|
| A | 2027-01-12 | 12 · `A12` | Ratusz · `SA12` |
| B | 2027-01-12 | 7 · `B7` | Stawowa · `SB7` |
| B | 2027-01-13 | 12 · `B12` | Ratusz · `SB12` |

Dane są fikcyjne. `--day` wybiera dzień zajęć. AIM osobno sprawdza aktualność źródeł według dzisiejszej daty. Użyj `--json`, żeby zobaczyć pełne cytaty, daty kontroli i wpisy zastąpione przez korektę.

## 20.1 • Zapisz zależność w programie

```aim-assistant
assistant Dojazd {
    scope grupa: [A, B]
    field numer_sali: [7, 12]

    goal sala: numer_sali "W której sali jest kurs?" = fact("sala", "ceramika")
    goal przystanek: text "Na którym przystanku wysiąść?" = fact("przystanek", sala)
}
```

1. `scope` wybiera zakres dokumentów. Każdy asystent ma jedno takie pole. W obu krokach obowiązują ta sama grupa i ten sam dzień.
2. `field` określa zamknięty słownik. `7` i `12` są kluczami tekstowymi, więc `07` to obcy klucz. Pole `numer_sali` jest tu tylko typem wyniku. Użytkownik podaje grupę, a salę ustala program.
3. `goal` nadaje nazwę, typ i czytelną etykietę wynikowi. Pierwsze `fact` szuka wpisu o celu `sala` i stałym przedmiocie `ceramika`. Drugie `fact` używa wartości pierwszego celu jako przedmiotu. Wpisanie `"sala"` w cudzysłowie wyszukałoby dosłowny klucz `sala`.
4. `aim check` wskazuje wiersz z błędem oraz przy wadliwej wartości także identyfikator wpisu. Zmień `[7, 12]` na `[8, 12]` w roboczej kopii. Sprawdź, który wpis trzeba wyjaśnić. Przywróć `7` przed dalszymi ćwiczeniami.

Dostępne typy proste to `text`, `date`, `PLN`, `days` i `bool`. Ich zapis w tabelach opisuje [format źródeł](zrodla-19.md). Typ słownikowy używa w danych jednostki `text`. Tylko wcześniejszy cel o typie słownikowym może dostarczyć klucza następnego odczytu. Trzeci krok, cykl, nieznane pole i powtórzona nazwa przerywają sprawdzanie. Deklaracje używają kluczy ASCII, a etykiety i wartości tekstowe mogą zawierać polskie znaki.

### Gdy odpowiedź zależy od warunku

W [przykładzie biblioteki](../demos/zwroty21/zwroty.aim) pole `pora` wpływa na oba kroki. Trzeci argument `fact` jawnie podaje warunek przy każdym odczycie.

```aim-assistant
assistant Zwroty {
    scope filia: [rynek, park]
    field rzecz: [ksiazka, gra]
    field pora: [w_godzinach, po_zamknieciu]
    field kanal_zwrotu: [wrzutnia, pracownik]

    goal kanal: kanal_zwrotu "Sposób zwrotu" = fact("zwrot", rzecz, pora)
    goal gdzie: text "Gdzie oddać" = fact("instrukcja", kanal, pora)
}
```

W `sources.json` każdy cel z trzecim argumentem wymaga własnego słownika `conditions`, nawet gdy wszystkie wiersze mają `*`. Przy ręcznym tworzeniu manifestu umieść w nim taki fragment.

```json
{
  "conditions": {
    "zwrot": ["w_godzinach", "po_zamknieciu"],
    "instrukcja": ["w_godzinach", "po_zamknieciu"]
  }
}
```

`*` w tabeli oznacza wpis ogólny. Jeśli dopuszczasz odpowiedź użytkownika „brak wyjątku”, dodaj klucz `none` wyłącznie do deklaracji pola w AIM. `none` pomija wyjątki, a pominięcie wymaganego pola powoduje pytanie uzupełniające. Pole warunku można opuścić w deklaracji `fact` tylko wtedy, gdy dla danego przedmiotu nie ma wyjątków.

## 20.2 • Dodaj źródło z podglądem

W nowym katalogu `moj-kurs` umieść sam plik `dojazd.aim` z ćwiczenia. Do pytań naturalnych skopiuj też [lexicon.json](../demos/dojazd21/lexicon.json). Pierwszy podgląd odczyta [plan.csv](../demos/dojazd21/plan.csv) i wyliczy skrót SHA-256.

```sh
aim assistant add-source moj-kurs/dojazd.aim plan --file demos/dojazd21/plan.csv
```

Sprawdź zakresy w `source.scopes`, rangę `rank`, daty `checked` i `expires` oraz każdy wiersz w `rows`. Lista `changes` porównuje poprzednią i proponowaną wersję po identyfikatorze wpisu. Jeśli je akceptujesz, powtórz polecenie z `--confirm`, zastępując `KOD` wartością `token` z podglądu.

```sh
aim assistant add-source moj-kurs/dojazd.aim plan --file demos/dojazd21/plan.csv --confirm KOD
aim assistant add-source moj-kurs/dojazd.aim przystanki --file demos/dojazd21/dojazd.csv
```

Po sprawdzeniu drugiej tabeli zatwierdź ją jej własnym kodem. Uruchom `aim check moj-kurs/dojazd.aim` i ponów pytanie dla grupy B. Na tym etapie otrzymasz **Ratusz**, bo zaimportowałeś podstawowy plan i przystanki. W pełnym przykładzie [manifest](../demos/dojazd21/sources.json) przyznaje jeszcze źródłu `zmiana` prawo `can_replace` do korekty `plan`. Zwykłe dodanie trzeciej tabeli nie przyznaje takich uprawnień.

- `add-source` przyjmuje UTF-8 CSV z nagłówkiem albo JSON z listą obiektów o tych samych polach tekstowych. Przygotowanie dokumentów tekstowych wymaga osobnego [przeglądu dowodów](zrodla-19.md).
- Domyślna ranga to `1`, a termin kolejnego sprawdzenia przypada za `7` dni. Ustaw własne `--rank` w zakresie 0–127, `--days` w zakresie 1–365 i opcjonalnie powtarzalne `--scope A --scope B`. Bez tej opcji AIM pobierze zakresy z wierszy.
- Pierwsze potwierdzenie tworzy `sources.json`, słowniki warunków oraz lokalną kopię dokumentu. Zmiana oryginalnego CSV nie zmienia tej kopii. Ponownie użyj tej samej nazwy źródła, aby zobaczyć różnice. Stara kopia pozostaje na dysku. Zmiana danych lub opcji unieważnia wcześniejszy kod.

### Sprawdź decyzję i dowody w teście

```python
from aim_facts21 import resolve

result = resolve("demos/dojazd21/dojazd.aim", "przystanek", {"grupa": "B"},
                 day="2027-01-12", today="2027-01-12")
assert result["decision"] == "HIT"
assert result["value"] == "Stawowa"
assert [s["evidence"][0]["claim_id"] for s in result["steps"]] == ["B7", "SB7"]
assert result["steps"][0]["replaced"][0]["claim_id"] == "B12"
```

W teście `today` pozwala odtworzyć datę sprawdzenia. W aplikacji pomiń ten argument. `steps` zawiera wyniki kolejnych odczytów, `coverage` stan źródeł i terminy ich ważności, a `evidence` cytaty.

| Decyzja | Co dalej |
|---|---|
| `HIT` | Pokaż `value`, `unit` i dowody obu kroków. |
| `CLARIFY` | Zapytaj o `missing_field`. Dopuszczalne klucze są w `options`. |
| `CONFLICT` | Pokaż sprzeczne wpisy i poproś o weryfikację dokumentów. |
| `ASK` | Sprawdź `reason`. Przy `SOURCE_CHANGED` ponów całe pytanie. |

Wagi AIM rozstrzygają wybór i konflikt spośród maksymalnie czterech pasujących wpisów po filtrowaniu. Środowisko czyta pliki, sprawdza uprawnienia, daty i wartości słownikowe. Drugi odczyt wymaga jednoznacznego pierwszego wyniku. Oba pracują na tej samej kopii danych. Gdy AIM wykryje zmianę programu, manifestu lub pliku danego zakresu, odrzuci oba wyniki.

## Przenieś projekt bez utraty lekcji

Użyj istniejącego projektu AIM 20 albo utwórz ćwiczebny przez `aim assistant init kurs20`. Wskaż nowy katalog obok starego. Pierwsze wywołanie wyświetli kod AIM, listę plików, liczby pytań w poszczególnych zakresach i ostrzeżenia.

```sh
aim assistant migrate kurs20 -o kurs21
aim assistant migrate kurs20 -o kurs21 --confirm KOD
aim check kurs21/assistant.aim
aim assistant ask kurs21/assistant.aim "Gdzie jest pracownia?" --scope B --day 2027-01-11
```

Po sprawdzeniu podglądu zastąp `KOD` jego polem `token`. W projekcie ćwiczebnym zobaczysz **Sala 7**. Gdy brakuje `memory.aimzip`, AIM potrafi przenieść jedynie wzorce z `assistant.json`. Gdy brakuje dokumentu lub zmienił się skrót, odtwórz dokument i ponów podgląd. Jeśli uzupełnienie słowników zmienia zatwierdzone dowody tekstowe, zaktualizuj `conditions` w kopii starego projektu i ponownie zatwierdź teksty.

Publiczny program zachowuje etykiety i klucze celów, a `lexicon.json` zaczyna pusty. Aktywne pytania i kontrprzykłady trafiają do lokalnego `.aim-migrated.json`. Po wybraniu grupy działa dopasowanie całego pytania. Zmiana bajtów `assistant.aim` blokuje użycie tych lekcji. Odtwórz oryginał lub powtórz migrację do nowego katalogu. Historia, skrzynka, ustawienia usług i wagi pozostają w starym projekcie.

Aby usunąć przeniesione pytanie z jednej grupy, najpierw obejrzyj podgląd.

```sh
aim assistant forget kurs21/assistant.aim "Gdzie jest pracownia?" --scope B
```

Powtórz z `--confirm KOD`. W grupie A pytanie pozostanie dostępne. Ta operacja chroni kontrprzykłady i pozostawia oryginalny projekt bez zmian.

**Przed publikacją** przejrzyj treść źródeł, etykiety i publiczny słownik. Prywatne pytania leżą na dysku jako zwykły tekst. Nie publikuj całego katalogu. Pakowanie HTML pomija plik prywatny, więc dodaj samodzielnie do `lexicon.json` tylko te zwroty, które mają znać odbiorcy.

Testy deklaracji, odczytów, importu i migracji uruchomisz poleceniem `python -W error -m unittest tests.test_facts21`.
