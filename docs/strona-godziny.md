# Notatki w AIM 7.0.1 • godziny i daty

W [pracowni AIM](https://grzegorz2047.pl/aim-language/) wybierz **Notatki**, wpisz po jednym zdaniu w wierszu i kliknij **Uporządkuj**. Dopisek „termin” oznacza, że w zdaniu wykryto wyraz związany z czasem lub rozpoznany zapis daty albo godziny.

| Przykład | Dopisek „termin” | Powód |
|---|---|---|
| `Spotkanie 9:15Ł` | Nie | Litera Ł styka się z godziną. |
| `Sala Ł12:30` | Nie | Zapis zaczyna się wewnątrz słowa. |
| `Spotkanie (9:15).` | Tak | Nawiasy oddzielają godzinę. |
| `Sala 12:30_1` | Nie | Podkreślenie należy do tego samego słowa. |
| `Wpis 1.09ł` | Nie | Data styka się z literą. |
| `Jutro sala Ł12:30` | Tak | Wystarcza słowo „jutro”. |

Jeśli dopisku brakuje, oddziel godzinę lub datę spacją bądź nawiasem. Godzina ma zakres 0…23, minuty 00…59. Użyj zwykłych cyfr 0…9. Profil nie rozstrzyga, czy podana data kalendarzowa istnieje.

Od wersji 7.0.1 kod przeglądarkowy normalizuje tekst do NFC przed rozpoznaniem daty i czasu. Przy sprawdzaniu granicy godziny lub daty uwzględnia litery i liczby Unicode oraz podkreślenie, tak jak program w Pythonie. Tam, gdzie wzorzec Pythona korzysta z `\d`, dopuszczane są także cyfry dziesiętne spoza ASCII. Jawne zakresy, np. pierwsza cyfra minut 0…5, zachowują ograniczenie do ASCII.

## Test po zmianie

Po instalacji zależności [strony](publikacja.md) i [AIM](cli.md) uruchom polecenia z katalogu repozytorium.

```sh
node site/build.mjs
python examples/roadmap/porty.py
node site/check.mjs
```

[Próba](../examples/roadmap/porty.py) zawiera 18 wierszy z oczekiwanym oznaczeniem czasu. Sprawdza wyniki aplikacji w Pythonie, następnie [Chromium](../examples/roadmap/porty.mjs) porównuje kategorie i terminy. Test kończy się błędem przy rozbieżności. Dodatkowo porównuje 42 wyniki portów karty oraz 9 wyników mozaiki. Test strony używa również własnych oczekiwanych oznaczeń. Sprawdzenie dotyczy podanych przypadków, nie wszystkich możliwych zapisów Unicode.
