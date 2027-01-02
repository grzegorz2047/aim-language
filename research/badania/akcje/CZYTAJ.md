# Działania w składni AIM: prototyp do porównania

**Odłożone decyzją użytkownika 2026-12-28. Nie nakładać na 15.0.** Codex przyjął do 15.0 własną, prostszą deklarację `action` (jedno działanie, pola formularza, dziennik SQLite). Ta łatka pokazuje szerszy wariant. Przyda się, gdy program ma wybierać narzędzie ze zdania.

- [akcje.patch](akcje.patch) • nakłada się na **c936bd9**, nie na późniejsze zmiany do 15.0. SHA-256 `f1f5844e36714be0ece08ff607d13578142673d968ad626302475d0c500aabe7`
- [pokaz/narzedzia.html](pokaz/narzedzia.html) • działająca strona, bez sieci
- [pokaz/narzedzia.aim](pokaz/narzedzia.aim) • jej program

```text
action minutnik(minuty: 1..=180) changes
action lista(produkt: text 40) changes
action data(dni: 1..=365) reads
…
propose minutnik(t.amount) else { print "Minutnik przyjmuje od 1 do 180 minut." }
```

## Różnice

| | 15.0 | Ta łatka |
|---|---|---|
| Działań w programie | 1 | do 16 |
| Parametry | pola liczbowe rekordu | także liczby wyliczone i tekst do 200 B |
| Wartość poza zakresem | automatyczne pytanie | wymagane `else`, pilnuje tego kompilator |
| Skutek | `changes` | `changes` albo `reads` |
| Zgoda | dziennik SQLite, przetrwa restart | `Gate` w pamięci, Python i JavaScript |

## Co warto przenieść osobno

1. Kontrolę tekstu od użytkownika: niewidoczne znaki, puste nazwy, uszkodzony UTF-8 (`read` w `aim_actions.py` i `site/actions.mjs`).
2. Jednorazowy znacznik prośby. Bez niego spóźniona odpowiedź na starą prośbę dostawała ważny bilet.
3. Wspólne dane testowe dla Pythona i JavaScriptu (`tests/actions_node.mjs`).

## Sprawdzone

- c936bd9 z łatką: 144 pliki testów, 1219 testów. Potem doszedł jeden test, uruchomiony osobno. Przy dużym obciążeniu raz padł `test_pack`, trzy powtórki z łatką i trzy bez niej były udane.
- 133 dotychczasowe pliki wynikowe są identyczne bajt w bajt.
- 3987 losowych programów, 574 128 odpowiedzi, 0 różnic względem niezależnego wzorca.
- Strona projektu: katalog i Playground w Chromium oraz Firefoksie.
- Pokaz przed zmianą i po niej: 0 różnic na 5279 wejściach.
- 207 celowo wprowadzonych usterek: testy wykrywają 206. Pozostała zmienia tylko rozmiar pliku, wyniki są te same.

## Granice

- Brama pilnuje listy działań, zakresów i zgody. Nie ocenia, czy program dobrze zrozumiał prośbę.
- Emoji z niewidocznym łącznikiem, np. ❤️, są odrzucane.
- `aim pack`, `batch` i `pipeline` odmawiają programom z działaniami.
- Zgoda znika po zamknięciu programu.
- Nie sprawdzano Safari ani telefonów.
