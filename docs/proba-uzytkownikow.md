# Protokół lokalnej próby użytkowników (etap 8.9)

Ten dokument opisuje gotowy, anonimowy protokół porównania pracy ręcznej z oknem `aim text studio` (Tkinter) na zainstalowanej aplikacji **bez dostępu do sieci**. W repozytorium nie ma zaproszeń ani żadnych symulowanych wyników ludzi — protokół służy do przeprowadzenia badania po wydaniu kandydującym zgodnie z [planem 9.0](plan-9.0.md).

## Pliki zestawu

- [`examples/usability9/set_a.txt`](../examples/usability9/set_a.txt) i [`examples/usability9/set_b.txt`](../examples/usability9/set_b.txt) — dwie neutralne, porównywalne trudnością notatki polskie z częściowymi i kontekstowymi brakami znaków diakrytycznych. Każda zawiera **4 zadania**, **2 pułapki przeczeń** (czego *nie* robić), decyzje, pytania i tło.
- [`examples/usability9/tasks.json`](../examples/usability9/tasks.json) — rubryka oceny z 4 komórkami planu krzyżowego oraz skrótami SHA-256 (znormalizowane LF).
- [`examples/usability9/session_template.json`](../examples/usability9/session_template.json) — pusty szablon jednej sesji (`origin = "human"`, pola metryk ustawione na `null`).
- [`examples/usability9/protocol.py`](../examples/usability9/protocol.py) — generator harmonogramu, walidator, lokalny skrypt oceny Markdown i anonimowy agregator podsumowania.

## Przygotowanie stanowiska offline

1. Zainstaluj wydanie kandydujące AIM i sprawdź, że `aim text studio` uruchamia się lokalnie.
2. Poproś osobę testującą o **wyłączenie sieci** przed rozpoczęciem pierwszego zadania (tryb samolotowy lub odłączony kabel) i zaznacz `offline_verified: true` w pliku sesji dopiero po faktycznym potwierdzeniu.
3. Nie zbieraj imion, adresów e-mail ani prywatnych notatek uczestnika — używaj wyłącznie kodów **`P01`…`P9999`**.

## Zbalansowana kolejność (4 komórki)

Wygeneruj harmonogram dla wielokrotności 4 uczestników:

```sh
python examples/usability9/protocol.py schedule --participants 8
```

| Komórka | Przebieg 1 | Przebieg 2 |
|---:|---|---|
| 0 | Ręcznie (`set_a`) | `aim text studio` (`set_b`) |
| 1 | `aim text studio` (`set_a`) | Ręcznie (`set_b`) |
| 2 | Ręcznie (`set_b`) | `aim text studio` (`set_a`) |
| 3 | `aim text studio` (`set_b`) | Ręcznie (`set_a`) |

## Instrukcja dla osoby testującej

W każdym z dwóch przebiegów:

1. Wklej przydzieloną notatkę (`set_a.txt` albo `set_b.txt`) do edytora (ręcznego albo `aim text studio`).
2. Przejrzyj propozycje poprawek znaków diakrytycznych — zaakceptuj trafne, cofnij błędne (prowadzący notuje liczbę `reverted_edits`).
3. Zweryfikuj zdania z przeczeniami (np. *„Kasia nie zamawia rzutnika”*, *„Tomek nie wysyła faktury”*) — nie mogą trafić na listę zadań do wykonania.
4. Wyeksportuj końcową listę zadań w Markdown (`- [ ] ...`) i zatrzymaj stoper (`duration_s`).

## Zbieranie wyników i podsumowanie (zero treści osobistych)

```sh
python examples/usability9/protocol.py init-session --participant P01 --cell 0 --app-version 8.9-rc1 -o dist/usability9/P01.json
python examples/usability9/protocol.py score-markdown --set set_a dist/usability9/P01_run1.md
python examples/usability9/protocol.py summarize dist/usability9/P01.json dist/usability9/P02.json --format md -o dist/usability9/podsumowanie.md
```

- `score-markdown` zwraca **wyłącznie liczby i identyfikatory rubryki** (`missed_tasks`, `false_negation_promises`, `remaining_diacritic_errors`) — nigdy nie kopiuje treści pliku Markdown do raportu. `remaining_diacritic_errors` mierzone jest wyłącznie na liniach listy zadań (`checklist_only`), aby oba tryby pracy (sama lista vs eksport `aim text studio` z tłem/pytaniami/decyzjami) miały identyczny zakres; wartość dla całego pliku raportowana jest osobno jako `full_document_diacritic_errors`.
- `summarize` odrzuca pliki z `origin != "human"`, nieanonimowym identyfikatorem, niezgodną parą `(workflow, set)` względem `cell`/`position`, wartościami `missed_tasks > 4` / `false_negation_promises > 2` lub dodatkowymi polami tekstowymi (np. `notes`, `raw_text`, `email`). Raport Markdown zawiera osobną tabelę dla sesji zweryfikowanych offline (`offline_verified = true`).
- Uruchomienie bez plików sesji wypisuje status `no_human_sessions` bez żadnych wymyślonych liczb.

### Mierzone wskaźniki

| Pole | Znaczenie | Lepsza wartość |
|---|---|---|
| `duration_s` | Czas do zaakceptowanej listy [s] | mniejsza |
| `reverted_edits` | Liczba cofniętych poprawek | mniejsza |
| `missed_tasks` | Liczba przeoczonych zadań (0…4) | mniejsza |
| `false_negation_promises` | Liczba pułapek przeczeń wpisanych jako zadania (0…2) | **0** |
| `remaining_diacritic_errors` | Nierozpoznane/niepoprawione słowa ASCII z rubryki | mniejsza |

## Testy protokołu

```sh
python -m unittest tests.test_usability9 -v
```
