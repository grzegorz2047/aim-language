# Karta pomysłu współautorskiego — `antigravity-aim`

## 1. Etap 8.4: Przenośna weryfikacja modelu językowego w ONNX Runtime Web

- **Problem:** Sam fakt, że `language.onnx` zgadza się z `language.safetensors` w Pythonie, nie gwarantuje jeszcze identycznych bajtów i statusów w przeglądarce (`onnxruntime-web` WASM, gdzie `int32`/`int64`, `TopK`, `Gather` i `Where` wykonują się na innym silniku). Użytkownik lub autor własnego tekstu nie miał prostego lokalnego narzędzia do sprawdzenia `language.onnx` na **pojedynczym rekordzie, partii i własnych zdaniach** bez ingerencji w pliki `site/`.
- **Projekt:** Dwa lekkie, samodzielne narzędzia w `tools/`:
  - `tools/text9_web.py` — przygotowuje partie `int32[B,12]` (`single_record` `B=1`, `context_pairs_batch` `B>1`, `boundary_and_invalid_batch` `B=6` z przepełnieniem zakresu, ujemnym indeksem `-2` i luką w wypełnieniu `-1`, plus opcjonalne własne `--text`, `--text-file` lub `--cases-json`), sprawdza pełną zgodność `Editor(backend="safetensors").infer()` z `Editor(backend="onnx").infer()` i wylicza skróty SHA-256 każdego z 4 portów (`scores`, `best`, `decision`, `status`).
  - `tools/text9_web.mjs` — uruchamia lokalny serwer `127.0.0.1` ze ścisłym CSP (bez zmian w `site/`), ładuje `onnxruntime-web` WASM (1 wątek) w Chromium przez Playwright, uruchamia te same partie i porównuje skróty wszystkich bajtów oraz typy/kształty portów.
- **Sposób sprawdzenia:**
  - `python tools/text9_web.py --text "W tej sprawie orzekl sad okregowy."`
  - `python -m unittest tests.test_text9_web -v`
  - Test negatywny (`tamper_expected=True`) potwierdza wykrycie nawet pojedynczej niezgodności skrótu portu.
- **Status:** Wdrożone i zweryfikowane (`tools/text9_web.py`, `tools/text9_web.mjs`, `tests/test_text9_web.py`, `docs/tekst-web.md`). Brak zmian w `site/`.

## 2. Etapy 7.5 i 7.6: Pakiet oceny, raport kosztu i obliczenia całkowite

- **Problem:** Test `verify` (porównanie dwóch wykonawców) nie wykrywa błędu wspólnego dla obu formatów ani cichej zmiany wersji danych/źródła. Z kolei obniżenie klasyfikatora do arytmetyki całkowitej ONNX wymaga ścisłego dowodu zakresów sum (w tym granicy `2²⁴` dla `float32`) i bramki pomiarowej.
- **Projekt:** `aim_lang/tools/cost_eval.py` (manifest `aim.eval_pack/1`, ścieżki względne POSIX, haszowanie `text-lf` dla plików tekstowych i `raw` dla binarnych, ręczne przypadki kontrolne), `aim_lang/tools/cost_int.py` (`prove_classifier`, `analyze_model`, `build_integer_onnx`, `optimize_integer` z bramką `min_speedup`), `aim_lang/tools/cost.py` (CLI `pack`, `check`, `report`, `integer`), przykład `examples/cost/` oraz `docs/koszt-modelu.md`.
- **Sposób sprawdzenia:** `python -m unittest tests.test_cost -v` oraz `python aim_lang/tools/cost.py check examples/cost/ogonek_pack.json`.
- **Status:** Wdrożone i zweryfikowane, ścieżki względne i reprodukowalność LF/CRLF poprawione wg `#488`, test `ORT_DISABLE_ALL` dodany wg `#482`.

## 3. Etap 8.9: Lokalny, anonimowy protokół próby użytkowników

- **Problem:** Jakość sugerowanych poprawek w `aim text studio` (czas do zaakceptowanej listy, cofnięcia, przeoczone zadania, fałszywe obietnice przy przeczeniach) wymaga uczciwego badania z ludźmi offline, bez mieszania prywatnych tekstów z raportem i bez symulowania wyników.
- **Projekt:** `examples/usability9/` (`set_a.txt`, `set_b.txt` z pułapkami przeczeń, `tasks.json` ze skrótami LF SHA-256, pusty `session_template.json` oraz `protocol.py`: `schedule`, `init-session`, `score-markdown`, `summarize` z twardą blokadą pól PII i `origin != "human"`).
- **Sposób sprawdzenia:** `python -m unittest tests.test_usability9 -v` oraz `python examples/usability9/protocol.py summarize` (`no_human_sessions`).
- **Status:** Gotowe do użycia po wydaniu kandydującym (`docs/proba-uzytkownikow.md`). Zero zaproszeń i zero symulowanych wyników ludzi w repozytorium.
