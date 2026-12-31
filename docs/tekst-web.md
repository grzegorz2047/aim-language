# Sprawdzanie modelu językowego `language.onnx` w ONNX Runtime Web

Narzędzia [`tools/text9_web.py`](../tools/text9_web.py) oraz [`tools/text9_web.mjs`](../tools/text9_web.mjs) pozwalają lokalnie sprawdzić, czy przenośny plik [`examples/text9/model/language.onnx`](../examples/text9/model/language.onnx) zwraca w przeglądarce Chromium (**ONNX Runtime Web / WebAssembly**) dokładnie te same typy, kształty i bajty na wszystkich 4 portach co `Editor().infer(int32[B, 12])` z [`aim_lang/text/editor.py`](../aim_lang/text/editor.py) (zarówno `SafeTensors`, jak i `ONNX Runtime`).

Skrypt startuje minimalny serwer na `127.0.0.1` ze ścisłym nagłówkiem CSP i korzysta z `playwright` oraz `onnxruntime-web` zainstalowanych w `site/node_modules`, nie modyfikując żadnych plików w `site/`.

## Porty modelu `language.onnx`

| Port | Kierunek | Typ | Kształt | Znaczenie |
|---|---|---|---|---|
| `input` | wejście | `int32` | `[B, 12]` | 4 identyfikatory kontekstu + do 8 identyfikatorów kandydatów (`-1` = dopełnienie) |
| `scores` | wyjście | `int32` | `[B, 8]` | Wyniki kandydatów (`-1 000 000` dla dopełnienia lub błędnego wiersza) |
| `best` | wyjście | `int64` | `[B]` | Indeks najlepszego kandydata (`0…7`) |
| `decision` | wyjście | `int64` | `[B]` | `0 = KEEP`, `1 = SUGGEST`, `2 = REVIEW` |
| `status` | wyjście | `int64` | `[B]` | `0` = OK, `1` = nieprawidłowe indeksy lub luka w dopełnieniu `-1` |

## Uruchomienie

```sh
python tools/text9_web.py
python tools/text9_web.py --text "W tej sprawie orzekl sad okregowy."
python tools/text9_web.py --text-file moja-notatka.txt --json
python tools/text9_web.py --cases-json wlasne-okna.json
python tools/text9_web.py --skip-browser
```

- Bez flag narzędzie sprawdza trzy zestawy:
  - `single_record` (`B = 1`) — pojedyncze okno,
  - `context_pairs_batch` (`B = 14`) — wiele rekordów w jednej partii (pary kontekstowe),
  - `boundary_and_invalid_batch` (`B = 6`) — 1 kandydat, 8 kandydatów, 2 kandydaci, indeks poza słownikiem (`vocab_size`), ujemny indeks `-2` oraz luka w dopełnieniu (`[1, -1, 1, ...]`; trzy ostatnie oczekują `status = 1`).
- `--text` (można powtórzyć) oraz `--text-file` zamieniają własne polskie zdania przez `Editor._prepare()` na macierz `int32[B, 12]` i wypisują propozycje modelu (`KEEP` / `SUGGEST` / `REVIEW`).
- `--cases-json` przyjmuje listę obiektów `{"name": "...", "rows": [[12 liczb], ...]}`.
- `--model-onnx` pozwala wskazać inny zgodny plik `.onnx`.
- `--skip-browser` uruchamia wyłącznie kontrolę `SafeTensors` vs `ONNX` w Pythonie (przydatne bez Node/Chromium).

## Wynik kontrolny

Przebieg `python tools/text9_web.py --text "W tej sprawie orzekl sad okregowy."` (`language.onnx`, SHA-256 `3baea0031671`, 1 wątek WASM, Windows 11, Node `24.18.0`, Chromium):

- Rekordy: **27**, sprawdzone porty: **16/16 zgodnych**, start sesji WASM: **306,50 ms**.
- `single_record` (`B = 1`): **OK** (`4/4` porty, `38,10 ms`).
- `context_pairs_batch` (`B = 14`): **OK** (`4/4` porty, `2,40 ms`).
- `boundary_and_invalid_batch` (`B = 6`): **OK** (`4/4` porty, `0,60 ms`).
- `custom_text_1` (`B = 6`): **OK** (`4/4` porty, `0,50 ms`) — m.in. `orzekl → orzekł (SUGGEST)`, `sad → sąd (SUGGEST)`, `okregowy → okręgowy (SUGGEST)`.

## Testy i typowe błędy

```sh
python -m unittest tests.test_text9_web -v
```

- **Brak `playwright` lub `onnxruntime-web`:** uruchom `npm ci --ignore-scripts` w katalogu `site/` (lub użyj `--skip-browser` do samej kontroli w Pythonie).
- **Brak przeglądarki Chromium:** zainstaluj przez `npx playwright install chromium` albo wskaż zmienną środowiskową `CHROME_PATH`.
- **Kod wyjścia `1` i sekcja `mismatches`:** co najmniej jeden port w Chromium różni się typem, kształtem lub skrótem SHA-256 od wzorca `Editor().infer()`. Sprawdź, czy plik `.onnx` pochodzi z tej samej wersji `language.safetensors` i `lexicon.json`.
