# Przykłady użytkowe AIM 10.1 / 10.2 / 11.0 (`examples/use11`)

Trzy samodzielne, uruchamialne programy przygotowane na bazie aktualnych potrzeb użytkowników z [listy przykładów z sieci](przyklady-z-sieci.md) (sprawdzenie wątków: 27 grudnia 2026 r.). Wszystkie dane testowe są autorskie i działają lokalnie w obecnym AIM 9.0 bez zmian w jądrze języka.

## 10.1 — Pranie gotowe (`pranie.aim`)

- **Źródło potrzeby:** [fałszywy alarm końca prania po ponownym połączeniu urządzenia w Home Assistant](https://community.home-assistant.io/t/haier-hon-integration-false-cycle-finished-trigger-when-washing-machine-reconnects/1007964) (mapowanie kodów dotyczy tej integracji).
- **Co liczy model AIM (`pranie.safetensors` / `pranie.onnx`):** walidację stanu i zdarzenia, odsiewanie fałszywego kodu `7` po utracie łączności bez potwierdzonej pracy, pojedynczy alarm dopiero po pracy i dwóch kolejnych kodach `7`, blokadę duplikatów oraz odtworzenie stanu po restarcie Home Assistant.
- **Co robi aplikacja (`pranie_demo.py`):** odczytuje plik [pranie_historia.csv](../examples/use11/pranie_historia.csv) (bez jego zmiany), przekazuje kolejne kroki do modelu i zlicza alarmy oraz zablokowane fałszywe sygnały.

### Rekord `WashStep` (6 bajtów `u8`)

| Pole | Znaczenie |
|---|---|
| `prev_confirmed_run` | `0/1` — czy w bieżącym cyklu potwierdzono pracę pralki |
| `prev_finish_streak` | `0..2` — liczba kolejnych kodów `7` po potwierdzonej pracy |
| `prev_alarm_sent` | `0/1` — czy alarm dla tego cyklu został już wysłany |
| `was_offline` | `0/1` — czy urządzenie było wcześniej niedostępne |
| `persisted_run` | `0/1` — trwały znacznik pracy zapisany przez aplikację (odporność na restart) |
| `event` | `0` offline, `1` idle, `2` running, `7` kod końca cyklu, `8` restart HA |

```sh
python aim.py run examples/use11/pranie.onnx --bytes 1 1 0 0 1 7
python aim.py test examples/use11/pranie.aim examples/use11/pranie.test.csv
python examples/use11/pranie_demo.py
```

Wyniki w [pranie_historia.csv](../examples/use11/pranie_historia.csv):
- `A_reconnect_false` (`IDLE → OFFLINE → 7 → 7`): **0 alarmów**, 1 zablokowany (`IGNORE` po powrocie z offline, kolejny kod `7` bez pracy daje `WAIT`).
- `B_normal_cycle` (`IDLE → RUNNING → 7 → 7 → 7 → IDLE`): **dokładnie 1 alarm**.
- `C_offline_mid_cycle` (`RUNNING → OFFLINE → 7 → 7`): **1 alarm** dopiero przy drugim kodzie `7`.
- `D_restart_with_persist` vs `D_restart_without_persist`: **1 alarm** przy trwałym znaczniku pracy, **0 alarmów** przy utracie znacznika po restarcie.

**Ograniczenia:** model obsługuje mapowanie kodów pojedynczego urządzenia i zakłada, że aplikacja dostarcza trwały znacznik `persisted_run`. Sam `persisted_run` nie wystarcza jednak do deduplikacji po pełnym restarcie z utratą pamięci RAM: jeżeli aplikacja poda `[0, 0, 0, 0, 1, 8]` zamiast zachować również `prev_alarm_sent = 1`, kolejna para kodów `7, 7` wyemituje `ALARM` ponownie. Aby uniknąć duplikatów po restarcie, aplikacja musi trwale zapisać także flagę wysłanego alarmu (`prev_alarm_sent`) albo trwale zamknąć cykl w momencie wysłania `ALARM`. Program nie łączy się z Home Assistant.

---

## 10.2 — Tylko ten raport (`raport.aim`)

- **Źródło potrzeby:** [utrata wybranego źródła po skróceniu rozmowy w odysseus](https://github.com/odysseus-dev/odysseus/issues/4005).
- **Co liczy model AIM (`raport.safetensors` / `raport.onnx`):** sprawdza przypięcie `(pinned_doc, pinned_ver)`, obecność `pinned_alive`, zaufanie `cand_trust` oraz zgodność kandydatów. Jeśli przypięta wersja ma sprzeczne wartości, zwraca `REFUSE sprzeczne cytaty`. Po usunięciu przypiętego raportu nigdy nie sięga po sąsiedni dokument ani nowszą wersję.
- **Co robi aplikacja (`raport_demo.py`):** wczytuje od 1 do 4 dokumentów z [raporty_demo.json](../examples/use11/raporty_demo.json) (bez nadpisywania oryginału), zachowuje wszystkich kandydatów przy rotacji po skróceniu historii i uruchamia pięć scenariuszy.

### Rekord `PinnedQuery` (34 bajty)

Pola: `pinned_doc: u16le`, `pinned_ver: u16le`, `history_cut: u8`, `pinned_alive: u8`, `cand_doc: [u16le; 4]`, `cand_ver: [u16le; 4]`, `cand_val: [u16le; 4]`, `cand_trust: [u8; 4]`.

```sh
python aim.py test examples/use11/raport.aim examples/use11/raport.test.csv
python examples/use11/raport_demo.py
```

Oczekiwane wyniki dla przypiętego raportu `#101 v2` (`1840`):
- przed skróceniem historii: `PINNED doc=101 v2 val=1840`,
- po skróceniu z sąsiednim `#102 v2` (`2490`) i nowszym `#101 v3` (`2100`) na pierwszych pozycjach: `PINNED doc=101 v2 val=1840 [po skroceniu]`,
- próba podmiany nieufnym kandydatem (`cand_trust=0`): `ASK Brak przypietego raportu 101 v2 w wynikach`,
- usunięcie przypiętej wersji (`pinned_alive=0`): `ASK Usunieto przypiety raport 101 v2. Wskaz nowe zrodlo`.

**Ograniczenia:** model operuje na do 4 kandydatach liczbowych `u16le` i identyfikatorach dokumentów. Wydobywanie tekstu i ocenę kanału pochodzenia wykonuje aplikacja.

---

## 11.0 — Koszyk na jednostkę (`koszyk.aim`) i skróty opakowań (`skrot.aim`)

- **Źródło potrzeby:** [porównanie cen w sklepach z nazwą najlepszego sklepu na r/googlesheets](https://www.reddit.com/r/googlesheets/comments/1tz1ga6/grocery_price_comparison_help/).
- **Rozdział odpowiedzialności (zgodnie z architekturą 10/11):**
  - `koszyk.aim` (część stała `immutable`) porównuje dokładnie ceny za `100 g`, `100 ml` lub `1 szt` dla 2 lub 3 ofert metodą mnożenia na krzyż (bez utraty precyzji przy zakresie cen i ilości `1..30000`, bez przepełnienia `int32`). Blokuje mieszanie jednostek (`REFUSE rozne jednostki`).
  - `skrot.aim` + `skroty.safetensors` (osobny rekord adaptacyjny `PackAlias`) rozpoznaje pojedynczy skrót opakowania (`1 słowo → 1 kolumna wag`). `PackVersion` w [koszyk_demo.py](../examples/use11/koszyk_demo.py) umożliwia `teach(słowo, klasa)`, selektywne `forget(słowo)` i `rollback()` bez zmiany reguł `koszyk.aim` ani wcześniejszych słów.

### Rekord `Basket` (18 bajtów)

Trzy zestawy `(unit: u8, price: u16le, qty: u16le, shop: u8)`.
- Jednostki: `1 = g` (`/ 100 g`), `2 = ml` (`/ 100 ml`), `3 = szt` (`/ 1 szt`).
- Sklepy: `1 = Sklep A`, `2 = Sklep B`, `3 = Sklep C`, `4 = Dyskont`, `5 = Osiedlowy`, `6 = Bazarek`.
- Trzecia oferta może być pusta (`0, 0, 0, 0`).
- Zaokrąglenie ceny jednostkowej do grosza następuje dopiero przy wypisaniu wyniku wzorem całkowitoliczbowym `(cena * mnożnik + ilość // 2) // ilość`.

```sh
python aim.py test examples/use11/koszyk.aim examples/use11/koszyk.test.csv
python examples/use11/koszyk_demo.py
```

Przykładowe wyniki:
- `6 zł za 300 g` (Sklep A) vs `9 zł za 500 g` (Sklep B) → `WYBOR Sklep B | 1,80 zl / 100 g`.
- `300 g` vs `6 szt` → `REFUSE rozne jednostki`.
- Nauka `zgrzewka → 6 szt` i `duza → 500 g`, następnie `forget("zgrzewka")` i `rollback()`: stare porównania pozostają identyczne, a `rollback()` przywraca dokładne wagi bazowe.

**Ograniczenia:** `skrot.aim` rozpoznaje pojedynczą formę słowa bez automatycznej odmiany fleksyjnej i mieści do 32 haseł (12 bazowych + 20 do nauki). Ceny i ilości są ograniczone do `1..30000` (grosze i jednostki).

---

## Zakres w przeglądarce (GitHub Pages) i testy

Plik [catalog.json](../examples/use11/catalog.json) zawiera gotowe wpisy dla wszystkich czterech plików `.aim` (`use11/pranie.aim`, `use11/raport.aim`, `use11/koszyk.aim`, `use11/skrot.aim`) w grupie `Decyzje`, zgodne z formularzem nazwanych pól (`site/record-fields.mjs`). W przeglądarce można bezpośrednio zmieniać pola każdego rekordu oraz uruchamiać oba porty w WebAssembly; nauka trwałych skrótów między sesjami pozostaje zadaniem aplikacji.

Pełna weryfikacja (zgodność źródeł z artefaktami, wyczerpujący przegląd 240 stanów prania, 512 losowych zapytań raportu, 512 losowych koszyków kontra dokładne `Fraction`, ortogonalna nauka `teach`/`forget`/`rollback`, schemat `catalog.json` i brak ścieżek lokalnych):

```sh
python -W error::RuntimeWarning -m unittest tests.test_use11 tests.test_documentation -v
```
