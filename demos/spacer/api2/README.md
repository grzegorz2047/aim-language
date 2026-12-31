# Czy mam kwadrans na rozmowę z Tokio?

Załóżmy, że zespół w Tokio przyjmuje rozmowy codziennie od 09:00 do 18:00 czasu lokalnego. Chcesz sprawdzić, czy rozpoczęta od razu rozmowa potrwa pełne 15 minut przed zamknięciem okna. Program pokazuje czas w Tokio i prostą podpowiedź. Nie nawiązuje połączenia telefonicznego.

To drugi przykład `aim tool`. Zmieniają się [ustawienia](settings.json) i dwa programy AIM. Sposób pobierania danych pozostaje taki sam jak w przykładzie spaceru.

## Najpierw bez sieci

Uruchom w katalogu repozytorium. Pierwsze polecenie pokaże propozycję GET, drugie przeliczy [fikcyjną odpowiedź](przyklad.json) dla 17:45.

```sh
python aim.py tool --settings demos/spacer/api2/settings.json --ask "Czy mogę teraz zadzwonić do Tokio?"
python aim.py tool --settings demos/spacer/api2/settings.json --ask "Czy mogę teraz zadzwonić do Tokio?" --fixture demos/spacer/api2/przyklad.json
```

Pole `output_bytes` w trybie `--json` zawiera bajty UTF-8, a `output_text` gotowy tekst. Dla próby odczytasz **Tokio 17:45 · Pełny kwadrans może się nie zmieścić.** Sekundy nie wchodzą do modelu. O 17:45:01 do końca rozmów pozostaje już mniej niż 15 minut.

Zmień `minute` w kopii pliku na 44 i przekaż tę kopię w `--fixture`. AIM zgłosi niezgodność, bo `dateTime` nadal wskazuje 17:45. Ustaw też `dateTime` na `2026-06-08T17:44:00`. Teraz model wskaże, że zostało dość czasu na rozmowę. Sprawdź odmowę przy `minute` równym 60 albo `timeZone` równym `Europe/Warsaw`.

## Sprawdzenie czasu w CLI

[Ustawienia w wersji 2](settings.json) wymagają `dateTime`. Reguła `match_clock` porównuje jego godzinę i minutę z liczbami w odpowiedzi. Gdy brakuje przesunięcia, stosujemy UTC+09:00. Jawne inne przesunięcie zatrzyma odczyt. W przykładzie `data_at` to 08:45 UTC, a w Tokio jest 17:45.

Przy odczycie na żywo czas źródła może być starszy najwyżej o 90 s lub wyprzedzać zegar urządzenia najwyżej o 5 s. Domyślna tolerancja wynosi 0 s. Limit dla tego narzędzia to 6 prób na minutę na host. [Historia i odtwarzanie](../../../docs/historia-16.md) opisują sposób zachowania odczytu. Wspólny [katalog narzędzi](../../../docs/rest-16.md) pozwala użyć `--catalog demos/catalog.json` zamiast `--settings demos/spacer/api2/settings.json`.

## Odczyt bieżący

```sh
python aim.py tool --settings demos/spacer/api2/settings.json --ask "Czy mam kwadrans na rozmowę z Tokio?" --live
```

Sprawdź widoczny URL. Aby wykonać **jeden odczyt**, wpisz `tak`. Serwer widzi adres IP klienta i żądanie z parametrem `timeZone=Asia%2FTokyo`. Nie dostaje treści pytania, numeru telefonu ani danych rozmówcy. Zapytanie korzysta z publicznego [TimeAPI.io](https://timeapi.io/) • [dokumentacja dostawcy](https://timeapi.io/swagger/) • [FAQ o dostępie](https://timeapi.io/home/faqs). Nie wymaga klucza.

W teście 28 grudnia 2026 r. rzeczywisty [odczyt czasu w Tokio](https://www.timeapi.io/api/Time/current/zone?timeZone=Asia%2FTokyo) dostarczył pola `hour=12` i `minute=31`. W próbach na hoście bez `www` usługa zwróciła również HTTP 502. Przy błędzie nie ma bieżącej odpowiedzi. Spróbuj później lub świadomie użyj przykładu offline, który nic nie mówi o obecnym czasie.

Ustawienia używają ścieżki `/api/Time/current/zone`. Sprawdzona wersja `/api/v1/time/current/zone` zwraca inny układ danych z czasem jako tekstem. Podmiana samej ścieżki nie wystarczy. Jeśli dostawca zmieni lub wyłączy używany format, pozostanie przykład offline. Fikcyjne godziny rozmów pochodzą z tego projektu. Program nie sprawdza świąt, obecności rozmówcy, opóźnienia w sieci ani czasu od odczytu do rozpoczęcia rozmowy.

## Podział pracy

1. Aplikacja dopasowuje konkretne pytanie z ustawień do `miasto=1`. [zapytaj.aim](zapytaj.aim) wystawia `propose zegar(cel.miasto)` jedynie dla Tokio. Inny kod powoduje `ask miasto`. Nazwa miasta nie trafia do dowolnego adresu podanego przez rozmówcę.
2. Po zgodzie host wykonuje GET, sprawdza `/timeZone` i odczytuje liczby całkowite `/hour` z zakresu 0–23 oraz `/minute` z zakresu 0–59.
3. [rozmowa.aim](rozmowa.aim) sam oblicza ocenę, dopisuje zera przed pojedynczymi cyframi i składa polski komunikat. Oba modele pracują jako ONNX i SafeTensors.

| Czas w Tokio | Wynik |
|---|---|
| 00:00–08:59 | Poczekaj do 09:00. |
| 09:00–17:44 | Jest czas na 15 minut rozmowy. |
| 17:45–17:59 | Pełny kwadrans może się nie zmieścić. |
| 18:00–23:59 | Następne okno jutro o 09:00. |

## Sprawdź wszystkie bajty bez sieci

```sh
python -m unittest tests.test_tokio16 tests.test_freshness16
```

Testy obejmują też odmowę dla brakujących i powtórzonych pól, obcej strefy, niedozwolonych typów i parametrów, anulowania oraz braku zgody na odczyt.

Poniższy skrypt uruchom w Pythonie z katalogu repozytorium. Sprawdza 256 kodów miejsca i 65 536 par wejściowych czasu. Wśród nich 1440 to prawidłowe minuty doby. Pozostałe pary dają pustą odpowiedź. Skrypt nie zapisuje modeli ani nie korzysta z usługi.

```python
from pathlib import Path
import numpy as np
from aim_lang.records.extensions import compile_pair
from aim_lang.frames.program import FrameProgram

base = Path("demos/spacer/api2")
cases = {
    "zapytaj": np.arange(256, dtype=np.uint8).reshape(-1, 1),
    "rozmowa": np.indices((256, 256), dtype=np.uint8).reshape(2, -1).T.copy()
}
for name, inputs in cases.items():
    raw = compile_pair((base / (name + ".aim")).read_text("utf8"), base)
    models = [FrameProgram(data, ext) for data, ext in zip(raw, (".safetensors", ".onnx"))]
    step = min(1024, *(m.limit for m in models))
    for start in range(0, len(inputs), step):
        rows = inputs[start:start + step]
        first, second = [m.run(rows) for m in models]
        assert all(np.array_equal(a, b) for a, b in zip(first, second))
        out, lengths, status = first
        assert not status.any()
        for row, buf, size in zip(rows, out, lengths):
            answer = bytes(buf[:size])
            if name == "zapytaj":
                assert answer == bytes([1 if row[0] == 1 else 2])
                continue
            h, m = map(int, row)
            if h >= 24 or m >= 60:
                assert not answer
                continue
            minute = 60*h + m
            message = ("Poczekaj" if minute < 540 else "Jest czas" if minute <= 1064
                       else "Pełny kwadrans" if minute < 1080 else "Następne okno")
            assert answer.decode().startswith(f"Tokio {h:02}:{m:02} · {message}")
    print(name, len(inputs), "OK")
```
