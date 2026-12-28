# AIM 16.2 • Zapytaj lokalny model przez REST

W AIM 18.0 serwer przyjmuje również pola z całkowitym zakresem `in`. Ustaw wtedy `"units": {}` w konfiguracji i podaj w `ranges` taki sam lub węższy przedział. Dla pól ze skalą skorzystaj z [aim run --values](miary-18.md). Programy ładowane z ustawień serwera i klienta REST muszą być samodzielne. Nie można dodawać do nich deklaracji `import`.

Masz dwa odczyty licznika energii. Wysyłasz je jako JSON na **ten sam komputer**, a program AIM oblicza zużycie w Wh. Modele ONNX i SafeTensors dostają te same bajty. Odpowiedź wychodzi tylko wtedy, gdy zgadzają się całe bufory obu modeli, długości i statusy.

## Pierwszy wynik w jednym poleceniu

W katalogu repozytorium z zainstalowanymi zależnościami AIM wykonaj poniższe polecenie.

```sh
python demos/serwer16/demo.py
```

[Pokaz](../demos/serwer16/demo.py) generuje losowy token na czas próby, sprawdza pliki, nasłuchuje na `127.0.0.1:8765`, uruchamia [klienta](../demos/serwer16/client.py) i zamyka usługę. Oczekiwany wynik to **Zużycie 567 Wh**. Gdy port jest zajęty, wybierz wolny w [konfiguracji](../demos/serwer16/aim-server.json) lub ustaw `port` na `0`. Wtedy system przydzieli port, a pokaz przekaże go klientowi.

[licznik.aim](../demos/serwer16/licznik.aim) czyta dwa rosnące lub równe stany tego samego licznika. Gdy stan się obniżył, sprawdź kolejność pomiarów, wymianę lub wyzerowanie urządzenia. Model zwróci pustą odpowiedź, a serwer odmówi obliczenia. Aplikacja nie dolicza samodzielnie obrotu licznika ani nie oblicza ceny energii.

## Pozostaw usługę uruchomioną

```sh
python aim.py serve --config demos/serwer16/aim-server.json --check-config
python aim.py serve --config demos/serwer16/aim-server.json --check-config --json
```

Zamiast `python aim.py` można użyć zainstalowanego `aim`. Do powyższych kontroli wystarczą pliki. Port pozostaje zamknięty. Pole `token_ready` informuje, czy token w środowisku ma dozwoloną postać. `false` pozwala sprawdzić wagi, ale blokuje uruchomienie usługi. Użyj świeżego, losowego tokenu przeznaczonego tylko do tego serwera.

### PowerShell

Poniższy przykład zakłada środowisko `.venv` w katalogu repozytorium. Token trafia do środowiska tej sesji i procesów potomnych. Nie wklejaj jego wartości do konfiguracji, URL ani pliku klienta.

```powershell
$exe = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:AIM_SERVER_TOKEN = & $exe -c "import secrets; print(secrets.token_hex(32))"
$service = Start-Job -ArgumentList $exe, (Get-Location).Path -ScriptBlock {
    param($py, $repo)
    Set-Location -LiteralPath $repo
    & $py -X utf8 aim.py serve --config demos/serwer16/aim-server.json
}
```

Po uruchomieniu zadania wywołaj klienta w tym samym oknie. Jeśli klient zgłasza brak połączenia, sprawdź stan i komunikaty zadania poleceniami `Get-Job -Id $service.Id` i `Receive-Job -Job $service -Keep`.

```powershell
& $exe demos/serwer16/client.py
& $exe demos/serwer16/client.py --health
& $exe demos/serwer16/client.py --schema
& $exe demos/serwer16/client.py --poprzedni 9200 --obecny 9500
```

Zakończ zadanie i usuń token z bieżącej sesji.

```powershell
Stop-Job -Job $service
Remove-Job -Job $service
Remove-Item Env:AIM_SERVER_TOKEN
```

### Bash

```sh
export AIM_SERVER_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python aim.py serve --config demos/serwer16/aim-server.json &
service_pid=$!
```

Po komunikacie o otwarciu portu, uruchom klienta w tej samej sesji.

```sh
python demos/serwer16/client.py --poprzedni 9200 --obecny 9500
kill "$service_pid"
unset AIM_SERVER_TOKEN
```

Domyślna jednostka klienta to Wh, więc para 9200 i 9500 daje 300 Wh. Opcja `--unit kWh` zmienia jednostkę obu odczytów, wynik nadal jest w Wh. Jeśli serwer pracuje na innym porcie, dodaj klientowi `--port NUMER`. Przy uruchomieniu serwera na pierwszym planie zatrzymasz go przez Ctrl+C. Zmiana tokenu wymaga ponownego uruchomienia. Nigdy nie wpisuj sekretu do parametrów programu.

## Umowa HTTP

Każda z trzech tras wymaga **HTTP/1.1**, nagłówka `Host: 127.0.0.1:PORT` z faktycznym portem oraz `Authorization: Bearer TOKEN`. Użyj bezpośredniego klienta działającego na tej samej maszynie. Serwer przyjmuje jedno żądanie na połączenie. Nie używa przekierowań. Żądania z nagłówkami przeglądarki `Origin`, `Referer` lub `Sec-Fetch-*` i nagłówkami pośredników `Forwarded`, `X-Forwarded-*` lub `Proxy-*` są odrzucane. Nie ma obsługi CORS.

| Metoda i ścieżka | Zastosowanie |
|---|---|
| `GET /v1/health` | Sprawdzenie dostępności i zgodności wszystkich plików. Przykładowa odpowiedź `{"status":"ok","models":1}`. |
| `GET /v1/models/licznik/schema` | Schemat wejścia JSON z wymaganymi polami, granicami, jednostkami i skrótami obu wag. |
| `POST /v1/models/licznik/run` | Jeden rekord, `Content-Type: application/json` i dokładny `Content-Length` w bajtach. |

Zastąp `licznik` identyfikatorem z zatwierdzonego katalogu. Używaj dokładnie `127.0.0.1`. Host `localhost` celowo kończy się kodem 403. Ścieżki są dosłowne, bez zapytania, nazwy pliku czy końcowego ukośnika. GET nie przyjmuje treści. POST przyjmuje UTF-8 bez BOM, kompresji i `chunked`. Nie powtarzaj kluczy w JSON ani nazw nagłówków. Pomiń `Expect`, np. przez `-H "Expect:"` w curl. W przeciwnym razie serwer zwróci 417.

Prześlij rekord w treści żądania.

```json
{
  "poprzedni": {"value": 1234, "unit": "kWh"},
  "obecny": {"value": 1234567, "unit": "Wh"}
}
```

Host przelicza 1234 kWh na 1 234 000 Wh. Model odejmuje tę wartość od 1 234 567 Wh i wypisuje cyfry wyniku. Odpowiedź HTTP 200 ma taką samą postać jak pojedynczy wynik `aim run --json`.

```json
{"row":0,"status":0,"bytes":[53,54,55]}
```

Bajty 53, 54 i 55 oznaczają cyfry `567`. W Pythonie odczytasz je przez `int(bytes(result["bytes"]))`. Inny model może zwrócić dane binarne. Porównaj obliczenie z terminalem bez uruchamiania serwera.

```sh
python aim.py run demos/serwer16/licznik.safetensors --bytes 80 212 18 135 214 18 --json
python aim.py run demos/serwer16/licznik.onnx --bytes 80 212 18 135 214 18 --json
```

## Dodaj własny model

1. Przygotuj osobny, zaufany katalog z plikiem `.aim` i kopią `aim-server.json`. Dozwolony jest zwykły `record` z `frame` oraz maksymalnie 64 polami. Używaj prostych nazw plików bez spacji i podkatalogów. Serwer odrzuca m.in. `model`, `adapter`, `decide` i obie deklaracje `action`. Nie obsługuje importu kodu przez HTTP.
2. Skompiluj program przez `python aim.py build nazwa.aim`. Obie wagi powinny leżeć obok źródła, z tym samym rdzeniem nazwy. Sprawdź wynik programu na znanych Ci rekordach. Oblicz SHA-256 każdego pliku, np. w PowerShell przez `Get-FileHash nazwa.onnx,nazwa.safetensors -Algorithm SHA256` lub w Bash przez `sha256sum nazwa.onnx nazwa.safetensors`. Zapisz skróty małymi literami w polach `sha256.onnx` i `sha256.safetensors`.
3. Nadaj unikalne `id` z małych liter ASCII, cyfr, `_` i `-`, zaczynając od litery. Limit wynosi 48 znaków. Wskaż nazwę pliku jako `source`, dodaj `ranges`, `units` i poprawny rekord `example`. W gotowym przykładzie `example` celowo miesza Wh i kWh, aby kontrola obejmowała przeliczenie.
4. Dla każdego pola zapisz w `ranges` **obie granice włącznie** w jednostce bazowej. Dotyczą każdej liczby w polu, także w tablicy. W `units` użyj [konfiguracji jednostek AIM](schemat.md) lub `{}` dla surowych liczb. Przykłady to `[0,9999999]` Wh dla licznika i `[-32768,-5]` dla ujemnych pomiarów `i16le`. Akceptowane są wyłącznie całkowite literały JSON. Przy mnożniku 10 i zakresie −32 768…−5 przechodzi np. −8 dające −80, lecz zero jest poza zakresem. Klucz jednostki rozróżnia wielkość liter.
5. Uruchom `--check-config`. Kontrola sprawdza skróty SHA-256, w pamięci ponownie kompiluje samodzielne źródło, wymaga identycznych bajtów obu artefaktów i uruchamia na nich `example`. Gdy inna wersja kompilatora wygeneruje inne bajty, sprawdź zaufane źródło i obie wersje, zanim zmienisz skróty. Samo przepisanie skrótu obcego modelu nie wystarczy.
6. Zatrzymaj poprzednią usługę i uruchom nową. Podczas pracy usługa trzyma w pamięci sprawdzoną parę. Porównuje konfigurację, źródło i pliki modelu przed obliczeniem i po nim. To osiem odczytów plików na poprawne żądanie POST. Przy dużych wagach uwzględnij ten koszt. Gdy wykryje zmianę, serwer odmawia. Nie ładuje automatycznie podmienionego pliku.

Lokalną konfigurację można zapisać jako UTF-8 z BOM lub bez. `model` może być nazwą zwykłego pola rekordu. Umieszczenie importu `model` lub `adapter` poza rekordem jest błędem.

## Granice i diagnostyka

| Ustawienie | Dozwolona wartość |
|---|---|
| `version` i `host` | `1` i wyłącznie `127.0.0.1` |
| `port` | 1024–65535 lub 0 dla portu przydzielanego przez system |
| `bearer_env` | Nazwa zmiennej środowiskowej, do 64 wielkich liter ASCII, cyfr i znaków `_`, pierwsza litera. Wartość tokenu ma 32–256 znaków z zestawu `A–Z a–z 0–9 . _ ~ + / -`. |
| `models` | 1–16 programów. Konfiguracja i każde źródło do 64 KiB, każdy plik wag do 2 MiB. |
| `timeout` | 1–30 s łącznie na odczyt nagłówków i danych. Nie jest limitem czasu obliczeń modelu. |
| `max_bytes` | 1–65 536 B na treść żądania. Dodatkowo do 8 KiB na wiersz żądania i maksymalnie 40 nagłówków łącznie. |
| `max_concurrent` | 1–16 jednoczesnych żądań, wliczając klientów, którzy jeszcze wysyłają dane. |

Błędy są zwracane w JSON z polem `error`, bez cytowania tokenu, ścieżek lokalnych i wejścia. HTTP 401 oznacza brak lub błędny token, 403 niedozwolony host lub pochodzenie, 404 nieznaną trasę lub model, a 405 niewłaściwą metodę. Nagłówek `Allow` przy 405 podpowiada właściwą metodę. Przy kodach 400, 411, 413, 415, 417 lub 431 sprawdź JSON, nagłówki i długość. Po 408 spróbuj ponownie z kompletnym żądaniem, po 429 zaczekaj na zwolnienie miejsca. Przy 503 sprawdź pliki i wyniki obu modeli.

Przy HTTP 422 odczytaj pole `error`.

| Wartość | Co można zrobić |
|---|---|
| `question` | Sprawdź brakującą wartość lub nieznaną jednostkę. Pole `field` wskazuje nazwę ze schematu. |
| `invalid_record` | Sprawdź listę pól, typy i zakres po przeliczeniu jednostek. |
| `model_refusal` | Rekord jest poprawny, ale model odmawia wyniku. Dla licznika wypróbuj `--poprzedni 5 --obecny 4`. |

**Tylko do użytku lokalnego.** Usługa używa zwykłego HTTP na interfejsie zwrotnym. Nie wystawiaj portu w sieci ani przez tunel, serwer pośredniczący czy publiczną stronę. Nie ma TLS, kont użytkowników ani rozdzielnych uprawnień do poszczególnych modeli. Proces z tokenem może wywoływać cały katalog. Skróty chronią przed przypadkową zmianą zatwierdzonego zestawu. Właściciel musi sam ocenić źródło i chronić katalog oraz środowisko przed obcym zapisem. To nie jest izolowane środowisko wykonywania niezaufanego kodu.

Serwer wykonuje tylko obliczenia. Nie czyta zewnętrznych API, nie wywołuje `action`, nie trenuje modeli i nie prowadzi historii danych. Odpowiedzi klient może zapisywać we własnym zakresie.

## Testy

```sh
python -m unittest tests.test_serve16
```

Testy otwierają rzeczywiste gniazda na `127.0.0.1` z portem przydzielanym przez system i generują własny token. Obejmują m.in. niezależnego klienta, zgodność z CLI, zakresy ujemne, brak uprawnień, zmienione pliki, rozbieżność modeli, wielkość danych, przerwany odczyt i zajęty serwer.
