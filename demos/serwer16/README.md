# Licznik • AIM przez lokalne HTTP

Uruchom w głównym katalogu repozytorium z zainstalowanymi zależnościami AIM.

```sh
python aim.py serve --config demos/serwer16/aim-server.json --check-config
python demos/serwer16/demo.py
```

Pierwsze polecenie sprawdza [konfigurację](aim-server.json), kompilację i wagi bez otwierania portu. Drugie uruchamia lokalny serwer i [klienta](client.py) ze wspólnym losowym tokenem, po czym zamyka usługę. [Program AIM](licznik.aim) odejmuje 1 234 000 Wh od 1 234 567 Wh. Oczekiwany wynik to **Zużycie 567 Wh**. Serwer porównuje wyniki modeli [ONNX](licznik.onnx) oraz [SafeTensors](licznik.safetensors).

## Własne odczyty

Dla usługi uruchomionej na dłużej [instrukcja PowerShell](../../docs/serwer-16.md#powershell) i [instrukcja Bash](../../docs/serwer-16.md#bash) pokazują, jak ustawić losowy `AIM_SERVER_TOKEN` w środowisku obu procesów, uruchomić serwer i zakończyć pracę. Nie umieszczaj tokenu w plikach.

```sh
python aim.py serve --config demos/serwer16/aim-server.json
```

Po uruchomieniu serwera użyj klienta z tym samym tokenem w środowisku. Przykład wymaga `127.0.0.1:8765`. `localhost` w nagłówku Host zwraca 403. Gdy zmienisz port, podaj klientowi `--port NUMER`.

```sh
python demos/serwer16/client.py --health
python demos/serwer16/client.py --schema
python demos/serwer16/client.py --poprzedni 120 --obecny 123 --unit kWh
python demos/serwer16/client.py --poprzedni 50 --obecny 40
```

Dla 120 i 123 kWh wynik wyniesie 3000 Wh. Spadek odczytu spowoduje odmowę modelu. Przed kolejną próbą sprawdź kolejność pomiarów i stan urządzenia. [Pełna umowa HTTP i ograniczenia](../../docs/serwer-16.md#umowa-http) opisują jednostki, zakresy, błędy oraz dodawanie własnego rekordu.
