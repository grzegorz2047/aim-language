"""Przykładowy lokalny klient licznika. Wystarczy standardowy Python."""
import argparse
from http.client import HTTPConnection, HTTPException
import json
import os
import re
import sys


def main():
    parser = argparse.ArgumentParser(description="Zużycie energii między odczytami licznika. Wynik w Wh.")
    parser.add_argument("--poprzedni", type=int)
    parser.add_argument("--obecny", type=int)
    parser.add_argument("--unit", choices=("Wh","kWh"),default="Wh")
    parser.add_argument("--port", type=int, default=8765)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--health", action="store_true",help="Sprawdź usługę bez wysyłania odczytów")
    mode.add_argument("--schema", action="store_true",help="Pokaż schemat licznika")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Podaj port 1024–65535.")
    token = os.environ.get("AIM_SERVER_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9._~+/-]{32,256}",token):
        parser.error("Ustaw AIM_SERVER_TOKEN w tej samej sesji co serwer.")
    if (args.poprzedni is None) != (args.obecny is None):
        parser.error("Podaj obydwa odczyty albo pomiń oba dla przykładu.")
    if (args.health or args.schema) and args.poprzedni is not None:
        parser.error("Pomiń odczyty podczas sprawdzania usługi lub schematu.")
    if args.poprzedni is None:
        args.poprzedni,args.obecny = (1234000,1234567) if args.unit=="Wh" else (1234,1235)
    headers = {"Authorization":"Bearer "+token}
    client = HTTPConnection("127.0.0.1", args.port, timeout=6)
    try:
        if args.health or args.schema:
            path = "/v1/health" if args.health else "/v1/models/licznik/schema"
            client.request("GET",path,headers=headers)
        else:
            body = json.dumps(dict(poprzedni=dict(value=args.poprzedni,unit=args.unit),
                                   obecny=dict(value=args.obecny,unit=args.unit))).encode()
            client.request("POST", "/v1/models/licznik/run", body, {**headers,"Content-Type":"application/json"})
        response = client.getresponse()
        data = json.loads(response.read(65537))
        if not isinstance(data,dict):
            raise ValueError("Niepoprawna odpowiedź usługi.")
        if response.status != 200:
            issue = {"question":"Sprawdź brakujące pola i jednostkę.",
                     "invalid_record":"Sprawdź zakres obu odczytów.",
                     "model_refusal":"Licznik wskazuje mniej niż poprzednio. Sprawdź kolejność lub wymianę urządzenia."}
            hint = {401:"Sprawdź token.", 422:issue.get(data.get("error"),"Sprawdź odczyty."),
                    429:"Serwer jest zajęty.", 503:"Sprawdź pliki serwera."}
            raise ValueError(f"HTTP {response.status}. "+hint.get(response.status, "Brak wyniku."))
        if args.health or args.schema:
            print(json.dumps(data,ensure_ascii=False,indent=2))
            return 0
        if (data.get("status") != 0 or not isinstance(data.get("bytes"), list)
                or not 1 <= len(data["bytes"]) <= 8 or
                not all(type(n) is int and 48 <= n <= 57 for n in data["bytes"])):
            raise ValueError("Niepoprawny wynik licznika.")
        print("Zużycie", int(bytes(data["bytes"])), "Wh")
        return 0
    except (OSError,HTTPException):
        print("Nie można połączyć się z lokalnym serwerem AIM.",file=sys.stderr)
    except ValueError as exc:
        print(str(exc),file=sys.stderr)
    finally:
        client.close()
    return 1


if __name__=="__main__":
    raise SystemExit(main())
