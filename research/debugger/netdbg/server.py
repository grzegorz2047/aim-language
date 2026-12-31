"""Lokalna strona. Tylko biblioteka standardowa, tylko ten komputer, bez połączeń z siecią."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path
import threading


WEB = Path(__file__).resolve().parents[1] / "web"
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
CALLS = ("info", "run", "stop", "watch", "here", "trail", "why", "verify", "compare", "weights", "heads",
         "findings", "load_findings", "aim", "map_start", "map_status", "map_stop", "ab_start")
QUICK = ("map_status", "map_stop")  # Nie czekają na inne obliczenia.
PORT = 8791
MAX_BODY = 8 * 1024 * 1024


def make_server(session, port=PORT):
    lock = threading.Lock()  # Obliczenia po kolei. NumPy i tak używa wszystkich rdzeni.

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, kind, data):
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(data)

        def reply(self, status, value):
            self.send(status, "application/json", json.dumps(value, ensure_ascii=False, allow_nan=False).encode())

        def local(self):
            """Obca strona otwarta w przeglądarce nie może wywoływać debuggera."""
            port = self.server.server_address[1]
            ok = self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")
            if not ok:
                self.reply(403, {"error": "Ten adres nie jest lokalny."})
            return ok

        def do_GET(self):
            if self.local():
                name, kind = FILES.get(self.path.split("?")[0], (None, None))
                if name is None:
                    return self.reply(404, {"error": "Nie ma takiej strony."})
                self.send(200, kind, (WEB / name).read_bytes())

        def do_POST(self):
            if not self.local():
                return
            size = int(self.headers.get("Content-Length") or 0)
            if self.headers.get("Content-Type") != "application/json" or not 0 <= size <= MAX_BODY:
                self.close_connection = True
                return self.reply(400, {"error": "Oczekiwano krótkiego zapytania JSON."})
            body = self.rfile.read(size)
            name = self.path.removeprefix("/api/")
            if name not in CALLS:
                return self.reply(404, {"error": f"Nie ma polecenia {name!r}."})
            try:
                args = json.loads(body or b"{}")
                call = getattr(session, name)
                try:
                    inspect.signature(call).bind(**args)
                except TypeError as err:
                    raise ValueError(f"Niepoprawne pola zapytania {name}: {err}.") from None
                with contextlib.nullcontext() if name in QUICK else lock:
                    result = call(**args)
            except ValueError as err:
                return self.reply(400, {"error": str(err)})
            except ImportError as err:
                return self.reply(400, {"error": f"Brakuje biblioteki {err.name}. Zainstaluj ją: pip install {err.name}."})
            except Exception as err:  # Błąd programu. Pokaż go zamiast zrywać połączenie.
                self.log_error("%r", err)
                return self.reply(500, {"error": f"Błąd debuggera: {type(err).__name__}: {err}"})
            self.reply(200, result)

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = os.name != "nt"  # Na Windows ta opcja wpuściłaby dwa programy na jeden port.

    server = Server(("127.0.0.1", port), Handler)
    return server
