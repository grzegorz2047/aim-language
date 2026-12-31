"""Local inference only. One authenticated HTTP/1.1 request per loopback connection."""
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from http import HTTPStatus
import json
import os
from pathlib import Path
import re
import socket
import socketserver
from threading import BoundedSemaphore
from time import monotonic

import numpy as np

from aim_lang.records.extensions import compile_pair, source_kind
from aim_lang.records.source import tokens
from aim_lang.records.schema import Question, Schema
from aim_lang.frames.program import FrameProgram

HOST = "127.0.0.1"
MODEL_ID = r"[a-z][a-z0-9_-]{0,47}"
ROUTE = re.compile(r"/v1/models/(" + MODEL_ID + r")/(schema|run)")
HEAD_LIMIT = 8192
WEIGHT_LIMIT = 2 * 1024**2
TOKEN = re.compile(r"[A-Za-z0-9._~+/-]{32,256}")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _keys(data, *names):
    _require(isinstance(data, dict) and set(data) == set(names),
             "Wymagany dokładny zestaw pól " + ", ".join(names) + ".")


def _decode(raw):
    def pairs(items):
        data = dict(items)
        _require(len(data) == len(items), "Powtórzony klucz w JSON.")
        return data

    def reject(_):
        raise ValueError("Dozwolone są wyłącznie liczby całkowite.")

    try:
        return json.loads(raw.decode("utf8"), object_pairs_hook=pairs, parse_float=reject,
                          parse_constant=reject)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("Niepoprawny JSON UTF-8.") from None


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _read(path, limit):
    _require(not path.is_symlink() and path.is_file(), f"Wymagany zwykły plik {path.name}.")
    with path.open("rb") as stream:
        raw = stream.read(limit+1)
    _require(0 < len(raw) <= limit, f"Plik {path.name} jest pusty lub przekracza {limit} B.")
    return raw


@dataclass(frozen=True)
class Pinned:
    path: Path
    digest: str
    limit: int

    @classmethod
    def load(cls, path, limit=65536):
        raw = _read(path, limit)
        return cls(path, sha256(raw).hexdigest(), limit), raw

    def unchanged(self):
        try:
            return sha256(_read(self.path, self.limit)).hexdigest() == self.digest
        except (ValueError, OSError):
            return False


def _schema(source, folder, units, ranges):
    # Reject all dependency-bearing syntax before constructing Record, which may read files.
    _require(source_kind(source) == "record", "Serwer obsługuje tylko samodzielny record z frame.")
    depth = 0
    in_record = True
    for token, _ in tokens(source):
        if token=="{":
            depth += 1
        elif token=="}":
            depth -= 1
            if depth == 0:
                in_record = False
        elif in_record and depth == 1 and token == "in" and units:
            raise ValueError('Przy zakresach w record ustaw "units": {} w konfiguracji aim serve.')
        elif depth==0 and token in {"model", "adapter", "import", "action", "decide"}:
            raise ValueError("Serwer obsługuje tylko samodzielny record z frame, bez importów, decide i action.")
        _require(depth >= 0, "Błąd nawiasów programu.")
    _require(depth == 0, "Błąd nawiasów programu.")
    _require(isinstance(units, dict), "units wymaga mapy jednostek.")
    # Konfiguracja wymaga klucza units, ale pusta mapa nie dodaje jednostek do rekordu.
    schema = Schema(source, folder, units=units or None)
    _require(not any("scale" in m for m in schema.measures.values()),
             "aim serve obsługuje zakresy całkowite bez scale. Do pól ze skalą użyj aim run --values.")
    _require(not schema.action and len(schema.fields) <= 64, "Dozwolone do 64 pól zwykłego rekordu.")
    _keys(ranges, *schema.fields)
    for f in schema.layout:
        pair = ranges[f["name"]]
        _require(isinstance(pair, list) and len(pair) == 2 and
                 all(_integer(v, f["low"], f["high"]) for v in pair) and pair[0] <= pair[1],
                 f"Zakres pola {f['name']} nie pasuje do rekordu.")
        f["low"], f["high"] = pair
        for factor in f["units"].values():
            _require((pair[0]+factor-1)//factor <= pair[1]//factor,
                     "Przelicznik nie daje żadnej wartości w dozwolonym zakresie.")
    return schema


class ModelError(ValueError):
    """Failure of the two runtimes, distinct from rejection of a JSON record."""


class Refusal(ValueError):
    """The input is in range but the model gave no answer."""


class Model:
    def __init__(self, spec, folder):
        _keys(spec, "id", "source", "sha256", "units", "ranges", "example")
        name, filename = spec["id"], spec["source"]
        _require(isinstance(name, str) and re.fullmatch(MODEL_ID, name), "Niepoprawne id modelu.")
        _require(isinstance(filename, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}\.aim", filename)
                 and not re.fullmatch(r"(?i)(?:con|nul|prn|aux|com[0-9]|lpt[0-9])\.aim", filename),
                 "Podaj nazwę samodzielnego pliku .aim obok konfiguracji.")
        source_path = folder / filename
        source_file, raw = Pinned.load(source_path)
        self.files = [source_file]
        self.name = name
        source = raw.decode("utf-8-sig")
        self.schema = _schema(source, folder, spec["units"], spec["ranges"])
        self.description = self.schema.json_schema()
        self.description["x-aim-model"] = name
        self.description["x-aim-units"] = spec["units"]
        self.description["x-aim-sha256"] = spec["sha256"]
        _require(len(_json(self.description)) <= 65536, "Opis modelu przekracza 64 KiB.")
        formats = ("safetensors", "onnx")
        _keys(spec["sha256"], *formats)
        weights = []
        for fmt in formats:
            entry, data = Pinned.load(source_path.with_suffix("."+fmt), WEIGHT_LIMIT)
            _require(entry.digest == spec["sha256"][fmt], f"Niezgodny SHA-256 pliku {entry.path.name}.")
            self.files.append(entry)
            weights.append(data)
        # Do not let an untrusted graph reach a runtime merely because its hash was edited.
        _require(tuple(weights) == compile_pair(source, folder),
                 f"Wagi {name} nie są wynikiem kompilacji tego źródła. Sprawdź obie wersje.")
        self.backends = [FrameProgram(data, "."+fmt) for data, fmt in zip(weights, formats, strict=True)]
        self.run(spec["example"])  # startup parity check on an explicit record in project units

    def run(self, values):
        raw = self.schema.encode(values)
        batch = np.frombuffer(raw, np.uint8)[None]
        try:
            first, second = [m.run(batch) for m in self.backends]
        except ValueError as exc:
            raise ModelError("Błąd wykonania programu.") from exc
        if any(a.dtype != b.dtype or not np.array_equal(a,b) for a,b in zip(first,second,strict=True)):
            raise ModelError("Niezgodne porty SafeTensors i ONNX.")
        output, length, status = first
        if status[0] or not length[0]:
            raise Refusal("Program odmówił odpowiedzi dla tego rekordu.")
        return dict(row=0, status=0, bytes=output[0,:int(length[0])].tolist())


class Settings:
    def __init__(self, path):
        path = Path(path).absolute()
        self.file, raw = Pinned.load(path)
        c = _decode(raw.removeprefix(b"\xef\xbb\xbf"))
        _keys(c, "version", "host", "port", "bearer_env", "timeout", "max_bytes", "max_concurrent", "models")
        _require(_integer(c["version"],1,1) and c["host"] == HOST,
                 "Wymagany serwer w wersji 1 na 127.0.0.1.")
        _require(_integer(c["port"],0,0) or _integer(c["port"],1024,65535),
                 "Port musi wynosić 0 lub 1024–65535.")
        _require(_integer(c["timeout"],1,30) and _integer(c["max_bytes"],1,65536)
                 and _integer(c["max_concurrent"],1,16), "Sprawdź limity serwera.")
        _require(isinstance(c["bearer_env"],str) and re.fullmatch("[A-Z][A-Z0-9_]{0,63}",c["bearer_env"]),
                 "bearer_env wymaga nazwy zmiennej środowiskowej.")
        _require(isinstance(c["models"],list) and 1 <= len(c["models"]) <= 16, "Podaj od 1 do 16 modeli.")
        self.port, self.bearer_env = c["port"], c["bearer_env"]
        self.timeout, self.max_bytes = c["timeout"], c["max_bytes"]
        self.max_concurrent = c["max_concurrent"]
        self.models = {}
        for spec in c["models"]:
            model = Model(spec, path.parent)
            _require(model.name not in self.models, "Powtórzone id modelu.")
            _require(len(_json(spec["example"])) <= self.max_bytes, "Przykład przekracza limit żądania.")
            self.models[model.name] = model
        _require(self.unchanged(), "Zmieniono pliki w trakcie kontroli.")

    def unchanged(self, model=None):
        models = [model] if model is not None else self.models.values()
        return self.file.unchanged() and all(p.unchanged() for m in models for p in m.files)

    def report(self):
        return dict(ok=True, host=HOST, port=self.port, max_bytes=self.max_bytes,
                    max_concurrent=self.max_concurrent, timeout=self.timeout, bearer_env=self.bearer_env,
                    token_ready=bool(TOKEN.fullmatch(os.environ.get(self.bearer_env,""))),
                    models={name:m.description["x-aim-sha256"] for name,m in self.models.items()})


class Denied(Exception):
    def __init__(self, code, error, *, field=None, allow=None):
        self.code, self.allow = code, allow
        self.body = dict(error=error)
        if field is not None:
            self.body["field"] = field


def _check(ok, code, error):
    if not ok:
        raise Denied(code, error)


def _reply(sock, code, obj, *, allow=None):
    body = _json(obj)
    headers = (f"HTTP/1.1 {code} {HTTPStatus(code).phrase}\r\n"
               f"Content-Length: {len(body)}\r\nContent-Type: application/json; charset=utf-8\r\n"
               "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n")
    if code == 401:
        headers += 'WWW-Authenticate: Bearer realm="aim"\r\n'
    if allow is not None:
        headers += f"Allow: {allow}\r\n"
    try:
        sock.settimeout(1)
        sock.sendall((headers+"\r\n").encode("ascii")+body)
        if code >= 400:
            # A refusal can precede the request body (or even the headers for 429).
            # Half-close, then briefly drain pending bytes. Closing with unread data
            # can reset the connection before the client receives its error on Windows.
            sock.shutdown(socket.SHUT_WR)
            deadline = monotonic()+.05
            left = HEAD_LIMIT+65536
            while left:
                wait = deadline-monotonic()
                if wait <= 0:
                    break
                sock.settimeout(wait)
                chunk = sock.recv(left)
                if not chunk:
                    break
                left -= len(chunk)
    except OSError:
        pass


class Handler(socketserver.BaseRequestHandler):
    """Single HTTP/1.1 message. No default error pages, access logs or keep-alive."""
    def _recv(self, n):
        left = self.deadline - monotonic()
        if left <= 0:
            raise TimeoutError
        self.request.settimeout(left)
        data = self.request.recv(n)
        _check(data, 400, "incomplete_request")
        return data

    def _headers(self):
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            _check(len(buf) < HEAD_LIMIT, 431, "headers_too_large")
            buf.extend(self._recv(min(2048,HEAD_LIMIT-len(buf))))
        head, _, prefix = buf.partition(b"\r\n\r\n")
        lines = bytes(head).split(b"\r\n")
        _check(len(lines) <= 41, 431, "headers_too_large")
        request = re.fullmatch(rb"([A-Z]+) (/[!-~]*) HTTP/1\.1", lines[0])
        _check(request, 400, "bad_request")
        headers = {}
        for line in lines[1:]:
            m = re.fullmatch(rb"([a-zA-Z0-9-]+):[ \t]*([ -~]*)", line)
            _check(m, 400, "bad_header")
            key = m[1].lower().decode("ascii")
            _check(key not in headers, 400, "duplicate_header")
            headers[key] = m[2].strip()
        _check(headers.get("host") == self.server.host_header, 403, "host_forbidden")
        _check(not any(k in {"origin","referer","forwarded"} or
                       k.startswith(("sec-fetch-","x-forwarded-","proxy-")) for k in headers),
               403, "origin_forbidden")
        _check(compare_digest(headers.get("authorization",b""), self.server.authorization),
               401, "unauthorized")
        _check("expect" not in headers, 417, "expectation_failed")
        _check(not headers.keys() & {"transfer-encoding","content-encoding","upgrade","trailer"},
               400, "unsupported_framing")
        length = headers.get("content-length", b"0")
        _check(re.fullmatch(rb"0|[1-9][0-9]{0,15}",length), 400, "bad_length")
        return (request[1].decode("ascii"), request[2].decode("ascii"), headers, int(length), prefix)

    def _dispatch(self):
        cfg = self.server.settings
        self.deadline = monotonic()+cfg.timeout
        method, path, headers, n, body = self._headers()
        _check(n <= cfg.max_bytes, 413, "body_too_large")
        _check(len(body) <= n, 400, "bad_length")
        model, allowed = None, "GET"
        if path != "/v1/health":
            match = ROUTE.fullmatch(path)
            _check(match and match[1] in cfg.models, 404, "not_found")
            model = cfg.models[match[1]]
            if match[2]=="run":
                allowed = "POST"
        if method != allowed:
            raise Denied(405, "method_not_allowed", allow=allowed)
        if method=="GET":
            _check(not n, 400, "unexpected_body")
            _check(cfg.unchanged(model), 503, "files_changed")
            return model.description if model else dict(status="ok", models=len(cfg.models))
        _check("content-length" in headers, 411, "length_required")
        _check(re.fullmatch(rb'application/json(?: *; *charset *= *(?:utf-8|"utf-8"))?',
                            headers.get("content-type", b""), re.I), 415, "expected_json")
        while len(body)<n:
            body.extend(self._recv(n-len(body)+1))
        _check(len(body)==n, 400, "bad_length")
        _check(monotonic() <= self.deadline, 408, "timeout")
        try:
            record = _decode(body)
        except ValueError:
            raise Denied(400, "invalid_json") from None
        _check(cfg.unchanged(model), 503, "files_changed")
        try:
            result = model.run(record)
        except ModelError:
            raise Denied(503, "unavailable") from None
        except Refusal:
            raise Denied(422, "model_refusal") from None
        except Question as exc:
            raise Denied(422, "question", field=exc.field) from None
        except ValueError:
            raise Denied(422, "invalid_record") from None
        _check(cfg.unchanged(model), 503, "files_changed")
        return result

    def handle(self):
        try:
            result = self._dispatch()
        except Denied as exc:
            _reply(self.request, exc.code, exc.body, allow=exc.allow)
        except TimeoutError:
            _reply(self.request, 408, dict(error="timeout"))
        except OSError:
            return
        except Exception:
            # Do not expose paths, credentials, data, runtime details or tracebacks to clients.
            _reply(self.request, 503, dict(error="unavailable"))
        else:
            _reply(self.request, 200, result)


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, settings):
        token = os.environ.get(settings.bearer_env, "")
        _require(TOKEN.fullmatch(token),
                 f"Ustaw {settings.bearer_env} na losowy token o długości 32–256 znaków.")
        self.authorization = b"Bearer "+token.encode("ascii")
        self.settings = settings
        self.slots = BoundedSemaphore(settings.max_concurrent)
        super().__init__((HOST,settings.port),Handler)
        self.host_header = f"{HOST}:{self.server_address[1]}".encode("ascii")

    def server_bind(self):
        if hasattr(socket,"SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            _reply(request,429,dict(error="busy"))
            self.shutdown_request(request)
            return
        try:
            super().process_request(request,client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request,client_address)
        finally:
            self.slots.release()


def register(commands):
    p = commands.add_parser("serve", help="Lokalne obliczenia REST na sprawdzonej parze modeli")
    p.add_argument("--config", type=Path, required=True, help="Plik serwera JSON")
    p.add_argument("--check-config", action="store_true", help="Sprawdź konfigurację i obie wagi bez otwierania portu")
    p.add_argument("--json", action="store_true", help="Wynik --check-config w JSON")


def command(args):
    _require(not args.json or args.check_config, "Użyj --json razem z --check-config.")
    cfg = Settings(args.config)
    if args.check_config:
        report = cfg.report()
        if args.json:
            print(json.dumps(report,ensure_ascii=False))
        else:
            print(f"OK · liczba modeli {len(cfg.models)} · {HOST}:{cfg.port} · ONNX i SafeTensors")
            print(cfg.bearer_env, "ustawiony" if report["token_ready"] else "wymaga ustawienia przed startem")
        return 0
    with Server(cfg) as server:
        print(f"AIM REST · http://{server.host_header.decode()} · Ctrl+C kończy pracę", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
