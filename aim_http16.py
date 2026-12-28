"""AIM 16. Direct, bounded HTTPS GET for public JSON endpoints only."""
from http.client import HTTPException, HTTPResponse
from io import BufferedReader, RawIOBase
from ipaddress import ip_address, ip_network
import json
from queue import Empty, Queue
import re
import socket
import ssl
from threading import BoundedSemaphore, Thread
from time import monotonic
from urllib.parse import unquote_plus


# No URL cache, proxy support, cookies, ambient credentials or automatic redirects.
_URL = re.compile(r"https://([a-z0-9.-]{1,253})(?::443)?"
                  r"((?:/[a-z0-9._~!$&'()*+,;=:@%/-]*)?(?:\?[a-z0-9._~!$&'()*+,;=:@%/?-]*)?)",
                  re.I | re.ASCII)
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_JSON = re.compile(r'application/(?:[a-z0-9][a-z0-9!#$&^_.+-]{0,100}\+)?json'
                   r'(?:\s*;\s*odata\.metadata=(?:minimal|none|full))?'
                   r'(?:\s*;\s*charset\s*=\s*(?:"utf-?8"|utf-?8))?\s*;?', re.I | re.ASCII)
_RESERVED = {"localhost", "local", "lan", "localdomain", "internal", "intranet", "home", "corp", "onion", "arpa"}
_SECRET = {"key", "apikey", "xapikey", "authorization", "password", "passwd", "pwd", "cookie",
           "appid", "apikeyid", "passcode", "jwt", "bearer", "accesskeyid", "appkey", "authkey", "subscriptionkey", "licensekey",
           "secret", "auth", "signature", "sig", "credential", "token", "accesskey", "session", "sessionid"}
# Older ipaddress versions differ for some special-use and transition blocks.
_SPECIAL4 = tuple(map(ip_network, ("192.0.0.0/24", "192.88.99.0/24")))
_UNICAST6 = ip_network("2000::/3")
_SPECIAL6 = tuple(map(ip_network, ("2001::/23", "2001:db8::/32", "2002::/16", "3fff::/20")))
_LOOKUPS = BoundedSemaphore(8)


def _target(url):
    m = _URL.fullmatch(url) if isinstance(url,str) and len(url) <= 8192 else None
    if not m:
        raise ValueError("Podaj publiczny URL HTTPS bez danych logowania i fragmentu, na porcie 443.")
    host, target = m[1].lower(), m[2]
    labels = host.split(".")
    if (len(labels) < 2 or not all(_LABEL.fullmatch(s) for s in labels)
            or not re.fullmatch(r"[a-z]{2,63}|xn--[a-z0-9-]+", labels[-1])
            or labels[-1] in _RESERVED or labels[0] == "localhost"):
        raise ValueError("Wymagana publiczna nazwa hosta DNS bez adresu IP.")
    if re.search(r"%(?![a-fA-F0-9]{2})|%(?:0.|1.|7[fF])", target):
        raise ValueError("Niepoprawne kodowanie parametrów URL.")
    for pair in re.split("[&;]", target.partition("?")[2]):
        key = unquote_plus(pair.partition("=")[0])
        key = re.sub("[^a-z0-9]", "", key.lower())
        if key in _SECRET or key.endswith(("token","secret","apikey","signature","credential","password")):
            raise ValueError("Użyj publicznego API bez kluczy i danych logowania.")
    return host, target if target.startswith("/") else "/"+target


def validate_url(url: str) -> None:
    """Validate the URL without DNS. fetch checks every resolved address before connecting."""
    _target(url)


def _public(family, address):
    if "%" in address:
        return False
    ip = ip_address(address)
    if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local:
        return False
    if family == socket.AF_INET and ip.version == 4:
        return all(ip not in block for block in _SPECIAL4)
    if family == socket.AF_INET6 and ip.version == 6:
        return ip in _UNICAST6 and all(ip not in block for block in _SPECIAL6)
    return False


def _resolve(host):
    answers = socket.getaddrinfo(host,443,type=socket.SOCK_STREAM,proto=socket.IPPROTO_TCP)
    validated = []
    for family, _, _, _, addr in answers:
        if not _public(family,addr[0]) or addr[1]!=443 or (len(addr)>2 and any(addr[2:])):
            raise ValueError("DNS zwrócił adres spoza publicznej sieci. Połączenie zatrzymano.")
        # Pass canonical numeric literals to socket.connect, never a hostname from the resolver.
        endpoint = (family, (str(ip_address(addr[0])),443))
        if endpoint not in validated:
            validated.append(endpoint)
    if not validated:
        raise ValueError("Nie znaleziono publicznego adresu hosta.")
    return validated[:8]


def _remaining(deadline):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _lookup(host,deadline):
    # getaddrinfo has no portable cancellation. The worker never opens a connection.
    if not _LOOKUPS.acquire(blocking=False):
        raise ValueError("Zbyt wiele trwających zapytań DNS. Spróbuj ponownie później.")
    result = Queue(maxsize=1)

    def work():
        try:
            result.put(_resolve(host))
        except (ValueError,OSError) as exc:
            result.put(exc)
        finally:
            _LOOKUPS.release()

    try:
        Thread(target=work,daemon=True).start()
    except RuntimeError:
        _LOOKUPS.release()
        raise ValueError("Nie można rozpocząć zapytania DNS.") from None
    try:
        value = result.get(timeout=_remaining(deadline))
    except Empty:
        raise TimeoutError from None
    if isinstance(value,Exception):
        raise value
    return value


class _Reader(RawIOBase):
    """Bound the whole HTTP stream including headers, chunk framing and trailers."""
    def __init__(self, sock, deadline, max_bytes):
        self.sock, self.deadline = sock, deadline
        self.left = max_bytes + 32768

    def makefile(self, mode):
        return BufferedReader(self)

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.left <= 0:
            raise ValueError("Za duży narzut nagłówków lub kodowania HTTP.")
        self.sock.settimeout(_remaining(self.deadline))
        size = self.sock.recv_into(memoryview(buffer)[:self.left])
        self.left -= size
        return size


def _one(response,name):
    values = response.headers.get_all(name, [])
    if len(values)>1:
        raise ValueError("Wieloznaczne nagłówki odpowiedzi HTTP.")
    return values[0].strip().lower() if values else None


def _invalid_constant(_):
    raise ValueError("Oczekiwano poprawnego JSON w UTF-8.")


def _chunks(stream, limit):
    """http.client tolerates broken or absent CRLF delimiters. Require complete frames."""
    data = bytearray()
    while True:
        line = stream.readline(4097)
        if len(line)>4096 or not re.fullmatch(rb"[0-9a-fA-F]{1,16}(?:;[\t -~]+)?\r\n",line):
            raise ValueError("Niepoprawny rozmiar porcji HTTP.")
        size = int(line.partition(b";")[0],16)
        if not size:
            if stream.readline(3) != b"\r\n":
                raise ValueError("Brak końca odpowiedzi HTTP lub niedozwolone nagłówki po treści.")
            return bytes(data)
        if len(data)+size>limit:
            raise ValueError("Przekroczony limit odpowiedzi.")
        block = stream.read(size+2)
        if len(block)!=size+2 or not block.endswith(b"\r\n"):
            raise ValueError("Niepełna lub błędnie zakończona porcja HTTP.")
        data.extend(block[:-2])


def _receive(sock,deadline,limit):
    with HTTPResponse(_Reader(sock,deadline,limit),method="GET") as response:
        response.begin()
        if response.status != 200:
            raise ValueError(f"Oczekiwano HTTP 200, otrzymano {response.status}. Przekierowania są wyłączone.")
        if response.headers.defects or any(
                not re.fullmatch(r"[a-zA-Z0-9!#$%&'*+.^_|~-]+", key)
                or re.search(r"[\x00-\x08\x0a-\x1f\x7f]",value)
                for key,value in response.headers.raw_items()):
            raise ValueError("Niepoprawna struktura nagłówków HTTP.")
        if not _JSON.fullmatch(_one(response,"Content-Type") or ""):
            raise ValueError("Wymagana odpowiedź application/json lub application/*+json w UTF-8.")
        if _one(response,"Content-Encoding") not in (None,"identity"):
            raise ValueError("Odpowiedź nie może być skompresowana.")
        encoding, length = _one(response,"Transfer-Encoding"), _one(response,"Content-Length")
        if (encoding not in (None,"chunked") or _one(response,"Trailer") is not None
                or (encoding and (length is not None or not response.chunked))):
            raise ValueError("Nieobsługiwane lub niejednoznaczne kodowanie HTTP.")
        if length is not None:
            if not re.fullmatch(r"[0-9]{1,15}",length) or int(length)>limit:
                raise ValueError("Błędna długość lub przekroczony limit odpowiedzi.")
        raw = _chunks(response.fp,limit) if response.chunked else response.read(limit+1)
        if len(raw)>limit or (length is not None and len(raw)!=int(length)):
            raise ValueError("Przekroczony limit lub niepełna odpowiedź.")
    try:
        root = json.loads(raw.decode("utf8"),parse_constant=_invalid_constant,parse_float=str,parse_int=str)
        if not isinstance(root, (dict, list)):
            raise ValueError("Oczekiwano obiektu albo tablicy.")
    except (ValueError,RecursionError):
        raise ValueError("Oczekiwano poprawnego JSON w UTF-8.") from None
    _remaining(deadline)
    return raw


def fetch(url: str, *, timeout=10.0, max_bytes=65536) -> bytes:
    """Return original public JSON bytes. Redirects and credentials are unsupported."""
    if type(timeout) not in (int,float) or not 0 < timeout <= 60:
        raise ValueError("Wybierz limit czasu powyżej zera i do 60 sekund.")
    if type(max_bytes) is not int or not 1 <= max_bytes <= 1024**2:
        raise ValueError("Wybierz limit odpowiedzi od 1 B do 1 MiB.")
    host, target = _target(url)
    request = (f"GET {target} HTTP/1.1\r\nHost: {host}\r\nAccept: application/json, application/*+json\r\n"
               "Accept-Encoding: identity\r\nConnection: close\r\n\r\n").encode("ascii")
    deadline = monotonic()+timeout
    try:
        endpoints = _lookup(host,deadline)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_default_certs()
        for i,(family,address) in enumerate(endpoints):
            with socket.socket(family,socket.SOCK_STREAM,socket.IPPROTO_TCP) as sock:
                left = _remaining(deadline)
                sock.settimeout(min(left,max(.25,left/(len(endpoints)-i))))
                try:
                    sock.connect(address)
                except OSError:
                    if i+1 == len(endpoints):
                        raise
                    continue
                sock.settimeout(_remaining(deadline))
                with context.wrap_socket(sock,server_hostname=host) as tls:
                    tls.settimeout(_remaining(deadline))
                    tls.sendall(request)
                    return _receive(tls,deadline,max_bytes)
    except TimeoutError:
        raise ValueError("Przekroczono limit czasu pobierania JSON.") from None
    except (OSError,HTTPException,OverflowError):
        raise ValueError("Nie udało się pobrać publicznej odpowiedzi HTTPS. Sprawdź DNS, TLS i serwer.") from None
    raise ValueError("Brak dostępnego adresu publicznego.")
