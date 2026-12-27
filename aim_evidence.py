"""Stable byte ranges for literal fields in a document. The application supplies the trust level."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re


@dataclass(frozen=True)
class Evidence:
    document: str
    revision: str
    field: str
    quote: str
    start: int
    end: int
    line: int
    page: int
    column: int
    origin: str
    format: str

    def export(self):
        return asdict(self)

    def verify(self, document, *, field, value):
        """Check the role and value, not just the presence of the same substring."""
        if field != self.field or str(value) != self.quote:
            raise ValueError("Inna rola lub wartość pola.")
        if document.name != self.document or document.revision != self.revision:
            raise ValueError("Źródło zmieniło się. Wczytaj pole ponownie.")
        if self.format == "tsv":
            current = document.tsv(field, self.line)
        elif self.format == "label":
            current = document.label(field)
        else:
            raise ValueError("Brak niezależnej reguły sprawdzenia roli.")
        if current != self:
            raise ValueError("Położenie lub pochodzenie nie odpowiada polu.")
        return True


class Document:
    def __init__(self, name, data, *, origin="external"):
        if not isinstance(name, str) or not name.strip() or origin not in ("external", "user", "profile"):
            raise ValueError("Wymagana nazwa i znane pochodzenie dokumentu.")
        self.name = name
        self.raw = data.encode() if isinstance(data, str) else bytes(data)
        self.text = self.raw.decode("utf8")
        self.revision = sha256(self.raw).hexdigest()
        self.origin = origin

    def capture(self, field, start, end, *, format="span"):
        """Convert source string offsets into an exact UTF-8 byte interval."""
        if not field or not 0 <= start < end <= len(self.text):
            raise ValueError("Niepoprawne pole lub zakres cytatu.")
        prefix = self.text[:start]
        a = len(prefix.encode())
        quote = self.text[start:end]
        b = a + len(quote.encode())
        return Evidence(self.name, self.revision, field, quote, a, b,
                        1 + len(re.findall(r"\r\n?|\n", prefix)), prefix.count("\f")+1,
                        start - max(prefix.rfind("\n"), prefix.rfind("\r"), prefix.rfind("\f")),
                        self.origin, format)

    def label(self, field):
        """The whole role must match the label to the left of ':' or '='."""
        regex = r"(?:^|[\n\r\f])[ \t\ufeff]*" + re.escape(field) + r"[ \t]*[:=][ \t]*([^\r\n\f]*)"
        matches = list(re.finditer(regex, self.text))
        if len(matches) != 1 or not matches[0][1].strip():
            raise ValueError(f"Pole {field!r} jest nieobecne, puste lub niejednoznaczne.")
        m = matches[0]
        return self.capture(field, m.start(1), m.start(1)+len(m[1].rstrip()), format="label")

    def tsv(self, field, line):
        rows = list(re.finditer(r"[^\r\n]*(?:\r\n?|\n|$)", self.text))
        headers = rows[0][0].lstrip("\ufeff").rstrip("\r\n").split("\t")
        if not field or headers.count(field) != 1 or len(headers) != len(set(headers)):
            raise ValueError("Brak kolumny lub niejednoznaczny nagłówek TSV.")
        if not 2 <= line <= len(rows) or not rows[line-1][0]:
            raise ValueError("Numer wiersza poza plikiem TSV.")
        row = rows[line-1]
        parts = row[0].rstrip("\r\n").split("\t")
        i = headers.index(field)
        if len(parts) != len(headers) or not parts[i].strip():
            raise ValueError("Puste pole lub niezgodna szerokość wiersza.")
        start = row.start() + sum(len(s)+1 for s in parts[:i])
        return self.capture(field, start, start + len(parts[i]), format="tsv")


def register(commands):
    p = commands.add_parser("evidence", help="Wskaż źródło pola w tekście lub TSV")
    p.add_argument("source", type=Path)
    p.add_argument("--field", required=True)
    p.add_argument("--row", type=int, help="Fizyczny wiersz TSV, nagłówek ma numer 1")
    p.add_argument("--verify", type=Path, help="Wcześniejszy wynik JSON")
    p.add_argument("--json", action="store_true")


def command(args):
    d = Document(args.source.name, args.source.read_bytes())
    proof = d.tsv(args.field, args.row) if args.row is not None else d.label(args.field)
    if args.verify:
        try:
            old = Evidence(**json.loads(args.verify.read_text("utf-8-sig")))
        except TypeError as error:
            raise ValueError("Niepoprawny opis pochodzenia.") from error
        old.verify(d, field=args.field, value=proof.quote)
        if old != proof:
            raise ValueError("Zmieniono wiersz lub sposób odczytu.")
    if args.json:
        print(json.dumps(proof.export(), ensure_ascii=False))
    else:
        print(f"{proof.field} = {proof.quote}\n{d.name} · strona {proof.page} · wiersz {proof.line} · "
              f"kolumna {proof.column} · bajty [{proof.start},{proof.end}) · {d.revision[:12]}")
