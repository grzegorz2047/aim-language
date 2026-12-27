"""Przygotowanie obserwacji, wykonanie modelu AIM i eksport wzoru."""
from base64 import b64decode, b64encode
from html import escape
import json
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import zlib

import numpy as np
import onnxruntime as ort

if __package__:
    from .palette import RGB, SWATCHES, SYMBOLS
else:
    from palette import RGB, SWATCHES, SYMBOLS


HERE = Path(__file__).resolve().parent
ALL = (True,) * len(SWATCHES)
LIMIT = 160
EDGES = (24, 40, 56, 72, 96, 120, LIMIT)
PROJECT_BYTES = 512 * 1024
PROJECT_FORMAT = "aim.mozaika/1"
PALETTE = [code for _, code in SWATCHES]


def _resize_axis(pixels, n, axis):
    """Przy zmniejszaniu każda próbka należy do dokładnie jednego pola."""
    size = pixels.shape[axis]
    if n >= size:
        return np.take(pixels, np.arange(n)*size//n, axis=axis)
    cuts = np.arange(n+1)*size//n
    sums = np.add.reduceat(pixels, cuts[:-1], axis=axis, dtype=np.float32)
    shape = [1, 1, 1]
    shape[axis] = n
    return sums / np.diff(cuts).reshape(shape)


def resize(rgb, edge):
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size
            or type(edge) is not int or edge < 1):
        raise ValueError("Potrzebny jest obraz RGB i dodatni wymiar.")
    h, w = rgb.shape[:2]
    width, height = (max(1, round(v*edge/max(h, w))) for v in (w, h))
    reduced = _resize_axis(_resize_axis(rgb, width, 1), height, 0)
    return np.rint(reduced).astype(np.uint8)


def records(rgb, level=0, allowed=ALL):
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size
            or max(rgb.shape[:2]) > LIMIT):
        raise ValueError("Podaj siatkę RGB o wymiarach od 1 do 160 pól.")
    if type(level) is not int or level not in (0, 1, 2):
        raise ValueError("Nasilenie przejść musi wynosić 0, 1 lub 2.")
    if len(allowed) != 24 or any(v not in (0, 1) for v in allowed) or not any(allowed):
        raise ValueError("Zaznacz przynajmniej jeden z 24 kolorów.")
    h, w = rgb.shape[:2]
    result = np.empty((h, w, 30), np.uint8)
    result[:, :, :3] = rgb
    result[:, :, 3] = np.arange(w)
    result[:, :, 4] = np.arange(h)[:, None]
    result[:, :, 5] = level
    result[:, :, 6:] = allowed
    return result.reshape(-1, 30)


class Matcher:
    """Program wybiera każdy kolor. Wspólna sesja dla kolejnych obrazów."""
    def __init__(self, path=HERE / "mosaic.onnx"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        raw = path if isinstance(path, bytes) else str(path)
        self.session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])

    def infer(self, rows):
        output, size, status = self.session.run(["output", "length", "status"], {"input": rows})
        if np.any(status) or np.any(size != output.shape[1]):
            raise ValueError("AIM odrzucił przynajmniej jedno pole.")
        if output.shape[1] == 2:
            digits = output - np.uint8(48)
            if np.any(digits > 9):
                raise ValueError("Niepoprawny tryb lub maska palety.")
            ids = digits[:, 0]*10 + digits[:, 1] - np.uint8(10)
        else:
            ids = output[:, 0]
        if np.any(ids >= len(SWATCHES)):
            raise ValueError("Niepoprawny tryb lub maska palety.")
        return ids

    def match(self, rgb, level=0, allowed=ALL):
        rows = records(rgb, level, allowed)
        return self.infer(rows).reshape(rgb.shape[:2])


def counts(ids):
    return np.bincount(ids.ravel(), minlength=len(SWATCHES))


def png(rgb):
    def part(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))

    h, w = rgb.shape[:2]
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in rgb)
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", header) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")


def preview(ids, scale=12):
    return png(RGB[ids.repeat(scale, axis=0).repeat(scale, axis=1)])


def sheet(ids, title):
    """Samodzielny dokument A4. Numery wierszy i kolumn zaczynają się od 1."""
    title = escape(title[:80])
    h, w = ids.shape
    blocks = [(x, y) for y in range(0, h, 24) for x in range(0, w, 24)]
    usage = counts(ids)
    image = b64encode(preview(ids, 4)).decode("ascii")
    parts = [f"""<!doctype html><html lang="pl"><meta charset="utf-8">
<title>{title} · Pracownia mozaiki</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#e8ebe6;color:#172e37;font:10pt/1.35 Arial,sans-serif}}
section{{margin:6mm auto;background:white;width:196mm;padding:9mm}}
h1,h2,p{{margin:0 0 3mm}}h1{{font-size:19pt;overflow-wrap:anywhere}}h2{{font-size:14pt}}
small{{font-size:9pt;letter-spacing:1px;color:#425962}}button{{float:right;padding:6pt 12pt;cursor:pointer}}
img{{display:block;max-height:73mm;max-width:100%;margin:4mm auto;image-rendering:pixelated}}
ul{{display:grid;grid-template-columns:1fr 1fr;gap:1mm 5mm;padding:0;list-style:none}}
li{{display:flex;align-items:center;gap:2mm;border-bottom:1px solid #d5dad6;padding:1mm 0}}
li b{{margin-left:auto}} i{{display:block;width:6mm;height:6mm;line-height:6mm;text-align:center;
font-weight:bold;font-style:normal;border:1px solid #88999d}}code{{font-size:8pt}}
table{{border-collapse:collapse;font:9pt/1 monospace;font-weight:bold;text-align:center;margin:5mm auto}}
td,th{{border:1px solid #98a2aa;width:6.7mm;height:6.7mm;padding:0}}
td:nth-child(6n+1){{border-right:2px solid #263948}}tr:nth-child(6n+1) td{{border-bottom:2px solid #263948}}
th{{font:8pt Arial}}footer{{border-top:1px solid #bcc6c2;padding-top:3mm}}
@page{{size:A4 portrait;margin:11mm}}
@media print{{body{{background:white}}section{{width:auto;padding:0;margin:0;break-after:page}}
section:last-child{{break-after:auto}}button{{display:none}}i{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}
td{{background:white!important;color:black!important}}}}
</style><body><section><button onclick="window.print()">Drukuj / PDF</button>
<small>PRACOWNIA MOZAIKI · AIM</small><h1>{title}</h1>
<p>Siatka {w} × {h} · Elementy {w*h} · Kolory {np.count_nonzero(usage)} · Arkusze wzoru {len(blocks)}</p>
<img alt="Podgląd mozaiki" src="data:image/png;base64,{image}">
<h2>Lista kolorów</h2><ul>"""]
    for k, (name, code) in enumerate(SWATCHES):
        if usage[k]:
            ink = "#fff" if np.dot(RGB[k], [.3, .6, .1]) < 134 else "#111"
            parts.append(f'<li><i style="background:#{code};color:{ink}">{SYMBOLS[k]}</i>'
                         f'{name} <code>#{code}</code><b>{usage[k]} szt.</b></li>')
    parts.append("</ul><footer>Kolory są poglądowe. Przed zakupem sprawdź próbki producenta. "
                 "Na wydruku rozróżniaj pola według symboli. Każde pole oznacza jeden element.</footer></section>")
    for index, (x, y) in enumerate(blocks, 1):
        region = ids[y:y+24, x:x+24]
        rows, cols = region.shape
        parts.append(f'<section><small>ARKUSZ {index} / {len(blocks)}</small>'
                     f'<h2>Kolumny {x+1}–{x+cols} · Wiersze {y+1}–{y+rows}</h2>'
                     '<p>Zacznij od lewego górnego rogu. Numery pól dotyczą całego wzoru.</p>'
                     '<table><tr><th></th>')
        parts.extend(f"<th>{col}</th>" for col in range(x+1, x+cols+1))
        parts.append("</tr>")
        for j, line in enumerate(region, y+1):
            parts.append(f"<tr><th>{j}</th>")
            parts.extend(f'<td style="background:#{SWATCHES[k][1]}3d">{SYMBOLS[k]}</td>' for k in line)
            parts.append("</tr>")
        parts.append("</table><footer>Pracownia mozaiki · AIM · Objaśnienie symboli na pierwszej stronie.</footer></section>")
    return "".join(parts) + "</body></html>"


class Project:
    """Wynik AIM i jawne korekty użytkownika. Jedno cofnięcie przywraca całą zmianę."""
    def __init__(self, model, image, edge=56, level=0, allowed=ALL, edits=None):
        self.model = model
        self.image = image
        self.history = []
        self._generate(edge, level, tuple(allowed), edits or {})

    def _generate(self, edge, level, allowed, edits):
        if type(edge) is not int or not 1 <= edge <= LIMIT:
            raise ValueError("Dłuższy bok musi mieć od 1 do 160 pól.")
        cells = resize(self.image, edge)
        original = self.model.match(cells, level, allowed)
        self.edge, self.level, self.allowed = edge, level, allowed
        self.original = original
        self.ids = original.copy()
        self.edits = {cell: k for cell, k in edits.items() if allowed[k]}
        for cell, k in self.edits.items():
            self.ids[cell] = k

    def state(self):
        return self.edge, self.level, self.allowed, self.edits.copy()

    def _remember(self):
        self.history.append(self.state())
        self.history = self.history[-32:]

    def configure(self, edge=None, level=None, allowed=None):
        edge = self.edge if edge is None else edge
        level = self.level if level is None else level
        allowed = self.allowed if allowed is None else tuple(allowed)
        if (edge, level, allowed) == (self.edge, self.level, self.allowed):
            return
        if not any(allowed):
            raise ValueError("Zostaw przynajmniej jeden kolor.")
        self._remember()
        self._generate(edge, level, allowed, {} if edge != self.edge else self.edits)

    def reduce(self, limit=8):
        usage = counts(self.ids)
        order = sorted((i for i in range(len(usage)) if usage[i]), key=lambda k: (-usage[k], k))
        self.configure(allowed=[i in order[:limit] for i in range(len(usage))])

    def correct(self, cell, color=None):
        y, x = cell
        h, w = self.ids.shape
        if not 0 <= y < h or not 0 <= x < w:
            raise ValueError("Pole poza granicami mozaiki.")
        if color is not None and (not 0 <= color < 24 or not self.allowed[color]):
            raise ValueError("Wybierz dostępny kolor.")
        value = self.original[cell] if color is None else color
        if value == self.ids[cell] and not (color is None and cell in self.edits):
            return
        self._remember()
        if value == self.original[cell]:
            self.edits.pop(cell, None)
        else:
            self.edits[cell] = value
        self.ids[cell] = value

    def undo(self):
        if self.history:
            self._generate(*self.history.pop())

    def save(self, path):
        """Zachowaj tylko uśrednione pola i ustawienia, bez pliku źródłowego."""
        target = Path(path)
        if target.suffix.lower() != ".mozaika" or self.edge not in EDGES:
            raise ValueError("Wybierz obsługiwany rozmiar i plik .mozaika.")
        cells = resize(self.image, self.edge)
        h, w = cells.shape[:2]
        doc = dict(format=PROJECT_FORMAT, width=w, height=h, level=self.level,
                   palette=PALETTE, allowed=list(map(int, self.allowed)),
                   rgb=b64encode(cells.tobytes()).decode("ascii"),
                   edits=[[int(r), int(c), int(v)] for (r, c), v in sorted(self.edits.items())])
        payload = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        if len(payload) > PROJECT_BYTES:
            raise ValueError("Projekt przekracza limit 512 KiB.")
        # Dopiero pełny zapis zastępuje wcześniejszą wersję projektu.
        tmp = NamedTemporaryFile(dir=target.parent, delete=False)
        temp_path = Path(tmp.name)
        try:
            with tmp:
                tmp.write(payload)
            temp_path.replace(target)
        finally:
            temp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, model, path):
        """Zweryfikuj cały dokument przed uruchomieniem grafu AIM."""
        source = Path(path)
        if source.suffix.lower() != ".mozaika" or not source.is_file():
            raise ValueError("Wybierz istniejący plik .mozaika.")
        with source.open("rb") as stream:
            payload = stream.read(PROJECT_BYTES + 1)
        if len(payload) > PROJECT_BYTES:
            raise ValueError("Projekt przekracza limit 512 KiB.")
        try:
            doc = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            raise ValueError("Nie można odczytać dokumentu projektu.") from None
        fields = {"format", "width", "height", "level", "palette", "allowed", "rgb", "edits"}
        if (type(doc) is not dict or set(doc) != fields or doc["format"] != PROJECT_FORMAT
                or doc["palette"] != PALETTE):
            raise ValueError("Nieobsługiwany format projektu lub inna paleta.")
        w, h, level = doc["width"], doc["height"], doc["level"]
        if (not all(type(n) is int and 1 <= n <= LIMIT for n in (w, h))
                or max(w, h) not in EDGES or type(level) is not int or level not in (0, 1, 2)):
            raise ValueError("Nieprawidłowe wymiary lub tryb przejść.")
        flags = doc["allowed"]
        if (type(flags) is not list or len(flags) != len(PALETTE)
                or not all(type(v) is int and v in (0, 1) for v in flags) or not any(flags)):
            raise ValueError("Niepoprawna lista dostępnych kolorów.")
        rgb = doc["rgb"]
        if type(rgb) is not str or len(rgb) != 4*w*h:
            raise ValueError("Nieprawidłowa długość danych RGB.")
        try:
            raw = b64decode(rgb, validate=True)
        except ValueError:
            raise ValueError("Nieprawidłowe kodowanie danych RGB.") from None
        if len(raw) != 3*w*h:
            raise ValueError("Nieprawidłowy rozmiar siatki RGB.")
        changes = doc["edits"]
        if type(changes) is not list or len(changes) > w*h:
            raise ValueError("Nieprawidłowa lista poprawek.")
        edits = {}
        for item in changes:
            if type(item) is not list or len(item) != 3 or not all(type(v) is int for v in item):
                raise ValueError("Nieprawidłowy zapis poprawki.")
            r, c, k = item
            if (not 0 <= r < h or not 0 <= c < w or (r, c) in edits
                    or not 0 <= k < len(flags) or not flags[k]):
                raise ValueError("Błędne pole lub niedostępny kolor w poprawkach.")
            edits[r, c] = k
        cells = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        return cls(model, cells, max(w, h), level, flags, edits)


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Powtórzone pole projektu.")
    return obj
