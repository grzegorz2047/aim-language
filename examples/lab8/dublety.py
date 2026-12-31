"""Dublety. Porównanie małych reprezentacji zdjęć i przegląd znalezionych par."""
from dataclasses import dataclass, field
import heapq
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
LIMIT = 2000
SHOW = 1000
BLOCK = 4096
MAX_EDGE = 2200
TYPES = {".png", ".jpeg", ".jpg", ".bmp"}
GRADES = ("Pomiń", "Podobna para", "Zgodna miniatura")
DECISIONS = ("Do sprawdzenia", "To samo zdjęcie", "Różne zdjęcia", "Nie wiem")


def root_imports():
    project = str(HERE.parents[1])
    if project not in sys.path:
        sys.path.insert(0, project)


def grid(image, edge=8):
    """Przypisz każdy piksel do jednego z pól. Uśrednij RGB."""
    if (edge not in (8, 32) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3
            or not image.size or max(image.shape[:2]) > MAX_EDGE):
        raise ValueError("Potrzebny jest obraz RGB do 2200 pikseli na bok.")
    for axis in (0, 1):
        size = image.shape[axis]
        if size < edge:
            image = np.take(image, np.arange(edge)*size//edge, axis=axis)
    y, x = [np.arange(edge+1)*n//edge for n in image.shape[:2]]
    sums = np.add.reduceat(image, x[:-1], axis=1, dtype=np.uint32)
    sums = np.add.reduceat(sums, y[:-1], axis=0, dtype=np.uint32)
    areas = np.diff(y)[:, None, None]*np.diff(x)[None, :, None]
    return ((sums+areas//2)//areas).astype(np.uint8)


def descriptors(grids):
    """Jeden wiersz ma cztery płaszczyzny po 64 bajty, w tym jasność względną."""
    if grids.dtype != np.uint8 or grids.ndim != 4 or grids.shape[1:] != (8, 8, 3):
        raise ValueError("Oczekiwano tablicy RGB[N,8,8,3].")
    rgb = grids.reshape(len(grids), 64, 3).transpose(0, 2, 1)
    r, g, b = rgb.astype(np.int16).transpose(1, 0, 2)
    light = (r + 2*g + b + 2)//4
    center = (light.sum(axis=1, keepdims=True)+32)//64
    contrast = np.clip(light-center+128, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.concatenate((contrast[:, None], rgb), axis=1).reshape(len(grids), 256))


def residual(left, right):
    delta = (np.maximum(left, right) - np.minimum(left, right)).reshape(-1, 4, 64)
    values = np.column_stack((delta[:, 0], np.maximum.reduce(delta[:, 1:], axis=1)))
    return np.minimum(values, 63)


def pack(data, pairs):
    return residual(data[pairs[:, 0]], data[pairs[:, 1]])


def pair_count(a, b=None):
    if (type(a) is not int or a < 0 or (b is not None and (type(b) is not int or b < 0))
            or a + (b or 0) > LIMIT):
        raise ValueError("Łącznie można porównać do 2000 zdjęć.")
    return a*(a-1)//2 if b is None else a*b


def pair_blocks(a, b=None, limit=BLOCK):
    """Jedna kolekcja daje pary i<j, dwie dają tylko i z A oraz j z B."""
    pair_count(a, b)
    if type(limit) is not int or not 1 <= limit <= BLOCK:
        raise ValueError("Porcja musi mieć od 1 do 4096 par.")
    block = np.empty((limit, 2), np.uint32)
    used = 0
    for i in range(a):
        j = i+1 if b is None else a
        stop = a if b is None else a+b
        while j < stop:
            n = min(stop-j, limit-used)
            block[used:used+n, 0] = i
            block[used:used+n, 1] = np.arange(j, j+n)
            used += n
            j += n
            if used == limit:
                yield block
                block = np.empty_like(block)
                used = 0
    if used:
        yield block[:used]


class Engine:
    """Graf z decyzją jest wspólny dla obu wariantów przygotowania danych."""
    def __init__(self, path=HERE / "pairs.onnx", packer=pack):
        root_imports()
        from aim_lang.frames.program import FrameProgram

        self.program = FrameProgram.open(path)
        if self.program.width != 128 or self.program.spec["output"] != 1:
            raise ValueError("Wybierz pairs.onnx lub pairs.safetensors.")
        self.pack = packer

    def classify(self, inputs):
        output, length, status = self.program.run(inputs)
        if np.any(status) or np.any(length != 1) or np.any(output > 2):
            raise ValueError("Niepoprawna para lub błąd programu AIM.")
        return output[:, 0]


@dataclass
class Photo:
    name: str
    side: str
    width: int
    height: int
    size: int
    grid: np.ndarray
    path: Path | None = None
    stamp: int = 0
    demo: np.ndarray | None = None
    detail: np.ndarray | None = None

    def load(self):
        if self.path is None:
            return self.demo
        state = self.path.stat()
        if self.size != state.st_size or self.stamp != state.st_mtime_ns:
            raise ValueError("Zdjęcie zmieniło się od skanowania. Wczytaj folder ponownie.")
        return decode(self.path)


@dataclass
class Match:
    a: int
    b: int
    grade: int
    cost: int
    choice: int = 0
    peak: int = 255
    average: float = 255.
    tint: int = 255
    flat: bool = True

    def inspect(self, left, right):
        """Detale po kompensacji przesunięcia kolorów, na siatkach 32 × 32."""
        if left is None or right is None:
            return
        delta = left.astype(np.int16) - right
        offset = np.rint(np.median(delta, axis=(0, 1))).astype(np.int16)
        corrected = np.abs(delta-offset)
        self.peak = int(corrected.max())
        self.average = round(float(corrected.mean()), 2)
        self.tint = int(np.abs(offset).max())
        self.flat = bool(min(np.max(np.ptp(x, axis=(0,1))) for x in (left, right)) < 20)

    @property
    def close(self):
        return not self.flat and self.peak <= 32 and self.average <= 4 and self.tint <= 20

    @property
    def note(self):
        if self.flat:
            return "Mało szczegółów"
        if self.tint > 20:
            return "Zmiana barwy"
        return "Bliska para" if self.close else "Sprawdź detale"

    def choose(self, value):
        if type(value) is not int or not 0 <= value < len(DECISIONS):
            raise ValueError("Nieznany rodzaj decyzji.")
        self.choice = value


@dataclass
class Result:
    photos: list
    pairs: int
    detected: int
    matches: list
    skipped: list = field(default_factory=list)
    cross: bool = False

    def report(self):
        def info(i):
            p = self.photos[i]
            return dict(collection=p.side, name=p.name, width=p.width, height=p.height, bytes=p.size)

        return dict(version="aim.dublety/1", mode="A×B" if self.cross else "A",
                    photos=len(self.photos), pairs=self.pairs, detected=self.detected,
                    reported=len(self.matches), skipped=self.skipped,
                    matches=[dict(left=info(m.a), right=info(m.b), grade=GRADES[m.grade],
                                  distance=m.cost, detail=m.note, peak=m.peak, average=m.average,
                                  tint=m.tint, decision=DECISIONS[m.choice]) for m in self.matches])

    def restore(self, path):
        """Raport nie otwiera żadnych zdjęć. Wczytaj oceny tylko do zgodnej listy."""
        source = Path(path)
        if source.suffix.lower() != ".json":
            raise ValueError("Oceny można wczytać z pliku JSON.")
        with source.open("rb") as stream:
            raw = stream.read(16*1024*1024+1)
        if len(raw) > 16*1024*1024:
            raise ValueError("Lista przekracza 16 MiB.")
        try:
            submitted = json.loads(raw.decode("utf-8-sig"))
        except (ValueError, RecursionError):
            raise ValueError("Błędny plik JSON.") from None
        baseline = self.report()
        if (type(submitted) is not dict or type(submitted.get("matches")) is not list
                or len(submitted["matches"]) != len(self.matches)):
            raise ValueError("Nieprawidłowa liczba par.")
        decisions = []
        for saved, current in zip(submitted["matches"], baseline["matches"]):
            if type(saved) is not dict or saved.get("decision") not in DECISIONS:
                raise ValueError("Nieznana ocena.")
            decisions.append(DECISIONS.index(saved["decision"]))
            saved["decision"] = current["decision"]
        if submitted != baseline:
            raise ValueError("Porównania nie odpowiadają bieżącej liście.")
        for item, choice in zip(self.matches, decisions):
            item.choose(choice)

    def save(self, path):
        target = Path(path)
        if target.suffix.lower() == ".html":
            payload = report_html(self)
        elif target.suffix.lower() == ".json":
            payload = json.dumps(self.report(), ensure_ascii=False, indent=2) + "\n"
        else:
            raise ValueError("Wybierz nowy plik .html lub .json.")
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)


def search(engine, left, right=None, progress=lambda *_: None, cancelled=lambda: False, keep=SHOW):
    count_a, count_b = len(left), None if right is None else len(right)
    total = pair_count(count_a, count_b)
    if total < 1:
        raise ValueError("Wybierz dwa czytelne obrazy w jednym folderze lub po jednym w dwóch.")
    if type(keep) is not int or not 1 <= keep <= SHOW:
        raise ValueError("Można pokazać od 1 do 1000 wyników.")
    photos = [*left, *(right or [])]
    data = descriptors(np.stack([p.grid for p in photos]))
    heap = []
    detected = processed = 0
    for pairs in pair_blocks(count_a, count_b, min(BLOCK, engine.program.limit)):
        if cancelled():
            raise InterruptedError("Przerwano porównywanie.")
        rows = engine.pack(data, pairs)
        grades = engine.classify(rows)
        hits = np.flatnonzero(grades)
        detected += len(hits)
        # Zostaw najsilniejsze wskazania. Koszt to suma ograniczonych różnic.
        if len(hits):
            costs = rows[hits].sum(axis=1, dtype=np.int32)
            if len(hits) > keep:
                top = np.argsort(costs, kind="stable")[:keep]
                hits, costs = hits[top], costs[top]
            for i, cost in zip(hits, costs):
                a, b = pairs[i]
                rank = (-int(cost), -int(a), -int(b), int(grades[i]))
                if len(heap) < keep:
                    heapq.heappush(heap, rank)
                elif rank > heap[0]:
                    heapq.heapreplace(heap, rank)
        processed += len(pairs)
        progress("Pary", processed, total)
    matches = [Match(-a, -b, k, -cost) for cost, a, b, k in sorted(heap, reverse=True)]
    for item in matches:
        item.inspect(photos[item.a].detail, photos[item.b].detail)
    return Result(photos, total, detected, matches, cross=right is not None)


def decode(path):
    root_imports()
    from examples.lab5.images import load_photo
    return load_photo(path)


def dimensions(path, preview):
    """Wymiary pliku PNG/BMP/JPEG sprzed pomniejszenia podglądu."""
    h, w = preview.shape[:2]
    with path.open("rb") as file:
        raw = file.read(26)
        if raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[12:16] == b"IHDR":
            return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
        if raw.startswith(b"BM") and int.from_bytes(raw[14:18], "little") >= 40:
            return (int.from_bytes(raw[18:22], "little"),
                    abs(int.from_bytes(raw[22:26], "little", signed=True)))
        if raw.startswith(b"\xff\xd8"):
            file.seek(2)
            for _ in range(512):
                marker = file.read(2)
                if len(marker) != 2 or marker[0] != 255 or marker[1] in (0xDA, 0xD9):
                    break
                size = int.from_bytes(file.read(2), "big")
                if size < 2:
                    break
                if marker[1] in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB):
                    buf = file.read(5)
                    a, b = int.from_bytes(buf[3:5], "big"), int.from_bytes(buf[1:3], "big")
                    if min(a, b) > 0:
                        return (b, a) if (a > b) != (w > h) else (a, b)
                    break
                file.seek(size-2, 1)
    return (w, h) if max(w, h) < MAX_EDGE else (0, 0)


def paths(folder, recursive, cancelled, budget):
    import os

    def stop(error):
        raise error

    def linked(p):
        return p.is_symlink() or getattr(p, "is_junction", lambda: False)()

    found = []
    for location, directories, files in os.walk(folder, followlinks=False, onerror=stop):
        if cancelled():
            raise InterruptedError("Przerwano odczyt folderu.")
        root = Path(location)
        directories[:] = sorted(d for d in directories if not linked(root / d)) if recursive else []
        for name in sorted(files):
            path = root / name
            if (path.suffix.lower() in TYPES and not linked(path) and path.is_file()):
                found.append(path)
                if len(found) > budget:
                    raise ValueError("Wybrano ponad 2000 zdjęć. Wskaż mniejszy folder lub wyłącz podfoldery.")
    return found


def scan(engine, left, right=None, recursive=False, progress=lambda *_: None, cancelled=lambda: False):
    if sys.platform != "win32":
        from importlib.util import find_spec
        if find_spec("PIL") is None:
            raise ValueError("Do zdjęć poza Windows zainstaluj Pillow poleceniem python -m pip install Pillow.")
    folders = [Path(left).resolve()]
    if right is not None:
        folders.append(Path(right).resolve())
        a, b = folders
        if a == b or (recursive and (a in b.parents or b in a.parents)):
            raise ValueError("Wybierz dwa różne foldery bez wspólnej zawartości.")
    if not all(p.is_dir() for p in folders):
        raise ValueError("Wskaż istniejące foldery.")
    data, groups, skipped = [], [], []
    for folder in folders:
        data.append(paths(folder, recursive, cancelled, LIMIT-sum(map(len, data))))
    total = sum(map(len, data))
    checked = 0
    for side, base, batch in zip("AB", folders, data):
        group = []
        for path in batch:
            if cancelled():
                raise InterruptedError("Przerwano wczytywanie zdjęć.")
            name = path.relative_to(base).as_posix()
            try:
                state = path.stat()
                image = decode(path)
                w, h = dimensions(path, image)
                group.append(Photo(name, side, w, h, state.st_size, grid(image), path, state.st_mtime_ns,
                                   detail=grid(image, 32)))
            except (ValueError, OSError):
                skipped.append(dict(collection=side, name=name))
            checked += 1
            if checked == total or checked % 5 == 0:
                progress("Zdjęcia", checked, total)
        groups.append(group)
    if any(not items for items in groups) or sum(map(len, groups)) < 2:
        raise ValueError(f"Za mało czytelnych zdjęć. Pliki JPG, PNG i BMP. Pominięto {len(skipped)}.")
    result = search(engine, *groups, progress=progress, cancelled=cancelled)
    result.skipped = skipped
    return result


def report_html(data):
    """Samodzielny raport. Wyłącznie tekst i CSS, bez zdjęć, skryptów i ścieżek bezwzględnych."""
    from html import escape

    def picture(item):
        size = f"{item.width} × {item.height} px · " if item.width else ""
        return (f'<b>{escape(item.side)}</b> {escape(item.name)}'
                f'<small>{size}{item.size:,} B</small>')

    reviewed = sum(m.choice != 0 for m in data.matches)
    mode = "Między folderami A i B" if data.cross else "Jeden folder"
    result = [f"""<!doctype html><html lang="pl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dublety · Lista porównań</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:24px;max-width:1050px;background:#f3f5f7;
font:16px/1.45 system-ui,sans-serif;color:#18283a}}
header{{background:#18283a;color:white;padding:22px}}h1{{font-size:27px;margin:6px 0}}
header span{{color:#99ebce;letter-spacing:1px}}header p{{margin:5px 0 0}}
main{{background:white;padding:22px}}main>p{{margin:0 0 16px}}table{{border-collapse:collapse;
width:100%;font-size:14px;text-align:left}}td,th{{vertical-align:top;padding:12px 8px;
overflow-wrap:anywhere;border-bottom:1px solid #cdd8dd}}th{{background:#eef1f5}}
td:nth-child(2),td:nth-child(3){{width:25%}}b{{color:#006c60}}small{{display:block;color:#546476}}
footer{{padding:14px 0;color:#435468;font-size:14px}}
@media(max-width:680px){{body{{padding:6px}}main{{padding:10px}}thead{{display:none}}
td{{display:block;width:100%!important;padding:6px 0;border:none}}tr{{display:block;
border-bottom:2px solid #bacbd5;margin-bottom:12px}}}}
@media print{{body{{background:white;padding:0}}header{{background:white;color:black;padding:0}}
header span{{color:black}}main{{padding:12px 0}}tr{{break-inside:avoid}}table{{font-size:10pt}}}}
</style><body><header><span>DUBLETY · AIM</span><h1>{mode}</h1>
<p>Zdjęcia {len(data.photos)} · Porównania {data.pairs} · Wskazania {data.detected} ·
Na liście {len(data.matches)} · Oceniono {reviewed}</p></header><main>
<p>To lista do sprawdzenia. Oceny dotyczą wskazanych par. Program nie usuwa zdjęć.</p>"""]
    if data.detected > len(data.matches):
        result.append(f"<p>Pokazano {len(data.matches)} par o najmniejszej sumie różnic.</p>")
    if not data.matches:
        result.append("<p>Brak wskazań. Program mógł pominąć zdjęcia po dużych zmianach.</p>")
    else:
        result.append("<table><thead><tr><th>Nr</th><th>Pierwszy obraz</th><th>Drugi obraz</th>"
                      "<th>Podpowiedź</th><th>Twoja ocena</th></tr></thead><tbody>")
        for i, m in enumerate(data.matches, 1):
            result.append(f"<tr><td>{i}</td><td>{picture(data.photos[m.a])}</td>"
                          f"<td>{picture(data.photos[m.b])}</td><td>{m.note}"
                          f"<small>AIM · {GRADES[m.grade]}</small></td>"
                          f"<td><strong>{DECISIONS[m.choice]}</strong></td></tr>")
        result.append("</tbody></table>")
    if data.skipped:
        result.append(f"<h2>Pominięte pliki ({len(data.skipped)})</h2><ul>")
        for item in data.skipped:
            result.append(f"<li>{escape(item['collection'])} · {escape(item['name'])}</li>")
        result.append("</ul>")
    result.append("</main><footer>Podobna lub zgodna miniatura nie gwarantuje identyczności plików. "
                  "Zanim przekażesz listę dalej, sprawdź nazwy plików i folderów.</footer></body></html>")
    return "".join(result)
