"""Przenośna karta drukarni. Wystarczą ticket.onnx, NumPy i ONNX Runtime."""

import argparse
from base64 import b64encode
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from pathlib import Path
import re
from struct import pack
import zlib

import numpy as np
import onnxruntime as ort


MODEL = Path(__file__).with_name("ticket.onnx")
PORTS = ("output", "length", "status", "path", "report", "image", "failed")
# Kolejność indeksów odpowiada load_chart.aim.
PALETTE = ("f6f7f5", "95a6a7", "d9e3df", "037c70", "344f9b",
           "c03c35", "172c35", "d19227", "037c70", "c03c35")


@dataclass(frozen=True)
class Order:
    number: str
    jobs: tuple[int, ...]
    deadline: int | None
    seed: int

    def record(self):
        if not isinstance(self.number, str) or not re.fullmatch(r"[0-9]{6}", self.number):
            raise ValueError("Numer zlecenia musi mieć sześć cyfr ASCII.")
        if not 1 <= len(self.jobs) <= 24 or any(type(t) is not int or not 1 <= t <= 255 for t in self.jobs):
            raise ValueError("Podaj 1…24 zadania po 1…255 minut.")
        if self.deadline is not None and (type(self.deadline) is not int or not 0 <= self.deadline < 65535):
            raise ValueError("Termin musi wynosić 0…65534 min.")
        if type(self.seed) is not int or not 0 <= self.seed <= 255:
            raise ValueError("Ziarno musi należeć do zakresu 0…255.")
        end = self.deadline if self.deadline is not None else 65535
        return np.array([*self.number.encode("ascii"), self.seed, len(self.jobs), *self.jobs,
                         *([0] * (24 - len(self.jobs))), end % 256, end // 256], np.uint8)


def chart_png(image):
    """Przepisz indeksy z modelu wprost do bezstratnego PNG z paletą."""
    if image.shape != (108, 192) or image.dtype != np.uint8 or image.max() >= len(PALETTE):
        raise ValueError("Błędny rozmiar lub indeks koloru w obrazie.")
    def chunk(tag, payload):
        return pack(">I", len(payload)) + tag + payload + pack(">I", zlib.crc32(tag + payload))
    rows = b"".join(b"\0" + row.tobytes() for row in image)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", pack(">IIBBBBB", 192, 108, 8, 3, 0, 0, 0))
            + chunk(b"PLTE", bytes.fromhex("".join(PALETTE)))
            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


def run(order, model=MODEL):
    data = order.record()
    if Path(model).suffix.lower() != ".onnx":
        raise ValueError("Opcja --model wymaga pliku .onnx.")
    raw = Path(model).read_bytes()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
        if tuple(x.name for x in session.get_outputs()) != PORTS:
            raise ValueError("Inna kolejność lub nazwy portów.")
        ports = session.run(None, {"input": data})
    except Exception as exc:
        raise ValueError(f"Nie można uruchomić karty zlecenia. {exc}") from exc
    return present(order, ports, sha256(raw).hexdigest()[:12])


def present(order, ports, digest):
    order.record()
    expected = [(np.uint8, (128,)), (np.int64, ()), (np.int64, ()), (np.int64, ()),
                (np.int64, (5,)), (np.uint8, (108, 192)), (np.int64, ())]
    if len(ports) != len(expected) or any(
            x.dtype != dtype or x.shape != shape for x, (dtype, shape) in zip(ports, expected)):
        raise ValueError("Niepoprawne typy lub rozmiary portów karty.")
    output, length, status, path, report, image, failed = ports
    verdict, mask, left, right, minutes = map(int, report)
    if status != 0:
        if verdict == 2:
            title = "Termin poza zasięgiem"
            text = "Nie można dotrzymać wskazanego terminu. Ustal późniejszy termin i sprawdź plan ponownie."
        elif verdict == 0:
            title = "Plan nierozstrzygnięty"
            text = "Sprawdź dane zlecenia i uruchom dokładne planowanie przed potwierdzeniem."
        else:
            title = "Brak potwierdzenia"
            text = "Sprawdź dane i wynik przetwarzania przed wydaniem karty."
        detail = f"Krok {int(failed)} · kod {int(status)}"
        return title, page(order, digest, text, title, detail, "", ok=False)
    if failed != 0 or verdict != 1 or path not in (1, 2):
        raise ValueError("Niespójny status planu, komunikatu lub obrazu.")
    loads = [sum(t for i, t in enumerate(order.jobs) if ((mask >> i) & 1) == bit) for bit in (1, 0)]
    if (not 0 <= mask < 1 << len(order.jobs) or [left, right] != loads or max(loads) != minutes
            or order.deadline is not None and minutes > order.deadline):
        raise ValueError("Przydział lub czasy nie odpowiadają zadaniom.")
    if not 0 < length <= 128 or output[length:].any():
        raise ValueError("Niepoprawna długość komunikatu lub dopełnienie.")
    text = bytes(output[:length]).decode("utf-8")
    if (not text.isprintable() or re.findall(r"\d+", text) != [order.number, str(minutes)]
            or f" {minutes} min." not in text):
        raise ValueError("Treść potwierdzenia nie odpowiada numerowi i czasowi planu.")
    verify_image(image, loads, order.deadline or minutes)
    details = allocation(order, mask, loads, minutes, image)
    route = "Sieć i reguła" if path == 1 else "Szablon"
    return text, page(order, digest, text, "Plan potwierdzony", route, details, ok=True)


def verify_image(image, loads, span):
    """Sprawdź raster, zanim potwierdzenie trafi na kartę. PNG pochodzi wyłącznie z portu image."""
    expected = np.zeros((108, 192), np.uint8)
    expected[14:85, 16:177:32] = 2
    expected[14:85, [15, 177]] = 1
    expected[[14, 84], 15:178] = 1
    expected[16:83, 176] = 6
    expected[92:102, 16:176] = 8
    for value, start, color in zip(loads, (24, 54), (3, 4)):
        scaled = (value * 255 + span - 1) // span
        width = (scaled * 160 + 254) // 255
        expected[start:start+20, 16:16+width] = color
    if not np.array_equal(image, expected):
        raise ValueError("Obraz nie odpowiada czasom i statusowi potwierdzonego planu.")


def allocation(order, mask, loads, minutes, image):
    end = order.deadline
    end_text = f"{end} min" if end is not None else "Nie podano"
    reserve = f"{end - minutes} min" if end is not None else "—"
    metrics = (("Zadania", len(order.jobs)), ("Czas pracy", f"{minutes} min"),
               ("Termin", end_text), ("Zapas", reserve))
    numbers = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in metrics)
    groups = []
    for side, letter in enumerate("AB"):
        tasks = [f'<li><span>#{i + 1:02}</span> {duration} min</li>'
                 for i, duration in enumerate(order.jobs) if (mask >> i) & 1 == 1-side]
        content = "<ul>" + "".join(tasks) + "</ul>" if tasks else "<p>Brak zadań</p>"
        groups.append(f'<section class="printer {letter}"><h3>Drukarka {letter}'
                      f'<strong>{loads[side]} min</strong></h3>{content}</section>')
    scale = end if end is not None else minutes
    alt = f"Drukarka A pracuje {loads[0]} min, drukarka B {loads[1]} min. Skala do {scale} min."
    source = b64encode(chart_png(image)).decode("ascii")
    return f"""
    <dl>{numbers}</dl>
    <div class="grid">
      <section><h2>Przydział pracy</h2>{''.join(groups)}</section>
      <section><h2>Obciążenie drukarek</h2>
        <figure><img alt="{alt}" width="192" height="108" src="data:image/png;base64,{source}">
        <figcaption>Skala od 0 do {scale} min · A u góry, B u dołu
        <span class="legend"><span>Drukarka A</span><span>Drukarka B</span>
        <span>{'Termin' if end is not None else 'Koniec pracy'}</span><span>Dolny pasek · plan potwierdzony</span>
        </span></figcaption></figure>
      </section>
    </div>"""


STYLE = """
* {box-sizing:border-box}
:root {color-scheme:light; --ink:#142e36; --muted:#51666b; --line:#d6dfdd; --green:#037c70; --blue:#344f9b}
body {margin:0; background:#e9eeeb; color:var(--ink); font:16px/1.45 "Segoe UI", Arial, sans-serif}
main {max-width:920px; margin:clamp(0px,4vw,48px) auto; background:#fff; padding:clamp(22px,6vw,60px);
      box-shadow:0 12px 40px #19392f12; border-top:7px solid var(--ink)}
header,footer,h3,dl,.mark,.badge,.label {display:flex; align-items:center}
header,footer,h3,dl {justify-content:space-between}
header,.label,footer {gap:14px; flex-wrap:wrap}
.mark {gap:12px; font-size:17px; font-weight:700; letter-spacing:-.02em}
.mark svg {width:39px; height:39px}
.badge {gap:8px; padding:6px 12px; border:1px solid; border-radius:20px; font-size:13px;
        font-weight:600; color:var(--green)}
.badge::before {content:""; width:7px; height:7px; background:currentColor; border-radius:50%}
.stop .badge {color:#96341b}
.stop blockquote {color:#863a27; max-width:32em}
.label,h2,dt {font-size:12px; letter-spacing:.12em; font-weight:650; text-transform:uppercase; color:var(--muted)}
.label {margin:48px 0 0}
.label::after {content:""; flex:1; border-bottom:1px solid var(--line)}
h1 {font-size:clamp(32px,6vw,62px); line-height:1.08; letter-spacing:-.045em; margin:10px 0 0; font-weight:550}
h1 b {font-weight:750; font-variant-numeric:tabular-nums}
blockquote {margin:22px 0 32px; font:clamp(21px,3vw,27px)/1.4 Georgia,serif; color:#245856; max-width:30em}
dl {border-block:1px solid var(--ink); padding:22px 0; margin:0; gap:20px}
dt {font-size:11px}
dd {font-size:clamp(21px,3vw,29px); font-weight:650; letter-spacing:-.035em; margin:2px 0 0; white-space:nowrap}
.grid {display:grid; grid-template-columns:1fr 1fr; gap:42px; margin-top:32px}
h2 {margin:0 0 16px}
.printer {padding:10px 0 16px; border-top:2px solid var(--green)}
.printer.B {border-color:var(--blue)}
h3 {font-size:17px; font-weight:600; margin:0 0 6px; color:var(--green)}
.B h3 {color:var(--blue)}
ul {list-style:none; padding:0; margin:0; display:grid; grid-template-columns:1fr 1fr; gap:4px 12px}
li, .printer p {font-size:14px; font-variant-numeric:tabular-nums; margin:0}
li span {display:inline-block; min-width:35px; color:var(--muted)}
figure {margin:0}
img {display:block; width:100%; height:auto; image-rendering:pixelated}
figcaption,footer {color:var(--muted); font-size:12px}
figcaption {margin:8px 0 0}
.legend {display:flex; flex-wrap:wrap; gap:4px 12px; margin-top:6px}
.legend span::before {content:""; display:inline-block; width:10px; height:10px;
                      background:var(--green); margin-right:5px}
.legend span:nth-child(2)::before {background:var(--blue)}
.legend span:nth-child(3)::before {width:2px; background:var(--ink)}
.legend span:last-child::before {width:16px; height:5px; vertical-align:middle}
footer {margin-top:32px; padding-top:16px; border-top:1px solid var(--line)}
code {font:12px monospace}
@media screen and (max-width:660px) {
 main {margin:0} .grid,dl {display:grid; grid-template-columns:1fr}
 dl {grid-template-columns:1fr 1fr} .grid {gap:20px} .label {margin-top:32px}
}
@page {size:A4; margin:14mm}
@media print {
 * {print-color-adjust:exact; -webkit-print-color-adjust:exact}
 body {background:white} main {box-shadow:none; margin:0; padding:8mm 0 0}
 h1 {font-size:34pt} blockquote {font-size:16pt} .grid {gap:7mm}
 .label {margin-top:7mm} dl {padding:4mm 0} li {font-size:10pt} dd {font-size:17pt}
 .printer,figure {break-inside:avoid}
}
"""


def page(order, digest, text, label, detail, body, *, ok):
    return f"""<!doctype html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>Karta zlecenia {order.number}</title>
<style>{STYLE}</style>
</head>
<body>
<main class="{'ok' if ok else 'stop'}">
  <header>
    <div class="mark">
      <svg viewBox="0 0 40 40" aria-hidden="true">
        <path fill="#344f9b" d="M2 12h26v26H2z"/>
        <path fill="#078374" d="M12 2h26v26H12z"/>
        <path fill="#142e36" d="M12 12h16v16H12z"/>
        <path stroke="white" stroke-width="2" d="M15 17h10m-10 5h7"/>
      </svg>Drukarnia</div>
    <div class="badge">{escape(label)}</div>
  </header>
  <div class="label">Karta zlecenia</div>
  <h1>Numer <b>{order.number}</b></h1>
  <blockquote>{escape(text)}</blockquote>
{body}
  <footer>
    <span>AIM · {escape(detail)}</span>
    <span>Model <code>{escape(digest)}</code> · Ziarno {order.seed}</span>
  </footer>
</main>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="*", type=int, required=True, help="Czasy 1…24 zadań w minutach")
    parser.add_argument("--deadline", type=int, help="Termin w minutach od rozpoczęcia")
    parser.add_argument("--number", required=True, help="Sześć cyfr, razem z zerami wiodącymi")
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--html", type=Path, help="Nowy plik HTML do otwarcia w przeglądarce")
    args = parser.parse_args()
    order = Order(args.number, tuple(args.jobs), args.deadline, args.seed)
    try:
        if args.html and (args.html.suffix.lower() != ".html" or args.html.exists()):
            raise ValueError("Podaj nowy plik .html.")
        message, html = run(order, args.model)
        if args.html:
            with args.html.open("x", encoding="utf-8", newline="\n") as f:
                f.write(html)
        print(message)
        if args.html:
            print(f"Karta zapisana w {args.html}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"demo: {error}\n")


if __name__ == "__main__":
    main()
