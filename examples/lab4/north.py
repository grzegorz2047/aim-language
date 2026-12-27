"""Północ. Piksele z programu AIM, paleta, zapis PNG i odtwarzanie na pulpicie."""
import argparse
from pathlib import Path
import struct
from time import perf_counter
import zlib

import numpy as np
import onnxruntime as ort


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 192, 108
COUNT = WIDTH * HEIGHT


# Niebo, dwie warstwy zorzy, jezioro, góry, księżyc, brzeg i chata.
PALETTES = {
    "polar": (
        "091432 34447d 444983 ec8896 ffcbb0", "1e617f 249e9e 50dbc0 b2ffd0",
        "385589 101e45 5c89ad 2b527d", "575789 c2b9df 263560",
        "fff4c4 ffb896 e3fbff fdb8aa ffba65", "09132e 331c3b b44c56",
    ),
    "ember": (
        "231535 9b3864 b94364 ff8c59 ffe49b", "8c3549 df4e49 ff845a ffc573",
        "c24f54 40193e f97b50 752451", "b0465c ffaa78 722949",
        "fffac9 ffe172 ffefd7 ffda87 ffdd8a", "200f2d 53152c ff9362",
    ),
    "lagoon": (
        "063345 359294 56a5a2 f0cd91 f9ecc6", "398e96 48b9b1 79e9bd e7ffb5",
        "109099 013951 4cbcb1 1b7083", "398c8e eefbe5 145b72",
        "fffbd8 d6f3be e9fffc fce7a8 ffc757", "062538 65333e e66b46",
    ),
}


def palette(name):
    colors = np.zeros((100, 3), np.uint8)

    def gradient(first, last, start, end):
        colors[first:last+1] = np.rint(np.linspace(start, end, last-first+1))

    sky, lights, sea, peaks, moon, land = [
        [list(bytes.fromhex(value)) for value in group.split()] for group in PALETTES[name]
    ]
    gradient(10, 19, sky[0], sky[1])
    gradient(20, 25, sky[2], sky[3])
    gradient(25, 29, sky[3], sky[4])
    gradient(30, 39, lights[0], lights[1])
    gradient(40, 49, lights[2], lights[3])
    gradient(50, 59, sea[0], sea[1])
    gradient(60, 69, sea[2], sea[3])
    colors[[71, 72, 75]] = peaks
    colors[[80, 81, 82, 88, 89]] = moon
    colors[90:93] = land
    return colors


def raster(seed, phase):
    grid = np.empty((HEIGHT, WIDTH, 4), np.uint8)
    grid[:, :, 0] = np.arange(WIDTH)
    grid[:, :, 1] = np.arange(HEIGHT)[:, None]
    grid[:, :, 2] = phase
    grid[:, :, 3] = seed
    return grid.reshape(COUNT, 4)


class North:
    def __init__(self, path=HERE / "north.onnx", style="polar"):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        try:
            self.runtime = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        except Exception as error:
            raise ValueError(f"Nie można wczytać modelu ONNX. {error}") from error
        inputs = self.runtime.get_inputs()
        if len(inputs) != 1 or inputs[0].name != "input" or inputs[0].type != "tensor(uint8)":
            raise ValueError("Potrzebny jest model Północy z jednym wejściem uint8.")
        shape = inputs[0].shape
        self.full_raster = shape == [2]
        if not self.full_raster and (len(shape) != 2 or shape[1] != 4):
            raise ValueError("Oczekiwano wejścia [faza, ziarno] lub wierszy [x, y, faza, ziarno].")
        self.colors = palette(style)
        self.io = self.runtime.io_binding()
        if self.full_raster:
            self.grid = np.empty(2, np.uint8)
            self.codes = np.empty((HEIGHT, WIDTH), np.uint8)
            outputs = [("output", self.codes)]
        else:
            self.grid = raster(0, 0)
            self.codes = np.empty((COUNT, 2), np.uint8)
            self.length = np.empty(COUNT, np.int64)
            self.status = np.empty(COUNT, np.int64)
            outputs = [("output", self.codes), ("length", self.length), ("status", self.status)]
        if {v.name for v in self.runtime.get_outputs()} != {k for k, _ in outputs}:
            raise ValueError("Brak oczekiwanych portów wyjściowych modelu Północy.")
        self.io.bind_cpu_input("input", self.grid)
        for key, data in outputs:
            self.io.bind_output(key, "cpu", 0, data.dtype.type, data.shape, data.ctypes.data)

    def render(self, seed, phase):
        if any(type(v) is not int or not 0 <= v <= 255 for v in (seed, phase)):
            raise ValueError("Ziarno i faza muszą należeć do zakresu 0…255.")
        if self.full_raster:
            self.grid[:] = phase, seed
            self.runtime.run_with_iobinding(self.io)
            if self.codes.max() >= len(self.colors):
                raise ValueError("Indeks koloru poza paletą.")
            return self.colors[self.codes]
        self.grid[:, 2] = phase
        self.grid[:, 3] = seed
        self.runtime.run_with_iobinding(self.io)
        if np.any(self.status) or np.any(self.length != 2):
            raise ValueError("Program nie zwrócił dwóch bajtów na piksel.")
        digits = self.codes - np.uint8(48)
        if digits.max() > 9:
            raise ValueError("Wynik nie zawiera cyfr ASCII.")
        ids = digits[:, 0]*10 + digits[:, 1]
        return self.colors[ids].reshape(HEIGHT, WIDTH, 3)


def chunk(tag, payload):
    return (struct.pack(">I", len(payload)) + tag + payload
            + struct.pack(">I", zlib.crc32(tag+payload)))


def header(scale):
    if type(scale) is not int or not 1 <= scale <= 12:
        raise ValueError("Skala musi należeć do zakresu 1…12.")
    size = struct.pack(">IIBBBBB", WIDTH*scale, HEIGHT*scale, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", size)


def packed(rgb, scale):
    """Powiększenie całkowite bez filtrowania zachowuje krawędzie pikseli."""
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("Oczekiwano rastra RGB o wymiarach 192 × 108.")
    rows = b"".join((b"\0"+row.tobytes())*scale for row in np.repeat(rgb, scale, axis=1))
    return zlib.compress(rows)


def png(rgb, scale=1):
    return header(scale) + chunk(b"IDAT", packed(rgb, scale)) + chunk(b"IEND", b"")


def animation(stream, north, seed, phase, scale):
    """Zapisuj pełen cykl APNG klatka po klatce, bez buforowania całego filmu."""
    stream.write(header(scale))
    stream.write(chunk(b"acTL", struct.pack(">II", 256, 0)))
    sequence = 0
    for i in range(256):
        control = struct.pack(">IIIIIHHBB", sequence, WIDTH*scale, HEIGHT*scale, 0, 0, 1, 30, 0, 0)
        stream.write(chunk(b"fcTL", control))
        sequence += 1
        data = packed(north.render(seed, (phase+i) % 256), scale)
        if i:
            stream.write(chunk(b"fdAT", struct.pack(">I", sequence) + data))
            sequence += 1
        else:
            stream.write(chunk(b"IDAT", data))
    stream.write(chunk(b"IEND", b""))


def measure(north, seed, phase, count):
    """Przepustowość po rozgrzewce. Wlicza mapowanie kolorów. Pomija ekran i zapis."""
    for k in range(5):
        north.render(seed, (phase+k) % 256)
    elapsed = []
    for k in range(count):
        start = perf_counter()
        north.render(seed, (phase+k) % 256)
        elapsed.append(perf_counter()-start)
    p50, p95 = 1000*np.percentile(elapsed, (50, 95))
    missed = sum(t > 1/30 for t in elapsed)
    print(f"{count} klatek RGB bez ekranu, {count/sum(elapsed):.2f} kl./s, "
          f"mediana {p50:.2f} ms, p95 {p95:.2f} ms, ponad 33,33 ms {missed}/{count}")


def play(north, seed, phase, style, scale):
    import tkinter as tk

    window = tk.Tk()
    window.resizable(False, False)
    small = tk.PhotoImage(width=WIDTH, height=HEIGHT)
    picture = tk.PhotoImage(width=WIDTH*scale, height=HEIGHT*scale)
    tk.Label(window, image=picture, bd=0).pack()
    label = tk.Label(window, bg="#091432", fg="#b2ffd0", pady=9, font=("Segoe UI", 11))
    label.pack(fill="x")
    tk.Label(window, bg="#091432", fg="#dae3fa", pady=7, font=("Segoe UI", 10),
             text="← →  ziarno     P  paleta     Spacja  pauza     Esc  koniec").pack(fill="x")
    window.title("Północ  •  AIM Lab 04")
    paused = False
    changed = True
    frames = 0
    started = due = perf_counter()
    rate = "—"
    prefix = f"P6\n{WIDTH} {HEIGHT}\n255\n".encode("ascii")

    def key(event):
        nonlocal seed, paused, style, changed, frames, started, rate
        if event.keysym == "Escape":
            window.destroy()
            return
        if event.keysym == "space":
            paused = not paused
            frames, started, rate = 0, perf_counter(), "—"
        elif event.keysym in ("Left", "Right"):
            seed = (seed + (1 if event.keysym == "Right" else -1)) % 256
        elif event.keysym.lower() == "p":
            names = list(PALETTES)
            style = names[(names.index(style)+1) % len(names)]
            north.colors = palette(style)
        changed = True

    def draw():
        nonlocal phase, changed, frames, started, rate, due
        if changed or not paused:
            rgb = north.render(seed, phase)
            small.configure(data=prefix + rgb.tobytes(), format="PPM")
            window.tk.call(picture, "copy", small, "-zoom", scale, scale)
            if not paused:
                frames += 1
                now = perf_counter()
                if now-started >= 1:
                    rate = f"{frames/(now-started):.1f} kl./s"
                    frames, started = 0, now
            label.configure(text=f"{style}   •   ziarno {seed}   •   faza {phase}   •   "
                                 f"{'pauza' if paused else rate}")
            if not paused:
                phase = (phase+1) % 256
            changed = False
        # Stały harmonogram ogranicza kumulowanie opóźnień zegara Tk.
        now = perf_counter()
        due = max(now, due + 1/30)
        delay = int(1000*(due-now))
        if delay:
            window.after(delay, draw)
        else:
            window.after_idle(draw)

    window.bind("<KeyPress>", key)
    draw()
    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41, help="Ziarno 0…255")
    parser.add_argument("--phase", type=int, default=0, help="Faza początkowa 0…255")
    parser.add_argument("--palette", choices=PALETTES, default="polar")
    parser.add_argument("--scale", type=int, default=4, help="Powiększenie od 1 do 12")
    parser.add_argument("--model", type=Path, default=HERE / "north.onnx")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--png", type=Path, help="Nowy plik z jedną klatką PNG")
    modes.add_argument("--loop", type=Path, help="Nowy plik APNG z pełnym cyklem 256 klatek")
    modes.add_argument("--measure", type=int, metavar="N", help="Pomiar N klatek RGB bez okna")
    args = parser.parse_args()
    if not 0 <= args.seed <= 255 or not 0 <= args.phase <= 255 or not 1 <= args.scale <= 12:
        parser.error("Podaj ziarno i fazę 0…255 oraz skalę 1…12.")
    if args.measure is not None and args.measure <= 0:
        parser.error("Do pomiaru potrzeba co najmniej jednej klatki.")
    if not args.model.is_file():
        parser.error("Nie znaleziono pliku modelu ONNX.")
    output = args.png or args.loop
    if output and output.suffix.lower() not in (".png", ".apng"):
        parser.error("Wybierz rozszerzenie .png lub .apng.")
    try:
        north = North(args.model, args.palette)
        if output:
            with output.open("xb") as stream:
                if args.loop:
                    animation(stream, north, args.seed, args.phase, args.scale)
                else:
                    stream.write(png(north.render(args.seed, args.phase), args.scale))
            print(f"{output}  {WIDTH*args.scale} × {HEIGHT*args.scale} px")
        elif args.measure:
            measure(north, args.seed, args.phase, args.measure)
        else:
            play(north, args.seed, args.phase, args.palette, args.scale)
    except FileExistsError:
        parser.error("Wybierz nową nazwę pliku.")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
