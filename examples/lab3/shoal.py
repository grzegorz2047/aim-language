"""Ławica świateł. Gra 2D na pulpicie ze sterowaniem ryb przez AIM."""
import argparse
from math import cos, sin, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort


HERE = Path(__file__).resolve().parent
DIRECTIONS = ((5, 0), (4, 3), (0, 5), (-4, 3), (-5, 0), (-4, -3), (0, -5), (4, -3))
UNIT = np.array(DIRECTIONS, np.float64) / 5
W, H = 1040, 640
SCHOOL = 32
FPS = 40
GOALS = ((290, 209), (490, 444), (651, 222), (880, 409), (822, 167))
ROUND = 50 * FPS
FILL = int(1.25 * FPS)
NEED = 8


def controller(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(model if isinstance(model, bytes) else str(model), options, providers=["CPUExecutionProvider"])
    frames = len(runtime.get_inputs()[0].shape) == 2

    def choose(rows):
        if rows.ndim != 2 or rows.shape[1] != 8 or rows.dtype != np.uint8 or not len(rows):
            raise ValueError("Ster wymaga niepustej macierzy uint8[N,8].")
        if frames:
            out, size, status = runtime.run(["output", "length", "status"], {"input": rows})
            if out.shape != (len(rows), 1) or np.any(size != 1) or np.any(status):
                raise ValueError("Błąd lub niepełny wynik w jednej z ramek AIM.")
            out = out[:, 0]
        else:
            out, = runtime.run(["output"], {"input": rows.ravel()})
        if out.shape != (len(rows),) or np.any(out < 48) or np.any(out > 55):
            raise ValueError("Oczekiwano jednej cyfry 0…7 na rybę.")
        return out - np.uint8(48)

    return choose


class Lagoon:
    """Symulacja ze stałym krokiem czasowym. Interfejs graficzny jest opcjonalny."""
    def __init__(self, choose, seed=41):
        self.choose = choose
        rng = np.random.default_rng(seed)
        self.pos = rng.uniform((72, 242), (202, 414), (SCHOOL, 2))
        self.vel = rng.uniform((1.5, -1), (2.1, 1), self.pos.shape)
        self.speed = rng.uniform(2.3, 3.6, (SCHOOL, 1))
        self.pointer = np.array([253., 314.])
        self.tick = self.done = self.charge = self.near = 0

    @property
    def finished(self):
        return self.tick >= ROUND or self.done == len(GOALS)

    @property
    def jelly(self):
        t = self.tick / FPS
        return np.array([[370 + 45*sin(.67*t), 318 + 60*cos(.74*t)],
                         [581 + 30*cos(.92*t), 291 + 88*sin(.68*t)],
                         [760 + 44*cos(.5*t), 376 + 63*sin(.83*t)]])

    def sensors(self):
        def nearest(points, own=False):
            delta = points[None, :, :] - self.pos[:, None, :]
            dist = np.einsum("ijk,ijk->ij", delta, delta)
            if own:
                np.fill_diagonal(dist, np.inf)
            idx = np.arange(len(self.pos)), dist.argmin(axis=1)
            diff = delta[idx]
            diff[dist[idx] > 160**2] = 127
            return diff

        light = self.pointer - self.pos
        light *= np.minimum(1, 94 / np.maximum(1, np.linalg.norm(light, axis=1, keepdims=True)))
        vectors = np.hstack((light, self.vel * 7, nearest(self.jelly), nearest(self.pos, True)))
        return (np.clip(np.rint(vectors), -128, 127) + 128).astype(np.uint8)

    def advance(self, auto=False):
        if self.finished:
            return
        goal = GOALS[self.done]
        if auto:
            self.pointer[:] = goal
        steer = self.choose(self.sensors())
        self.vel += .20 * (UNIT[steer] * self.speed - self.vel)
        self.pos += self.vel
        # Łagodne odbicie od brzegów zatoki.
        clipped = np.clip(self.pos, (23, 100), (W-23, H-66))
        self.vel[self.pos != clipped] *= -.75
        self.pos = clipped
        self.tick += 1
        diff = self.pos - goal
        self.near = int((np.einsum("ij,ij->i", diff, diff) <= 64**2).sum())
        if self.near >= NEED:
            self.charge += 1
        else:
            self.charge = max(0, self.charge - 1)
        if self.charge == FILL:
            self.done += 1
            self.charge = self.near = 0


def trial(choose):
    game = Lagoon(choose)
    while not game.finished:
        game.advance(auto=True)
    print(f"Aktywne latarnie {game.done}/{len(GOALS)} po {game.tick/FPS:.2f} s symulacji")
    return game


def water():
    """Statyczne światło w wodzie, format PPM obsługiwany przez Tk."""
    y, x = np.mgrid[:H, :W].astype(np.float32)
    depth = y / H
    waves = x + 0.37*y + np.sin(y*.025)*3
    ray = np.maximum(0, np.cos(waves*.023) + .4*np.sin(waves*.045))**3
    center = np.exp(-((x - 414 + y*.35)/347)**2)
    light = (.4 + .25*center + .08*ray) * (1 - depth)**1.5
    noise = np.random.default_rng(1).normal(0, .8, (H, W))
    rgb = np.stack((6 + light*8, 21 + light*108, 38 + light*110), axis=-1)
    return f"P6\n{W} {H}\n255\n".encode("ascii") + (rgb + noise[:, :, None]).astype(np.uint8).tobytes()


class Scene:
    def __init__(self, window):
        import tkinter as tk

        self.c = tk.Canvas(window, width=W, height=H, highlightthickness=0, bg="#071827")
        self.c.pack()
        self.image = tk.PhotoImage(data=water(), format="PPM")
        self.c.create_image(0, 0, image=self.image, anchor="nw")
        self.background()
        self.moving = {"tags": "live"}

    def background(self):
        c = self.c
        rng = np.random.default_rng(142)
        for _ in range(330):
            x, y = rng.integers([0, 76], [W, H])
            r = rng.choice([.6, .9, 1.4])
            c.create_oval(x-r, y-r, x+r, y+r, fill="#2a6673", outline="")
        for phase, base, color in [(1, 551, "#103748"), (4, 578, "#0b293b"), (3, 610, "#061423")]:
            points = [(x, base + 14*sin(x*.02 + phase) + 10*sin(x*.013))
                      for x in range(-10, W+18, 12)]
            c.create_polygon((0, H), *points, (W, H), fill=color)
            for _ in range(54):
                x = int(rng.integers(0, W))
                height = rng.integers(26, 109) * (.6 + .6*abs(x-W/2)/(W/2))
                y = base + 14*sin(x*.02 + phase) + 10*sin(x*.013) + 3
                r = rng.integers(6, 12)
                c.create_polygon(x-r, y, x-6, y-height*.4, x+14, y-height*.7, x, y-height,
                                 x+26, y-height*.75, x+4, y-height*.35, x+r, y,
                                 smooth=True, fill=color)
        for x, y, h in [(42, 580, 95), (963, 598, 121), (885, 610, 56), (156, 610, 52)]:
            for j in range(8):
                lean = sin(j*12.3)*45
                tip = y - h*(.65 + .31*cos(j*5.2))
                c.create_line(x, y, x+lean, (y+tip)/2, x+lean*.8, tip,
                              width=3, fill="#235569", smooth=True)
                c.create_oval(x+lean*.8-2, tip-2, x+lean*.8+2, tip+2, outline="", fill="#44a69d")

    def disc(self, x, y, r, color, width=0):
        self.c.create_oval(x-r, y-r, x+r, y+r, fill="" if width else color,
                           outline=color if width else "", width=width, **self.moving)

    def label(self, x, y, text, size, color, anchor="w", bold=False):
        self.c.create_text(x, y, text=text, fill=color, anchor=anchor,
                           font=("Segoe UI", -size, "bold" if bold else "normal"), **self.moving)

    def fish(self, x, y, angle, scale, t, i):
        u, v = cos(angle)*scale, sin(angle)*scale
        flutter = 3*sin(11*t + i*.79)

        def shape(points, color):
            coords = [(x + a*u - b*v, y + a*v + b*u) for a, b in points]
            self.c.create_polygon(*coords, fill=color, **self.moving)

        gold = i % 7 == 0
        shade, pearl = ("#f09257", "#ffe29a") if gold else ("#3eb7b4", "#9dfff0")
        shape([(-6, 0), (-17, -5+flutter), (-15, flutter), (-17, 5+flutter)], shade)
        shape([(-10, 0), (-2, -4), (5, -4), (11, 0), (6, 3), (0, 4)], pearl)
        shape([(-10, 0), (6, 0), (1, 4), (-3, 7), (-3, 3)], shade)
        self.disc(x + 6*u + v, y + 6*v - u, 1.2*scale, "#103845")

    def jellyfish(self, x, y, t):
        p = 22 + 2.5*sin(3*t)
        for j in range(-2, 3):
            path = [(x + 7*j + sin(t*2 + j + k)*k, y + 6*k) for k in range(8-abs(j))]
            self.c.create_line(*path, smooth=True, fill="#ce6fb3", width=1.6, **self.moving)
        for r, color, outline in ((p, "#a44889", "#ff8fc0"), (p*.74, "#e970ad", "#ff9dc9")):
            self.c.create_arc(x-r, y-r, x+r, y+r, start=0, extent=180, style="chord",
                              fill=color, outline=outline, width=2, **self.moving)
        for j in (-1, 0, 1):
            self.disc(x + 11*j, y-2, 3, "#ffcee0")
        self.disc(x-7, y-p*.56, 3, "#fff3fa")

    def draw(self, game, mode):
        c = self.c
        c.delete("live")
        t = game.tick / FPS
        for i in range(24):
            x = (113*i + 8*sin(t + i)) % W
            y = H - ((81*i + (8 + 4*(i % 3))*t) % H)
            self.disc(x, y, 1 + i % 3, "#408594", 1)
        for i, (x, y) in enumerate(GOALS):
            active = game.done == i
            if active:
                self.disc(x, y, 64, "#b59461", 1)
                self.disc(x, y, 46 + 5*sin(t*3), "#756c56", 1)
                c.create_arc(x-64, y-64, x+64, y+64, style="arc", start=90,
                             extent=-359.9*game.charge/FILL, outline="#ffdc84", width=5, **self.moving)
            color = "#ffd982" if active else "#61ffda" if i < game.done else "#548092"
            self.disc(x, y, 18, color, 1)
            self.disc(x, y, 12, color)
            self.label(x, y, str(i+1), 14, "#0c2e41", "center", True)
        for i, (x, y) in enumerate(game.jelly):
            self.jellyfish(x, y, t+i)
        for i, ((x, y), angle) in enumerate(zip(game.pos, np.arctan2(game.vel[:, 1], game.vel[:, 0]))):
            self.fish(x, y, angle, .72 + .08*(i % 6), t, i)
        x, y = game.pointer
        for r, color in ((25+sin(t*4)*4, "#3b9298"), (13, "#7cfbe0"), (6, "#e6fff6")):
            self.disc(x, y, r, color, 1 if r > 6 else 0)

        c.create_rectangle(0, 0, W, 76, fill="#071d2c", outline="", **self.moving)
        self.fish(41, 38, -.18, 1.38, t, 1)
        self.label(76, 36, "Ławica świateł", 26, "#e9fff7", bold=True)
        self.label(440, 37, "Latarnie", 16, "#9ac9cd")
        for i in range(len(GOALS)):
            self.disc(521 + i*22, 38, 6, "#ffdc84" if i == game.done else
                      "#65ffd6" if i < game.done else "#2b4959")
        self.label(719, 37, f"W kręgu   {game.near} / {NEED}", 17, "#d5fdf7", bold=True)
        self.label(W-34, 37, f"{(ROUND - game.tick + FPS - 1)//FPS} s", 24,
                   "#ffa2b8" if ROUND - game.tick < 10*FPS else "#e1fff6", "e", True)
        captions = {
            "ready": ("Poprowadź ławicę światłem do złotego kręgu.", "Kliknij, aby rozpocząć"),
            "play": ("Utrzymaj 8 ryb w kręgu. Omijaj meduzy.", "Mysz  •  ruch      Spacja  •  pauza"),
            "pause": ("Pauza", "Spacja  •  wróć do gry"),
            "demo": ("Pokaz automatyczny", "Kliknij, aby zagrać"),
            "win": ("Wszystkie latarnie świecą!", "Kliknij, aby zagrać ponownie"),
            "end": (f"Koniec czasu. Zapalone latarnie {game.done}/5", "Kliknij, aby ponowić próbę"),
        }
        left, right = captions[mode]
        c.create_rectangle(0, H-56, W, H, fill="#061421", outline="", **self.moving)
        self.label(29, H-29, left, 18, "#e3fff6", bold=True)
        self.label(W-29, H-29, right, 16, "#ffdc84", "e", True)


class Game:
    def __init__(self, root, choose, demo=False):
        self.root, self.choose = root, choose
        self.scene, self.game = Scene(root), Lagoon(choose)
        self.mode = "demo" if demo else "ready"
        self.last = perf_counter()
        self.elapsed = 0.
        root.title("Ławica świateł  •  AIM Lab 03")
        root.resizable(False, False)
        root.bind("<Button-1>", self.click)
        root.bind("<Motion>", self.move)
        root.bind("<space>", self.pause)
        root.bind("<Escape>", lambda event: root.destroy())
        self.refresh()

    def move(self, event):
        if self.mode == "play":
            self.game.pointer[:] = np.clip((event.x, event.y), (20, 100), (W-20, H-66))

    def click(self, event):
        if self.mode in ("ready", "end", "win", "demo"):
            self.game, self.mode = Lagoon(self.choose), "play"
            self.move(event)

    def pause(self, event):
        if self.mode in ("play", "pause"):
            self.mode = "pause" if self.mode == "play" else "play"

    def refresh(self):
        start = perf_counter()
        self.elapsed += min(.20, start - self.last)
        self.last = start
        while self.elapsed >= 1/FPS:
            self.elapsed -= 1/FPS
            if self.mode in ("play", "demo"):
                self.game.advance(self.mode == "demo")
                if self.game.finished:
                    self.mode = "win" if self.game.done == len(GOALS) else "end"
        self.scene.draw(self.game, self.mode)
        self.root.after(max(1, round(1000 * (1/FPS - perf_counter() + start))), self.refresh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=HERE / "shoal.frame.onnx")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="Pokaz z automatycznym wskazywaniem latarni")
    modes.add_argument("--check", action="store_true", help="Symulacja bez okna")
    args = parser.parse_args()
    choose = controller(args.model)
    if args.check:
        if trial(choose).done != len(GOALS):
            parser.exit(1, "Nie wszystkie latarnie zostały zapalone.\n")
        return
    import tkinter as tk

    window = tk.Tk()
    Game(window, choose, args.demo)
    window.mainloop()


if __name__ == "__main__":
    main()
