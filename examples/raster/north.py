"""Północ • AIM 7. Raster z programu AIM, kolory oraz odtwarzacz z Lab 04."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from random import Random
import subprocess
import sys
import tempfile
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import onnxruntime as ort

from aim_lang.records.raster import RasterProgram
from examples.lab4 import north as lab

WIDTH, HEIGHT = lab.WIDTH, lab.HEIGHT
MODELS = {ext: HERE / ("north_raster." + ext) for ext in ("onnx", "safetensors")}


def colorize(colors, indices):
    if indices.max() >= len(colors):
        raise ValueError("Indeks koloru poza paletą Północy.")
    return np.take(colors, indices, axis=0, mode="clip")


class North:
    """Adapter do odtwarzacza, pomiaru i kodera APNG z laboratorium 04."""

    def __init__(self, path=MODELS["onnx"], style="polar"):
        self.program = RasterProgram.open(path)
        if (self.program.width, self.program.height, self.program.params) != (WIDTH, HEIGHT, 2):
            raise ValueError("Północ wymaga obrazu 192 × 108 i parametrów [faza, ziarno].")
        self.colors = lab.palette(style)

    def render(self, seed, phase):
        return colorize(self.colors, self.program.run([phase, seed]))


def timed_cycle(lib, seed, phase, style):
    """Przeplataj metody. Dla każdej fazy wymagaj identycznych indeksów i RGB."""
    from examples.lab4 import bench

    lib.prepare_backgrounds.argtypes = []
    lib.prepare_backgrounds.restype = None
    _, prepare_ns = bench.timed(lib.prepare_backgrounds)
    colors = lab.palette(style)
    pair = np.empty(2, np.uint8)

    def native(name):
        image = np.empty((HEIGHT, WIDTH), np.uint8)
        run = bench.bind_indexed(lib, name, pair, image)

        def invoke():
            run()
            return image
        return invoke

    methods = {"c_indexed": native("indexed"), "c_layered": native("layered")}
    loading = {}
    for key, path in MODELS.items():
        program, loading[key] = bench.timed(RasterProgram.open, path)
        methods[key] = lambda model=program: model.run(pair)

    # Rozgrzewka obejmuje obydwa skrajne ziarna.
    warmup = [(0, 0), (255, 255), (64, 73)] + [((phase+i) % 256, seed) for i in range(5)]
    order = list(methods)
    rng = Random(bench.ORDER)
    indices_ns = {name: [] for name in order}
    rgb_ns = {name: [] for name in order}
    codes_hash, rgb_hash = sha256(), sha256()
    buffers = bench.Buffers(bench.PIXELS)
    direct = bench.bind_c(lib, "direct", buffers)

    def verify(params, indices):
        buffers.prepare(*params)
        direct()
        buffers.validate()
        digits = buffers.output - 48
        expected = (digits[:, 0]*10 + digits[:, 1]).reshape(HEIGHT, WIDTH)
        if not np.array_equal(indices, expected):
            raise ValueError(f"Niezgodność z pikselami C dla {params}.")

    for i, params in enumerate(warmup + [((phase+i) % 256, seed) for i in range(256)]):
        pair[:] = params
        rng.shuffle(order)
        outputs = {}
        for name in order:
            start = perf_counter_ns()
            indices = methods[name]()
            middle = perf_counter_ns()
            rgb = colorize(colors, indices)
            end = perf_counter_ns()
            if i >= len(warmup):
                indices_ns[name].append(middle - start)
                rgb_ns[name].append(end - start)
            outputs[name] = indices, rgb
        ref, expected = outputs["c_indexed"]
        verify(params, ref)
        for name, (codes, image) in outputs.items():
            if not np.array_equal(codes, ref) or not np.array_equal(image, expected):
                raise ValueError(f"{name} zwraca inny obraz niż C dla {params}.")
        if i >= len(warmup):
            codes_hash.update(ref)
            rgb_hash.update(expected)

    extra = [s for s in (0, 255, 73) if s != seed][:2]
    for other in extra:
        for tick in range(256):
            pair[:] = tick, other
            ref = methods["c_indexed"]()
            verify(pair, ref)
            for key, run in methods.items():
                if key != "c_indexed" and not np.array_equal(run(), ref):
                    raise ValueError(f"{key} zwraca inny obraz niż C dla {pair}.")

    def report(series):
        return {key: {**bench.summarize(t), "times_ns": t} for key, t in series.items()}

    return dict(order_seed=bench.ORDER, warmup=warmup, background_bytes=WIDTH*HEIGHT*256,
                prepare_backgrounds_ns=prepare_ns, load_ns=loading,
                seeds_checked=[seed, *extra], pixels_checked_per_method=3*256*WIDTH*HEIGHT,
                indices_sha256=codes_hash.hexdigest(), rgb_sha256=rgb_hash.hexdigest(),
                indices=report(indices_ns), rgb=report(rgb_ns))


def window_cycle(player, seed, phase, scale):
    """Pomiar Tk w osobnym przebiegu, bez pauz zegara i bez synchronizacji z monitorem."""
    from examples.lab4.bench import summarize
    try:
        import tkinter as tk
    except ImportError as exc:
        return {"unavailable": str(exc)}
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        return {"unavailable": str(exc)}
    try:
        root.withdraw()
        root.overrideredirect(True)
        root.geometry("+32000+0")
        small = tk.PhotoImage(master=root, width=WIDTH, height=HEIGHT)
        picture = tk.PhotoImage(master=root, width=WIDTH*scale, height=HEIGHT*scale)
        tk.Label(root, image=picture, bd=0).pack()
        root.deiconify()
        root.update()
        if not root.winfo_ismapped():
            return {"unavailable": "Okno Tk nie zostało zmapowane."}
        prefix = f"P6\n{WIDTH} {HEIGHT}\n255\n".encode("ascii")
        draw, full = [], []
        for i in range(-5, 256):
            start = perf_counter_ns()
            rgb = player.render(seed, (phase+i) % 256)
            middle = perf_counter_ns()
            small.configure(data=prefix + rgb.tobytes(), format="PPM")
            root.tk.call(picture, "copy", small, "-zoom", scale, scale)
            root.update()
            end = perf_counter_ns()
            if i >= 0:
                draw.append(end - middle)
                full.append(end - start)
        return dict(tk=root.tk.call("info", "patchlevel"), scale=scale,
                    position=[root.winfo_x(), root.winfo_y()], warmup=5,
                    draw={**summarize(draw), "times_ns": draw},
                    total={**summarize(full), "times_ns": full})
    finally:
        root.destroy()


def process_peak():
    """Szczyt RSS skryptu wraz ze wszystkimi silnikami i buforami."""
    if os.name == "nt":
        from ctypes import wintypes as w

        class Counters(ct.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), ("peak", ct.c_size_t),
                        ("other", ct.c_size_t * 7)]

        values = Counters()
        values.cb = ct.sizeof(values)
        ct.windll.kernel32.GetCurrentProcess.restype = w.HANDLE
        handle = ct.windll.kernel32.GetCurrentProcess()
        if ct.windll.psapi.GetProcessMemoryInfo(w.HANDLE(handle), ct.byref(values), values.cb):
            return int(values.peak)
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def benchmark(seed, phase, style, scale, window):
    from examples.lab4 import bench
    with tempfile.TemporaryDirectory() as work:
        dll, compile_ns = bench.timed(bench.compile_c, Path(work))
        lib, load_ns = bench.timed(ct.CDLL, str(dll))
        try:
            result = timed_cycle(lib, seed, phase, style)
        finally:
            if os.name == "nt":
                # Na Windows uchwyt DLL blokuje usunięcie katalogu tymczasowego.
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
    files = [*MODELS.values(), HERE / "north_raster.aim", bench.HERE / "reference.c"]
    if window:
        result["window_onnx"] = window_cycle(North(style=style), seed, phase, scale)
    return dict(seed=seed, phase=phase, palette=style, threads=1,
                c_compile_ns=compile_ns, c_load_ns=load_ns, process_peak_bytes=process_peak(),
                cpu=platform.processor(), os=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, onnxruntime=ort.__version__, flags=bench.FLAGS,
                gcc=subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
                sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files}, **result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--palette", choices=lab.PALETTES, default="polar")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--backend", choices=MODELS, default="onnx")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--png", type=Path, help="Jedna klatka w nowym pliku PNG")
    modes.add_argument("--loop", type=Path, help="Pełen cykl 256 faz w nowym pliku APNG")
    modes.add_argument("--measure", type=int, metavar="N", help="Pomiar N klatek RGB bez okna")
    modes.add_argument("--benchmark", type=Path, help="Porównaj oba formaty z C, zapisz nowy JSON")
    parser.add_argument("--window", action="store_true", help="Dołącz do porównania osobny przebieg Tk")
    args = parser.parse_args(argv)
    if not (0 <= args.seed <= 255 and 0 <= args.phase <= 255 and 1 <= args.scale <= 12):
        parser.error("Podaj ziarno i fazę 0…255 oraz skalę 1…12.")
    if args.measure is not None and args.measure < 1:
        parser.error("Do pomiaru potrzeba co najmniej jednej klatki.")
    if args.window and not args.benchmark:
        parser.error("--window wymaga --benchmark.")
    out = args.png or args.loop or args.benchmark
    if out and out.suffix.lower() not in ((".json",) if args.benchmark else (".png", ".apng")):
        parser.error("Użyj rozszerzenia .png lub .apng dla obrazu, .json dla pomiaru.")
    try:
        if out and out.exists():
            raise FileExistsError(out)
        if args.benchmark:
            data = benchmark(args.seed, args.phase, args.palette, args.scale, args.window)
            with out.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(data, stream, indent=2)
                stream.write("\n")
            for name, stat in data["rgb"].items():
                print(name, f'RGB p95 {stat["p95_us"]/1000:.3f} ms, '
                      f'30 kl./s {stat["within_30fps"]}/256')
            print(out)
            return
        north = North(MODELS[args.backend], args.palette)
        if out:
            with out.open("xb") as stream:
                if args.loop:
                    lab.animation(stream, north, args.seed, args.phase, args.scale)
                else:
                    stream.write(lab.png(north.render(args.seed, args.phase), args.scale))
            print(f"{out}  {WIDTH*args.scale} × {HEIGHT*args.scale} px")
        elif args.measure:
            lab.measure(north, args.seed, args.phase, args.measure)
        else:
            lab.play(north, args.seed, args.phase, args.palette, args.scale)
    except FileExistsError:
        parser.error("Wybierz nową nazwę pliku.")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
