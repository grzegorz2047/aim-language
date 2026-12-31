"""Pomiar szczytu RAM poleceń AIM net na sztucznych wagach f32 (Linux).

Każdy przebieg działa w nowym procesie. Szczyt pochodzi z VmHWM czytanego przez
sam mierzony proces. Wagi powstają z ustalonego ziarna i nie trafiają do repozytorium.

  python pomiar.py przygotuj KATALOG --ksztalt wiele --mib 128
  python pomiar.py seria KATALOG --repo aim=/sciezka/do/aim [--repo inna=...] \\
      --ksztalt jedna wiele --mib 64 128 256 --powtorz 3 --wynik surowe.jsonl
  python pomiar.py mapa KATALOG --repo /sciezka/do/aim --ksztalt wiele --mib 128 [--polecenie build]
"""

import argparse
import contextlib
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

MIB = 1 << 20
THREADS = {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUTF8": "1"}


# --- sztuczne programy -----------------------------------------------------

def shapes(kind, mib):
    """Nazwy i wymiary wag, kod działań, typ wejścia i wyjścia."""
    if kind == "jedna":
        # Jedna macierz w zwykłym mnożeniu.
        columns = mib * MIB // 4 // 1024
        return {"w": (1024, columns)}, ["let y = x @ w"], "[f32; 1, 1024]", f"[f32; 1, {columns}]"
    if kind == "tablica":
        # Jedna macierz czytana przez gather. ONNX Runtime nie przepakowuje jej na potrzeby mnożenia.
        rows = mib * MIB // 4 // 1024
        return {"w": (rows, 1024)}, ["let y = gather(w, x, axis=0)"], "[i64; 1]", "[f32; 1, 1024]"
    if kind == "i64":
        # Jak tablica, ale z liczbami i64. Mogą być wymiarami, więc zostają w zarysie modelu.
        rows = mib * MIB // 8 // 1024
        return {"w": (rows, 1024)}, ["let y = gather(w, x, axis=0)"], "[i64; 1]", "[i64; 1, 1024]"
    if kind == "wiele":
        # Słownik i łańcuch mnożeń przez macierze 1024×1024, po 4 MiB każda.
        weights, code = {"slownik": (1024, 1024)}, ["let v0 = gather(slownik, x, axis=0)"]
        for i in range(1, mib // 4):
            weights[f"w{i}"] = (1024, 1024)
            code += [f"let m{i} = v{i - 1} @ w{i}", f"let v{i} = tanh(m{i})"]
        return weights, code, "[i64; 1]", "[f32; 1, 1024]"
    if kind in ("smol", "smol-r"):
        # Te same liczby i rozmiary wag co w SmolLM2-135M (272 tensory, 513,1 MiB w FP32).
        # To nie jest ten model ani jego obliczenia. W smol wynik zanika do zera, więc convert i verify
        # odmawiają. smol-r dodaje wejście warstwy do jej wyniku i zależy od wejścia sieci.
        d, h, kv = 576, 1536, 192
        weights, code, v = {"slownik": (49152, d)}, ["let p0 = gather(slownik, x, axis=0)"], "p0"
        for i in range(30):
            layer = {"n1": (d,), "q": (d, d), "k": (d, kv), "v": (kv, d), "o": (d, d), "n2": (d,),
                     "g": (d, h), "u": (d, h), "d": (h, d)}
            weights |= {f"{k}_{i}": s for k, s in layer.items()}
            code += [f"let a{i} = {v} * n1_{i}", f"let b{i} = a{i} @ q_{i}", f"let c{i} = b{i} @ o_{i}",
                     f"let e{i} = a{i} @ k_{i}", f"let f{i} = e{i} @ v_{i}", f"let r{i} = c{i} + f{i}",
                     f"let s{i} = r{i} * n2_{i}", f"let t{i} = s{i} @ g_{i}", f"let z{i} = s{i} @ u_{i}",
                     f"let j{i} = t{i} * z{i}", f"let l{i} = j{i} @ d_{i}"]
            code += ([f"let p{i + 1} = tanh(l{i})"] if kind == "smol" else
                     [f"let h{i} = tanh(l{i})", f"let p{i + 1} = h{i} + {v}"])
            v = f"p{i + 1}"
        weights["nk"] = (d,)
        code += [f"let koniec = {v} * nk", "let y = gemm(koniec, slownik, transB=1)"]
        return weights, code, "[i64; 1]", "[f32; 1, 49152]"
    raise SystemExit(f"Nieznany kształt {kind}.")


def source_path(folder, kind, mib):
    return Path(folder) / f"{kind}_{mib}" / "p.aim"


def prepare(folder, kind, mib):
    """Zapisz program i wagi. Plik wag powstaje porcjami, bez trzymania całości w RAM."""
    import numpy as np

    path = source_path(folder, kind, mib)
    if path.exists():
        return path
    weights, code, source, result = shapes(kind, mib)
    path.parent.mkdir(parents=True, exist_ok=True)
    header, offset, wide = {}, 0, kind == "i64"
    for name in sorted(weights):
        size = (8 if wide else 4) * int(np.prod(weights[name]))
        header[name] = {"dtype": "I64" if wide else "F32", "shape": list(weights[name]), "data_offsets": [offset, offset + size]}
        offset += size
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    checksum, rng = sha256(), np.random.default_rng(2026)
    with (path.parent / "p.weights.safetensors").open("wb") as stream:
        def write(data):
            stream.write(data)
            checksum.update(data)
        write(len(text).to_bytes(8, "little") + text)
        left = offset // 4
        while left:
            part = (rng.integers(0, 1000, MIB // 2, dtype=np.int64) if wide else
                    rng.standard_normal(min(left, MIB), dtype=np.float32) * np.float32(0.03))
            write(part.tobytes())
            left -= part.nbytes // 4
    lines = ["opset 17 ir 8", f'weights "p.weights.safetensors" sha256 "{checksum.hexdigest()}"']
    lines += [f"weight {n}: [{'i64' if wide else 'f32'}; {', '.join(map(str, s))}]" for n, s in weights.items()]
    last = code[-1].split()[1]
    lines += [f"net p(x: {source}) -> {result} {{", *("  " + c for c in code), f"  return {last}", "}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{path}: {offset / MIB:.1f} MiB wag, tensory: {len(weights)}, działania: {len(code)}")
    return path


# --- mierzony proces -------------------------------------------------------

def status(*keys):
    with open("/proc/self/status", encoding="ascii") as stream:
        fields = dict(line.split(":", 1) for line in stream)
    return [int(fields[k].split()[0]) / 1024 for k in keys]


def command(folder, action, source):
    """Argumenty aim. Wejście jest tak małe, że nie wpływa na pomiar."""
    options = ["--max-weights", "2047MiB", "--max-steps", "65536"]
    if action in ("build", "check"):
        return ["aim", action, str(source), *options]
    if action == "convert":
        return ["aim", "convert", str(source.with_suffix(".onnx")), "-o", str(source.with_name("k.aim")), *options]
    if action.startswith("multi-"):
        action = action.removeprefix("multi-")
        target = str(source.with_name("k.aim"))
        return (["aim", "convert", str(source.with_suffix(".onnx")), "--multi", "-o", target] if action == "convert"
                else ["aim", action, target])
    if action in ("verify", "verify-inny"):
        against = source.with_suffix(".onnx") if action == "verify" else source.with_name("inny.onnx")
        return ["aim", "verify", str(source), "--against", str(against), *options]
    path = source.with_suffix("." + action.removeprefix("run-"))
    tensor = "[" + json.dumps([0.5] * 1024) + "]" if "net p(x: [f32" in source.read_text(encoding="utf-8") else "[3]"
    return ["aim", "run", str(path), "--tensor", tensor, *options]


def child(args):
    sys.path.insert(0, args.repo)
    sys.argv = command(args.folder, args.action, Path(args.folder) / "p.aim")
    # Biblioteki ładują się w każdym poleceniu net. Ich pamięć podajemy osobno.
    import aim
    import aim_lang.net.cli  # noqa: F401
    if args.variant == "dysk":
        import wariant_dysk
        aim_lang.net.cli._build = wariant_dysk.build
    loaded, = status("VmRSS")
    tracer = Tracer(args.trace) if args.trace else None
    out, start = io.StringIO(), time.perf_counter()
    out.reconfigure = lambda **kwargs: None
    code = 0
    if tracer:
        tracer.start()
    with contextlib.redirect_stdout(out):
        try:
            aim.main()
        except SystemExit as exc:
            code = exc.code or 0
    if tracer:
        tracer.stop()
    seconds = time.perf_counter() - start
    peak, = status("VmHWM")
    result = {"kod": code, "szczyt_mib": round(peak, 1), "po_imporcie_mib": round(loaded, 1),
              "sekundy": round(seconds, 2), "wynik_sha256": sha256(out.getvalue().encode()).hexdigest()}
    if tracer:
        result["mapa"] = tracer.report()
    print(json.dumps(result), file=sys.__stdout__)


class Tracer:
    """Szczyt RSS i pamięć widoczna dla tracemalloc na granicy każdego wiersza wybranych funkcji.

    Zapis „5” do /proc/self/clear_refs zeruje VmHWM, więc każdy wiersz ma własny szczyt.
    Czas i rozmiary z tego trybu nie trafiają do tabel „przed i po”.
    """
    FILES = ("/aim_lang/net/build.py", "/aim_lang/net/cli.py", "/aim_lang/net/verify.py",
             "/aim_lang/net/wire.py", "/aim_lang/net/convert.py", "/wariant_dysk.py")

    def __init__(self, mode):
        self.mode, self.stack, self.rows = mode, [], []

    def start(self):
        if self.mode == "python":
            import tracemalloc
            tracemalloc.start()
        self.base = self.now()[1]
        sys.settrace(self.call)

    def stop(self):
        sys.settrace(None)

    def now(self):
        """Szczyt od poprzedniego odczytu i stan bieżący."""
        if self.mode == "python":
            import tracemalloc
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            return peak / MIB, current / MIB
        peak, current = status("VmHWM", "VmRSS")
        with open("/proc/self/clear_refs", "w", encoding="ascii") as stream:
            stream.write("5")
        return peak, current

    def close(self, frame_end=False):
        peak, current = self.now()
        for row in self.stack:
            if row:
                row["szczyt"] = max(row["szczyt"], peak)
        if self.stack and self.stack[-1]:
            self.stack[-1]["po"] = current
        return current

    def call(self, frame, event, arg):
        name = frame.f_code.co_filename
        if not name.endswith(self.FILES) or frame.f_code.co_name.startswith("<"):
            return None
        self.close()
        self.stack.append(None)
        return self.line

    def line(self, frame, event, arg):
        if event == "line":
            current = self.close()
            self.stack[-1] = {"plik": Path(frame.f_code.co_filename).name, "wiersz": frame.f_lineno,
                              "funkcja": frame.f_code.co_name, "glebokosc": len(self.stack) - 1,
                              "przed": current, "szczyt": current, "po": current}
            self.rows.append(self.stack[-1])
        elif event == "return":
            self.close()
            self.stack.pop()
        return self.line

    def report(self):
        """Połącz kolejne wykonania pętli w jeden wpis. Podaj wartości ponad stan początkowy."""
        rows, places = [], {}
        for row in self.rows:
            key = row["plik"], row["wiersz"], row["glebokosc"]
            for old in [k for k in places if k[2] > row["glebokosc"]]:
                del places[old]
            if key in places:
                old = places[key]
                old["szczyt"], old["po"] = max(old["szczyt"], row["szczyt"]), row["po"]
                old["razy"] += 1
            else:
                places[key] = {**row, "razy": 1}
                rows.append(places[key])
        for row in rows:
            for key in ("przed", "szczyt", "po"):
                row[key] = round(row[key] - self.base, 1)
        return rows


# --- sterowanie ------------------------------------------------------------

def measure(repo, source, action, trace=None, variant="-"):
    """Kopia programu w nowym katalogu, więc build nie trafia na stare pliki."""
    with tempfile.TemporaryDirectory(dir=source.parent.parent) as folder:
        for item in source.parent.iterdir():
            if action != "build" or item.suffix != ".onnx" and item.name != "p.safetensors":
                os.link(item, Path(folder) / item.name)
        call = [sys.executable, "-X", "utf8", __file__, "_proces", str(repo), folder, action, variant]
        if action in ("multi-check", "multi-build"):
            # Program multi powstaje w osobnym procesie, poza pomiarem.
            subprocess.run([*call[:-2], "multi-convert", variant], capture_output=True, check=True)
        done = subprocess.run(call + ([trace] if trace else []), capture_output=True, text=True,
                              env={**os.environ, **THREADS})
        if done.returncode or not done.stdout:
            return {"kod": done.returncode, "blad": done.stderr[-2000:]}
        # Biblioteki mogą dopisać po wyniku własne ostrzeżenia.
        result = json.loads([line for line in done.stdout.splitlines() if line.startswith("{")][-1])
        if done.stderr:
            result["stderr"] = done.stderr[-2000:]
        if action == "convert" or action.startswith("multi-"):
            result["pliki"] = {p.name: checksum(p) for p in sorted(Path(folder).glob("k.*"))}
        if action == "build":
            built = {p.suffix[1:]: p for p in Path(folder).iterdir()
                     if p.name in ("p.onnx", "p.safetensors")}
            result["pliki"] = {k: checksum(p) for k, p in sorted(built.items())}
            for path in built.values():
                target = source.parent / path.name
                if not target.exists():
                    shutil.move(path, target)
        return result


def changed_model(source):
    """Kopia modelu z jedną inną wagą. Środek pliku to zawsze dane wag."""
    target = source.with_name("inny.onnx")
    if target.exists():
        return
    shutil.copyfile(source.with_suffix(".onnx"), target)
    with target.open("r+b") as stream:
        stream.seek(target.stat().st_size // 2)
        part = stream.read(4)
        stream.seek(-4, os.SEEK_CUR)
        stream.write(bytes(b ^ 1 for b in part))


def checksum(path):
    value = sha256()
    with path.open("rb") as stream:
        while part := stream.read(MIB):
            value.update(part)
    return value.hexdigest()


def series(args):
    repos = dict(item.split("=", 1) for item in args.repo)
    for kind in args.ksztalt:
        for mib in args.mib:
            source = prepare(args.folder, kind, mib)
            for action in args.polecenie:
                if action == "verify-inny":
                    changed_model(source)
                for i in range(args.powtorz):
                    for label, repo in repos.items():
                        row = {"wersja": label, "ksztalt": kind, "wagi_mib": mib, "polecenie": action,
                               "powtorzenie": i + 1, **measure(repo, source, action, variant="dysk" if label == "dysk" else "-")}
                        print(row["wersja"], kind, mib, action, row.get("szczyt_mib"), row.get("sekundy"),
                              row.get("blad", ""), row.get("stderr", ""), flush=True)
                        with open(args.wynik, "a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def memory_map(args):
    source = prepare(args.folder, args.ksztalt[0], args.mib[0])
    action = args.polecenie[0]
    variant = "dysk" if args.dysk else "-"
    full = measure(args.repo[0], source, action, "rss", variant)
    python = measure(args.repo[0], source, action, "python", variant)
    if "mapa" not in full or "mapa" not in python:
        raise SystemExit(f"{full}\n{python}")
    print(f"# {action}, {args.ksztalt[0]}, {args.mib[0]} MiB wag. Wartości w krotnościach wag, ponad stan po imporcie.")
    print("# razem = RSS procesu, python = pamięć widoczna dla tracemalloc (bytes, NumPy, SafeTensors), "
          "natywna = różnica (protobuf, ONNX, ONNX Runtime)")
    print(f"{'miejsce':<34}{'szczyt':>8}{'po':>7}{'python':>8}{'natywna':>9}  razy")
    size = args.mib[0]
    for a, b in zip(full["mapa"], python["mapa"], strict=True):
        if a["szczyt"] - a["przed"] < size / 20 and abs(a["po"] - a["przed"]) < size / 20:
            continue
        place = "  " * a["glebokosc"] + f"{a['plik']}:{a['wiersz']} {a['funkcja']}"
        print(f"{place:<44}{a['szczyt'] / size:>8.2f}{a['po'] / size:>7.2f}{b['po'] / size:>8.2f}"
              f"{(a['po'] - b['po']) / size:>9.2f}  {a['razy']}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_proces":
        keys = ("repo", "folder", "action", "variant", "trace")
        return child(argparse.Namespace(**dict(zip(keys, sys.argv[2:] + [None]))))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tryb", choices=("przygotuj", "seria", "mapa"))
    parser.add_argument("folder", help="Katalog na sztuczne wagi, poza repozytorium")
    parser.add_argument("--repo", action="append", help="Katalog AIM, w trybie seria jako NAZWA=KATALOG")
    parser.add_argument("--ksztalt", nargs="+", default=["wiele"], choices=("jedna", "tablica", "wiele", "smol", "smol-r", "i64"))
    parser.add_argument("--mib", nargs="+", type=int, default=[128], help="Dla smol i smol-r podaj 513")
    parser.add_argument("--polecenie", nargs="+", default=["build"],
                        choices=("build", "check", "convert", "verify", "verify-inny",
                                 "multi-convert", "multi-check", "multi-build", "run-safetensors", "run-onnx", "run-aim"))
    parser.add_argument("--dysk", action="store_true", help="W trybie mapa użyj wariant_dysk.py. "
                        "W trybie seria tak samo działa wersja o nazwie dysk")
    parser.add_argument("--powtorz", type=int, default=3)
    parser.add_argument("--wynik", default="surowe.jsonl")
    args = parser.parse_args()
    if args.tryb == "przygotuj":
        for kind in args.ksztalt:
            for mib in args.mib:
                prepare(args.folder, kind, mib)
    elif args.tryb == "seria":
        series(args)
    else:
        memory_map(args)


if __name__ == "__main__":
    main()
