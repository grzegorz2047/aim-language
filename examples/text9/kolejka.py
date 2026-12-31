"""Próba 10 000 notatek na rzeczywistych plikach TXT i CSV w katalogu tymczasowym."""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.text.queue import pending, process


def peak_bytes():
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [("size", w.DWORD), ("faults", w.DWORD), ("peak", c.c_size_t),
                        ("rest", c.c_size_t*7)]
        c.windll.kernel32.GetCurrentProcess.restype = w.HANDLE
        values = Counters()
        handle = c.windll.kernel32.GetCurrentProcess()
        if c.windll.psapi.GetProcessMemoryInfo(w.HANDLE(handle), c.byref(values), c.sizeof(values)):
            return values.peak
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == "darwin" else 1024)


def study(count=10_000):
    phrases = (HERE / "notatka.txt").read_text("utf-8").splitlines()
    report = {"python": sys.version.split()[0], "cpu": platform.processor(),
              "system": platform.system(), "method": "ngram"}
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for kind in ("txt", "csv"):
            src, work = base / ("input." + kind), base / kind

            def note(i):
                return f"{i}. {phrases[i%len(phrases)]}"
            with src.open("w", encoding="utf-8", newline="") as out:
                if kind == "csv":
                    writer = csv.writer(out)
                    writer.writerow(["text"])
                for i in range(count):
                    if kind == "csv":
                        writer.writerow([note(i)])
                    else:
                        out.write(note(i)+"\n")
            started = perf_counter()
            first = process(src, work, limit=137)
            data = process(src, work)
            seconds = perf_counter()-started
            if (not data["complete"] or data["rows"] != count
                    or data["processed"] + first["processed"] != count):
                raise ValueError("Niepoprawne wznowienie.")
            seen = 0
            for index, row in enumerate(pending(work)):
                if index + 1 != row["id"] or row["text"] != note(index):
                    raise ValueError("Brak, powtórzenie lub zmiana kolejności.")
                seen += 1
            if seen != count:
                raise ValueError("Niekompletna kolejka.")
            report[kind] = dict(data, first=first["processed"], seconds=round(seconds, 4),
                                database_bytes=(work/"queue.sqlite").stat().st_size,
                                verified_in_order=seen)
    report["process_peak_bytes"] = peak_bytes()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(study(), indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text+"\n")
    print(text)
