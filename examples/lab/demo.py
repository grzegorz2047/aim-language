"""Uruchom samodzielny model AIM i dobierz stanowiska drukarskie na zmianę."""
import argparse
from bisect import bisect_left
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort


HERE = Path(__file__).resolve().parent
LIMITS = re.compile(r'(<script id="limits" type="application/json">).*?(</script>)', re.DOTALL)


class Planner:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        except Exception as error:
            raise ValueError(f"Nie można wczytać programu {path}.") from error
        if {v.name for v in self.session.get_inputs()} != {"input", "state", "final"}:
            raise ValueError("Użyj modelu z opcją --stream.")

    def ask(self, jobs, risk):
        if not 0 <= jobs <= 255 or not 0 <= risk <= 15:
            raise ValueError("Podaj liczbę zleceń od 0 do 255 i ryzyko od 0 do 15.")
        result, status, _, done = self.session.run(
            ["output", "status", "state_out", "halted"],
            {"input": np.array([jobs, risk], np.uint8), "state": np.empty(0, np.float32),
             "final": np.array(True)})
        answer = result.tobytes()
        if status.item() or not done.item() or answer not in {b"-\n", b"0\n", b"1\n", b"2\n",
                                                               b"3\n", b"4\n"}:
            raise ValueError("Nieoczekiwany wynik modelu drukarni.")
        return int(answer) if answer != b"-\n" else None

    def limit(self, risk, machines):
        """Znajdź ostatni dopuszczalny rozmiar partii. Pytamy tylko model ONNX."""
        return bisect_left(range(1, 256), True,
                           key=lambda jobs: (self.ask(jobs, risk) or 5) > machines)

    def report(self, jobs, risk):
        n = self.ask(jobs, risk)
        if n is None:
            return "Pusta kolejka."
        if n:
            bound = self.limit(risk, n)
            unit = "stanowisko" if n == 1 else "stanowiska"
            return f"Włącz {n} {unit} • limit partii {bound} • zapas {bound-jobs}"
        bound = self.limit(risk, 4)
        return f"Brak planu • limit 4 stanowisk {bound} • odłóż co najmniej {jobs-bound}"


def refresh(planner, path):
    limits = [[planner.limit(r, m) for m in range(1, 5)] for r in range(16)]
    html = path.read_text("utf-8")
    page, count = LIMITS.subn(lambda m: m[1]+json.dumps(limits)+m[2], html)
    if count != 1:
        raise ValueError("Brakuje pojedynczej tabeli limits w pliku HTML.")
    path.write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="?", type=int, default=100, help="Liczba zleceń 0…255")
    parser.add_argument("risk", nargs="?", type=int, help="Jeden poziom 0…15 lub wszystkie po pominięciu")
    parser.add_argument("--model", default=HERE / "press.opt.stream.onnx", type=Path)
    parser.add_argument("--refresh", action="store_true", help="Odśwież tabelę wyników w press.html")
    args = parser.parse_args()
    try:
        oracle = Planner(args.model)
        if args.refresh:
            refresh(oracle, HERE / "press.html")
        print(f"Drukarnia • partia {args.jobs} • zmiana 8 h • próg 95%")
        for r in range(16) if args.risk is None else [args.risk]:
            print(f"{r:2}  {oracle.report(args.jobs, r)}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"demo: {error}\n")
