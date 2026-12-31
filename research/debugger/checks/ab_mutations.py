"""Czy testy porównania A/B i mapy przyczyn łapią błędy? Psujemy kopię kodu w jednym miejscu naraz i uruchamiamy testy.

    python research/debugger/checks/ab_mutations.py
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MISTAKES = [  # Opis, plik, dobry zapis, zepsuty zapis.
    ("strona B liczona z drobnym szumem", "ab.py", "        t.end = x\n        return t", "        t.end = x * np.float32(1 + 1e-7 * (id(self) % 2 or len(edits) % 2))\n        return t"),
    ("B liczona inną drogą: osobna funkcja uwagi dla ostatniej warstwy", "ab.py", "            a, v, z = self.attention(l, x)\n",
     "            a, v, z = self.attention(l, x)\n            z = z + np.float32(1e-6) * (l == 2 and bool(host))\n"),
    ("stan po uwadze i po MLP zamienione miejscami", "ab.py", "[relative(a.mid[l], b.mid[l]), relative(a.resid[l + 1], b.resid[l + 1])]", "[relative(a.resid[l + 1], b.resid[l + 1]), relative(a.mid[l], b.mid[l])]"),
    ("różnica przesunięta o warstwę", "ab.py", "relative(a.resid[l + 1], b.resid[l + 1])]", "relative(a.resid[l], b.resid[l])]"),
    ("pierwsza różnica szuka najpierw po słowach", "ab.py", "    for n, row in enumerate(rows):\n        for word, v in enumerate(row):\n            if v > 0 and v >= limit:",
     "    for word in range(len(rows[0])):\n        for n, v in enumerate(r[word] for r in rows):\n            if v > 0 and v >= limit:"),
    ("próg pominięty", "ab.py", "if v > 0 and v >= limit:", "if v > 0:"),
    ("różnica dzielona tylko przez wielkość A", "ab.py", "(np.linalg.norm(a, axis=-1) + np.linalg.norm(b, axis=-1)) / 2", "np.linalg.norm(a, axis=-1)"),
    ("odległość w jedną stronę", "ab.py", "((np.exp(a) - np.exp(b)) * (a - b)).sum(-1)", "(np.exp(a) * (a - b)).sum(-1)"),
    ("znak zmiany szansy odwrócony", "ab.py", "change[n] = chances[1] - chances[0]", "change[n] = chances[0] - chances[1]"),
    ("znak na jednej liście odwrócony", "ab.py", "stay - moved if host else moved - stay", "moved - stay if host else moved - stay"),
    ("listy zamienione miejscami", "ab.py", "lists[1 - host][p][n] =", "lists[host][p][n] ="),
    ("odległość liczona od złej strony", "ab.py", "aim, stay = pair.logs[1 - host], chances[host]", "aim, stay = pair.logs[host], chances[host]"),
    ("podmiana bierze wynik z tej samej strony", "ab.py", "self.runs[host], self.runs[1 - host]", "self.runs[host], self.runs[host]"),
    ("podmiana głowicy pomija ostatnie słowo", "ab.py", "z[heads] = donor.z[l][heads]", "z[heads, :-1] = donor.z[l][heads, :-1]"),
    ("podmiana zawsze głowicy 0", "ab.py", "z[heads] = donor.z[l][heads]", "z[0] = donor.z[l][0]"),
    ("podmiana MLP nic nie robi", "ab.py", 'donor.act[l] if f"L{l}.MLP" in parts else ', ""),
    ("start o warstwę za późno", "ab.py", "for p in parts)\n        if self.differ", "for p in parts)\n        start = min(start + 1, side.model.cfg.layers)\n        if self.differ"),
    ("zmiana wpisana do stanu nie jest przywracana", "ab.py", "[e for e in donor.edits if e.piece.layer == l], donor.others", "here, others"),
    ("odcięcie od odpowiedzi nie jest przywracane", "ab.py", 'donor.edits if "out" in parts else edits', "edits"),
    ("brak pomiaru zapisany jako zero", "ab.py", "np.full((N, 2), np.nan)", "np.zeros((N, 2))"),
    ("po przerwaniu zostaje niepełne zdanie", "ab.py", "                    v[rest] = np.nan\n", "                    pass\n"),
    ("część taka sama w obu dostaje wynik zero", "ab.py", "if p not in different and gone", "if False and gone"),
    ("ujemne wartości ucięte do zera", "ab.py", "lists[1 - host][p][n] = dist[n] - float(distance(aim, logs).mean())", "lists[1 - host][p][n] = max(0, dist[n] - float(distance(aim, logs).mean()))"),
    ("lista ułożona według wielkości bez znaku", "ab.py", '-(r["gone"]["effect"] or 0)', '-abs(r["gone"]["effect"] or 0)'),
    ("śledzone słowo zależy od kolejności stron", "ab.py", "(abs(p - q) if (p != q).any() else p).argmax()", "p.argmax()"),
    ("miejsce innej odpowiedzi: pierwsza warstwa zamiast „na stałe”", "ab.py", "int(same[-1]) + 1 if len(same) else 0", "int(column.argmax())"),
    ("wagi i zmiany naraz dozwolone", "ab.py", "if differ and (a.rows", "if False and (a.rows"),
    ("przywracanie wag pomija normalizację", "weights.py", 'ATTENTION, MLP = ("n1", "q"', 'ATTENTION, MLP = ("q"'),
    ("przywracanie wag pomija macierz V", "weights.py", '"k", "v", "o")', '"k", "o")'),
    ("zaokrąglenie: jeden krok na cały wiersz", "weights.py", "GROUP = 32", "GROUP = 4096"),
    ("zaokrąglenie: krok dzielony przez 8 zamiast 7", "weights.py", "np.float32(2 ** (bits - 1) - 1)", "np.float32(2 ** (bits - 1))"),
    ("zaokrąglenie w dół", "weights.py", "np.rint(part", "np.floor(part"),
    ("zaokrąglenie zmienia też model A", "weights.py", "    new = fork(model)\n    for part in parse_parts", "    new = model\n    for part in parse_parts"),
    ("mapa: wynik głowicy zmieniony o 0,1%", "batch.py", "        return a, a @ project(L.v, c.groups)[:, self.groups]", "        return a, (a @ project(L.v, c.groups)[:, self.groups]) * np.float32(1.001)"),
    ("mapa: MLP bez normalizacji", "batch.py", "* L.n2\n        return multiply", "* np.float32(1.002)\n        return multiply"),
    ("mapa: wyłączona zawsze głowica 0", "batch.py", "z[:, h] = 0 if value is None else value", "z[:, 0] = 0 if value is None else value"),
    ("mapa: błąd liczony dla sąsiedniego słowa", "batch.py", "y = x[b[s:s + 1024], i[s:s + 1024]]", "y = x[b[s:s + 1024], i[s:s + 1024] - 1]"),
]


def test(folder, name="test_ab"):
    r = subprocess.run([sys.executable, "-B", "-m", "unittest", f"tests/{name}.py"], cwd=folder, capture_output=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}, timeout=300)
    return sorted({line.split()[1] for line in r.stderr.splitlines() if line.startswith(("FAIL:", "ERROR:"))}), r.returncode


def one(job):
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for name in ("netdbg", "tests", "web"):
            shutil.copytree(ROOT / name, folder / name, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "__main__.py", folder)
        if job:
            _, name, good, bad = job
            path = folder / "netdbg" / name
            text = path.read_text("utf-8")
            if text.count(good) != 1:
                raise SystemExit(f"Nie znajduję jednego miejsca do zepsucia: {job[0]}")
            path.write_text(text.replace(good, bad), "utf-8")
        return test(folder, "test_causes" if job and job[1] == "batch.py" else "test_ab")


def main():
    failed, code = one(None)
    if code:
        sys.exit(f"Testy nie przechodzą bez psucia: {failed}")
    with ThreadPoolExecutor(3) as pool:
        found = list(pool.map(one, MISTAKES))
    rows = [{"blad": job[0], "plik": job[1], "zlapany": bool(code), "testy": tests} for job, (tests, code) in zip(MISTAKES, found)]
    for r in rows:
        print("złapany   " if r["zlapany"] else "PRZEOCZONY", r["blad"], "·", ", ".join(r["testy"][:3]))
    print(f"Złapane: {sum(r['zlapany'] for r in rows)} z {len(rows)}")
    (HERE / "ab_mutations.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")


if __name__ == "__main__":
    main()
