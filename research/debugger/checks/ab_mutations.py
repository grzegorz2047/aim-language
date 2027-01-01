"""Czy testy porównania A/B i mapy przyczyn oraz pomiaru i oceny głowic 17/4 i 17/5 łapią błędy? Psujemy kopię kodu w jednym miejscu naraz i uruchamiamy testy.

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
    ("B liczona inną drogą: osobna funkcja uwagi dla ostatniej warstwy", "ab.py", "            q, a, v, z = self._attend(l, x)\n",
     "            q, a, v, z = self._attend(l, x)\n            z = z + np.float32(1e-6) * (l == 2 and bool(host))\n"),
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
    ("17: bliźniak taki sam jak ciąg z powtórką", "glowice_17.py", "np.full((n, 1), START), first, same", "np.full((n, 1), START), same[:, 1:HALF + 1], same"),
    ("17: wspólne słowa w pierwszej połowie bliźniaka", "glowice_17.py", "np.setdiff1d(words, row[1:])", "words"),
    ("17: dawcy bez przydziału", "glowice_17.py", "donors[np.random.default_rng(order).permutation(n)]", "donors"),
    ("17: dawcy z powtórką", "glowice_17.py", 'given_other, n)["bez_powtorki"]', 'given_other, n)["powtorka"]'),
    ("17: średnia zawsze z głowicy 0", "glowice_17.py", "z[(p := parse_piece(h)).layer][:, p.index].mean(0)", "z[(p := parse_piece(h)).layer][:, 0].mean(0)"),
    ("17: te same średnie dla obu rodzajów ciągów", "glowice_17.py", "z = Batch(model).clean(ids).z\n", "z = Batch(model).clean(twins(model, *FIT)['powtorka']).z\n"),
    ("17: znane ciągi zamiast nowych", "glowice_17.py", "(41, 47, 43, 44, 45, 256)", "(31, 36, 37, 38, 39, 256)"),
    ("17: konkurent może być właściwym słowem", "glowice_17.py", "other[rows, target] = -np.inf", "pass"),
    ("17: suma logitów bez odjęcia przebiegu bez zmian", "glowice_17.py", "nll(one + two - base, target, n)", "nll(one + two, target, n)"),
    ("17: suma bez A liczona od przebiegu bez zmian", "glowice_17.py", "together(za, zab, zah,", "together(z0, zab, zah,"),
    ("17: wkład późnych głowic ze skali 1", "glowice_17.py", "* size[:, None]", ""),
    ("17: wystarcza jeden sposób wyłączania", "glowice_17.py", "for m in METHODS for k in kinds for key in keys]", "for m in METHODS[1:] for k in kinds for key in keys]"),
    ("17: wystarcza różnica wobec bliźniaka", "glowice_17.py", 'kinds=("roznica", "powtorka")):', 'kinds=("roznica",)):'),
    ("17: kontrola bez powtórki pominięta", "glowice_17.py", 'kinds=("roznica", "powtorka")):', 'kinds=("powtorka",)):'),
    ("17: porównanie z innymi głowicami bez bliźniaków", "glowice_17.py", '(X[m][h][key + "_r"] - X[m][h][key + "_n"] - X[m][other][key + "_r"] + X[m][other][key + "_n"])', '(X[m][h][key + "_r"] - X[m][other][key + "_r"])'),
    ("17: próg 0,35 zamiast 0,25", "glowice_17.py", "STRONG, WEAK, NATS, ROOM = 0.25", "STRONG, WEAK, NATS, ROOM = 0.35"),
    ("17: brak poprawki na liczbę zdań", "glowice_17.py", "LEVEL = 0.05 / CLAIMS", "LEVEL = 0.05"),
    ("17: przedział z niewłaściwych końców", "glowice_17.py", "[50 * LEVEL, 100 - 50 * LEVEL, 2.5, 97.5]", "[2.5, 97.5, 2.5, 97.5]"),
    ("17: miejsce sprawdzane tylko w natach", "glowice_17.py", "for r in room.values() for x in r.values()]) < ROOM", 'for r in room.values() for x in [r["u"]]]) < ROOM'),
    ("17: brak kierunku odwrotnego w P1b", "glowice_17.py", '"odwrotnie" if high(s) <= -NATS else ', ""),
    ("17: brak kierunku odwrotnego w P2", "glowice_17.py", '"odwrotnie" if high(dv) <= -WEAK else ', ""),
    ("17: „znika”, choć nie ma czego tracić", "glowice_17.py", "if not gone or not to_lose else", "if not gone else"),
    ("17: „nie zależy”, choć bez A nic nie zostaje", "glowice_17.py", "if inside(dv, WEAK) and low(va) >= WEAK else", "if inside(dv, WEAK) else"),
    ("17: brak pomiaru nie zatrzymuje oceny", "glowice_17.py", " or any(len(x) != n for x in lists)", ""),
    ("17: zamrożenie bez sprawdzenia wypchnięcia", "glowice_17.py", 'if not commit or not git("branch", "-r", "--contains", commit):', "if not commit:"),
    ("17: zamrożenie bez sprawdzenia sum", "glowice_17.py", 'if key != "zasady"):', "if False):"),
    ("17: drugi pomiar dozwolony", "glowice_17.py", "    if RAW.exists():", "    if False:"),
    ("17: ocena nie sprawdza startów", "glowice_17.py", '    for x in raw["starty"]:', "    for x in []:"),
    ("17: zmiana samego tekstu zasad niezauważona", "glowice_17.py", '("kod", "Kod"), ("zasady", "Zasady")', '("kod", "Kod"),'),
]
TESTS = {"batch.py": "test_causes", "glowice_17.py": "test_check_17"}


def test(folder, name="test_ab"):
    r = subprocess.run([sys.executable, "-B", "-m", "unittest", f"tests/{name}.py"], cwd=folder, capture_output=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}, timeout=300)
    return sorted({line.split()[1] for line in r.stderr.splitlines() if line.startswith(("FAIL:", "ERROR:"))}), r.returncode


def one(job, check=""):
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for name in ("netdbg", "tests", "web"):
            shutil.copytree(ROOT / name, folder / name, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "__main__.py", folder)
        shutil.copytree(HERE, folder / "checks", ignore=shutil.ignore_patterns("__pycache__", "*.json"))
        if job:
            _, name, good, bad = job
            path = folder / ("checks" if name == "glowice_17.py" else "netdbg") / name
            text = path.read_text("utf-8")
            if text.count(good) != 1:
                raise SystemExit(f"Nie znajduję jednego miejsca do zepsucia: {job[0]}")
            path.write_text(text.replace(good, bad), "utf-8")
        return test(folder, TESTS.get(job[1] if job else check, "test_ab"))


def main():
    for check in ("", *TESTS):
        failed, code = one(None, check)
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
