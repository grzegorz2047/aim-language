"""Takes the two printed outputs out of the session record, checks the sum of the table, and recounts the two questions with other code."""
import hashlib, json, random, sys
from pathlib import Path
here = Path(__file__).parent
def strings(x):
    if isinstance(x, str): yield x
    elif isinstance(x, dict):
        for v in x.values(): yield from strings(v)
    elif isinstance(x, list):
        for v in x: yield from strings(v)
if len(sys.argv) > 1:
    for line in open(sys.argv[1], encoding="utf-8"):
        if "ef6050ce4caff2d037709359740107b026a33101043a3c8e91a9f077b8d610ce" not in line or "TEXTS 64 HEADS 63" not in line: continue
        for t in strings(json.loads(line)):
            if "TEXTS 64 HEADS 63\n" not in t or "pair, to marks own | " not in t: continue
            L = [x[2:] if x.startswith("  ") else x for x in t.split("\n")]
            i = next(k for k, x in enumerate(L) if x.startswith("TEXTS 64")); j = next(k for k, x in enumerate(L) if x.startswith("WNIOSEK: brak")); (here / "uwaga.log").write_text("\n".join(L[i - 1:j + 1]) + "\n", "utf-8", newline="\n")
            i = next(k for k, x in enumerate(L) if x.startswith("pair, to marks own | ")); (here / "tabela.txt").write_text("\n".join(L[i:i + 65]) + "\n", "utf-8", newline="\n")
b = (here / "tabela.txt").read_bytes(); print("table", hashlib.sha256(b).hexdigest()); rows = [[float(y) for y in x.split()] for x in b.decode().split("\n")[1:-1]]; n = len(rows); print("texts", n)
g = random.Random(77); draws = [[g.randrange(n) for _ in range(n)] for _ in range(10000)]
for name, a, p in (("other neurons, marks", 1, 0), ("random, marks", 2, 0), ("other neurons, first", 4, 3), ("random, first", 5, 3)):
    s = sorted(sum(rows[i][a] for i in d) / sum(rows[i][p] for i in d) for d in draws); print(f"{name}: {sum(r[a] for r in rows) / sum(r[p] for r in rows):.3f} [{s[250]:.3f} {s[9749]:.3f}]", "texts with the sign of the pair", sum(r[a] * r[p] > 0 for r in rows))
