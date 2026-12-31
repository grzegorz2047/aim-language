"""Tabele Markdown z surowe.jsonl: mediana i rozrzut szczytu RAM, krotność wag i czas."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

rows = [json.loads(line) for line in open(sys.argv[1] if len(sys.argv) > 1 else
                                         Path(__file__).with_name("surowe.jsonl"), encoding="utf-8")]
# verify-inny celowo porównuje różne modele. convert i verify zawsze piszą na stderr przypomnienie o próbach.
bad = [r for r in rows if "blad" in r or bool(r["kod"]) != (r["polecenie"] == "verify-inny")]
groups, files, answers = defaultdict(list), defaultdict(set), defaultdict(set)
for r in rows:
    key = r["polecenie"], r["ksztalt"], r["wagi_mib"]
    groups[(*key, r["wersja"])].append(r)
    if "pliki" in r:
        files[key].add(json.dumps(r["pliki"]))
    if r["polecenie"].startswith(("run", "verify")):
        answers[r["polecenie"].split("-")[0] if r["polecenie"] != "verify-inny" else "inny",
                r["ksztalt"], r["wagi_mib"]].add(r["wynik_sha256"])
versions = [v for v in dict.fromkeys(r["wersja"] for r in rows)]
print("| polecenie | program | wagi MiB |" + "".join(f" {v} MiB | × wag | s |" for v in versions))
print("|---|---|--:|" + "--:|--:|--:|" * len(versions))
for key in dict.fromkeys(k[:3] for k in groups):
    line = f"| {key[0]} | {key[1]} | {key[2]} |"
    for version in versions:
        found = groups.get((*key, version))
        if not found:
            line += " – | – | – |"
            continue
        peaks = [r["szczyt_mib"] for r in found]
        base = median(r["po_imporcie_mib"] for r in found)
        line += (f" {median(peaks):.0f} | {(median(peaks) - base) / key[2]:.1f} |"
                 f" {median(r['sekundy'] for r in found):.1f} |")
    print(line)
print()
print("Przebiegi:", len(rows), "błędne:", len(bad), "powtórzenia:", sorted({len(v) for v in groups.values()}))
print("Największy rozrzut szczytu w grupie:",
      max(round(max(p) - min(p), 1) for p in ([r["szczyt_mib"] for r in v] for v in groups.values())), "MiB")
print("RAM po samym imporcie bibliotek:", median(r["po_imporcie_mib"] for r in rows), "MiB")
print("Zestawy plików build, convert i multi z jednym wspólnym wynikiem:", sum(len(v) == 1 for v in files.values()), "z", len(files))
print("Programy z jednym wspólnym wynikiem run lub verify:", sum(len(v) == 1 for v in answers.values()), "z", len(answers))
