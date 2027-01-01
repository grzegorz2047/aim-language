"""Wyłącz po kolei każdą nową kontrolę kilku wyjść w kopii repozytorium i sprawdź, że testy to zauważą.

  python research/net-wyjscia/mutacje.py [FRAGMENT_OPISU]
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]
B, N, S, C, V, O, Z, X, D, M = (f"aim_lang/net/{n}.py" for n in (
    "branches", "build", "syntax", "convert", "verify", "origin", "sizes", "cli", "discover", "memory"))

# (opis, plik, fragment, zamiana). Pusta zamiana warunku to if False.
CHANGES = [
    # Zapis w programie.
    ("limit wyjść w zapisie", S, "if len(types) >= MAX_OUTPUTS:", "if False:"),
    ("limit nazw w return", S, "                if len(names) >= MAX_OUTPUTS:", "                if False:"),
    ("nawiasy przy jednym typie", S, "        if len(types) < 2:\n", "        if len(types) < 1:\n"),
    ("nawiasy przy jednej nazwie", S, "            if len(names) == count == 1:", "            if False:"),
    ("nazwa dwa razy w return", S, "                if self.token in names:", "                if False:"),
    ("tyle nazw, ile typów", S, "        if len(names) != count:", "        if False:"),
    # Odmowy dla grafu.
    ("zero wyjść", N, "    if not graph.output:\n", "    if False:\n"),
    ("limit wyjść w grafie", N, "    if len(graph.output) > MAX_OUTPUTS:", "    if False:"),
    ("to samo wyjście dwa razy", N, "        if name in seen:\n            raise ValueError(f\"Wyjście", "        if False:\n            raise ValueError(f\"Wyjście"),
    ("wejście wprost", N, "        if name in inputs or name in weights:", "        if name in weights:"),
    ("waga wprost", N, "        if name in inputs or name in weights:", "        if name in inputs:"),
    ("waga z programu wprost", N, "    initializers |= returned\n", ""),
    ("wyjście tylko z gałęzi", N, "        if name not in made:", "        if False:"),
    ("warunek jako wyjście", B, "        if value.name in tests:", "        if False:"),
    ("drugie wejście", C, "    if len(model.graph.input) != 1:", "    if False:"),
    ("brak wyjść w convert", C, "    if not model.graph.output:", "    if False:"),
    ("zbędne działania liczone od każdego wyjścia", N, "    used = {v.name for v in graph.output}\n", "    used = {v.name for v in graph.output} | {n.output[0] for n in graph.node}\n"),
    # Porównanie.
    ("ta sama liczba wyjść", V, "    if len(a.output) != len(b.output):", "    if False:"),
    ("kształt każdego wyjścia", V, "    if alike and len(yinfos) > 1 and yinfos != others:", "    if False:"),
    ("nazwa wyjścia przy różnicy budowy", V, "        if len(out_a) == len(out_b) > 1:", "        if False:"),
    ("nazwa wyjścia przy różnicy liczb", V, " | _output(self.graph, i)\n", "\n"),
    ("wyjście, do którego dotarła zmiana działania", V, '    if first and different and "output" not in first:', "    if False:"),
    ("ta sama optymalizacja sieci z if", X, "            check_same_optimized(original, model, cases, auto)", "            pass"),
    ("ta sama optymalizacja przy jednym wyjściu", X, '        elif has_if(original.graph) and proof["exact"]', '        elif several and has_if(original.graph) and proof["exact"]'),
    ("liczniki każdego wyjścia", V, "            if _record(self.stats[i], u, v, self.yinfos[i], index):", "            if _record(self.stats[i], u, v, self.yinfos[i], index) or i:"),
    ("pierwsza różnica, a nie ostatnia", V, "            if different is None:\n                different = _diff", "            if True:\n                different = _diff"),
    ("stały wynik osobno dla każdego", V, "            self.constant = [same and np.array_equal(first, u)\n", "            self.constant = [all(self.constant) and np.array_equal(first, u)\n"),
    ("klasy osobno dla każdego", V, "                self.classes[i] += 1", "                self.classes[0] += 1"),
    ("wyniki z if dla każdego wyjścia", V, "            state.finals = found[:len(self.outputs)]", "            state.finals = found[:1] * len(self.outputs)"),
    ("stałe wyjście zależne od danych", X, '            if item["constant_reference"] and item["position"] not in fixed]', "            if False]"),
    ("wyjście niezależne nie zatrzymuje", X, ' and item["position"] not in fixed]', "]"),
    ("żadne wyjście nie zależy od wejścia", X, '    if len(independent) == len(proof["finals"]):', "    if False:"),
    ("zależność przez warunek", B, "            uses = set(node.input)\n", '            uses = set(node.input) if node.op_type != "If" else set()\n'),
    ("zależność przez gałęzie", B, "                    uses.update(v.name for v in branch.output)\n", "                    pass\n"),
    # Nazwy.
    ("zamienione nazwy", X, "if owner.get(value.name, i) != i]", "if False]"),
    ("zamienione nazwy przy innych kształtach", X, "        if not swapped or len(model.graph.input) != 1:", "        if True:"),
    ("zamienione nazwy dają kod 1", X, " and not swapped\n", "\n"),
    ("nazwa oryginalna innego wyjścia", X, "for good in (name, converted[name])}", "for good in (converted[name],)}"),
    ("nazwa od konwertera innego wyjścia", X, "for good in (name, converted[name])}", "for good in (name,)}"),
    ("zamieniona nazwa nie jest zwykłą zmianą", X, 'if a.name != b.name and not (kind == "output" and i in wrong)]', "if a.name != b.name]"),
    ("poprawne nazwy wyjść mają pierwszeństwo", C, "    used = {name for name, _ in wanted if is_identifier(name)}\n", "    used = set()\n"),
    ("nazwy wyjść zajęte dla pozostałych", C, "    used |= set(names.values())\n", ""),
    # Wyjście użyte dalej i raporty.
    ("wyjście żyje do końca w fn", D, "for p in net.outputs", "for p in net.outputs[:1]"),
    ("wyjście żyje do końca w pamięci", M, "for p in net.outputs", "for p in net.outputs[:1]"),
    ("wagi każdego wyjścia", C, "    native, delegated = {p.name for p in net.outputs}, set()", "    native, delegated = {net.outputs[0].name}, set()"),
    ("NaN w każdym wyniku run", X, "        if not np.isfinite(y).all():\n            raise ValueError(f\"Wynik", "        if output is outputs[0] and not np.isfinite(y).all():\n            raise ValueError(f\"Wynik"),
    # --dim.
    ("wyjście tylko z rozmiaru", Z, "    return [name for name in names if name in reached and name not in data]", "    return [name for name in names if name in replaced]"),
    ("dowolne wyjście, nie tylko pierwsze", Z, "    for name in _only_sizes(graph, replaced):", "    for name in _only_sizes(graph, replaced)[:0]:"),
    ("stała z rozmiaru wagi", Z, "        if value.name in replaced:", "        if False:"),
    ("potrzebne działania od każdego wyjścia", Z, "    found = {v.name for v in graph.output}\n    for node in reversed(graph.node):\n        if node.output[0] in found and", "    found = {graph.output[0].name}\n    for node in reversed(graph.node):\n        if node.output[0] in found and"),
    ("każde wyjście zgodne z oryginałem", O, '(report["layers"], *final, *plain)', '(report["layers"], final[0], plain[0])'),
    ("osobny wpis każdego wyjścia", O, "finals, what, separate=True)", "finals, what, separate=not several) * len(finals)"),
    ("nazwa wyjścia przy różnicy z oryginałem", O, '                part["first_mismatch"].update(output=i, output_name=finals[i][0])', "                pass"),
]


def check(change):
    label, file, old, new = change
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        shutil.copytree(REPO / "aim_lang", folder / "aim_lang", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(REPO / "aim.py", folder)
        for name in ("tests/test_net_outputs.py", "docs/onnx-net-23.md", "examples/net/pomiar.aim"):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / name, folder / name)
        path = folder / file
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            return label, f"BŁĄD: fragment występuje {text.count(old)} razy"
        path.write_text(text.replace(old, new), encoding="utf-8")
        done = subprocess.run([sys.executable, "-m", "unittest", "tests.test_net_outputs"], cwd=folder,
                              capture_output=True, text=True, encoding="utf-8",
                              env={**os.environ, "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1"})
        failed = re.findall(r"^(?:FAIL|ERROR): (\w+)", done.stderr, re.M)
        return label, (", ".join(dict.fromkeys(failed)) or f"proces zakończony kodem {done.returncode}"
                       ) if done.returncode else "NIE WYKRYTO"


def main():
    chosen = [change for change in CHANGES if not sys.argv[1:] or sys.argv[1] in change[0]]
    with ThreadPoolExecutor(3) as pool:
        found = list(pool.map(check, chosen))
    for label, result in found:
        print(f"{label}: {result}")
    wrong = [label for label, result in found if result.startswith(("NIE", "BŁĄD"))]
    print(f"\nWyłączone kontrole: {len(found)}, niewykryte lub błędne: {len(wrong)}")
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main())
