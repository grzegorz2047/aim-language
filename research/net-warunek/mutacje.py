"""Wyłącz po kolei każdą nową kontrolę w kopii repozytorium i sprawdź, że testy to zauważą.

  python research/net-warunek/mutacje.py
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
B, N, V, S, C, X = (f"aim_lang/net/{n}.py" for n in ("branches", "build", "verify", "syntax", "convert", "cli"))

# (opis, plik, fragment, zamiana). Pusta zamiana warunku to if False.
CHANGES = [
    ("wspólny licznik działań w grafie", B, "if total > limits.steps:", "if False:"),
    ("licznik działań po rozwinięciu fn i if", N, "return 2 + sum(_size(s, sizes) for s in (*step.then, *step.other))", "return 1"),
    ("suma rozmiarów obejmuje else", B, "        result.graph.node.extend(other.node)\n", "        result.graph.node.extend(other.node[-1:])\n"),
    ("dokładnie dwie gałęzie", B, "if len(node.attribute) != 2 or {attr.name for attr in node.attribute} != set(NAMES):", "if False:"),
    ("atrybut jest grafem", B, 'if attr.type != A.GRAPH or not attr.HasField("g"):', "if False:"),
    ("pola działania If", B, '        _only(node, {"name", "op_type", "input", "output", "attribute"}, "Działanie If")\n', ""),
    ("pola atrybutu If", B, '            _only(attr, {"name", "type", "g"}, f"Atrybut If.{attr.name}")\n', ""),
    ("jeden warunek i jeden wynik", B, "if len(node.input) != 1 or len(node.output) != 1 or not node.output[0]:", "if False:"),
    ("porównanie tuż przed If", B, "if (test is None or test.op_type not in _COMPARISONS", "if False and (test is None or test.op_type not in _COMPARISONS"),
    ("samotne porównanie", B, "elif i not in pairs:", "elif node.op_type not in _COMPARISONS:"),
    ("wejścia podgrafu", B, "    if branch.input:", "    if False:"),
    ("wagi w gałęzi", B, "    if branch.initializer or branch.sparse_initializer:", "    if False:"),
    ("pola gałęzi", B, '    _only(branch, {"name", "node", "output", "value_info"}, f"Gałąź {name}")\n', ""),
    ("jeden wynik gałęzi", B, "    if not branch.node or len(branch.output) != 1:", "    if False:"),
    ("zagnieżdżony If", B, '    if any(node.op_type == "If" for node in branch.node):\n        raise ValueError("Zagn', '    if False:\n        raise ValueError("Zagn'),
    ("stała w gałęzi grafu", B, '        if node.op_type == "Constant":', "        if False:"),
    ("nieznane pola działania", B, "        if has_unknown(node) or any(map(has_unknown, node.attribute)):", "        if False:"),
    ("zwykłe reguły działań w gałęzi", B, "        check_node(node, limits)\n\n\ndef _check_scopes", "\n\ndef _check_scopes"),
    ("powtórzona nazwa w grafie", B, "            if name in names:", "            if False:"),
    ("odwołanie w przód i poza gałąź", B, "            if name not in scope:", "            if False:"),
    ("wynik powstaje w gałęzi", B, "                if branch.output[0].name not in local:", "                if False:"),
    ("opis typu obcej nazwy w gałęzi", B, "                if any(v.name not in local for v in branch.value_info):", "                if False:"),
    ("opis typu nazwy z gałęzi na zewnątrz", N, "            if v.name not in own:", "            if False:"),
    ("warunek użyty gdzie indziej", B, '        if node.op_type != "If" and not tests.isdisjoint(node.input):', "        if False:"),
    ("nieznane pola przed odczytem", C, "    refuse_unknown(model.graph)\n", ""),
    ("jedna wartość warunku", B, 'if test.dtype != "bool" or size != 1:', "if False:"),
    ("ten sam typ obu gałęzi", B, "if (a.dtype, a.shape) != (b.dtype, b.shape):", "if False:"),
    ("deklaracje typów w gałęziach", N, "        declared += [port(v, limits) for v in inner]\n", ""),
    ("obie gałęzie wpływają na wynik", N, "used.update(selects.get(node.output[0], node.input))",
     "used.update(node.input); used.update(b for _, _, b in selects.values()); used.update(a for a, _, _ in selects.values())\n"
     "        used.update(n.output[0] for n in graph.node)"),
    ("domena ai.onnx w gałęziach", N, "return *model.opset_import, *model.graph.node, *inner", "return *model.opset_import, *model.graph.node"),
    ("przywrócenie gałęzi po shapes_in", N, "            node.CopyFrom(before)\n", "            pass\n"),
    ("stała w gałęzi programu", N, 'if inside and step.op in ("constant", "vector_f32") and step.op not in fragments:', "if False:"),
    ("if w fn poza parserem", N, "    if any(isinstance(s, If) for fn in net.functions for s in fn.steps):", "    if False:"),
    ("wolne nazwy AIM", N, "        while name in occupied:\n            name += \"_\"\n        occupied.add(name)\n", ""),
    ("nazwy z gałęzi zajęte dla fn", N, "*(s.output for s in all_steps(named)),\n", "*(s.output for s in net.steps),\n"),
    ("if w fn w parserze", S, '        self.no_if = "Warunek if działa na razie tylko w net, a nie w funkcji fn."\n', ""),
    ("zagnieżdżony if w programie", S, '        self.no_if = "Warunek if wewnątrz innego if nie jest jeszcze obsługiwany."\n', ""),
    ("nazwa z gałęzi znika", S, "        values -= local\n", ""),
    ("nazwa z gałęzi pozostaje zajęta", S, "        self.hidden |= local\n", ""),
    ("wynik if zajęty w gałęzi", S, "        self.hidden.add(output)\n", ""),
    ("odstęp w znaku porównania", S, 'if self.token == "=" and self.pos == pos + 1:', 'if self.token == "=":'),
    ("wynik ostatniego let", S, "        elif not steps or first != steps[-1].output:", "        elif not steps:"),
    ("struktura sięga w głąb", V, "                    visit(branch.node, inner)\n", "                    inner.update({n: ('x',) for b in branch.node for n in b.output}); args.extend([()] * len(branch.node))\n"),
    ("wynik gałęzi w strukturze", V, "                    args[i] += origin(branch.output[0].name, inner),\n", ""),
    ("działania gałęzi w strukturze", V, "    nodes_a, nodes_b = list(flat_nodes(a)), list(flat_nodes(b))", "    nodes_a, nodes_b = ([((i,), n) for i, n in enumerate(g.node)] for g in (a, b))"),
    ("granica między gałęziami", V, "            if place_a != place_b:", "            if False:"),
    ("NaN w warunku", V, 'if value is not None and value.dtype.kind == "f" and np.isnan(value).any():', "if False:"),
    ("znacznik zgodny z warunkiem", V, "if state.values[test].size != 1 or bool(state.values[test].item()) != state.markers[k]:", "if False:"),
    ("osobny graf odtwarza gałąź", V, "            if state.markers[k] == chosen and _raw(", "            if False and _raw("),
    ("znacznik nie zmienia wyniku", V, "if _raw(u) != _raw(p.final) or _raw(v) != _raw(q.final):", "if False:"),
    ("błąd wybranej gałęzi zatrzymuje", V, "                if state.markers[k] == chosen:\n                    raise\n", ""),
    ("NaN w wybranej gałęzi zatrzymuje", V, 'forced = len(place) == 3 and chosen[place[0]] != (place[1] == "then")', "forced = len(place) == 3"),
    ("gałąź na siłę osobno", V, 'forced = len(place) == 3 and chosen[place[0]] != (place[1] == "then")', "forced = False"),
    ("licznik gałęzi na siłę", V, '                    layers[i]["forced_undefined"] += 1\n', ""),
    ("błąd tylko w jednym modelu", V, "                    if (u is None) != (v is None):", "                    if False:"),
    ("wybór po optymalizacji", V, "                if plain == quick:", "                if True:"),
    ("inny wybór przy tych samych liczbach", V, "if same and comparable and p.optimized != q.optimized:", "if False:"),
    ("zero prób to brak pokrycia", V, 'entry["complete"] = entry["then"] > 0 and entry["else"] > 0', 'entry["complete"] = True'),
    ("zdanie o braku pokrycia", X, '        if missing:\n            yield (f"  Brak', '        if False:\n            yield (f"  Brak'),
    ("stała jako waga w grafie pomocniczym", V, "    return {**{t.name: t for t in graph.initializer}, **constants}", "    return {t.name: t for t in graph.initializer}"),
    ("graf pomocniczy z samym wynikiem", V, "                if len(names) > 1:\n", "                if False:\n"),
    ("limit wag jednej gałęzi", V, "    if largest > MAX_BRANCH_WEIGHTS:", "    if False:"),
    ("limit łącznej pracy", V, "    if work > MAX_BRANCH_WORK:", "    if False:"),
    ("limit pracy liczy obie sesje gałęzi", V, "] * min(2, len(branch.node))", "]"),
    ("limit pracy liczy obie sieci", V, "    costs = [*left.costs(), *right.costs()]", "    costs = [*left.costs()]"),
    ("limit pracy liczy samą sesję", V, "work = copies + len(costs) * SESSION_WORK", "work = copies"),
    ("limit pracy liczy kolejne porcje", V, "    work *= -(-counted // size)\n", ""),
    ("limit pracy zna liczbę prób", V, "else min(GENERATED, total)\n", "else GENERATED\n"),
    ("co najmniej 16 prób w porcji", V, "min(GENERATED, MAX_BATCH // probe))", "1)"),
    ("porcja zależy od rozmiaru wyników", V, "copies)) // probe,", "copies)),"),
    ("porcja rośnie z rozmiarem kopii", V, ", min(MAX_BRANCH_WEIGHTS, copies)) //", ") //"),
    ("porcja nie większa niż limit kopii", V, "min(MAX_BRANCH_WEIGHTS, copies)", "copies"),
    ("każda własna próba przy dużych kopiach", V, "counted = total if copies > MAX_BRANCH_WEIGHTS else", "counted ="),
    ("umiarkowane kopie bez liczenia prób", V, "counted = total if copies > MAX_BRANCH_WEIGHTS else min(GENERATED, total)", "counted = total"),
    ("rozmiar wag w sesji, a nie w pliku", V, "prod(t.dims) * np.dtype(onnx.helper.tensor_dtype_to_np_dtype(t.data_type)).itemsize", "(len(t.raw_data) or t.ByteSize())"),
    ("próby niezaliczone przez optymalizację", X, 'if changed[name] else "")', 'if False else "")'),
    ("identity po let w gałęzi", S, 'short = not before and s.op == "identity"', 'short = s.op == "identity"'),
    ("sama nazwa jako gałąź", S, 'short = not before and s.op == "identity"', 'short = False and s.op == "identity"'),
    ("opcja tylko z wzorcem", X, 'if getattr(args, "require_branches", False) and not args.against:', "if False:"),
    ("jedna sesja naraz między gałęziami", V, "                session = None  # Najpierw zwolnij poprzednią kopię wag.\n", ""),
    ("jedna sesja naraz w gałęzi", V, "                    session = None\n                    session = make_session(self._branch(branch, [result])", "                    session = make_session(self._branch(branch, [result])"),
    ("jedna sesja naraz na końcu", V, "        session = None\n        session = make_session(self._marked(False))", "        session = make_session(self._marked(False))"),
    ("wyniki bez pamięci sesji", V, "    return [value.copy() for value in _run(*args)]", "    return _run(*args)"),
    ("treść błędu nie trzyma sesji", V, "                    failure = str(exc)\n", "                    failure = exc\n"),
    ("sieć wraca do swojej postaci", V, "                graph.node[i].CopyFrom(node)\n", "                pass\n"),
    ("wyjście sieci wraca do swojej postaci", V, "            graph.output.extend(saved.output)\n            for (i, *_), node", "            for (i, *_), node"),
    ("najwcześniejsza próba z błędem", V, "                    del states[j:]\n                    return\n", "                    del states[j:]\n                    states.clear()\n                    return\n"),
    ("błąd budowy sesji przed błędem próby", V, "        if broken:\n            raise ValueError(broken)\n        return states", "        return states"),
    ("błąd budowy gałęzi przed błędem całości", V, "            broken, states = str(exc), []", "            raise"),
    ("błąd wejścia po próbach sprzed niego", V, "        except ValueError as exc:\n            broken = str(exc)\n        if batch", "        except ZeroDivisionError as exc:\n            broken = str(exc)\n        if batch"),
    ("błąd wejścia zatrzymuje", V, "            raise ValueError(other_failure or failure or broken)", "            raise ValueError(other_failure or failure) if other_failure or failure else ValueError()"),
    ("wcześniejszy błąd drugiej sieci", V, "ValueError(other_failure or failure or broken)", "ValueError(failure or other_failure or broken)"),
    ("błąd zwykłego przebiegu", V, "                raise ValueError(program_failure or reference_failure)", "                break"),
    ("wcześniejszy błąd zwykłego przebiegu programu", V, "ValueError(program_failure or reference_failure)", "ValueError(reference_failure or program_failure)"),
    ("wymóg pokrycia", X, '    if getattr(args, "require_branches", False):', "    if False:"),
    ("wymóg pokrycia tylko na życzenie", X, '    if getattr(args, "require_branches", False):', "    if True:"),
    ("brak pokrycia zmienia ocenę", X, "graph_check[\"exact\"] and not unsettled,", 'graph_check["exact"] and not proof["constant_reference"],'),
    ("różnica przed brakiem pokrycia", X, 'return 0 if report["ok"] else (1 if not (proof["exact"] and graph_check["exact"]) else 2)', 'return 0 if report["ok"] else (2 if unsettled else 1)'),
    ("opcja nie znika poza net", "aim.py", "\n                                       or args.require_branches)", ")"),
    ("wartości trzymane do końca If", C, "for a in s.args) if hold else ()", "for a in s.args) if False else ()"),
    ("odmowa nazw funkcji", X, "        if (args.names or template) and has_if(original.graph):", "        if False:"),
]


def check(change):
    label, file, old, new = change
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        shutil.copytree(REPO / "aim_lang", folder / "aim_lang", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(REPO / "aim.py", folder)
        for name in ("tests/test_net_if.py", "docs/onnx-net-23.md", "examples/net/glosnosc.aim"):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / name, folder / name)
        path = folder / file
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            return label, f"BŁĄD: fragment występuje {text.count(old)} razy"
        path.write_text(text.replace(old, new), encoding="utf-8")
        done = subprocess.run([sys.executable, "-m", "unittest", "tests.test_net_if"], cwd=folder, capture_output=True,
                              text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
        failed = re.findall(r"^(?:FAIL|ERROR): (\w+)", done.stderr, re.M)
        return label, ", ".join(dict.fromkeys(failed)) if done.returncode else "NIE WYKRYTO"


def main():
    with ThreadPoolExecutor(3) as pool:
        found = list(pool.map(check, CHANGES))
    for label, result in found:
        print(f"{label}: {result}")
    missed = [label for label, result in found if result.startswith(("NIE", "BŁĄD"))]
    print(f"\nWyłączone kontrole: {len(found)}, niewykryte: {len(missed)}")
    return bool(missed)


if __name__ == "__main__":
    raise SystemExit(main())
