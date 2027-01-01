"""Wyłącz po kolei każdą nową kontrolę --dim w kopii repozytorium i sprawdź, że testy to zauważą.

  python research/net-dim/mutacje.py [FRAGMENT_OPISU]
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
B, S, P, O, C = (f"aim_lang/net/{n}.py" for n in ("build", "sizes", "precompute", "origin", "cli"))

# (opis, plik, fragment, zamiana). Pusta zamiana warunku to if False.
CHANGES = [
    # Zapis opcji i wejście.
    ("zapis bez nazwy", S, "        if not key:\n", "        if False:\n"),
    ("liczba od 1", S, 'or not number.strip("0"):', "or False:"),
    ("tylko cyfry 0-9", S, 're.fullmatch("[0-9]+", number)', 're.fullmatch(r"\\d+", number)'),
    ("wymiar podany dwa razy", S, "        if key in pairs:", "        if False:"),
    ("bardzo długa liczba", S, "        if len(number) > 18:", "        if False:"),
    ("nazwa i zarazem numer", S, "        if numbered and (int(place[2]), \"\") in open_dims(source):", "        if False:"),
    ("nazwa równa własnemu numerowi", S, 'numbered and (int(place[2]), "") in open_dims(source):', "numbered:"),
    ("numer spoza wejścia", S, "    if i >= len(dims):", "    if False:"),
    ("wymiar już stały", S, '    if dims[i].WhichOneof("value") == "dim_value":', "    if False:"),
    ("numer wymiaru z nazwą", S, "    if dims[i].dim_param:", "    if False:"),
    ("wejście bez liczby wymiarów", S, '    if not source.type.tensor_type.HasField("shape"):', "    if False:"),
    ("limit wymiaru", S, "        if size > limits.elements:", "        if False:"),
    ("brakujący wymiar i limit całego wejścia", S, "    source_port(source, limits)  #", "    #"),
    ("zero to nie brak wymiaru", B, 'if dim.WhichOneof("value") != "dim_value"]', "if not dim.dim_value]"),
    ("bezpieczny przykład dla powłoki", B, "    if all(isinstance(key, str) and re.fullmatch(r\"[\\w.:+][\\w.:+*/, ()-]*\", key) for key in keys):", "    if True:"),
    ("podpowiedź o --dim", B, '        raise OpenInput(str(exc), dims_hint(value_info)) from None', "        raise"),
    ("--dim z --multi", C, '        if getattr(args, "dim", None):\n            raise', "        if False:\n            raise"),
    ("--dim w verify bez --against", C, 'if getattr(args, "dim", None) and action == "verify" and not args.against:', "if False:"),
    ("--dim w verify zwykłego programu", "aim.py", " or args.dim):", "):"),
    # Opisy z pliku i wymiary z działań.
    ("sprzeczny typ w opisie", S, "    if (tensor.elem_type != known.elem_type or len(given)", "    if (len(given)"),
    ("sprzeczna liczba wymiarów", S, "or len(given) != len(shape)\n", "\n"),
    ("sprzeczny wymiar", S, "any(a is not None and a != b for a, b in zip(given, shape))", "False"),
    ("zapisane zero w opisie", S, 'given = [dim.dim_value if dim.WhichOneof("value") == "dim_value" else None', "given = [dim.dim_value or None"),
    ("opisy w gałęziach", S, "                for value in (*branch.value_info, *branch.output):\n", "                for value in ():\n"),
    ("wynik gałęzi bez typu", S, '                    if value.HasField("type"):', "                    if True:"),
    ("działanie spoza listy w komunikacie", S, "            obstacle = self.obstacle(node)\n", "            obstacle = None\n"),
    ("działanie spoza listy na stałych", S, "                    and not self.values.sized.isdisjoint(uses)):", "                    ):"),
    ("działanie z gałęzi w komunikacie", S, "            self.branched.add(name)\n", "            pass\n"),
    ("warunek if jako rozmiar", S, "self.made[uses[0]].input if uses[0] in self.made else ()", "()"),
    ("wynik if jako rozmiar", S, "        self.made[node.output[0]] = node\n", ""),
    ("działanie spoza listy i dane", S, "                return None  # Wejście sieci, czyli dane.\n", "                continue\n"),
    ("działanie spoza listy dalej w sieci", S, "            waiting += uses\n", ""),
    ("program ze zmiennym wymiarem", C, "        except OpenInput as exc:\n", "        except ZeroDivisionError as exc:\n"),
    ("opis nieznanego tensora", S, "        if value.name not in own:\n            raise ValueError(f\"Nieznany tensor ONNX {value.name!r}.\")", "        if value.name not in own:\n            continue"),
    ("limit kształtu każdego wyniku", S, "        _check_shape(name, kind.tensor_type.elem_type, shape, self.limits)\n", ""),
    ("suma rozmiarów oryginału", S, "        if self.total > 4 * self.limits.elements:", "        if False:"),
    ("porównania bez kształtu w ONNX", S, '"Less" if node.op_type in ("LessOrEqual", "GreaterOrEqual") else node.op_type', "node.op_type"),
    ("ogromny kształt przed wnioskowaniem", S, "            if largest > self.limits.elements:", "            if False:"),
    ("wymiar zależny od danych", S, 'if not kind.tensor_type.HasField("shape") or any(', "if False and any("),
    ("liczba elementów w Reshape", S, "math.prod(shape) != math.prod(shape_of(kinds[node.input[0]]))", "False"),
    ("zgodne gałęzie if", S, "        match_ifs({node.output[0]: names}, self.ports(*names))\n", ""),
    ("zwykłe kontrole znikających działań", S, "        check_sizes(node, self.ports(*node.input, name))\n", ""),
    ("zły typ argumentu", S, "except onnx.checker.ValidationError as exc:", "except ZeroDivisionError as exc:"),
    ("liczba zamiast listy wymiarów", S, ".reshape(-1).tolist()), default=0)", ".tolist()), default=0)"),
    ("opis inny niż tensor", S, """        raise ValueError(f"Opis wyniku {value.name!r} w pliku ONNX nie mówi, że to tensor.")""", "        return"),
    ("największy koniec w Shape", B, ' and op != "Shape"', ""),
    ("zwykłe dzielenie całkowite", S, '        elif node.op_type in ("Div", "Mod") and kind.tensor_type.elem_type not in _FLOATS:', "        elif False:"),
    # Lista działań i co wolno policzyć.
    ("działania spoza AIM", B, "and op not in GRAPH_OPS and op not in extra", "and op not in GRAPH_OPS and not extra"),
    ("pojedyncza liczba w ConstantOfShape", B, 'if attr.name != "value" or attr.type != A.TENSOR or math.prod(attr.t.dims) != 1:', "if False:"),
    ("NaN w ConstantOfShape", B, "            _check_tensor(attr.t, limits)\n        return", "        return"),
    ("waga jako wejście", S, "        if tensor.name in inputs:", "        if False:"),
    ("NaN w wagach", S, "        _check_tensor(tensor, limits)\n    if has_if", "    if has_if"),
    ("Shape w gałęzi", S, "            if len(place) == 3:", "            if False:"),
    ("warunku if nie liczymy", S, "(not inside and name not in self.tests and", "(not inside and"),
    ("gałęzi if nie liczymy", S, "(not inside and name not in self.tests and", "(name not in self.tests and"),
    ("zbędne już w oryginale", S, "        if node.output[0] not in before:", "        if False:"),
    ("zbędna waga oryginału", S, "if t.name in after or t.name not in before)", "if t.name in after)"),
    ("wyjście zależne tylko od rozmiaru", S, "    if graph.output[0].name in replaced:", "    if False:"),
    ("ułamki tylko w miejscu działania spoza AIM", S, "or not _translatable(node, limits)):", "or True):"),
    ("liczby całkowite zawsze", S, "not in _FLOATS\n                                          or not _translatable(node, limits)):", "is None\n                                          or not _translatable(node, limits)):"),
    ("stałe bez rozmiarów zostają", S, "        if name in walk.values.sized and (", "        if walk.values.known(name) and name not in walk.fixed and ("),
    ("kontrola przed liczeniem", S, "    _check_nodes(source, limits)\n    graph = source.graph\n", "    graph = source.graph\n"),
    # Liczenie.
    ("limit sumy policzonych wartości", P, "        if self.used > self.limits.bytes:", "        if False:"),
    ("dzielenie przez zero", P, "            if (b == 0).any():", "            if False:"),
    ("przepełnienie dzielenia", P, 'if a.dtype.kind == "i" and (b == -1).any() and (a == np.iinfo(a.dtype).min).any():', "if False:"),
    ("zakres Range", P, '        if node.op_type == "Range" and not all(', '        if False and not all('),
    ("rozmiar inny niż zapowiedziany", P, "        if value.dtype != dtype or value.shape != shape:", "        if False:"),
    ("zrozumiały błąd liczenia", P, "        except Exception as exc:\n", "        except ZeroDivisionError as exc:\n"),
    ("granice Shape", P, 'size[ends.get("start", 0):ends.get("end")]', "size"),
    # Zgodność budowy z oryginałem.
    ("typ wejścia", O, "    if opened.elem_type != bound.elem_type or", "    if"),
    ("wymiary wejścia", O, "        if size is None or after.dim_value != size:", "        if False:"),
    ("wersja, wejście i wyjście", O, '        refuse("inna wersja, wejście lub wyjście")', "        pass"),
    ("nazwy oryginału", O, '        refuse("powtórzone nazwy w oryginale")', "        pass"),
    ("to samo działanie", O, "        if original is None or _node(original) != _node(node):", "        if original is None:"),
    ("atrybuty działania", O, "tuple(node.output), _attributes(node))", "tuple(node.output))"),
    ("wnętrze gałęzi", O, '    if node.op_type != "If":\n        return key\n', "    return key\n"),
    ("kolejność działań", O, "        if place <= last:", "        if False:"),
    ("powtórzona waga", O, "        if name in stored:", "        if False:"),
    ("ta sama waga", O, "            if _tensor_key(weights[name]) != _tensor_key(tensor):", "            if False:"),
    ("stała i działanie naraz", O, "elif name in kept or name not in sizes", "elif name not in sizes"),
    ("stała zależna od danych", O, "or name not in sizes or name in tests:", "or name in tests:"),
    ("stała zamiast warunku", O, "or name not in sizes or name in tests:", "or name not in sizes:"),
    ("nieznane działanie daje dane", O, "(node.op_type not in PRECOMPUTED or not data.isdisjoint(node.input))", "not data.isdisjoint(node.input)"),
    ("brak potrzebnej rzeczy", O, "        if name in after and not present:", "        if False:"),
    ("pozostawiona zbędna rzecz", O, "        if name not in after and name in before and present:", "        if False:"),
    ("usunięta zbędna rzecz oryginału", O, "        if name not in before and not present:", "        if False:"),
    ("kontrola budowy w poleceniu", C, "        built = check_structure(sized, pairs)\n", "        built = {}\n"),
    # Ta sama sieć po optymalizacji.
    ("porównanie po optymalizacji w poleceniu", C, "            check_optimized(sized, model, cases, auto)  #", "            pass  #"),
    ("różnica tylko po optymalizacji też do sprawdzenia", C, '(origin["exact"] or origin["only_after_optimization"])', 'origin["exact"]'),
    ("najpierw różnice liczb", C, ' and (origin["exact"] or origin["only_after_optimization"]):', ":"),
    ("równe skróty wyjść", O, "    if left[0] == right[0]:\n", "    if True:\n"),
    ("zmierzone kształty", O, "    if left[0] != right[0] and measured:\n", "    if False:\n"),
    ("porównanie mimo nieudanego pomiaru", O, "            except ValueError:\n                self.measured = None\n", "            except ZeroDivisionError:\n                pass\n"),
    ("komunikat o nieudanym pomiarze", O, "    if not measured:\n", "    if False:\n"),
    ("osobne nazwy w gałęziach", O, "            new = [name and next(names) for name in node.output]\n", "            new = list(node.output)\n"),
    ("wolna nazwa wymiarów", O, 'f"aim_{i}") not in taken)', 'f"aim_{i}"))'),
    ("różnica tylko z nietkniętym plikiem", C, ' and origin["first_mismatch"]["stage"] == "untouched":', " and False:"),
    ("nazwa działania zamiast ogólnego powodu", O, "    if kept is not None:\n", "    if False:\n"),
    ("przedrostek przy f16", O, 'output.removeprefix("InsertedPrecisionFreeCast_")', "output"),
    ("wagi w skrócie", O, "        digest.update(onnx.numpy_helper.to_array(tensor).tobytes())\n", ""),
    ("duże wagi w skrócie", O, "            digest.update(part)\n", ""),
    ("początek dużej wagi", O, '        file.seek(int(place.get("offset", 0)))\n', ""),
    ("atrybuty w skrócie", O, "(node.domain, node.op_type, attributes, args)", "(node.domain, node.op_type, args)"),
    ("argumenty w skrócie", O, "(node.domain, node.op_type, attributes, args)", "(node.domain, node.op_type, attributes)"),
    ("nazwa działania w skrócie", O, "(node.domain, node.op_type, attributes, args)", "(node.domain, attributes, args)"),
    ("nazwa pierwszej różnicy", O, "for outputs, key in left[1] if key not in known for", "for outputs, key in left[1] for"),
    ("kształt zapisany jako 0 i -1", O, "            if not inside and node.output[0] in self.shapes:", "            if False:"),
    ("prawdziwy kształt", O, "                args[1], attributes = self.shapes[node.output[0]], ()", "                args[1], attributes = 0, ()"),
    ("osobne nazwy wag w gałęziach", O, "            old, tensor.name = tensor.name, next(names)\n", "            old = tensor.name\n"),
    ("wymiary na własnych danych", C, "check_optimized(sized, model, cases, auto)", "check_optimized(sized, model)"),
    ("kształt liczony w trakcie", O, ' and node.input[1] in fixed]', "]"),
    ("wartości domyślne", O, "            if attr.default_value.type:\n                found", "            if False:\n                found"),
    ("gałęzie w skrócie", O, "self.visit(attr.g, scope, inside=True) if attr.type == attr.GRAPH", "0 if attr.type == attr.GRAPH"),
    # Zgodność wyników z oryginałem.
    ("ten sam typ i kształt", O, "            if alike and expected.tobytes()", "            if expected.tobytes()"),
    ("te same bity", O, "expected.tobytes() == actual.tobytes()", "np.allclose(expected, actual)"),
    ("dodatkowe wyjścia znikają", O, "        del graph.output[count:]", "        pass"),
    ("wyniki pośrednie", O, "    if matched:\n", "    if False:\n"),
    ("policzone stałe w porównaniu", O, "for t in sized.model.graph.initializer if t.name in made]", "for t in ()]"),
    ("porównanie warstw bez optymalizacji", O, 'compare("layer", False,', 'compare("layer", True,'),
    ("porównanie końcowe z optymalizacją", O, 'compare("final", True,', 'compare("final", False,'),
    ("nietknięty plik", O, "    with sized.untouched():\n        report", "    if True:\n        report"),
    ("nietknięty bez optymalizacji", O, 'compare("untouched", False,', 'compare("untouched", True,'),
    ("nietknięty z optymalizacją", O, 'compare("untouched_optimized", True,', 'compare("untouched_optimized", False,'),
    ("nietknięty plik decyduje", O, "(report[\"layers\"], report[\"final\"], plain)", "(report[\"layers\"], report[\"final\"])"),
    ("warstwy decydują", O, "(report[\"layers\"], report[\"final\"], plain)", "(report[\"final\"], plain)"),
    ("wynik końcowy decyduje", O, "(report[\"layers\"], report[\"final\"], plain)", "(report[\"layers\"], plain)"),
    ("różnica tylko po optymalizacji", O, 'only_after_optimization=plain["exact"] and', "only_after_optimization=False and"),
    ("opis wejścia wraca", S, "            entry.CopyFrom(bound)\n", "            pass\n"),
    ("ok wymaga zgodności z oryginałem", C, ' and (not origin or origin["exact"]),\n', ",\n"),
    ("kod 1 dla różnicy z oryginałem", C, 'graph_check["exact"] and (not origin or origin["exact"])\n', 'graph_check["exact"]\n'),
    ("inna długość w verify", C, "        if (expected.dtype, expected.shape) != (found.dtype, found.shape):", "        if False:"),
    ("zrozumiały błąd wykonania", C, "(_sized_compare if sized else compare)", "compare"),
    ("uwaga o wątkach", C, "    yield threads\n", ""),
    ("uwaga o optymalizacji", C, "        yield optimized\n", "        pass\n"),
]


def check(change):
    label, file, old, new = change
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        shutil.copytree(REPO / "aim_lang", folder / "aim_lang", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(REPO / "aim.py", folder)
        (folder / "tests").mkdir()
        shutil.copy(REPO / "tests/test_net_dims.py", folder / "tests")
        path = folder / file
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            return label, f"BŁĄD: fragment występuje {text.count(old)} razy"
        path.write_text(text.replace(old, new), encoding="utf-8")
        done = subprocess.run([sys.executable, "-m", "unittest", "-f", "tests.test_net_dims"], cwd=folder,
                              capture_output=True, text=True, encoding="utf-8",
                              env={**os.environ, "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1"})
        failed = re.findall(r"^(?:FAIL|ERROR): (\w+)", done.stderr, re.M)
        return label, (", ".join(dict.fromkeys(failed)) or f"proces zakończony kodem {done.returncode}"
                       ) if done.returncode else "NIE WYKRYTO"


def main():
    chosen = [change for change in CHANGES if not sys.argv[1:] or sys.argv[1] in change[0]]
    wrong = 0
    with ThreadPoolExecutor(3) as pool:
        for label, result in pool.map(check, chosen):
            print(f"{label}: {result}", flush=True)
            wrong += result == "NIE WYKRYTO" or result.startswith("BŁĄD")
    print(f"Zmiany: {len(chosen)}, niewykryte lub błędne: {wrong}")
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main())
