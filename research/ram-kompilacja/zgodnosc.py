"""Porównanie wyników dwóch wersji AIM co do bajtu, także odmów dla uszkodzonych danych.

  python zgodnosc.py STARA NOWA

Każda wersja działa w osobnym procesie. Dla każdego przypadku zapisuje skrót wyniku
albo rodzaj odmowy. Treść komunikatu sprawdzamy, gdy nie pochodzi wprost z biblioteki ONNX.
"""

from collections import Counter
import contextlib
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

BUDOWA = 3000
SIECI = 120  # Zwykłych sieci dla poleceń. Tyle samo z --dim i tyle samo z if.


def digest(data):
    return sha256(data).hexdigest()


def result(work):
    try:
        return digest(work())
    except ValueError as exc:
        text = str(exc)
        return "ODMOWA " + ("Niepoprawna sieć ONNX." if text.startswith("Niepoprawna sieć ONNX.") else text)
    except Exception as exc:  # Inny wyjątek też musi być taki sam w obu wersjach.
        return f"WYJĄTEK {type(exc).__name__} {exc}"


def cli(*args):
    """Kod wyjścia i cały tekst polecenia aim, bez nowego procesu."""
    import aim
    out, err = io.StringIO(), io.StringIO()
    out.reconfigure = err.reconfigure = lambda **kwargs: None
    sys.argv = ["aim", *map(str, args)]
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            aim.main()
            code = 0
        except SystemExit as exc:
            code = exc.code or 0
    return code, out.getvalue() + err.getvalue()


def several(model):
    """Dopisek do nazwy przypadku. Sieć bez wyjścia albo z kilkoma wyjściami może dziś dać co innego niż kiedyś."""
    return "" if len(model.graph.output) == 1 else f" [wyjścia: {len(model.graph.output)}]"


def repository(repo):
    """Wszystkie programy net i modele ONNX z repozytorium, przez zwykłe polecenia."""
    skip = {"node_modules", ".git", "dist", "ram-kompilacja"}
    files = [p for p in sorted(Path(repo).rglob("*")) if p.suffix in (".aim", ".onnx")
             and not skip & set(p.relative_to(repo).parts) and p.stat().st_size < 64 << 20]
    for path in files:
        name = path.relative_to(repo).as_posix()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            if path.suffix == ".aim":
                text = path.read_text(encoding="utf-8-sig", errors="replace")
                if "net " not in text or "opset" not in text:
                    continue
                for item in path.parent.iterdir():
                    if item.is_file() and item.stem != path.stem or item == path or ".weights" in item.name:
                        if item.is_file():
                            shutil.copyfile(item, folder / item.name)
                source = folder / path.name
                before = set(folder.iterdir())
            else:
                shutil.copyfile(path, folder / path.name)
                code, text = cli("convert", folder / path.name, "-o", folder / "k.aim")
                source, before = folder / "k.aim", {folder / path.name}
                import onnx
                yield f"convert {name}{several(onnx.load(path, load_external_data=False))}", [code, text.replace(str(folder), "")]
                if code:
                    continue
            for action in ("check", "build"):
                code, text = cli(action, source)
                yield f"{action} {name}", [code, text.replace(str(folder), "")]
            yield f"pliki {name}", {p.name: digest(p.read_bytes()) for p in sorted(folder.iterdir())
                                    if p not in before and p.is_file()}


def write_models(folder):
    """Sieci z jednym wyjściem dla porównania poleceń. Obie wersje AIM dostają te same pliki.

    Zwykłe sieci mają różne typy, nazwy portów i opisy. Do tego losowe sieci z --dim i z if z obu generatorów.
    """
    import importlib.util
    import random
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper, numpy_helper
    from aim_lang.net.build import build_net
    from aim_lang.net.syntax import parse_net

    def generator(name):
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / name / "losowe.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def write(name, model, dims=()):
        onnx.save(model, folder / f"{name}.onnx")
        info = model.graph.input[0].type.tensor_type
        shape = [dict(dims).get(d.dim_param or f"{model.graph.input[0].name}:{i}", d.dim_value)
                 for i, d in enumerate(info.shape.dim)]
        rng = np.random.default_rng(sum(name.encode()))
        dtype = helper.tensor_dtype_to_np_dtype(info.elem_type)
        cases = rng.normal(size=(3, *shape), scale=2) if dtype.kind == "f" else np.ones((3, *shape))
        np.save(folder / f"{name}.npy", cases.astype(dtype))
        (folder / f"{name}.json").write_text(json.dumps([f"{k}={v}" for k, v in dict(dims).items()]), encoding="utf-8")

    rng = random.Random(23)
    for i in range(SIECI):
        names = rng.choice([("x", "y"), ("input.1", "wynik"), ("x", "out/0"), ("a b", "a_b"), ("relu", "add"), ("y", "x")])
        width, last, nodes, weights = rng.randint(1, 5), names[0], [], []
        for k in range(rng.randint(1, 6)):
            kind, out = rng.choice(["MatMul", "Gemm", "Add", "Relu", "Tanh", "Softmax", "Identity"]), f"h{k}"
            args = [last]
            if kind in ("MatMul", "Gemm", "Add"):
                size = (width, width) if kind != "Add" else (width,)
                value = np.random.default_rng(i * 10 + k).normal(size=size).astype(np.float32)
                weights.append(numpy_helper.from_array(value, f"w.{k}"))
                args.append(f"w.{k}")
            nodes.append(helper.make_node(kind, args, [out]))
            last = out
        kind = rng.choice([T.FLOAT, T.FLOAT, T.DOUBLE, T.INT64])
        nodes.append(helper.make_node("Identity", [last], [names[1]]) if kind == T.FLOAT else
                     helper.make_node("Cast", [last], [names[1]], to=kind))
        graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info(names[0], T.FLOAT, [1, width])],
                                  [helper.make_tensor_value_info(names[1], kind, [1, width])], weights)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        if i % 3 == 0:
            model.doc_string, graph = "opis", model.graph
            graph.input[0].doc_string, graph.output[0].doc_string = "obraz", "klasy"
            graph.output[0].type.tensor_type.shape.dim[0].denotation = "DATA_BATCH"
            graph.output[0].metadata_props.add(key="k", value="v")
            model.metadata_props.add(key="names", value="kot, pies")
        write(f"zwykla{i}", model)
    sizes, choices = generator("net-dim"), generator("net-warunek")
    for i in range(SIECI):
        model, dims, _ = sizes.network(random.Random(i))
        write(f"wymiary{i}", model, dims)
        r = random.Random(i)
        arrays = {k: np.random.default_rng([i, j]).normal(size=(3, 3) if k in "wu" else (1, 3)).astype(np.float32)
                  for j, k in enumerate("wuab")} | {"prog": np.float32([[r.uniform(-1, 1)]])}
        source, files = choices.network(r, arrays)
        write(f"warunek{i}", build_net(parse_net(source), files))


def commands(folder):
    """Polecenia dla sieci z write_models: raporty JSON, komunikaty i kody, także dla zepsutych programów."""
    import numpy as np

    for model in sorted(Path(folder).glob("*.onnx")):
        name, dims = model.stem, json.loads(model.with_suffix(".json").read_text("utf-8"))
        bind = [part for value in dims for part in ("--dim", value)]
        with tempfile.TemporaryDirectory() as place:
            place = Path(place)
            source, program, cases = place / "m.onnx", place / "m.aim", place / "m.npy"
            shutil.copyfile(model, source)
            shutil.copyfile(model.with_suffix(".npy"), cases)

            def said(*args):
                code, text = cli(*args)
                return [code, text.replace(str(place), "")]

            yield f"{name} convert", said("convert", source, "-o", program, *bind)
            yield f"{name} convert --json", said("convert", source, "-o", place / "drugi.aim", *bind, "--cases", cases, "--json")
            yield f"{name} pliki", {p.name: digest(p.read_bytes()) for p in sorted(place.iterdir())}
            if not program.exists():
                continue
            against = ("verify", program, "--against", source)
            for label, args in {"": (), "--json": ("--json",), "--cases": ("--cases", cases),
                                "--cases --json": ("--cases", cases, "--json"), "--require-branches --json":
                                ("--require-branches", "--json")}.items():
                yield f"{name} verify {label}", said(*against, *bind, *args)
            value = json.dumps(np.load(cases)[0].tolist())
            for args in (("inspect", program), ("inspect", program, "--json"), ("check", program),
                         ("run", program, "--tensor", value), ("run", program, "--tensor", value, "--json")):
                yield f"{name} {args[0]} {args[-1] if args[-1] == '--json' else ''}", said(*args)
            text = program.read_text(encoding="utf-8")
            for old, new in (("relu(", "tanh("), ("tanh(", "sigmoid("), (" + ", " - "), ("return ", "return nowe_"),
                             ("softmax(", "logsoftmax(")):
                if old in text:
                    program.write_text(text.replace(old, new), encoding="utf-8")
                    yield f"{name} zepsute {old} verify", said(*against, *bind)
                    yield f"{name} zepsute {old} verify --json", said(*against, *bind, "--json")


def existing_tests(repo):
    """Wynik każdego zewnętrznego wywołania głównych funkcji net w testach z repozytorium."""
    import unittest
    from aim_lang.net import build
    import onnx

    def content(value):
        if isinstance(value, onnx.ModelProto):
            return value.SerializeToString()
        if isinstance(value, tuple):
            return b"|".join(digest(content(v)).encode() for v in value)
        if isinstance(value, dict):
            return repr([(k, digest(v) if isinstance(v, bytes) else v) for k, v in value.items()]).encode()
        return str(value).encode()

    calls, active = [], []

    def record(name, module=build, label=None, finish=lambda args, value: value):
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            # Liczą się wywołania z zewnątrz. To, co build_net woła w środku, może się różnić.
            if active:
                return original(*args, **kwargs)
            active.append(name)
            try:
                model = original(*args, **kwargs)
            except Exception as exc:
                calls.append(result(lambda: (_ for _ in ()).throw(exc)))
                raise
            finally:
                active.pop()
            active.append(name)
            try:
                calls.append(f"{label or name} {digest(content(finish(args, model)))}")
            finally:
                active.pop()
            return model
        setattr(module, name, wrapper)

    # Testy i pozostałe moduły muszą zaimportować już podmienione funkcje.
    record("build_net")
    record("validate_model")
    from aim_lang.net import verify
    record("compare", verify)
    record("structure", verify)
    from aim_lang.net import convert
    record("reference", convert)
    if hasattr(convert, "load_reference"):
        # Nowe polecenia wołają load_reference. Dorabiamy kopię z kształtami, którą dawała reference.
        record("load_reference", convert, "reference",
               lambda args, value: (value[0], build.shaped_copy(value[0], value[1]), value[2]))
    record("translate", convert)
    os.chdir(repo)
    sys.path.insert(0, str(Path(repo) / "tests"))
    names = sorted(p.stem for p in Path(repo, "tests").glob("test_net_*.py")) + [
        "test_matrix25", "test_vector24", "test_gguf_cli24"]
    for name in names:
        # test_net_outputs dotyczy sieci z kilkoma wyjściami, których starsze wersje nie znają.
        if name in ("test_net_multi25", "test_net_ram", "test_net_outputs"):
            continue
        found = {}

        class Result(unittest.TextTestResult):
            # Numerujemy wywołania osobno w każdym teście, więc zmiana jednego testu nie przesuwa pozostałych.
            def startTest(self, test):
                super().startTest(test)
                calls.clear()

            def stopTest(self, test):
                super().stopTest(test)
                found.update({f"{test.id()} {i}": value for i, value in enumerate(calls)})

        report = unittest.TextTestRunner(stream=io.StringIO(), resultclass=Result).run(
            unittest.defaultTestLoader.loadTestsFromName(name))
        yield f"{name} testy", [report.testsRun, len(report.errors) + len(report.failures)]
        yield from found.items()


def networks():
    """Losowe grafy z wagami i stałymi wszystkich typów, po obu stronach progu 256 elementów."""
    import numpy as np
    from onnx import TensorProto as T, helper, numpy_helper
    from aim_lang.net.build import build_net, validate_model
    from aim_lang.net.limits import Limits
    from aim_lang.net.syntax import parse_net
    from aim_lang.net.cli import _bundle, _compiled
    from safetensors.numpy import save

    rng = np.random.default_rng(7)
    types = {"f16": np.float16, "f32": np.float32, "f64": np.float64, "bool": np.bool_, "i8": np.int8,
             "i16": np.int16, "i32": np.int32, "i64": np.int64, "u8": np.uint8, "u16": np.uint16,
             "u32": np.uint32, "u64": np.uint64}
    for name, dtype in types.items():
        for n in (1, 3, 255, 256, 257, 5000):
            for limit in (None, 0, 1, 2, 60, 200):
                array = rng.integers(0, 2, (n, 2)).astype(dtype)
                raw = save({"w": array})
                text = (f'opset 17 ir 8 weights "w.safetensors" sha256 "{digest(raw)}" weight w: [{name}; {n}, 2] '
                        f"net n(x: [i64; 1]) -> [{name}; 1, 2] {{ let a = constant(w) let i = constant(w) "
                        "let b = gather(w, x, axis=0) let c = gather(a, x, axis=0) let d = gather(i, x, axis=0) "
                        "let e = concat(b, c, d, axis=0) let y = gather(e, x, axis=0) return y }")
                files = {"w.safetensors": raw}

                def work(files=files, text=text, limit=limit, nbytes=array.nbytes):
                    # Limity tuż przy rozmiarze sieci sprawdzają dokładność liczenia bajtów.
                    limits = Limits() if limit is None else Limits(3 * nbytes + 300 + limit)
                    net = parse_net(text)
                    model = build_net(net, dict(files), limits)
                    data = model.SerializeToString()
                    again = _compiled(_bundle(net, dict(files))).SerializeToString()
                    assert again == data and validate_model(model).SerializeToString() == data
                    return data
                yield f"typ {name} {n} {limit}", result(work)

    def model(weights, nodes, output=(1, 2), dtype=T.FLOAT, source=(T.INT64, [1])):
        return helper.make_model(helper.make_graph(
            nodes, "g", [helper.make_tensor_value_info("x", *source)],
            [helper.make_tensor_value_info("y", dtype, output)], weights),
            ir_version=8, opset_imports=[helper.make_opsetid("", 17)])

    gather = [helper.make_node("Gather", ["w", "x"], ["y"], axis=0)]
    for n in (4, 600):
        def fresh(n=n):
            return numpy_helper.from_array(np.ones((n, 2), np.float32), "w")
        cases = {"dobry": lambda t: None,
                 "krótki": lambda t: setattr(t, "raw_data", t.raw_data[:-4]),
                 "bajt za mało": lambda t: setattr(t, "raw_data", t.raw_data[:-1]),
                 "długi": lambda t: setattr(t, "raw_data", t.raw_data + b"\0" * 4),
                 "pusty": lambda t: setattr(t, "raw_data", b""),
                 "brak": lambda t: t.ClearField("raw_data"),
                 "dwa pola": lambda t: t.float_data.append(1),
                 "obce pole": lambda t: (t.ClearField("raw_data"), t.int64_data.extend([1] * (2 * n))),
                 "float_data": lambda t: (t.ClearField("raw_data"), t.float_data.extend([1.0] * (2 * n))),
                 "NaN": lambda t: setattr(t, "raw_data", t.raw_data[:-4] + b"\0\0\xc0\x7f"),
                 "napis": lambda t: setattr(t, "data_type", T.STRING),
                 "typ 0": lambda t: setattr(t, "data_type", 0), "typ 99": lambda t: setattr(t, "data_type", 99),
                 "bfloat16": lambda t: setattr(t, "data_type", T.BFLOAT16),
                 "wymiar 0": lambda t: t.dims.__setitem__(0, 0), "wymiar -1": lambda t: t.dims.__setitem__(0, -1),
                 "wymiar ogromny": lambda t: t.dims.__setitem__(0, 2**62),
                 "zewnętrzny": lambda t: setattr(t, "data_location", T.EXTERNAL),
                 "segment": lambda t: t.segment.SetInParent(), "bez nazwy": lambda t: setattr(t, "name", ""),
                 "opis": lambda t: setattr(t, "doc_string", "opis wagi")}
        for label, change in cases.items():
            weight = fresh()
            change(weight)
            yield f"waga {n} {label}", result(lambda: validate_model(model([weight], gather)).SerializeToString())
            constant = [helper.make_node("Constant", [], ["w"], value=weight), *gather]
            yield f"stała {n} {label}", result(lambda: validate_model(model([], constant)).SerializeToString())
        w = fresh()
        other = numpy_helper.from_array(np.ones((n, 2), np.float32), "w")
        other.ClearField("raw_data")
        other.float_data.extend([1.0] * (2 * n))
        small = numpy_helper.from_array(np.ones((2, 2), np.float32), "w")
        shape = numpy_helper.from_array(np.array([1, 2], np.int64), "__shape1")
        graphs = {
            "powtórzona waga": model([w, w], gather), "powtórzona inaczej": model([w, other], gather),
            "powtórzona mała": model([w, small], gather), "powtórzona odwrotnie": model([small, w], gather),
            "waga i wynik": model([w], [helper.make_node("Identity", ["w"], ["w"]), *gather]),
            "waga jako kształt": model([w], [helper.make_node("Gather", ["w", "x"], ["a"]),
                                             helper.make_node("Reshape", ["a", "w"], ["y"])]),
            "zajęta nazwa": model([shape], [helper.make_node("Constant", [], ["w"], value=w),
                                            helper.make_node("Gather", ["w", "x"], ["a"]),
                                            helper.make_node("Reshape", ["a", "__shape1"], ["y"])]),
            "zły kształt wyniku": model([w], gather, (1, 3)), "zły typ wyniku": model([w], gather, dtype=T.DOUBLE),
            "nieużyta": model([w, numpy_helper.from_array(np.ones(999, np.float32), "z")], gather),
            "zły typ mnożenia": model([numpy_helper.from_array(np.ones((n, 2), np.float64), "w")],
                                      [helper.make_node("MatMul", ["x", "w"], ["y"])], source=(T.FLOAT, [1, n])),
            "złe K": model([w], [helper.make_node("Gemm", ["x", "w"], ["y"])], source=(T.FLOAT, [1, n + 1])),
            "duży i64": model([numpy_helper.from_array(np.ones((n, 2), np.int64), "w")], gather, dtype=T.INT64),
        }
        named = model([w], gather)
        named.doc_string, named.graph.doc_string, named.producer_version, named.model_version = "a", "b", "c", 0
        named.graph.input[0].doc_string = "wejście"
        named.graph.output[0].doc_string = "wyjście"
        named.graph.output[0].type.denotation = "IMAGE"
        named.metadata_props.add(key="k", value="v")
        named.graph.node[0].name = "węzeł"
        graphs["opisy"] = named
        domain = model([w], gather)
        domain.graph.node[0].domain = domain.opset_import[0].domain = "ai.onnx"
        graphs["domena"] = domain
        for label, item in graphs.items():
            before = item.SerializeToString()
            yield f"graf {n} {label}", result(lambda: validate_model(item).SerializeToString())
            yield f"graf {n} {label} bez zmiany wejścia", item.SerializeToString() == before
        yield from comparisons(n, model, gather, fresh)
        # Uszkodzone bajty całego pliku.
        import onnx
        raw = model([w], gather).SerializeToString()
        for i in range(300):
            data = bytearray(raw)
            place = int(rng.integers(len(data) if i % 2 else 60)) if i % 3 else len(data) - 1 - i % 60
            data[place] ^= 1 << int(rng.integers(8))

            def damaged(data=bytes(data)):
                try:
                    item = onnx.load_model_from_string(data)
                except Exception:
                    return b"nieczytelny"
                item.DiscardUnknownFields()
                return validate_model(item).SerializeToString()
            yield f"uszkodzony {n} {i}", result(damaged)


def structures(count, seed):
    """Losowe uszkodzenia budowy: pola, węzły, nazwy, UTF-8 i nieznane pola w małych i dużych sieciach.

    Zapisuje decyzję, bajty sprawdzonego modelu, wynik convert oraz porównania z nieuszkodzonym modelem.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper, numpy_helper
    from aim_lang.net import build
    from aim_lang.net.convert import translate
    from aim_lang.net.limits import Limits
    from aim_lang.net.verify import compare, structure

    rng = np.random.default_rng(seed)

    def pick(items):
        return items[int(rng.integers(len(items)))]

    def fresh(n, kind):
        w = numpy_helper.from_array(np.arange(1, 2 * n + 1, dtype=np.float32).reshape(n, 2), "w")
        c = numpy_helper.from_array(np.ones((1, 2), np.float32) if kind == "mała stała"
                                    else np.ones((n, 2), np.float32), "c")
        nodes = [helper.make_node("Gather", ["w", "x"], ["a"], axis=0, name="wybór")]
        weights = [w]
        if kind == "waga":
            nodes.append(helper.make_node("Tanh", ["a"], ["y"]))
        else:
            nodes = [helper.make_node("Constant", [], ["c"], value=c), *nodes,
                     helper.make_node("Gather", ["c", "x"], ["b"], axis=0), helper.make_node("Add", ["a", "b"], ["y"])]
            if kind == "dwie stałe":
                nodes[1:2] = [helper.make_node("Constant", [], ["w"], value=w), nodes[1]]
                weights = []
        return helper.make_model(helper.make_graph(
            nodes, "g", [helper.make_tensor_value_info("x", T.INT64, [1])],
            [helper.make_tensor_value_info("y", T.FLOAT, [1, 2])], weights),
            ir_version=8, opset_imports=[helper.make_opsetid("", 17)])

    def messages(message, path=""):
        yield path, message
        for field in message.DESCRIPTOR.fields:
            if field.message_type is None:
                continue
            value = getattr(message, field.name)
            if hasattr(value, "extend"):
                for i, item in enumerate(value):
                    yield from messages(item, f"{path}.{field.name}[{i}]")
            elif message.HasField(field.name):
                yield from messages(value, f"{path}.{field.name}")

    texts = ["x", "w", "c", "a", "b", "y", "__shape1", "__shape2", "nie_ma", "", "value", "Constant",
             "Identity", "ai.onnx", "ZASTAP"]

    def scalar(field):
        if field.type == field.TYPE_STRING:
            return pick(texts)
        if field.type == field.TYPE_BYTES:
            return pick([b"", b"a", b"\0" * 4, b"\0" * 4800])
        if field.type == field.TYPE_ENUM:
            return pick([v.number for v in field.enum_type.values])
        if field.type in (field.TYPE_FLOAT, field.TYPE_DOUBLE):
            return pick([0.0, 1.0])
        return pick([0, 1, 2, 7, 17, 300])

    def damage(model):
        # Połowa zmian trafia w stałe i wagi, bo tam zarys różni się od modelu.
        places = list(messages(model))
        special = [p for p in places if "attribute" in p[0] or "initializer" in p[0]
                   or getattr(p[1], "op_type", "") == "Constant"]
        path, message = pick(special if special and rng.integers(2) else places)
        if rng.integers(8) == 0:
            size = pick([1, 60, 200])
            message.MergeFromString(b"\xba\x3e" + varint(size) + b"z" * size)
            return path + " nieznane pole"
        field = pick(list(message.DESCRIPTOR.fields))
        value = getattr(message, field.name)
        label = f"{path}.{field.name}"
        if hasattr(value, "extend"):
            action = pick(["dodaj", "powtórz", "usuń", "zamień"])
            if action == "dodaj" or not len(value):
                if field.message_type is not None:
                    value.add()
                else:
                    value.append(scalar(field))
                return label + " dodaj"
            i = int(rng.integers(len(value)))
            if action == "powtórz":
                value.append(value[i])
            elif action == "usuń":
                del value[i]
            elif field.message_type is None:
                value[i] = scalar(field)
            return f"{label} {action}"
        if message.HasField(field.name) and rng.integers(3) == 0:
            message.ClearField(field.name)
            return label + " wyczyść"
        if field.message_type is not None:
            value.SetInParent()
        else:
            setattr(message, field.name, scalar(field))
        return label + " ustaw"

    kinds = ("waga", "stała", "mała stała", "dwie stałe")
    for i in range(count):
        # Te same uszkodzenia po obu stronach progu 256 elementów.
        n, kind = (4, 600)[i % 2], kinds[i // 2 % 4]
        if i % 2 == 0:
            state = rng.bit_generator.state
        else:
            rng.bit_generator.state = state
        model, notes = fresh(n, kind), []
        for _ in range(1 + int(rng.integers(5) == 0)):
            with contextlib.suppress(TypeError, ValueError):
                notes.append(damage(model))
        data = model.SerializeToString().replace(b"ZASTAP", b"\xff" * 6)
        name = f"budowa {seed} {i} {kind} {n} " + ", ".join(notes)
        try:
            damaged = onnx.load_model_from_string(data)
        except Exception:
            yield name, "nieczytelny"
            continue
        name += several(damaged)
        for limit in (None, len(data) - 1, len(data), len(data) + 30):
            limits = Limits() if limit is None else Limits(limit)
            yield f"{name} limit {limit}", result(lambda: build.validate_model(damaged, limits).SerializeToString())
        yield f"{name} bez zmian", digest(damaged.SerializeToString())
        try:
            checked = build.validate_model(damaged)
        except Exception:
            continue

        def converted():
            text, files, built, report = translate(checked, "m")
            return repr((text, [(k, digest(v)) for k, v in files.items()], digest(built.SerializeToString()),
                         report)).encode()
        yield f"{name} convert", result(converted)
        other = fresh(n, kind)
        yield f"{name} struktura", result(lambda: repr(structure(other, damaged)).encode())
        yield f"{name} porównanie", result(lambda: repr(compare(other, damaged)).encode())


def varint(value):
    return bytes([value]) if value < 128 else bytes([value & 127 | 128]) + varint(value >> 7)


def comparisons(n, model, gather, fresh):
    """Raporty compare i structure dla modeli zgodnych, różnych i takich, których nie da się policzyć."""
    import numpy as np
    from onnx import TensorProto as T, helper, numpy_helper
    from aim_lang.net.verify import compare, structure

    def changed(place, value, dtype=np.float32):
        array = np.arange(1, 2 * n + 1, dtype=dtype).reshape(n, 2)
        array.flat[place] = value
        return numpy_helper.from_array(array, "w")

    source = (T.FLOAT, [1, n])
    product = [helper.make_node("MatMul", ["x", "w"], ["m"]), helper.make_node("Tanh", ["m"], ["y"])]
    raised = [helper.make_node("MatMul", ["x", "w"], ["m"]), helper.make_node("Log", ["m"], ["y"])]
    exp = [helper.make_node("MatMul", ["x", "w"], ["m"]), helper.make_node("Exp", ["m"], ["y"])]
    base = changed(0, 1)
    other = [helper.make_node("MatMul", ["x", "w"], ["m"]), helper.make_node("Identity", ["m"], ["t"]),
             helper.make_node("Tanh", ["t"], ["y"])]
    models = {"taki sam": model([base], product, source=source),
              "inna waga": model([changed(-1, 7)], product, source=source),
              "drobna różnica": model([changed(1, np.nextafter(np.float32(2), np.float32(3)))], product, source=source),
              "ujemne zero": model([changed(0, -0.0)], product, source=source),
              "zero": model([changed(0, 0.0)], product, source=source),
              "inna liczba warstw": model([base], other, source=source),
              "inne działanie": model([base], raised, source=source),
              "nieskończoność": model([base], exp, source=source),
              "stała": model([numpy_helper.from_array(np.zeros((n, 2), np.float32), "w")], product, source=source),
              "waga w Constant": model([], [helper.make_node("Constant", [], ["w"], value=base), *product], source=source),
              "gather": model([fresh()], gather)}
    rng = np.random.default_rng(3)
    inputs = {"bez danych": (None, True), "własne": (rng.standard_normal((3, 1, n), dtype=np.float32), False),
              "własne i próby": (rng.standard_normal((2, 1, n), dtype=np.float32), True),
              "zera": (np.zeros((2, 1, n), np.float32), False),
              "NaN na końcu": (np.concatenate([np.ones((2, 1, n), np.float32), np.full((1, 1, n), np.nan, np.float32)]), True),
              "zły typ": (np.zeros((2, 1, n)), True), "nic": (None, False)}
    for left, a in models.items():
        for right, b in models.items():
            before = a.SerializeToString(), b.SerializeToString()
            yield f"struktura {n} {left} / {right}", result(lambda: repr(structure(a, b)).encode())
            for label, (cases, auto) in inputs.items():
                yield (f"porównanie {n} {left} / {right} / {label}",
                       result(lambda: repr(compare(a, b, cases, auto=auto)).encode()))
            yield (f"porównanie {n} {left} / {right} bez zmiany modeli",
                   before == (a.SerializeToString(), b.SerializeToString()))


def main():
    if sys.argv[1] == "_proces":
        sys.path.insert(0, sys.argv[2])
        kind = sys.argv[3]
        if kind == "modele":
            write_models(Path(sys.argv[5]))
            return 0
        cases = (networks() if kind == "sieci" else structures(BUDOWA, int(kind[6:])) if kind.startswith("budowa")
                 else repository(sys.argv[4]) if kind == "repozytorium" else commands(sys.argv[5]) if kind == "polecenia"
                 else existing_tests(sys.argv[2]))
        found = dict(cases)
        print(json.dumps(found, ensure_ascii=False), file=sys.__stdout__)
        return 0
    old, new = (str(Path(p).resolve()) for p in sys.argv[1:3])

    def run(job):
        repo, part = job
        done = subprocess.run([sys.executable, "-X", "utf8", __file__, "_proces", repo, part, old, models],
                              capture_output=True, text=True, encoding="utf-8",
                              env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
        if done.returncode:
            raise SystemExit(done.stderr[-3000:])
        if part == "modele":
            return None
        # Biblioteki mogą dopisać po wyniku własne ostrzeżenia.
        return json.loads([line for line in done.stdout.splitlines() if line.startswith("{")][-1])

    parts = ("sieci", "repozytorium", "testy", "budowa1", "budowa2", "polecenia")
    with tempfile.TemporaryDirectory() as models, ThreadPoolExecutor(4) as pool:
        run((new, "modele"))
        found = list(pool.map(run, [(repo, part) for part in parts for repo in (old, new)]))
    bad, c = 0, found[2]
    for i, label in enumerate(("sztuczne sieci", "repozytorium", "wywołania w testach net",
                               "uszkodzona budowa 1", "uszkodzona budowa 2", "polecenia")):
        left, right = found[2 * i:2 * i + 2]
        different = [k for k in left.keys() | right.keys() if left.get(k) != right.get(k)]
        refused = sum(isinstance(v, str) and v.startswith(("ODMOWA", "WYJĄTEK")) for v in left.values())
        print(f"{label}: przypadki {len(left)}, w tym odmowy {refused}, różnice {len(different)}")
        if label == "polecenia":
            codes = Counter((key.split(" ", 1)[1].split(" --")[0].strip(), value[0]) for key, value in left.items()
                            if isinstance(value, list))
            print("  kody: " + ", ".join(f"{key} {code}: {number}" for (key, code), number in sorted(codes.items())))
        for key in sorted(different)[:20]:
            print(" ", key, "|", left.get(key), "|", right.get(key))
        refusal = [[isinstance(v, str) and v.startswith(("ODMOWA", "WYJĄTEK")) for v in (left.get(k), right.get(k))]
                   for k in different]
        print(f"  odrzucała tylko stara: {refusal.count([True, False])}, tylko nowa: {refusal.count([False, True])}")
        expected = [k for k in different if "[wyjścia: " in k]
        print(f"  w sieciach z liczbą wyjść inną niż jeden: {len(expected)}, w pozostałych: {len(different) - len(expected)}")
        bad += len(different) - len(expected)
    built = [k for k, v in c.items() if k.startswith("pliki") and v]
    print(f"Programy net z repozytorium z porównanymi plikami wyniku: {len(built)}")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
