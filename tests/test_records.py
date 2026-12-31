"""AIM 5.1–5.7. Typed fields, bounded evaluation and independent verification."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save

from aim_lang.records.extensions import Artifact, compile_pair, FORMATS
from aim_lang.records.source import compile_record
from aim_lang.core.contracts import Contract, load_tensors, save_tensors
from aim_lang.core.evaluation import embedded
from aim_lang.frames.compiler import export_batch
from aim_lang.frames.program import metadata
from aim_lang.core.models import load_artifact
from aim_lang.core.program_tests import test_program as check_cases


HERE = Path(__file__).resolve().parents[1] / "examples/decisions"


def compare(source, data, root=HERE):
    pair = compile_record(source, root)
    a, b = [Artifact(raw, ext) for raw, ext in zip(pair, FORMATS)]
    expected = a.run(data)
    for result, wanted in zip(b.run(data), expected, strict=True):
        np.testing.assert_array_equal(result, wanted)
        assert result.dtype == wanted.dtype
    return expected


def weights(directory):
    path = Path(directory) / "p.safetensors"
    path.write_bytes(save({"weight": np.array([[1], [1], [-1], [2]], np.float32),
                           "bias": np.zeros(4, np.float32)}))
    return path


class RecordTests(unittest.TestCase):
    def test_51_endian_arrays_and_384_bytes(self):
        src = """record Form { image: [[u8; 64]; 6] values:[u16le;2] }
        frame f: Form output 16 {
            for i in 0..6 { emit f.image[i][63] }
            print f.values[1]
        }"""
        data = np.arange(2*388).astype(np.uint8).reshape(2, 388)
        data[:, -2:] = [[1, 2], [2, 1]]
        out, count, status = compare(src, data)
        np.testing.assert_array_equal(out[:, :6], data[:, 63:384:64])
        self.assertEqual([bytes(row[6:n]) for row, n in zip(out, count)], [b"513", b"258"])
        self.assertFalse(status.any())
        for invalid in ("[u8;0]", "[[u8;4096];4096]", "u16", "[]"):
            with self.assertRaises(ValueError):
                compile_record(src.replace("[[u8; 64]; 6]", invalid))
        with self.assertRaises(ValueError):
            compile_record(src.replace("[63]", "[64]"))

    def test_52_loop_wide_operators_zero_and_overflow(self):
        pre = """record R { nums:[u8;3] d:u16le }
        immutable fn code(n:u16, d:u16) -> u16 { return (n * 256) % d }
        frame r:R output 18 {"""
        a = pre + "print code(sum(i in 0..3, r.nums[i]),r.d) }"
        b = pre + "print code(r.nums[0]+r.nums[1]+r.nums[2],r.d) }"
        data = np.array([[255]*5, [3, 5, 6, 0, 0], [1, 0, 0, 1, 1]], np.uint8)
        out, n, status = compare(a, data)
        for actual, expected in zip((out, n, status), compare(b, data)):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(status.tolist(), [0, 3, 0])
        self.assertEqual([bytes(x[:k]) for x, k in zip(out, n)], [str(765*256%65535).encode(), b"", b"256"])
        for src in (a.replace("n * 256", "d * d"), a.replace("n * 256", "code(n,d)"),
                    a.replace("0..3", "0..257"), pre+"emit r.d}",
                    pre+"for i in 0..256 { for j in 0..256 { let q=i+j } } }"):
            with self.assertRaises(ValueError):
                compile_record(src)

    def test_54_rule_cannot_depend_on_model_through_argument(self):
        source = """record X { data: u8 }
        model net from "p.safetensors"
        immutable fn fits(x:u8) -> bool { return x > 0 }
        frame row:X output 1 { let q=net(row.data)
            if fits((q+1)%4) { emit 1 } else { emit 0 }
        }"""
        with tempfile.TemporaryDirectory() as root:
            path = weights(root)
            with self.assertRaisesRegex(ValueError, "immutable"):
                compile_record(source, root)
            good = source.replace("fits((q+1)%4)", "fits(row.data)")
            with self.assertRaisesRegex(ValueError, "zależność"):
                compile_pair(good, root, targets=[path])
            compare(good, np.array([[0], [2]], np.uint8), root)

    def test_54_scope_types_and_nested_model_calls(self):
        head = 'record X { a:u8 v:[u8;4] }\nmodel net from "p.safetensors"\n'
        with tempfile.TemporaryDirectory() as root:
            weights(root)
            for functions, body, message in (
                    ("immutable fn ok(x:u8)->bool { return net(x)==1 }", "if ok(r.a) {emit 1}", "model jest niedostępny"),
                    ("immutable fn a(x:u8)->bool { return net(x)==1 } immutable fn b(x:u8)->bool { return a(x) }",
                     "if b(r.a) {emit 1}", "model jest niedostępny"),
                    ("immutable fn f(x:u8)->u16 { return x }", "print f(r.a+r.a)", "typ argumentu"),
                    ("immutable fn f(x:u8)->u8 { return x+x }", "print f(r.a)", "poza typem"),
                    ("immutable fn f(x:u8)->u8 { return y }", "let y=7 print f(r.a)", ""),
                    ("immutable fn f(x:u8)->u8 { return r.v[0] }", "print f(r.a)", "Przekaż pole"),
                    ("immutable fn f(x:[u8;2])->u8 { return x[0] }", "print f(r.v[1:4])", "typ argumentu"),
                    ("", "print bit(r.a-r.v[0], 3)", "nieujemnych"), ("", "print (r.a-r.v[0]) % 3", "nieujemnych"),
                    (" ".join(f"immutable fn f{i}(x:u8)->u8 {{ return {f'f{i-1}(x)' if i else 'x'} }}" for i in range(17)),
                     "print f16(r.a)", "16 poziomów")):
                with self.subTest(functions=functions[:60], body=body):
                    with self.assertRaisesRegex(ValueError, message):
                        compile_record(f"{head}{functions}\nframe r:X output 20 {{ {body} }}", root)

    def test_bit_cannot_be_redefined_silently(self):
        source = """record X { v:u8 }
        immutable fn NAME(x:u8, i:u8)->u8 { return x / 128 }
        decide r:X { propose m from 0..256 check NAME(m,0)==1 minimize m else infeasible }"""
        with self.assertRaisesRegex(ValueError, "wbudowany odczyt bitu"):
            compile_record(source.replace("NAME", "bit"))
        with tempfile.TemporaryDirectory() as root:
            weights(root)
            head = 'record X { v:u8 } model bit from "p.safetensors" '
            with self.assertRaisesRegex(ValueError, "wbudowany odczyt bitu"):
                compile_record(head + "frame r:X output 1 { emit bit(r.v, 0) }", root)
            # Jednoznaczne programy z wydania 7.0 nadal działają.
            chosen = compare(head + "decide r:X { propose m from top(bit(r.v), 2) check true minimize m else unknown }",
                             np.array([[20]], np.uint8), root)[0]
            # Oceny 20, 20, -20, 40: dwie najlepsze klasy to 3 i 0, mniejsza wygrywa.
            self.assertEqual(chosen.tolist(), [[1, 0, 0]])
        unused = "record X { v:u8 } immutable fn bit(x:u8)->u8 { return x } frame r:X output 1 { emit r.v }"
        self.assertEqual(compare(unused, np.array([[20]], np.uint8))[0].tolist(), [[20]])
        self.assertEqual(compare(source.replace("NAME", "high"), np.zeros((1, 1), np.uint8))[0].tolist(),
                         [[2, 128, 128]])

    def test_csv_user_cases(self):
        for name in ("order", "crate"):
            self.assertEqual(check_cases(HERE / (name+".aim"), HERE / (name+".test.csv")), 2)


class DecisionTests(unittest.TestCase):
    def test_large_batched_keys_and_rejected_candidates(self):
        # A single row misses the CPU ReduceMax(INT64) failure in ORT 1.24.4.
        values = [[1, 1, 1, 8388609], [0, 0, 0, 0], [0, 0, 0, 16777215],
                  [8388609, 8388609, 0, 1], [1, 0, 0, 1], [8388607, 8388608, 8388609, 0],
                  [0, 16777215, 16777215, 0], [0, 1, 0, 0]]
        rows = np.array([list(b"".join(v.to_bytes(3, "little") for v in row)) for row in values], np.uint8)
        value = "sum(j in 0..4, if i == j { p.v[j] } else { 0 })"
        for objective, best in (("maximize", max), ("minimize", min)):
            for suffix in ("", " % 8388608"):
                with self.subTest(objective=objective, suffix=suffix):
                    source = (f"record P {{ v: [u24le; 4] }}\ndecide p: P {{ propose i from 0..4 "
                              f"check {value} > 0 {objective} {value}{suffix} else infeasible }}")
                    out, status = compare(source, rows)
                    expected = []
                    for row in values:
                        costs = {i: v % 8388608 if suffix else v for i, v in enumerate(row) if v}
                        winner = best(costs, key=costs.get, default=None)
                        expected.append([3, 0, 0] if winner is None else [2, winner, costs[winner]])
                    self.assertEqual(out.tolist(), expected)
                    self.assertFalse(status.any())

    def test_53_top_with_ties_and_forbidden_model_sources(self):
        src = """record Item { data:u8 }
        model net from "p.safetensors"
        decide it:Item { propose m from top(net(it.data), 2)
        check m != 0 minimize m else unknown }"""
        with tempfile.TemporaryDirectory() as root:
            weights(root)
            rows = np.array([[0], [1]], np.uint8)
            answer, status = compare(src, rows, root)
            self.assertFalse(status.any())
            self.assertEqual(answer.tolist(), [[1, 1, 1], [1, 3, 3]])
            empty, codes = compare(src, rows[:0], root)
            self.assertEqual((empty.shape, codes.shape), ((0, 3), (0,)))
            model = Artifact(compile_record(src, root)[1], ".onnx")
            for bad in (rows[:0].ravel(), rows[:0].astype(np.int8), rows[:0, :0]):
                with self.assertRaises(ValueError):
                    model.run(bad)
            for text in (src.replace(", 2", ", 5"), src.replace("minimize m", "minimize net(it.data)"),
                         src.replace("m != 0", "m != net(it.data)"), src.replace("unknown", "infeasible")):
                with self.assertRaises(ValueError):
                    compile_record(text, root)

    def test_55_duplicates_domain_cost_and_budget(self):
        src = """record Req { allowed:u8 picks:[u8;9] }
        decide r: Req { propose pick from r.picks limit 8
          require r.allowed < 250
          check pick <= r.allowed
          maximize pick * 1000000
          else unknown
        }"""
        rows = np.array([[8, *([9]*8), 7], [8, *([6]*8), 8], [250]*10,
                         [241, 240, 1, 2, 3, 4, 5, 6, 7, 250]], np.uint8)
        result, status = compare(src, rows)
        self.assertEqual(result.tolist(), [[0,0,0], [1,6,6000000], [0,0,0], [1,240,240000000]])
        self.assertEqual(status.tolist(), [0,0,1,0])
        for bad in (src.replace("limit 8", "limit 9"), src.replace("pick * 1000000", "r.picks[4]"),
                    src.replace("else unknown", "else infeasible"), src.replace("limit 8", "limit 0")):
            with self.assertRaises(ValueError):
                compile_record(bad)
        result, status = compare(src.replace("pick * 1000000", "1 / pick"),
                                 np.array([[8, *([0]*9)]], np.uint8))
        self.assertEqual(status.tolist(), [3])
        self.assertFalse(result.any())

    def test_55_one_failing_candidate_voids_the_decision(self):
        # Kandydat 0 dzieli przez zero. Wynik nie może udawać pełnego przeglądu.
        src = "record X {a:u8} decide r:X { propose m from 0..4 check m>=0 maximize 6/m else infeasible }"
        result, status = compare(src, np.zeros((1, 1), np.uint8))
        self.assertEqual((result.tolist(), status.tolist()), ([[0, 0, 0]], [3]))
        result, status = compare(src.replace("m>=0", "m>0"), np.zeros((1, 1), np.uint8))
        self.assertEqual((result.tolist(), status.tolist()), ([[2, 1, 6]], [0]))

    def test_55_equal_cost_picks_lower_id_from_unsorted_list(self):
        src = "record X { p:[u8;2] } decide r:X { propose m from r.p limit 2 check true maximize 7 else unknown }"
        rows = np.array([[5, 3], [3, 5]], np.uint8)
        for text in (src, src.replace("maximize", "minimize")):
            self.assertEqual(compare(text, rows)[0].tolist(), [[1, 3, 7], [1, 3, 7]])
        with self.assertRaisesRegex(ValueError, "nieujemną"):
            compile_record("record X { a:u8 b:u8 } decide r:X { propose m from 0..2 check true "
                           "maximize r.a-r.b+m else infeasible }")

    def altered(self, raw, *, config=None, plan=None, **meta):
        tensors = load_tensors(raw)
        header = {**metadata(raw, ".safetensors"), **{"aim." + k: v for k, v in meta.items()}}
        for key, change in (("decision.policy", config), ("frame.plan", plan)):
            if change:
                body = json.loads(tensors[key].tobytes())
                change(body)
                tensors[key] = np.frombuffer(json.dumps(body).encode(), np.uint8)
        return save_tensors(tensors, header)

    def test_56_altered_policy_plan_or_description_is_refused(self):
        raw, graph = [(HERE / ("crate" + ext)).read_bytes() for ext in FORMATS]
        Artifact(self.altered(raw), FORMATS[0])
        info = json.loads(metadata(raw, FORMATS[0])["aim.decide"])
        changes = [dict(config=lambda c: c.update(count=2)), dict(config=lambda c: c.update(objective="minimize")),
                   dict(config=lambda c: c.update(source="list", count=2, offset=0)),
                   dict(config=lambda c: c.update(extra=1)), dict(plan=lambda p: p.update(slots=p["slots"][:1])),
                   dict(plan=lambda p: p["slots"][1].__setitem__(1, next(
                       i for i, op in enumerate(p["ops"]) if op[0] == "false"))),
                   dict(format="9"), dict(layout="{}"), dict(decide=json.dumps({**info, "count": 1})),
                   dict(decide=json.dumps({**info, "width": 14})), dict(decide=json.dumps({**info, "kind": "record"}))]
        for i, change in enumerate(changes):
            with self.subTest(change=i), self.assertRaises(ValueError):
                Artifact(self.altered(raw, **change), FORMATS[0])
        whole = compile_record("record X { a:[u8;2] p:[u8;4] z:u8 } decide r:X { propose m from r.p limit 2 "
                               "check m <= r.a[0] maximize m + max(r.a) else unknown }")[0]

        def everything(plan):
            next(op for op in plan["ops"] if op[0] == "max").pop()
        with self.assertRaisesRegex(ValueError, "propozycji"):
            Artifact(self.altered(whole, plan=everything), FORMATS[0])
        listed = compile_record("record X { k:u8 p:[u8;4] } decide r:X { propose m from r.p limit 2 "
                                "check m <= r.k maximize m else unknown }")[0]

        def alias(plan):
            next(op for op in plan["ops"] if op == ["field", 0])[1] = 2
        with self.assertRaisesRegex(ValueError, "propozycji"):
            Artifact(self.altered(listed, plan=alias), FORMATS[0])
        import onnx
        bad = [dict(width=14), dict(source="list"), dict(source="nic", count=-5), dict(objective=7),
               dict(count=0), dict(count=257), dict(max_batch=65536), dict(extra=1)]
        for key, value in (("aim.format", "9"), ("aim.layout", "{}"),
                           *(("aim.decide", json.dumps({**info, **change})) for change in bad)):
            model = onnx.load_model_from_string(graph)
            next(p for p in model.metadata_props if p.key == key).value = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                Artifact(model.SerializeToString(), FORMATS[1])

    def test_57_both_formats_apply_the_same_input_limits(self):
        for name in (HERE / "crate", HERE.parent / "generation/notice"):
            for ext in FORMATS:
                program = Artifact.open(name.with_suffix(ext))
                good = np.zeros((program.limit, program.width), np.uint8)
                self.assertEqual(len(program.run(good)[0]), program.limit)
                for bad in (np.zeros((program.limit+1, program.width), np.uint8), good[:, 1:], good[0],
                            good.astype(np.int64), good.tolist(), None, np.array(3, np.uint8)):
                    with self.subTest(name=name.name, ext=ext), self.assertRaises(ValueError):
                        program.run(bad)

    def test_57_classes_survive_in_both_formats(self):
        source = """record Item { x:u8 }
        model net from "c.safetensors"
        decide it:Item { propose m from top(net(it.x), 2) check true minimize m else unknown }"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            contract = Contract(("x",), ("lo", "hi"))
            (root / "c.safetensors").write_bytes(export_batch(
                [(np.array([[-1], [1]], np.float32), np.array([9, 0], np.float32))], contract, 1)[0])
            for raw, ext in zip(compile_record(source, root), FORMATS):
                path = root / ("d" + ext)
                path.write_bytes(raw)
                self.assertEqual(embedded(load_artifact(path), "net")[2], contract)

    def test_56_exhaustive_masks_and_impossible_threshold(self):
        rng = np.random.default_rng(60)
        data = rng.integers(0, 256, (81, 28), np.uint8)
        for j, row in enumerate(data):
            row[2:4] = [j % 7, j % 3]
            for field in row[4:].reshape(3,8):
                field[j%9:] = 0
        data[0] = 0
        data[1] = [1, 1, 0, 0, *([1]*24)]
        src = (HERE / "crate.aim").read_text("utf8")
        truth = []
        for kg, litres, lo, hi, *items in data.tolist():
            choices = []
            for m in range(256):
                picked = [i for i in range(8) if m & (1 << i)]
                if any(not items[i] for i in picked):
                    continue
                a,b,c = [sum(items[base+i] for i in picked) for base in (0,8,16)]
                if a <= kg and b <= litres and c >= lo + 256*hi:
                    choices.append((c, -m))
            best, neg = max(choices, default=(0, 0))
            truth.append([2 if choices else 3, -neg, best])
        out, status = compare(src, data)
        self.assertFalse(status.any())
        self.assertEqual(out.tolist(), truth)
        self.assertEqual(truth[1], [2, 1, 1])

    def test_57_alone_and_chunked(self):
        for name in ("crate", "short"):
            data = np.loadtxt(HERE/(name+".csv"), delimiter=",", ndmin=2, dtype=np.uint8)
            for ext in FORMATS:
                m = Artifact.open(HERE/(name+ext))
                reference = m.run(data)
                for part in (data[:0], data[:1], data[::-1].copy()):
                    outputs = m.run(part)
                    for port, expected in zip(outputs, reference):
                        goal = expected[::-1] if len(part) == len(data) else expected[:len(part)]
                        np.testing.assert_array_equal(port, goal)


class CommandTests(unittest.TestCase):
    """Programy AIM 6 przez wiersz poleceń: kody wyjścia, porcje i niepełne dane."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, data=b"", rc=0):
        p = subprocess.run([sys.executable, "-B", HERE.parents[1] / "aim.py", *args], input=data,
                           capture_output=True, cwd=self.root, timeout=60)
        err = p.stderr.decode("utf-8")
        self.assertNotIn("Traceback", err)
        self.assertEqual(p.returncode, rc, err)
        return p.stdout.decode("utf-8"), err

    def test_rows_above_batch_limit_keep_their_numbers(self):
        rng = np.random.default_rng(257)
        rows = rng.integers(0, 9, (257, 28), np.uint8)
        path = self.root / "rows.csv"
        path.write_text("".join(",".join(map(str, row)) + "\n" for row in rows.tolist()), "ascii")
        program = Artifact.open(HERE / "crate.safetensors")
        self.assertEqual(program.limit, 256)
        want = np.concatenate([program.run(rows[:256])[0], program.run(rows[256:])[0]])
        for args in (("run", HERE / "crate.onnx"), ("verify", HERE / "crate.aim")):
            out, _ = self.cli(*args, "--rows", path, "--json")
            got = [json.loads(line) for line in out.splitlines()]
            self.assertEqual([(x["row"], x["line"]) for x in got], [(i, i+1) for i in range(257)])
            self.assertEqual([x["choice"] or 0 for x in got], want[:, 1].tolist())
        for text, message in (('1,"2\n', "Wiersz 1"), ("0," * 27 + "256\n", "0…255"), ("1,2\n", "28 bajtów")):
            path.write_text(text, "ascii")
            out, err = self.cli("run", HERE / "crate.onnx", "--rows", path, rc=1)
            self.assertEqual(out, "")
            self.assertIn(message, err)

    def test_failed_row_and_partial_record(self):
        source = self.root / "div.aim"
        source.write_text("record D { a:u8 b:u8 } decide d:D { propose m from 0..3 "
                          "check d.a/d.b >= m maximize m else infeasible }", "utf-8")
        self.cli("build", source)
        for ext in FORMATS:
            model = source.with_suffix(ext)
            out, _ = self.cli("run", model, "--bytes", "2", "1", "2", "0", "--json", rc=1)
            self.assertEqual([json.loads(x)["status"] for x in out.splitlines()], [0, 3])
            self.assertEqual(self.cli("run", model, "--bytes", "2", "1", "2", "0", rc=1)[0], "")
            for flag in ("--json", "--rows-json"):
                out, err = self.cli("run", model, "--stdin", flag, data=bytes([2, 1, 1, 1, 9]), rc=1)
                lines = [json.loads(x) for x in out.splitlines()]
                self.assertEqual([x["choice"] for x in lines[:2]], [2, 1])
                # Z --json błąd jest ostatnim obiektem na wyjściu, z --rows-json tekstem na stderr.
                self.assertEqual(len(lines), 3 if flag == "--json" else 2)
                self.assertIn("Niepełny rekord 2", lines[2]["error"] if flag == "--json" else err)
                self.assertEqual(self.cli("run", model, "--stdin", flag)[0], "")
            self.assertEqual(self.cli("run", model, "--stdin", data=bytes([2, 1, 9]), rc=1)[0], "")
            self.assertIn("pełne rekordy", self.cli("run", model, "--save-state", "s", "--bytes", "2", "1", rc=1)[1])
            self.assertFalse((self.root / "s").exists())

    def test_partial_record_keeps_rows_in_run_and_verify(self):
        data = bytes([0, 0, 0, 0, 0, 0, 45, 1, 9])
        for command in (("run", HERE / "order.onnx"), ("run", HERE / "order.safetensors"),
                        ("verify", HERE / "order.aim")):
            for flag in ("--json", "--rows-json"):
                with self.subTest(command=command[0], flag=flag):
                    out, _ = self.cli(*command, "--stdin", flag, data=data, rc=1)
                    row = json.loads(out.splitlines()[0])
                    self.assertEqual((row["row"], row["status"]), (0, 0))
                    self.assertTrue(row["bytes"])

    def test_messages_name_the_program_kind(self):
        reader = HERE.parent / "recognition/review.onnx"
        for path, message in ((HERE / "crate.onnx", "decide"), (HERE / "order.safetensors", "record"),
                              (reader, "aim reader")):
            self.assertIn(message, self.cli("audit", path, path, "--model", "net", rc=1)[1])
            self.assertIn(message, self.cli("replace", path, "net", path, "-o", "new" + path.suffix, rc=1)[1])
        for path, message in ((HERE / "order.aim", "record"), (reader.with_suffix(".aim"), "recognize")):
            self.assertIn("programu " + message, self.cli("profile", path, rc=1)[1])

    def test_verify_reports_a_difference_between_formats(self):
        from unittest import mock
        from aim_lang.records import extensions
        programs = [Artifact.open(HERE / ("crate" + ext)) for ext in FORMATS]
        run = programs[1].run
        programs[1].run = lambda rows: (run(rows)[0] + 1, run(rows)[1])
        args = mock.Mock(json=True, rows_json=False, rows=None)
        with self.assertRaisesRegex(ValueError, "Niezgodność"):
            extensions.render(programs, args, bytes(28))


if __name__ == "__main__":
    unittest.main()
