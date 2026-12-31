"""AIM 7.3. Obliczenia na osiach rekordu i kandydata wobec dwóch niezależnych wykonań."""
import json
from pathlib import Path
import random
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from aim_lang.records.extensions import Artifact, FORMATS
from aim_lang.records.source import compile_record
from aim_lang.records import axes
from aim_lang.records.axes import CANDIDATE, ROW, cost_source, dependencies, needed, schedule
from aim_lang.core.contracts import load_tensors, save_tensors
from aim_lang.records.decisions import Grid
from aim_lang.frames.program import metadata
from aim_lang.frames.ir import decode_plan, execute, logits


HERE = Path(__file__).resolve().parents[1] / "examples/decisions"
LAYOUT = "record R { a: u8 b: u8 w: u16le v: [u8; 5] z: [u8; 5] p: [u8; 6] }\n"
WIDTH = 20


class Author:
    """Losuj wyrażenie AIM razem z jego zapisem w Pythonie. Python liczy każdą parę osobno."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.proposal = True

    def leaf(self):
        r = self.rng
        i = r.randrange(5)
        options = [
            ("m", "m"), ("m", "m"), ("r.a", "r[0]"), ("r.b", "r[1]"), ("r.w", "(r[2]+256*r[3])"),
            (f"r.v[{i}]", f"r[{4+i}]"), (str(i), str(i)), (f"bit(m, {i})", f"(m>>{i}&1)"),
            (f"bit(r.a, {i})", f"(r[0]>>{i}&1)"), ("sum(r.v)", "sum(r[4:9])"), ("max(r.z)", "max(r[9:14])"),
            ("min(r.v[1:4])", "min(r[5:8])"), ("argmax(r.v)", "r[4:9].index(max(r[4:9]))"),
            ("argmin(r.z)", "r[9:14].index(min(r[9:14]))"), ("count(r.v)", "sum(x!=0 for x in r[4:9])"),
            ("count(r.z, m)", "r[9:14].count(m)"), ("count(r.v, r.b)", "r[4:9].count(r[1])"),
            ("masked_sum(r.v, r.z)", "sum(x for x,y in zip(r[4:9],r[9:14]) if y)"),
            ("sum(r.v[2:2])", "0"), ("count(r.v[0:0], m)", "0*m"), ("count(r.z[5:5], r.a)", "0"),
            ("argmax(r.v[1:1])", "-1"), ("max(r.z[0:0])", "0")]
        # Warunek require powstaje przed propozycją, więc nie zna jeszcze m.
        return r.choice([x for x in options if self.proposal or not re.search(r"\bm\b", x[0])])

    def linear(self):
        """Suma iloczynów blisko granicy int32, w losowej kolejności i ze stałymi."""
        r = self.rng
        terms = []
        for _ in range(r.randint(2, 5)):
            n = r.choice([1, 7, 257, 5000, 20000, 33000])
            row, python = r.choice([("r.a", "r[0]"), ("r.b", "r[1]"), (f"r.v[{(i := r.randrange(5))}]", f"r[{4+i}]")])
            if r.random() < .4:
                terms.append((f"({row} + {n}) * (m + {n})", f"({python}+{n})*(m+{n})"))
            else:
                terms.append((f"{row} * {n} * m", f"{python}*{n}*m"))
        for _ in range(r.randint(0, 2)):
            n = r.choice([500000000, 1000000000, 2000000000, 2147483647])
            terms.append((str(n), str(n)))
        r.shuffle(terms)
        text, python = terms[0]
        for a, b in terms[1:]:
            sign = r.choice("+-")
            text, python = f"{text} {sign} {a}", f"{python}{sign}{b}"
        return f"({text})", f"({python})"

    def number(self, depth):
        r = self.rng
        if self.proposal and r.random() < .08:
            return self.linear()
        if depth <= 0 or r.random() < .2:
            return self.leaf()
        kind = r.randrange(6)
        if kind == 0 and self.proposal:
            n = r.randint(2, 5)
            row, python = r.choice([("r.v[i]", "r[4+i]"), ("r.z[i]", "r[9+i]"), ("r.a", "r[0]")])
            if r.random() < .5:
                other, second = self.number(0)
                row, python = f"({row} + {other})", f"({python}+{second})"
            return (f"sum(i in 0..{n}, {row} * bit(m, i))", f"sum({python}*(m>>i&1) for i in range({n}))")
        a, x = self.number(depth-1)
        b, y = self.number(depth-1)
        if kind == 1:
            return f"({a} / ({b} + 1))", f"({x}//({y}+1))"
        op, python = r.choice([("+", "+"), ("+", "+"), ("-", "-"), ("*", "*"), ("%", "%"), ("/", "//")])
        return f"({a} {op} {b})", f"({x}{python}{y})"

    def condition(self, depth):
        r = self.rng
        if depth and r.random() < .5:
            a, x = self.condition(depth-1)
            b, y = self.condition(depth-1)
            op, python = r.choice([("&&", "and"), ("||", "or")])
            return f"({a} {op} {b})", f"({x} {python} {y})"
        if r.random() < .1:
            a, x = self.condition(0)
            return f"!({a})", f"(not {x})"
        a, x = self.number(depth+1)
        b, y = self.number(depth)
        op = r.choice(["==", "!=", "<", "<=", ">", ">="])
        return f"({a} {op} {b})", f"({x}{op}{y})"

    def program(self):
        r = self.rng
        source = r.choice([f"0..{r.choice([1, 2, 7, 64, 255, 256])}"] * 2
                          + [f"r.p limit {r.randint(1, 6)}", f"top(net(r.v), {r.randint(1, 6)})"])
        self.proposal = False
        ready = self.condition(0) if r.random() < .5 else None
        self.proposal = True
        check, goal = self.condition(r.randrange(3)), self.linear() if r.random() < .25 else self.number(3)
        objective = r.choice(["maximize", "minimize"])
        text = (LAYOUT + ('model net from "net.safetensors"\n' if source.startswith("top") else "")
                + f"decide r: R {{ propose m from {source}\n"
                + (f"require {ready[0]}\n" if ready else "")
                + f"check {check[0]}\n{objective} {goal[0]}\n"
                + ("else infeasible }" if source.startswith("0") else "else unknown }"))
        return text, source, ready and ready[1], check[1], goal[1], objective


def python_answer(rows, candidates, ready, check, goal, objective, full):
    """Wynik z definicji języka, bez planu, tensorów i osi."""
    ready, check, goal = [compile(x, "rule", "eval") if x else None for x in (ready, check, goal)]
    answers, statuses = [], []
    for row, options in zip(rows.tolist(), candidates.tolist()):
        best, status = None, 0
        for m in options:
            scope = {"r": row, "m": m, "sum": sum, "max": max, "min": min, "range": range, "zip": zip}
            try:
                if ready and not eval(ready, scope):
                    status = max(status, 1)
                    continue
                if eval(check, scope):
                    cost = eval(goal, scope)
                    key = (cost if objective == "maximize" else -cost, -m)
                    best = max(best, key) if best else key
            except ZeroDivisionError:
                status = 3
        if status:
            answer = [0, 0, 0]
        elif best is None:
            answer = [3 if full else 0, 0, 0]
        else:
            answer = [2 if full else 1, -best[1], abs(best[0])]
        answers.append(answer)
        statuses.append(status)
    return np.array(answers, np.int64).reshape(-1, 3), np.array(statuses, np.int64)


def expanded_answer(raw, rows):
    """Wykonanie z AIM 6 i 7.0: powiel rekord dla każdego kandydata i sprawdź go osobno."""
    tensors = load_tensors(raw)
    info = json.loads(tensors.pop("decision.policy").tobytes())
    plan, networks, _ = decode_plan(tensors)
    k, start, full = info["count"], info.get("offset", 0), info["source"] == "range"
    if full:
        masks = np.broadcast_to(np.arange(k, dtype=np.uint8), (len(rows), k))
    elif info["source"] == "list":
        masks = rows[:, start:start+k]
    else:
        name = info["model"]
        scores = logits(networks[name], rows[:, start:start+plan.sizes[name][0]], "f64")
        masks = np.argsort(-scores, axis=1, kind="stable")[:, :k].astype(np.uint8)
    pairs = np.column_stack((np.repeat(rows, k, axis=0), masks.reshape(-1)))
    parts = [execute(plan, networks, pairs[i:i+512]) for i in range(0, len(pairs), 512)]
    data = np.concatenate([p[0] for p in parts]).reshape(len(rows), k, 5)
    errors = np.concatenate([p[2] for p in parts]).reshape(len(rows), k)
    valid = data[:, :, 0] == 1
    status = np.where(errors.any(1), 3, (data[:, :, 0] == 2).any(1).astype(np.int64))
    cost = data[:, :, 1:].astype(np.int64) @ np.array([1, 256, 65536, 16777216])
    keys = np.where(valid, (cost if info["objective"] == "maximize" else -cost) * 256 - masks, -(1 << 60))
    i = np.arange(len(rows)), keys.argmax(1)
    result = np.column_stack((np.where(valid.any(1), 2 if full else 1, 3 if full else 0),
                              masks[i], cost[i])).astype(np.int64)
    result[~valid.any(1), 1:] = 0
    result[status != 0] = 0
    return masks, (result, status)


def network(folder):
    weight = np.array([[1, 0, 0, -1, 0], [0, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, -1],
                       [.5, .5, 0, 0, 0], [0, 0, -2, 0, 1]], np.float32)
    (Path(folder) / "net.safetensors").write_bytes(
        save_tensors({"weight": weight, "bias": np.zeros(6, np.float32)}, {}))


def records(seed, count=24):
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, 256, (count, WIDTH), np.uint8)
    rows[1::3] = rng.integers(0, 9, rows[1::3].shape)
    rows[2::3] = rng.integers(0, 2, rows[2::3].shape)
    rows[0] = 0
    rows[-1] = 255
    return rows


def check_random(test, seeds, folder):
    """Porównaj losowe programy. Zwróć liczbę sprawdzonych i statystykę wyników."""
    network(folder)
    seen = {}
    for seed in seeds:
        text, source, ready, check, goal, objective = Author(seed).program()
        try:
            pair = compile_record(text, folder)
        except ValueError:
            continue  # Wyrażenie poza zakresem liczb lub ujemny koszt.
        rows = records(seed)
        masks, expected = expanded_answer(pair[0], rows)
        answers = [python_answer(rows, masks, ready, check, goal, objective, source.startswith("0"))]
        for raw, ext in zip(pair, FORMATS):
            program = Artifact(raw, ext)
            step = min(program.limit, len(rows))
            parts = [program.run(rows[i:i+step]) for i in range(0, len(rows), step)]
            answers.append([np.concatenate(x) for x in zip(*parts)])
        for name, got in zip(("python", "safetensors", "onnx"), answers):
            for port, wanted in zip(got, expected, strict=True):
                np.testing.assert_array_equal(port, wanted, err_msg=f"{name}, ziarno {seed}\n{text}")
                test.assertEqual(port.dtype, wanted.dtype)
        for kind in (source[0], *map(int, expected[1]), *(f"v{v}" for v in expected[0][:, 0])):
            seen[kind] = seen.get(kind, 0) + 1
        seen["programy"] = seen.get("programy", 0) + 1
    return seen


def rule(goal, check="true", source="0..8", objective="maximize"):
    end = "infeasible" if source.startswith("0") else "unknown"
    return LAYOUT + f"decide r: R {{ propose m from {source} check {check} {objective} {goal} else {end} }}"


def grid(source, folder="."):
    """Osie i kolejność obliczeń programu, tak jak widzi je wykonawca."""
    raw = compile_record(source, folder)[0]
    tensors = load_tensors(raw)
    info = json.loads(tensors.pop("decision.policy").tobytes())
    plan = decode_plan(tensors)[0]
    return plan, Grid(plan, info)


class AxisTests(unittest.TestCase):
    def ports(self, source, rows):
        """Uruchom oba formaty, a ONNX także zwykłą sesją z domyślną optymalizacją."""
        import onnxruntime as ort
        safe, graph = compile_record(source)
        expected = expanded_answer(safe, rows)[1]
        plain = ort.InferenceSession(graph, providers=["CPUExecutionProvider"]).run(None, {"input": rows})
        for got in (Artifact(safe, FORMATS[0]).run(rows), Artifact(graph, FORMATS[1]).run(rows), plain):
            for port, wanted in zip(got, expected, strict=True):
                np.testing.assert_array_equal(port, wanted, err_msg=source)
        return expected

    def test_random_programs_match_two_independent_executions(self):
        with tempfile.TemporaryDirectory() as folder:
            seen = check_random(self, range(100, 420), folder)
        # Próba ma obejmować każde źródło propozycji, każdy stan i każdy werdykt.
        self.assertGreater(seen["programy"], 80)
        for kind in ("0", "r", "t", 0, 1, 3, "v0", "v1", "v2", "v3"):
            self.assertGreater(seen.get(kind, 0), 0, kind)

    def test_integer_division_survives_graph_optimization(self):
        rows = records(7)
        for goal in ("1 / (r.a + 1) * r.b", "r.b * (1 / (r.a + 1))", "(5 % 4) / (r.a + 1) * r.b",
                     "1 / (m + 1) * r.b", "1 / (r.a + 1) * m"):
            for source in ("0..8", "0..1", "r.p limit 1", "r.p limit 4"):
                with self.subTest(goal=goal, source=source):
                    self.ports(rule(goal, source=source), rows)

    def test_axes_and_matrix_product(self):
        plan, g = grid((HERE / "crate.aim").read_text("utf-8"))
        both = [i for i in needed(plan, [g.flag, plan.failure, g.cost]) if g.axes[i] == ROW | CANDIDATE]
        dots = [s for s in g.steps if isinstance(s, tuple)]
        # Trzy sumy (masa, objętość, punkty) i obecność rzeczy. Bez mnożeń wykonywanych dla każdej pary.
        self.assertEqual([len(s[2]) for s in dots], [8] * 4)
        self.assertTrue(all(s[4] is np.float32 for s in dots))
        self.assertFalse([i for i in g.steps if not isinstance(i, tuple) and plan.ops[i][0] == "*" and i in both])
        self.assertEqual({g.axes[i] for i in g.fixed}, {0, CANDIDATE})
        listed = grid(rule("m + r.a", source="r.p limit 3"))[1]
        self.assertEqual(listed.fixed, [])

    def test_dot_type_follows_the_proved_bound(self):
        # Granica 255*255*(k+1) przekracza 2^24 dopiero dla k=258.
        rows = records(11)
        for factor, dtype in ((257, np.float32), (258, np.float64), (33000, np.float64)):
            goal = f"r.a * {factor} * m + r.b * m"
            with self.subTest(factor=factor):
                plan, g = grid(rule(goal))
                (_, i, products, _, kind), = [s for s in g.steps if isinstance(s, tuple)]
                bound = sum(plan.types[a].high * plan.types[b].high for a, b, _ in products)
                self.assertIs(kind, dtype)
                self.assertEqual(kind is np.float32, bound <= 2 ** 24)
                self.ports(rule(goal), rows)
        # Znaki się znoszą, ale granica liczy moduły, więc wynik pośredni też jest dokładny.
        self.ports(rule("1000000000 + r.w * 15000 * bit(m, 0) - r.w * 14999 * bit(m, 0) + r.a * m"), rows)

    def test_regrouped_sum_stays_in_range(self):
        rows = records(13)
        limit = 2 ** 31 - 1
        for goal in ("(r.a + 33000) * (m + 33000) - 2000000000 + (r.b + 33000) * (m + 33000)",
                     "r.a * 20000 * bit(m, 0) + 2000000000 - r.b * 20000 * bit(m, 1) - r.a * 5000 * bit(m, 0)"):
            with self.subTest(goal=goal):
                self.ports(rule(goal, source="0..2"), rows)
        self.ports(rule("m", "r.a * 20000 * m - 500000000 + r.b * 20000 * m > 2000000000", "0..256"), rows)
        for rest, outside in ((limit - 2 * 255 * 255, 1), (limit - 2 * 255 * 255 + 1, 0)):
            # Granica obejmuje też składniki poza iloczynami.
            source = rule("m", f"r.a * m - r.b * m - {rest} < 0")
            with self.subTest(rest=rest):
                # Poza granicą iloczyn obejmuje samą różnicę, a stała zostaje osobnym działaniem.
                self.assertEqual([len(s[3]) for s in grid(source)[1].steps if isinstance(s, tuple)], [outside])
                self.ports(source, rows)

    def test_empty_slices_are_constants(self):
        rows = records(17)
        for name in ("sum", "min", "max", "count", "argmin", "argmax"):
            for goal in (f"{name}(r.v[0:0]) + 1", f"r.a * ({name}(r.v[3:3]) + 1) + r.b * m"):
                with self.subTest(goal=goal):
                    self.ports(rule(goal), rows)
        for goal in ("r.a * count(r.v[0:0], m) + r.b * m", "r.a * masked_sum(r.v[1:1], r.z[1:1]) + r.b * m",
                     "count(r.v[0:0], r.a) + m"):
            for source in ("0..2", "r.p limit 3"):
                with self.subTest(goal=goal, source=source):
                    self.ports(rule(goal, source=source), rows)

    def test_reordered_partials_must_fit_int32(self):
        rows = records(12, 4)
        rows[:, 2:4] = np.array([65535, 60000, 52000, 0], dtype="<u2").view(np.uint8).reshape(-1, 2)
        # W pierwszym przypadku przepełnia się sam iloczyn macierzy (2 621 400 000).
        # W drugim iloczyn mieści się w int32, lecz z pierwszym składnikiem reszty już nie.
        cases = [
            ("r.w * 20000 * bit(m,0) - 1000000000 + r.w * 20000 * bit(m,1) > 1300000000", 2),
            ("r.w * 15000 * bit(m,0) + 600000000 - 800000000 + r.w * 15000 * bit(m,1) > 1600000000", 1),
        ]
        for check, successes in cases:
            with self.subTest(check=check):
                source = rule("m", check, "0..4")
                self.assertFalse(any(isinstance(s, tuple) for s in grid(source)[1].steps))
                with np.errstate(over="raise", invalid="raise"):
                    answer, status = self.ports(source, rows)
                self.assertEqual(answer.tolist(), [[2, 3, 3]]*successes + [[3, 0, 0]]*(4-successes))
                self.assertFalse(status.any())

    def test_subtracted_rest_next_to_a_matrix_product(self):
        rows = np.zeros((2, WIDTH), np.uint8)
        rows[:, :3] = [[3, 2, 100], [1, 0, 7]]
        # 5m > 100 oraz m > 7, a z odjętym kandydatem 4m > 100 i brak rozwiązania.
        for check, expected in (("r.a*m + r.b*m - r.w > 0", [[2, 21, 21], [2, 8, 8]]),
                                ("r.a*m + r.b*m - (r.w + m) > 0", [[2, 26, 26], [3, 0, 0]])):
            with self.subTest(check=check):
                source = rule("m", check, "0..256", "minimize")
                dots = [s for s in grid(source)[1].steps if isinstance(s, tuple)]
                self.assertEqual([{sign for _, sign in s[3]} for s in dots], [{-1}])
                answer, status = self.ports(source, rows)
                self.assertEqual(answer.tolist(), expected)
                self.assertFalse(status.any())

    def test_long_sum_is_taken_apart_once(self):
        tail = " + r.a" * 300
        for goal, walks in (("m" + tail, 0), ("r.a*m" + tail, 0), ("r.a*m + r.b*m" + tail, 1)):
            source = rule(goal, source="0..4")
            with self.subTest(walks=walks), mock.patch("aim_lang.records.axes._terms", wraps=axes._terms) as terms:
                grid(source)
                # Kompilator i wykonawca układają plan osobno, ale zawsze od tej samej sumy.
                self.assertEqual(len({call.args[3] for call in terms.call_args_list}), walks)

    def test_empty_slice_before_rows_and_concatenated_with_a_full_axis(self):
        rows = records(13, 9)
        for goal in ("sum(r.v[0:0]) * bit(m,0) + r.a * bit(m,1)",
                     "(argmax(r.v[2:2])+1) * bit(m,0) + r.a * bit(m,1)",
                     "(count(r.v[0:0],m)+1) * r.a + bit(m,1) * r.b",
                     "(count(r.v[1:1],r.a)+1) * m + bit(m,1) * r.b"):
            with self.subTest(goal=goal):
                source = rule(goal, source="0..4")
                self.ports(source, rows)
                self.ports(source, rows[:1])

    def test_cost_is_read_once_for_a_scalar_goal(self):
        for goal in ("m", "r.a", "7", "r.w * m + 1", "2147483647 - m"):
            with self.subTest(goal=goal):
                plan, g = grid(rule(goal))
                self.assertIsNotNone(cost_source(plan))
                self.ports(rule(goal), records(3))
        plan, _ = grid(rule("m"))
        plan.slots[1], plan.slots[2] = plan.slots[2], plan.slots[1]
        self.assertIsNone(cost_source(plan))

    def test_partition_order_and_empty_batch(self):
        for name in ("crate", "short"):
            for raw, ext in zip(compile_record((HERE / f"{name}.aim").read_text("utf-8"), HERE), FORMATS):
                program = Artifact(raw, ext)
                rows = np.random.default_rng(5).integers(0, 256, (97, program.width), np.uint8)
                rows[::2] %= 9
                whole = program.run(rows)
                order = np.random.default_rng(6).permutation(len(rows))
                with self.subTest(name=name, ext=ext):
                    for port, part in zip(whole, program.run(rows[order]), strict=True):
                        np.testing.assert_array_equal(port[order], part)
                    parts = zip(*(program.run(rows[a:b]) for a, b in ((0, 1), (1, 1), (1, 34), (34, 97))))
                    for port, pieces in zip(whole, parts, strict=True):
                        np.testing.assert_array_equal(port, np.concatenate(pieces))
                    self.assertEqual([p.shape for p in program.run(rows[:0])], [(0, 3), (0,)])

    def test_run_does_not_change_input_or_later_results(self):
        rows = records(9)
        program = Artifact(compile_record(rule("m * 3", "m < r.a"))[0], FORMATS[0])
        copy, first = rows.copy(), program.run(rows)
        program.run(rows[:3])
        for a, b in zip(first, program.run(rows), strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(rows, copy)


if __name__ == "__main__":
    unittest.main()
