"""Dlaczego decide nie znalazło rozwiązania: który warunek check odrzuca kandydatów i o ile."""
import json
from pathlib import Path
import sys

import numpy as np

from .extensions import Artifact
from .source import Record, tokens
from .axes import CANDIDATE, NUMBER, ROW, dependencies, evaluate, schedule
from aim_lang.core.contracts import load_tensors
from .decisions import CONFIG, compile_decision
from aim_lang.frames.ir import decode_plan, logits

# Ile brakuje do spełnienia porównania. Wartość dodatnia oznacza niespełniony warunek.
MISSING = {"<=": lambda a, b: a - b, "<": lambda a, b: a - b + 1, ">=": lambda a, b: b - a,
           ">": lambda a, b: b - a + 1, "==": lambda a, b: abs(a - b)}


def _compile(source, root):
    from .resolve import ResolveRecord, has_unknowns
    parser = ResolveRecord(source, root) if has_unknowns(source) else Record(source, root)
    if not parser.decision:
        raise ValueError("Wyjaśnienie dotyczy programów decide.")
    raw = compile_decision(parser, domains=getattr(parser, "domains", None), safe_only=True)[0]
    return parser, raw


def _prepare(source, root):
    parser, raw = _compile(source, root)
    program = Artifact(raw, ".safetensors")
    return program, _split(source, parser.check_span, parser.objective_span)


def conditions(source, root="."):
    return _prepare(source, root)[1]


def _split(source, check_span, objective_span):
    """Rozdziel koniunkcję na najwyższym poziomie wyrażenia rozpoznanego przez kompilator."""
    start, stop = check_span
    goal, end = objective_span
    depth, cuts = 0, []
    for word, pos in tokens(source[start:stop]):
        if word in ("(", "[", "{"):
            depth += 1
        elif word in (")", "]", "}"):
            depth -= 1
        elif not depth and word == "||":
            cuts.clear()
            break
        elif not depth and word == "&&":
            cuts.append(start + pos)
    result = []
    for a, b in zip([start, *(c + 2 for c in cuts)], [*cuts, stop]):
        fragment = source[a:b]
        text = " ".join(line.partition("#")[0] for line in fragment.splitlines())
        # Odstępy chronią słowa check i maximize przed sklejeniem, a nowy wiersz kończy komentarz.
        program = f"{source[:start]} {fragment}\n{source[stop:goal]} 0 {source[end:]}"
        result.append((" ".join(text.split()), program))
    return result


class Condition:
    def __init__(self, program, root):
        tensors = load_tensors(_compile(program, root)[1])
        self.info = json.loads(tensors.pop(CONFIG).tobytes())
        self.plan, self.networks, _ = decode_plan(tensors)
        plan, ops = self.plan, self.plan.ops
        self.flag = plan.slots[0][0]
        self.sides, self.missing = [], None
        test = self.flag
        # Reguła ma postać select(require, select(warunek, 1, 0), 2).
        while ops[test][0] == "select" and ops[ops[test][2]] != ("const", 1):
            test = ops[test][2]
        if ops[test][0] == "select":
            op, *sides = ops[ops[test][1]]
            if op in MISSING and all(plan.type(i).kind == "int" for i in sides):
                self.sides, self.missing = sides, MISSING[op]
        own = CANDIDATE if self.info["source"] == "range" else ROW | CANDIDATE
        axes = dependencies(plan, lambda i: own if i == plan.width-1 else ROW)
        self.steps = schedule(plan, axes, [self.flag, plan.failure, *self.sides])

    def candidates(self, rows):
        k, start = self.info["count"], self.info.get("offset", 0)
        if self.info["source"] == "range":
            return np.arange(k, dtype=NUMBER)[None]
        if self.info["source"] == "list":
            return rows[:, start:start+k].astype(NUMBER)
        name = self.info["model"]
        scores = logits(self.networks[name], rows[:, start:start+self.plan.sizes[name][0]], "f64")
        return np.argsort(-scores, axis=1, kind="stable")[:, :k].astype(NUMBER)

    def run(self, rows, ids):
        values = evaluate(self.plan, self.steps, {}, rows, ids, self.plan.width-1)
        shape = len(rows), self.info["count"]
        flag, failed = (np.broadcast_to(values[i], shape) for i in (self.flag, self.plan.failure))
        gap = None
        if self.missing:
            a, b = (values[i].astype(np.int64) for i in self.sides)
            gap = np.broadcast_to(self.missing(a, b), shape)
        return (flag == 1) & ~failed, failed, flag == 2, gap


def explain(source, rows, root="."):
    """Zwróć opis każdego rekordu. Warunki mają kolejność z programu, a kandydaci z propose."""
    return _explain(*_prepare(source, root), rows, root)


def _explain(program, fragments, rows, root):
    parts = [(text, Condition(code, root)) for text, code in fragments]
    step = min([program.limit, *(4096 * 64 // p.info["count"] for _, p in parts)])
    report = []
    for start in range(0, len(rows), step):
        block = rows[start:start+step]
        answers, statuses, *extra = program.run(block)
        choices = parts[0][1].candidates(block)
        ids = np.broadcast_to(choices, (len(block), choices.shape[1]))
        checked = [part.run(block, choices) for _, part in parts]
        passed = np.stack([x[0] for x in checked])
        refused = passed.shape[0] - passed.sum(0)
        for i, (answer, status) in enumerate(zip(answers.tolist(), statuses.tolist())):
            item = {"row": start + i, "status": status, "verdict": program.spec["verdicts"][answer[0]],
                    "candidates": ids.shape[1]}
            report.append(item)
            if status == 1:
                item["reason"] = "require"
                continue
            if status:
                item["reason"] = "arithmetic"
                continue
            if bool((refused[i] == 0).any()) != (answer[0] in (1, 2)):
                raise ValueError(f"Wiersz {start+i}: warunki nie zgadzają się z wynikiem programu.")
            if answer[0] in (1, 2):
                item["reason"] = "found"
                if extra:
                    item["choices"] = np.flatnonzero(extra[0][i]).tolist()
                continue
            item["reason"] = "check"
            item["conditions"] = []
            for (text, _), (good, failed, _, gap) in zip(parts, checked):
                alone = ~good[i] & (refused[i] == 1)
                entry = {"condition": text, "passed": int(good[i].sum()), "blocked_alone": int(alone.sum()),
                         "undefined": int(failed[i].sum())}
                usable = ~good[i] & ~failed[i]
                # Najpierw kandydat, któremu przeszkadza tylko ten warunek.
                usable = usable & alone if (usable & alone).any() else usable
                if usable.any():
                    where = np.flatnonzero(usable)
                    best = where[0] if gap is None else where[gap[i, where].argmin()]
                    entry["closest"] = int(ids[i, best])
                    entry["other_conditions_met"] = bool(alone[best])
                    if gap is not None:
                        entry["missing"] = int(gap[i, best])
                item["conditions"].append(entry)
    return report


def text(report):
    lines = []
    for item in report:
        head = f"Wiersz {item['row']}: "
        if item["reason"] != "check":
            lines.append(head + {"require": "dane nie spełniają require.",
                                 "arithmetic": "błąd obliczeń, na przykład dzielenie przez zero.",
                                 "found": f"{item['verdict']}, rozwiązanie istnieje."}[item["reason"]])
            continue
        lines.append(head + f"{item['verdict']}, żaden z {item['candidates']} kandydatów nie spełnia check.")
        for entry in item["conditions"]:
            line = (f"  {entry['condition']}\n    spełnia {entry['passed']}, "
                    f"tylko ten warunek przeszkadza {entry['blocked_alone']}")
            if entry["undefined"]:
                line += f", nie da się obliczyć dla {entry['undefined']}"
            if "missing" in entry:
                line += f". Najbliżej jest kandydat {entry['closest']}, różnica {entry['missing']}"
                line += "" if entry["other_conditions_met"] else ", ale nie spełnia też innych warunków"
            lines.append(line + ".")
    return "\n".join(lines) + "\n"


def main(argv=None):
    from aim import Parser, byte_value
    from aim_lang.frames.program import csv_batches
    from aim_lang.core.streaming import write_all
    parser = Parser(prog="aim why", description=__doc__)
    parser.add_argument("source", type=Path, help="Program decide (.aim)")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--rows", type=Path, help="CSV z bajtami rekordów")
    data.add_argument("--bytes", type=byte_value, nargs="+", help="Bajty jednego rekordu")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        source = args.source.read_text("utf-8-sig")
        program, fragments = _prepare(source, args.source.parent)
        width = program.width
        raw = b"".join(csv_batches(args.rows, width)) if args.rows else bytes(args.bytes)
        if not raw or len(raw) % width or (args.bytes is not None and len(raw) != width):
            raise ValueError(f"Podaj rekordy po {width} bajtów.")
        rows = np.frombuffer(raw, np.uint8).reshape(-1, width)
        report = _explain(program, fragments, rows, args.source.parent)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"aim: {error}\n")
    result = json.dumps(report, ensure_ascii=False, indent=1) + "\n" if args.json else text(report)
    write_all(sys.stdout.buffer, result.encode("utf-8"))


if __name__ == "__main__":
    main()
