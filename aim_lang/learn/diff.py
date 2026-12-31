"""Porównanie skończonych dziedzin rekordów AIM, bez wykonywania działań aplikacji."""
from itertools import islice
import json
from math import prod
from pathlib import Path

import numpy as np

from aim_lang.records.extensions import Artifact
from aim_lang.records.source import FIELD_BYTES


MAX_ROWS = 65536
MAX_OUTPUT = 2 ** 21  # budżet pojedynczych elementów wyjściowych w raporcie


def _models(item):
    if isinstance(item, Artifact):
        return [item]
    pair = isinstance(item, tuple) and len(item) == 2
    try:
        if pair:
            return [Artifact(raw, ext) for raw, ext in zip(item, (".safetensors", ".onnx"))]
        return [Artifact.open(item)]
    except KeyError as error:
        if error.args not in (("aim.kind",), ("aim.format",)):
            raise
        location = "" if pair else f" {item}"
        raise ValueError(f"Plik{location} nie zawiera pełnego opisu programu AIM. "
                         "Polecenie aim diff wymaga dwóch modeli AIM z deklaracją record "
                         "i blokiem frame lub decide.") from error


def _layout(m):
    if m.kind not in ("record", "decide"):
        raise ValueError("diff obsługuje programy record z frame lub decide.")
    return m.kind, m.spec["fields"], m.spec.get("domains", {})


def _scalars(fields):
    if not 1 <= sum(prod(f["shape"]) for f in fields.values()) <= 16:
        raise ValueError("diff wymaga 1–16 skalarów u8, u16le, i16le lub u24le po rozwinięciu tablic.")
    result = {}
    for name, info in fields.items():
        size = FIELD_BYTES[info["element"]]
        for i, subscript in enumerate(np.ndindex(*info["shape"])):
            key = name + "".join(f"[{n}]" for n in subscript)
            result[key] = dict(offset=info["offset"] + i*size, size=size, signed=info["element"] == "i16le")
    return result


def _domain(fields, declared, request):
    names = sorted(fields, key=lambda k: fields[k]["offset"])
    if request == "order":
        if names != list("abc") or any(f["size"] != 1 for f in fields.values()):
            raise ValueError("Dziedzina order wymaga pól a, b, c typu u8.")
        request = dict.fromkeys(names, [0, 7])
        skip = 1  # w porządku leksykograficznym pusty rekord jest pierwszy
    else:
        skip = 0
    if request is None:
        request = {}
    if not isinstance(request, dict) or request.keys() - fields.keys():
        raise ValueError("Dziedzina musi zawierać wyłącznie nazwy pól rekordu.")
    ranges = {}
    for name in names:
        default = [-32768, 32768] if fields[name]["signed"] else [0, 1 << (8 * fields[name]["size"])]
        allowed = declared.get(name, default)
        bounds = request.get(name, allowed)
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or
                any(type(x) is not int for x in bounds) or
                not allowed[0] <= bounds[0] < bounds[1] <= allowed[1]):
            raise ValueError(f"Niewłaściwe granice pola {name}. Koniec zakresu jest wyłączny.")
        ranges[name] = list(bounds)
    return ranges, skip


def _run(models, rows):
    ports = models[0].run(rows)
    for model in models[1:]:
        other = model.run(rows)
        if len(ports) != len(other) or any(
                x.dtype != y.dtype or not np.array_equal(x, y) for x, y in zip(ports, other)):
            raise ValueError("ONNX i SafeTensors nie dają tego samego wyniku.")
    return ports


def _value(model, ports, i, deadline):
    raw, status, extra = model.result(ports, i)
    if model.kind == "decide":
        decision = extra["verdict"]
        refused = bool(status) or decision in ("UNKNOWN", "INFEASIBLE")
        return dict(status=status, refused=refused, **extra)
    value = list(raw)
    refused = bool(status) or not value
    if deadline is not None and not refused and len(value) != 1:
        raise ValueError("Termin można porównać dla jednego bajtu czasu.")
    decision = None if deadline is None or refused else value[0] <= deadline
    return dict(status=status, refused=refused, value=value, fits=decision)


def _decision(result):
    return tuple(result.get(k) for k in ("status", "refused", "verdict", "choice", "choices", "fits"))


def _inputs(ranges, skip, count):
    # itertools.product kopiuje całe osie do krotek, nawet przy limicie dwóch wierszy.
    axes = tuple(ranges.values())
    for index in range(skip, skip + count):
        row = []
        for lo, hi in reversed(axes):
            index, remainder = divmod(index, hi - lo)
            row.append(lo + remainder)
        yield tuple(reversed(row))


def expand(report):
    """Odtwórz każdą zmianę bez ponownego uruchamiania modeli."""
    runs = iter(report["runs"])
    run = next(runs, None)
    ranges = {k: report["ranges"][k] for k in report["axes"]}
    for i, row in enumerate(_inputs(ranges, report["skip"], report["checked"])):
        if run is None:
            return
        if run["start"] <= i < run["stop"]:
            yield dict(index=i, values=dict(zip(ranges, row)),
                       before=run["before"], after=run["after"])
            if i + 1 == run["stop"]:
                run = next(runs, None)


def compare(old, new, *, domain=None, limit=MAX_ROWS, deadline=None):
    """Porównaj pliki, obiekty Artifact albo pary (SafeTensors, ONNX) w obu wykonawcach."""
    left, right = _models(old), _models(new)
    kind, fields, declared = layout = _layout(left[0])
    for key in ("measures", "teacher"):
        if any(m.spec.get(key) != left[0].spec.get(key) for m in left + right):
            raise ValueError(f"Porównanie wymaga zgodnych metadanych aim.{key}.")
    if any(_layout(m) != layout or m.width != left[0].width for m in left + right):
        raise ValueError("Niezgodne typy, układy wejścia lub dziedziny pól opcjonalnych.")
    if type(limit) is not int or not 1 <= limit <= MAX_ROWS:
        raise ValueError(f"Limit diff musi wynosić od 1 do {MAX_ROWS}.")
    if domain is None and all(m.meta.get("aim.generation") == "generation.packing/1" for m in left + right):
        domain = "order"
    if domain == "order" and deadline is None:
        deadline = 15
    if deadline is not None and (kind != "record" or type(deadline) is not int or not 0 <= deadline <= 255):
        raise ValueError("Termin jest dozwolony dla record z czasem 0–255.")
    fields = _scalars(fields)
    ranges, skip = _domain(fields, declared, domain)
    total = prod(b-a for a, b in ranges.values()) - skip
    width = max(m.spec.get("count", m.spec.get("output", 1)) for m in left + right)
    checked = min(total, limit, MAX_OUTPUT // max(1, width))
    batch = min(2048, *(m.limit for m in left + right))
    rows = _inputs(ranges, skip, checked)
    changes, runs = 0, []
    counters = dict(changed_decisions=0, changed_status=0, changed_refusals=0, changed_ties=0)
    first, last = None, None
    for start in range(0, checked, batch):
        chunk = list(islice(rows, batch))
        if first is None:
            first = chunk[0]
        last = chunk[-1]
        data = np.empty((len(chunk), left[0].width), np.uint8)
        for column, name in enumerate(ranges):
            f = fields[name]
            values = np.array([x[column] for x in chunk], np.int64)
            for i in range(f["size"]):
                data[:, f["offset"]+i] = (values >> (8*i)) % 256
        lports, rports = _run(left, data), _run(right, data)
        for i in range(len(chunk)):
            before = _value(left[0], lports, i, deadline)
            after = _value(right[0], rports, i, deadline)
            if before == after:
                continue
            changes += 1
            counters["changed_decisions"] += _decision(before) != _decision(after)
            counters["changed_status"] += before["status"] != after["status"]
            counters["changed_refusals"] += before["refused"] != after["refused"]
            counters["changed_ties"] += before.get("choices") != after.get("choices")
            index = start + i
            if (runs and runs[-1]["stop"] == index and runs[-1]["before"] == before
                    and runs[-1]["after"] == after):
                runs[-1]["stop"] += 1
            else:
                runs.append(dict(start=index, stop=index+1, before=before, after=after))
    return dict(kind=kind, axes=list(ranges), total=total, checked=checked, complete=checked == total, limit=limit,
                ranges=ranges, skip=skip, first=first, last=last, deadline=deadline,
                changed=changes, **counters, runs=runs)


def register(subparsers):
    parser = subparsers.add_parser("diff", help="Porównaj wyniki dwóch programów na skończonej dziedzinie")
    parser.add_argument("old", type=Path, nargs="?")
    parser.add_argument("new", type=Path, nargs="?")
    parser.add_argument("--project", type=Path, help="Porównaj wersje projektu evolve w trybie obserwacji")
    parser.add_argument("--html", type=Path, help="Zapisz lokalny raport projektu")
    parser.add_argument("--limit", type=int, default=MAX_ROWS)
    parser.add_argument("--deadline", type=int)
    parser.add_argument("--domain", help='order lub JSON z zakresami, np. {"start":[0,13]}')
    parser.add_argument("--json", action="store_true")


def command(args):
    if getattr(args, "project", None) is not None:
        from . import evolve
        if args.old or args.new or args.domain is not None:
            raise ValueError("Projekt określa obie wersje i dziedzinę. Pomiń pliki i --domain.")
        report = evolve.project_diff(args.project, limit=args.limit, deadline=args.deadline)
        if args.html:
            evolve.write_html(report, args.html)
        print(json.dumps(report, ensure_ascii=False) if args.json else evolve.summary(report))
        return 0 if report["complete"] else 2
    if not args.old or not args.new or getattr(args, "html", None):
        raise ValueError("Podaj dwa programy albo --project KATALOG [--html RAPORT.html].")
    domain = args.domain
    if domain is not None and domain != "order":
        domain = json.loads(domain)
        if not isinstance(domain, dict):
            raise ValueError("Podaj obiekt JSON z zakresami.")
    report = compare(args.old, args.new, domain=domain, limit=args.limit, deadline=args.deadline)
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(f"Sprawdzono {report['checked']}/{report['total']} rekordów. Zmiany {report['changed']}, "
              f"decyzje {report['changed_decisions']}, odmowy {report['changed_refusals']}.")
        if not report["complete"]:
            print("Wynik częściowy. Nie uprawnia do aktywacji.")
        for row in expand(report):
            print(f"{row['values']}  {row['before']} → {row['after']}")
    return 0 if report["complete"] else 2
