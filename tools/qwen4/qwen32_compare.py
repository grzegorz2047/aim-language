"""Compare Qwen2.5-32B IQ1_M CPU records. See docs/qwen32-compare.md.

This tool does not load a model, run inference or measure performance.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from struct import iter_unpack
import sys


MODEL = "f844733912ba8e3f70f5ad3e95e913f6e65c4803c66578a4adab487ec8e7e334"
INDEX = "651c1bd282810badcf1a5ba892cd0b82acc9f70e47aaf1289a3c1ecf2f017b0b"
REFERENCE = "46974534e211561782ef15fe145db495d09871de"
VOCAB, CONTEXT = 152064, 256
LENGTHS = {1, 2, 4, 7, 8, 9, 15, 16, 17, 26, 27, 32, 192, 200, 248}
LONG = {(32, 56), (200, 56), (192, 64), (248, 8)}
ROLES = ("llama.cpp", "aim")
MAX_BYTES = 16 << 20


def require(ok, where):
    if not ok:
        raise ValueError(where)


def fields(obj, names, where):
    require(type(obj) is dict and obj.keys() == set(names.split()), f"{where} fields")


def text(value):
    return type(value) is str and bool(value.strip()) and bool(value.encode("utf-8"))


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def fingerprint_rows(rows):
    """Stream contiguous FP32LE row byte buffers. Retain only the summaries."""
    records = []
    for j, values in enumerate(rows):
        with memoryview(values).cast("B") as row:
            require(j < CONTEXT and len(row) == VOCAB * 4, f"invalid row {j} width or context")
            best, winner = -float("inf"), None
            for i, (score,) in enumerate(iter_unpack("<f", row)):
                if not isfinite(score):
                    raise ValueError(f"non-finite row {j} logit {i}")
                if score > best:
                    best, winner = score, i
            records.append(dict(row=j, argmax=winner, logits_sha256=sha256(row).hexdigest()))
    require(records, "empty prefill")
    return records


def _unique(items):
    result = {}
    for key, value in items:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _load(path):
    with path.open("rb") as f:
        blob = f.read(MAX_BYTES + 1)
    require(len(blob) <= MAX_BYTES, f"{path.name} too large")
    obj = json.loads(blob.decode("utf-8"), object_pairs_hook=_unique)
    # Reject NaN, infinity and unpaired surrogate escapes even in echoed records.
    json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return obj, sha256(blob).hexdigest()


def _same(actual, expected):
    # JSON booleans and floating-point values must not compare equal to integer IDs.
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def validate_plan(plan):
    fields(plan, "schema synthetic config builds shared_operators cases", "plan")
    require(plan["schema"] == "qwen32-cpu-plan-v2" and type(plan["synthetic"]) is bool, "plan schema")
    cfg = plan["config"]
    fields(cfg, "gguf_sha256 index_sha256 llama_revision backend host threads context batch "
                "ubatch kv_dtype attention arithmetic sampler", "config")
    require(cfg["gguf_sha256"] == MODEL and cfg["index_sha256"] == INDEX, "wrong model or index")
    rev = cfg["llama_revision"]
    require(text(rev) and re.fullmatch("[0-9a-f]{40}", rev)
            and (rev == REFERENCE or rev.startswith("fd36a77cf")), "llama.cpp revision")
    require(cfg["backend"] == "cpu" and cfg["sampler"] == "greedy" and cfg["kv_dtype"] in ("f16", "f32")
            and integer(cfg["context"], CONTEXT, CONTEXT) and integer(cfg["threads"], 1, 65535)
            and integer(cfg["batch"], 1, 65535) and integer(cfg["ubatch"], 1, cfg["batch"])
            and all(text(cfg[k]) for k in ("host", "attention", "arithmetic")), "CPU configuration")
    builds = plan["builds"]
    require(type(builds) is dict and builds.keys() in ({"llama.cpp"}, set(ROLES)), "builds")
    require(type(plan["shared_operators"]) is bool, "shared_operators")
    if "aim" in builds:
        require(all(type(b) is dict for b in builds.values())
                and builds["aim"].get("executable_sha256") != builds["llama.cpp"].get("executable_sha256"),
                "A/C requires distinct executables")
    for role, build in plan["builds"].items():
        fields(build, "source_sha256 executable_sha256 compiler flags", role)
        require(digest(build["source_sha256"]) and digest(build["executable_sha256"])
                and text(build["compiler"]) and text(build["flags"]), f"{role} build")
    seen = set()
    require(type(plan["cases"]) is list and plan["cases"], "empty plan")
    for case in plan["cases"]:
        fields(case, "id prompt prompt_ids prefill_chunks kernels steps", "case")
        name, ids = case["id"], case["prompt_ids"]
        require(text(name) and name not in seen and text(case["prompt"]), "case ID or prompt")
        seen.add(name)
        require(type(ids) is list and ids and all(integer(i, 0, VOCAB - 1) for i in ids)
                and integer(case["steps"], 0, CONTEXT - len(ids)), f"{name} token IDs or context")
        chunks = case["prefill_chunks"]
        require(type(chunks) is list and all(type(batch) is list and batch
                and all(integer(n, 1, cfg["ubatch"]) for n in batch) and sum(batch) <= cfg["batch"]
                for batch in chunks) and sum(map(sum, chunks)) == len(ids), f"{name} prefill_chunks")
        # A kernel path for every observed prefill microbatch and every subsequent decode.
        count = sum(map(len, chunks)) + max(0, case["steps"] - 1)
        paths = case["kernels"]
        require(type(paths) is dict and paths.keys() == builds.keys()
                and all(type(p) is list and len(p) == count and all(map(text, p))
                        for p in paths.values()), f"{name} kernel sequence")


def _run(run, role, plan, pin):
    fields(run, "schema synthetic role run_id plan_sha256 config build cases", role)
    require(run["schema"] == "qwen32-cpu-run-v2" and run["role"] == role and text(run["run_id"])
            and run["synthetic"] is plan["synthetic"] and run["plan_sha256"] == pin, f"{role} binding")
    require(_same(run["config"], plan["config"]) and _same(run["build"], plan["builds"][role]),
            f"{role} configuration or version")
    require(type(run["cases"]) is list and len(run["cases"]) == len(plan["cases"]), f"{role} case count")
    for case, record in zip(plan["cases"], run["cases"]):
        label = f"{role} {case['id']}"
        fields(record, "id prompt prompt_ids reset prefill_chunks kernels prefill_rows steps", label)
        for key in ("id", "prompt", "prompt_ids", "prefill_chunks"):
            require(_same(record[key], case[key]), f"{label} {key}")
        require(record["reset"] is True and type(record["steps"]) is list
                and len(record["steps"]) == case["steps"], f"{label} reset or step count")
        require(_same(record["kernels"], case["kernels"][role]), f"{label} kernel sequence")
        rows = record["prefill_rows"]
        require(type(rows) is list and len(rows) == len(case["prompt_ids"]), f"{label} prefill rows")
        for j, row in enumerate(rows):
            fields(row, "row argmax logits_sha256", f"{label} prefill row {j}")
            require(integer(row["row"], j, j) and integer(row["argmax"], 0, VOCAB - 1)
                    and digest(row["logits_sha256"]), f"{label} prefill row {j}")
        for i, step in enumerate(record["steps"]):
            at = f"{label} step {i}"
            fields(step, "active phase input_token token logits_sha256 kv_sha256 trace", at)
            if i == 0:
                require(step["phase"] == "prefill" and step["input_token"] is None
                        and step["logits_sha256"] == rows[-1]["logits_sha256"]
                        and step["token"] == rows[-1]["argmax"], f"{at} final prefill row")
            else:
                require(step["phase"] == "decode" and _same(step["input_token"], record["steps"][i-1]["token"]),
                        f"{at} decode input")
            n = len(case["prompt_ids"]) + i
            require(integer(step["active"], n, n) and integer(step["token"], 0, VOCAB - 1)
                    and digest(step["logits_sha256"])
                    and (step["kv_sha256"] is None or digest(step["kv_sha256"])), at)
            require(type(step["trace"]) is list, f"{at} trace")
            for t in step["trace"]:
                fields(t, "layer op f32le", f"{at} trace")
                require(integer(t["layer"], -1, 63) and text(t["op"]) and text(t["f32le"])
                        and len(t["f32le"]) % 8 == 0 and re.fullmatch("[0-9a-f]+", t["f32le"]),
                        f"{at} trace values")


def _difference(a, b):
    require(len(a["trace"]) == len(b["trace"]), "different trace lengths")
    for left, right in zip(a["trace"], b["trace"]):
        x, y = left["f32le"], right["f32le"]
        require(len(x) == len(y) and left["layer"] == right["layer"] and left["op"] == right["op"],
                "different trace layouts")
        if x != y:
            j = next(i for i in range(0, len(x), 8) if x[i:i+8] != y[i:i+8])
            return dict(field="trace", layer=left["layer"], op=left["op"], index=j // 8,
                        reference=x[j:j+8], candidate=y[j:j+8])
    for key in ("kv_sha256", "logits_sha256", "token"):
        if a[key] is not None and b[key] is not None and a[key] != b[key]:
            return dict(field=key, reference=a[key], candidate=b[key])
    return None


def _observations(ref, other):
    compared, missing, prefill, first = 0, 0, 0, None
    for a, b in zip(ref["cases"], other["cases"]):
        for j, (x, y) in enumerate(zip(a["prefill_rows"], b["prefill_rows"])):
            prefill += 1
            if x != y and first is None:
                key = "logits_sha256" if x["logits_sha256"] != y["logits_sha256"] else "argmax"
                first = dict(case=a["id"], phase="prefill", row=j, field=key,
                             reference=x[key], candidate=y[key],
                             argmax=[x["argmax"], y["argmax"]])
        for i, (x, y) in enumerate(zip(a["steps"], b["steps"])):
            missing += x["kv_sha256"] is None or y["kv_sha256"] is None
            compared += 1
            if (diff := _difference(x, y)) and first is None:
                first = dict(case=a["id"], step=i, phase=x["phase"], **diff)
    return dict(first_difference=first, steps=compared, prefill_rows=prefill,
                kv_compared=compared - missing)


def prefix_differences(cases):
    """Check a reference against itself, in case order, then row order.

    Each trie node represents exactly the IDs through the current position.
    Keeping its first observation suffices to detect the first disagreement.
    """
    nodes = {}
    first = argmax = None
    for case in cases:
        node = 0
        for i, (token, row) in enumerate(zip(case["prompt_ids"], case["prefill_rows"], strict=True)):
            node, name, prior = nodes.setdefault((node, token), (len(nodes) + 1, case["id"], row))
            for field in ("logits_sha256", "argmax"):
                if prior[field] != row[field]:
                    diff = dict(left_case=name, right_case=case["id"], row=i, field=field,
                                left=prior[field], right=row[field])
                    if first is None:
                        first = diff
                    if field == "argmax" and argmax is None:
                        argmax = diff
            if first and argmax:
                return first, argmax
    return first, argmax


def compare(plan_path, ref_path, aim_path, pin, *, aa=False, repeat_path=None):
    """Match only the recorded observations against an independently pinned plan."""
    plan, actual = _load(plan_path)
    require(pin == actual, "plan SHA-256")
    validate_plan(plan)
    require(aa or "aim" in plan["builds"], "A/C requires an AIM build")
    require(not (aa and repeat_path is not None), "Choose A/A or A/C with a repeat")
    ref, ref_sha = _load(ref_path)
    other, other_sha = _load(aim_path)
    _run(ref, "llama.cpp", plan, pin)
    _run(other, "llama.cpp" if aa else "aim", plan, pin)
    require(ref["run_id"] != other["run_id"], "duplicate run_id")
    sizes = {(len(c["prompt_ids"]), c["steps"]) for c in plan["cases"]}
    flags = []
    if plan["synthetic"]:
        flags.append("synthetic")
    if plan["config"]["llama_revision"] != REFERENCE:
        flags.append("alternate-reference")
    if not LONG <= sizes or not LENGTHS <= {n for n, _ in sizes}:
        flags.append("short-or-incomplete-suite")
    if any(not steps for _, steps in sizes):
        flags.append("prefill-only-cases")
    first_prefix, first_argmax = prefix_differences(ref["cases"])
    if first_prefix:
        flags.append("prefix-dependent-reference")
    if not aa and plan["shared_operators"]:
        flags.append("shared-operators")
    control = repeat_sha = None
    if repeat_path is not None:
        repeat, repeat_sha = _load(repeat_path)
        _run(repeat, "llama.cpp", plan, pin)
        require(repeat["run_id"] not in (ref["run_id"], other["run_id"]), "duplicate run_id")
        control = _observations(ref, repeat)
        if control["kv_compared"] < control["steps"]:
            flags.append("incomplete-reference-kv")
    elif not aa:
        flags.append("no-reference-repeat")
    result = _observations(ref, other)
    if result["kv_compared"] < result["steps"]:
        flags.append("partial-kv" if result["kv_compared"] else "logits-only")
    state = "preliminary" if flags else "matched-records"
    if result["first_difference"]:
        state = "unstable-reference" if aa else "mismatch"
    if control and control["first_difference"]:
        state = "unstable-reference"
    return dict(status=state, comparison="A/A" if aa else "A/C", limitations=flags, **result,
                prefix_difference=first_prefix, prefix_argmax_difference=first_argmax,
                plan_sha256=pin, reference_sha256=ref_sha, other_sha256=other_sha,
                repeat_sha256=repeat_sha, control=control, performance_evaluated=False)


def example(root):
    """Write a deliberately synthetic, incomplete interoperability fixture."""
    def save(name, value):
        raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        with (root / name).open("xb") as f:
            f.write(raw)
        return sha256(raw).hexdigest()

    root.mkdir(exist_ok=False)
    cfg = dict(gguf_sha256=MODEL, index_sha256=INDEX, llama_revision=REFERENCE, backend="cpu",
               host="synthetic", threads=1, context=CONTEXT, batch=256, ubatch=128, kv_dtype="f16",
               attention="synthetic", arithmetic="synthetic", sampler="greedy")
    builds = {role: dict(source_sha256=str(i)*64, executable_sha256=str(i+2)*64,
                         compiler="synthetic", flags="synthetic") for i, role in enumerate(ROLES)}
    prompt = dict(id="synthetic-1", prompt="Próba", prompt_ids=[1, 2], prefill_chunks=[[2]])
    paths = {role: ["synthetic-prefill", "synthetic-decode"] for role in ROLES}
    plan = dict(schema="qwen32-cpu-plan-v2", synthetic=True, config=cfg, builds=builds,
                shared_operators=False, cases=[dict(**prompt, steps=2, kernels=paths)])
    pin = save("plan.json", plan)
    rows = [dict(row=i, argmax=2+i, logits_sha256=str(3+i)*64) for i in range(2)]
    steps = [dict(active=2+i, phase="decode" if i else "prefill", input_token=3 if i else None,
                  token=3+i, logits_sha256=str(4+i)*64, kv_sha256=None, trace=[])
             for i in range(2)]
    for name, role in zip(("reference.json", "candidate.json", "repeat.json"), (*ROLES, "llama.cpp")):
        case = dict(**prompt, reset=True, steps=steps, prefill_rows=rows, kernels=plan["cases"][0]["kernels"][role])
        save(name, dict(schema="qwen32-cpu-run-v2", synthetic=True, role=role, plan_sha256=pin,
                        config=cfg, build=builds[role], run_id="synthetic-"+name, cases=[case]))
    return pin


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("example").add_argument("root", type=Path)
    check = commands.add_parser("check")
    for name in ("plan", "reference", "candidate"):
        check.add_argument(name, type=Path)
    check.add_argument("--plan-sha256", required=True)
    mode = check.add_mutually_exclusive_group()
    mode.add_argument("--aa", action="store_true", help="compare two independent llama.cpp runs")
    mode.add_argument("--repeat", type=Path, help="verify the reference against another llama.cpp run")
    opts = cli.parse_args(args)
    try:
        if opts.action == "example":
            print(example(opts.root))
            return 0
        result = compare(opts.plan, opts.reference, opts.candidate, opts.plan_sha256,
                         aa=opts.aa, repeat_path=opts.repeat)
    except (OSError, ValueError, RecursionError) as error:
        print(json.dumps(dict(status="invalid", error=str(error))), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return {"matched-records": 0, "mismatch": 1, "unstable-reference": 1, "preliminary": 3}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
