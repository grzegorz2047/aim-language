"""Losowe, poprawne plany ramek i ich wykonanie w Node.js. Pomocnik test_pack.py."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from aim_lang.frames.ir import BOOL, Plan, byte

JS = """const fs=require('fs'),d=process.argv[1]+'/';let bad=0;
for(const s of JSON.parse(fs.readFileSync(d+'jobs.json'))){
 const e=new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(d+s.id+'.wasm'))).exports;
 const u=new Uint8Array(e.memory.buffer),x=fs.readFileSync(d+s.id+'.in');let same=true;
 s.want.forEach((w,i)=>{u.set(x.subarray(i*s.input,(i+1)*s.input),0);const r=e.run(),n=r&65535;let h=2166136261;
  for(const v of [...u.slice(s.at,s.at+s.output),n&255,n>>8,r>>>16])h=Math.imul(h^v,16777619)>>>0;same&&=h===w;});
 bad+=!same;}
console.log(bad);"""


def network(rng, width, kind):
    sizes = [width, *rng.integers(1, 9, rng.integers(1, 4))]
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        w = rng.integers(-9, 10, (b, a)).astype(np.float32); c = rng.integers(-300, 300, b).astype(np.float32)
        if kind == 1: w, c = w * np.float32(.125), c * np.float32(.25)
        if kind == 2: w = w * 30
        if rng.random() < .3 and b > 1: w[-1], c[-1] = w[0], c[0]      # remis
        layers.append((w, c))
    return layers


def random_plan(rng, seen):
    width = int(rng.integers(1, 40)); nets = {}; names = []
    for k in range(rng.integers(0, 3)):
        nets[f"m{k}"] = network(rng, int(rng.integers(1, width + 1)), int(rng.integers(3)))
    sizes = {n: (v[0][0].shape[1], *(w.shape[0] for w, _ in v)) for n, v in nets.items()}
    plan = Plan(width, int(rng.integers(1, 12)), sizes, "f64" if rng.random() < .7 else "f32", version=2)
    plan.node("true"); plan.node("false")
    ops = ["const", "field", "vector", "at", "ngrams", "overlap", "trim_prefix", "min", "max", "argmin", "argmax", "sum", "count", "count2", "masked_sum", "call", "calls", "callall",
           "label", "margin", "abs", "abs-", "not", "select", "digit", "+", "-", "*", "/", "%", "==", "!=", ">", "<", ">=", "<=", "and", "or"]
    pick = lambda test: (lambda c: int(rng.choice(c)) if c else None)([i for i, t in enumerate(plan.types) if test(t)])
    number = lambda t: t.kind == "int"
    for _ in range(rng.integers(20, 90)):
        op = str(rng.choice(ops)); a = pick(number); b = pick(number)
        try:
            if op == "const": plan.node(op, int(rng.choice([rng.integers(0, 256), rng.integers(-40, 40), rng.integers(-100000, 100000)])))
            elif op == "field": plan.node(op, int(rng.integers(width)))
            elif op == "vector": x, y = sorted(int(v) for v in rng.integers(0, width + 1, 2)); plan.node(op, x, y)
            elif op == "at":
                v = pick(lambda t: t.kind == "vector" and t.width > 0)
                plan.node("at", v, int(rng.integers(0, plan.types[v].width)))
            elif op == "ngrams":
                plan.node("ngrams", pick(lambda t: t.kind == "vector"), int(rng.integers(8, 33)))
            elif op in ("overlap", "trim_prefix"):
                plan.node(op, pick(lambda t: t.kind == "vector"), pick(lambda t: t.kind == "vector"))
            elif op in ("min", "max", "argmin", "argmax", "sum", "count"):
                if op in ("min", "max") and rng.random() < .3: plan.node(op)
                else: plan.node(op, pick(lambda t: t.kind == "vector"))
            elif op == "count2": plan.node("count", pick(lambda t: t.kind == "vector"), pick(byte))
            elif op == "masked_sum":
                v = pick(lambda t: t.kind == "vector"); n = plan.types[v].width
                plan.node(op, v, pick(lambda t: t.kind == "vector" and t.width == n))
            elif op.startswith("call"):
                m = str(rng.choice(list(sizes))); n = sizes[m][0]
                if op == "calls": plan.node("call", m, *(pick(byte) for _ in range(n)))
                elif op == "call":
                    v = pick(lambda t: t.kind == "vector" and t.width == n)
                    if v is not None and rng.random() < .5: plan.node("call", m, v)
                    else: x = int(rng.integers(0, width - n + 1)); plan.node("call", m, plan.node("vector", x, x + n))
                else: plan.node("call", m)
            elif op in ("label", "margin"): plan.node(op, pick(lambda t: t.kind == "logits"))
            elif op == "abs-": plan.node("abs", pick(lambda t: number(t) and t.low < 0))
            elif op == "abs": plan.node(op, a)
            elif op == "not": plan.node(op, pick(lambda t: t == BOOL))
            elif op == "select":
                x = pick(lambda t: t.kind in ("int", "bool")); plan.node(op, pick(lambda t: t == BOOL), x, pick(lambda t: t.kind == plan.types[x].kind))
            elif op == "digit": plan.node(op, pick(lambda t: number(t) and t.low >= 0), int(rng.integers(0, 10)))
            elif op in ("and", "or"): plan.node(op, pick(lambda t: t == BOOL), pick(lambda t: t == BOOL))
            elif op in "/%*": plan.node(op, pick(lambda t: number(t) and t.low >= 0), pick(lambda t: number(t) and t.low >= 0))
            else: plan.node(op, a, b)
        except (ValueError, TypeError):
            continue
    # Wynikiem są cyfry i bajty późnych wartości, żeby błąd w środku był widoczny na wyjściu.
    late = [i for i, t in enumerate(plan.types) if number(t)]
    codes = []
    for i in late[::-1][:20]:
        t = plan.types[i]
        if byte(t): codes.append(i)
        elif t.low >= 0: codes.append(plan.node("digit", i, 0))
        else:
            try: codes.append(plan.node("digit", plan.node("abs", i), 0)); codes.append(plan.node("select", plan.node("<", i, plan.node("const", 0)), plan.node("const", 45), plan.node("const", 43)))
            except ValueError: pass
    bools = [i for i, t in enumerate(plan.types) if t == BOOL]
    slots = [[c, 0 if rng.random() < .6 else int(rng.choice(bools))] for c in codes[:plan.output]]
    plan.finish(slots, int(rng.choice(bools)) if rng.random() < .2 else 1)
    seen.update(op[0] for op in plan.ops)
    return plan, nets


def run_modules(jobs):
    """Liczba programów, w których choć jeden wiersz różni się od wykonawcy NumPy."""
    with tempfile.TemporaryDirectory() as folder:
        root, specs = Path(folder), []
        for k, (module, spec, rows, want) in enumerate(jobs):
            (root / f"{k}.wasm").write_bytes(module)
            (root / f"{k}.in").write_bytes(rows.tobytes())
            specs.append(dict(spec, id=k, want=want))
        (root / "jobs.json").write_text(json.dumps(specs), "utf-8")
        done = subprocess.run(["node", "-e", JS, folder], capture_output=True, text=True, timeout=60)
        if done.returncode:
            raise AssertionError(done.stderr[-1500:])
        return int(done.stdout)
