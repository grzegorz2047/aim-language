"""Odbiór oceniacza E5: własny generator dzienników w postaci produkcyjnej, zmyślone czasy, własne granice t. Bez modeli i pomiaru."""
import sys, json, copy, hashlib, math, random, shutil, statistics as st
from collections import Counter
from pathlib import Path
base, root, fake = map(lambda p: Path(p).resolve(), sys.argv[1:4]); sys.path.insert(0, str(base/"e5"))
import e5plan as pl, e5input as inp, e5score as sc, e5telemetry as te
SRC = hashlib.sha256((base/"e5"/"RUN.sha256").read_bytes()).hexdigest()
ctx = inp.production(root, SRC, check_packages=False); plan = json.loads((base/"e5"/"SCHEDULE.json").read_bytes())
enc = lambda x: (json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n").encode(); sha = lambda b: hashlib.sha256(b).hexdigest()
# 1. harmonogram, własny przegląd
P = plan["primary"]; assert len(P) == 32 and [c["model"] for c in P] == [0, 1]*16
c = Counter((x["model"], x["pair"], x["order"], tuple(x["lengths"])) for x in P); print("harmonogram: komórek", len(c), "każda po", set(c.values()))
def tq(p, v):
    f = lambda x: math.exp(math.lgamma((v+1)/2)-math.lgamma(v/2))/math.sqrt(v*math.pi)*(1+x*x/v)**(-(v+1)/2)
    def F(t, n=2000): h = t/n; return .5+h/3*(f(0)+f(t)+4*sum(f(h*i) for i in range(1, n, 2))+2*sum(f(h*i) for i in range(2, n, 2)))
    lo, hi = 0., 20.
    for _ in range(45):
        m = (lo+hi)/2; lo, hi = (m, hi) if F(m) < p else (lo, m)
    return lo
T95, T9875 = tq(.95, 15), tq(.9875, 15)
def sens(pid):
    r = dict(cpu=0, affinity=[0], pid=pid, tid=pid, threads=1, thp_disabled=True, VmSwap_KiB=0, AnonHugePages_KiB=0, probe_ns=5, probe_checksum=te._CHECKSUM,
             frequency_khz=None, cpu_stat=None, voluntary_ctxt_switches=1, nonvoluntary_ctxt_switches=2); return dict(before=dict(r), after=dict(r))
def build(ratio, sd=0., seed=1, rej=(), with_b=False, hook=None, stop_b=None, cost=60*10**9):
    """ratio(model, długość) = prawdziwe C/A. Zwraca katalog i wiersze dziennika przed spięciem łańcuchem."""
    R = random.Random(seed); out = fake/"out"; shutil.rmtree(out, ignore_errors=True); out.mkdir(); (out/"schedule.json").write_bytes(enc(plan))
    ev, t, pid, idx, truth = [], 10**9, 1000, 0, {}
    ev.append(("start", dict(context=sha(enc(ctx)), mode="production", source=SRC, plan=sha(enc(plan)), with_b=with_b, elapsed=t)))
    def block(cell):
        nonlocal t, pid, idx
        idx += 1; ev.append(("block", dict(index=idx, cell=cell, elapsed=t))); ev.append(("begin", dict(snapshot=dict(total_ticks=10**6, steal_ticks=0, cpu_stat=None))))
        name = ctx["models"][cell["model"]]; bad = idx in rej; rec = []
        noise = {L: R.gauss(0, sd) for L in (32, 200)}
        for v in cell["order"]:
            pid += 1; rd = {}
            for L in cell["lengths"]:
                e3 = ctx["data"][name]["e3"][cell["pair"]+(4 if L == 200 else 0)]; s = 10**8
                if v == "C": s = round(10**8/(ratio(name, L)*math.exp(noise[L])*(3 if bad else 1)))
                rd[str(L)] = dict(ttft_ns=2*10**8, steps_ns=[s]*63, tokens_sha256=e3["tokens_sha256"], logits_sha256=e3["logits_sha256"], minflt_ttft=0, minflt_decode=9)
            ident = dict(mode="production", source=SRC, index=idx, cell=cell, variant=v, model=name, libs=ctx["libs"], package=ctx["data"][name]["C" if v == "C" else "AB"],
                         prompts_sha256=sha(enc([ctx["data"][name]["ids"][cell["pair"]+(4 if L == 200 else 0)] for L in cell["lengths"]])))
            body = dict(identity=ident, pid=pid, readings=rd); t += cost
            if hook: hook(body, idx, v)
            b = enc(body); (out/f"{idx:03d}-{v}.json").write_bytes(b)
            r = dict(identity=ident, pid=pid, sha256=sha(b), sensors=sens(pid), outputs={L: {k: rd[L][k] for k in ("tokens_sha256", "logits_sha256")} for L in rd}); rec.append(r); ev.append(("process", dict(receipt=r)))
        end = dict(total_ticks=10**6+12000, steal_ticks=61 if bad else 60, cpu_stat=None); pol = dict(status="reject", reasons=["selected CPU steal > 0.5%"]) if bad else dict(status="accept", reasons=[])
        ev.append(("decision", dict(end=end, policy=pol, elapsed=t))); return bad
    q = [[], []]
    for cell in P:
        if block(cell): q[cell["model"]].append(plan["replacements"][cell["slot"]][0])
    while any(q):
        for w in q:
            if w:
                x = w.pop(0)
                if block(x): w.append(plan["replacements"][x["slot"]][x["attempt"]])
    inc = with_b and t <= 3600*10**9; ev.append(("primary_complete", dict(elapsed=t, include_b=inc)))
    if inc:
        for i, cell in enumerate(plan["descriptive"]):
            if i == stop_b: ev.append(("stop", dict(reason="ValueError: 90 min limit or clock error"))); return out, ev
            block(cell)
    ev.append(("complete", dict(blocks=idx, workers=pid-1000, elapsed=t))); return out, ev
def save(out, ev):
    last, b = "0"*64, b""
    for i, (k, d) in enumerate(ev):
        line = enc(dict(seq=i, prev=last, kind=k, data=d)); last = sha(line); b += line
    (out/"journal.jsonl").write_bytes(b)
def go(out, ev): save(out, ev); return sc.score(out, ctx)
def czas(r): return r["status"] + ("" if r["valid"] else " ("+r["reason"][:70]+")")
bad = 0
def chk(n, r, want, valid=True):
    global bad; ok = r["status"] == want and r["valid"] is valid; bad += not ok; print("OK " if ok else "ŹLE", n, "->", czas(r)); return r
k = lambda v: (lambda m, L: v)
chk("prawda 1,05", go(*build(k(1.05))), "pass"); chk("prawda 0,95", go(*build(k(.95))), "fail"); chk("jedna komórka 0,98", go(*build(lambda m, L: .98 if (m, L) == ("qwen3", 200) else 1.2)), "fail")
chk("1,00 i szum 5%", go(*build(k(1.), .05)), "inconclusive")
r = chk("1,20 i szum 5%, 3 odrzucone, zakłócone 3x", go(*build(k(1.2), .05, 3, rej=(2, 7, 33))), "pass")
# 2. granice własnym wzorem z tych samych plików
worst = 0
for m in ctx["models"]:
    for L in ("32", "200"):
        d = r["clean"]["models"][m][L]["decode"]; ids = r["clean"]["models"][m]["index"]; x = []
        for i in ids:
            a, c_ = (sum(json.loads((fake/"out"/f"{i:03d}-{v}.json").read_bytes())["readings"][L]["steps_ns"]) for v in "AC"); x.append(math.log(a/c_))
        mu, se = st.fmean(x), st.stdev(x)/4; worst = max(worst, abs(d["lower95"]-math.exp(mu-T95*se)), abs(d["upper98_75"]-math.exp(mu+T9875*se))); assert len(ids) == 16
print("granice: największa różnica wobec mojego wzoru %.1e" % worst, "t", round(T95, 5), round(T9875, 5)); bad += worst > 1e-8
chk("B opisowo, całość", go(*build(k(1.1), with_b=True, cost=50*10**9)), "pass")
r = go(*build(k(1.1), with_b=True, cost=50*10**9, stop_b=5)); print("UWAGA przerwana dodatkowa część B po pełnym A/C ->", czas(r))
# 3. uszkodzenia
def atak(n, zmiana, want="inconclusive", **kw):
    out, ev = build(k(1.05), **kw); zmiana(out, ev); return chk(n, go(out, ev), want, False)
def pre(e, kind, n=0): return [d for kk, d in e if kk == kind][n]
def steal(o, e): pre(e, "decision", 3)["end"]["steal_ticks"] = 500
def brak(o, e): del e[10:20]
def zamiana(o, e): a, b = o/"001-A.json", o/"001-C.json"; x, y = a.read_bytes(), b.read_bytes(); a.write_bytes(y); b.write_bytes(x)
def czasy(o, e): p = o/"004-C.json"; p.write_bytes(p.read_bytes().replace(b"95238095", b"55238095"))
def rpid(o, e): p = pre(e, "process", 5)["receipt"]; p["pid"] = 1001; [p["sensors"][w].update(pid=1001) for w in p["sensors"]]
def limit(o, e): pre(e, "complete")["elapsed"] = 7200*10**9
def etyk(o, e): a, b = (pre(e, "process", i)["receipt"]["identity"] for i in (0, 1)); a["variant"], b["variant"] = b["variant"], a["variant"]
def sw(o, e): pre(e, "process", 2)["receipt"]["sensors"]["after"]["VmSwap_KiB"] = 4
def e3(o, e): pre(e, "process", 2)["receipt"]["outputs"]["32"]["logits_sha256"] = "0"*64
def odrz(o, e): d = pre(e, "decision", 1); d["policy"] = dict(status="reject", reasons=["selected CPU steal > 0.5%"])
def dod(o, e): (o/"099-A.json").write_bytes(b"{}\n")
def ogon(o, e): e.append(("complete", dict(pre(e, "complete"))))
for n, f in (("steal 4% z decyzją accept", steal), ("usunięte wiersze dziennika", brak), ("zamienione pliki A i C", zamiana), ("poprawione czasy", czasy), ("powtórzony PID", rpid), ("120 min", limit), ("zamienione etykiety", etyk),
             ("swap", sw), ("inne logity", e3), ("odrzucenie bez powodu", odrz), ("dodatkowy plik", dod), ("dopisany koniec", ogon), ("brak końca", lambda o, e: e.pop())): atak(n, f)
def h62(b, i, v): (i, v) == (3, "C") and b["readings"]["32"]["steps_ns"].pop()
atak("62 kroki", lambda o, e: 0, hook=h62); atak("pięć odrzuceń jednego modelu", lambda o, e: 0, rej=(1, 3, 5, 7, 9))
out, ev = build(k(1.05)); save(out, ev); x = copy.deepcopy(ctx); x["mode"] = "synthetic"; chk("kontekst synthetic w ocenie produkcyjnej", sc.score(out, x), "inconclusive", False)
out, ev = build(k(.95)); save(out, ev); (out/"summary.json").write_bytes(b'{"status":"pass","valid":true}\n'); chk("podłożone summary.json", sc.score(out, ctx), "fail")
print("błędów", bad)
# 4. limit 120 minut i raport błędów stron
import subprocess
print("--- limit i minflt"); bad = 0; M = 60*10**9
assert pl.LIMIT == 120*M and plan["limit_ns"] == 120*M
def koniec(t):
    out, ev = build(k(1.05), cost=90*10**9); pre(ev, "complete")["elapsed"] = t; return go(out, ev)
out, ev = build(k(1.05), cost=90*10**9); print("zwykły dziennik trwa", round(ev[-1][1]["elapsed"]/M, 1), "min"); chk("96 min, ponad stary limit", go(out, ev), "pass")
chk("120 min minus 1 ns", koniec(120*M-1), "pass"); chk("równo 120 min", koniec(120*M), "inconclusive", False); chk("120 min plus 1 ns", koniec(120*M+1), "inconclusive", False)
def polecenie(out):
    r = subprocess.run([sys.executable, "-I", "-B", str(base/"e5"/"e5minflt.py"), "--e14", str(root), "--out", str(out), "--source-sha256", SRC], capture_output=True)
    return r.returncode, (json.loads(r.stdout) if r.stdout else None), r.stderr.decode(errors="replace").strip()
def spr(n, ok): global bad; bad += not ok; print("OK " if ok else "ŹLE", n)
R = random.Random(7); wzor = {}
def losowe(b, i, v):
    for L, r in b["readings"].items():
        r["minflt_decode"] = R.randrange(10**6 if i in (3, 8) else 20000); r["minflt_ttft"] = R.randrange(10**6); r["steps_ns"] = [R.randrange(9*10**7, 11*10**7) for _ in range(63)]
        if i not in (3, 8): wzor.setdefault((b["identity"]["model"], L, v), []).append((r["minflt_decode"], sum(r["steps_ns"])))
out, ev = build(k(1.), rej=(3, 8), hook=losowe); save(out, ev); przed = sha((out/"journal.jsonl").read_bytes()); ocena = sc.score(out, ctx)
rc, rap, err = polecenie(out); ok = rc == 0 and ocena["valid"]; ost = []
for m in ctx["models"]:
    for L in ("32", "200"):
        x = rap["cells"][m][L]; f = {v: st.median(a for a, _ in wzor[m, L, v]) for v in "AC"}; t = {v: st.median(c for _, c in wzor[m, L, v]) for v in "AC"}
        proc = 100*abs(f["C"]-f["A"])*1000/t["A"]; ost.append((round(proc, 4), x["warning"]))
        ok &= x["pairs"] == 16 == len(wzor[m, L, "A"]) and x["median_minflt_decode"] == f and x["median_decode_ns"] == t and abs(x["estimated_percent"]-proc) < 1e-12 and x["warning"] is (proc > .1)
spr(f"mediany i ostrzeżenia jak w moim rachunku {ost}", ok); spr("dziennik i ocena bez zmian", przed == sha((out/"journal.jsonl").read_bytes()) and ocena == sc.score(out, ctx))
def prog(d):
    def h(b, i, v):
        for r in b["readings"].values(): r["steps_ns"] = [10**8]*63; r["minflt_decode"] = 100 + ((6300 + d) if v == "C" else 0)
    return h
for d, w in ((-1, False), (0, False), (1, True)):
    out, ev = build(k(1.), hook=prog(d)); save(out, ev); rc, rap, err = polecenie(out); spr(f"próg 0,1%, {d:+d} zdarzenie -> ostrzeżenie {w}", rc == 0 and all(c["warning"] is w for z in rap["cells"].values() for c in z.values()))
out, ev = build(k(1.05), with_b=True, cost=70*10**9); save(out, ev); rc, rap, err = polecenie(out); spr("dziennik z żądaniem B odrzucony: "+err[:60], rc == 2 and rap is None)
out, ev = build(k(1.05)); ev.pop(); save(out, ev); rc, rap, err = polecenie(out); spr("niepełny dziennik odrzucony: "+err[:60], rc == 2 and rap is None)
print("błędów w części 4:", bad)
