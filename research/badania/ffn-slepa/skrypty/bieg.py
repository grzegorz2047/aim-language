"""One run of the frozen FFN engine on the blind set: bieg.py ENGINE_FOLDER SET_FOLDER RESULT.json. A set is run once: it refuses to overwrite a result and to run a marked set."""
import hashlib, json, os, sys, time, traceback
from pathlib import Path
import numpy as np

ENGINE = dict([("ffn_controls.py", "8c0c54f5ad20f21697043738dce9f55fb69520a3a389ca03bc39b9530ee488a7"), ("ffn_aim_proto.py", "0b1bd33cb56518b59c349d90ededaaf7d7fef9058c136d3135cd2ae142411447")])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [plain(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x

def main(engine, folder, result):
    mark = folder / "uruchomiono.txt"
    for p in (result, mark):
        if p.exists(): raise SystemExit(f"{p} exists: this set is run once")
    for n, s in ENGINE.items():
        if sha(engine / n) != s: raise SystemExit(f"{n} is not the frozen engine")
    text = (folder / "pytania.json").read_bytes(); questions = json.loads(text)["questions"]; rows = []
    for q in questions:
        if sha(folder / f"{q['case']}.npz") != q["sha256"]: raise SystemExit(f"{q['case']}.npz differs from the question file")
    sys.path.insert(0, str(engine)); import ffn_controls as e
    out = result.open("x", encoding="utf-8", newline="\n"); mark.open("x", encoding="utf-8").write(f"{result}\n")
    def write():       # the whole file again after every case, so that a stopped run keeps its finished rows
        out.seek(0); out.write(json.dumps(dict(format="ffn slepa wynik 1", questions_sha256=hashlib.sha256(text).hexdigest(), engine=ENGINE, rows=rows), indent=1, default=str)); out.truncate(); out.flush(); os.fsync(out.fileno())
    write()
    for q in questions:
        t0 = time.time(); z = np.load(folder / f"{q['case']}.npz", allow_pickle=False); d, heads = z["embed"].shape[1], 4; n = sum(k.endswith(".w_q") for k in z.files)
        layer = lambda i: {k: z[f"L{i}.{k}"] for k in ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down")} | dict(gamma_attn=np.ones(d), gamma_mlp=np.ones(d))
        model = dict(config=dict(vocab_size=z["embed"].shape[0], d_model=d, d_ff=z["L0.w_gate"].shape[1], n_layers=n, n_heads=heads, rms_eps=1e-6), embed=z["embed"], final_gamma=np.ones(d), lm_head=z["lm_head"], layers=[layer(i) for i in range(n)])
        data = lambda k: dict(ids=[f"{q['case']}_{k}_{i:04d}" for i in range(len(z[k]))], tokens=z[k])
        try:
            lock, rep = e.run_blind_suite_case(model, data("a"), data("b"), lock_kwargs=dict(q["lock_kwargs"]), thresholds=e.PROTOCOL_THRESHOLDS_80, enforce_sop_protocol=True)
            row = dict(verdict=rep["verdict"], group_s=plain(lock["group_s"]), reasons=rep.get("failure_reasons"), reason=rep.get("reason"), found_controls=plain(rep.get("found_controls")), recovery=plain(rep.get("recovery")), random=plain(rep.get("matched_random_summary")), checks=plain(rep.get("checks")), plan_sha256=lock["plan_sha256"])
        except Exception as x: row = dict(verdict="ERROR", error=f"{type(x).__name__}: {x}", traceback=traceback.format_exc())
        rows.append(dict(case=q["case"], seconds=round(time.time() - t0, 1), **row)); write(); print(q["case"], row["verdict"], rows[-1]["seconds"], flush=True)
    out.close(); print("wynik", sha(result))

if __name__ == "__main__": main(*map(Path, sys.argv[1:4]))
