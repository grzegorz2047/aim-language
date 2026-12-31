"""Two-step CPU correctness check of the pinned Qwen4 GGUF. Timings are diagnostic."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.experts import expert_path
from aim_lang.weights.gguf import read_index
from tools.qwen4.moe import ExpertStream


MODEL = "Qwen4-35B-A3B-UD-Q4_K_XL-{:05d}-of-00002.gguf"
# Unsloth e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda, both parts, GGUF v3 LE.
PARTS = [
    (25096552544, 11006560, "39ff4b0a98c22ed5dfc44f0ab3b427dafbc43bc41f47b25b5711e72f5efd71bc",
     "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce"),
    (11520258240, 192, "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad",
     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
]
# Only for the local sparse trace. Never substitute reference logits for model output.
SAMPLE = [
    "2118412f0a9c679dc8ea0a5ee8cf307fc2e443a0bbb61305b151b13be4bc68a1",
    "4156b97c3f0f565819f838f1939e5af22e2644991d2d64e44ebb7076c1f93cae",
]


def verify_files(paths, sample):
    for path, (size, n, header, digest) in zip(paths, PARTS, strict=True):
        with path.open("rb") as f:
            data = f.read(n)
            if path.stat().st_size != size or sha256(data).hexdigest() != header:
                raise ValueError(f"Nieznana część GGUF {path}")
            if not sample:
                full = sha256(data)
                for chunk in iter(lambda: f.read(4 << 20), b""):
                    full.update(chunk)
                if full.hexdigest() != digest:
                    raise ValueError(f"Niepoprawny SHA-256 {path}")
    with paths[0].open("rb") as f:
        return {t.name: t for t in read_index(f)}


def execute(paths, tensors, hook=None, *, trace=True, sample=False):
    from engine import CPU

    start = perf_counter()
    result, steps, selected = [], [], []
    with CPU(paths[0], n_ctx=128, threads=4, hook=hook, enable=trace) as cpu:
        ids = cpu.tokens("Hello").tolist()
        if ids != [9419] or cpu.v != 248320:
            raise ValueError("Inny tokenizer Qwen4.")
        for i in range(2):
            step_start = perf_counter()
            scores, events = cpu.infer(ids, reset=i == 0)
            infer_seconds = perf_counter() - step_start
            digest = sha256(scores).hexdigest()
            if not np.isfinite(scores).all() or (sample and digest != SAMPLE[i]):
                raise ValueError(f"Wynik spoza zweryfikowanej próby w kroku {i + 1}.")
            token = int(scores.argmax())
            steps.append(dict(token=token, text=cpu.piece(token), sha256=digest,
                              infer_seconds=infer_seconds))
            result.append(scores)
            ids = [token]
            if trace:
                gates = {e["source"]: e["indices"] for e in events if e["op"] == "MUL_MAT_ID"}
                rows = [e["indices"] for e in events if e["source"] == "per_layer_token_embd.weight"]
                expected = {f"blk.{b}.ffn_{role}_exps.weight" for b in range(40)
                            for role in ("gate", "up", "down")}
                if (gates.keys() != expected or any(len(set(g)) != 8 for g in gates.values())
                        or len(rows) != 1 or len(rows[0]) != 16):
                    raise ValueError("Niepełna ścieżka ekspertów lub PLE.")
                selected.append((gates, rows))
    return result, selected, dict(steps=steps, seconds=perf_counter() - start)


def check(ref, scores):
    for i, (a, b) in enumerate(zip(ref, scores, strict=True)):
        if a.tobytes() != b.tobytes():
            raise ValueError(f"Różnica w bitach logitów w kroku {i + 1}.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="Katalog obu części GGUF")
    p.add_argument("--cache", type=Path, help="Katalog projekcji dla zstd albo aim24")
    p.add_argument("--mode", choices=("zstd", "aim24", "direct"), default="zstd")
    p.add_argument("--memory-mib", type=int, default=0,
                   help="Limit zachowanych projekcji w MiB. Zero wyłącza bufor.")
    p.add_argument("--memory-policy", choices=("lru", "layers"), default="lru")
    p.add_argument("--sample", action="store_true",
                   help="Tylko lokalna próba Hello na wybranych zakresach. Sprawdza nagłówki i znane wyniki.")
    args = p.parse_args()
    direct = args.mode == "direct"
    if args.memory_mib < 0:
        p.error("--memory-mib musi być nieujemne.")
    if direct and args.cache is not None:
        p.error("Pomiń --cache dla direct.")
    if not direct and args.cache is None:
        p.error("Podaj --cache dla zstd lub aim24.")
    paths = [args.directory / MODEL.format(i) for i in (1, 2)]
    tensors = verify_files(paths, args.sample)
    recording = None
    if direct and args.sample:
        from tools.qwen4.bench_experts import recorded_trace
        recording = recorded_trace(args.directory)
    phases = ("replay",) if direct else ("prepare", "replay")
    ref, _, native = execute(paths, tensors, trace=False, sample=args.sample)
    checked, routes, traced = execute(paths, tensors, sample=args.sample)
    check(ref, checked)
    report = dict(sample=args.sample, native=native, traced=traced, mode=args.mode,
                  optimization_accepted=False,
                  timing=dict(purpose="diagnostic_only", same_process=True,
                              order=["native", "traced", *phases],
                              seconds="includes_context_setup_inference_checks_and_close",
                              infer_seconds="per_step_cpu_infer_including_hooks"))
    digests = recording.digests if recording else None
    for phase in phases:
        # Tylko --sample --mode direct ma przypiętą kolejność obu kroków.
        planned = (item for step in recording.routes for item in step) if recording else None

        def read_at(path, offset, count):
            with path.open("rb") as f:
                f.seek(offset)
                return f.read(count)

        def read_range(offset, count):
            return read_at(paths[0], offset, count)

        def hook(event):
            name, ids = event["source"], event["indices"]
            if event["op"] == "MUL_MAT_ID":
                t = tensors[name]
                if event["type_id"] != t.typ or event["size"] != t.size or len(ids) != 8:
                    raise ValueError("Niezgodny układ tensora ekspertów.")
                if planned is not None and next(planned, None) != (name, ids, event["stride"]):
                    raise ValueError(f"Niezgodność z zapisaną trasą ekspertów przy {name}.")
                return stream.load(name, ids, event["stride"])
            if name == "per_layer_token_embd.weight":
                if event["stride"] != 72 or any(not 0 <= j < 160003584 for j in ids):
                    raise ValueError("Nieznany układ tabeli PLE.")
                return {j: read_at(paths[1], 192 + j * 72, 72) for j in set(ids)}
            return None

        reader = read_range if direct or phase == "prepare" else None
        with ExpertStream(tensors, args.cache, digests=digests, mode=args.mode,
                          read_range=recording.read_range if recording else reader,
                          memory_bytes=args.memory_mib << 20, memory_policy=args.memory_policy) as stream:
            scores, choices, report[phase] = execute(paths, tensors, hook, sample=args.sample)
            if planned is not None:
                if next(planned, None) is not None:
                    raise ValueError("Niepełna zapisana trasa ekspertów.")
                report[phase]["recorded_route_verified"] = True
            if routes != choices or stream.stats()["calls"] != 240 or stream.pending:
                raise ValueError("Inny wybór ekspertów lub wierszy PLE.")
            check(ref, scores)
            digests = stream.digests
            report[phase]["stream"] = stream.stats()
    files = set() if direct else {
        expert_path(args.cache, tensors[k].typ, h, mode=args.mode)
        for (k, _), h in digests.items()
    }
    report.update(logits_checked=sum(a.size for a in ref), distinct_projections=len(digests),
                  original_bytes=sum(tensors[k].size // tensors[k].shape[-1] for k, _ in digests),
                  cache_bytes=sum(path.stat().st_size for path in files), exact=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
