"""Compare FFN row spaces on held-out neurons in local, pinned language models."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.subspace import prepare
from tools.qwen4.atomic import write_report


DIGESTS = {
    "qwen25": "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed",
    "qwen35": "0bfe35afc9f05b7fac3fa04925e051ac7939a42a8a17ea11afc99701bea826cc",
    "smol": "1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71",
    "pythia": "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd",
}
SEED = 2506
RANK = 16
ROWS = 256


def sample(weights, seed):
    """Same neuron IDs for the inputs to and output from a dense FFN."""
    hidden, width = weights["up"].shape
    if (set(weights) not in ({"gate", "up", "down"}, {"up", "down"})
            or weights["down"].shape != (width, hidden) or hidden < ROWS
            or weights.get("gate", weights["up"]).shape != (hidden, width)):
        raise ValueError("Invalid FFN dimensions or roles")
    ids = np.random.default_rng(seed).permutation(hidden)[:ROWS]
    return {role: (w.T if role == "down" else w)[ids] for role, w in weights.items()}


def load_dense(name, path):
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != DIGESTS[name]:
        raise ValueError("Unexpected dense model SHA-256")
    if name in ("smol", "pythia"):
        from tools.qwen4.dense_hf import PythiaSafe, SmolONNX
        reader = (SmolONNX if name == "smol" else PythiaSafe)(path)
    else:
        from tools.qwen4.dense_weights import DenseGGUF
        reader = DenseGGUF(path)
    if reader.layers != list(range(len(reader.layers))) or len(reader.layers) < 4:
        raise ValueError("Expected consecutive FFNs in at least four layers")
    return [sample(reader.read(i), SEED + i) for i in reader.layers]


def dense_pairs(samples):
    for i in range(1, len(samples)):
        for mode, j in [("near", i - 1), ("far", (i + len(samples) // 2) % len(samples))]:
            yield i, mode, [j], i, samples[j], samples[i]


def pool(experts):
    """Interleave training rows, without increasing the size of the training set."""
    return {role: np.stack([e[role].reshape(ROWS // 2, 2, -1) for e in experts], axis=1)
            .reshape(-1, a.shape[1])[:ROWS]
            for role, a in experts[0].items()}


def moe_pairs(path):
    from tools.qwen4.probe_alignment import _inputs, source, decode
    trace, lib = _inputs(path)
    for i in range(40):
        rows, parts, ids = source(trace, i)
        experts = []
        for j in range(len(ids)):
            raw = {k: (v[j], v[j]) for k, v in rows.items()}
            experts.append(sample(decode(raw, parts, lib)[0], SEED + 8 * i + j))
        yield i, "single", ids[:1], ids[-1], experts[0], experts[-1]
        yield i, "pooled", ids[:-1], ids[-1], pool(experts[:-1]), experts[-1]


def energy(x, basis):
    return float(np.sum((x @ basis.T) ** 2) / np.sum(x ** 2))


def controls(base, target, seed):
    """Use only the training half of the source for every alternative predictor."""
    stats, arrays = prepare(base, target, rank=64, seed=seed)
    if stats["rank"] != 64:
        raise ValueError("Not enough independent training rows for the rank sweep")
    test = arrays["test"].astype("f8")
    train = base[::2].astype("f8")
    norms = np.linalg.norm(train, axis=0)
    top = norms.argsort(kind="stable")[::-1]
    sweep = {}
    for k in (1, 4, RANK, 64):
        result = {key: energy(test, arrays[key][:k].astype("f8"))
                  for key in ("base", "shuffled", "target")}
        result.update(top=float(np.sum(test[:, top[:k]] ** 2) / np.sum(test ** 2)),
                      random=k / test.shape[1])
        sweep[str(k)] = result
    weighted = np.random.default_rng(seed).normal(size=(test.shape[1], RANK)) * norms[:, None]
    q, _ = np.linalg.qr(weighted)
    typical = energy(test, q.T)

    def alternative(a, b):
        _, _, vh = np.linalg.svd(a, full_matrices=False)
        basis = vh[:RANK]
        perm = np.random.default_rng(seed).permutation(a.shape[1])
        return dict(base=energy(b, basis), shuffled=energy(b, basis[:, perm]))

    scale = np.where(norms > 0, norms, 1)
    mu = train.mean(axis=0)
    extras = dict(sweep=sweep, weighted_random=typical,
                  normalized=alternative(train / scale, test / scale),
                  centered=alternative(train - mu, test - mu))
    return extras


def compare(pair, gpu=None):
    from tools.qwen4.subspace_storage import storage
    i, mode, base_ids, target_id, base, target = pair
    if base.keys() != target.keys():
        raise ValueError("FFN roles differ")
    record = dict(layer=i, mode=mode, base_ids=base_ids, target_id=target_id, roles={})
    for role in sorted(base):
        a, b = base[role], target[role]
        stats, arrays = prepare(a, b, rank=RANK, seed=SEED + i)
        extra = controls(a, b, SEED + i)
        test, basis = arrays["test"], arrays["base"]
        saved = storage(test, basis)
        if not saved["exact"]:
            raise ValueError("Storage round trip failed")
        stats.update(extra, storage=saved, target_sha256=sha256(test).hexdigest(),
                     basis_sha256=sha256(basis).hexdigest())
        if gpu is not None:
            stats["gpu"] = gpu(test, basis)
        record["roles"][role] = stats
    return record


def summarize(records):
    summary = {}
    for mode in sorted({r["mode"] for r in records}):
        rows = [r for r in records if r["mode"] == mode]
        def costs(r):
            return [sum(role["storage"][key] for role in r["roles"].values())
                    for key in ("reference_bytes", "candidate_bytes", "basis_bytes")]
        sizes = [costs(r) for r in rows]
        ref, candidate, basis = map(sum, zip(*sizes))
        wins = sum(100 * c <= 99 * r for r, c, _ in sizes)
        gpu = [role["gpu"] for r in rows for role in r["roles"].values() if "gpu" in role]
        summary[mode] = dict(layers=len(rows), reference_bytes=ref, candidate_bytes=candidate,
                             basis_bytes=basis, layers_saving_one_percent=wins,
                             majority_saves_one_percent=2 * wins > len(rows),
                             gpu_checked=len(gpu), gpu_verified=sum(x["exact_verified"] for x in gpu))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=[*DIGESTS, "qwen4"])
    p.add_argument("path", type=Path, help="Local model file or pinned Qwen4 route directory")
    p.add_argument("--gpu", action="store_true", help="Also test first, middle and last target on DirectML")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        if args.output.exists() or not args.output.parent.is_dir():
            raise ValueError("Choose a new report in an existing directory")
        if args.model == "qwen4":
            pairs, selected = moe_pairs(args.path), (0, 20, 39)
        else:
            samples = load_dense(args.model, args.path)
            pairs, selected = dense_pairs(samples), (1, len(samples) // 2, len(samples) - 1)
        gpu = None
        if args.gpu:
            from tools.qwen4.probe_subspace_gpu import gpu_control
            def gpu(test, basis):
                return gpu_control(test, basis, args.device, args.output.parent)
        results = []
        for pair in pairs:
            layer, mode = pair[:2]
            run_gpu = layer in selected and mode in ("near", "pooled")
            results.append(compare(pair, gpu if run_gpu else None))
            print(args.model, layer, mode, flush=True)
        summary = summarize(results)
        write_report(args.output, dict(model=args.model, file_sha256=DIGESTS.get(args.model),
                     numpy=np.__version__, seed=SEED, sampled_rows=ROWS, rank=RANK,
                     scope="Held-out FP32 FFN weights, no biases. GPU uses synthetic vectors. "
                           "Storage and GPU reconstruction are separate controls.",
                     optimization_accepted=False, summary=summary, records=results))
        return int(any(x["gpu_checked"] != x["gpu_verified"] for x in summary.values()))
    except Exception as exc:
        print(type(exc).__name__, exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
