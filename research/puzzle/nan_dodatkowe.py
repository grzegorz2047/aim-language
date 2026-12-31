"""Sprawdzenie poza kryteriami, na ciągach roboczych: czy powtarzanie w Nanbeige jest rozłożone na wiele głowic?

python nan_dodatkowe.py MODEL WIKI KATALOG
KATALOG to ten sam, w którym powstał wybór klocków. Wyniki są w KATALOG/zastepstwo.json."""
import sys
from pathlib import Path

import numpy as np

import dane
import nan_test as N


def main(folder, wiki, out):
    out = Path(out)
    m, tok = N.Nanbeige(folder), dane.tokenizer(folder)
    ids = N.texts(tok, wiki, "ciagi", False)
    M = N.averages(m, ids, out / "srednie-ciagi.npy")
    z = np.load(out / "wzorce.npz")
    order = lambda k: [divmod(int(i), m.H) for i in np.argsort(-z[k].ravel(), kind="stable")]
    after = order("po wystąpieniu")
    B = after[:20]
    A = [p for p in order("poprzednie")[:40] if p not in B][:20]
    t = N.Bench(m, ids[:N.STEP], "ciagi", M, 0, out / "zastepstwo.json")

    def like(s, taken, rng):        # tyle samo losowych głowic z tych samych użyć warstw
        got = []
        for l in sorted({l for l, _ in s}):
            free = [h for h in range(m.H) if (l, h) not in taken]
            got += [(l, int(h)) for h in rng.choice(free, min(sum(x == l for x, _ in s), len(free)), replace=False)]
        return got

    first, second = (lambda s: [p for p in s if p[0] < N.REAL]), (lambda s: [p for p in s if p[0] >= N.REAL])
    sets = {"B wszystkie 20": B, "B pierwsze przejście": first(B), "B drugie przejście": second(B),
            "A wszystkie 20": A, "A pierwsze przejście": first(A), "A drugie przejście": second(A),
            "B 10 najsilniejszych": B[:10]}
    rng = np.random.default_rng(8)
    sets.update({f"losowe jak B {i}": like(B, A + B, rng) for i in (1, 2, 3)})
    rng = np.random.default_rng(9)
    for n in (40, 80, 160):
        sets[f"B {n} najsilniejszych"] = after[:n]
        sets[f"losowe jak B {n}"] = like(after[:n], after[:n], rng)
    for name, s in sets.items():
        v = t.harm(name, N.Plan(mean={p: M[p] for p in sorted(s)}))
        print(f"{name}: klocków {len(s)}, szkoda {v:.3f}, część zysku {v / t.gain:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
