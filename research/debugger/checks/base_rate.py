"""Czy wkład ze śladu przewiduje skutek wyłączenia? Porównanie na wszystkich głowicach, nie tylko na szczycie listy.

Uruchomienie: python research/debugger/checks/base_rate.py KATALOG_MODELU
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netdbg.model import Model
from netdbg.runner import Runner, softmax
from netdbg.trail import Trail

SENTENCES = ["The capital of France is", "Lena has a blue bike. Marek has a red bike. The bike that Lena has is"]


def main():
    model = Model.load(sys.argv[1])
    runner, out = Runner(model), []
    for text in SENTENCES:
        ids = model.encode(text)
        base = runner.run(ids)
        last, token = len(ids) - 1, int(base.logits[-1].argmax())
        p0 = softmax(base.logits[-1])[token]
        share = {p["piece"]: p["value"] for p in Trail(runner, base, token).root["parts"] if ".H" in p["piece"]}
        rows = []
        for name, value in share.items():
            p = softmax(runner.run(ids, [f"{name}[{last}]=off"], base=base).logits[-1])
            rows.append((name, value, float(p[token]), int(p.argmax()) != token))
        rows.sort(key=lambda r: -abs(r[1]))
        agrees = [abs(p - p0) >= 0.1 * p0 and (p < p0) == (v > 0) for _, v, p, _ in rows]
        out.append({"text": text, "chance": round(float(p0), 4), "heads": len(rows),
                    "changed_by_10_percent": int(sum(abs(r[2] - p0) >= 0.1 * p0 for r in rows)),
                    "confirmed_all": int(sum(agrees)), "confirmed_top_10": int(sum(agrees[:10])),
                    "correlation": round(float(np.corrcoef([r[1] for r in rows], [p0 - r[2] for r in rows])[0, 1]), 3),
                    "answer_changed": [{"piece": n, "share": round(v, 2), "chance_after": round(p, 4)} for n, v, p, c in rows if c]})
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
