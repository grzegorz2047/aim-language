import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import importlib.util

import numpy as np

TU = Path(__file__).resolve().parent
KOD = TU.parent
sys.path.insert(0, str(KOD))


def stary():
    """Zamrożony model z poprzedniej próby, jako niezależny wzorzec."""
    s = importlib.util.spec_from_file_location("stary_model", KOD.parent / "claude-uszkodzenia/model.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def maly(katalog, ziarno=1, L=3, H=4, KV=2, DH=48, M=192, V=60):
    """Mały sztuczny model na dysku w tym samym układzie plików co prawdziwy."""
    import model
    g, D = np.random.default_rng(ziarno), H * DH
    w = lambda a, b: (g.standard_t(5, (a, b)) / np.sqrt(b)).astype(np.float32)
    zapisz = lambda n, a: np.save(Path(katalog) / f"{n}.npy", a)
    zapisz("model.embed_tokens", w(V, D) * 3)
    zapisz(f"{L}.final_norm_layernorm", g.uniform(.5, 1.5, D).astype(np.float32))
    np.save(Path(katalog) / "30.final_norm_layernorm.npy", np.load(Path(katalog) / f"{L}.final_norm_layernorm.npy"))
    for l in range(L):
        for n in ("input", "post_attention"):
            zapisz(f"{l}.{n}_layernorm", g.uniform(.5, 1.5, D).astype(np.float32))
        for n, a, b in (("attn.q_proj", D, D), ("attn.k_proj", KV * DH, D), ("attn.v_proj", KV * DH, D),
                        ("attn.o_proj", D, D), ("mlp.gate_proj", M, D), ("mlp.up_proj", M, D), ("mlp.down_proj", D, M)):
            zapisz(f"{l}.{n}", w(a, b))
    return model.Model(katalog, model.Wymiary(L, H, KV, DH))
