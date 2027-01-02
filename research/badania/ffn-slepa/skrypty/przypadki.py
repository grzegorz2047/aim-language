"""The hidden cases. Every case: a network, texts A and B drawn from it, a question, and the answer that follows from how it was built."""
import numpy as np
from siec import *

NA, NB = 96, 128
# kind: layer, family, mode, does the group follow one rule of this family, allowed verdicts
KINDS = dict(
    prog=(1, "threshold_rank1", "forced", True, ["PASS"]),                    # on when a feature is present, fixed write
    znak=(2, "threshold_rank1", "forced", True, ["PASS"]),                    # the same, but a second feature decides the sign
    slowo=(0, "token_lookup", "forced", True, ["PASS"]),                      # on for six words
    kontekst=(1, "threshold_rank1", "forced", True, ["PASS"]),                # on after a rare word occurred earlier in the text
    kontekst_tabela=(1, "token_lookup", "forced", False, ["REJECTED"]),       # the same, asked as a table of words
    zla_grupa=(1, "threshold_rank1", "forced", False, ["REJECTED"]),          # a rule exists, but the question names other neurons
    losowe_slowa=(0, "token_lookup", "forced", False, ["REJECTED"]),          # the same, asked as a table of words
    cztery=(1, "threshold_rank1", "forced", False, ["REJECTED"]),             # four different rules in one group
    polowa=(2, "threshold_rank1", "forced", False, ["REJECTED"]),             # two neurons follow the rule and two do not
    zmiana=(1, "token_lookup", "forced", False, ["REJECTED"]),                # in A the words go with the context, so the table fits; not in B
    skala=(1, "threshold_rank1", "forced", False, ["REJECTED_SCALE_ONLY"]),   # a large constant write, the rest follows no rule
    cisza=(1, "threshold_rank1", "forced", True, ["insufficient_signal"]),    # a rule with no effect on the answer
    szukaj_prog=(1, "threshold_rank1", "coactivation", True, ["PASS"]),
    szukaj_slowo=(0, "token_lookup", "token_triggered", True, ["PASS"]),
    szukaj_nic=(1, "threshold_rank1", "coactivation", False, ["REJECTED", "insufficient_signal", "insufficient_matched_controls"]),
)

def build(kind, seed):
    g = np.random.default_rng(seed); layer = KINDS[kind][0]; k = kind.replace("szukaj_", ""); p = g.permutation(V); late = k in ("kontekst", "kontekst_tabela", "zmiana")
    words = p[:3] if late else p[:6] if layer == 0 else None; after = p[3:11]
    net = base(g, [words, None, None]); w = net["layers"][layer]; s = np.sort(g.choice(H, 4, replace=False)); rest = np.setdiff1d(np.arange(H), s)
    for o in net["layers"]: o["w_down"] = .02 * g.standard_normal((D, H)); o["w_down"][:10] *= .05
    axis = CTX if late else F[0]; size = 2e-4 if k == "cisza" else .6
    if late: reader(net)
    if layer == 0: net["lm_head"][CONST, p[:6]] += .5
    if k == "cztery": net["embed"][:, CTX] = np.where(g.permutation(V) < V // 2, 1, -1); axis = [*F, CTX]
    isin = lambda q: np.isin(np.arange(V), q)[None]
    def only(t):       # texts A of "zmiana": eight words occur only after the rare word, and after it only they do
        return np.where(np.isin(t, words).any(1)[:, None], isin(after) | isin(words), ~isin(after))
    texts = lambda n, r, a=False: sample(net, np.random.default_rng([seed, r]), n, only if a and k == "zmiana" else None)
    extra = s[2:] if k in ("polowa", "skala") else s[:0]; ready = s[:2] if len(extra) else s
    if k == "skala": plant(g, w, ready, CONST, [DC] * 2, 3.)
    elif k != "nic": plant(g, w, ready, axis, list(OUT) if k == "cztery" else [OUT[0]] * 4, size, F[1] if k == "znak" else None)
    rows = np.arange(H) if k == "nic" else np.concatenate([rest, extra])
    for r in range(4):     # the texts depend on the network and the scales depend on the texts
        t = texts(64, r, True); h = flat(net, t, layer)[1]; rate, goal = (.4, .4) if k == "nic" else (.7, energy(h, w, ready)) if k == "skala" else (fires(h, ready), energy(h, w, ready))
        ordinary(g, net, layer, rows, t, rate, goal * (1.2 if k == "polowa" else 1), k == "skala"); h = flat(net, t, layer)[1]
        for j, o in zip(extra, OUT[1:]):   # the two neurons without a rule write where the answer is read
            w["w_down"][:, j] = 0; w["w_down"][o, j] = (.5 if k == "skala" else .6 * energy(h, w, ready)) / abs(h[:, j]).mean()
    if k in ("zla_grupa", "losowe_slowa"): s = np.sort(g.choice(rest, 4, replace=False))
    g1 = np.random.default_rng([seed, 100]); a = distinct(lambda n: sample(net, g1, n, only if k == "zmiana" else None), NA); b = distinct(lambda n: sample(net, g1, n), NB, a); f = net["embed"][:, [*F, CTX]] > 0
    def state(t):          # what the group is meant to react to, as one number per position
        if late: return np.maximum.accumulate(np.isin(t, words), 1) * 1
        return f[t] @ [1, 2, 4, 8] if k == "cztery" else f[t][..., 0] * (1 + f[t][..., 1]) if k == "znak" else f[t][..., 0] * 1
    turn(g, net); return dict(net=net, group=s, a=a, b=b, state=state, layer=layer)
