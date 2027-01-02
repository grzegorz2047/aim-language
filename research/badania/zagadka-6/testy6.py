"""Synthetic-network and unit test suite for Zagadka 6 (Plan 2 + DODATEK_PLAN2 + #7 L16.H0).
Tests:
  (1) tylko_przez_uwage             -> Plan 2 Zdanie 1 Row 1 (+ Zdanie 2 'bardziej przy znacznikach' & 'różne drogi', and 'podobnie')
  (2) tylko_poza_uwaga              -> Plan 2 Zdanie 1 Row 4 (+ Zdanie 2 'bardziej przy innych zmianach')
  (3) obie_potrzebne_AND            -> Plan 2 Zdanie 1 Row 2 (asymmetric necessity without sufficiency)
  (4) dwie_wystarczajace_OR         -> Plan 2 Zdanie 1 Row 3 (asymmetric sufficiency without necessity)
  (5) uwaga_tylko_gdy_druga_otwarta -> Plan 2 Zdanie 1 Row 2 (live V-updates-freely gating through L3.H0)
  (6) stroma_krzywa_30pct           -> Plan 2 Zdanie 1 Row 2 (~30% additive attention contribution -> >50% removed on steep cliff)
  (7) przez_uwage_L16_H0            -> Primary L3..L9 says outside L3..L9 (Row 4); secondary #7 flags L6.H0 > 50%;
                                       Plan 2 Osobne pytanie L16.H0 says 'potwierdzone'
  (8) Negative & invariant tests    -> non-positive denominator refusal (no NaN/crash, 'nierozstrzygnięte'),
                                       anti-swap detection (cross-text & cross-condition swaps caught),
                                       batched vs single-sequence & FP64 Oracle cross-check,
                                       shared paired PCG64 bootstrap exactness, seed 31013 guard,
                                       Plan 2 exact verdict borders & exact 4 sentences.
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE,
    _HERE / "ref" / "research" / "debugger",
    _HERE / "ref" / "research" / "badania" / "zagadka-5" / "skrypty",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import testy2
import zagadka as z
import zagadka6 as s
from netdbg import synthetic
from netdbg.model import Model

LAYERS = 8
NEURONS = 48
CFG = dict(
    heads=4,
    block=32,
    layer=1,
    pair=(2, 3),
    neurons=(0, 1),
    readers=(2, 4),
    partial_slices={"L2": (2, 2), "L3..L4": (3, 4)},
    later=(5, 5),
    all_after=(2, 7),
    watch=dict(previous=("L6.H0",), after=("L7.H0",)),
    secondary_head="L6.H0",
    random_head_groups=4,
    random_head_pool=(2, 7),
    random_head_size=12,
    random_head_exclude=("L6.H0", "L5.H2"),
)


def texts(seed, n):
    assert seed != s.REAL_SMOL_SEED
    return testy2.texts(seed, n)[0]


def _weights(rng, size, c):
    w = {
        "model.norm.weight": np.ones(c.width),
        "model.embed_tokens.weight": rng.standard_normal((c.vocab, c.width)) / 4,
    }
    for l in range(c.layers):
        for name, shape in {
            "self_attn.q_proj": (c.heads * c.head, c.width),
            "self_attn.k_proj": (c.groups * c.head, c.width),
            "self_attn.v_proj": (c.groups * c.head, c.width),
            "self_attn.o_proj": (c.width, c.heads * c.head),
            "mlp.gate_proj": (c.neurons, c.width),
            "mlp.up_proj": (c.neurons, c.width),
            "mlp.down_proj": (c.width, c.neurons),
        }.items():
            w[f"model.layers.{l}.{name}.weight"] = rng.standard_normal(shape) * size
        for name in ("input_layernorm", "post_attention_layernorm"):
            w[f"model.layers.{l}.{name}.weight"] = np.ones(c.width)
    return w


def _model(w, name, c):
    return Model(c, {k: np.ascontiguousarray(v, np.float32) for k, v in w.items()}, testy2.Tok(), name)


def net(seed, kind="tylko_przez_uwage", ctrl="outside"):
    """8-layer Llama-style GQA synthetic network (4 heads, 2 KV groups, head=64, width=128, neurons=48).
    Layer 0: L0.H2, H3 mark pos 0 (token 0).
    Layer 1 (cfg['layer']): L1.H2, H3 copy note to words 1:; L1.MLP neurons (0,1) write mark (`sign`) at chosen words.
    Layer 2..4 (cfg['readers']): L2.MLP neuron 0 isolates `alt_sig` at marked words (0 at pos 0); L3.H0/L3.H2 act here.
    Layer 5 (cfg['later']): L5.H0 and L5.MLP operate outside readers.
    Layer 6: L6.H0 (L16.H0 analog) is the previous-word head (`t - 1` -> `before`).
    Layer 7: L7.H0 copies the next word by matching `word` to `before`.
    """
    assert seed != s.REAL_SMOL_SEED
    c = replace(synthetic.CFG, layers=LAYERS, neurons=NEURONS)
    rng = np.random.Generator(np.random.PCG64([seed, 6001]))
    w = _weights(rng, 0.002, c)
    n = c.vocab  # 40

    # Orthonormal basis in R^128: 40 word + 40 before + 12 named signals + 36 spare (16 used for ctrl).
    b = np.linalg.qr(rng.standard_normal((c.width, c.width)))[0]
    word, before = b[:n], b[n : 2 * n]
    (
        always,
        isstart,
        mark,
        done,
        sign,
        alt_sig,
        read_sig,
        total_sig,
        pull,
        l6_pull,
        ctrl_mark,
        _unused,
    ) = b[2 * n : 2 * n + 12]
    ctrl_basis = b[2 * n + 12 : 2 * n + 28]  # 16 orthogonal directions unused by emb/mark/pair

    emb = 2.0 * word + always
    emb[0] += isstart
    w["model.embed_tokens.weight"] = emb

    R = lambda l, k, i: w[f"model.layers.{l}.self_attn.{k}.weight"][i * 64 : (i + 1) * 64]
    O = lambda l, i: w[f"model.layers.{l}.self_attn.o_proj.weight"][:, i * 64 : (i + 1) * 64]

    def neuron(l, i, gate, up, down):
        w[f"model.layers.{l}.mlp.gate_proj.weight"][i] = gate
        w[f"model.layers.{l}.mlp.up_proj.weight"][i] = up
        w[f"model.layers.{l}.mlp.down_proj.weight"][:, i] = down

    half = 32
    fast, slow = np.arange(12), np.arange(12, half)
    fast_prev = np.array([0, 1, 2])
    turn_prev = c.theta ** (-fast_prev / half)
    pair_dims = np.concatenate([slow, slow + half])[:n]
    p, p2 = pair_dims[0], pair_dims[1]

    # Layer 0: mark pos 0 via L0.H2, L0.H3 (KV group 1).
    for h in (2, 3):
        R(0, "q_proj", h)[fast] = 6.0 * always
        O(0, h)[:, 0] = 0.4 * mark
    R(0, "k_proj", 1)[fast] = 6.0 * always
    R(0, "v_proj", 1)[0] = isstart

    # Layer 1: note via L1.H2, L1.H3 (KV group 1); pair mark via L1.MLP neurons 0, 1.
    for h in (2, 3):
        R(1, "q_proj", h)[p] = 4.0 * always
        O(1, h)[:, 0] = 0.035 * done
    R(1, "k_proj", 1)[p] = 6.0 * mark
    R(1, "v_proj", 1)[0] = 2.0 * mark

    chosen = word[rng.permutation(np.arange(5, n))[:12]].sum(0)
    level = lambda x: 20.0 * (done - x * always)
    for i in (0, 1):
        neuron(1, i, level(1.6) + 40.0 * isstart + 10.0 * chosen, always, 0.001 * sign)

    # Layer 2 MLP neuron 0: clean `alt_sig` at marked words only (threshold 0.25 blocks controls with |cos|<0.2).
    neuron(2, 0, 25.0 * (sign - 2.0 * isstart - 0.25 * always), always, 0.002 * alt_sig)

    # Layer 6: L6.H0 (L16.H0 analog) previous-word head (KV group 0).
    # Uses fast_prev=[0,1,2] at 1.8*always -> unclamped margin ~+30, robust against >20% norm variation.
    R(6, "q_proj", 0)[fast_prev] = 1.8 * always
    R(6, "k_proj", 0)[fast_prev] = 1.8 * np.cos(turn_prev)[:, None] * always
    R(6, "k_proj", 0)[fast_prev + half] = 1.8 * np.sin(turn_prev)[:, None] * always
    R(6, "v_proj", 0)[:n] = word
    O(6, 0)[:, :n] = 0.4 * before.T

    # Layer 7: L7.H0 induction/copying head (KV group 0) + generic `pull` distraction slot on `p`.
    R(7, "q_proj", 0)[pair_dims[2:]] = 2.5 * word[2:]
    R(7, "k_proj", 0)[pair_dims[2:]] = 2.5 * before[2:]
    R(7, "v_proj", 0)[1:n] = word[1:]
    O(7, 0)[:, 1:n] = 1.5 * word[1:].T
    R(7, "q_proj", 0)[p] = 20.0 * pull
    R(7, "k_proj", 0)[p] = 8.0 * isstart

    # Control-direction harm: either outside all attention (L7.MLP -> word[1]) or inside readers (L2.MLP -> L3.H2).
    if ctrl == "outside":
        for j, u in enumerate(ctrl_basis):
            neuron(7, 4 + 2 * j, 120.0 * (u - 0.025 * always - 2.0 * isstart), always, 0.04 * word[1])
            neuron(7, 5 + 2 * j, 120.0 * (-u - 0.025 * always - 2.0 * isstart), always, 0.04 * word[1])
    elif ctrl == "att":
        for j, u in enumerate(ctrl_basis):
            neuron(2, 4 + 2 * j, 120.0 * (u - 0.025 * always - 2.0 * isstart), always, 0.0002 * ctrl_mark)
            neuron(2, 5 + 2 * j, 120.0 * (-u - 0.025 * always - 2.0 * isstart), always, 0.0002 * ctrl_mark)
        # L3.H2 (KV group 1, independent from L3.H0 on KV group 0) shifts to ctrl_mark and outputs pull.
        R(3, "q_proj", 2)[p] = 4.0 * always
        R(3, "k_proj", 1)[p] = 2.0 * isstart + 120.0 * ctrl_mark
        R(3, "v_proj", 1)[0] = always - isstart
        O(3, 2)[:, 0] = 0.12 * pull
    elif ctrl != "none":
        raise ValueError(f"unknown ctrl {ctrl!r}")

    # Mechanism-specific wiring on L3.H0 (KV group 0, inside readers) and L5..L7.
    # Key uses 8.0 * isstart + 40.0 * alt_sig so accidental |v @ alt_sig| <= 0.12 never beats pos 0.
    if kind == "tylko_przez_uwage":
        R(3, "q_proj", 0)[p] = 4.0 * always
        R(3, "k_proj", 0)[p] = 8.0 * isstart + 40.0 * alt_sig
        R(3, "v_proj", 0)[0] = always - isstart
        O(3, 0)[:, 0] = 0.12 * pull

    elif kind == "tylko_poza_uwaga":
        # Harmless attention shift in L3.H0 (o_proj zeroed) + direct non-attention harm in L7.MLP -> word[1] logits.
        R(3, "q_proj", 0)[p] = 4.0 * always
        R(3, "k_proj", 0)[p] = 8.0 * isstart + 40.0 * alt_sig
        O(3, 0)[:] = 0.0
        neuron(7, 1, 40.0 * (alt_sig - 0.10 * always - 2.0 * isstart), always, 1.2 * word[1])

    elif kind == "obie_potrzebne_AND":
        # L3.H0 attention writes `read_sig`; L7.H0 distracts ONLY when BOTH `read_sig` AND residual `alt_sig` are present.
        R(3, "q_proj", 0)[p] = 4.0 * always
        R(3, "k_proj", 0)[p] = 8.0 * isstart + 40.0 * alt_sig
        R(3, "v_proj", 0)[0] = always - isstart
        O(3, 0)[:, 0] = 0.12 * read_sig
        R(7, "q_proj", 0)[p2] = 25.0 * read_sig
        R(7, "k_proj", 0)[p2] = 30.0 * alt_sig

    elif kind == "dwie_wystarczajace_OR":
        # Path A: L3.H0 attention -> pull -> L7.H0 distracted to pos 0 (saturates softmax).
        # Path B: residual alt_sig -> L7.H0 distracted to marked words on p2 (independently saturates softmax).
        R(3, "q_proj", 0)[p] = 4.0 * always
        R(3, "k_proj", 0)[p] = 8.0 * isstart + 40.0 * alt_sig
        R(3, "v_proj", 0)[0] = always - isstart
        O(3, 0)[:, 0] = 0.12 * pull
        R(7, "q_proj", 0)[p2] = 6.0 * always
        R(7, "k_proj", 0)[p2] = 35.0 * alt_sig

    elif kind == "uwaga_tylko_gdy_druga_otwarta":
        # L3.H0 shifts attention to marked words AND reads V = alt_sig (second/value path open only when marks exist).
        # Holding `a` to ZERO removes harm; pasting `a` onto ZERO (live V has alt_sig=0) causes 0 harm.
        R(3, "q_proj", 0)[p] = 4.0 * always
        R(3, "k_proj", 0)[p] = 8.0 * isstart + 40.0 * alt_sig
        R(3, "v_proj", 0)[0] = 4.0 * alt_sig
        O(3, 0)[:, 0] = 0.12 * pull

    elif kind == "stroma_krzywa_30pct":
        # Path 1 (~30% additive): L3.H0 writes 0.045 * total_sig (~0.20).
        # Path 2 (~70% additive, outside readers): L5.H0 writes 0.105 * total_sig (~0.47).
        # Steep cliff in L5.MLP neuron 1 at 0.55 * always (~82% of combined ~0.67).
        R(3, "q_proj", 0)[p] = 4.0 * always
        R(3, "k_proj", 0)[p] = 8.0 * isstart + 40.0 * alt_sig
        R(3, "v_proj", 0)[0] = always - isstart
        O(3, 0)[:, 0] = 0.045 * total_sig

        R(5, "q_proj", 0)[p] = 4.0 * always
        R(5, "k_proj", 0)[p] = 8.0 * isstart + 40.0 * alt_sig
        R(5, "v_proj", 0)[0] = always - isstart
        O(5, 0)[:, 0] = 0.105 * total_sig

        neuron(5, 1, 60.0 * (total_sig - 0.55 * always - 2.0 * isstart), always, 0.004 * pull)

    elif kind == "przez_uwage_L16_H0":
        # Harmless shift in L3.H0; damage routes via L5.H0 -> l6_pull -> L6.H0 (L16.H0 analog) distracted to pos 0.
        R(3, "q_proj", 0)[p] = 4.0 * always
        R(3, "k_proj", 0)[p] = 8.0 * isstart + 40.0 * alt_sig
        O(3, 0)[:] = 0.0

        R(5, "q_proj", 0)[p] = 4.0 * always
        R(5, "k_proj", 0)[p] = 8.0 * isstart + 40.0 * alt_sig
        R(5, "v_proj", 0)[0] = always - isstart
        O(5, 0)[:, 0] = 0.12 * l6_pull

        R(6, "q_proj", 0)[p] = 20.0 * l6_pull
        R(6, "k_proj", 0)[p] = 8.0 * isstart

    else:
        raise ValueError(f"unknown kind {kind!r}")

    return _model(w, f"sixth {kind} ({ctrl})", c)


def study(m, text_seed, control_seed=61100, cfg=CFG, n=32):
    assert text_seed != s.REAL_SMOL_SEED and control_seed != s.REAL_SMOL_SEED
    out, chk, meta = s.measure(
        m,
        texts(text_seed, n),
        cfg,
        control_seed=control_seed,
        tell=lambda *_: None,
    )
    return out, chk, meta, s.judge(out, cfg, meta=meta)


class SyntheticMechanisms(unittest.TestCase):
    """All 6 Plan 2 synthetic mechanisms + #7 (L16.H0) on real 8-layer Llama-style GQA networks."""

    def _run_and_validate(self, kind, ctrl="outside", seed=0):
        out, chk, meta, r = study(net(seed, kind, ctrl=ctrl), text_seed=62000 + seed, control_seed=61200 + seed)
        self.assertEqual(s.broken(chk), [], (kind, ctrl, chk))
        # Verify strict JSON serializability (allow_nan=False).
        json.dumps(r, ensure_ascii=False, allow_nan=False)
        # Verify exact 0.0 replay checks.
        for k in (
            "zero with own attention differs",
            "pair with own attention differs",
            "control with own attention differs",
            "att_only changed state after layer",
            "unheld layer attention was not recomputed",
            "attention looks forward",
            "values that are not finite",
        ):
            self.assertEqual(chk[k], 0.0, (kind, k, chk[k]))
        return out, chk, meta, r

    def test_1_tylko_przez_uwage(self):
        _, _, _, r = self._run_and_validate("tylko_przez_uwage", ctrl="outside", seed=0)
        want = s.SENTENCE1_TABLE[(s.CAT_HALF, s.CAT_HALF)]
        self.assertTrue(r["preconditions"][s.PAIR]["ok"])
        self.assertTrue(r["preconditions"][s.MORE]["ok"])
        self.assertTrue(r["preconditions"][s.CLEAN]["ok"])
        self.assertEqual(r["sentence1"][s.PAIR]["sentence"], want)
        self.assertEqual(r["sentence1"][s.MORE]["sentence"], want)
        self.assertEqual(r["sentence1"][s.CLEAN]["sentence"], want)
        self.assertFalse(r["sentence1"]["pair_vs_1_5_differ"])
        # Controls harm outside L2..L4 -> Zdanie 2: bardziej przy znacznikach + różne drogi!
        self.assertEqual(r["sentence2"]["verdict"], "bardziej przy znacznikach")
        self.assertTrue(r["sentence2"]["different_paths"])
        self.assertEqual(r["sentence2"]["controls_removed_half_count"], 0)
        # Secondary #7 (L6.H0) must NOT fire when damage is in L3.H0.
        self.assertFalse(r["secondary_l16h0_attention"]["over_half"])

        # Same mechanism when controls ALSO act through L3.H2 attention -> Zdanie 2: podobnie.
        _, _, _, r_same = self._run_and_validate("tylko_przez_uwage", ctrl="att", seed=1)
        self.assertEqual(r_same["sentence1"][s.PAIR]["sentence"], want)
        self.assertEqual(r_same["sentence2"]["verdict"], "podobnie")
        self.assertFalse(r_same["sentence2"]["different_paths"])

    def test_2_tylko_poza_uwaga(self):
        _, _, _, r = self._run_and_validate("tylko_poza_uwaga", ctrl="outside", seed=0)
        want = s.SENTENCE1_TABLE[(s.CAT_LOW, s.CAT_LOW)]
        self.assertTrue(r["preconditions"][s.PAIR]["ok"])
        self.assertEqual(r["sentence1"][s.PAIR]["sentence"], want)
        self.assertEqual(r["sentence1"][s.MORE]["sentence"], want)
        self.assertEqual(r["sentence2"]["verdict"], "podobnie")
        self.assertFalse(r["sentence2"]["different_paths"])
        # Even holding ALL attention L2..L7 removes ~0% (damage is purely MLP -> logits).
        self.assertEqual(r["opis_obok"]["all_after"]["category"], s.CAT_LOW)
        self.assertFalse(r["secondary_l16h0_attention"]["over_half"])

        # When controls act through L3.H2 attention while pair acts outside -> bardziej przy innych zmianach!
        _, _, _, r_opp = self._run_and_validate("tylko_poza_uwaga", ctrl="att", seed=1)
        self.assertEqual(r_opp["sentence1"][s.PAIR]["sentence"], want)
        self.assertEqual(r_opp["sentence2"]["verdict"], "bardziej przy innych zmianach")
        self.assertFalse(r_opp["sentence2"]["different_paths"])

    def test_3_obie_potrzebne_AND(self):
        _, _, _, r = self._run_and_validate("obie_potrzebne_AND", ctrl="outside", seed=0)
        want = s.SENTENCE1_TABLE[(s.CAT_HALF, s.CAT_LOW)]
        self.assertTrue(r["preconditions"][s.PAIR]["ok"])
        self.assertEqual(r["changes"][s.PAIR]["removed"]["category"], s.CAT_HALF)
        self.assertEqual(r["changes"][s.PAIR]["att_only"]["category"], s.CAT_LOW)
        self.assertEqual(r["sentence1"][s.PAIR]["sentence"], want)
        self.assertEqual(r["sentence1"][s.MORE]["sentence"], want)

    def test_4_dwie_wystarczajace_OR(self):
        _, _, _, r = self._run_and_validate("dwie_wystarczajace_OR", ctrl="outside", seed=0)
        want = s.SENTENCE1_TABLE[(s.CAT_LOW, s.CAT_HALF)]
        self.assertTrue(r["preconditions"][s.PAIR]["ok"])
        self.assertEqual(r["changes"][s.PAIR]["removed"]["category"], s.CAT_LOW)
        self.assertEqual(r["changes"][s.PAIR]["att_only"]["category"], s.CAT_HALF)
        self.assertEqual(r["sentence1"][s.PAIR]["sentence"], want)
        self.assertEqual(r["sentence1"][s.MORE]["sentence"], want)

    def test_5_uwaga_tylko_gdy_druga_otwarta(self):
        _, _, _, r = self._run_and_validate("uwaga_tylko_gdy_druga_otwarta", ctrl="outside", seed=0)
        want = s.SENTENCE1_TABLE[(s.CAT_HALF, s.CAT_LOW)]
        self.assertTrue(r["preconditions"][s.PAIR]["ok"])
        self.assertEqual(r["changes"][s.PAIR]["removed"]["category"], s.CAT_HALF)
        self.assertEqual(r["changes"][s.PAIR]["att_only"]["category"], s.CAT_LOW)
        self.assertEqual(r["sentence1"][s.PAIR]["sentence"], want)
        self.assertEqual(r["sentence1"][s.MORE]["sentence"], want)
        # Specifically confirm att_only harm is near zero (proving V updated freely instead of pasting z).
        self.assertLess(abs(r["changes"][s.PAIR]["att_only"]["share"]), 0.05)

    def test_6_stroma_krzywa_30pct(self):
        m = net(0, "stroma_krzywa_30pct", ctrl="outside")
        # Verify the additive contribution of L3.H0 into `total_sig` is indeed ~30% (25%-35%) before L5.MLP cliff!
        rng = np.random.Generator(np.random.PCG64([0, 6001]))
        _weights(rng, 0.002, replace(synthetic.CFG, layers=LAYERS, neurons=NEURONS))
        b = np.linalg.qr(rng.standard_normal((128, 128)))[0]
        total_sig = b[2 * 40 + 7]
        w_in = texts(62000, 16)
        rows = s.build(w_in, np.zeros((len(w_in), 1), int))
        net_obj = z.Net(m)
        clean = net_obj.b.clean(rows)
        proj = {}

        def spy(l, x, a_fresh, a_used, w_h):
            if l in (3, 5):
                proj[l] = (net_obj.b.join(l, w_h)[:, 1:] @ total_sig).mean()

        s.run_att(net_obj, clean, start=0, see=spy)
        att_fraction = proj[3] / (proj[3] + proj[5])
        self.assertTrue(0.25 <= att_fraction <= 0.35, f"expected ~30% additive share, got {att_fraction:.3f}")

        _, _, _, r = self._run_and_validate("stroma_krzywa_30pct", ctrl="outside", seed=0)
        # Despite ~30% additive share, removing L2..L4 attention drops > 50% of harm on the steep cliff!
        self.assertEqual(r["changes"][s.PAIR]["removed"]["category"], s.CAT_HALF)
        self.assertEqual(r["changes"][s.PAIR]["att_only"]["category"], s.CAT_LOW)
        self.assertEqual(
            r["sentence1"][s.PAIR]["sentence"],
            s.SENTENCE1_TABLE[(s.CAT_HALF, s.CAT_LOW)],
        )

    def test_7_przez_uwage_L16_H0(self):
        _, _, _, r = self._run_and_validate("przez_uwage_L16_H0", ctrl="outside", seed=0)
        # Primary Plan 2 L3..L9 verdict: damage is NOT through L3..L9 attention (Row 4).
        self.assertEqual(
            r["sentence1"][s.PAIR]["sentence"],
            s.SENTENCE1_TABLE[(s.CAT_LOW, s.CAT_LOW)],
        )
        # Secondary #7 (B.7) diagnostic: L6.H0 (L16.H0 analog) attention-only holding flags > 50%!
        sec = r["secondary_l16h0_attention"]
        self.assertIsNotNone(sec)
        self.assertEqual(sec["head"], "L6.H0")
        self.assertTrue(sec["over_half"])
        self.assertEqual(sec["removed"]["category"], s.CAT_HALF)
        self.assertEqual(sec["att_only"]["category"], s.CAT_HALF)
        # Plan 2 Osobne pytanie L16.H0: confirmed ('potwierdzone') with 0/16 control directions over half!
        q16 = r["l16h0_question"]
        self.assertTrue(q16["precondition_ok"])
        self.assertEqual(q16["verdict"], "potwierdzone")
        self.assertEqual(q16["directions_over_half"], 0)
        # Opis obok all_after (L2..L7) captures L6.H0 so removed > 50%.
        self.assertEqual(r["opis_obok"]["all_after"]["category"], s.CAT_HALF)


class Oracle(unittest.TestCase):
    """Cross-check batched attention-holding against single-sequence forward pass AND independent FP64 loop."""

    def test_batched_vs_single_sequence_and_fp64_oracle(self):
        c = replace(synthetic.CFG, layers=LAYERS, neurons=NEURONS)
        m = _model(_weights(np.random.Generator(np.random.PCG64(64001)), 0.08, c), "strong_rnd", c)
        w = texts(64002, 6)
        cfg = dict(CFG, block=3, random_head_groups=2, random_head_size=6)
        out, chk, meta = s.measure(m, w, cfg, control_seed=64003, tell=lambda *_: None)
        self.assertEqual(s.broken(chk), [], chk)

        n, half = w.shape
        ids = np.concatenate([np.zeros((n, 1), int), w, w], 1)
        T, hd = ids.shape[1], c.head
        net_obj = z.Net(m)

        # 1) Batched vs single-sequence FP32 cross-check on attention-holding (< 1e-6).
        clean_b = net_obj.b.clean(ids)
        zero_att_b = s.recompute_attention(net_obj, ids, cfg["layer"], cfg["pair"], change=None)
        hold_b = {l: zero_att_b[l] for l in range(2, 5)}
        x_batched = s.run_att(net_obj, clean_b, hold_att=hold_b, start=0)
        x_singles = []
        for i in range(n):
            c_i = net_obj.b.clean(ids[i : i + 1])
            h_i = {l: zero_att_b[l][i : i + 1] for l in range(2, 5)}
            x_singles.append(s.run_att(net_obj, c_i, hold_att=h_i, start=0))
        x_single_cat = np.concatenate(x_singles, axis=0)
        rel_diff = float(abs(x_batched - x_single_cat).max() / max(float(abs(x_batched).max()), 1e-30))
        self.assertLess(rel_diff, 1e-6)
        at_b, tg_b = s.places(ids, half)
        lead_b = net_obj.score(x_batched, at_b, tg_b)[0]
        lead_s = net_obj.score(x_single_cat, at_b, tg_b)[0]
        self.assertLess(float(abs(lead_b - lead_s).max()), 1e-5)

        # 2) Independent single-sequence FP64 oracle (explicit GQA group mapping g = h * groups // heads).
        L = [
            {k: np.asarray(getattr(x, k), np.float64) for k in ("q", "k", "v", "o", "gate", "up", "down", "n1", "n2")}
            for x in m.layers
        ]
        emb = np.asarray(m.emb, np.float64)
        rms = lambda x: np.sqrt((x ** 2).mean(-1, keepdims=True) + c.eps)
        freq = 1.0 / (c.theta ** (np.arange(0, hd, 2) / hd))
        ang = np.arange(T)[:, None] * freq
        C, S_ = np.cos(ang), np.sin(ang)

        def turn(x):
            a_, b_ = x[..., : hd // 2], x[..., hd // 2 :]
            return np.concatenate([a_ * C - b_ * S_, a_ * S_ + b_ * C], -1)

        def slow_single(seq_ids, note=True, change_1=None, hold_map=None):
            hold_map = hold_map or {}
            x = emb[seq_ids].copy()  # [T, width]
            att = {}
            for l in range(LAYERS):
                y = x / rms(x) * L[l]["n1"]
                add = np.zeros_like(x)
                for h in range(c.heads):
                    g = h * c.groups // c.heads
                    q = turn(y @ L[l]["q"][h * hd : (h + 1) * hd].T)
                    k = turn(y @ L[l]["k"][g * hd : (g + 1) * hd].T)
                    v = y @ L[l]["v"][g * hd : (g + 1) * hd].T  # live V from live residual x!
                    e = q @ k.T / np.sqrt(hd)
                    e[np.triu_indices(T, 1)] = -np.inf
                    a = np.exp(e - e.max(-1, keepdims=True))
                    a /= a.sum(-1, keepdims=True)
                    a_use = hold_map[(l, h)] if (l, h) in hold_map else a
                    att[(l, h)] = a_use
                    o = a_use @ v
                    if l == 1 and h in (2, 3) and not note:
                        o = np.concatenate([o[:1], 0 * o[1:]], 0)
                    add += o @ L[l]["o"][:, h * hd : (h + 1) * hd].T
                x = x + add
                z_ = x / rms(x) * L[l]["n2"]
                gv = z_ @ L[l]["gate"].T
                act = gv / (1.0 + np.exp(-gv)) * (z_ @ L[l]["up"].T)
                y_mlp = act @ L[l]["down"].T
                if l == 1:
                    att["act"], att["y_mlp"] = act, y_mlp
                    if change_1 is not None:
                        y_mlp = y_mlp.copy()
                        y_mlp[1:] = y_mlp[1:] + change_1[1:]
                x = x + y_mlp
            return x, att

        t_pos = np.arange(half + 1, 2 * half)

        def score_single(x, w_row):
            y = x[t_pos]
            e = (y / rms(y) * np.asarray(m.norm, np.float64)) @ emb.T
            e -= e.max(-1, keepdims=True)
            p = np.exp(e)
            p /= p.sum(-1, keepdims=True)
            p_right = p[np.arange(len(t_pos)), w_row[1:]]
            return float((np.log(p_right) - np.log(1.0 - p_right)).mean())

        # Check ZERO, pair free, pair held, pair att_only, pair held L6.H0, pair att_only L6.H0, and random_group 0.
        D = L[1]["down"]
        rg0 = [(int(s_.split(".")[0][1:]), int(s_.split(".H")[1])) for s_ in meta["random_head_groups"][0]]
        for i in range(n):
            _, a1 = slow_single(ids[i], note=True)
            x0, a0 = slow_single(ids[i], note=False)
            da = a1["act"] - a0["act"]
            da[0] = 0
            pair_i = da[:, 0:1] * D[:, 0] + da[:, 1:2] * D[:, 1]
            xp_free, ap_free = slow_single(ids[i], note=False, change_1=pair_i)
            hold_zero_r = {(l, h): a0[(l, h)] for l in range(2, 5) for h in range(c.heads)}
            hold_pair_r = {(l, h): ap_free[(l, h)] for l in range(2, 5) for h in range(c.heads)}
            xp_held, _ = slow_single(ids[i], note=False, change_1=pair_i, hold_map=hold_zero_r)
            xp_att, _ = slow_single(ids[i], note=False, change_1=None, hold_map=hold_pair_r)
            xp_l6h, _ = slow_single(ids[i], note=False, change_1=pair_i, hold_map={(6, 0): a0[(6, 0)]})
            xp_l6a, _ = slow_single(ids[i], note=False, change_1=None, hold_map={(6, 0): ap_free[(6, 0)]})
            xp_rg0, _ = slow_single(ids[i], note=False, change_1=pair_i, hold_map={lh: a0[lh] for lh in rg0})

            for cname, x_ref in (
                (s.ZERO, x0),
                (s.PAIR, xp_free),
                (f"{s.PAIR} | held", xp_held),
                (f"{s.PAIR} | att_only", xp_att),
                (f"{s.PAIR} | held L6.H0", xp_l6h),
                (f"{s.PAIR} | att_only L6.H0", xp_l6a),
                (f"{s.PAIR} | held random_group 0", xp_rg0),
            ):
                self.assertLess(abs(out[cname]["lead"][i] - score_single(x_ref, w[i])), 2e-3, (cname, i))


class NegativeAndInvariants(unittest.TestCase):
    """Negative tests: non-positive denominator refusal, anti-swap fault injection, shared bootstrap, seed 31013 guard."""

    def test_refusal_on_non_positive_denominator(self):
        ix = s.bootstrap_indices(16, draws=2000, seed=65001)
        # Case 1: full-sample denominator == 0.0 -> refuse cleanly!
        res0, d0 = s.boot_ratio(np.ones(16), np.zeros(16), ix)
        self.assertTrue(res0["refused"])
        self.assertIsNone(res0["share"])
        self.assertIsNone(res0["range"])
        self.assertIsNone(d0)
        self.assertEqual(s.classify_share(res0)["category"], s.CAT_UNKNOWN)
        json.dumps(res0, allow_nan=False)

        # Case 2: full-sample denominator negative (-0.5) -> refuse cleanly!
        res_neg, d_neg = s.boot_ratio(np.ones(16), -0.5 * np.ones(16), ix)
        self.assertTrue(res_neg["refused"])
        self.assertIsNone(d_neg)
        self.assertEqual(s.classify_share(res_neg)["category"], s.CAT_UNKNOWN)

        # Case 3: full-sample denominator <= EPS_DENOM (1e-13) -> refuse cleanly!
        res_tiny, _ = s.boot_ratio(np.ones(16), np.full(16, 1e-13), ix)
        self.assertTrue(res_tiny["refused"])
        self.assertEqual(s.classify_share(res_tiny)["category"], s.CAT_UNKNOWN)

        # Case 4: full-sample denominator POSITIVE (+0.25), but some bootstrap draws cross <= 0!
        den_cross = np.array([1.0, -0.5] * 8, dtype=float)  # mean = +0.25 > 0, but resamples hit <= 0!
        res_cross, d_cross = s.boot_ratio(np.ones(16), den_cross, ix)
        self.assertGreater(res_cross["den_mean"], 0.0)
        self.assertLessEqual(res_cross["den_boot_min"], s.EPS_DENOM)
        self.assertGreater(res_cross["bad_draws"], 0)
        self.assertTrue(res_cross["refused"])
        self.assertIsNone(res_cross["share"])
        self.assertIsNone(res_cross["range"])
        self.assertIsNone(d_cross)
        self.assertEqual(s.classify_share(res_cross)["category"], s.CAT_UNKNOWN)

        # Downstream paired diff with a refused ratio must also refuse cleanly without NaN!
        res_ok, d_ok = s.boot_ratio(np.ones(16), np.full(16, 2.0), ix)
        self.assertFalse(res_ok["refused"])
        diff_ref = s.boot_ratio_diff(res_ok, d_ok, res_cross, d_cross)
        self.assertTrue(diff_ref["refused"])
        self.assertIsNone(diff_ref["diff"])
        self.assertIsNone(diff_ref["range"])
        json.dumps(diff_ref, allow_nan=False)

    def test_anti_swap_catches_cross_text_and_cross_condition_swaps(self):
        m = net(0, "tylko_przez_uwage", ctrl="outside")
        w = texts(65002, 6)
        cfg = dict(CFG, block=6, random_head_groups=0)
        real_sel = s._select_hold_att

        # Baseline passes cleanly.
        _, chk_ok, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        self.assertEqual(s.broken(chk_ok), [], chk_ok)

        # Fault 1: Cross-text swap (roll text index by 1) in `held` for pair.
        def swap_text_held(cname, mode, zero_att, free_att, r0, r1):
            d = real_sel(cname, mode, zero_att, free_att, r0, r1)
            if cname == s.PAIR and mode == "held":
                return {l: np.roll(v, 1, axis=0) for l, v in d.items()}
            return d

        s._select_hold_att = swap_text_held
        try:
            _, chk_f1, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("held attention differs from recomputed zero", s.broken(chk_f1))

        # Fault 2: Cross-text swap (roll text index by 1) in `att_only` for pair.
        def swap_text_att(cname, mode, zero_att, free_att, r0, r1):
            d = real_sel(cname, mode, zero_att, free_att, r0, r1)
            if cname == s.PAIR and mode == "att_only":
                return {l: np.roll(v, 1, axis=0) for l, v in d.items()}
            return d

        s._select_hold_att = swap_text_att
        try:
            _, chk_f2, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("att_only attention differs from recomputed free", s.broken(chk_f2))

        # Fault 3: Cross-condition swap (pass zero_att into att_only for pair).
        def swap_cond_zero_into_att(cname, mode, zero_att, free_att, r0, r1):
            if cname == s.PAIR and mode == "att_only":
                return {l: zero_att[l] for l in range(r0, r1 + 1)}
            return real_sel(cname, mode, zero_att, free_att, r0, r1)

        s._select_hold_att = swap_cond_zero_into_att
        try:
            _, chk_f3, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("att_only equals zero attention", s.broken(chk_f3))
        self.assertIn("att_only attention differs from recomputed free", s.broken(chk_f3))

        # Fault 4: Cross-condition swap (pass pair free_att into held for pair).
        def swap_cond_free_into_held(cname, mode, zero_att, free_att, r0, r1):
            if cname == s.PAIR and mode == "held":
                return {l: free_att[l] for l in range(r0, r1 + 1)}
            return real_sel(cname, mode, zero_att, free_att, r0, r1)

        s._select_hold_att = swap_cond_free_into_held
        try:
            _, chk_f4, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("held attention differs from recomputed zero", s.broken(chk_f4))

        # Fault 5: Swap two distinct non-zero controls OUTSIDE the old 3-condition set
        # (other neurons 1 <-> other neurons 2 in att_only). Must be caught by 19/19 independent recomputation!
        c1, c2 = s.KINDS["other neurons"](1), s.KINDS["other neurons"](2)
        saved_c1 = {}

        def swap_two_controls_att_only(cname, mode, zero_att, free_att, a, b):
            d = real_sel(cname, mode, zero_att, free_att, a, b)
            if mode == "att_only":
                if cname == c1:
                    saved_c1.clear()
                    for l, v in d.items():
                        saved_c1[l] = v.copy()
                elif cname == c2 and saved_c1:
                    return {l: saved_c1[l] for l in d}
            return d

        s._select_hold_att = swap_two_controls_att_only
        try:
            _, chk_f5, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("att_only attention differs from recomputed free", s.broken(chk_f5))

        # Fault 6: Corrupt `held later` attention source (roll text index).
        def swap_later_held(cname, mode, zero_att, free_att, a, b):
            d = real_sel(cname, mode, zero_att, free_att, a, b)
            if mode == "held_later":
                return {l: np.roll(v, 1, axis=0) for l, v in d.items()}
            return d

        s._select_hold_att = swap_later_held
        try:
            _, chk_f6, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("held attention differs from recomputed zero", s.broken(chk_f6))

        # Fault 7: Corrupt `held all_after` attention source (roll text index).
        def swap_all_after_held(cname, mode, zero_att, free_att, a, b):
            d = real_sel(cname, mode, zero_att, free_att, a, b)
            if mode == "held_all_after":
                return {l: np.roll(v, 1, axis=0) for l, v in d.items()}
            return d

        s._select_hold_att = swap_all_after_held
        try:
            _, chk_f7, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("held attention differs from recomputed zero", s.broken(chk_f7))

        # Fault 8: Corrupt `#7` `att_only L6.H0` attention source on L16.H0 mechanism.
        m_sec = net(0, "przez_uwage_L16_H0", ctrl="outside")

        def swap_sec_att_only(cname, mode, zero_att, free_att, a, b):
            if mode == "att_only_sec":
                return {a: {b: zero_att[a][:, b]}}
            return real_sel(cname, mode, zero_att, free_att, a, b)

        s._select_hold_att = swap_sec_att_only
        try:
            _, chk_f8, _ = s.measure(m_sec, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("att_only attention differs from recomputed free", s.broken(chk_f8))

        # Fault 9: Empty hold mask `{}` returned for (PAIR, "held").
        # Must fail BOTH independent plan check AND independent Net.run cross-check!
        def empty_mask_held(cname, mode, zero_att, free_att, a, b):
            if cname == s.PAIR and mode == "held":
                return {}
            return real_sel(cname, mode, zero_att, free_att, a, b)

        s._select_hold_att = empty_mask_held
        try:
            _, chk_f9, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("held head set differs from plan", s.broken(chk_f9))
        self.assertIn("differs from Net.run(hold)", s.broken(chk_f9))

        # Fault 10: Missing one layer (`r1`) in (PAIR, "held").
        def missing_one_layer_held(cname, mode, zero_att, free_att, a, b):
            d = real_sel(cname, mode, zero_att, free_att, a, b)
            if cname == s.PAIR and mode == "held":
                return {l: v for l, v in d.items() if l != b}
            return d

        s._select_hold_att = missing_one_layer_held
        try:
            _, chk_f10, _ = s.measure(m, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("held head set differs from plan", s.broken(chk_f10))

        # Fault 11: Substitute H1 instead of H0 WITH THE GENUINE H1 attention matrix
        # in both `held_sec` and `att_only_sec`!
        def wrong_head_h1_valid_matrix_held_sec(cname, mode, zero_att, free_att, a, b):
            if mode == "held_sec":
                return {a: {1: zero_att[a][:, 1]}}
            return real_sel(cname, mode, zero_att, free_att, a, b)

        s._select_hold_att = wrong_head_h1_valid_matrix_held_sec
        try:
            _, chk_f11a, _ = s.measure(m_sec, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("held head set differs from plan", s.broken(chk_f11a))

        def wrong_head_h1_valid_matrix_att_sec(cname, mode, zero_att, free_att, a, b):
            if mode == "att_only_sec":
                return {a: {1: free_att[a][:, 1]}}
            return real_sel(cname, mode, zero_att, free_att, a, b)

        s._select_hold_att = wrong_head_h1_valid_matrix_att_sec
        try:
            _, chk_f11b, _ = s.measure(m_sec, w, cfg, control_seed=65003, tell=lambda *_: None)
        finally:
            s._select_hold_att = real_sel
        self.assertIn("held head set differs from plan", s.broken(chk_f11b))

    def test_required_checks_unfinalized_raw_and_missing_random_group(self):
        """Regression check:
        - broken({}) NEVER returns [] (demands full REQUIRED_CHECKS set).
        - save() sets finalized=True ONLY AFTER finiteness check; again() refuses unfinalized raw
          even when texts_done == N, and refuses texts_done != N.
        - raw persists meta (random_head_groups head identities); judge() refuses missing random_group 0
          without renumbering group 1 -> 0; raw -> again() roundtrips bit-identically.
        """
        # 1. broken({}) and missing mandatory key.
        empty_bad = s.broken({})
        self.assertEqual(len(empty_bad), len(s.REQUIRED_CHECKS))
        self.assertIn("missing:values that are not finite", empty_bad)
        self.assertIn("missing:held head set differs from plan", empty_bad)

        m = net(0, "tylko_przez_uwage", ctrl="outside")
        w = texts(65040, 8)
        saved_events = []

        def spy_save(out_, chk_, done, finalized=False, meta=None):
            saved_events.append((done, finalized, dict(chk_), meta))

        out, chk, meta = s.measure(m, w, CFG, control_seed=65041, tell=lambda *_: None, save=spy_save)
        self.assertEqual(s.broken(chk), [], chk)
        self.assertGreaterEqual(len(saved_events), 2)
        # Penultimate save (end of last block before finiteness check) MUST have finalized=False and lack finiteness check.
        self.assertFalse(saved_events[-2][1])
        self.assertNotIn("values that are not finite", saved_events[-2][2])
        # Final save MUST have finalized=True, full checks including finiteness, and meta with random_head_groups.
        self.assertTrue(saved_events[-1][1])
        self.assertEqual(saved_events[-1][0], 8)
        self.assertEqual(s.broken(saved_events[-1][2]), [])
        self.assertEqual(len(saved_events[-1][3]["random_head_groups"]), CFG["random_head_groups"])

        # Missing one required key OR negative error magnitude fails broken().
        partial_chk = {k: v for k, v in chk.items() if k != "values that are not finite"}
        self.assertIn("missing:values that are not finite", s.broken(partial_chk))
        neg_chk = chk | {"own pass differs from Batch": -1e-6}
        self.assertIn("own pass differs from Batch", s.broken(neg_chk))

        # Deleting random_group 0 MUST raise ValueError (never silently renumber group 1 -> 0!).
        out_missing_rg0 = {k: v for k, v in out.items() if k != f"{s.PAIR} | held random_group 0"}
        with self.assertRaises(ValueError):
            s.judge(out_missing_rg0, CFG, meta=meta, strict_conditions=True)
        with self.assertRaises(ValueError):
            s.judge(out_missing_rg0, CFG, meta=meta, strict_conditions=False)

        # Swapped random_head_groups order OR empty [] lists MUST fail judge()!
        meta_swapped = dict(meta, random_head_groups=[meta["random_head_groups"][1], meta["random_head_groups"][0], *meta["random_head_groups"][2:]])
        with self.assertRaises(ValueError):
            s.judge(out, CFG, meta=meta_swapped, strict_conditions=True)
        meta_empty_lists = dict(meta, random_head_groups=[[] for _ in meta["random_head_groups"]])
        with self.assertRaises(ValueError):
            s.judge(out, CFG, meta=meta_empty_lists, strict_conditions=True)

        # Single-element margin array or truncated lead MUST fail judge()!
        out_short_margin = {c: dict(v) for c, v in out.items()}
        out_short_margin[s.PAIR]["L6.H0 margin"] = np.array([1.0], dtype=np.float64)
        with self.assertRaises(ValueError):
            s.judge(out_short_margin, CFG, meta=meta, strict_conditions=True)

        # Simultaneous truncation of BOTH words and texts_done against profile cfg['texts'] MUST fail again()!
        cfg_prof8 = dict(CFG, texts=8)
        r_direct = s.judge(out, cfg_prof8, meta=meta, strict_conditions=True)
        with tempfile.TemporaryDirectory() as td:
            vals = {c: {k: np.asarray(v, dtype=np.float64).tolist() for k, v in x.items()} for c, x in out.items()}
            # Simultaneous truncation: texts_done=4, len(words)=4, arrays truncated to 4 vs profile cfg['texts']=8 -> rejected!
            vals_trunc4 = {c: {k: v[:4] for k, v in x.items()} for c, x in vals.items()}
            p_trunc = Path(td) / "raw-trunc4.json"
            p_trunc.write_text(
                json.dumps(
                    s.safe(dict(format="zagadka 6 raw 1", texts_done=4, finalized=True, words=w[:4].tolist(), config=cfg_prof8, checks=chk, meta=meta, values=vals_trunc4)),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                "utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                ev_trunc = s.again(str(p_trunc))
            self.assertFalse(ev_trunc["valid"])
            self.assertEqual(ev_trunc["status"], "profile_texts_mismatch")
            self.assertIsNone(ev_trunc["result"])

            # Length-1 margin array in raw JSON (without slicing masking it!) -> rejected!
            vals_badm = {c: dict(x) for c, x in vals.items()}
            vals_badm[s.PAIR]["L6.H0 margin"] = [1.0]
            p_badm = Path(td) / "raw-badm.json"
            p_badm.write_text(
                json.dumps(
                    s.safe(dict(format="zagadka 6 raw 1", texts_done=8, finalized=True, words=w.tolist(), config=cfg_prof8, checks=chk, meta=meta, values=vals_badm)),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                "utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                ev_badm = s.again(str(p_badm))
            self.assertFalse(ev_badm["valid"])
            self.assertEqual(ev_badm["status"], "invalid_raw_shapes")
            self.assertIsNone(ev_badm["result"])

            # Oversized raw array (9 rows when texts_done=8, no slicing!) -> rejected!
            vals_over9 = {c: dict(x) for c, x in vals.items()}
            vals_over9[s.PAIR]["lead"] = list(vals_over9[s.PAIR]["lead"]) + [0.0]
            p_over9 = Path(td) / "raw-over9.json"
            p_over9.write_text(
                json.dumps(
                    s.safe(dict(format="zagadka 6 raw 1", texts_done=8, finalized=True, words=w.tolist(), config=cfg_prof8, checks=chk, meta=meta, values=vals_over9)),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                "utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                ev_over9 = s.again(str(p_over9))
            self.assertFalse(ev_over9["valid"])
            self.assertEqual(ev_over9["status"], "invalid_raw_shapes")
            self.assertIsNone(ev_over9["result"])

            # Verify run_att applied_holds logging directly catches skipped substitution even if hold_att declared it!
            real_run_att = s.run_att

            def buggy_skip_hold(*args, **kwargs):
                # Drop hold_att silently while still calling run_att — must be caught by applied_holds != expected_plan!
                kw = dict(kwargs)
                if kw.get("hold_att"):
                    kw["hold_att"] = {}
                return real_run_att(*args, **kw)

            s.run_att = buggy_skip_hold
            try:
                _, chk_skip, _ = s.measure(m, w[:4], CFG, control_seed=65041, tell=lambda *_: None)
            finally:
                s.run_att = real_run_att
            self.assertIn("held head set differs from plan", s.broken(chk_skip))

            # Unfinalized raw even with texts_done == N -> rejected!
            p_unfin = Path(td) / "raw-unfin.json"
            p_unfin.write_text(
                json.dumps(
                    s.safe(dict(format="zagadka 6 raw 1", texts_done=8, finalized=False, words=w.tolist(), config=cfg_prof8, checks=chk, meta=meta, values=vals)),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                "utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ev_unfin = s.again(str(p_unfin))
            self.assertFalse(ev_unfin["valid"])
            self.assertEqual(ev_unfin["status"], "unfinalized_raw")
            self.assertIsNone(ev_unfin["result"])

            # texts_done != N (e.g. N-1) with finalized=True -> rejected!
            p_badn = Path(td) / "raw-badn.json"
            p_badn.write_text(
                json.dumps(
                    s.safe(dict(format="zagadka 6 raw 1", texts_done=7, finalized=True, words=w.tolist(), config=CFG, checks=chk, meta=meta, values=vals)),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                "utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                ev_badn = s.again(str(p_badn))
            self.assertFalse(ev_badn["valid"])
            self.assertEqual(ev_badn["status"], "stopped_incomplete")
            self.assertIsNone(ev_badn["result"])

            # Valid finalized raw with meta -> exact bit-for-bit reproduction AND random_head_groups identities intact!
            p_ok = Path(td) / "raw-ok.json"
            p_ok.write_text(
                json.dumps(
                    s.safe(dict(format="zagadka 6 raw 1", texts_done=8, finalized=True, words=w.tolist(), config=cfg_prof8, checks=chk, meta=meta, values=vals)),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                "utf-8",
            )
            # Comparing raw config against a frozen expected_profile rejects tampered config!
            with contextlib.redirect_stdout(io.StringIO()):
                ev_prof_bad = s.again(str(p_ok), expected_profile=s.SMOL)
            self.assertFalse(ev_prof_bad["valid"])
            self.assertEqual(ev_prof_bad["status"], "profile_config_mismatch")
            self.assertIsNone(ev_prof_bad["result"])

            with contextlib.redirect_stdout(io.StringIO()):
                ev_ok = s.again(str(p_ok), expected_profile=cfg_prof8)
            self.assertTrue(ev_ok["valid"])
            r_again = ev_ok["result"]
            self.assertEqual(
                [g["heads"] for g in r_again["opis_obok"]["random_head_groups"]["groups"]],
                meta["random_head_groups"],
            )
            np.testing.assert_array_equal(
                np.array(r_again["changes"][s.PAIR]["removed"]["range"], dtype=np.float64),
                np.array(r_direct["changes"][s.PAIR]["removed"]["range"], dtype=np.float64),
            )
            np.testing.assert_array_equal(
                np.array(r_again["per_document"]["changes"][s.PAIR]["removed_harm"], dtype=np.float64),
                np.array(r_direct["per_document"]["changes"][s.PAIR]["removed_harm"], dtype=np.float64),
            )

    def test_16_directions_per_draw_refusal_and_separate_counts(self):
        """All 16 directions use the exact same per-draw bootstrap denominator gate
        as boot_ratio, and refused directions are reported separately (never counted as non-hits).
        """
        n = 16
        z_lead = np.full(n, 10.0)
        z_m = np.full(n, 5.0)
        out = {s.ZERO: {"lead": z_lead.copy(), "L6.H0 margin": z_m.copy(), "L7.H0 margin": z_m.copy()}}

        def add_cond(name, harm_free_vec, harm_held_vec, harm_att_vec, m_drop_vec):
            out[name] = {"lead": z_lead - harm_free_vec, "L6.H0 margin": z_m - m_drop_vec, "L7.H0 margin": z_m.copy()}
            out[f"{name} | held"] = {"lead": z_lead - harm_held_vec, "L6.H0 margin": z_m.copy(), "L7.H0 margin": z_m.copy()}
            out[f"{name} | att_only"] = {"lead": z_lead - harm_att_vec, "L6.H0 margin": z_m.copy(), "L7.H0 margin": z_m.copy()}

        # Main conditions (all clean positive).
        pair_drop_pos_crossing = np.array([2.0] * 12 + [-1.0] * 4, dtype=np.float64)  # mean=+1.25 > EPS, but draws <= 0!
        add_cond(s.CLEAN, np.full(n, 2.0), np.full(n, 0.2), np.full(n, 1.8), np.full(n, 1.0))
        add_cond(s.PAIR, np.full(n, 2.0), np.full(n, 0.2), np.full(n, 1.8), pair_drop_pos_crossing)
        add_cond(s.MORE, np.full(n, 2.5), np.full(n, 0.25), np.full(n, 2.2), np.full(n, 1.0))

        # 16 control directions:
        #   - 4 resolved with R = 0.8 >= 0.5 (hits)
        #   - 6 resolved with R = 0.1 < 0.5 (non-hits)
        #   - 6 with POSITIVE full mean (+0.25 > EPS_DENOM) but crossing <= 0 in bootstrap draws -> MUST BE REFUSED!
        crossing_hf = np.array([1.0] * 10 + [-1.0] * 6, dtype=np.float64)  # full mean = +0.25 > 0, min_boot < 0
        idx = 0
        for kind, fn in s.KINDS.items():
            for d in range(s.DRAWN):
                cname = fn(d)
                if idx < 4:
                    add_cond(cname, np.full(n, 1.0), np.full(n, 0.2), np.full(n, 0.8), np.full(n, 0.9))
                elif idx < 10:
                    add_cond(cname, np.full(n, 1.0), np.full(n, 0.9), np.full(n, 0.1), np.full(n, 0.1))
                else:
                    # Would have given rem_pt = (crossing_hf - 0.1)/crossing_hf = 0.6 >= 0.5 under old mean-only check!
                    add_cond(cname, crossing_hf, np.full(n, 0.1), np.full(n, 0.1), np.full(n, 0.9))
                idx += 1

        r = s.judge(out, CFG, strict_conditions=False)
        s2 = r["sentence2"]
        self.assertEqual(s2["controls_removed_half_count"], 4)
        self.assertEqual(s2["controls_removed_resolved_count"], 10)
        self.assertEqual(s2["controls_removed_refused_count"], 6)
        self.assertEqual(
            s2["controls_removed_resolved_count"] + s2["controls_removed_refused_count"],
            s2["controls_total"],
        )
        # Verify the 6 crossing directions are explicitly refused (removed_point=None, removed_refused=True).
        refused_names = [k for k, v in r["opis_obok"]["each_direction"].items() if v["removed_refused"]]
        self.assertEqual(len(refused_names), 6)
        for k in refused_names:
            self.assertIsNone(r["opis_obok"]["each_direction"][k]["removed_point"])

        # Same per-draw gate on Osobne pytanie L16.H0: pair_drop has mean=+1.25 > EPS, but bootstrap draws <= 0 -> ALL 16 refused!
        q16 = r["l16h0_question"]
        self.assertIsNone(q16["directions_over_half"])
        self.assertEqual(q16["directions_resolved_count"], 0)
        self.assertEqual(q16["directions_refused_count"], 16)

    def test_full_precision_json_roundtrip_near_exact_thresholds(self):
        """Full float64 precision in raw/final JSON & per_document prevents
        rounding-induced threshold flips (e.g. 0.5 - 3e-7 vs 0.5, 0.15 + 3e-7 vs 0.15) and
        reproduces verdicts bit-identically from saved files.
        """
        n = 16
        z_lead = np.full(n, 10.0, dtype=np.float64)
        z_m = np.full(n, 5.0, dtype=np.float64)
        # Choose R_pair = 0.5 - 3e-7 (would round UP to 0.500000 under round(..., 6) and falsely flip to CAT_HALF!)
        # and A_pair = 0.15 + 3e-7 (would round DOWN to 0.150000 under round(..., 6) and falsely flip to CAT_LOW!)
        eps = 3e-7
        hf_pair = np.full(n, 1.0, dtype=np.float64)
        hh_pair = np.full(n, 0.5 + eps, dtype=np.float64)  # removed = 0.5 - 3e-7 < 0.5 -> CAT_MID/UNKNOWN, NOT CAT_HALF
        ha_pair = np.full(n, 0.15 + eps, dtype=np.float64)  # att_only = 0.15 + 3e-7 > 0.15 -> NOT CAT_LOW

        att_z = np.full((n, s.expected_reader_cols(CFG)), 0.1, dtype=np.float64)
        out = {
            s.ZERO: {
                "lead": z_lead.copy(),
                "L6.H0 margin": z_m.copy(),
                "L7.H0 margin": z_m.copy(),
                "to the first place": att_z.copy(),
                "to marks own": att_z.copy(),
            }
        }

        def _cond_entry(lead_arr, l6_arr=None):
            return {
                "lead": lead_arr,
                "L6.H0 margin": z_m.copy() if l6_arr is None else l6_arr,
                "L7.H0 margin": z_m.copy(),
                "to the first place": att_z.copy(),
                "to marks own": att_z.copy(),
            }

        def add_cond(name, hf, hh, ha, md):
            out[name] = _cond_entry(z_lead - hf, z_m - md)
            out[f"{name} | held"] = _cond_entry(z_lead - hh)
            out[f"{name} | att_only"] = _cond_entry(z_lead - ha)

        add_cond(s.CLEAN, np.full(n, 2.0), np.full(n, 0.2), np.full(n, 0.1), np.full(n, 1.0))
        add_cond(s.PAIR, hf_pair, hh_pair, ha_pair, np.full(n, 1.0))
        add_cond(s.MORE, hf_pair, hh_pair, ha_pair, np.full(n, 1.0))
        for kind, fn in s.KINDS.items():
            for d in range(s.DRAWN):
                add_cond(fn(d), np.full(n, 1.0), np.full(n, 0.9), np.full(n, 0.05), np.full(n, 0.1))

        # Also populate secondary & opis obok conditions so per_document completeness is verified.
        r0, r1 = CFG["readers"]
        for l_s in range(r0, r1 + 1):
            out[f"{s.PAIR} | held L{l_s}"] = _cond_entry(z_lead - hh_pair)
        for s_name in CFG["partial_slices"]:
            out[f"{s.PAIR} | held slice {s_name}"] = _cond_entry(z_lead - hh_pair)
        out[f"{s.PAIR} | held later"] = _cond_entry(z_lead - hh_pair)
        out[f"{s.PAIR} | held all_after"] = _cond_entry(z_lead - hh_pair)
        out[f"{s.PAIR} | held {CFG['secondary_head']}"] = _cond_entry(z_lead - hh_pair)
        out[f"{s.PAIR} | att_only {CFG['secondary_head']}"] = _cond_entry(z_lead - ha_pair)
        for g_idx in range(CFG["random_head_groups"]):
            out[f"{s.PAIR} | held random_group {g_idx}"] = _cond_entry(z_lead - hh_pair)
        meta_full = dict(
            random_head_groups=s.expected_random_head_groups(CFG["heads"], CFG, seed=s.HEAD_GROUP_SEED),
            head_group_seed=s.HEAD_GROUP_SEED,
            control_seed=65050,
            model_heads=CFG["heads"],
        )
        cfg_border = dict(CFG, texts=n)

        r_direct = s.judge(out, cfg_border, meta=meta_full, strict_conditions=True)
        # Strict unrounded check: removed = 0.5 - 3e-7 is in [0.15, 0.5] -> CAT_MID (NOT CAT_HALF!);
        # att_only = 0.15 + 3e-7 is in [0.15, 0.5] -> CAT_MID (NOT CAT_LOW!).
        self.assertEqual(r_direct["changes"][s.PAIR]["removed"]["category"], s.CAT_MID)
        self.assertEqual(r_direct["changes"][s.PAIR]["att_only"]["category"], s.CAT_MID)

        # Save unrounded raw JSON + final JSON to temp dir and reproduce via again() and per_document!
        chk_ok = {k: 0.0 for k in s.REQUIRED_CHECKS}
        with tempfile.TemporaryDirectory() as td:
            raw_p = Path(td) / "raw-border.json"
            fin_p = Path(td) / "final-border.json"
            raw_payload = dict(
                format="zagadka 6 raw 1",
                texts_done=n,
                finalized=True,
                words=[[1] * 8] * n,
                config=cfg_border,
                checks=chk_ok,
                meta=meta_full,
                values={c: {k: np.asarray(v, dtype=np.float64).tolist() for k, v in x.items()} for c, x in out.items()},
            )
            raw_p.write_text(json.dumps(s.safe(raw_payload), ensure_ascii=False, allow_nan=False), "utf-8")
            fin_p.write_text(json.dumps(s.safe(dict(result=r_direct)), ensure_ascii=False, allow_nan=False), "utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ev_again = s.again(str(raw_p))
            self.assertTrue(ev_again["valid"])
            r_again = ev_again["result"]
            self.assertEqual(r_again["changes"][s.PAIR]["removed"]["category"], s.CAT_MID)
            self.assertEqual(r_again["changes"][s.PAIR]["att_only"]["category"], s.CAT_MID)
            self.assertEqual(r_again["sentence1"][s.PAIR]["sentence"], r_direct["sentence1"][s.PAIR]["sentence"])
            self.assertEqual(r_again["sentence2"]["verdict"], r_direct["sentence2"]["verdict"])
            # True bit-exact equality (NOT default rtol=1e-7!).
            np.testing.assert_array_equal(
                np.array(r_again["changes"][s.PAIR]["removed"]["range"], dtype=np.float64),
                np.array(r_direct["changes"][s.PAIR]["removed"]["range"], dtype=np.float64),
            )
            np.testing.assert_array_equal(
                np.array(r_again["changes"][s.PAIR]["att_only"]["range"], dtype=np.float64),
                np.array(r_direct["changes"][s.PAIR]["att_only"]["range"], dtype=np.float64),
            )

            # Verify per_document in saved final JSON holds full float64 vectors for ALL judged quantities!
            loaded_pd = json.loads(fin_p.read_text("utf-8"))["result"]["per_document"]
            for required_key in (
                "zero_lead",
                "changes",
                "each_direction",
                "l16h0_drop",
                "secondary_l16h0",
                "single_layers",
                "partial_slices",
                "later_layers",
                "all_after",
                "random_head_groups",
            ):
                self.assertIn(required_key, loaded_pd)
            self.assertEqual(len(loaded_pd["each_direction"]), 16)
            rem_saved = np.array(loaded_pd["changes"][s.PAIR]["removed_harm"], dtype=np.float64)
            hf_saved = np.array(loaded_pd["changes"][s.PAIR]["harm_free"], dtype=np.float64)
            self.assertLess(float(rem_saved.mean() / hf_saved.mean()), 0.5)
            np.testing.assert_allclose(float(rem_saved.mean() / hf_saved.mean()), 0.5 - eps, rtol=0.0, atol=1e-15)

    def test_invalid_checks_emit_no_verdicts(self):
        """When broken(chk) is non-empty, evaluate_run() and again() separate
        invalid runs cleanly and emit/store ZERO verdicts (result=None, verdicts_emitted=False).
        """
        out, chk, meta, _ = study(net(0, "tylko_przez_uwage"), text_seed=65032, control_seed=65033, n=8)
        bad_chk = chk | {"held attention differs from recomputed zero": 0.5}
        ev = s.evaluate_run(out, bad_chk, CFG, meta=meta)
        self.assertFalse(ev["valid"])
        self.assertFalse(ev["checks_ok"])
        self.assertFalse(ev["verdicts_emitted"])
        self.assertIsNone(ev["result"])
        self.assertIn("held attention differs from recomputed zero", ev["broken_checks"])

        with tempfile.TemporaryDirectory() as td:
            raw_p = Path(td) / "raw-invalid.json"
            raw_payload = dict(
                format="zagadka 6 raw 1",
                texts_done=8,
                finalized=True,
                words=[[1] * 8] * 8,
                config=CFG,
                checks=bad_chk,
                meta=meta,
                values={c: {k: np.asarray(v, dtype=np.float64).tolist() for k, v in x.items()} for c, x in out.items()},
            )
            raw_p.write_text(json.dumps(s.safe(raw_payload), ensure_ascii=False, allow_nan=False), "utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ev_again = s.again(str(raw_p))
            self.assertFalse(ev_again["valid"])
            self.assertFalse(ev_again["verdicts_emitted"])
            self.assertIsNone(ev_again["result"])
            self.assertIn("NOT VALID", buf.getvalue())
            self.assertNotIn("ZDANIE 1", buf.getvalue())
            self.assertNotIn("ZDANIE 2", buf.getvalue())

    def test_shared_paired_bootstrap_reproducibility_from_json(self):
        out, chk, meta, r = study(net(0, "tylko_przez_uwage", ctrl="outside"), text_seed=65010, control_seed=65011, n=20)
        self.assertEqual(s.broken(chk), [], chk)
        b = r["bootstrap"]
        self.assertEqual(b["bootstrap_draws"], 10000)
        self.assertEqual(b["quantiles"], [2.5, 97.5])
        self.assertEqual(b["quantile_method"], "linear")
        self.assertEqual(b["generator"], "PCG64")
        self.assertEqual(b["bootstrap_seed"], s.BOOTSTRAP_SEED)
        self.assertNotEqual(b["bootstrap_seed"], s.REAL_SMOL_SEED)

        # Independently recompute paired Zdanie 2 diff directly from saved per_document arrays using PCG64(60601)!
        ix = np.random.Generator(np.random.PCG64(b["bootstrap_seed"])).integers(0, b["texts"], size=(b["bootstrap_draws"], b["texts"]))
        pd = r["per_document"]["changes"]
        p_rem = np.array(pd[s.PAIR]["removed_harm"])
        p_hf = np.array(pd[s.PAIR]["harm_free"])
        c_rem = np.array(pd["other neurons"]["removed_harm"])
        c_hf = np.array(pd["other neurons"]["harm_free"])
        diff_b = (p_rem[ix].mean(1) / p_hf[ix].mean(1)) - (c_rem[ix].mean(1) / c_hf[ix].mean(1))
        ci_recomp = np.percentile(diff_b, [2.5, 97.5], method="linear")
        got = r["sentence2"]["diffs"][f"{s.PAIR} - other neurons"]
        np.testing.assert_allclose(got["range"], ci_recomp, rtol=0.0, atol=1e-15)

    def test_seed_31013_guard_and_smol_random_head_groups(self):
        m = net(0, "tylko_przez_uwage")
        w = texts(65020, 4)
        with self.assertRaises(ValueError):
            s.measure(m, w, CFG, control_seed=31013, tell=lambda *_: None)
        with self.assertRaises(ValueError):
            s.bootstrap_indices(16, seed=31013)
        with self.assertRaises(ValueError):
            s.sample_random_head_groups(m.cfg, CFG, seed=31013)

        # Check real SMOL 30-layer x 9-head random 63-head control group sampling.
        smol_cfg_dummy = replace(synthetic.CFG, layers=30, heads=9, groups=3)
        groups = s.sample_random_head_groups(smol_cfg_dummy, s.SMOL, seed=s.HEAD_GROUP_SEED)
        self.assertEqual(len(groups), 8)
        for g in groups:
            self.assertEqual(len(g), 63)
            self.assertEqual(len(set(g)), 63)
            names = {f"L{l}.H{h}" for l, h in g}
            self.assertNotIn("L16.H0", names)
            self.assertNotIn("L13.H2", names)
            for l, _ in g:
                self.assertTrue(3 <= l <= 29)


class Plan2VerdictBorders(unittest.TestCase):
    """Exact border tests for Plan 2 thresholds and exact 4 conclusion sentences."""

    def test_classify_share_exact_borders(self):
        mk = lambda lo, hi: dict(refused=False, range=[lo, hi], share=(lo + hi) / 2)
        for lo, hi, cat, opp in (
            (0.5, 0.9, s.CAT_HALF, False),
            (0.499, 0.9, s.CAT_UNKNOWN, False),
            (0.15, 0.5, s.CAT_MID, False),
            (0.149, 0.5, s.CAT_UNKNOWN, False),
            (0.15, 0.501, s.CAT_UNKNOWN, False),
            (-0.15, 0.15, s.CAT_LOW, False),
            (-0.1, 0.151, s.CAT_UNKNOWN, False),
            (-0.5, -0.15, s.CAT_LOW, False),
            (-0.5, -0.151, s.CAT_LOW, True),
        ):
            got = s.classify_share(mk(lo, hi))
            self.assertEqual((got["category"], got["opposite"]), (cat, opp), (lo, hi))
            if opp:
                self.assertIn("a nawet w drugą stronę", got["label"])
        self.assertEqual(s.classify_share(dict(refused=True, range=None))["category"], s.CAT_UNKNOWN)

    def test_sentence1_exact_4_sentences_and_fallback(self):
        c_half = dict(category=s.CAT_HALF, label=s.CAT_HALF)
        c_low = dict(category=s.CAT_LOW, label=s.CAT_LOW)
        c_low_opp = dict(category=s.CAT_LOW, label=s.CAT_LOW + s.SUFFIX_OPPOSITE)
        c_mid = dict(category=s.CAT_MID, label=s.CAT_MID)
        self.assertEqual(
            s.sentence1_from_answers(c_half, c_half),
            "zmiana patrzenia w warstwach 3–9 jest potrzebna do co najmniej połowy szkody i sama daje co najmniej połowę",
        )
        self.assertEqual(
            s.sentence1_from_answers(c_half, c_low),
            "zmiana patrzenia jest potrzebna, ale szkodzi dopiero razem z tym, co zapisały znaczniki",
        )
        self.assertEqual(
            s.sentence1_from_answers(c_low, c_half),
            "zmiana patrzenia wystarcza, ale znaczniki szkodzą też bez niej",
        )
        self.assertEqual(
            s.sentence1_from_answers(c_low, c_low),
            "gdy reszta sieci działa swobodnie, zmiana patrzenia w warstwach 3–9 ani nie jest potrzebna, ani sama nie szkodzi bardziej niż w 15%",
        )
        # Opposite-direction qualifier still matches Row 4 category.
        self.assertEqual(s.sentence1_from_answers(c_low_opp, c_low), s.SENTENCE1_TABLE[(s.CAT_LOW, s.CAT_LOW)])
        # Fallback row states both answers directly.
        fb = s.sentence1_from_answers(c_mid, c_low_opp)
        self.assertIn(s.CAT_MID, fb)
        self.assertIn("a nawet w drugą stronę", fb)

    def test_sentence2_and_different_paths_borders(self):
        d = lambda lo, hi: dict(refused=False, range=[lo, hi], diff=(lo + hi) / 2)
        four = lambda lo, hi: {f"k{i}": d(lo, hi) for i in range(4)}
        ctrl_low = {"other neurons": s.CAT_LOW, "random direction": s.CAT_LOW}
        ctrl_mid = {"other neurons": s.CAT_LOW, "random direction": s.CAT_MID}

        # All 4 >= 0.15 + pair HALF + controls removed LOW + controls att_only LOW -> different_paths=True.
        r1 = s.judge_sentence2(four(0.15, 0.5), True, s.CAT_HALF, ctrl_low, ctrl_low)
        self.assertEqual((r1["verdict"], r1["different_paths"]), ("bardziej przy znacznikach", True))

        # Control att_only NOT LOW -> Plan 2 forbids 'różne drogi'!
        r2 = s.judge_sentence2(four(0.15, 0.5), True, s.CAT_HALF, ctrl_low, ctrl_mid)
        self.assertEqual((r2["verdict"], r2["different_paths"]), ("bardziej przy znacznikach", False))

        # One of 4 diffs misses 0.15 -> nierozstrzygnięte.
        mix = four(0.2, 0.5)
        mix["k3"] = d(0.14, 0.5)
        self.assertEqual(s.judge_sentence2(mix, True, s.CAT_HALF, ctrl_low, ctrl_low)["verdict"], s.CAT_UNKNOWN)

        # Podobnie & bardziej przy innych zmianach & precondition failure.
        self.assertEqual(s.judge_sentence2(four(-0.15, 0.15), True, s.CAT_HALF, ctrl_low, ctrl_low)["verdict"], "podobnie")
        self.assertEqual(s.judge_sentence2(four(-0.5, -0.15), True, s.CAT_LOW, ctrl_low, ctrl_low)["verdict"], "bardziej przy innych zmianach")
        self.assertEqual(s.judge_sentence2(four(0.2, 0.5), False, s.CAT_HALF, ctrl_low, ctrl_low)["verdict"], s.NO_SENTENCE_PRECOND)

    def test_l16h0_question_borders(self):
        p_ok = dict(mean=0.3, range=[0.01, 0.6])
        p_low_mean = dict(mean=0.29, range=[0.01, 0.6])
        p_zero_ci = dict(mean=0.5, range=[0.0, 0.9])
        r = lambda lo, hi: dict(refused=False, range=[lo, hi], share=(lo + hi) / 2)

        self.assertEqual(s.judge_l16h0_question(p_low_mean, {"a": r(0.0, 0.2), "b": r(0.0, 0.2)})["verdict"], s.NO_ANSWER_L16)
        self.assertEqual(s.judge_l16h0_question(p_zero_ci, {"a": r(0.0, 0.2), "b": r(0.0, 0.2)})["verdict"], s.NO_ANSWER_L16)
        self.assertEqual(s.judge_l16h0_question(p_ok, {"a": r(-0.1, 0.5), "b": r(0.0, 0.49)})["verdict"], "potwierdzone")
        self.assertEqual(s.judge_l16h0_question(p_ok, {"a": r(0.0, 0.2), "b": r(0.5, 0.8)})["verdict"], "niepotwierdzone")
        self.assertEqual(s.judge_l16h0_question(p_ok, {"a": r(0.0, 0.51), "b": r(0.0, 0.2)})["verdict"], s.CAT_UNKNOWN)
        self.assertEqual(
            s.judge_l16h0_question(p_ok, {"a": dict(refused=True, range=None), "b": r(0.0, 0.2)})["verdict"],
            s.CAT_UNKNOWN,
        )

    def test_report_runs_cleanly_on_valid_and_invalid_checks(self):
        _, chk, _, r = study(net(0, "tylko_przez_uwage"), text_seed=65030, control_seed=65031, n=12)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s.report(r, chk, CFG)
        self.assertIn("CHECKS OK", buf.getvalue())
        self.assertIn("DIAGNOSTYKA DRUGORZĘDNA #7", buf.getvalue())

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            s.report(r, chk | {"own pass differs from Batch": 1.0}, CFG)
        self.assertIn("NOT VALID", buf2.getvalue())
        self.assertIn("Nie wystawiono żadnych werdyktów", buf2.getvalue())
        self.assertNotIn("ZDANIE 1", buf2.getvalue())
        self.assertNotIn("ZDANIE 2", buf2.getvalue())
        self.assertNotIn("OSOBNE PYTANIE", buf2.getvalue())

    def test_strict_smol_attention_width_63_and_complete_margins(self):
        """SMOL profile requires exact (64, 63) attention shift matrices and full watch margins on every run."""
        n_texts = s.SMOL["texts"]
        exp_cols = s.expected_reader_cols(s.SMOL)
        self.assertEqual(exp_cols, 63)
        self.assertEqual(len(s.m_heads(s.SMOL, 63)), 63)
        with self.assertRaises(ValueError):
            s.m_heads(s.SMOL, 56)

        # Build a clean synthetic SMOL-shaped raw dict (zero real LLM, zero seed 31013)
        margin_keys = s.expected_margin_keys(s.SMOL)
        self.assertEqual(margin_keys, ["L16.H0 margin", "L17.H3 margin", "L18.H6 margin", "L18.H7 margin"])
        all_conds = [s.ZERO]
        for cname in s.all_change_names():
            all_conds.extend([cname, f"{cname} | held", f"{cname} | att_only"])
        r0, r1 = s.SMOL["readers"]
        all_conds.extend(f"{s.PAIR} | held L{l}" for l in range(r0, r1 + 1))
        all_conds.extend(f"{s.PAIR} | held slice {sn}" for sn in s.SMOL["partial_slices"])
        all_conds.extend([
            f"{s.PAIR} | held later",
            f"{s.PAIR} | held all_after",
            f"{s.PAIR} | held {s.SMOL['secondary_head']}",
            f"{s.PAIR} | att_only {s.SMOL['secondary_head']}",
        ])
        all_conds.extend(f"{s.PAIR} | held random_group {g}" for g in range(s.SMOL["random_head_groups"]))

        def _make_smol_out():
            base = {}
            for idx_c, cname in enumerate(all_conds):
                row = {
                    "lead": np.full(n_texts, 2.0 - 0.01 * (idx_c % 5), dtype=np.float64),
                    "to the first place": np.full((n_texts, 63), 0.1, dtype=np.float64),
                    "to marks own": np.full((n_texts, 63), 0.2, dtype=np.float64),
                }
                for mk in margin_keys:
                    row[mk] = np.full(n_texts, 1.0, dtype=np.float64)
                base[cname] = row
            return base

        clean_chk = {k: 0.0 for k in s.REQUIRED_CHECKS}
        meta_smol = dict(
            head_group_seed=s.HEAD_GROUP_SEED,
            model_heads=s.SMOL["heads"],
            random_head_groups=s.expected_random_head_groups(s.SMOL["heads"], s.SMOL, seed=s.HEAD_GROUP_SEED),
        )
        # Valid (64, 63) + all 4 margins -> passes
        out_ok = _make_smol_out()
        ev_ok = s.evaluate_run(out_ok, clean_chk, s.SMOL, meta=meta_smol, strict_conditions=True)
        self.assertTrue(ev_ok["valid"], ev_ok.get("why"))

        # (1) Substitute (64, 56) width in SMOL -> MUST fail judge & evaluate_run
        out_56 = _make_smol_out()
        out_56[s.PAIR]["to the first place"] = np.full((n_texts, 56), 0.1, dtype=np.float64)
        out_56[s.PAIR]["to marks own"] = np.full((n_texts, 56), 0.2, dtype=np.float64)
        with self.assertRaises(ValueError):
            s.judge(out_56, s.SMOL, meta=meta_smol, bootstrap_draws=50, strict_conditions=True)
        ev_56 = s.evaluate_run(out_56, clean_chk, s.SMOL, meta=meta_smol, strict_conditions=True)
        self.assertFalse(ev_56["valid"])
        self.assertFalse(ev_56["verdicts_emitted"])

        # (2) Drop L17.H3 margin in PAIR -> MUST fail judge & evaluate_run
        out_no_l17 = _make_smol_out()
        del out_no_l17[s.PAIR]["L17.H3 margin"]
        with self.assertRaises(ValueError):
            s.judge(out_no_l17, s.SMOL, meta=meta_smol, bootstrap_draws=50, strict_conditions=True)
        ev_no_l17 = s.evaluate_run(out_no_l17, clean_chk, s.SMOL, meta=meta_smol, strict_conditions=True)
        self.assertFalse(ev_no_l17["valid"])
        self.assertFalse(ev_no_l17["verdicts_emitted"])

        # (3) Drop BOTH attention matrices from "pair | held" -> MUST fail strict judge & evaluate_run
        out_no_held_att = _make_smol_out()
        del out_no_held_att[f"{s.PAIR} | held"]["to the first place"]
        del out_no_held_att[f"{s.PAIR} | held"]["to marks own"]
        with self.assertRaises(ValueError):
            s.judge(out_no_held_att, s.SMOL, meta=meta_smol, bootstrap_draws=50, strict_conditions=True)
        ev_no_held_att = s.evaluate_run(out_no_held_att, clean_chk, s.SMOL, meta=meta_smol, strict_conditions=True)
        self.assertFalse(ev_no_held_att["valid"])
        self.assertFalse(ev_no_held_att["verdicts_emitted"])

    def test_monotonic_timeout_enforced_after_last_block(self):
        """Single MAX_RUN_SECONDS monotonic clock guard must abort when exceeded during the final block."""
        self.assertEqual(s.MAX_RUN_SECONDS, 20 * 60)
        m = net(0, "tylko_przez_uwage")
        w = texts(65040, 4)
        cfg_2blk = dict(CFG, block=2)

        # Fake monotonic clock: stays within budget on every pre-put check, then jumps over MAX_RUN_SECONDS
        # right before the post-block stop() of the final block (block 2).
        t_now = [1000.0]
        saved_flags = []
        stop_calls = [0]

        def fake_clock():
            return t_now[0]

        stop_fn = s.make_runtime_stop(t_now[0], clock=fake_clock, peak=None, max_seconds=s.MAX_RUN_SECONDS)

        def tracked_stop():
            stop_calls[0] += 1
            stop_fn()

        def spy_save(out_, chk_, done, finalized=False, meta=None):
            saved_flags.append((done, finalized))
            # After block 1 completes (done == 2), push clock past budget only AFTER block 2's puts run:
            # simulate slow final block by advancing clock once the second block begins saving/finishing.
            if done == 2 and not finalized:
                # Let block 2's pre-put checks see 1199s, then trip on post-block check via tell()
                t_now[0] = 1000.0 + s.MAX_RUN_SECONDS - 1.0

        def spy_tell(msg):
            if msg == "texts 4/4":
                # Final block finished computation just past MAX_RUN_SECONDS
                t_now[0] = 1000.0 + s.MAX_RUN_SECONDS + 0.5

        with self.assertRaises(SystemExit) as cm:
            s.measure(
                m,
                w,
                cfg_2blk,
                control_seed=65041,
                tell=spy_tell,
                stop=tracked_stop,
                save=spy_save,
            )
        self.assertIn("time limit", str(cm.exception))
        # Must NEVER have emitted a finalized=True save after exceeding timeout on the last block
        self.assertFalse(any(fin for _, fin in saved_flags), saved_flags)
        self.assertGreater(stop_calls[0], 0)

    def test_forecast_uses_monotonic_clock_and_post_eval_stop_blocks_publish(self):
        """forecast() uses monotonic clock vs remaining budget, and post-evaluate_run timeout blocks os.replace."""
        m = net(0, "tylko_przez_uwage")
        w = texts(65042, 4)
        cfg_2blk = dict(CFG, block=2)
        ticks = iter([500.0, 502.5])
        est = s.forecast(m, w, cfg_2blk, clock=lambda: next(ticks))
        expected_blocks = -(-len(w) // cfg_2blk["block"])
        self.assertAlmostEqual(est, 2.5 * s.conditions(cfg_2blk) * expected_blocks, places=9)

        # Verify main() checks forecast against remaining monotonic budget AND checks stop() after evaluate_run
        # before publishing final JSON via os.replace (mocking measure + evaluate_run for fast deterministic test).
        import os
        import tempfile as _tf
        from unittest import mock

        with _tf.TemporaryDirectory() as td:
            old_cwd = os.getcwd()
            try:
                os.chdir(td)
                # Case A1: forecast <= max_seconds (6.0 <= 10.0) BUT forecast > remaining (~4.9) -> MUST abort before measure()
                # Discriminates `expected > remaining` from the weaker `expected > max_seconds`.
                trial_scale = s.conditions(CFG) * -(-32 // CFG["block"])
                dt_a1 = 6.0 / trial_scale
                ticks_a1 = iter([100.0, 105.0, 105.0 + dt_a1, 105.0 + dt_a1])

                with mock.patch.object(s, "measure") as m_meas:
                    with self.assertRaises(SystemExit) as cm_a:
                        s.main("trial", clock=lambda: next(ticks_a1), max_seconds=10.0)
                self.assertIn("too slow", str(cm_a.exception))
                m_meas.assert_not_called()
                self.assertFalse(Path("trial6.json").exists())

                # Case A2 (converse): forecast < remaining (4.0 < ~4.9) -> MUST proceed to measure()
                dt_a2 = 4.0 / trial_scale
                ticks_a2 = [150.0, 155.0, 155.0 + dt_a2, 155.0 + dt_a2]
                idx_a2 = [0]

                def clock_a2():
                    i = idx_a2[0]
                    idx_a2[0] = min(i + 1, len(ticks_a2) - 1)
                    return ticks_a2[i]

                ok_ev = dict(checks_ok=True, valid=True, verdicts_emitted=True, broken_checks={}, status="OK", why="", result={})
                with mock.patch.object(s, "measure", return_value=({}, {}, {})) as m_meas_ok, \
                     mock.patch.object(s, "evaluate_run", return_value=ok_ev):
                    s.main("trial", clock=clock_a2, max_seconds=10.0)
                m_meas_ok.assert_called_once()
                self.assertTrue(Path("trial6.json").exists())
                Path("trial6.json").unlink()

                # Case B: budget expires during evaluate_run -> post-eval stop() aborts BEFORE os.replace
                t_b = [200.0]

                def eval_that_trips(*_args, **_kwargs):
                    t_b[0] = 200.0 + s.MAX_RUN_SECONDS + 1.0
                    return dict(checks_ok=True, valid=True, verdicts_emitted=True, broken_checks={}, status="OK", why="", result={})

                with mock.patch.object(s, "forecast", return_value=1.0), \
                     mock.patch.object(s, "measure", return_value=({}, {}, {})), \
                     mock.patch.object(s, "evaluate_run", side_effect=eval_that_trips):
                    with self.assertRaises(SystemExit) as cm_b:
                        s.main("trial", clock=lambda: t_b[0])
                self.assertIn("time limit", str(cm_b.exception))
                self.assertFalse(Path("trial6.json").exists())
                self.assertFalse(Path("trial6.json.new").exists())

                # Case C: budget expires inside write() right before os.replace -> .new cleaned up, target unpublished
                t_c = [300.0]
                orig_safe = s.safe

                def safe_that_trips(obj):
                    t_c[0] = 300.0 + s.MAX_RUN_SECONDS + 1.0
                    return orig_safe(obj)

                with mock.patch.object(s, "forecast", return_value=1.0), \
                     mock.patch.object(s, "measure", return_value=({}, {}, {})), \
                     mock.patch.object(s, "evaluate_run", return_value=dict(checks_ok=True, valid=True, verdicts_emitted=True, broken_checks={}, status="OK", why="", result={})), \
                     mock.patch.object(s, "safe", side_effect=safe_that_trips):
                    with self.assertRaises(SystemExit) as cm_c:
                        s.main("trial", clock=lambda: t_c[0])
                self.assertIn("time limit", str(cm_c.exception))
                self.assertFalse(Path("trial6.json").exists())
                self.assertFalse(Path("trial6.json.new").exists())
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
