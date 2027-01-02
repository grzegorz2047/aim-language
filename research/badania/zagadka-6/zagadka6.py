"""Zagadka 6: czy znaczniki psują kopiowanie przez to, gdzie patrzą głowice.
Plan: research/badania/zagadka-6/PLAN.md (Plan 2, 2.01.2027) + DODATEK_PLAN2.md.
Needs netdbg (6f23b2c) and zagadka.py of the earlier trials.

HARD SAFETY:
- REAL_SMOL_SEED = 31013 is an unexecuted constant reserved solely for the future
  approved real SmolLM2-135M run (gated behind --run-real-smollm2-approved).
- measure() refuses control_seed == 31013 unless allow_real_seed=True is passed explicitly.
"""
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE / "ref" / "research" / "debugger",
    _HERE / "ref" / "research" / "badania" / "zagadka-5" / "skrypty",
    Path("research/debugger").resolve(),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import zagadka as z
from netdbg.model import Piece, parse_piece, scale, silu
from zagadka import build, places, safe

# Reserved constant for the future approved real-model run ONLY (never consumed in tests/trials).
REAL_SMOL_SEED = 31013
TRIAL_CONTROL_SEED = 61001

# Shared paired document bootstrap & head-group control seeds (strictly distinct from 31013).
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 60601
BOOTSTRAP_QUANTILES = (2.5, 97.5)
BOOTSTRAP_METHOD = "linear"
BOOTSTRAP_GENERATOR = "PCG64"
HEAD_GROUP_SEED = 60602
EPS_DENOM = 1e-12
MAX_RUN_SECONDS = 20 * 60
MAX_MEMORY_BYTES = 6_000_000_000

TEXTS, EXACT, DRAWN, MARK, LIKE = 64, 1e-4, 8, 0.1, 0.2

CLEAN = "with the note"
ZERO = "without the note"
PAIR = "pair"
MORE = "pair times 1.5"
KINDS = {
    "other neurons": lambda d: f"other neurons {d}",
    "random direction": lambda d: f"random direction {d}",
}
MAIN_CHANGES = (CLEAN, PAIR, MORE)

# Exact Plan 2 labels and sentences (research/badania/zagadka-6/PLAN.md — UNCHANGED).
CAT_HALF = "co najmniej połowa"
CAT_MID = "od 15% do połowy"
CAT_LOW = "najwyżej 15%"
CAT_UNKNOWN = "nierozstrzygnięte"
SUFFIX_OPPOSITE = ", a nawet w drugą stronę"
NO_SENTENCE_PRECOND = "brak zdania (warunek wstępny niespełniony)"
NO_ANSWER_L16 = "brak odpowiedzi (warunek wstępny niespełniony)"

SENTENCE1_TABLE = {
    (CAT_HALF, CAT_HALF): (
        "zmiana patrzenia w warstwach 3–9 jest potrzebna do co najmniej połowy szkody "
        "i sama daje co najmniej połowę"
    ),
    (CAT_HALF, CAT_LOW): (
        "zmiana patrzenia jest potrzebna, ale szkodzi dopiero razem z tym, co zapisały znaczniki"
    ),
    (CAT_LOW, CAT_HALF): (
        "zmiana patrzenia wystarcza, ale znaczniki szkodzą też bez niej"
    ),
    (CAT_LOW, CAT_LOW): (
        "gdy reszta sieci działa swobodnie, zmiana patrzenia w warstwach 3–9 "
        "ani nie jest potrzebna, ani sama nie szkodzi bardziej niż w 15%"
    ),
}

SMOL = dict(
    texts=TEXTS,
    heads=9,
    block=32,
    layer=2,
    pair=(3, 8),
    neurons=(90, 430),
    readers=(3, 9),
    partial_slices={"L3..L5": (3, 5), "L6..L9": (6, 9)},
    later=(10, 15),
    all_after=(3, 29),
    watch=dict(previous=("L16.H0",), after=("L17.H3", "L18.H6", "L18.H7")),
    secondary_head="L16.H0",
    random_head_groups=8,
    random_head_pool=(3, 29),
    random_head_size=63,
    random_head_exclude=("L16.H0", "L13.H2"),
)

LIMITS = {
    "two neurons and the others do not add up": 1e-3,
    "the state without the note is not as computed": 1e-3,
    "the state did not change as asked": 1e-3,
    "a control has another length": 1e-3,
    "own pass differs from Batch": 1e-3,
    "writing the same again changes something": 1e-3,
    "the answer and the note together give other log odds than the usual run": 0.02,
    "the same for one word": 0.2,
    "values that are not finite": 0.0,
    "attention looks forward": 0.0,
    "zero with own attention differs": 0.0,
    "pair with own attention differs": 0.0,
    "control with own attention differs": 0.0,
    "att_only changed state after layer": 0.0,
    "unheld layer attention was not recomputed": 0.0,
    "held head set differs from plan": 0.0,
    "held attention differs from recomputed zero": 1e-5,
    "att_only attention differs from recomputed free": 1e-5,
    "att_only equals zero attention": 0.0,
    "differs from Net.run(hold)": 1e-4,
    "attention row sums differ from 1": 1e-4,
    "the first place differs between texts": 1e-4,
    "the first place changed": 1e-4,
}
REQUIRED_CHECKS = tuple(LIMITS.keys())


def run_att(
    net,
    clean,
    heads=None,
    blocks=None,
    hold_att=None,
    start=None,
    x=None,
    see=None,
    hide=(),
    applied_holds=None,
):
    """Forward pass substituting post-softmax attention weights a[:, h, :, :] BEFORE a @ v,
    while v is always computed freshly from the live residual x (with proper GQA group mapping).

    hold_att: {layer: {head_idx: ndarray[n, T, T]}} or {layer: ndarray[n, heads, T, T]}.
    heads, blocks: {layer: f} mutating head writes w or MLP writes y in place.
    see(l, x, a_fresh, a_used, w): observer receiving both fresh and used attention weights.
    applied_holds: optional list receiving every (layer, head) actually substituted at assignment time.
    """
    heads, blocks, hold_att = heads or {}, blocks or {}, hold_att or {}
    first = min([*heads, *blocks, *hold_att, *(l for l, _ in hide)], default=0) if start is None else start
    x = clean.resid[first].copy() if x is None else x.copy()
    for l in range(first, net.c.layers):
        a_fresh, v = net.attention(l, x, [h for k, h in hide if k == l])
        if l in hold_att:
            spec = hold_att[l]
            a_used = a_fresh.copy()
            if isinstance(spec, dict):
                for h, pat in spec.items():
                    a_used[:, h] = pat
                    if applied_holds is not None:
                        applied_holds.append((int(l), int(h)))
            else:
                a_used[:] = spec
                if applied_holds is not None:
                    applied_holds.extend((int(l), int(h)) for h in range(a_used.shape[1]))
        else:
            a_used = a_fresh
        w = np.matmul(a_used, v)
        if l in heads:
            heads[l](w, a_used, v)
        if see:
            see(l, x, a_fresh, a_used, w)
        x = x + net.b.join(l, w)
        y = net.b.mlp(l, x)
        if l in blocks:
            blocks[l](y)
        x = x + y
    return x


def recompute_attention(net, rows, layer, pair_heads, change=None, max_layer=None):
    """Independent forward pass from m.emb[rows] (no reuse of clean or cached attention arrays).
    Returns {l: a[n, heads, T, T]} for l in range(layer + 1, max_layer + 1).
    Used for anti-swap calculation checks so an array is never compared against its own copy.
    """
    end_l = net.c.layers - 1 if max_layer is None else max_layer
    x = net.m.emb[np.asarray(rows)].copy()
    att = {}
    for l in range(end_l + 1):
        a, v = net.attention(l, x)
        if l > layer:
            att[l] = a.copy()
        w = np.matmul(a, v)
        if l == layer:
            for h in pair_heads:
                w[:, h, 1:] = 0
        x = x + net.b.join(l, w)
        y = net.b.mlp(l, x)
        if l == layer and change is not None:
            y = y.copy()
            y[:, 1:] = y[:, 1:] + change[:, 1:]
        x = x + y
    return att


def sample_random_head_groups(m_cfg, cfg, seed=HEAD_GROUP_SEED):
    """Sample random head-group controls from random_head_pool excluding random_head_exclude."""
    n_heads = int(m_cfg.heads) if hasattr(m_cfg, "heads") else int(m_cfg)
    n_groups = int(cfg.get("random_head_groups", 0))
    if n_groups <= 0:
        return []
    if seed == REAL_SMOL_SEED:
        raise ValueError("HEAD_GROUP_SEED must never equal REAL_SMOL_SEED (31013)")
    lo, hi = cfg["random_head_pool"]
    excl = set(cfg.get("random_head_exclude", ()))
    pool = [
        (l, h)
        for l in range(lo, hi + 1)
        for h in range(n_heads)
        if f"L{l}.H{h}" not in excl
    ]
    size = int(cfg["random_head_size"])
    if size > len(pool):
        raise ValueError(f"random_head_size {size} exceeds pool size {len(pool)}")
    rng = np.random.Generator(np.random.PCG64(seed))
    groups = []
    for _ in range(n_groups):
        idx = rng.choice(len(pool), size=size, replace=False)
        idx.sort()
        groups.append([pool[int(i)] for i in idx])
    return groups


def expected_random_head_groups(n_heads, cfg, seed=HEAD_GROUP_SEED):
    """Deterministic expected list-of-lists of head names for random_head_groups verification."""
    return [[f"L{l}.H{h}" for l, h in g] for g in sample_random_head_groups(int(n_heads), cfg, seed=seed)]


def _group_to_hold(att_map, heads_list):
    hold = {}
    for l, h in heads_list:
        hold.setdefault(l, {})[h] = att_map[l][:, h]
    return hold


def _range_to_hold(att_map, lo, hi):
    return {l: att_map[l] for l in range(lo, hi + 1)}


def _plan_from_range(lo, hi, n_heads):
    return frozenset((int(l), int(h)) for l in range(lo, hi + 1) for h in range(n_heads))


def _plan_from_heads(heads_list):
    return frozenset((int(l), int(h)) for l, h in heads_list)


def _plan_to_net_run_dict(expected_plan, att_source):
    return {Piece("H", l, h): att_source[l][:, h] for l, h in sorted(expected_plan)}


def _hold_to_net_run_dict(hold_att, n_heads):
    out = {}
    for l, spec in hold_att.items():
        if isinstance(spec, dict):
            for h, pat in spec.items():
                out[Piece("H", l, h)] = pat
        else:
            for h in range(n_heads):
                out[Piece("H", l, h)] = spec[:, h]
    return out


def _select_hold_att(cond_name, mode, zero_att, free_att, a, b):
    """Hookable helper returning the attention hold dict for (cond_name, mode).
    Separated so negative anti-swap tests can inject text-swap or condition-swap faults cleanly.
    """
    if mode in ("held", "held_later", "held_all_after"):
        return _range_to_hold(zero_att, a, b)
    if mode == "att_only":
        return _range_to_hold(free_att, a, b)
    if mode == "held_sec":
        return {a: {b: zero_att[a][:, b]}}
    if mode == "att_only_sec":
        return {a: {b: free_att[a][:, b]}}
    raise ValueError(f"unknown mode {mode!r}")


def all_change_names():
    return [
        CLEAN,
        PAIR,
        MORE,
        *(KINDS[k](d) for k in KINDS for d in range(DRAWN)),
    ]


def measure(
    m,
    words,
    cfg,
    control_seed=TRIAL_CONTROL_SEED,
    head_group_seed=HEAD_GROUP_SEED,
    allow_real_seed=False,
    tell=print,
    stop=lambda: None,
    save=lambda *_, **__: None,
):
    """Run all Plan 2 + DODATEK_PLAN2 conditions and calculation checks.
    Returns (out, chk, meta).
    """
    if control_seed == REAL_SMOL_SEED and not allow_real_seed:
        raise ValueError(
            "Refusing to consume REAL_SMOL_SEED (31013) without allow_real_seed=True"
        )
    if head_group_seed == REAL_SMOL_SEED:
        raise ValueError("head_group_seed must never equal REAL_SMOL_SEED (31013)")

    net = z.Net(m)
    P = lambda s: parse_piece(s, m.cfg)
    half = words.shape[1]
    layer = cfg["layer"]
    r0, r1 = cfg["readers"]
    l0, l1 = cfg["later"]
    a0, a1 = cfg["all_after"]
    sec_piece = P(cfg["secondary_head"])
    n_all = len(words)
    L = m.layers[layer]
    ix_neurons = list(cfg["neurons"])
    others = np.setdiff1d(np.arange(m.cfg.neurons), ix_neurons)
    random_groups = sample_random_head_groups(m.cfg, cfg, seed=head_group_seed)

    out, chk = {}, {}
    worst = lambda name, v: chk.__setitem__(name, float(np.maximum(chk.get(name, 0.0), v)))
    apart = lambda x, y: float(abs(x - y).max() / max(float(abs(y).max()), 1e-30))
    length = lambda x: np.linalg.norm(np.asarray(x, float), axis=-1)

    def words_apart(x, y):
        size = length(y[:, 1:])
        return float(
            (length(x[:, 1:].astype(float) - y[:, 1:]) / np.maximum(size, np.median(size) + 1e-30)).max()
        )

    far = lambda x, y: float(np.maximum(apart(x[:, 0], y[:, 0]), words_apart(x, y)))
    keep = lambda name, which, **v: [
        out.setdefault(name, {})
        .setdefault(k, np.full((n_all, *np.shape(x)[1:]), np.nan))
        .__setitem__(which, x)
        for k, x in v.items()
    ]

    def active(x, which_n):
        y = x * scale(x, m.cfg.eps)[..., None] * L.n2
        return silu(y @ L.gate[which_n].T) * (y @ L.up[which_n].T)

    def rows_of(which):
        return build(words, np.zeros((n_all, 1), int))[which]

    def note_of(clean):
        x = net.b.join(
            layer,
            np.where(
                np.isin(np.arange(m.cfg.heads), cfg["pair"])[None, :, None, None],
                clean.z[layer],
                0,
            ),
        )
        x[:, 0] = 0
        return x

    blocks = [np.arange(k, min(k + cfg["block"], n_all)) for k in range(0, n_all, cfg["block"])]
    T, width, down = 2 * half + 1, m.cfg.width, L.down.T
    upper_mask = ~np.tri(T, dtype=bool)

    # Round 1: compute per-text MLP reactions and note vectors (exact zagadka5 conventions).
    act = np.zeros((n_all, T, 2), np.float32)
    whole = np.zeros((n_all, T, width), np.float32)
    note_all = np.zeros((n_all, T, width), np.float32)
    note_size = np.zeros((n_all, T))
    ref = None
    for which in blocks:
        stop()
        clean = net.b.clean(rows_of(which))
        note = note_of(clean)
        mid1, y1 = clean.mid[layer], clean.mlp[layer]
        mid0 = mid1 - note
        y0 = net.b.mlp(layer, mid0)
        for x_, y_ in ((mid0, y0), (mid1, y1)):
            worst(
                "two neurons and the others do not add up",
                words_apart(active(x_, ix_neurons) @ down[ix_neurons] + active(x_, others) @ down[others], y_),
            )
        act[which] = active(mid1, ix_neurons) - active(mid0, ix_neurons)
        whole[which] = y1 - y0
        note_all[which] = note
        note_size[which] = length(note)
        if ref is None:
            ref = y1[0, 0].astype(float).copy()
        worst("the first place differs between texts", apart(y1[:, 0], np.broadcast_to(ref, y1[:, 0].shape)))
        del clean, note, mid1, mid0, y1, y0

    act[:, 0] = whole[:, 0] = note_all[:, 0] = 0
    along = lambda x: x @ ref / (ref @ ref)
    tell("changes ready")

    first = act[..., :1] * down[ix_neurons[0]]
    second = act[..., 1:] * down[ix_neurons[1]]
    pair = first + second
    size = length(pair)
    mark = along(pair)
    sign = np.where(mark < 0, -1.0, 1.0)
    unit = lambda x: x / np.maximum(length(x)[..., None], 1e-30)

    # Plan 2 changes: dopisek (= whole + note), para, para x 1.5, and 16 freshly drawn controls.
    changes = {
        CLEAN: (whole + note_all).astype(np.float32),
        PAIR: pair.astype(np.float32),
        MORE: (1.5 * pair).astype(np.float32),
    }

    usual = unit(pair.sum((0, 1))[None])[0]
    like = lambda v: max(float(abs(v @ ref) / np.linalg.norm(ref)), float(abs(v @ usual)))
    part = act.sum((0, 1)) * length(down[ix_neurons])
    picked = {k: [] for k in KINDS}
    order = np.random.Generator(np.random.PCG64([control_seed, 0])).permutation(
        others[length(down[others]) > 0]
    )
    mixes = (
        unit((part[:1, None] * unit(down[i])[None] + part[1:, None] * unit(down[j])[None]))[0]
        for i, j in zip(order[::2], order[1::2])
    )
    randoms = (
        unit(np.random.Generator(np.random.PCG64([control_seed, 1, d])).standard_normal(width)[None])[0]
        for d in range(1000)
    )
    for kind, source in zip(KINDS, (mixes, randoms)):
        for v in source:
            if len(picked[kind]) < DRAWN and like(v) < LIKE:
                changes[KINDS[kind](len(picked[kind]))] = (v * (size * sign)[..., None]).astype(np.float32)
                picked[kind].append(like(v))
        if len(picked[kind]) < DRAWN:
            raise SystemExit("too few directions unlike the mark")

    for name, x_chg in changes.items():
        x_chg[:, 0] = 0
        if name.startswith(tuple(KINDS)):
            worst(
                "a control has another length",
                float((abs(length(x_chg) - size)[:, 1:] / np.maximum(size[:, 1:], 1e-6 * np.linalg.norm(ref))).max()),
            )

    marked = mark >= MARK
    assert not marked[:, 0].any()
    keep(
        "marks",
        np.arange(n_all),
        pair=mark[:, 1:],
        whole=along(whole)[:, 1:],
        length=size[:, 1:] / np.linalg.norm(ref),
        first=along(first)[:, 1:],
        note=note_size[:, 1:],
    )
    out["likeness"] = {k: np.tile(v, (n_all, 1)) for k, v in picked.items()}
    meta = dict(
        random_head_groups=[[f"L{l}.H{h}" for l, h in g] for g in random_groups],
        head_group_seed=int(head_group_seed) if random_groups else None,
        control_seed=int(control_seed),
        model_heads=int(m.cfg.heads),
        model_layers=int(m.cfg.layers),
        expected_texts=int(n_all),
    )

    # Round 2: run every condition with attention-holding and full calculation checks.
    for b_idx, which in enumerate(blocks):
        row = np.arange(len(which))[:, None]
        rows = rows_of(which)
        at, target = places(rows, half)
        assert np.array_equal(target, words[which][:, 1:])
        clean = net.b.clean(rows)
        note = note_of(clean)
        seen = {}
        zero_att = {}

        def zero_pair_heads(w, a, v):
            for h in cfg["pair"]:
                w[:, h, 1:] = 0

        def put(
            name,
            change=None,
            hold_att=None,
            expected_hold_plan=None,
            record_att=None,
            check_held_against=None,
            check_diff_from_zero=None,
            is_att_only=False,
            plain_clean=False,
        ):
            stop()
            got, state = {}, {}
            to_first, to_marks = [], []
            att_out = {} if record_att is not None else None
            hold_att = hold_att or {}
            expected_plan = frozenset() if expected_hold_plan is None else frozenset(expected_hold_plan)
            applied_holds = []
            declared_holds = set()
            for l_k, spec in hold_att.items():
                if isinstance(spec, dict):
                    for h_k in spec:
                        declared_holds.add((int(l_k), int(h_k)))
                else:
                    for h_k in range(m.cfg.heads):
                        declared_holds.add((int(l_k), int(h_k)))

            def copy_mlp(y):
                state["mlp"] = y.copy()

            def write_mlp(y):
                y[:, 1:] = (seen[ZERO]["mlp"] + change)[:, 1:]

            how = {}
            if plain_clean:
                how["start"] = layer
                how["blocks"] = {layer: copy_mlp}
            else:
                how["heads"] = {layer: zero_pair_heads}
                how["blocks"] = {layer: copy_mlp if change is None else write_mlp}
            if hold_att:
                how["hold_att"] = hold_att

            def see(l, x, a_fresh, a_used, w):
                if l == layer:
                    state["before"] = x + net.b.join(l, w)
                if l == layer + 1:
                    state["next"] = x.copy()
                # Check attention row sums == 1 and strict causality on every layer >= layer + 1.
                if l > layer:
                    worst("attention row sums differ from 1", float(abs(a_used.sum(-1) - 1.0).max()))
                    worst("attention looks forward", float(abs(a_used[..., upper_mask]).max()))
                    # Verify every head NOT in expected_plan recomputes fresh attention (independent of hold_att keys!).
                    for h_idx in range(m.cfg.heads):
                        if (l, h_idx) not in expected_plan:
                            worst(
                                "unheld layer attention was not recomputed",
                                float(abs(a_used[:, h_idx] - a_fresh[:, h_idx]).max()),
                            )
                    # Anti-swap checks against expected_plan (not trusting hold_att keys!).
                    expected_at_l = [h for l_e, h in expected_plan if l_e == l]
                    if check_held_against is not None and expected_at_l:
                        key_name = (
                            "att_only attention differs from recomputed free"
                            if is_att_only
                            else "held attention differs from recomputed zero"
                        )
                        if l not in check_held_against:
                            worst(key_name, 1.0)
                        else:
                            for h_idx in expected_at_l:
                                worst(key_name, float(abs(a_used[:, h_idx] - check_held_against[l][:, h_idx]).max()))
                    if check_diff_from_zero is not None and expected_at_l and l in check_diff_from_zero:
                        d_max = max(
                            float(abs(a_used[:, h_idx] - check_diff_from_zero[l][:, h_idx]).max())
                            for h_idx in expected_at_l
                        )
                        state["att_diff_zero"] = max(state.get("att_diff_zero", 0.0), d_max)
                    if record_att is not None and l in record_att:
                        att_out[l] = a_used.copy()
                if r0 <= l <= r1:
                    q = a_used[row, :, at]
                    to_first.append(q[..., 0].mean(1))
                    to_marks.append(np.einsum("nqht,nt->nh", q, marked[which]) / q.shape[1])
                for kind, q_idx in (("previous", at - 1), ("after", at - half + 1)):
                    for h_p in map(P, cfg["watch"][kind]):
                        if h_p.layer == l:
                            got[f"{h_p} margin"] = (
                                np.log(np.maximum(a_used[row, h_p.index, at, q_idx], 1e-30))
                                - np.log(np.maximum(a_used[row, h_p.index, at, 0], 1e-30))
                            ).mean(1)

            x_out = run_att(net, clean, see=see, applied_holds=applied_holds, **how)
            lead, hit = net.score(x_out, at, target)

            # Independent check that the (layer, head) pairs ACTUALLY substituted inside run_att()
            # (logged at assignment time, not derived from hold_att in see()) match expected_plan exactly.
            no_dup_holds = len(applied_holds) == len(set(applied_holds))
            plan_ok = no_dup_holds and (frozenset(applied_holds) == expected_plan) and (declared_holds == expected_plan)
            worst("held head set differs from plan", 0.0 if plan_ok else 1.0)

            if check_diff_from_zero is not None:
                # att_only must actually differ from zero attention.
                worst("att_only equals zero attention", 0.0 if state.get("att_diff_zero", 0.0) > 1e-7 else 1.0)

            if change is not None:
                old = seen[ZERO]["next"]
                err = length(state["next"][:, 1:].astype(float) - old[:, 1:] - change[:, 1:])
                least = np.maximum(
                    length(change[:, 1:]).max(1, keepdims=True),
                    np.maximum(
                        1e-3 * np.median(length(old[:, 1:])),
                        1e-4 * length(old[:, 1:]).max(1, keepdims=True),
                    ),
                )
                worst("the state did not change as asked", float((err / least).max()))
                worst("the first place changed", apart(state["next"][:, 0], old[:, 0]))
            elif is_att_only:
                worst("att_only changed state after layer", float(abs(state["next"] - seen[ZERO]["next"]).max()))

            if name:
                keep(
                    name,
                    which,
                    lead=lead.mean(1),
                    hit=hit.mean(1),
                    **{
                        "by word": lead,
                        "to the first place": np.concatenate(to_first, 1),
                        "to marks own": np.concatenate(to_marks, 1),
                    },
                    **got,
                )
            return x_out, state, lead, att_out

        # Baseline clean & zero passes.
        x_clean_ref, seen["clean_ref"], lead_clean_ref, _ = put(None, plain_clean=True)
        worst("own pass differs from Batch", far(x_clean_ref, clean.last))

        all_record_layers = set(range(layer + 1, m.cfg.layers))
        x_zero, seen[ZERO], _, zero_att = put(ZERO, record_att=all_record_layers)
        worst("the state without the note is not as computed", words_apart(seen[ZERO]["before"], clean.mid[layer] - note))

        # Independent recomputation of ZERO attention across ALL post-change layers
        # (covers L3..L9, later, all_after, secondary_head #7, and random head groups).
        zero_att_recomp = recompute_attention(net, rows, layer, cfg["pair"], change=None, max_layer=m.cfg.layers - 1)

        # Replay & consistency checks from Plan 2 & Trial 5.
        x_zero_again, _, _, _ = put(None, change=np.zeros_like(note))
        worst("writing the same again changes something", far(x_zero_again, x_zero))

        readers_plan = _plan_from_range(r0, r1, m.cfg.heads)
        x_zero_self_hold, _, _, _ = put(
            None,
            hold_att=_range_to_hold(zero_att, r0, r1),
            expected_hold_plan=readers_plan,
            check_held_against=zero_att_recomp,
        )
        worst("zero with own attention differs", float(abs(x_zero_self_hold - x_zero).max()))

        # Independent Net.run(off=..., hold=...) cross-check built directly from expected_plan + recomputed attention
        # (never trusting hold_att returned by _select_hold_att!).
        def net_run_crosscheck(change_vec, expected_plan, att_recomp_source):
            off = {}
            for h in cfg["pair"]:
                zh = clean.z[layer][:, h].copy()
                zh[:, 1:] = 0
                off[Piece("H", layer, h)] = zh
            if change_vec is not None:
                ym = seen[ZERO]["mlp"].copy()
                ym[:, 1:] = (seen[ZERO]["mlp"] + change_vec)[:, 1:]
                off[Piece("MLP", layer)] = ym
            return net.run(clean, off=off, hold=_plan_to_net_run_dict(expected_plan, att_recomp_source))

        # Run all 19 main changes in 3 modes: free, held, att_only.
        # Every single one of the 19/19 conditions gets independent attention recomputation!
        pair_free_att = None
        pair_free_att_recomp = None
        record_free_layers = set(range(r0, r1 + 1)) | {sec_piece.layer}
        verify_net_run_set = {CLEAN, PAIR, KINDS["other neurons"](0)}

        for cname in all_change_names():
            chg = changes[cname][which]
            rec_layers = record_free_layers if cname == PAIR else set(range(r0, r1 + 1))
            x_free, _, lead_free, free_att = put(cname, change=chg, record_att=rec_layers)

            if cname == CLEAN:
                off_lead = lead_free - lead_clean_ref
                worst(
                    "the answer and the note together give other log odds than the usual run",
                    float(abs(off_lead.mean(1)).max()),
                )
                worst("the same for one word", float(abs(off_lead).max()))

            if cname == PAIR:
                pair_free_att = free_att
                x_pair_self, _, _, _ = put(
                    None,
                    change=chg,
                    hold_att=_range_to_hold(free_att, r0, r1),
                    expected_hold_plan=readers_plan,
                )
                worst("pair with own attention differs", float(abs(x_pair_self - x_free).max()))
            elif cname == KINDS["other neurons"](0):
                x_ctrl_self, _, _, _ = put(
                    None,
                    change=chg,
                    hold_att=_range_to_hold(free_att, r0, r1),
                    expected_hold_plan=readers_plan,
                )
                worst("control with own attention differs", float(abs(x_ctrl_self - x_free).max()))

            # Mode 2: uwaga zatrzymana (change present, L3..L9 attention from ZERO).
            hold_zero = _select_hold_att(cname, "held", zero_att, free_att, r0, r1)
            x_held, _, _, _ = put(
                f"{cname} | held",
                change=chg,
                hold_att=hold_zero,
                expected_hold_plan=readers_plan,
                check_held_against=zero_att_recomp,
            )

            # Mode 3: sama uwaga (no change, L3..L9 attention from FREE run of this change).
            # Independently recompute attention from m.emb[rows] for ALL 19/19 changes.
            recomp_max_l = max(r1, sec_piece.layer) if cname == PAIR else r1
            free_att_recomp = recompute_attention(net, rows, layer, cfg["pair"], change=chg, max_layer=recomp_max_l)
            if cname == PAIR:
                pair_free_att_recomp = free_att_recomp
            hold_free = _select_hold_att(cname, "att_only", zero_att, free_att, r0, r1)
            x_att_only, _, _, _ = put(
                f"{cname} | att_only",
                change=None,
                hold_att=hold_free,
                expected_hold_plan=readers_plan,
                check_held_against=free_att_recomp,
                check_diff_from_zero=zero_att_recomp,
                is_att_only=True,
            )

            # Cross-check held and att_only against Trial 1's older Net.run(hold=...) using independent plans & sources.
            if b_idx == 0 and cname in verify_net_run_set:
                worst("differs from Net.run(hold)", far(x_held, net_run_crosscheck(chg, readers_plan, zero_att_recomp)))
                worst(
                    "differs from Net.run(hold)",
                    far(x_att_only, net_run_crosscheck(None, readers_plan, free_att_recomp)),
                )

        # Opis obok runs on PAIR: single layers, partial slices, later layers, all_after.
        pair_chg = changes[PAIR][which]
        for l_single in range(r0, r1 + 1):
            put(
                f"{PAIR} | held L{l_single}",
                change=pair_chg,
                hold_att={l_single: zero_att[l_single]},
                expected_hold_plan=_plan_from_range(l_single, l_single, m.cfg.heads),
                check_held_against=zero_att_recomp,
            )

        for slice_name, (s0, s1) in cfg.get("partial_slices", {}).items():
            put(
                f"{PAIR} | held slice {slice_name}",
                change=pair_chg,
                hold_att=_range_to_hold(zero_att, s0, s1),
                expected_hold_plan=_plan_from_range(s0, s1, m.cfg.heads),
                check_held_against=zero_att_recomp,
            )

        put(
            f"{PAIR} | held later",
            change=pair_chg,
            hold_att=_select_hold_att(PAIR, "held_later", zero_att, pair_free_att, l0, l1),
            expected_hold_plan=_plan_from_range(l0, l1, m.cfg.heads),
            check_held_against=zero_att_recomp,
        )
        put(
            f"{PAIR} | held all_after",
            change=pair_chg,
            hold_att=_select_hold_att(PAIR, "held_all_after", zero_att, pair_free_att, a0, a1),
            expected_hold_plan=_plan_from_range(a0, a1, m.cfg.heads),
            check_held_against=zero_att_recomp,
        )

        # Secondary #7 (B.7) diagnostic: attention-only holding on secondary_head (L16.H0) while V updates freely.
        sec_plan = frozenset([(int(sec_piece.layer), int(sec_piece.index))])
        sec_hold_zero = _select_hold_att(PAIR, "held_sec", zero_att, pair_free_att, sec_piece.layer, sec_piece.index)
        sec_hold_pair = _select_hold_att(PAIR, "att_only_sec", zero_att, pair_free_att, sec_piece.layer, sec_piece.index)
        x_sec_held, _, _, _ = put(
            f"{PAIR} | held {sec_piece}",
            change=pair_chg,
            hold_att=sec_hold_zero,
            expected_hold_plan=sec_plan,
            check_held_against=zero_att_recomp,
        )
        x_sec_att_only, _, _, _ = put(
            f"{PAIR} | att_only {sec_piece}",
            change=None,
            hold_att=sec_hold_pair,
            expected_hold_plan=sec_plan,
            check_held_against=pair_free_att_recomp,
            is_att_only=True,
        )
        if b_idx == 0:
            worst("differs from Net.run(hold)", far(x_sec_held, net_run_crosscheck(pair_chg, sec_plan, zero_att_recomp)))
            worst(
                "differs from Net.run(hold)",
                far(x_sec_att_only, net_run_crosscheck(None, sec_plan, pair_free_att_recomp)),
            )

        # Random head-group controls (e.g. 8 groups of 63 heads from L3..L29 \ {L16.H0, L13.H2}).
        for g_idx, g_heads in enumerate(random_groups):
            put(
                f"{PAIR} | held random_group {g_idx}",
                change=pair_chg,
                hold_att=_group_to_hold(zero_att, g_heads),
                expected_hold_plan=_plan_from_heads(g_heads),
                check_held_against=zero_att_recomp,
            )

        tell(f"texts {which[-1] + 1}/{n_all}")
        del clean, note, x_clean_ref, x_zero, seen, zero_att, zero_att_recomp, pair_free_att, pair_free_att_recomp
        stop()
        save(out, chk, int(which[-1]) + 1, finalized=False, meta=meta)

    stop()
    worst(
        "values that are not finite",
        float(sum(int((~np.isfinite(v)).sum()) for x in out.values() for v in x.values())),
    )
    save(out, chk, n_all, finalized=True, meta=meta)
    return out, chk, meta


def broken(chk):
    """Return failing OR missing mandatory checks. Rejects negative check values and empty/partial dicts."""
    if not isinstance(chk, dict):
        return ["<checks_missing>"]
    bad = []
    for k in REQUIRED_CHECKS:
        if k not in chk:
            bad.append(f"missing:{k}")
        else:
            v = chk[k]
            if (
                v is None
                or isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or not (0.0 <= v <= LIMITS[k])
            ):
                bad.append(k)
    for k, v in chk.items():
        if k not in LIMITS:
            if (
                v is None
                or isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or not (0.0 <= v <= EXACT)
            ):
                bad.append(k)
    return bad


# ---- Shared Paired Document Bootstrap & Refusal on Non-Positive Denominator ----

def bootstrap_indices(n, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    if seed == REAL_SMOL_SEED:
        raise ValueError("bootstrap_seed must never equal REAL_SMOL_SEED (31013)")
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, n, size=(draws, n))


def boot_mean(x, ix):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("non-finite values in boot_mean")
    draws = x[ix].mean(1)
    ci = [float(q) for q in np.percentile(draws, BOOTSTRAP_QUANTILES, method=BOOTSTRAP_METHOD)]
    return dict(mean=float(x.mean()), range=ci, texts_up=int((x > 0).sum()))


def boot_ratio(num, den, ix, eps=EPS_DENOM):
    """Paired bootstrap ratio mean(num) / mean(den) using shared document indices ix.
    EXPLICIT REFUSAL: if full-sample mean(den) <= eps OR ANY bootstrap draw has mean(den) <= eps,
    refuse division cleanly without dividing by <= eps or dropping draws.
    Returns (summary_dict, ratio_draws_or_None).
    """
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    if not (np.isfinite(num).all() and np.isfinite(den).all()):
        raise ValueError("non-finite values in boot_ratio")
    num_mean = float(num.mean())
    den_mean = float(den.mean())
    num_b = num[ix].mean(1)
    den_b = den[ix].mean(1)
    den_boot_min = float(den_b.min())
    bad_draws = int((den_b <= eps).sum())
    if den_mean <= eps or bad_draws > 0:
        reason = (
            f"non-positive denominator: full_mean={den_mean:.6g}, "
            f"min_boot={den_boot_min:.6g}, bad_draws={bad_draws}/{len(den_b)}"
        )
        return (
            dict(
                share=None,
                range=None,
                refused=True,
                refusal_reason=reason,
                den_mean=den_mean,
                den_boot_min=den_boot_min,
                bad_draws=bad_draws,
            ),
            None,
        )
    share_full = float(num_mean / den_mean)
    ratio_b = num_b / den_b
    ci = [float(q) for q in np.percentile(ratio_b, BOOTSTRAP_QUANTILES, method=BOOTSTRAP_METHOD)]
    return (
        dict(
            share=share_full,
            range=ci,
            refused=False,
            refusal_reason=None,
            den_mean=den_mean,
            den_boot_min=den_boot_min,
            bad_draws=0,
        ),
        ratio_b,
    )


def boot_ratio_diff(res_a, draws_a, res_b, draws_b):
    """Paired bootstrap difference of two ratios evaluated on the exact same ix."""
    if res_a["refused"] or res_b["refused"] or draws_a is None or draws_b is None:
        return dict(
            diff=None,
            range=None,
            refused=True,
            refusal_reason=f"upstream refusal: a={res_a['refusal_reason']}; b={res_b['refusal_reason']}",
        )
    diff_full = float(res_a["share"] - res_b["share"])
    diff_b = draws_a - draws_b
    ci = [float(q) for q in np.percentile(diff_b, BOOTSTRAP_QUANTILES, method=BOOTSTRAP_METHOD)]
    return dict(diff=diff_full, range=ci, refused=False, refusal_reason=None)


# ---- Plan 2 Classification & Verdict Logic (EXACT, UNCHANGED) ----

def classify_share(s):
    """Exact Plan 2 classification of a ratio's 95% CI."""
    if s.get("refused") or s.get("range") is None:
        return dict(category=CAT_UNKNOWN, label=CAT_UNKNOWN, opposite=False)
    lo, hi = s["range"]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return dict(category=CAT_UNKNOWN, label=CAT_UNKNOWN, opposite=False)
    if lo >= 0.5:
        return dict(category=CAT_HALF, label=CAT_HALF, opposite=False)
    if lo >= 0.15 and hi <= 0.5:
        return dict(category=CAT_MID, label=CAT_MID, opposite=False)
    if hi <= 0.15:
        opp = bool(hi < -0.15)
        return dict(category=CAT_LOW, label=CAT_LOW + (SUFFIX_OPPOSITE if opp else ""), opposite=opp)
    return dict(category=CAT_UNKNOWN, label=CAT_UNKNOWN, opposite=False)


def sentence1_from_answers(removed_cls, att_only_cls):
    """Exact Plan 2 Table 1 sentence."""
    key = (removed_cls["category"], att_only_cls["category"])
    if key in SENTENCE1_TABLE:
        return SENTENCE1_TABLE[key]
    return f"zatrzymana uwaga zabiera: {removed_cls['label']}; sama uwaga daje: {att_only_cls['label']}"


def judge_sentence2(diffs, precond_ok, pair_rem_cat, ctrl_rem_cats, ctrl_att_cats):
    """Exact Plan 2 Zdanie 2 & 'różne drogi' rule."""
    if not precond_ok:
        return dict(verdict=NO_SENTENCE_PRECOND, different_paths=False)
    if any(d["refused"] or d["range"] is None for d in diffs.values()):
        verdict = CAT_UNKNOWN
    elif all(d["range"][0] >= 0.15 for d in diffs.values()):
        verdict = "bardziej przy znacznikach"
    elif all(d["range"][0] >= -0.15 and d["range"][1] <= 0.15 for d in diffs.values()):
        verdict = "podobnie"
    elif all(d["range"][1] <= -0.15 for d in diffs.values()):
        verdict = "bardziej przy innych zmianach"
    else:
        verdict = CAT_UNKNOWN

    diff_paths = bool(
        verdict == "bardziej przy znacznikach"
        and pair_rem_cat == CAT_HALF
        and all(c == CAT_LOW for c in ctrl_rem_cats.values())
        and all(c == CAT_LOW for c in ctrl_att_cats.values())
    )
    return dict(verdict=verdict, different_paths=diff_paths)


def judge_l16h0_question(pair_drop_stat, ctrl_ratios):
    """Exact Plan 2 'Osobne pytanie: L16.H0' rule."""
    precond_ok = bool(pair_drop_stat["mean"] >= 0.3 and pair_drop_stat["range"][0] > 0.0)
    if not precond_ok:
        return dict(precondition_ok=False, verdict=NO_ANSWER_L16)
    if any(r["refused"] or r["range"] is None for r in ctrl_ratios.values()):
        verdict = CAT_UNKNOWN
    elif all(r["range"][1] <= 0.5 for r in ctrl_ratios.values()):
        verdict = "potwierdzone"
    elif any(r["range"][0] >= 0.5 for r in ctrl_ratios.values()):
        verdict = "niepotwierdzone"
    else:
        verdict = CAT_UNKNOWN
    return dict(precondition_ok=True, verdict=verdict)


def expected_reader_cols(cfg):
    if "readers" not in cfg or "heads" not in cfg or cfg["heads"] is None:
        raise ValueError("cfg must define 'readers' and positive integer 'heads'")
    a, b = cfg["readers"]
    n_heads = int(cfg["heads"])
    if n_heads <= 0 or b < a:
        raise ValueError(f"invalid readers={cfg['readers']!r} or heads={n_heads!r}")
    return (int(b) - int(a) + 1) * n_heads


def expected_margin_keys(cfg):
    watch = cfg.get("watch")
    if not isinstance(watch, dict):
        raise ValueError("cfg must define 'watch' head groups")
    keys = [f"{h} margin" for grp in watch.values() for h in grp]
    if not keys:
        raise ValueError("cfg['watch'] must contain at least one copying head")
    return keys


def m_heads(cfg, n_cols):
    exp_cols = expected_reader_cols(cfg)
    if int(n_cols) != exp_cols:
        raise ValueError(
            f"attention matrix width {n_cols} != expected {exp_cols} for readers={cfg['readers']} heads={cfg['heads']}"
        )
    a, b = cfg["readers"]
    per = int(cfg["heads"])
    return [f"L{l}.H{h}" for l in range(a, b + 1) for h in range(per)]


def judge(
    out,
    cfg,
    meta=None,
    bootstrap_draws=BOOTSTRAP_DRAWS,
    bootstrap_seed=BOOTSTRAP_SEED,
    strict_conditions=True,
):
    """Evaluate all Plan 2 verdicts and DODATEK_PLAN2 diagnostics on ONE shared paired bootstrap."""
    if any(not np.isfinite(v).all() for x in out.values() for v in x.values()):
        raise ValueError("unfinished texts or numbers that are not finite")

    lead = lambda c: np.asarray(out[c]["lead"], dtype=np.float64)
    harm = lambda c: lead(ZERO) - lead(c)
    if ZERO not in out or "lead" not in out[ZERO]:
        raise ValueError(f"missing required condition: {ZERO}")
    z_lead = lead(ZERO)
    if z_lead.ndim != 1 or len(z_lead) <= 0:
        raise ValueError(f"invalid lead shape for {ZERO}: {z_lead.shape}")
    n_texts = int(len(z_lead))
    if strict_conditions and cfg.get("texts") is not None and n_texts != int(cfg["texts"]):
        raise ValueError(f"text count {n_texts} != profile cfg['texts']={cfg['texts']}")

    exp_cols = expected_reader_cols(cfg)
    exp_margins = expected_margin_keys(cfg)
    exp_margins_set = set(exp_margins)

    # Validate exact leading dimension == n_texts, exact 2-D attention width (n_texts, exp_cols),
    # and complete watch-head margins on EVERY measured condition.
    for cond_name, metrics in out.items():
        has_first = "to the first place" in metrics
        has_marks = "to marks own" in metrics
        if has_first != has_marks:
            raise ValueError(
                f"incomplete attention shift matrices in {cond_name!r}: "
                f"to_the_first_place={has_first}, to_marks_own={has_marks}"
            )
        for metric_name, arr_raw in metrics.items():
            arr = np.asarray(arr_raw, dtype=np.float64)
            if arr.ndim < 1 or arr.shape[0] != n_texts:
                raise ValueError(
                    f"shape mismatch for {cond_name!r}.{metric_name!r}: got {arr.shape}, expected leading dim {n_texts}"
                )
            if metric_name in ("lead", "hit") or metric_name.endswith(" margin"):
                if arr.shape != (n_texts,):
                    raise ValueError(
                        f"expected 1-D shape ({n_texts},) for {cond_name!r}.{metric_name!r}, got {arr.shape}"
                    )
            if metric_name in ("to the first place", "to marks own"):
                if arr.shape != (n_texts, exp_cols):
                    raise ValueError(
                        f"expected 2-D shape ({n_texts}, {exp_cols}) for {cond_name!r}.{metric_name!r}, got {arr.shape}"
                    )
        if "lead" in metrics:
            for mk in exp_margins:
                if mk not in metrics or np.asarray(metrics[mk], dtype=np.float64).shape != (n_texts,):
                    raise ValueError(f"missing or mismatched margin {mk!r} for {cond_name!r}")
            if strict_conditions:
                extra_m = sorted(k for k in metrics if k.endswith(" margin") and k not in exp_margins_set)
                if extra_m:
                    raise ValueError(f"unexpected margin keys {extra_m} in {cond_name!r}")

    # Validate full condition completeness (no silent omission or renumbering of groups!).
    l16_margin_key = f"{cfg['watch']['previous'][0]} margin"
    required_base = [ZERO]
    for cname in all_change_names():
        required_base.extend([cname, f"{cname} | held", f"{cname} | att_only"])
    for k_req in required_base:
        if k_req not in out or "lead" not in out[k_req] or np.asarray(out[k_req]["lead"]).shape != (n_texts,):
            raise ValueError(f"missing or mismatched condition: {k_req}")
    for k_m in (ZERO, PAIR, *(fn(d) for fn in KINDS.values() for d in range(DRAWN))):
        if l16_margin_key not in out[k_m] or np.asarray(out[k_m][l16_margin_key]).shape != (n_texts,):
            raise ValueError(f"missing or mismatched margin {l16_margin_key!r} for {k_m!r}")
    r0_c, r1_c = cfg["readers"]
    n_rg_c = int(cfg.get("random_head_groups", 0))
    if strict_conditions:
        sec_c = cfg["secondary_head"]
        strict_keys = [
            *(f"{PAIR} | held L{l_s}" for l_s in range(r0_c, r1_c + 1)),
            *(f"{PAIR} | held slice {sn}" for sn in cfg.get("partial_slices", {})),
            f"{PAIR} | held later",
            f"{PAIR} | held all_after",
            f"{PAIR} | held {sec_c}",
            f"{PAIR} | att_only {sec_c}",
            *(f"{PAIR} | held random_group {g}" for g in range(n_rg_c)),
        ]
        for k_req in strict_keys:
            if k_req not in out or "lead" not in out[k_req] or np.asarray(out[k_req]["lead"]).shape != (n_texts,):
                raise ValueError(f"missing or mismatched condition: {k_req}")
        for k_att in (*required_base, *strict_keys):
            for att_key in ("to the first place", "to marks own"):
                if att_key not in out[k_att] or np.asarray(out[k_att][att_key], dtype=np.float64).shape != (n_texts, exp_cols):
                    raise ValueError(
                        f"missing or mismatched attention matrix {att_key!r} (expected ({n_texts}, {exp_cols})) for {k_att!r}"
                    )
        if n_rg_c > 0:
            if not meta or "random_head_groups" not in meta:
                raise ValueError(f"missing meta['random_head_groups'] (expected {n_rg_c})")
            n_heads_c = cfg.get("heads") if cfg.get("heads") is not None else meta.get("model_heads")
            if n_heads_c is None:
                raise ValueError("cannot verify random_head_groups without cfg['heads'] or meta['model_heads']")
            hg_seed = meta.get("head_group_seed", HEAD_GROUP_SEED)
            expected_seed = int(cfg.get("head_group_seed", HEAD_GROUP_SEED))
            if hg_seed != expected_seed or hg_seed == REAL_SMOL_SEED:
                raise ValueError(f"unexpected head_group_seed={hg_seed!r} (expected {expected_seed})")
            exp_groups = expected_random_head_groups(int(n_heads_c), cfg, seed=int(hg_seed))
            if meta["random_head_groups"] != exp_groups:
                raise ValueError(
                    "meta['random_head_groups'] does not match deterministic composition/order from head_group_seed"
                )

    ix = bootstrap_indices(n_texts, draws=bootstrap_draws, seed=bootstrap_seed)

    bootstrap_meta = dict(
        bootstrap_draws=int(bootstrap_draws),
        quantiles=list(BOOTSTRAP_QUANTILES),
        quantile_method=BOOTSTRAP_METHOD,
        generator=BOOTSTRAP_GENERATOR,
        bootstrap_seed=int(bootstrap_seed),
        eps_denom=EPS_DENOM,
        texts=int(n_texts),
    )

    # Helper to package a ratio + classification.
    def eval_ratio(num, den):
        s, draws = boot_ratio(num, den, ix)
        return s | classify_share(s), draws

    # Per-document vectors for main changes and control means (averaged across 8 directions first).
    free_harm_vecs = {}
    held_harm_vecs = {}
    removed_vecs = {}
    att_only_vecs = {}

    for c in MAIN_CHANGES:
        h_f = harm(c)
        h_h = harm(f"{c} | held")
        h_a = harm(f"{c} | att_only")
        free_harm_vecs[c] = h_f
        held_harm_vecs[c] = h_h
        removed_vecs[c] = h_f - h_h
        att_only_vecs[c] = h_a

    for kind, fn in KINDS.items():
        dirs = [fn(d) for d in range(DRAWN)]
        h_f = np.mean([harm(c) for c in dirs], axis=0)
        h_h = np.mean([harm(f"{c} | held") for c in dirs], axis=0)
        h_a = np.mean([harm(f"{c} | att_only") for c in dirs], axis=0)
        free_harm_vecs[kind] = h_f
        held_harm_vecs[kind] = h_h
        removed_vecs[kind] = h_f - h_h
        att_only_vecs[kind] = h_a

    # Preconditions & ratios for all 5 grouped changes.
    changes_res = {}
    removed_draws = {}
    preconditions = {}
    for c in (*MAIN_CHANGES, *KINDS):
        hf_stat = boot_mean(free_harm_vecs[c], ix)
        thresh = 1.0 if c == CLEAN else 0.5
        pre_ok = bool(hf_stat["mean"] >= thresh and hf_stat["range"][0] > 0.0)
        preconditions[c] = dict(ok=pre_ok, threshold=thresh, harm_free=hf_stat)
        rem_res, rem_d = eval_ratio(removed_vecs[c], free_harm_vecs[c])
        att_res, _ = eval_ratio(att_only_vecs[c], free_harm_vecs[c])
        removed_draws[c] = rem_d
        changes_res[c] = dict(
            precondition_ok=pre_ok,
            harm_free=hf_stat,
            removed=rem_res,
            att_only=att_res,
        )

    # Zdanie 1: pair, pair times 1.5 (with explicit diff flag), and with the note.
    def make_s1(c):
        if not preconditions[c]["ok"]:
            return dict(
                valid_precondition=False,
                sentence=NO_SENTENCE_PRECOND,
                removed_category=changes_res[c]["removed"]["category"],
                att_only_category=changes_res[c]["att_only"]["category"],
            )
        return dict(
            valid_precondition=True,
            sentence=sentence1_from_answers(changes_res[c]["removed"], changes_res[c]["att_only"]),
            removed_category=changes_res[c]["removed"]["category"],
            att_only_category=changes_res[c]["att_only"]["category"],
        )

    s1_pair = make_s1(PAIR)
    s1_more = make_s1(MORE)
    s1_clean = make_s1(CLEAN)
    pair_vs_more_differ = bool(
        s1_pair["sentence"] != s1_more["sentence"]
        or (s1_pair["removed_category"], s1_pair["att_only_category"])
        != (s1_more["removed_category"], s1_more["att_only_category"])
    )
    sentence1 = {
        PAIR: s1_pair,
        MORE: s1_more,
        "pair_vs_1_5_differ": pair_vs_more_differ,
        "pair_vs_1_5_note": (
            "odpowiedzi dla pary i pary razy 1,5 się różnią"
            if pair_vs_more_differ
            else "odpowiedzi dla pary i pary razy 1,5 są zgodne"
        ),
        CLEAN: s1_clean,
    }

    # Zdanie 2: znaczniki a inne zmiany (4 paired ratio differences on the SAME ix).
    diffs_s2 = {}
    for mark_c in (PAIR, MORE):
        for kind in KINDS:
            key = f"{mark_c} - {kind}"
            diffs_s2[key] = boot_ratio_diff(
                changes_res[mark_c]["removed"],
                removed_draws[mark_c],
                changes_res[kind]["removed"],
                removed_draws[kind],
            )

    s2_pre_ok = all(preconditions[c]["ok"] for c in (PAIR, MORE, *KINDS))
    s2_core = judge_sentence2(
        diffs_s2,
        s2_pre_ok,
        changes_res[PAIR]["removed"]["category"],
        {k: changes_res[k]["removed"]["category"] for k in KINDS},
        {k: changes_res[k]["att_only"]["category"] for k in KINDS},
    )

    # Count of individual control directions (out of 16) with removed share >= 0.5,
    # using the EXACT same per-draw bootstrap denominator gate as boot_ratio.
    # Refused directions are reported separately and NEVER counted as non-hits.
    each_dir = {}
    each_dir_vecs = {}
    controls_removed_half = 0
    controls_removed_resolved = 0
    controls_removed_refused = 0
    for kind, fn in KINDS.items():
        for d in range(DRAWN):
            cname = fn(d)
            hf = harm(cname)
            hh = harm(f"{cname} | held")
            ha = harm(f"{cname} | att_only")
            rem_vec = hf - hh
            rem_stat, _ = boot_ratio(rem_vec, hf, ix)
            att_stat, _ = boot_ratio(ha, hf, ix)
            if rem_stat["refused"]:
                controls_removed_refused += 1
                rem_pt = None
            else:
                controls_removed_resolved += 1
                rem_pt = float(rem_stat["share"])
                if rem_pt >= 0.5:
                    controls_removed_half += 1
            att_pt = None if att_stat["refused"] else float(att_stat["share"])
            each_dir[cname] = dict(
                kind=kind,
                harm_free=float(hf.mean()),
                removed_point=rem_pt,
                removed_refused=bool(rem_stat["refused"]),
                removed=rem_stat,
                att_only_point=att_pt,
                att_only_refused=bool(att_stat["refused"]),
                att_only=att_stat,
                likeness=float(out["likeness"][kind][0][d]) if "likeness" in out else None,
            )
            each_dir_vecs[cname] = dict(
                harm_free=hf,
                harm_held=hh,
                removed_harm=rem_vec,
                harm_att_only=ha,
            )

    sentence2 = dict(
        precondition_ok=s2_pre_ok,
        diffs=diffs_s2,
        verdict=s2_core["verdict"],
        different_paths=s2_core["different_paths"],
        controls_removed_half_count=int(controls_removed_half),
        controls_removed_resolved_count=int(controls_removed_resolved),
        controls_removed_refused_count=int(controls_removed_refused),
        controls_total=2 * DRAWN,
    )

    # Osobne pytanie z Planu 2: L16.H0 margin drop (strictly separated from Zdanie 1 and Zdanie 2).
    l16_name = cfg["watch"]["previous"][0]
    m_key = f"{l16_name} margin"
    l16_drop = lambda c: np.asarray(out[ZERO][m_key], dtype=np.float64) - np.asarray(out[c][m_key], dtype=np.float64)
    l16_pair_vec = l16_drop(PAIR)
    l16_pair_stat = boot_mean(l16_pair_vec, ix)
    l16_ctrl_ratios = {}
    l16_ctrl_drops = {}
    for kind, fn in KINDS.items():
        dirs = [fn(d) for d in range(DRAWN)]
        d_vec = np.mean([l16_drop(c) for c in dirs], axis=0)
        l16_ctrl_drops[kind] = boot_mean(d_vec, ix)
        l16_ctrl_ratios[kind], _ = boot_ratio(d_vec, l16_pair_vec, ix)

    l16_verdict = judge_l16h0_question(l16_pair_stat, l16_ctrl_ratios)
    l16_over_half = 0
    l16_resolved_count = 0
    l16_refused_count = 0
    for kind, fn in KINDS.items():
        for d in range(DRAWN):
            cname = fn(d)
            d_vec = l16_drop(cname)
            each_dir_vecs[cname]["l16h0_drop"] = d_vec
            each_dir[cname]["l16h0_drop"] = float(d_vec.mean())
            d_ratio, _ = boot_ratio(d_vec, l16_pair_vec, ix)
            each_dir[cname]["l16h0_ratio_refused"] = bool(d_ratio["refused"])
            if d_ratio["refused"]:
                l16_refused_count += 1
                each_dir[cname]["l16h0_ratio_point"] = None
            else:
                l16_resolved_count += 1
                each_dir[cname]["l16h0_ratio_point"] = float(d_ratio["share"])
                if d_ratio["share"] > 0.5:
                    l16_over_half += 1

    l16h0_question = dict(
        head=l16_name,
        pair_drop=l16_pair_stat,
        control_drops=l16_ctrl_drops,
        control_ratios=l16_ctrl_ratios,
        precondition_ok=l16_verdict["precondition_ok"],
        verdict=l16_verdict["verdict"],
        directions_over_half=int(l16_over_half) if l16_resolved_count > 0 else None,
        directions_resolved_count=int(l16_resolved_count),
        directions_refused_count=int(l16_refused_count),
        controls_total=2 * DRAWN,
    )

    # Secondary #7 (B.7) diagnostic: attention-only holding on secondary_head (L16.H0), V free.
    sec_name = cfg["secondary_head"]
    sec_held_key = f"{PAIR} | held {sec_name}"
    sec_att_key = f"{PAIR} | att_only {sec_name}"
    pair_hf = free_harm_vecs[PAIR]
    if sec_held_key in out and sec_att_key in out:
        sec_rem, _ = eval_ratio(pair_hf - harm(sec_held_key), pair_hf)
        sec_att, _ = eval_ratio(harm(sec_att_key), pair_hf)
        secondary_l16h0_attention = dict(
            head=sec_name,
            removed=sec_rem,
            att_only=sec_att,
            over_half=bool(sec_rem["category"] == CAT_HALF),
            note="diagnostyka drugorzędna #7 (opis obok, nie wpływa na Zdanie 1, Zdanie 2 ani Osobne pytanie L16.H0 z Planu 2)",
        )
    else:
        secondary_l16h0_attention = None

    # Opis obok (all evaluated on the exact same shared bootstrap ix).
    r0, r1 = cfg["readers"]
    single_layers = {}
    for l_single in range(r0, r1 + 1):
        k_cond = f"{PAIR} | held L{l_single}"
        if k_cond in out:
            single_layers[f"L{l_single}"], _ = eval_ratio(pair_hf - harm(k_cond), pair_hf)

    partial_slices = {}
    for slice_name in cfg.get("partial_slices", {}):
        k_cond = f"{PAIR} | held slice {slice_name}"
        if k_cond in out:
            partial_slices[slice_name], _ = eval_ratio(pair_hf - harm(k_cond), pair_hf)

    later_res = eval_ratio(pair_hf - harm(f"{PAIR} | held later"), pair_hf)[0] if f"{PAIR} | held later" in out else None
    all_after_res = (
        eval_ratio(pair_hf - harm(f"{PAIR} | held all_after"), pair_hf)[0]
        if f"{PAIR} | held all_after" in out
        else None
    )

    # Random head-group controls (opis obok) — NEVER renumber missing groups!
    n_rg = int(cfg.get("random_head_groups", 0))
    present_rg = [g for g in range(n_rg) if f"{PAIR} | held random_group {g}" in out]
    if present_rg and len(present_rg) != n_rg:
        missing_rg = [g for g in range(n_rg) if g not in present_rg]
        raise ValueError(f"incomplete random_head_groups (missing indices {missing_rg}; refusing to renumber)")
    rg_keys = [f"{PAIR} | held random_group {g}" for g in range(n_rg)] if (n_rg > 0 and len(present_rg) == n_rg) else []
    if rg_keys:
        if meta is not None and "random_head_groups" in meta and len(meta["random_head_groups"]) != n_rg:
            raise ValueError(f"meta['random_head_groups'] length mismatch: {len(meta['random_head_groups'])} != {n_rg}")
        rg_per_group = []
        rg_rem_vecs = []
        for g_idx in range(n_rg):
            k_cond = f"{PAIR} | held random_group {g_idx}"
            rv = pair_hf - harm(k_cond)
            rg_rem_vecs.append(rv)
            g_res, g_draws = eval_ratio(rv, pair_hf)
            exc = boot_ratio_diff(changes_res[PAIR]["removed"], removed_draws[PAIR], g_res, g_draws)
            rg_per_group.append(
                dict(
                    group=g_idx,
                    heads=meta["random_head_groups"][g_idx] if meta and "random_head_groups" in meta else None,
                    removed=g_res,
                    excess_L3_L9_minus_group=exc,
                )
            )
        mean_rg_rem = np.mean(rg_rem_vecs, axis=0)
        mean_rg_res, mean_rg_draws = eval_ratio(mean_rg_rem, pair_hf)
        excess_over_mean = boot_ratio_diff(
            changes_res[PAIR]["removed"],
            removed_draws[PAIR],
            mean_rg_res,
            mean_rg_draws,
        )
        random_head_groups_res = dict(
            count=len(rg_keys),
            pool=list(cfg["random_head_pool"]),
            size=int(cfg["random_head_size"]),
            exclude=list(cfg.get("random_head_exclude", ())),
            mean_removed=mean_rg_res,
            excess_L3_L9_minus_mean=excess_over_mean,
            groups=rg_per_group,
        )
    else:
        random_head_groups_res = None

    # Copying-head margins across all measured conditions (exact profile watch-head list).
    margin_keys = list(exp_margins)
    margins = {
        c: {mk.split()[0]: float((np.asarray(out[c][mk], float) - np.asarray(out[ZERO][mk], float)).mean()) for mk in margin_keys}
        for c in out
        if "lead" in out[c] and c != ZERO
    }

    # Attention shift check (replicates Trial 5's attention diagnostics).
    attention_shifts = {}
    if "to the first place" in out[ZERO] and "to marks own" in out[ZERO]:
        for c_label, c_list in (
            (CLEAN, [CLEAN]),
            (PAIR, [PAIR]),
            (MORE, [MORE]),
            *((k, [fn(d) for d in range(DRAWN)]) for k, fn in KINDS.items()),
        ):
            first_chg = np.mean([out[c]["to the first place"] - out[ZERO]["to the first place"] for c in c_list], axis=(0, 1))
            marks_chg = np.mean([out[c]["to marks own"] - out[ZERO]["to marks own"] for c in c_list], axis=(0, 1))
            before_m = np.asarray(out[ZERO]["to marks own"], float).mean(0)
            h_names = m_heads(cfg, len(first_chg))
            top = np.argsort(-marks_chg)[:5]
            attention_shifts[c_label] = dict(
                first=float(first_chg.mean()),
                marks=float(marks_chg.mean()),
                marks_before=float(before_m.mean()),
                heads_up=int((marks_chg > 0.01).sum()),
                heads=len(marks_chg),
                top={h_names[i]: [float(before_m[i]), float(marks_chg[i]), float(first_chg[i])] for i in top},
            )

    marks_summary = None
    if "marks" in out:
        M = out["marks"]
        on = np.asarray(M["pair"], float) >= MARK
        part_sq = lambda x: float((np.asarray(x, float) ** 2).sum())
        marks_summary = dict(
            words=int(on.size),
            marked=int(on.sum()),
            texts=int(on.any(1).sum()),
            fewest=int(on.sum(1).min()),
            most=int(on.sum(1).max()),
            pair_of_whole=float(np.asarray(M["pair"]).sum() / np.asarray(M["whole"]).sum())
            if float(np.asarray(M["whole"]).sum())
            else None,
            first_of_pair=float(np.asarray(M["first"]).sum() / np.asarray(M["pair"]).sum())
            if float(np.asarray(M["pair"]).sum())
            else None,
            pair_along_mark=part_sq(M["pair"]) / part_sq(M["length"]) if part_sq(M["length"]) else None,
        )

    # Full-precision float64 paired per-document arrays for ALL judged & bootstrapped quantities.
    # Rounding is restricted strictly to report() display — never applied to data or JSON!
    f64list = lambda arr: np.asarray(arr, dtype=np.float64).tolist()
    per_document = dict(
        zero_lead=f64list(lead(ZERO)),
        changes={
            c: dict(
                harm_free=f64list(free_harm_vecs[c]),
                harm_held=f64list(held_harm_vecs[c]),
                removed_harm=f64list(removed_vecs[c]),
                harm_att_only=f64list(att_only_vecs[c]),
            )
            for c in (*MAIN_CHANGES, *KINDS)
        },
        each_direction={
            cname: {k: f64list(v) for k, v in vecs.items()}
            for cname, vecs in each_dir_vecs.items()
        },
        l16h0_drop={
            PAIR: f64list(l16_pair_vec),
            **{
                k: f64list(np.mean([l16_drop(fn(d)) for d in range(DRAWN)], axis=0))
                for k, fn in KINDS.items()
            },
        },
    )
    if sec_held_key in out and sec_att_key in out:
        per_document["secondary_l16h0"] = dict(
            harm_free=f64list(pair_hf),
            harm_held=f64list(harm(sec_held_key)),
            removed_harm=f64list(pair_hf - harm(sec_held_key)),
            harm_att_only=f64list(harm(sec_att_key)),
        )
    if single_layers:
        per_document["single_layers"] = {
            f"L{l_single}": f64list(pair_hf - harm(f"{PAIR} | held L{l_single}"))
            for l_single in range(r0, r1 + 1)
            if f"{PAIR} | held L{l_single}" in out
        }
    if partial_slices:
        per_document["partial_slices"] = {
            s_name: f64list(pair_hf - harm(f"{PAIR} | held slice {s_name}"))
            for s_name in partial_slices
        }
    if later_res is not None:
        per_document["later_layers"] = f64list(pair_hf - harm(f"{PAIR} | held later"))
    if all_after_res is not None:
        per_document["all_after"] = f64list(pair_hf - harm(f"{PAIR} | held all_after"))
    if rg_keys:
        per_document["random_head_groups"] = {
            f"group_{g_idx}": f64list(pair_hf - harm(k_cond))
            for g_idx, k_cond in enumerate(rg_keys)
        }

    return dict(
        bootstrap=bootstrap_meta,
        preconditions=preconditions,
        changes=changes_res,
        sentence1=sentence1,
        sentence2=sentence2,
        l16h0_question=l16h0_question,
        secondary_l16h0_attention=secondary_l16h0_attention,
        opis_obok=dict(
            single_layers=single_layers,
            partial_slices=partial_slices,
            later_layers=later_res,
            all_after=all_after_res,
            random_head_groups=random_head_groups_res,
            each_direction=each_dir,
            margins=margins,
            attention=attention_shifts,
            marks=marks_summary,
        ),
        per_document=per_document,
    )


def evaluate_run(out, chk, cfg, meta=None, strict_conditions=True):
    """Gate verdict generation strictly on clean calculation checks.
    When broken(chk) is non-empty, returns an explicit invalid envelope with result=None
    and emits ZERO verdicts.
    """
    bad = broken(chk)
    if bad:
        return dict(
            valid=False,
            checks_ok=False,
            verdicts_emitted=False,
            broken_checks=bad,
            status="invalid_checks_failed",
            why="co najmniej jedna kontrola rachunku nie przeszła lub brakuje obowiązkowych kontroli — wynik nieważny, nie wystawiono żadnych werdyktów",
            result=None,
        )
    try:
        r = judge(out, cfg, meta=meta, strict_conditions=strict_conditions)
    except ValueError as e:
        return dict(
            valid=False,
            checks_ok=False,
            verdicts_emitted=False,
            broken_checks=["judge"],
            status="invalid_judge_error",
            why=str(e),
            result=None,
        )
    return dict(
        valid=True,
        checks_ok=True,
        verdicts_emitted=True,
        broken_checks=[],
        status="valid",
        why=None,
        result=r,
    )


def report(r, chk, cfg):
    def fmt_stat(s):
        return f"{s['mean']:+.3f} [{s['range'][0]:+.3f} {s['range'][1]:+.3f}]"

    def fmt_ratio(s):
        if s["refused"]:
            return f"REFUSED ({s['refusal_reason']})"
        return f"{s['share']:.3f} [{s['range'][0]:.3f} {s['range'][1]:.3f}]"

    def fmt_diff(s):
        if s["refused"]:
            return f"REFUSED ({s['refusal_reason']})"
        return f"{s['diff']:+.3f} [{s['range'][0]:+.3f} {s['range'][1]:+.3f}]"

    bad = broken(chk)
    if bad or r is None:
        print("\nNOT VALID, a check failed. Nie wystawiono żadnych werdyktów.")
        print(
            "\nCHECKS",
            "FAILED " + str(bad) if bad else "OK",
            *(f"{k}: {x:.1e};" if x is not None else f"{k}: none;" for k, x in chk.items()),
        )
        return
    print(
        "\nCHECKS OK",
        *(f"{k}: {x:.1e};" if x is not None else f"{k}: none;" for k, x in chk.items()),
    )
    b = r["bootstrap"]
    print(
        f"\nBOOTSTRAP draws={b['bootstrap_draws']} generator={b['generator']} "
        f"seed={b['bootstrap_seed']} quantiles={b['quantiles']} method={b['quantile_method']} texts={b['texts']}"
    )
    print("\nWARUNEK WSTĘPNY & PYTANIA 1–2 (względem własnej szkody swobodnej)")
    for c, info in r["changes"].items():
        pre = "OK" if info["precondition_ok"] else "NIESPEŁNIONY"
        print(
            f"   {c}: harm={fmt_stat(info['harm_free'])} ({pre}) | "
            f"zatrzymana zabiera: {info['removed']['label']} {fmt_ratio(info['removed'])} | "
            f"sama uwaga daje: {info['att_only']['label']} {fmt_ratio(info['att_only'])}"
        )

    s1 = r["sentence1"]
    print("\nZDANIE 1 (znaczniki)")
    print("   para:", s1[PAIR]["sentence"])
    print("   para razy 1,5:", s1[MORE]["sentence"])
    if s1["pair_vs_1_5_differ"]:
        print("   UWAGA:", s1["pair_vs_1_5_note"])
    print("   dopisek:", s1[CLEAN]["sentence"])

    s2 = r["sentence2"]
    print("\nZDANIE 2 (znaczniki a inne zmiany)")
    print(
        "   werdykt:",
        s2["verdict"],
        "| różne drogi:",
        "TAK" if s2["different_paths"] else "NIE",
        f"| pojedyncze kierunki >= 0.5: {s2['controls_removed_half_count']} z "
        f"{s2['controls_removed_resolved_count']} rozstrzygniętych "
        f"(odmów: {s2['controls_removed_refused_count']}, łącznie: {s2['controls_total']})",
    )
    for k, d in s2["diffs"].items():
        print(f"      {k}: {fmt_diff(d)}")

    q16 = r["l16h0_question"]
    print(f"\nOSOBNE PYTANIE ({q16['head']}, Plan 2 — poza Zdaniami 1 i 2)")
    q16_hits = "brak (wszystkie odmówione)" if q16["directions_over_half"] is None else str(q16["directions_over_half"])
    print(
        f"   werdykt: {q16['verdict']} | spadek przy parze: {fmt_stat(q16['pair_drop'])} | "
        f"kierunki > 0.5: {q16_hits} z {q16['directions_resolved_count']} rozstrzygniętych "
        f"(odmów: {q16['directions_refused_count']}, łącznie: {q16['controls_total']})"
    )
    for kind, sr in q16["control_ratios"].items():
        print(f"      {kind}: {fmt_ratio(sr)}")

    sec = r["secondary_l16h0_attention"]
    if sec:
        print(f"\nDIAGNOSTYKA DRUGORZĘDNA #7 (sama uwaga {sec['head']}, V swobodne — opis obok)")
        print(
            f"   zatrzymana zabiera: {sec['removed']['label']} {fmt_ratio(sec['removed'])} | "
            f"sama uwaga daje: {sec['att_only']['label']} {fmt_ratio(sec['att_only'])} | "
            f"over_half={sec['over_half']}"
        )

    ob = r["opis_obok"]
    print("\nOPIS OBOK (bez werdyktu)")
    if ob["single_layers"]:
        print("   pojedyncze warstwy:", *(f"{k} {fmt_ratio(v)};" for k, v in ob["single_layers"].items()))
    if ob["partial_slices"]:
        print("   wycinki częściowe:", *(f"{k} {fmt_ratio(v)};" for k, v in ob["partial_slices"].items()))
    if ob["later_layers"]:
        print("   dalsze warstwy:", fmt_ratio(ob["later_layers"]))
    if ob["all_after"]:
        print("   wszystkie warstwy po zmianie:", fmt_ratio(ob["all_after"]))
    if ob["random_head_groups"]:
        rg = ob["random_head_groups"]
        print(
            f"   losowe grupy głowic ({rg['count']} x {rg['size']}): "
            f"średnia={fmt_ratio(rg['mean_removed'])} | nadwyżka L3..L9={fmt_diff(rg['excess_L3_L9_minus_mean'])}"
        )


def conditions(cfg):
    """Upper bound on runs per block (checks + 19/19 independent recomputations included)."""
    n_single = cfg["readers"][1] - cfg["readers"][0] + 1
    n_slices = len(cfg.get("partial_slices", {}))
    n_rg = int(cfg.get("random_head_groups", 0))
    # 2 clean passes (Round 1 + Round 2) counted as 4, plus zero, checks + 19/19 partial recomputations (~17), 19*3=57, opis obok.
    return 4 + 1 + 17 + 19 * 3 + n_single + n_slices + 2 + 2 + n_rg


def forecast(m, words, cfg, clock=time.monotonic):
    net = z.Net(m)
    rows = build(words, np.zeros((len(words), 1), int))[: cfg["block"]]
    at, target = places(rows, words.shape[1])
    clean = net.b.clean(rows)
    t0 = clock()
    net.score(run_att(net, clean, start=0), at, target)
    return (clock() - t0) * conditions(cfg) * -(-len(words) // cfg["block"])


def load(path):
    """Load raw JSON WITHOUT slicing arrays (so oversized or truncated arrays are never masked)."""
    d = json.loads(Path(path).read_text("utf-8"))
    n = d.get("texts_done")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise SystemExit("no whole block in this file")
    out = {c: {k: np.asarray(v, dtype=np.float64) for k, v in q.items()} for c, q in d["values"].items()}
    return d, n, out


def _canon_cfg(cfg):
    return json.loads(json.dumps(safe(cfg), sort_keys=True))


def again(path, expected_profile=None):
    d, n, out = load(path)
    words = d.get("words")
    cfg = d["config"]
    if expected_profile is not None and _canon_cfg(cfg) != _canon_cfg(expected_profile):
        print("PROFILE CONFIG MISMATCH vs frozen expected_profile")
        return dict(
            valid=False,
            checks_ok=False,
            verdicts_emitted=False,
            broken_checks=["profile_config_mismatch"],
            status="profile_config_mismatch",
            why="konfiguracja zapisana w pliku raw różni się od zamrożonego profilu",
            result=None,
        )
    expected_n = len(words) if isinstance(words, list) else -1
    if d.get("finalized") is not True:
        print("UNFINALIZED RUN (finalized != True), texts", n, "of", expected_n)
        return dict(
            valid=False,
            checks_ok=False,
            verdicts_emitted=False,
            broken_checks=["unfinalized_raw"],
            status="unfinalized_raw",
            why="zapis surowy nie ma flagi finalized=True po ostatniej kontroli — nie wystawiono werdyktów",
            result=None,
        )
    profile_n = cfg.get("texts")
    if profile_n is not None and (expected_n != int(profile_n) or n != int(profile_n)):
        print("PROFILE TEXT COUNT MISMATCH:", n, expected_n, "vs profile", profile_n)
        return dict(
            valid=False,
            checks_ok=False,
            verdicts_emitted=False,
            broken_checks=["profile_texts_mismatch"],
            status="profile_texts_mismatch",
            why=f"texts_done={n}, len(words)={expected_n}, profile cfg['texts']={profile_n}",
            result=None,
        )
    if n != expected_n:
        print("INCOMPLETE/MISMATCHED RUN, texts", n, "of", expected_n, d.get("checks"))
        return dict(
            valid=False,
            checks_ok=False,
            verdicts_emitted=False,
            broken_checks=["texts_done_mismatch"],
            status="stopped_incomplete",
            why=f"texts_done={n} != expected N={expected_n}",
            result=None,
        )
    # Reject any array whose leading dimension does not match exact n (no slicing!).
    for cond_name, metrics in out.items():
        for metric_name, arr in metrics.items():
            if arr.ndim < 1 or arr.shape[0] != n:
                msg = f"raw array shape mismatch for {cond_name!r}.{metric_name!r}: {arr.shape} vs exact N={n}"
                print("INVALID RAW SHAPES:", msg)
                return dict(
                    valid=False,
                    checks_ok=False,
                    verdicts_emitted=False,
                    broken_checks=["raw_shape_mismatch"],
                    status="invalid_raw_shapes",
                    why=msg,
                    result=None,
                )
    ev = evaluate_run(out, d.get("checks"), cfg, meta=d.get("meta"), strict_conditions=True)
    if not ev["valid"]:
        report(None, d.get("checks") or {}, cfg)
        return ev
    print("TEXTS", n)
    report(ev["result"], d["checks"], cfg)
    return ev


def make_runtime_stop(began, *, clock=time.monotonic, peak=None, max_seconds=MAX_RUN_SECONDS, max_memory_bytes=MAX_MEMORY_BYTES):
    """Build monotonic runtime and peak-memory guard using a single pre-registered limit."""
    def _stop():
        if clock() - began > max_seconds:
            raise SystemExit("STOPPED: time limit")
        if peak is not None and peak() > max_memory_bytes:
            raise SystemExit("STOPPED: memory limit")
    return _stop


def main(mode, *, clock=time.monotonic, max_seconds=MAX_RUN_SECONDS):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    began = clock()
    last = [began]
    if mode == "trial":
        from testy6 import CFG, net, texts

        m, cfg, words = net(0, "tylko_przez_uwage"), CFG, texts(62001, 32)
        run_seed = TRIAL_CONTROL_SEED
        allow_real = False
        name = "trial6.json"
    elif mode == "real_approved":
        name = "zagadka6.json"
        if any(Path(p).exists() for p in (name, "raw-" + name)):
            raise SystemExit("already run here: the trial is run once")
        folder = z.fetch(None)
        m = z.causes.identify(z.Model.load(folder), folder)
        cfg = SMOL
        words, _ = z.texts(m, REAL_SMOL_SEED, TEXTS)
        run_seed = REAL_SMOL_SEED
        allow_real = True
    else:
        raise SystemExit(f"unknown mode {mode!r}")

    try:
        import resource

        peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except ImportError:
        peak = None

    stop = make_runtime_stop(began, clock=clock, peak=peak, max_seconds=max_seconds, max_memory_bytes=MAX_MEMORY_BYTES)

    def tell(t):
        now = clock()
        if now - last[0] > 60:
            last[0] = now
            print(round(now - began), "s", t, flush=True)

    def write(path, **more):
        d = dict(seed=run_seed, config=cfg, words=words.tolist(), files=getattr(m, "files", None)) | more
        tmp = Path(path + ".new")
        tmp.write_text(json.dumps(safe(d), ensure_ascii=False, allow_nan=False), "utf-8")
        try:
            stop()
        except SystemExit:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, path)

    values = lambda out_: {c: {k: np.asarray(v, dtype=np.float64).tolist() for k, v in x.items()} for c, x in out_.items()}
    shown = [0]

    def save(out_, chk_, done, finalized=False, meta=None):
        write(
            "raw-" + name,
            format="zagadka 6 raw 1",
            texts_done=int(done),
            finalized=bool(finalized),
            checks=chk_,
            meta=meta,
            values=values(out_),
        )
        if done != shown[0] or finalized:
            shown[0] = done
            tag = "FINALIZED" if finalized else "SAVED"
            print(tag, "raw-" + name, "texts", done, "seconds", round(clock() - began), flush=True)

    expected = forecast(m, words, cfg, clock=clock)
    remaining = max_seconds - (clock() - began)
    print("FORECAST", round(expected / 60, 1), "minutes at most", flush=True)
    if expected > remaining:
        raise SystemExit("STOPPED: too slow here, nothing was measured")

    out, chk, meta = measure(
        m,
        words,
        cfg,
        control_seed=run_seed,
        allow_real_seed=allow_real,
        tell=tell,
        stop=stop,
        save=save,
    )
    stop()
    ev = evaluate_run(out, chk, cfg, meta=meta)
    stop()
    write(
        name,
        format="zagadka 6",
        checks=chk,
        checks_ok=ev["checks_ok"],
        valid=ev["valid"],
        verdicts_emitted=ev["verdicts_emitted"],
        broken_checks=ev["broken_checks"],
        status=ev["status"],
        why=ev["why"],
        meta=meta,
        result=ev["result"],
    )
    print(
        "\nDONE",
        name,
        "sha256",
        hashlib.sha256(Path(name).read_bytes()).hexdigest(),
        "seconds",
        round(clock() - began),
        "texts",
        len(words),
        "numpy",
        np.__version__,
        "python",
        platform.python_version(),
        flush=True,
    )
    report(ev["result"], chk, cfg)


if __name__ == "__main__":
    if sys.argv[1:2] == ["judge"] and len(sys.argv) in (3, 5):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        prof = None
        if len(sys.argv) == 5:
            if sys.argv[3] == "--profile" and sys.argv[4] == "smol":
                prof = SMOL
            else:
                raise SystemExit(f"unknown profile args: {sys.argv[3:]}")
        again(sys.argv[2], expected_profile=prof)
    elif sys.argv[1:] == ["trial"]:
        main("trial")
    elif sys.argv[1:] == ["--run-real-smollm2-approved"]:
        main("real_approved")
    else:
        raise SystemExit(
            "usage: zagadka6.py trial | zagadka6.py judge RAW.json [--profile smol] | "
            "zagadka6.py --run-real-smollm2-approved"
        )
