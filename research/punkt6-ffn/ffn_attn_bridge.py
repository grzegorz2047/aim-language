"""Quantitative FFN <-> Attention L11 -> L28 Beacon Bridge & Joint Diagnostic Adapter.

Cross-joins the 30-layer FFN VM report (AG-CLOUD-FFN-PROBE-1 REPORT.json) with
Codex's 30-layer x 9-head (270 heads / 90 KV groups x 6 texts) attention archives
(addresses.json, result.json.gz, limits.json, pilot-przed-o/verified/contrasts.json,
pilot-przed-o/GLOWICE.csv), classifies all 270 heads into 5 AIM-actionable buckets,
and implements an exact interoperability adapter bridging GroupPositionDiagnostic
(1,180 B) with Codex's address_cells.py (2 FP64) plus a compact <= 64 B/head
(52 B standalone) post-O V_0 norm-ratio & bias extension.

Pure Python 3.12+ and NumPy only. Strictly read-only on all input archives.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any
import zlib

import numpy as np

# Read-only import of Wave-1 attn_proportions module
_ATTN_PROP_DIR = Path(__file__).resolve().parent
if str(_ATTN_PROP_DIR) not in sys.path:
    sys.path.insert(0, str(_ATTN_PROP_DIR))

import attn_proportions as ap

# ---------------------------------------------------------------------------
# Default read-only archive paths (never written to)
# ---------------------------------------------------------------------------

def _opt_archive(env_name: str) -> Path:
    val = os.environ.get(env_name, "").strip()
    return Path(val) if val else Path("__missing_optional_archive__")

DEFAULT_REPORT_PATH = _opt_archive("AIM_FFN_REPORT_PATH")
DEFAULT_ADDRESSES_PATH = _opt_archive("AIM_ADDRESSES_JSON")
DEFAULT_DYNAMIC_PATH = _opt_archive("AIM_DYNAMIC_RESULT_GZ")
DEFAULT_LIMITS_PATH = _opt_archive("AIM_LIMITS_JSON")
DEFAULT_CONTRASTS_PATH = _opt_archive("AIM_CONTRASTS_JSON")
DEFAULT_PILOT_CSV_PATH = _opt_archive("AIM_PILOT_CSV_PATH")

N_LAYERS = 30
HEADS_PER_LAYER = 9
N_HEADS = N_LAYERS * HEADS_PER_LAYER  # 270
N_DOCS = 6

# Bucket names (mutually exclusive & collectively exhaustive over all 270 heads)
BUCKET_ACTIVE_BIAS = "active_pos0_bias"
BUCKET_NOOP_SINK = "noop_pos0_beacon_sink"
BUCKET_EARLY_V_RESCUE = "early_v_subspace_rescue"
BUCKET_SPARSE_LAG = "sparse_lag_pointer"
BUCKET_CONTEXTUAL_OPEN = "contextual_open"
ALL_BUCKETS: tuple[str, ...] = (
    BUCKET_ACTIVE_BIAS,
    BUCKET_NOOP_SINK,
    BUCKET_EARLY_V_RESCUE,
    BUCKET_SPARSE_LAG,
    BUCKET_CONTEXTUAL_OPEN,
)

# Compact <= 64 B/head post-O V_0 extension binary format constants
POV0_MAGIC = b"POV0"
POV0_VERSION = 1
POV0_RECORD_BYTES = 52  # 8B header + 10*4B FP32 + 4B CRC32 <= 64 B/head!
FLAG_HIGH_FIRST_MASS = 1 << 0
FLAG_ACTIVE_POS0_BIAS = 1 << 1
FLAG_NOOP_POS0_SINK = 1 << 2
FLAG_PARTIAL_OR_BISTABLE = 1 << 3


# ---------------------------------------------------------------------------
# Exact mathematical identities: triangle-inequality & Stewart bounds
# ---------------------------------------------------------------------------


def triangle_norm_ratio_bounds(rel_first_l2: float | np.ndarray) -> tuple[Any, Any]:
    """Exact triangle-inequality interval for ||u|| / RMS||z|| from r = ||u - z|| / ||z||.

    For any vectors u (e.g. O_h V_0 repeated over Q queries) and z (O_h Z):
        |1 - r| <= ||u|| / ||z|| <= 1 + r.

    Applies identically in pre-O value space (V_0 vs z) and post-O space (O_h V_0 vs O_h z).
    """
    scalar = np.ndim(rel_first_l2) == 0
    r = np.asarray(rel_first_l2, dtype=np.float64)
    if np.any(r < -1e-12) or not np.all(np.isfinite(r)):
        raise ValueError("rel_first_l2 must be finite and nonnegative")
    r_clean = np.maximum(0.0, r)
    lo = np.abs(1.0 - r_clean)
    hi = 1.0 + r_clean
    if scalar:
        return float(lo.item()), float(hi.item())
    return lo, hi


def stewart_non0_energy_share(
    a0: float,
    rho_o: float,
    rel_first_l2: float,
) -> float:
    """Exact Stewart/Apollonius identity eliminating the cross-term <O_h V_0, r_q>.

    For a query with O_h z = a0 * (O_h V_0) + r (constant a0 in (0, 1)),
    letting rho_o = ||O_h V_0|| / ||O_h z|| and r_1 = ||O_h V_0 - O_h z|| / ||O_h z||:
        a0*(1 - a0)*rho_o^2 + ||r||^2/||O_h z||^2 = a0*r_1^2 + (1 - a0).
    Returns ||r||^2 / ||O_h z||^2.
    """
    if not (0.0 <= a0 <= 1.0):
        raise ValueError("a0 must lie in [0, 1]")
    return float(1.0 + a0 * (rel_first_l2 * rel_first_l2 - 1.0) - a0 * (1.0 - a0) * rho_o * rho_o)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_strongest_b_component(pilot_csv_path: Path) -> list[str]:
    """Return the dominant read name in rule B for each of the 270 heads (L0.H0..L29.H8).

    Indexes strictly by explicit head identifier columns rather than assuming CSV row order.
    """
    out: list[str | None] = [None] * N_HEADS
    with pilot_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or ())
        for row_num, row in enumerate(reader):
            head_idx: int | None = None
            if "glowica" in fields and isinstance(row.get("glowica"), str) and row["glowica"].startswith("L"):
                tok = row["glowica"].strip()
                parts = tok.split(".H")
                if len(parts) != 2 or not parts[0].startswith("L"):
                    raise ValueError(f"Malformed head label {tok!r} at row {row_num} in {pilot_csv_path}")
                layer, head = int(parts[0][1:]), int(parts[1])
                head_idx = layer * HEADS_PER_LAYER + head
            elif "head" in fields and isinstance(row.get("head"), str) and row["head"].startswith("L"):
                tok = row["head"].strip()
                parts = tok.split(".H")
                if len(parts) != 2 or not parts[0].startswith("L"):
                    raise ValueError(f"Malformed head label {tok!r} at row {row_num} in {pilot_csv_path}")
                layer, head = int(parts[0][1:]), int(parts[1])
                head_idx = layer * HEADS_PER_LAYER + head
            elif "warstwa" in fields and "glowica" in fields:
                layer, head = int(row["warstwa"]), int(row["glowica"])
                head_idx = layer * HEADS_PER_LAYER + head
            elif "layer" in fields and "head" in fields:
                layer, head = int(row["layer"]), int(row["head"])
                head_idx = layer * HEADS_PER_LAYER + head
            else:
                raise ValueError(
                    f"CSV {pilot_csv_path} missing explicit head identifier columns "
                    f"(expected 'glowica'/'head' as L{{l}}.H{{h}} or ('warstwa','glowica')/('layer','head'))."
                )
            if not (0 <= layer < N_LAYERS and 0 <= head < HEADS_PER_LAYER) or head_idx is None:
                raise ValueError(f"Head index out of range: L{layer}.H{head} at row {row_num}")
            if out[head_idx] is not None:
                raise ValueError(f"Duplicate head entry L{layer}.H{head} in {pilot_csv_path}")

            best_w = -1.0
            best_name = ""
            for term in row["regula_B"].split(" + "):
                w_s, n_s = term.split(" * ")
                w = float(w_s)
                if w > best_w:
                    best_w = w
                    best_name = n_s.strip()
            out[head_idx] = best_name
    missing = [f"L{i // HEADS_PER_LAYER}.H{i % HEADS_PER_LAYER}" for i, v in enumerate(out) if v is None]
    if missing:
        raise ValueError(f"Missing {len(missing)} heads in {pilot_csv_path}: {missing[:5]}")
    return [v for v in out if v is not None]


# ---------------------------------------------------------------------------
# Part 1: 30-Layer FFN <-> Attention Bridge & 270-Head Classification
# ---------------------------------------------------------------------------


def load_archive_bundle(
    report_path: Path = DEFAULT_REPORT_PATH,
    addresses_path: Path = DEFAULT_ADDRESSES_PATH,
    dynamic_path: Path = DEFAULT_DYNAMIC_PATH,
    limits_path: Path = DEFAULT_LIMITS_PATH,
    contrasts_path: Path = DEFAULT_CONTRASTS_PATH,
    pilot_csv_path: Path = DEFAULT_PILOT_CSV_PATH,
) -> dict[str, Any]:
    """Load all read-only FFN + Attention archives into aligned NumPy arrays."""
    paths = {
        "report": Path(report_path),
        "addresses": Path(addresses_path),
        "dynamic": Path(dynamic_path),
        "limits": Path(limits_path),
        "contrasts": Path(contrasts_path),
        "pilot_csv": Path(pilot_csv_path),
    }
    hashes = {k: _sha256_file(p) for k, p in paths.items()}

    report = json.loads(paths["report"].read_text(encoding="utf-8"))
    addresses = json.loads(paths["addresses"].read_text(encoding="utf-8"))
    with gzip.open(paths["dynamic"], "rt", encoding="utf-8") as f:
        dynamic = json.load(f)
    limits = json.loads(paths["limits"].read_text(encoding="utf-8"))
    contrasts = json.loads(paths["contrasts"].read_text(encoding="utf-8"))
    strongest_b = _parse_strongest_b_component(paths["pilot_csv"])

    docs = list(addresses["documents"])
    if docs != list(dynamic["documents"]) or docs != list(contrasts["doc_order"]):
        raise ValueError("Document order mismatch across archives")

    first_mass = np.asarray(addresses["by_head"]["first"], dtype=np.float64)  # (270, 6)
    energy = np.asarray(addresses["by_head"]["energy"], dtype=np.float64)
    cov_hi = np.asarray(addresses["by_head"]["coverage_upper"], dtype=np.float64)
    dyn_lo = np.asarray(addresses["by_head"]["dynamic_lower"], dtype=np.float64)

    first_after_o = np.zeros((N_HEADS, N_DOCS), dtype=np.float64)
    strongest_before_o = np.zeros((N_HEADS, N_DOCS), dtype=np.float64)
    exec_after_o = np.zeros((N_HEADS, N_DOCS), dtype=np.float64)
    for L in range(N_LAYERS):
        for h in range(HEADS_PER_LAYER):
            idx = L * HEADS_PER_LAYER + h
            rec = contrasts["heads"][f"L{L}.H{h}"]
            first_after_o[idx] = rec["first_after_o"]
            strongest_before_o[idx] = rec["strongest_before_o"]
            exec_after_o[idx] = rec["relative_l2"]

    # fits: raw [doc, head, bank, space] -> [head, doc, bank, space]
    # banks: 0=base, 1=early, 2=older, 3=bands, 4=punctuation
    # spaces: 0=attention, 1=value, 2=output, 3=attention_to_value, 4=attention_to_output, 5=value_to_output
    fits = np.transpose(np.asarray(dynamic["measured"]["fits"], dtype=np.float64), (1, 0, 2, 3))
    wins = np.transpose(np.asarray(dynamic["measured"]["wins"], dtype=np.int64), (1, 0, 2))
    min_k_dyn = np.transpose(np.asarray(dynamic["measured"]["min_k_at_20"], dtype=np.int64), (1, 0))

    lim_units = float(limits["units"])
    lim_att = np.asarray(limits["attention"]["bounds"], dtype=np.float64) / lim_units  # (270, 8)
    lim_out = np.asarray(limits["output"]["bounds"], dtype=np.float64) / lim_units  # (270, 8)

    return {
        "hashes": hashes,
        "documents": docs,
        "report": report,
        "first_mass": first_mass,
        "energy": energy,
        "coverage_upper": cov_hi,
        "dynamic_lower": dyn_lo,
        "first_after_o": first_after_o,
        "strongest_before_o": strongest_before_o,
        "exec_after_o": exec_after_o,
        "strongest_b_name": strongest_b,
        "fits": fits,
        "wins": wins,
        "min_k_dyn": min_k_dyn,
        "lim_att": lim_att,
        "lim_out": lim_out,
    }


def build_30layer_bridge(bundle: dict[str, Any]) -> dict[str, Any]:
    """Build complete 30-layer quantitative FFN <-> Attention beacon bridge table."""
    sparsity = bundle["report"]["all_layers_sparsity"]
    first_mass = bundle["first_mass"]  # (270, 6)
    first_after_o = bundle["first_after_o"]  # (270, 6)
    strongest_before_o = bundle["strongest_before_o"]  # (270, 6)
    strongest_b = bundle["strongest_b_name"]
    fits = bundle["fits"]  # (270, 6, 5, 6)

    rows: list[dict[str, Any]] = []
    for L in range(N_LAYERS):
        sp = sparsity[L]
        sl = slice(L * HEADS_PER_LAYER, (L + 1) * HEADS_PER_LAYER)

        r_pos0 = float(sp["pre_mlp_resid_norm"]["pos0_mean"])
        r_ge1 = float(sp["pre_mlp_resid_norm"]["pos_ge1_mean"])
        m_pos0 = float(sp["mlp_write_norm"]["pos0_mean"])
        m_ge1 = float(sp["mlp_write_norm"]["pos_ge1_mean"])
        rms_pos0 = float(sp["post_rmsnorm_x_norm"]["pos0_mean"])
        rms_ge1 = float(sp["post_rmsnorm_x_norm"]["pos_ge1_mean"])
        inv_rms_pos0 = float(sp["pre_mlp_inv_rms"]["pos0_mean"])

        fm = first_mass[sl]  # (9, 6)
        fo = first_after_o[sl]  # (9, 6)
        lo_o, hi_o = triangle_norm_ratio_bounds(fo)

        # Pre-O V_0 / RMS||z|| bounds where 'first' is strongest component of B
        first_dom_indices = [h for h in range(HEADS_PER_LAYER) if strongest_b[L * 9 + h] == "first"]
        if first_dom_indices:
            sv = strongest_before_o[L * 9 + np.asarray(first_dom_indices)]
            lo_v, hi_v = triangle_norm_ratio_bounds(sv)
            pre_o_first_med = float(np.median(sv))
            pre_o_rho_lo_med = float(np.median(lo_v))
            pre_o_rho_hi_med = float(np.median(hi_v))
        else:
            pre_o_first_med = None
            pre_o_rho_lo_med = None
            pre_o_rho_hi_med = None

        # Beacon regime label
        if L == 2:
            phase = "mini_beacon_writer"
        elif 3 <= L <= 8:
            phase = "mini_beacon_plateau"
        elif L == 9:
            phase = "mini_beacon_canceller"
        elif L == 11:
            phase = "mega_beacon_writer"
        elif 12 <= L <= 27:
            phase = "mega_beacon_plateau"
        elif L == 28:
            phase = "mega_beacon_canceller_1"
        elif L == 29:
            phase = "mega_beacon_canceller_2"
        else:
            phase = "baseline"

        rows.append(
            {
                "layer": L,
                "phase": phase,
                "resid_pos0": r_pos0,
                "resid_ge1": r_ge1,
                "resid_pos0_ratio": r_pos0 / r_ge1,
                "mlp_pos0": m_pos0,
                "mlp_ge1": m_ge1,
                "mlp_pos0_ratio": m_pos0 / m_ge1,
                "post_rms_pos0": rms_pos0,
                "post_rms_ge1": rms_ge1,
                "post_rms_ratio": rms_pos0 / rms_ge1,
                "inv_rms_pos0": inv_rms_pos0,
                "first_attn_mean": float(fm.mean()),
                "first_attn_min_head": float(fm.mean(axis=1).min()),
                "first_attn_max_head": float(fm.mean(axis=1).max()),
                "first_after_o_med": float(np.median(fo)),
                "first_after_o_min": float(fo.min()),
                "first_after_o_max": float(fo.max()),
                "post_o_rho_lo_med": float(np.median(lo_o)),
                "post_o_rho_lo_min": float(lo_o.min()),
                "post_o_rho_lo_max": float(lo_o.max()),
                "post_o_rho_hi_med": float(np.median(hi_o)),
                "first_dom_head_count": len(first_dom_indices),
                "pre_o_first_med": pre_o_first_med,
                "pre_o_rho_lo_med": pre_o_rho_lo_med,
                "pre_o_rho_hi_med": pre_o_rho_hi_med,
                "base_a2o_med": float(np.median(fits[sl, :, 0, 4])),
                "base_v2o_med": float(np.median(fits[sl, :, 0, 5])),
            }
        )

    # Quantitative cross-layer correlations
    log_resid_ratio = np.log10([r["resid_pos0_ratio"] for r in rows])
    log_resid_pos0 = np.log10([r["resid_pos0"] for r in rows])
    first_means = np.array([r["first_attn_mean"] for r in rows], dtype=np.float64)
    fo_meds = np.array([r["first_after_o_med"] for r in rows], dtype=np.float64)
    lo_meds = np.array([r["post_o_rho_lo_med"] for r in rows], dtype=np.float64)
    post_rms_ratios = np.array([r["post_rms_ratio"] for r in rows], dtype=np.float64)

    # Landmark checks for beacon transition layers and high-first contrast heads
    l18_h6_idx = 18 * 9 + 6
    l18_h7_idx = 18 * 9 + 7
    l18_h8_idx = 18 * 9 + 8
    landmarks = {
        "L11_first_attn_mean": rows[11]["first_attn_mean"],
        "L12_first_attn_mean": rows[12]["first_attn_mean"],
        "L28_first_attn_mean": rows[28]["first_attn_mean"],
        "L29_first_attn_mean": rows[29]["first_attn_mean"],
        "L11_resid_pos0": rows[11]["resid_pos0"],
        "L11_mlp_pos0": rows[11]["mlp_pos0"],
        "L12_resid_pos0": rows[12]["resid_pos0"],
        "L28_resid_pos0": rows[28]["resid_pos0"],
        "L28_mlp_pos0": rows[28]["mlp_pos0"],
        "L29_resid_pos0": rows[29]["resid_pos0"],
        "L11_post_rms_ratio": rows[11]["post_rms_ratio"],
        "L12_post_rms_ratio": rows[12]["post_rms_ratio"],
        "L23_post_rms_ratio": rows[23]["post_rms_ratio"],
        "L11_post_o_rho_lo_range": [rows[11]["post_o_rho_lo_min"], rows[11]["post_o_rho_lo_max"]],
        "L11_post_o_rho_lo_med": rows[11]["post_o_rho_lo_med"],
        "L12_post_o_rho_lo_med": rows[12]["post_o_rho_lo_med"],
        "L23_post_o_rho_lo_med": rows[23]["post_o_rho_lo_med"],
        "L18_H6": {
            "first_attn_mean": float(first_mass[l18_h6_idx].mean()),
            "first_after_o_med": float(np.median(first_after_o[l18_h6_idx])),
            "first_after_o_range": [
                float(first_after_o[l18_h6_idx].min()),
                float(first_after_o[l18_h6_idx].max()),
            ],
            "post_o_rho_bounds_med": list(
                triangle_norm_ratio_bounds(float(np.median(first_after_o[l18_h6_idx])))
            ),
            "base_a2o_max": float(fits[l18_h6_idx, :, 0, 4].max()),
        },
        "L18_H7": {
            "first_attn_mean": float(first_mass[l18_h7_idx].mean()),
            "first_after_o_med": float(np.median(first_after_o[l18_h7_idx])),
            "first_after_o_range": [
                float(first_after_o[l18_h7_idx].min()),
                float(first_after_o[l18_h7_idx].max()),
            ],
            "base_a2o_max": float(fits[l18_h7_idx, :, 0, 4].max()),
        },
        "L18_H8": {
            "first_attn_mean": float(first_mass[l18_h8_idx].mean()),
            "first_after_o_med": float(np.median(first_after_o[l18_h8_idx])),
            "first_after_o_range": [
                float(first_after_o[l18_h8_idx].min()),
                float(first_after_o[l18_h8_idx].max()),
            ],
            "post_o_rho_bounds_max_err": list(
                triangle_norm_ratio_bounds(float(first_after_o[l18_h8_idx].max()))
            ),
            "base_a2o_max": float(fits[l18_h8_idx, :, 0, 4].max()),
        },
    }

    return {
        "layers": rows,
        "correlations": {
            "r_log_resid_ratio_vs_first_attn": float(np.corrcoef(log_resid_ratio, first_means)[0, 1]),
            "r_log_resid_pos0_vs_first_attn": float(np.corrcoef(log_resid_pos0, first_means)[0, 1]),
            "r_log_resid_ratio_vs_first_after_o_med": float(np.corrcoef(log_resid_ratio, fo_meds)[0, 1]),
            "r_log_resid_ratio_vs_post_o_rho_lo_med": float(np.corrcoef(log_resid_ratio, lo_meds)[0, 1]),
            "r_post_rms_ratio_vs_first_attn_L11_L26": float(
                np.corrcoef(post_rms_ratios[11:27], first_means[11:27])[0, 1]
            ),
        },
        "landmarks": landmarks,
    }


def classify_270_heads(bundle: dict[str, Any]) -> dict[str, Any]:
    """Partition all 270 SmolLM2-135M heads into 5 mutually exclusive AIM-actionable buckets.

    Hierarchical rules (priority = direct AIM replaceability):
      1. active_pos0_bias:
         first_attn_mean >= 0.50 AND max_doc(first_after_o) <= 0.20.
         (Replaceable by 1 single constant vector O_h V_0 on 6/6 texts.)
      2. early_v_subspace_rescue:
         layer in {0, 1} AND max_doc(base_value_to_output) <= 0.20.
         (Fails attention-space 12-read fit, yet V-space 12-read fit transfers cleanly through O.)
      3. sparse_lag_pointer:
         NOT in (1..2) AND (max_doc(base_a2o) <= 0.20
                            OR (max_doc(older_a2o) <= 0.20 AND min_doc(older_wins) == 20)
                            OR (max_doc(punct_a2o) <= 0.20 AND min_doc(punct_wins) == 20)).
         (Existing 12 reads or verified lag-5..7 / punct reads capture post-O output <= 20%.)
      4. noop_pos0_beacon_sink:
         NOT in (1..3) AND first_attn_mean >= 0.50 AND max_doc(base_a2o) > 0.20.
         (Heavy pos==0 sink whose actual output comes from non-pos0 tokens outside 12-read a2o.)
      5. contextual_open:
         All remaining heads (incl. L4 and non-sink contextual/diffuse heads).
    """
    first_m = bundle["first_mass"]
    first_o = bundle["first_after_o"]
    fits = bundle["fits"]
    wins = bundle["wins"]
    min_k = bundle["min_k_dyn"]

    base_att_max = fits[:, :, 0, 0].max(axis=1)
    base_val_max = fits[:, :, 0, 1].max(axis=1)
    base_out_max = fits[:, :, 0, 2].max(axis=1)
    base_a2o_max = fits[:, :, 0, 4].max(axis=1)
    base_v2o_max = fits[:, :, 0, 5].max(axis=1)
    older_a2o_max = fits[:, :, 2, 4].max(axis=1)
    older_wins_min = wins[:, :, 1].min(axis=1)
    punct_a2o_max = fits[:, :, 4, 4].max(axis=1)
    punct_wins_min = wins[:, :, 3].min(axis=1)

    first_mean = first_m.mean(axis=1)
    fo_max = first_o.max(axis=1)
    fo_med = np.median(first_o, axis=1)

    heads_out: list[dict[str, Any]] = []
    by_bucket: dict[str, list[str]] = {b: [] for b in ALL_BUCKETS}

    for idx in range(N_HEADS):
        L, h = divmod(idx, HEADS_PER_LAYER)
        name = f"L{L}.H{h}"
        if first_mean[idx] >= 0.50 and fo_max[idx] <= 0.20:
            bucket = BUCKET_ACTIVE_BIAS
            subtag = "strict_6of6_const_bias"
        elif L in (0, 1) and base_v2o_max[idx] <= 0.20:
            bucket = BUCKET_EARLY_V_RESCUE
            subtag = "v_subspace_rescued_l0_l1"
        elif (
            base_a2o_max[idx] <= 0.20
            or (older_a2o_max[idx] <= 0.20 and older_wins_min[idx] == 20)
            or (punct_a2o_max[idx] <= 0.20 and punct_wins_min[idx] == 20)
        ):
            bucket = BUCKET_SPARSE_LAG
            if base_a2o_max[idx] <= 0.20:
                subtag = "base12_a2o_sink_mixed" if first_mean[idx] >= 0.50 else "base12_a2o_clean"
            elif older_a2o_max[idx] <= 0.20 and older_wins_min[idx] == 20:
                subtag = "older_lag5_7_20of20"
            else:
                subtag = "punct_20of20"
        elif first_mean[idx] >= 0.50 and base_a2o_max[idx] > 0.20:
            bucket = BUCKET_NOOP_SINK
            if fo_med[idx] >= 0.80:
                subtag = "strict_noop_sink"
            else:
                subtag = "bistable_or_partial_sink"
        else:
            bucket = BUCKET_CONTEXTUAL_OPEN
            subtag = "late_v_subspace_rescue" if base_v2o_max[idx] <= 0.20 else "open_contextual"

        lo_o, hi_o = triangle_norm_ratio_bounds(float(fo_med[idx]))
        rec = {
            "head": name,
            "layer": L,
            "head_in_layer": h,
            "kv_group": f"L{L}.G{h // 3}",
            "bucket": bucket,
            "subtag": subtag,
            "first_attn_mean": float(first_mean[idx]),
            "first_after_o_med": float(fo_med[idx]),
            "first_after_o_max": float(fo_max[idx]),
            "post_o_rho_lo_med": lo_o,
            "post_o_rho_hi_med": hi_o,
            "base_att_max": float(base_att_max[idx]),
            "base_val_max": float(base_val_max[idx]),
            "base_out_max": float(base_out_max[idx]),
            "base_a2o_max": float(base_a2o_max[idx]),
            "base_v2o_max": float(base_v2o_max[idx]),
            "older_a2o_max": float(older_a2o_max[idx]),
            "older_wins_min": int(older_wins_min[idx]),
            "min_k_max": int(min_k[idx].max()),
        }
        heads_out.append(rec)
        by_bucket[bucket].append(name)

    counts = {b: len(by_bucket[b]) for b in ALL_BUCKETS}
    sink_layers = sorted({r["layer"] for r in heads_out if r["bucket"] == BUCKET_NOOP_SINK})
    strict_sinks = sum(1 for r in heads_out if r["subtag"] == "strict_noop_sink")
    bistable_sinks = [r["head"] for r in heads_out if r["subtag"] == "bistable_or_partial_sink"]
    sink_v_rescued = [
        r["head"] for r in heads_out if r["bucket"] == BUCKET_NOOP_SINK and r["base_v2o_max"] <= 0.20
    ]

    return {
        "counts": counts,
        "total": sum(counts.values()),
        "by_bucket": by_bucket,
        "heads": heads_out,
        "diagnostics": {
            "sink_min_layer": min(sink_layers) if sink_layers else None,
            "sink_max_layer": max(sink_layers) if sink_layers else None,
            "strict_noop_sink_count": strict_sinks,
            "bistable_or_partial_sinks": bistable_sinks,
            "sink_v_rescued_heads": sink_v_rescued,
            "older_lag5_7_winners": [
                r["head"] for r in heads_out if r["subtag"] == "older_lag5_7_20of20"
            ],
            "punct_20of20_winners": [
                r["head"] for r in heads_out if r["subtag"] == "punct_20of20"
            ],
        },
    }


# ---------------------------------------------------------------------------
# Part 2: Exact Interoperability Adapter (GroupPositionDiagnostic <-> address_cells)
#         + Compact <= 64 B/head Post-O V_0 Norm-Ratio & Bias Extension
# ---------------------------------------------------------------------------


def diagnostic_to_address_cells(diag: ap.GroupPositionDiagnostic) -> np.ndarray:
    """Exact projection from Wave-1 GroupPositionDiagnostic (1,180 B) to Codex's
    netdbg/address_cells.block_sums [H, 2] FP64 format:
      col 0 = sum_q (1 - m_out[h, q])  == sum_q union_mass[h, q]
      col 1 = sum_q e0[h, q]           == sum_q within_cell_dev_sq[h, q].
    """
    m = diag.metrics.astype(np.float64)  # [H, Q, 6]
    n_heads, n_queries, _ = m.shape
    out = np.zeros((n_heads, 2), dtype=np.float64)
    out[:, 0] = float(n_queries) - np.sum(m[:, :, 4], axis=1)
    out[:, 1] = np.sum(m[:, :, 1], axis=1)
    return out


def pack_address_cells_fp64(cells: np.ndarray) -> bytes:
    """Serialize [H, 2] FP64 address_cells array in canonical little-endian (<f8)."""
    arr = np.asarray(cells, dtype="<f8")
    if arr.ndim != 2 or arr.shape[1] != 2 or not np.isfinite(arr).all():
        raise ValueError("Expected finite [H, 2] FP64 address_cells array")
    return arr.tobytes()


def unpack_address_cells_fp64(data: bytes, n_heads: int = 3) -> np.ndarray:
    """Deserialize canonical little-endian (<f8) [H, 2] address_cells bytes."""
    expected = n_heads * 2 * 8
    if len(data) != expected:
        raise ValueError(f"Expected {expected} bytes for {n_heads} heads, got {len(data)}")
    arr = np.frombuffer(data, dtype="<f8").reshape(n_heads, 2).copy()
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite entries in address_cells payload")
    return arr


def address_cells_to_class1_summary(
    cells: np.ndarray,
    energy: np.ndarray,
    n_queries: int = 16,
    l2_thresh: float = 0.20,
) -> list[dict[str, Any]]:
    """Extract all information recoverable from Codex's 2-FP64 address_cells + energy.

    Cleanly resolves Class I (dynamic_rel_l2 <= l2_thresh) vs non-Class-I, while
    explicitly marking non-Class-I heads as UNRESOLVED_II_OR_III (cannot separate
    sparse new pointers from diffuse attention without per-position e1/e3).
    """
    arr = np.asarray(cells, dtype=np.float64)
    e = np.asarray(energy, dtype=np.float64).ravel()
    if arr.ndim != 2 or arr.shape != (e.size, 2):
        raise ValueError("Incompatible shapes for cells [H, 2] and energy [H]")
    summaries: list[dict[str, Any]] = []
    for h in range(e.size):
        dyn_l2 = math.sqrt(max(0.0, float(arr[h, 1])) / max(float(e[h]), 1e-30))
        mean_union = float(arr[h, 0]) / float(n_queries)
        label = "CLASS_I" if dyn_l2 <= l2_thresh else "UNRESOLVED_II_OR_III"
        summaries.append(
            {
                "head_idx": h,
                "mean_union_mass": mean_union,
                "dynamic_rel_l2": dyn_l2,
                "class_from_cells_only": label,
            }
        )
    return summaries


@dataclass(frozen=True)
class PostOV0HeadRecord:
    """Compact <= 64 B/head (exact 52 B standalone) post-O V_0 norm-ratio & bias record.

    Binary layout (52 bytes, little-endian):
      - Header (8 B): magic b"POV0" (4B), version u8, flags u8, layer u8, head u8
      - Payload (40 B): 10 x float32 scalars
      - Trailer (4 B): IEEE CRC32 (u32) over bytes [0:48]
    """

    layer: int
    head: int
    flags: int
    first_attn_mean: float
    v0_over_rms_vq: float
    v0_over_rms_zq: float
    ov0_over_rms_oz: float
    first_post_o_rel_l2: float
    non0_post_o_rel_rms: float
    pos0_contrib_share: float
    cos_ov0_mean_oz: float
    attn_to_o_rel_l2: float
    rms_oz: float

    @property
    def role(self) -> str:
        if self.flags & FLAG_ACTIVE_POS0_BIAS:
            return "ACTIVE_POS0_BIAS"
        if self.flags & FLAG_NOOP_POS0_SINK:
            return "NOOP_POS0_SINK"
        if self.flags & FLAG_PARTIAL_OR_BISTABLE:
            return "PARTIAL_OR_BISTABLE_SINK"
        return "NON_POS0_HEAD"

    def pack_binary(self) -> bytes:
        hdr = struct.pack(
            "<4sBBBB",
            POV0_MAGIC,
            POV0_VERSION,
            self.flags & 0xFF,
            self.layer & 0xFF,
            self.head & 0xFF,
        )
        vals = struct.pack(
            "<10f",
            float(self.first_attn_mean),
            float(self.v0_over_rms_vq),
            float(self.v0_over_rms_zq),
            float(self.ov0_over_rms_oz),
            float(self.first_post_o_rel_l2),
            float(self.non0_post_o_rel_rms),
            float(self.pos0_contrib_share),
            float(self.cos_ov0_mean_oz),
            float(self.attn_to_o_rel_l2),
            float(self.rms_oz),
        )
        body = hdr + vals
        crc = zlib.crc32(body) & 0xFFFFFFFF
        raw = body + struct.pack("<I", crc)
        if len(raw) != POV0_RECORD_BYTES:
            raise AssertionError(f"Expected {POV0_RECORD_BYTES} bytes, got {len(raw)}")
        return raw

    @classmethod
    def unpack_binary(cls, data: bytes) -> "PostOV0HeadRecord":
        if len(data) != POV0_RECORD_BYTES:
            raise ValueError(f"Expected {POV0_RECORD_BYTES} bytes, got {len(data)}")
        body, crc_bytes = data[:-4], data[-4:]
        expected_crc = struct.unpack("<I", crc_bytes)[0]
        if (zlib.crc32(body) & 0xFFFFFFFF) != expected_crc:
            raise ValueError("CRC32 mismatch in PostOV0HeadRecord")
        magic, ver, flags, layer, head = struct.unpack("<4sBBBB", body[:8])
        if magic != POV0_MAGIC or ver != POV0_VERSION:
            raise ValueError("Invalid magic or version in PostOV0HeadRecord")
        vals = struct.unpack("<10f", body[8:48])
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("Nonfinite scalar in PostOV0HeadRecord")
        return cls(
            layer=int(layer),
            head=int(head),
            flags=int(flags),
            first_attn_mean=vals[0],
            v0_over_rms_vq=vals[1],
            v0_over_rms_zq=vals[2],
            ov0_over_rms_oz=vals[3],
            first_post_o_rel_l2=vals[4],
            non0_post_o_rel_rms=vals[5],
            pos0_contrib_share=vals[6],
            cos_ov0_mean_oz=vals[7],
            attn_to_o_rel_l2=vals[8],
            rms_oz=vals[9],
        )


def compute_post_o_v0_record(
    geom: ap.VennGeometry,
    attention: np.ndarray,
    values: np.ndarray,
    o_proj: np.ndarray,
    *,
    layer: int = 0,
    head: int = 0,
    first_mass_thresh: float = 0.50,
    bias_l2_thresh: float = 0.20,
    sink_l2_thresh: float = 0.50,
) -> PostOV0HeadRecord:
    """Compute compact 52-byte PostOV0HeadRecord from attention [Q, T], values [T, d_h],
    and head output projection o_proj [d_model, d_h].

    Also computes attn_to_o_rel_l2 by fitting per-query 12-read attention weights
    and transferring those exact weights through V and O_h.
    """
    att = np.asarray(attention, dtype=np.float64)
    val = np.asarray(values, dtype=np.float64)
    op = np.asarray(o_proj, dtype=np.float64)
    if att.shape != (geom.n_queries, geom.t):
        raise ValueError(f"Expected attention shape {(geom.n_queries, geom.t)}, got {att.shape}")
    if val.ndim != 2 or val.shape[0] != geom.t:
        raise ValueError(f"Expected values shape {(geom.t, 'd_h')}, got {val.shape}")
    if op.ndim != 2 or op.shape[1] != val.shape[1]:
        raise ValueError(f"Expected o_proj shape {('d_model', val.shape[1])}, got {op.shape}")

    q_count = geom.n_queries
    z = att @ val  # [Q, d_h]
    oz = z @ op.T  # [Q, d_model]
    v0 = val[0]  # [d_h]
    ov0 = op @ v0  # [d_model]

    a0 = att[:, 0]  # [Q]
    first_attn_mean = float(np.mean(a0))
    v_q = val[geom.queries]  # [Q, d_h]
    rms_vq = math.sqrt(float(np.mean(np.sum(v_q * v_q, axis=1))))
    rms_zq = math.sqrt(float(np.mean(np.sum(z * z, axis=1))))
    rms_oz = math.sqrt(float(np.mean(np.sum(oz * oz, axis=1))))

    norm_v0 = float(np.linalg.norm(v0))
    norm_ov0 = float(np.linalg.norm(ov0))
    v0_over_rms_vq = norm_v0 / max(rms_vq, 1e-30)
    v0_over_rms_zq = norm_v0 / max(rms_zq, 1e-30)
    ov0_over_rms_oz = norm_ov0 / max(rms_oz, 1e-30)

    oz_norm_f = float(np.linalg.norm(oz))
    diff_first = ov0[None, :] - oz
    first_post_o_rel_l2 = float(np.linalg.norm(diff_first)) / max(oz_norm_f, 1e-30)

    pos0_contrib = a0[:, None] * ov0[None, :]  # [Q, d_model]
    non0_residual = oz - pos0_contrib
    pos0_contrib_share = float(np.linalg.norm(pos0_contrib)) / max(oz_norm_f, 1e-30)
    non0_post_o_rel_rms = float(np.linalg.norm(non0_residual)) / max(oz_norm_f, 1e-30)

    mean_oz = np.mean(oz, axis=0)
    denom_cos = norm_ov0 * float(np.linalg.norm(mean_oz))
    cos_ov0_mean_oz = float(np.dot(ov0, mean_oz) / denom_cos) if denom_cos > 1e-30 else 0.0

    # Attention-fitted 12-read projection transferred through V -> O_h
    a_proj = np.zeros_like(att)
    for row in range(q_count):
        a_row = att[row]
        s_pos = geom.S_positions[row]
        b_pos = geom.B_positions[row]
        r_pos = geom.R_positions[row]
        a_proj[row, s_pos] = a_row[s_pos]
        if b_pos.size > 0:
            a_proj[row, b_pos] = float(np.mean(a_row[b_pos]))
        a_proj[row, r_pos] = float(np.mean(a_row[r_pos]))
    oz_a2o = (a_proj @ val) @ op.T
    attn_to_o_rel_l2 = float(np.linalg.norm(oz - oz_a2o)) / max(oz_norm_f, 1e-30)

    flags = 0
    if first_attn_mean >= first_mass_thresh:
        flags |= FLAG_HIGH_FIRST_MASS
        if first_post_o_rel_l2 <= bias_l2_thresh:
            flags |= FLAG_ACTIVE_POS0_BIAS
        elif first_post_o_rel_l2 >= sink_l2_thresh and non0_post_o_rel_rms >= 0.50:
            flags |= FLAG_NOOP_POS0_SINK
        else:
            flags |= FLAG_PARTIAL_OR_BISTABLE

    return PostOV0HeadRecord(
        layer=layer,
        head=head,
        flags=flags,
        first_attn_mean=first_attn_mean,
        v0_over_rms_vq=v0_over_rms_vq,
        v0_over_rms_zq=v0_over_rms_zq,
        ov0_over_rms_oz=ov0_over_rms_oz,
        first_post_o_rel_l2=first_post_o_rel_l2,
        non0_post_o_rel_rms=non0_post_o_rel_rms,
        pos0_contrib_share=pos0_contrib_share,
        cos_ov0_mean_oz=cos_ov0_mean_oz,
        attn_to_o_rel_l2=attn_to_o_rel_l2,
        rms_oz=rms_oz,
    )


def pack_joint_group_diagnostic(
    diag: ap.GroupPositionDiagnostic,
    post_o_records: list[PostOV0HeadRecord],
) -> bytes:
    """Pack joint 1,336 B (1.30 KiB << 4 KiB) group bundle:
      - GroupPositionDiagnostic binary (1,180 B)
      - 3 x PostOV0HeadRecord binary (156 B = 52 B/head <= 64 B/head).
    """
    n_heads = int(diag.metrics.shape[0])
    if len(post_o_records) != n_heads:
        raise ValueError(f"Expected {n_heads} PostOV0HeadRecords, got {len(post_o_records)}")
    return diag.pack_binary() + b"".join(r.pack_binary() for r in post_o_records)


def unpack_joint_group_diagnostic(
    data: bytes,
    n_heads: int = 3,
) -> tuple[ap.GroupPositionDiagnostic, list[PostOV0HeadRecord]]:
    """Unpack joint group bundle with full CRC32 verification on every sub-record."""
    ext_bytes = n_heads * POV0_RECORD_BYTES
    if len(data) <= ext_bytes:
        raise ValueError("Truncated joint diagnostic bundle")
    diag_raw = data[:-ext_bytes]
    ext_raw = data[-ext_bytes:]
    diag = ap.GroupPositionDiagnostic.unpack_binary(diag_raw)
    records = [
        PostOV0HeadRecord.unpack_binary(
            ext_raw[i * POV0_RECORD_BYTES : (i + 1) * POV0_RECORD_BYTES]
        )
        for i in range(n_heads)
    ]
    return diag, records


def build_synthetic_l18_g2_twins() -> dict[str, Any]:
    """Synthetic L18.G2 twin benchmark sharing ONE KV matrix V (tiny V_0 = 0.02 vs ||V_q|| ~ 1.0):
      - Head 0 (L18.H6-type): No-op pos0 beacon sink (a0=0.89, 0.11 on q-20, tiny O_h V_0 -> r_first ~ 1.01)
      - Head 1 (L18.H8-type): Active constant pos0 bias (a0=0.9999, 0.0001 on q-20 -> r_first < 0.01)
      - Head 2 (O-projected bias twin): IDENTICAL attention matrix A as Head 0 (a0=0.89, 0.11 on q-20!),
        so BOTH GroupPositionDiagnostic AND address_cells are bit-for-bit identical to Head 0,
        yet O_h amplifies V_0 and suppresses V_{>0} -> ACTIVE_POS0_BIAS (r_first < 0.15)!
    """
    rng = np.random.default_rng(18061808)
    ids = np.arange(ap.DEFAULT_HORIZON, dtype=np.int64)
    marks = np.zeros(ap.DEFAULT_HORIZON, dtype=bool)
    geom = ap.VennGeometry(ids, marks, start=ap.DEFAULT_START_Q)
    Q, T = geom.n_queries, geom.t
    d_h, d_model = 64, 128

    # Shared KV value matrix V [T, d_h]: pos 0 sits strictly in coordinate 0 with tiny norm 0.02;
    # pos >= 1 live in orthogonal coordinates 1..63 with unit norm 1.0.
    V = np.zeros((T, d_h), dtype=np.float64)
    V[0, 0] = 0.02
    rest = rng.normal(size=(T - 1, d_h - 1))
    rest /= np.linalg.norm(rest, axis=1, keepdims=True)
    V[1:, 1:] = rest

    # Build 3-head group attention [Q, T, 3]
    A = np.zeros((Q, T, 3), dtype=np.float64)
    for row, q in enumerate(geom.queries.tolist()):
        # Head 0 (L18.H6 no-op sink)
        A[row, 0, 0] = 0.89
        A[row, q - 20, 0] = 0.11
        # Head 1 (L18.H8 active constant bias)
        A[row, 0, 1] = 0.9999
        A[row, q - 20, 1] = 0.0001
        # Head 2 (IDENTICAL attention matrix A as Head 0, separated ONLY by O_h!)
        A[row, :, 2] = A[row, :, 0]

    # Orthogonal head projections O_0, O_1, O_2 [d_model, d_h]
    q_mat, _ = np.linalg.qr(rng.normal(size=(d_model, d_h)))
    O_sink = q_mat.copy()  # isotropic O: tiny V_0 stays tiny
    O_bias = q_mat.copy()  # isotropic O: a0=0.9999 makes V_0 dominate
    O_amp_v0 = q_mat.copy()
    O_amp_v0[:, 0] *= 50.0  # amplifies pos0 beacon axis
    O_amp_v0[:, 1:] *= 0.05  # suppresses non-pos0 coordinates

    diag = ap.compute_group_diagnostic(geom, A)
    cells_adapter = diagnostic_to_address_cells(diag)
    records = [
        compute_post_o_v0_record(geom, A[:, :, 0], V, O_sink, layer=18, head=6),
        compute_post_o_v0_record(geom, A[:, :, 1], V, O_bias, layer=18, head=8),
        compute_post_o_v0_record(geom, A[:, :, 2], V, O_amp_v0, layer=18, head=7),
    ]
    joint_bytes = pack_joint_group_diagnostic(diag, records)

    return {
        "geometry": geom,
        "attention": A,
        "values": V,
        "o_projs": [O_sink, O_bias, O_amp_v0],
        "diagnostic": diag,
        "cells_adapter": cells_adapter,
        "post_o_records": records,
        "joint_bytes": joint_bytes,
        "per_head_ext_bytes": [len(r.pack_binary()) for r in records],
    }
