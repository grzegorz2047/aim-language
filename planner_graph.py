"""Plan dwóch stanowisk. Wagi SafeTensors i niezależny graf ONNX w formacie AIM 5."""

from functools import lru_cache

import numpy as np


MAX_JOBS = 24
RECORD_BYTES = MAX_JOBS + 3
SLOTS = MAX_JOBS * 255 // 2 + 1
MODES = ("reference", "fast", "exact")
UNKNOWN, OPTIMAL, INFEASIBLE = 0, 1, 2
NONE, DEADLINE, LPT, REPAIR, LEARNED, EXACT = range(6)
PROPOSER = "proposer.weight"


@lru_cache(maxsize=6)
def _constants(mode, propose):
    tensors = {
        "plan.mode": np.array(MODES.index(mode), np.int64),
        "plan.jobs": np.arange(1, MAX_JOBS + 1, dtype=np.int64),
        "plan.bits": 1 << np.arange(MAX_JOBS, dtype=np.int64),
        "plan.units": np.arange(1, 256, dtype=np.int64),
    }
    if mode != "fast":
        tensors["plan.slots"] = np.arange(SLOTS, dtype=np.int64)
    if mode != "reference":
        tensors["plan.paths"] = np.array([LPT, REPAIR] + [LEARNED] * (8 if propose else 0),
                                         dtype=np.int64)
    for tensor in tensors.values():
        tensor.flags.writeable = False
    return tensors


def _check_weight(w):
    if (not isinstance(w, np.ndarray) or w.shape != (8, MAX_JOBS) or w.dtype != np.float32
            or not np.isfinite(w).all() or np.signbit(w).any() or w.max() > 255 or (w != np.trunc(w)).any()):
        raise ValueError(f"{PROPOSER} wymaga float32[8,24] z wartościami całkowitymi 0…255.")


def build_plan(*, mode="exact", proposal=None, budget=SLOTS):
    """Zwróć bajty programu SafeTensors i ONNX. Budżet to pojemność tabeli DP w pozycjach."""
    if mode not in MODES:
        raise ValueError("Tryb planowania to reference, fast lub exact.")
    if type(budget) is not int or budget < 0 or (mode != "fast" and budget < SLOTS):
        raise ValueError(f"Dokładne planowanie wymaga budżetu {SLOTS} pozycji.")
    tensors = dict(_constants(mode, proposal is not None))
    if proposal is not None:
        if mode == "reference":
            raise ValueError("Tryb reference nie używa sieci proponującej przydziały.")
        if not isinstance(proposal, dict) or set(proposal) != {PROPOSER}:
            raise ValueError(f"Oczekiwano zestawu wag z jednym tensorem {PROPOSER}.")
        _check_weight(proposal[PROPOSER])
        tensors[PROPOSER] = np.array(proposal[PROPOSER], order="C", copy=True)

    from safetensors.numpy import save
    from planner_graph_onnx import export

    metadata = {"aim.format": "5", "aim.kind": "plan", "aim.mode": mode}
    return save(tensors, metadata=metadata), export(tensors, mode, metadata)


def build_verifier():
    """Wyeksportuj samodzielny graf do kontroli także cudzych masek przydziału."""
    from planner_graph_onnx import export

    return export(_constants("fast", False), None, {"aim.format": "5", "aim.kind": "verifier"})


def _mode(tensors):
    value = tensors.get("plan.mode")
    if (not isinstance(value, np.ndarray) or value.dtype != np.int64 or value.shape != ()
            or not 0 <= value.item() < len(MODES)):
        raise ValueError("Niepoprawny tryb grafu planowania.")
    mode = MODES[value.item()]
    propose = PROPOSER in tensors
    fixed = _constants(mode, propose)
    if tensors.keys() - {PROPOSER} != fixed.keys() or any(
            tensors[k].dtype != v.dtype or not np.array_equal(tensors[k], v)
            for k, v in fixed.items()):
        raise ValueError("Niepoprawne stałe grafu planowania.")
    if propose:
        if mode == "reference":
            raise ValueError("Tryb reference nie używa sieci proponującej przydziały.")
        _check_weight(tensors[PROPOSER])
    return mode


def _decode(tensors, record):
    if isinstance(record, (bytes, bytearray)):
        record = np.frombuffer(record, np.uint8)
    if (not isinstance(record, np.ndarray) or record.dtype != np.uint8
            or record.shape != (RECORD_BYTES,)):
        raise ValueError("Podaj jeden rekord uint8[27].")
    values = record.astype(np.int64)
    n = values[0]
    jobs = values[tensors["plan.jobs"]]
    if n > MAX_JOBS or not np.array_equal(jobs > 0, tensors["plan.jobs"] <= n):
        return None
    deadline = values[-2] + values[-1] * 256
    total = jobs.sum()
    # Dla pustej kolejki granica wynosi 0 dla każdego dodatniego dzielnika.
    units = tensors["plan.units"]
    gcd = np.gcd.reduce(jobs, initial=0) or 1
    unit = units[gcd - 1]
    lower = max(jobs.max(), unit * ((total // unit + 1) // 2))
    return jobs, n, total, lower, deadline


def _loads(tensors, args, masks):
    jobs, n, total, lower, deadline = args
    bits = tensors["plan.bits"]
    valid = (masks >= 0) & (masks < (1 << n))
    selected = (np.where(valid, masks, 0)[:, None] // bits) % 2
    a = (selected * jobs).sum(axis=1)
    b = total - a
    minutes = np.maximum(a, b)
    return a, b, minutes, valid & (minutes == lower) & (minutes <= deadline)


def verify_masks(record, masks):
    """Dla każdej maski sprawdź format, termin i osiągnięcie dolnego ograniczenia."""
    masks = np.asarray(masks)
    if masks.dtype != np.int64 or masks.ndim != 1:
        raise ValueError("Maski muszą być wektorem int64.")
    tensors = _constants("fast", False)
    args = _decode(tensors, record)
    if args is None:
        return np.zeros(masks.shape, dtype=np.bool_)
    return _loads(tensors, args, masks)[-1]


def _exact(tensors, args):
    """Dodatnia pozycja w tablicy to przydział zakodowany jako maska + 1."""
    jobs, n, total, _, _ = args
    width = total // 2 + 1
    slots = tensors["plan.slots"][:width]
    memory = (slots == 0).astype(np.int64)
    for i in range(n):
        t = jobs[i]
        # Obie strony odczytują stan sprzed tego kroku. Pracę wolno wybrać tylko raz.
        previous = memory[:-t]
        keep = memory[t:]
        memory[t:] = np.where((keep == 0) & (previous != 0),
                              previous + tensors["plan.bits"][i], keep)
    return memory[np.flatnonzero(memory)[-1]] - 1


def _repair(jobs, bits, masks, delta):
    """Zmień co najwyżej jedną parę w każdym wierszu. Kolumna 0 to przeniesienie."""
    heavy_a = delta > 0
    side_a = (masks[:, None] // bits) % 2
    heavy = (side_a == heavy_a[:, None]) & (jobs > 0)
    light = (side_a != heavy_a[:, None]) & (jobs > 0)
    targets = np.concatenate((np.ones((len(masks), 1), dtype=bool), light), axis=1)
    eligible = heavy[:, :, None] & targets[:, None, :]
    moves = 2 * (jobs[:, None] - np.r_[0, jobs])
    gap = np.abs(delta)
    costs = np.where(eligible, np.abs(gap[:, None, None] - moves), 65536)
    flat = costs.reshape(len(masks), -1)
    choice = flat.argmin(axis=1)
    i, j = divmod(choice, MAX_JOBS + 1)
    flips = bits[i] - np.r_[0, bits][j]
    return np.where(flat.min(axis=1) < gap, masks + np.where(heavy_a, -flips, flips), masks)


def _candidates(tensors, args):
    jobs, n, _, _, _ = args
    bits = tensors["plan.bits"]
    scores = jobs[None, :].astype(np.float32)
    if PROPOSER in tensors:
        learned = np.maximum(0, scores + tensors[PROPOSER])
        scores = np.concatenate((scores, learned), axis=0)
    # Mnożnik 32 zachowuje kolejność całkowitych ocen, a indeks rozstrzyga remis.
    scores = np.where(jobs != 0, scores, 0)
    order = np.argsort(tensors["plan.jobs"] - scores * 32, axis=1)
    masks = np.zeros(len(scores), dtype=np.int64)
    delta = np.zeros_like(masks)
    for i in order.T[:n]:
        to_a = delta <= 0
        masks += np.where(to_a, bits[i], 0)
        delta += np.where(to_a, jobs[i], -jobs[i])
    return np.concatenate((masks[:1], _repair(jobs, bits, masks, delta)))


def _answer(verdict, path, mask=0, a=0, b=0, status=0):
    return (np.array([verdict, mask, a, b, max(a, b)], np.int64),
            np.int64(path), np.int64(status))


def run_plan(tensors, record):
    """Oblicz (wynik, droga, status) wyłącznie w NumPy, bez kompilatora ani ONNX."""
    mode = _mode(tensors)
    args = _decode(tensors, record)
    if args is None:
        return _answer(UNKNOWN, NONE, status=1)
    _, _, _, lower, deadline = args
    if deadline < lower:
        return _answer(INFEASIBLE, DEADLINE)
    if mode != "reference":
        masks = _candidates(tensors, args)
        a, b, _, proved = _loads(tensors, args, masks)
        if proved.any():
            i = proved.argmax()
            return _answer(OPTIMAL, tensors["plan.paths"][i], masks[i], a[i], b[i])
        if mode == "fast":
            return _answer(UNKNOWN, NONE)
    masks = np.array([_exact(tensors, args)], dtype=np.int64)
    a, b, minutes, _ = _loads(tensors, args, masks)
    if minutes[0] > deadline:
        return _answer(INFEASIBLE, EXACT)
    return _answer(OPTIMAL, EXACT, masks[0], a[0], b[0])
