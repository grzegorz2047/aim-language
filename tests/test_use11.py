"""Testy uzytkowych przykladow AIM 10.1 / 10.2 / 11.0 (examples/use11)."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import re
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "examples" / "use11"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aim_extensions import Artifact, compile_pair
from examples.use11 import koszyk_demo, pranie_demo, raport_demo

RWIRE = struct.Struct("<HHBB4H4H4H4B")
BWIRE = koszyk_demo.BASKET_WIRE


def oracle_pranie(run, streak, alarm, offline, persisted, event):
    flags_ok = run <= 1 and streak <= 2 and alarm <= 1 and offline <= 1 and persisted <= 1
    event_ok = event in (0, 1, 2, 7, 8)
    consistent = not (run == 0 and (streak > 0 or alarm == 1))
    if not (flags_ok and event_ok and consistent):
        return "REFUSE"
    if event == 0:
        return f"WAIT state={run},0,{alarm},1"
    if event == 8:
        new_alarm = 1 if (persisted == 1 and alarm == 1) else 0
        return f"SYNC state={persisted},0,{new_alarm},0"
    if event == 1:
        return "WAIT state=0,0,0,0"
    if event == 2:
        return "WAIT state=1,0,0,0"
    # event == 7
    if run == 0:
        return "IGNORE state=0,0,0,0" if offline == 1 else "WAIT state=0,0,0,0"
    if alarm == 1:
        return "WAIT state=1,2,1,0"
    if offline == 0 and streak >= 1:
        return "ALARM state=1,2,1,0"
    return "PENDING state=1,1,0,0"


def oracle_raport(pdoc, pver, cut, alive, docs, vers, vals, trusts):
    if (cut > 1 or alive > 1 or any(t > 1 for t in trusts)
            or (pdoc == 0 and (pver != 0 or alive != 0))
            or (pdoc > 0 and pver == 0)
            or any(d == 0 and v != 0 for d, v in zip(docs, vers))):
        return "REFUSE"
    if pdoc == 0:
        return "ASK Wybierz i przypnij raport zrodlowy"
    if alive == 0:
        return f"ASK Usunieto przypiety raport {pdoc} v{pver}. Wskaz nowe zrodlo"
    matches = [i for i in range(4) if docs[i] == pdoc and vers[i] == pver and trusts[i] == 1]
    if not matches:
        return f"ASK Brak przypietego raportu {pdoc} v{pver} w wynikach"
    found_vals = {vals[i] for i in matches}
    if len(found_vals) > 1:
        return "REFUSE sprzeczne cytaty"
    suffix = " [po skroceniu]" if cut == 1 else ""
    return f"PINNED doc={pdoc} v{pver} val={next(iter(found_vals))}{suffix}"


def oracle_koszyk(ua, pa, qa, sa, ub, pb, qb, sb, uc, pc, qc, sc):
    def slot_ok(u, p, q, s):
        return 1 <= u <= 3 and 1 <= p <= 30000 and 1 <= q <= 30000 and 1 <= s <= 6

    c_empty = (uc, pc, qc, sc) == (0, 0, 0, 0)
    c_full = slot_ok(uc, pc, qc, sc)
    if not (slot_ok(ua, pa, qa, sa) and slot_ok(ub, pb, qb, sb) and (c_empty or c_full)):
        return "REFUSE"
    if ua != ub or (c_full and uc != ua):
        return "REFUSE rozne jednostki"
    offers = [(pa, qa, sa), (pb, qb, sb)] + ([(pc, qc, sc)] if c_full else [])
    rates = [Fraction(p, q) for p, q, _ in offers]
    best = min(rates)
    winners = [i for i, r in enumerate(rates) if r == best]
    prefix = "REMIS " if len(winners) > 1 else "WYBOR "
    names = " = ".join(koszyk_demo.SHOPS[offers[i][2]] for i in winners)
    p, q, _ = offers[winners[0]]
    mult = 1 if ua == 3 else 100
    per = (p * mult + q // 2) // q
    unit_text = {1: "100 g", 2: "100 ml", 3: "1 szt"}[ua]
    return f"{prefix}{names} | {per // 100},{per % 100:02d} zl / {unit_text}"


def _run_pair(safe, onnx, batch):
    s_ports = safe.run(batch)
    o_ports = onnx.run(batch)
    for x, y in zip(s_ports, o_ports, strict=True):
        np.testing.assert_array_equal(x, y, strict=True)
    out, length, status = s_ports
    assert not np.any(status), f"Niezerowy status: {status}"
    return [bytes(row[:int(n)]) for row, n in zip(out, length)]


class Use11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {
            name: (Artifact.open(HERE / f"{name}.safetensors"), Artifact.open(HERE / f"{name}.onnx"))
            for name in ("pranie", "raport", "koszyk", "skrot")
        }

    def test_artifacts_match_sources(self):
        self.assertEqual((HERE / "skroty.safetensors").read_bytes(), koszyk_demo.initial_weights())
        for name in ("pranie", "raport", "koszyk", "skrot"):
            pair = compile_pair((HERE / f"{name}.aim").read_text("utf-8"), HERE)
            for blob, ext in zip(pair, ("safetensors", "onnx"), strict=True):
                self.assertEqual(blob, (HERE / f"{name}.{ext}").read_bytes(), f"{name}.{ext}")

    def test_pranie_exhaustive_domain_and_invalid(self):
        safe, onnx = self.models["pranie"]
        cases = list(product((0, 1), (0, 1, 2), (0, 1), (0, 1), (0, 1), (0, 1, 2, 7, 8)))
        cases.extend([
            (2, 0, 0, 0, 0, 1),
            (0, 3, 0, 0, 0, 7),
            (0, 0, 2, 0, 0, 1),
            (0, 0, 0, 2, 0, 0),
            (0, 0, 0, 0, 2, 8),
            (0, 0, 0, 0, 0, 3),
            (0, 0, 0, 0, 0, 255),
            (255, 255, 255, 255, 255, 255),
        ])
        batch = np.array(cases, np.uint8)
        texts = [b.decode("utf-8") for b in _run_pair(safe, onnx, batch)]
        for row, text in zip(cases, texts, strict=True):
            self.assertEqual(text, oracle_pranie(*row), row)

    def test_pranie_history_replay_preserves_file(self):
        history = HERE / "pranie_historia.csv"
        before = sha256(history.read_bytes()).hexdigest()
        res_onnx = pranie_demo.replay(history, HERE / "pranie.onnx")
        res_safe = pranie_demo.replay(history, HERE / "pranie.safetensors")
        self.assertEqual(res_onnx, res_safe)
        self.assertEqual(res_onnx["A_reconnect_false"]["alarms"], 0)
        self.assertEqual(res_onnx["A_reconnect_false"]["ignored"], 1)
        self.assertEqual(res_onnx["B_normal_cycle"]["alarms"], 1)
        self.assertEqual(res_onnx["C_offline_mid_cycle"]["alarms"], 1)
        self.assertEqual(res_onnx["D_restart_with_persist"]["alarms"], 1)
        self.assertEqual(res_onnx["D_restart_without_persist"]["alarms"], 0)
        self.assertEqual(sha256(history.read_bytes()).hexdigest(), before)

    def test_pranie_restart_after_alarm_dedup(self):
        safe, onnx = self.models["pranie"]
        # Gdy aplikacja zachowa prev_alarm_sent=1 przez restart, drugi ciag 7,7 nie dubluje ALARM.
        with_flag = [
            (1, 2, 1, 0, 1, 8),  # restart z zachowanym prev_alarm_sent=1 -> SYNC state=1,0,1,0
            (1, 0, 1, 0, 1, 7),  # WAIT state=1,2,1,0
            (1, 2, 1, 0, 1, 7),  # WAIT state=1,2,1,0
        ]
        # Gdy restart wyzeruje RAM (prev_alarm_sent=0) i zachowa tylko persisted_run=1, ALARM wraca.
        without_flag = [
            (0, 0, 0, 0, 1, 8),  # restart bez prev_alarm_sent -> SYNC state=1,0,0,0
            (1, 0, 0, 0, 1, 7),  # PENDING state=1,1,0,0
            (1, 1, 0, 0, 1, 7),  # ALARM state=1,2,1,0
        ]
        out_with = [b.decode("utf-8") for b in _run_pair(safe, onnx, np.array(with_flag, np.uint8))]
        out_without = [b.decode("utf-8") for b in _run_pair(safe, onnx, np.array(without_flag, np.uint8))]
        self.assertFalse(any(line.startswith("ALARM") for line in out_with))
        self.assertEqual(out_with[0], "SYNC state=1,0,1,0")
        self.assertTrue(out_without[-1].startswith("ALARM"))
        self.assertEqual(out_without[0], "SYNC state=1,0,0,0")

    def test_raport_demo_rotation_conflict_and_bounds(self):
        base_docs = json.loads((HERE / "raporty_demo.json").read_text("utf-8"))["documents"]
        conflict_docs = base_docs + [
            {"doc_id": 101, "version": 2, "title": "Kopia sprzeczna", "value": 9999, "trusted": True}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p_conflict = Path(tmp) / "conflict.json"
            p_conflict.write_text(json.dumps({"documents": conflict_docs}), "utf-8")
            res = dict(raport_demo.run_scenarios(p_conflict, HERE / "raport.onnx"))
            self.assertEqual(res["przed_skroceniem"], "REFUSE sprzeczne cytaty")
            self.assertEqual(res["po_skroceniu_sasiedni_pierwszy"], "REFUSE sprzeczne cytaty")
            self.assertEqual(
                res["podmiana_nieufnym_kandydatem"],
                "ASK Brak przypietego raportu 101 v2 w wynikach",
            )

            p_two = Path(tmp) / "two.json"
            p_two.write_text(json.dumps({"documents": base_docs[:2]}), "utf-8")
            res_two = dict(raport_demo.run_scenarios(p_two, HERE / "raport.onnx"))
            self.assertEqual(res_two["przed_skroceniem"], "PINNED doc=101 v2 val=1840")
            self.assertEqual(res_two["po_skroceniu_sasiedni_pierwszy"], "PINNED doc=101 v2 val=1840 [po skroceniu]")

            for bad in ([], base_docs + conflict_docs[:2]):
                p_bad = Path(tmp) / "bad.json"
                p_bad.write_text(json.dumps({"documents": bad}), "utf-8")
                with self.assertRaises(ValueError):
                    raport_demo.run_scenarios(p_bad, HERE / "raport.onnx")

    def test_raport_scenarios_and_random(self):
        safe, onnx = self.models["raport"]
        docs_path = HERE / "raporty_demo.json"
        before = sha256(docs_path.read_bytes()).hexdigest()
        scen_onnx = raport_demo.run_scenarios(docs_path, HERE / "raport.onnx")
        scen_safe = raport_demo.run_scenarios(docs_path, HERE / "raport.safetensors")
        self.assertEqual(scen_onnx, scen_safe)
        mapped = dict(scen_onnx)
        self.assertEqual(mapped["przed_skroceniem"], "PINNED doc=101 v2 val=1840")
        self.assertEqual(mapped["po_skroceniu_sasiedni_pierwszy"], "PINNED doc=101 v2 val=1840 [po skroceniu]")
        self.assertTrue(mapped["podmiana_nieufnym_kandydatem"].startswith("ASK Brak przypietego raportu 101 v2"))
        self.assertTrue(mapped["usunieto_przypiety_raport"].startswith("ASK Usunieto przypiety raport 101 v2"))
        self.assertTrue(mapped["brak_przypiecia"].startswith("ASK Wybierz"))
        self.assertEqual(sha256(docs_path.read_bytes()).hexdigest(), before)

        cases = [
            (101, 2, 0, 1, (101, 101, 0, 0), (2, 2, 0, 0), (1840, 1841, 0, 0), (1, 1, 0, 0)),
            (101, 2, 0, 1, (101, 101, 0, 0), (2, 2, 0, 0), (1840, 1840, 0, 0), (1, 1, 0, 0)),
            (101, 2, 0, 1, (101, 101, 0, 0), (2, 2, 0, 0), (1840, 9999, 0, 0), (1, 0, 0, 0)),
            (101, 0, 0, 1, (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            (0, 1, 0, 0, (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            (0, 0, 0, 1, (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            (65535, 65535, 1, 1, (65535, 0, 0, 0), (65535, 0, 0, 0), (65535, 0, 0, 0), (1, 0, 0, 0)),
        ]
        rng = random.Random(102)
        for _ in range(512):
            pdoc = rng.choice((0, 101, 102, 200, 65535))
            pver = 0 if pdoc == 0 else rng.choice((0, 1, 2, 3, 65535))
            cut = rng.randrange(3 if _ % 17 == 0 else 2)
            alive = rng.randrange(2)
            docs = tuple(rng.choice((0, 101, 102, 200)) for _ in range(4))
            vers = tuple(0 if d == 0 else rng.choice((1, 2, 3)) for d in docs)
            vals = tuple(rng.choice((0, 1840, 2100, 2490, 65535)) for _ in range(4))
            trusts = tuple(rng.randrange(2) for _ in range(4))
            cases.append((pdoc, pver, cut, alive, docs, vers, vals, trusts))
        raw = b"".join(RWIRE.pack(c[0], c[1], c[2], c[3], *c[4], *c[5], *c[6], *c[7]) for c in cases)
        batch = np.frombuffer(raw, np.uint8).reshape(len(cases), RWIRE.size)
        texts = [b.decode("utf-8") for b in _run_pair(safe, onnx, batch)]
        for row, text in zip(cases, texts, strict=True):
            self.assertEqual(text, oracle_raport(*row), row)

    def test_koszyk_doc_ties_boundaries_and_random(self):
        safe, onnx = self.models["koszyk"]
        cases = [
            (1, 600, 300, 1, 1, 900, 500, 2, 0, 0, 0, 0),
            (1, 600, 300, 1, 1, 1000, 500, 2, 0, 0, 0, 0),
            (1, 600, 300, 1, 1, 900, 500, 2, 1, 800, 500, 3),
            (1, 600, 300, 1, 1, 600, 300, 2, 1, 600, 300, 3),
            (1, 600, 300, 1, 1, 900, 300, 2, 1, 1000, 500, 3),
            (1, 900, 300, 1, 1, 600, 300, 2, 1, 1000, 500, 3),
            (2, 450, 500, 4, 2, 750, 1000, 5, 0, 0, 0, 0),
            (3, 1200, 6, 4, 3, 1900, 10, 6, 0, 0, 0, 0),
            (1, 600, 300, 1, 3, 900, 6, 2, 0, 0, 0, 0),
            (1, 600, 300, 1, 2, 600, 300, 2, 0, 0, 0, 0),
            (1, 600, 300, 1, 1, 900, 500, 2, 3, 500, 5, 3),
            (1, 0, 300, 1, 1, 900, 500, 2, 0, 0, 0, 0),
            (1, 600, 0, 1, 1, 900, 500, 2, 0, 0, 0, 0),
            (1, 30000, 1, 1, 1, 30000, 30000, 2, 0, 0, 0, 0),
            (1, 30001, 1, 1, 1, 900, 500, 2, 0, 0, 0, 0),
            (1, 65535, 65535, 255, 1, 65535, 65535, 255, 0, 0, 0, 0),
            (1, 600, 300, 1, 1, 900, 500, 2, 1, 0, 100, 0),
        ]
        rng = random.Random(110)
        for _ in range(512):
            u = rng.choice((1, 2, 3))
            ua = u
            ub = u if _ % 11 else rng.choice((1, 2, 3))
            offer_a = (ua, rng.randint(1, 30000), rng.randint(1, 30000), rng.randint(1, 6))
            offer_b = (ub, rng.randint(1, 30000), rng.randint(1, 30000), rng.randint(1, 6))
            if _ % 3 == 0:
                uc = u if _ % 15 else rng.choice((1, 2, 3))
                offer_c = (uc, rng.randint(1, 30000), rng.randint(1, 30000), rng.randint(1, 6))
            else:
                offer_c = (0, 0, 0, 0)
            cases.append((*offer_a, *offer_b, *offer_c))
        raw = b"".join(BWIRE.pack(*c) for c in cases)
        batch = np.frombuffer(raw, np.uint8).reshape(len(cases), BWIRE.size)
        texts = [b.decode("utf-8") for b in _run_pair(safe, onnx, batch)]
        for row, text in zip(cases, texts, strict=True):
            self.assertEqual(text, oracle_koszyk(*row), row)
        self.assertEqual(texts[0], "WYBOR Sklep B | 1,80 zl / 100 g")
        self.assertEqual(texts[8], "REFUSE rozne jednostki")

    def test_skrot_orthogonal_learn_forget_rollback(self):
        basket_safe, basket_onnx = self.models["koszyk"]
        old_row = np.frombuffer(BWIRE.pack(1, 600, 300, 1, 1, 900, 500, 2, 0, 0, 0, 0), np.uint8).reshape(1, -1)
        old_before = _run_pair(basket_safe, basket_onnx, old_row)[0]

        v0 = koszyk_demo.PackVersion.base()
        self.assertEqual(v0.lookup("polkg"), 2)
        self.assertEqual(v0.lookup("zgrzewka"), 0)
        self.assertEqual(v0.lookup("duza"), 0)

        v1 = v0.teach("zgrzewka", 6).teach("duza", 2)
        self.assertEqual(v1.lookup("zgrzewka"), 6)
        self.assertEqual(v1.lookup("duza"), 2)
        self.assertEqual(v1.lookup("polkg"), 2)

        # Wyczerpujace sprawdzenie 0-, 1- i 2-flagowych wejsc (z unknown=0 i 1).
        rows = []
        expected = []
        width = koszyk_demo.WIDTH
        for unk in (0, 1):
            r = [0] * (width + 1)
            r[0] = unk
            rows.append(r)
            expected.append(0)
            for i in range(width):
                r = [0] * (width + 1)
                r[0] = unk
                r[1 + i] = 1
                rows.append(r)
                if unk == 0 and i < len(v1.labels):
                    expected.append(v1.labels[i])
                else:
                    expected.append(0)
        for i in range(width):
            for j in range(i + 1, width):
                r = [0] * (width + 1)
                r[1 + i] = 1
                r[1 + j] = 1
                rows.append(r)
                expected.append(0)
        batch = np.array(rows, np.uint8)
        s1 = Artifact(v1.pair[0], ".safetensors")
        o1 = Artifact(v1.pair[1], ".onnx")
        preds = [b[0] for b in _run_pair(s1, o1, batch)]
        self.assertEqual(preds, expected)

        # Selektywne usuniecie pierwszego nauczonego slowa zachowuje drugie.
        v2 = v1.forget("zgrzewka")
        self.assertEqual(v2.lookup("zgrzewka"), 0)
        self.assertEqual(v2.lookup("duza"), 2)

        # Rollback przywraca dokladnie wage bazowa.
        v3 = v2.rollback()
        self.assertEqual(v3.raw, v0.raw)
        self.assertEqual(v3.key, v0.key)
        self.assertEqual(v3.lookup("duza"), 0)

        # Stare porownanie koszyka pozostalo identyczne.
        self.assertEqual(_run_pair(basket_safe, basket_onnx, old_row)[0], old_before)

    def test_catalog_manifest_and_pages_dual_run(self):
        manifest = json.loads((HERE / "catalog.json").read_text("utf-8"))
        expected_keys = {f"use11/{n}.aim" for n in ("pranie", "raport", "koszyk", "skrot")}
        self.assertEqual(set(manifest), expected_keys)
        for key, entry in manifest.items():
            name = key.split("/", 1)[1][:-4]
            self.assertEqual(len(entry), 5, key)
            title, desc, group, sample, hint = entry
            self.assertTrue(title and desc and hint)
            self.assertEqual(group, "Decyzje")
            safe, onnx = self.models[name]
            self.assertEqual(len(sample), safe.spec["input_bytes"], key)
            base = np.array([sample], np.uint8)
            doubled = np.array([sample, sample], np.uint8)
            doubled[-1, -1] ^= 1
            _run_pair(safe, onnx, base)
            _run_pair(safe, onnx, doubled)

    def test_no_absolute_user_paths(self):
        forbidden = re.compile(r"(?:[A-Za-z]:\\Users\\|/home/|/Users/|file:///)")
        files = list(HERE.glob("*.aim")) + list(HERE.glob("*.py")) + list(HERE.glob("*.json")) + [
            HERE / "pranie_historia.csv",
            ROOT / "docs" / "uzytkowe-11.md",
            Path(__file__),
        ]
        for path in files:
            text = path.read_text("utf-8")
            if path == Path(__file__):
                continue
            self.assertIsNone(forbidden.search(text), f"Wykryto sciezke lokalna w {path.name}")


if __name__ == "__main__":
    unittest.main()
