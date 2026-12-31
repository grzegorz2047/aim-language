import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

from aim_lang.records.extensions import compile_pair
from aim_lang.assistant.semantic import SemanticStudent, normalize
from demos.semantyka20 import dojazd, porownaj
from aim_lang.frames.program import FrameProgram

LESSONS = [
    {"text": "Kiedy odbiorą makulaturę?", "intent": "data"},
    {"text": "Ile zapłacę za papier?", "intent": "cena"},
    {"text": "Kiedy wystawić papier?", "intent": None},
]
SOURCE = """import "intencje.safetensors" as cel

record Pytanie { dane: [u8; 256] }

frame p: Pytanie output 1 {
    emit cel(p.dane)
}
"""


class StudentTests(unittest.TestCase):
    def test_exact_paraphrase_and_negative(self):
        old = SemanticStudent(LESSONS[:-1])
        new = SemanticStudent(LESSONS)
        self.assertNotEqual(old.fingerprint, new.fingerprint)
        self.assertEqual(new.exact("  KIEDY   odbiorą makulaturę? "), "data")
        self.assertIsNone(new.exact("Którego dnia zabiorą papier?"))
        self.assertEqual(new.predict("Którego dnia zabiorą papier?"), "data")
        self.assertEqual(new.predict("When is paper collection?"), "data")
        self.assertEqual(old.predict("Którego dnia wystawić papier?"), "data")
        self.assertIsNone(new.predict("Którego dnia wystawić papier?"))
        self.assertIsNone(new.predict("Nie pytam, kiedy odbiorą makulaturę!"))
        self.assertIsNone(new.predict("Jak umyć naczynia?"))
        self.assertEqual(new.predict_many([r["text"] for r in LESSONS]), ["data", "cena", None])

    def test_text_validation(self):
        self.assertEqual(normalize("Z\u0307aba"), "żaba")
        for value in (None, {}, "", " ", "x" * 513, "abc\t", "abc\n", "\ud800"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize(value)

    def test_validation_and_limits(self):
        for invalid in (
            [*LESSONS, {"text": "KIEDY WYSTAWIĆ PAPIER?", "intent": "data"}],
            [{"intent": "abc"}], [{"text": "xxx"}], [{"text": "x", "intent": 1}],
            [{"text": "x", "intent": ""}], [{"text": "x", "intent": " a "}],
            [{"text": "x", "intent": "a" * 97}],
            [{"text": str(i), "intent": str(i)} for i in range(33)],
            [{"text": str(i), "intent": None} for i in range(129)],
        ):
            with self.subTest(invalid=invalid[:1]), self.assertRaises(ValueError):
                SemanticStudent(invalid)

    def test_order_does_not_change_weights(self):
        a = SemanticStudent(LESSONS)
        b = SemanticStudent([*reversed(LESSONS), LESSONS[1]])
        self.assertEqual(a.fingerprint, b.fingerprint)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(a.export(Path(d)/"a"), b.export(Path(d)/"b"))

    def test_empty_and_full(self):
        for labels in ([], [LESSONS[-1]],
                       [dict(text=f"Pytanie {i}", intent=f"cel{i % 32}") for i in range(128)]):
            student = SemanticStudent(labels)
            with tempfile.TemporaryDirectory() as d:
                student.export(d)
                restored = SemanticStudent.load(d)
                self.assertEqual(restored.predict_many([x["text"] for x in labels]),
                                 [x["intent"] for x in labels])
                self.assertEqual(restored.predict_many([]), [])
                self.assertEqual(restored.fingerprint, student.fingerprint)

    def test_external_vectors(self):
        examples = [dict(text="A", intent="pierwszy"), dict(text="B", intent="drugi")]
        vectors = {"A": [1, 0], "B": [-1, 0], "C": [-1, .1]}
        student = SemanticStudent(examples, vectors=vectors)
        self.assertEqual(student.predict_many(["C", "D"]), ["drugi", None])
        with tempfile.TemporaryDirectory() as d:
            student.export(d)
            self.assertEqual(SemanticStudent.load(d).predict("C"), "drugi")
        for bad in ({}, {"A": [1]}, {"A": [1], "B": [1, 1]}, {"A": [0]},
                    {"A": [float("inf")]}, {"A": [float("nan")]}, {"A": [1]*97},
                    {"A": [True]}, {"A": [1], "a": [1], "B": [-1]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SemanticStudent(examples, vectors=bad)

    def test_import_frame_and_real_onnx_inference(self):
        student = SemanticStudent(LESSONS)
        texts = [r["text"] for r in LESSONS] + ["Kiedy zabiorą papier?", "Bez papieru", "When is paper collection?"]
        expected = [student.labels.index(label) for label in student.predict_many(texts)]
        frames = np.asarray([list(student.features(q)) for q in texts], np.uint8)
        self.assertEqual(frames.shape, (len(texts), 256))
        with tempfile.TemporaryDirectory() as d:
            student.export(d)
            guide = (Path(__file__).resolve().parents[1] / "docs/semantyka-20.md").read_text("utf8")
            source = guide.split("```aim-module\n")[1].split("\n```")[0]
            self.assertEqual(source, SOURCE.strip())
            pair = compile_pair(source, d)
            for raw, ext in zip(pair, [".safetensors", ".onnx"]):
                out, length, status = FrameProgram(raw, ext).run(frames)
                self.assertTrue((length == 1).all() and not status.any())
                self.assertEqual(out[:, 0].tolist(), expected)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            model = ort.InferenceSession(str(Path(d)/"intencje.onnx"), options, providers=["CPUExecutionProvider"])
            pred = [model.run(None, {"input": row[None, :].astype(np.float32)})[0].argmax() for row in frames]
            self.assertEqual(pred, expected)

    def test_no_overwrite_and_bad_model(self):
        student = SemanticStudent(LESSONS)
        with tempfile.TemporaryDirectory() as d:
            student.export(d)
            manifest = Path(d)/"manifest.json"
            info = json.loads(manifest.read_bytes())
            with self.assertRaises(ValueError):
                student.export(d)
            for name in ("intencje.onnx", "intencje.safetensors", "manifest.json"):
                file = Path(d) / name
                raw = file.read_bytes()
                file.write_bytes(raw + b"\0")
                with self.assertRaises(ValueError):
                    SemanticStudent.load(d)
                file.write_bytes(raw)
            info["labels"] = list(reversed(info["labels"]))
            manifest.write_bytes(json.dumps(info, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
            with self.assertRaises(ValueError):
                SemanticStudent.load(d)

    def test_foreign_weights_rejected_even_with_updated_file_hash(self):
        with tempfile.TemporaryDirectory() as d:
            one, two = Path(d) / "one", Path(d) / "two"
            SemanticStudent(LESSONS).export(one)
            SemanticStudent(LESSONS[:1]).export(two)
            name = "intencje.onnx"
            shutil.copyfile(two/name, one/name)
            manifest = one/"manifest.json"
            info = json.loads(manifest.read_bytes())
            info["files"][name] = hashlib.sha256((one/name).read_bytes()).hexdigest()
            manifest.write_bytes(json.dumps(info, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
            with self.assertRaises(ValueError):
                SemanticStudent.load(one)


class MigrationTests(unittest.TestCase):
    def make_library(self):
        from demos.biblioteka18 import biblioteka, zrodla
        from demos.semantyka20 import przenies
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old, new = Path(tmp.name)/"old", Path(tmp.name)/"new"
        old.mkdir()
        state = dict(version=1, body=zrodla.SAMPLE, lessons=[], candidate=None)

        def lesson(text, quote):
            return dict(question=text, teacher="user", id=quote,
                        evidence=biblioteka.evidence(state, quote))

        text = "Od ilu lat dziewczynka była niewidoma?"
        state["lessons"] = [lesson("Proszę, " + text, 1), lesson(text, 3)]
        state["candidate"] = lesson("Ile godzin tracił humor?", 2)
        (old/"notes.json").write_bytes(biblioteka.encoded(state))
        return przenies, old, new, text

    def test_explicit_migration_last_accepted_correction_only(self):
        migration, old, new, question = self.make_library()
        original = (old/"notes.json").read_bytes()
        plan = migration.transfer(old, new)
        self.assertFalse(new.exists())
        self.assertTrue(plan["candidate_skipped"])
        self.assertEqual(plan["replaced"], [{"number": 1, "replaced_by": 2}])
        self.assertEqual([x["number"] for x in plan["active"]], [2])
        created = migration.transfer(old, new, prepare=plan["prepare"])
        self.assertEqual(created["accepted"], 0)
        self.assertEqual(list(migration.Project(new).routes), ["cytat_3"])
        for n in (1, 3):
            with self.assertRaises(ValueError):
                migration.transfer(old, new, lesson=n)
        preview = migration.transfer(old, new, lesson=2)
        with self.assertRaises(ValueError):
            migration.transfer(old, new, lesson=2, confirm="nieprawidłowy")
        self.assertEqual(migration.Project(new).ask(question, migration.SCOPE)["decision"], "CLARIFY")
        migration.transfer(old, new, lesson=2, confirm=preview["confirm"])
        expected = "dziewczynka była niewidoma od dwu lat"
        self.assertEqual(migration.Project(new).ask(question, migration.SCOPE)["value"], expected)
        with self.assertRaises(ValueError):
            migration.transfer(old, new, lesson=2, confirm=preview["confirm"])
        self.assertEqual((old/"notes.json").read_bytes(), original)

    def test_no_overwrite_or_stale_copy(self):
        migration, old, new, _ = self.make_library()
        with self.assertRaises(ValueError):
            migration.transfer(old, old/"nested")
        with self.assertRaises(ValueError):
            migration.transfer(old, new, prepare="zły kod")
        plan = migration.transfer(old, new)
        migration.transfer(old, new, prepare=plan["prepare"])
        with self.assertRaises(ValueError):
            migration.transfer(old, new, prepare=plan["prepare"])
        (new/"cytaty.json").write_text("[]", encoding="utf-8")
        with self.assertRaises(ValueError):
            migration.transfer(old, new, lesson=2)
        self.assertEqual(migration.Project(new).state["batches"], [])

    def test_reject_changed_old_evidence(self):
        migration, old, new, _ = self.make_library()
        checked = migration.transfer(old, new)
        state = json.loads((old/"notes.json").read_bytes())
        state["lessons"][1]["evidence"]["quote"] = "inny cytat"
        (old/"notes.json").write_bytes(migration.encode(state))
        with self.assertRaises(ValueError):
            migration.transfer(old, new, prepare=checked["prepare"])
        self.assertFalse(new.exists())

    def test_migration_respects_new_limits_on_permanent_aliases(self):
        migration, old, new, _ = self.make_library()
        state = json.loads((old/"notes.json").read_bytes())
        state["lessons"][0]["question"] = "Którędy pan Tomasz spacerował w styczniu?"
        (old/"notes.json").write_bytes(migration.encode(state))
        plan = migration.transfer(old, new)
        self.assertEqual(len(plan["active"]), 2)
        migration.transfer(old, new, prepare=plan["prepare"])
        with self.assertRaises(ValueError):
            migration.transfer(old, new, lesson=1)
        self.assertFalse(migration.transfer(old, new, lesson=2)["saved"])
        self.assertEqual(migration.Project(new).state["batches"], [])


class CourseTests(unittest.TestCase):
    def test_frozen_regression(self):
        rows = json.loads((porownaj.HERE/"pytania.json").read_bytes())
        train = {normalize(text) for text, _ in porownaj.LESSONS}
        self.assertFalse(train & {normalize(r["text"]) for r in rows})
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum(r["intent"] is None for r in rows), 12)
        report = porownaj.experiment(rows)
        self.assertEqual(len(report), 30)
        for r in report:
            self.assertEqual(sum(r[k] for k in ("correct", "wrong", "missed", "abstained")), len(rows))
        expected = {
            "exact": (0, 0, 12, 12), "rules": (4, 2, 8, 10), "tfidf": (0, 2, 12, 10),
            "bm25": (3, 8, 7, 6), "vector": (1, 0, 11, 12), "aim": (4, 4, 6, 10),
        }
        for r in report[-6:]:
            self.assertEqual((r["correct"], r["wrong"], r["missed"], r["abstained"]), expected[r["method"]])

    def test_weights_do_not_consume_test_labels_or_vocabulary(self):
        hashes = []
        for n in porownaj.SIZES:
            lessons = [dict(text=text, intent=y) for text, y in porownaj.LESSONS[:n]]
            for method in ("aim", "vector"):
                def digest(texts):
                    student = porownaj.fit(method, lessons, texts).__self__
                    return hashlib.sha256(b"".join(v.tobytes() for p in student._layers for v in p)).hexdigest()
                h = digest(["Nieznane"])
                self.assertEqual(h, digest(["Nowe słowa", "Where"]))
                hashes.append(h)
        # Zapis sprzed otwarcia dwóch niezależnych prób.
        self.assertEqual(hashlib.sha256("\n".join(hashes).encode()).hexdigest(),
                         "c0a2dfa9bb287aa07471921be1bb2fa382ba1e0ba5edf256965857b6e96b334f")

    def test_two_hop_trip_and_change(self):
        question = "Na którym przystanku wysiąść?"
        b = dojazd.route(question, day="2027-01-12", group="B")
        a = dojazd.route(question, day="2027-01-12", group="A")
        c = dojazd.route(question, day="2027-01-13", group="B")
        self.assertEqual([x["value"] for x in (a, b, c)], ["Ratusz", "Stawowa", "Ratusz"])
        self.assertEqual(len({x["student"] for x in (a, b, c)}), 1)
        self.assertEqual([s["evidence"][0]["claim_id"] for s in b["steps"]], ["B7", "S7"])
        self.assertEqual(b["steps"][0]["value"], b["steps"][1]["query"]["subject"])
        self.assertEqual(b["steps"][0]["replaced"][0]["claim_id"], "B12")

    def test_explicit_intent_and_missing_group(self):
        request = dict(day="2027-01-12", group="B")
        suggestion = dojazd.route("Na którym przystanku mam wysiąść?", **request)
        self.assertEqual(suggestion["decision"], "CLARIFY")
        self.assertIsNone(suggestion["value"])
        self.assertEqual(suggestion["steps"], [])
        self.assertEqual(dojazd.route("Gdzie wysiąść na kurs?", day=request["day"], group=None)["reason"], "GROUP")
        manual = dojazd.route("Na którym przystanku mam wysiąść?", choice="przystanek", **request)
        self.assertEqual(manual["value"], "Stawowa")

    def test_missing_secondary_or_stale_documents(self):
        request = dict(question="Gdzie wysiąść na kurs?", day="2027-01-12", group="B")
        self.assertEqual(dojazd.route(**request, today="2027-02-01")["reason"], "STALE_SOURCE")
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d) / "copy"
            shutil.copytree(dojazd.SOURCES.parent, directory)
            (directory/"przystanki.csv").unlink()
            outcome = dojazd.route(**request, path=directory/"manifest.json")
            self.assertEqual(outcome["reason"], "UNREAD_SOURCE")
            self.assertIsNone(outcome["value"])
            self.assertEqual(len(outcome["steps"]), 2)

    def test_first_source_changes_between_steps(self):
        result = [{"decision": "HIT", "value": "7"}, {"decision": "HIT", "value": "Stawowa"},
                  {"decision": "HIT", "value": "12"}]
        with patch.object(dojazd, "query", side_effect=result):
            answer = dojazd.route("Gdzie wysiąść na kurs?", day="2027-01-12", group="B")
        self.assertEqual(answer["reason"], "CHANGED_SOURCE")
        self.assertIsNone(answer["value"])
