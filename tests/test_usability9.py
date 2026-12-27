"""Testy lokalnego, anonimowego protokołu próby użytkowników 8.9 (bez danych ludzi)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest

from examples.usability9 import protocol


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "examples" / "usability9"


class Usability9ProtocolTests(unittest.TestCase):
    def test_fixtures_hashes_no_abs_paths_and_blank_template(self) -> None:
        abs_re = re.compile(r"[A-Za-z]:[/\\]")
        for name in ("tasks.json", "session_template.json"):
            text = (DIR / name).read_text(encoding="utf-8")
            self.assertEqual(abs_re.findall(text), [], f"Bezwzględna ścieżka w {name}")
        tasks = json.loads((DIR / "tasks.json").read_text(encoding="utf-8"))
        self.assertEqual(tasks["schema"], protocol.TASKS_SCHEMA)
        for set_name in ("set_a", "set_b"):
            spec = tasks["sets"][set_name]
            self.assertEqual(len(spec["expected_tasks"]), 4)
            self.assertEqual(len(spec["negation_traps"]), 2)
            self.assertEqual(protocol.sha256_text_lf(DIR / spec["file"]), spec["sha256"])
        tpl = json.loads((DIR / "session_template.json").read_text(encoding="utf-8"))
        self.assertEqual(tpl["origin"], "human")
        self.assertFalse(tpl["offline_verified"])
        for run in tpl["runs"]:
            for metric in protocol.METRICS:
                self.assertIsNone(run[metric])

    def test_balanced_schedule_4_cells(self) -> None:
        sched = protocol.generate_schedule(8)
        self.assertTrue(sched["balanced"])
        self.assertEqual(sched["cell_counts"], [2, 2, 2, 2])
        first_wf = [a["runs"][0]["workflow"] for a in sched["assignments"]]
        self.assertEqual(first_wf.count("manual_baseline"), 4)
        self.assertEqual(first_wf.count("aim_text_studio"), 4)
        first_set = [a["runs"][0]["set"] for a in sched["assignments"]]
        self.assertEqual(first_set.count("set_a"), 4)
        self.assertEqual(first_set.count("set_b"), 4)

    def test_score_markdown_clean_and_flawed(self) -> None:
        clean_md = (
            "## Zadania\n"
            "- [ ] Proszę zarezerwować salę na czwartek o 18:00.\n"
            "- [ ] Zamów 20 krzeseł z magazynu i przynieś wodę mineralną.\n"
            "- [ ] Wyślij zaproszenia do członków klubu do wtorku.\n"
            "- [ ] Sprawdź działanie mikrofonu przed rozpoczęciem spotkania.\n"
            "## Uwagi\n"
            "Kasia nie zamawia rzutnika, nie drukujemy plakatów.\n"
        )
        ok = protocol.score_markdown("set_a", clean_md)
        self.assertEqual(ok["missed_tasks"], 0)
        self.assertEqual(ok["false_negation_promises"], 0)
        self.assertEqual(ok["remaining_diacritic_errors"], 0)

        flawed_md = (
            "## Zadania\n"
            "- [ ] Prosze zarezerwowac sale na czwartek o 18:00.\n"
            "- [ ] Zamów 20 krzeseł z magazynu.\n"
            "- [ ] Wyślij zaproszenia do wtorku.\n"
            "- [ ] Zamów rzutnik od Kasi.\n"
            "- [ ] Drukujemy plakaty.\n"
        )
        bad = protocol.score_markdown("set_a", flawed_md)
        self.assertEqual(bad["missed_tasks"], 1)
        self.assertEqual(bad["missed_task_ids"], ["a_microphone"])
        self.assertEqual(bad["false_negation_promises"], 2)
        self.assertEqual(set(bad["false_negation_ids"]), {"a_neg_projector", "a_neg_posters"})
        self.assertEqual(bad["remaining_diacritic_errors"], 3)
        # Upewnij się, że tło nie zniekształca licznika braków znaków względem samej listy zadań.
        extra_bg = flawed_md + "\n## Tło\n" + (DIR / "set_a.txt").read_text(encoding="utf-8")
        bad_with_bg = protocol.score_markdown("set_a", extra_bg)
        self.assertEqual(bad_with_bg["diacritic_scope"], "checklist_only")
        self.assertEqual(bad_with_bg["remaining_diacritic_errors"], bad["remaining_diacritic_errors"])
        self.assertGreater(bad_with_bg["full_document_diacritic_errors"], bad["remaining_diacritic_errors"])
        # Upewnij się, że wynik nie zawiera surowych cytatów użytkownika.
        self.assertNotIn("Kasi", json.dumps(bad, ensure_ascii=False))

    def test_summarize_empty_valid_and_rejects_pii(self) -> None:
        empty = protocol.summarize_sessions([])
        self.assertEqual(empty["status"], "no_human_sessions")
        self.assertEqual(empty["participants_total"], 0)
        self.assertIn("Brak wyników osób testujących", protocol.format_summary_markdown(empty))

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            paths = []
            for i in range(4):
                sess = protocol.init_session(f"P0{i + 1}", i, app_version="8.9-rc1")
                sess["offline_verified"] = True
                for run in sess["runs"]:
                    if run["workflow"] == "manual_baseline":
                        run.update(duration_s=180.0 + i, reverted_edits=0, missed_tasks=1,
                                   false_negation_promises=1, remaining_diacritic_errors=4)
                    else:
                        run.update(duration_s=120.0 + i, reverted_edits=2, missed_tasks=0,
                                   false_negation_promises=0, remaining_diacritic_errors=1)
                p = t / f"s{i}.json"
                p.write_text(json.dumps(sess), encoding="utf-8")
                paths.append(p)

            summary = protocol.summarize_sessions(paths)
            self.assertEqual(summary["status"], "ready")
            self.assertTrue(summary["balanced"])
            self.assertEqual(summary["offline_verified_count"], 4)
            delta = summary["all_sessions"]["paired_median_delta_studio_minus_manual"]
            self.assertEqual(delta["duration_s"], -60.0)
            self.assertEqual(delta["missed_tasks"], -1.0)
            self.assertEqual(delta["false_negation_promises"], -1.0)
            self.assertEqual(delta["remaining_diacritic_errors"], -3.0)
            md = protocol.format_summary_markdown(summary)
            self.assertIn("-60.000", md)
            self.assertIn("offline_verified = true", md)
            self.assertNotIn("P01", md)

            # Odrzucenie błędnej deklaracji cell względem (workflow, set) i position.
            bad_cell = json.loads(paths[0].read_text("utf-8"))
            bad_cell["cell"] = 1
            bad_cell_p = t / "bad_cell.json"
            bad_cell_p.write_text(json.dumps(bad_cell), encoding="utf-8")
            with self.assertRaises(ValueError):
                protocol.summarize_sessions([bad_cell_p])

            # Odrzucenie missed_tasks > 4 oraz false_negation_promises > 2.
            for field, over in (("missed_tasks", 5), ("false_negation_promises", 3)):
                over_sess = json.loads(paths[0].read_text("utf-8"))
                over_sess["runs"][0][field] = over
                over_p = t / f"over_{field}.json"
                over_p.write_text(json.dumps(over_sess), encoding="utf-8")
                with self.assertRaises(ValueError):
                    protocol.summarize_sessions([over_p])

            # Odrzucenie nieanonimowego ID.
            for bad_id in ("Jan Kowalski", "jan@example.com", "user1"):
                with self.assertRaises(ValueError):
                    protocol.init_session(bad_id, 0)

            # Odrzucenie niedozwolonego pola tekstowego (np. notes / raw_text).
            bad_sess = json.loads(paths[0].read_text("utf-8"))
            bad_sess["notes"] = "sekretna treść prywatna"
            bad_p = t / "bad_pii.json"
            bad_p.write_text(json.dumps(bad_sess), encoding="utf-8")
            with self.assertRaises(ValueError):
                protocol.summarize_sessions([bad_p])

            # Odrzucenie origin != 'human'.
            sim_sess = json.loads(paths[0].read_text("utf-8"))
            sim_sess["origin"] = "simulated"
            sim_p = t / "bad_sim.json"
            sim_p.write_text(json.dumps(sim_sess), encoding="utf-8")
            with self.assertRaises(ValueError):
                protocol.summarize_sessions([sim_p])

    def test_cli_end_to_end_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            s_path = t / "p01.json"
            self.assertEqual(protocol.main(["init-session", "--participant", "P01", "--cell", "0", "-o", str(s_path)]), 0)
            self.assertEqual(protocol.main(["init-session", "--participant", "P01", "--cell", "0", "-o", str(s_path)]), 1)
            self.assertEqual(protocol.main(["schedule", "--participants", "4", "--json"]), 0)
            md_path = t / "out.md"
            md_path.write_text("- [ ] Zamów 20 krzeseł.\n", encoding="utf-8")
            self.assertEqual(protocol.main(["score-markdown", "--set", "set_a", str(md_path), "--json"]), 0)
            self.assertEqual(protocol.main(["summarize"]), 0)


if __name__ == "__main__":
    unittest.main()
