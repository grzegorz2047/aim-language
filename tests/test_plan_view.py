"""Lokalny podgląd planu. Node.js wykonuje kod strony bez uruchamiania serwera."""
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest


PAGE = Path(__file__).resolve().parents[1] / "examples" / "planning" / "view.html"
HTML = PAGE.read_text(encoding="utf-8")
MODEL, UI = re.findall(r'<script id="(?:model|ui)">(.*?)</script>', HTML, re.DOTALL)
NODE = shutil.which("node")


class PlanViewTests(unittest.TestCase):
    def test_self_contained_page(self):
        self.assertIn("default-src 'none'", HTML)
        for tag in ("src=", "href=", "fetch(", "innerHTML", "XMLHttpRequest", "localStorage"):
            self.assertNotIn(tag, HTML)
        self.assertIn("shop.onnx --jobs 3 3 2 2 2 --json", HTML)

    def js(self, script):
        if not NODE:
            self.skipTest("Testy skryptu wymagają Node.js.")
        result = subprocess.run([NODE, "-"], text=True, encoding="utf-8", capture_output=True,
                                input=MODEL + "\nconst assert = require('assert').strict;\n" + script,
                                timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_assignment_comes_exclusively_from_the_json_mask(self):
        self.js("""
        const decode = p => readPlan(JSON.stringify(p)).assignments.map(j => j.printer).join("");
        assert.equal(decode(samples[0]), "BBAAA");
        assert.equal(decode({...samples[0], jobs_a:[2,3,4], jobs_b:[0,1]}), "BBAAA");
        assert.equal(decode({...samples[0], mask:3}), "AABBB");
        assert.equal(decode(samples[1]), "ABBABA");
        assert.equal(decode({...samples[0], jobs:Array(24).fill(1), mask:2**23,
            a:1,b:23,minutes:23}), "B".repeat(23)+"A");
        for (const p of samples.slice(2)) assert.equal(decode(p), "");
        """)

    def test_reject_invalid_or_inconsistent_json(self):
        self.js("""
        const bad = [
          {jobs:Array(25).fill(1)}, {jobs:[0]}, {jobs:[256]}, {jobs:[1.5]}, {jobs:"1,2"},
          {mask:-1}, {mask:32}, {mask:1.75}, {mask:0}, {status:1}, {status:false}, {path:42},
          {deadline:-1}, {deadline:65535}, {deadline:5}, {a:"6"}, {b:0}, {minutes:0},
          {jobs_a:[0,1],jobs_b:[2,3,4]}, {jobs_a:[2,3,4]}, {path:"BROKEN"},
          {verdict:"UNKNOWN"}, {verdict:"BROKEN"}, {path:"<img>"},
        ];
        for (const update of bad)
          assert.throws(() => readPlan(JSON.stringify({...samples[0], ...update})));
        for (const text of ["{", "null", "[]", "false", "{}", " ".repeat(65537)])
          assert.throws(() => readPlan(text));
        """)

    def test_clear_old_chart_before_displaying_errors_or_no_solution(self):
        self.js("""
        class Element {
          constructor() {
            this.style={}; this.children=[]; this.value="0";
          }
          addEventListener(){}
          setAttribute(){}
          append(child){ this.children.push(child); }
          replaceChildren(){ this.children=[]; this.textContent=""; }
        }
        const els={};
        const document={getElementById: id => els[id] ??= new Element(), createElement: () => new Element()};
        """ + UI + """
        assert.equal(els.rows.children.length,5);
        assert.equal(els.lanes.children.length,2);
        for (const [value, expected] of [[samples[2],"Brak rozstrzygnięcia"],
             [samples[3],"Termin niewykonalny"], [samples[4],"Pusta kolejka"], [{},"Błąd danych"]]) {
          els.source.value = JSON.stringify(value);
          render();
          assert.equal(els.status.textContent, expected);
          assert.equal(els.lanes.children.length,0);
          assert.equal(els.rows.children.length,0);
          assert(els.print.disabled && els.timeline.hidden && els.list.hidden);
          sample();
        }
        """)

    @unittest.skipUnless(importlib.util.find_spec("planner_graph"), "Wymagany planista AIM.")
    def test_static_examples_match_planner(self):
        import numpy as np
        from safetensors.numpy import load
        from aim_lang.planning.graph import build_plan, run_plan

        examples = json.loads(self.js("console.log(JSON.stringify(samples))"))
        models = {k: load(build_plan(mode=k)[0]) for k in ("fast", "exact")}
        for p in examples:
            record = np.zeros(27, np.uint8)
            jobs = p["jobs"]
            record[:len(jobs)+1] = [len(jobs), *jobs]
            d = p["deadline"] if p["deadline"] is not None else 65535
            record[-2:] = [d % 256, d // 256]
            model = models["fast" if p["verdict"] == "UNKNOWN" else "exact"]
            out, path, status = run_plan(model, record)
            self.assertEqual(p["status"], int(status))
            self.assertEqual(p["verdict"], ("UNKNOWN", "OPTIMAL", "INFEASIBLE")[out[0]])
            self.assertEqual(p["path"], ("NONE", "DEADLINE", "LPT", "REPAIR", "LEARNED", "EXACT")[path])
            self.assertEqual([p[k] for k in ("mask", "a", "b", "minutes")], out[1:].tolist())


if __name__ == "__main__":
    unittest.main()
