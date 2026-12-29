import argparse
import contextlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

import aim_pack
from aim_pack import create, digest, samples
from aim_wasm import compile_plan, exact
from frame_ir import Plan, execute

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"

# Wykonuje skrypt wynikowej strony na atrapie dokumentu i kończy po kontroli przy starcie.
PAGE = r"""const fs=require('fs'),out=[],steps=JSON.parse(process.argv[1]);
for(const file of process.argv.slice(2)){
 const js=fs.readFileSync(file,'utf8').match(/<script>([\s\S]*)<\/script>/)[1];
 const all={},make=tag=>{const e={tag,children:[],dataset:{},style:{},value:'',append(...x){e.children.push(...x);for(const c of x)if(c&&c.id)all[c.id]=c;},setAttribute(){},removeAttribute(){}};return e;};
 const document={getElementById:i=>all[i]??=make(),createElement:make,documentElement:make()};
 new Function('document','Option','globalThis',js)(document,function(t,v){this.text=t;this.value=v;},{});
 out.push((async()=>{
  // show() ustawia nagłówek także przy błędzie ładowania, gdy nie będzie data-ready.
  const deadline=Date.now()+10000;
  while(document.documentElement.dataset.ready===undefined&&!all.head?.textContent){
   if(Date.now()>=deadline)throw Error('Brak wyniku uruchomienia strony '+file);
   await new Promise(resolve=>setTimeout(resolve,10));
  }
  return {head:all.head.textContent,text:all.text.textContent,raw:all.raw.textContent,fields:Object.keys(all).filter(k=>/^f\d+$/.test(k)).map(k=>all[k].tag),ready:document.documentElement.dataset.ready??null,steps:steps.map(([value,mode])=>{
  const f=all.f0,m=all.m0;m.value='n';m.onchange();f.value=value;m.value=mode;m.onchange();
  const text=m.value===mode?f.value:null;m.value='n';m.onchange();return {text,back:f.value};})};
 })());
}
Promise.all(out).then(x=>console.log(JSON.stringify(x)));"""


ECHO = """record Row { name: [u8; 6] }
frame r: Row output 6 { for i in 0..6 { emit r.name[i] } }
"""


@contextlib.contextmanager
def folder():
    with tempfile.TemporaryDirectory() as name:
        yield Path(name)


def open_pages(*paths, steps=()):
    done = subprocess.run([shutil.which("node"), "-e", PAGE, json.dumps(steps), *map(str, paths)], capture_output=True,
                          encoding="utf-8", timeout=60)
    if done.returncode:
        raise AssertionError(done.stderr[-1500:])
    return json.loads(done.stdout)


class Pack(unittest.TestCase):
    def test_deterministic_and_self_contained(self):
        with folder() as d:
            a = create(EX / "use11/pranie.aim", d / "a.html", title="Pranie", cases=EX / "use11/pranie.test.csv")
            b = create(EX / "use11/pranie.aim", d / "b.html", title="Pranie", cases=EX / "use11/pranie.test.csv")
            text = (d / "a.html").read_text("utf-8")
            self.assertEqual(text, (d / "b.html").read_text("utf-8"))
            self.assertEqual(a["sha256"], b["sha256"])
            self.assertEqual(a["bytes"], len((d / "a.html").read_bytes()))
            self.assertIsNone(re.search(r"https?://|\bsrc=|\bhref=|fetch\(|import\(", text))
            self.assertNotIn("falszywych alarmow", text)      # komentarz ze źródła zostaje u autora
            self.assertNotIn(str(EX), text)

    def test_safetensors_and_source_agree(self):
        text = [aim_pack.page(EX / f"use11/pranie{s}")[0] for s in (".aim", ".safetensors")]
        self.assertEqual(*text)

    def test_title_and_names_cannot_leave_their_place(self):
        with folder() as d:
            create(EX / "frames/ratio.aim", d / "x.html", title="</title><script>alert(1)</script>@DATA@")
            text = (d / "x.html").read_text("utf-8")
            self.assertEqual(text.count("<script>"), 1)
            self.assertEqual(text.count("</script>"), 1)
            self.assertIn("@DATA@</h1>", text)

    def test_refusals_leave_no_file(self):
        with folder() as d:
            (d / "zly.csv").write_text('0 0 0 1 0 7,"x"\n1 2 3,"x"\n', "utf-8")
            cases = [(EX / "hello.aim", "a.html", d / "zly.csv"), (EX / "decisions/crate.aim", "a.html", d / "zly.csv"),
                     (EX / "use11/pranie.onnx", "a.html", None),
                     (EX / "use11/pranie.aim", "a.txt", None), (EX / "use11/pranie.aim", "a.html", d / "zly.csv")]
            for source, name, rows in cases:
                with self.subTest(source.name, name=name), self.assertRaises(ValueError):
                    create(source, d / name, cases=rows)
                self.assertFalse((d / name).exists())
            (d / "a.html").write_text("moje", "utf-8")
            with self.assertRaisesRegex(ValueError, "już istnieje"):
                create(EX / "use11/pranie.aim", d / "a.html")
            self.assertEqual((d / "a.html").read_text("utf-8"), "moje")

    def test_examples_use_the_test_file_syntax(self):
        with folder() as d:
            path = d / "q.csv"      # cudzysłów na końcu napisu JSON nie może połączyć dwóch wierszy
            path.write_text('5 1,"5\\""\n6 1,"6"\n\n7 1,"' + "x" * 140000 + '"\n', "utf-8-sig")
            self.assertEqual(aim_pack.examples(path, 2).tolist(), [[5, 1], [6, 1], [7, 1]])
            path.write_text('5 1,"5"\n6,"6"\n', "utf-8")
            with self.assertRaisesRegex(ValueError, "wiersz 2"):
                aim_pack.examples(path, 2)

    def test_answers_that_disagree_with_the_model_stop_the_page(self):
        with folder() as d:
            for name in ("use11/pranie", "decisions/order"):
                source, rows = EX / f"{name}.aim", EX / f"{name}.test.csv"
                weights, html, wrong = d / "w.safetensors", d / "a.html", d / "zle.test.csv"
                weights.write_bytes(aim_pack.load(source)[0])
                good = rows.read_text("utf-8").splitlines()
                for bad in ('"inna odpowiedź"', "!2", "[0,1]"):
                    last = good[-1][:good[-1].index(",")]
                    wrong.write_text("\n".join(good + ["", f"{last},{bad}"]) + "\n", "utf-8")
                    for program, built in ((source, False), (weights, True)):
                        with self.subTest(name, bad=bad, built=built):
                            with self.assertRaisesRegex(ValueError, f"wiersz {len(good) + 2}: ") as error:
                                create(program, html, cases=wrong)
                            self.assertIn(f"1 z {len(good) + 1}", str(error.exception))
                            self.assertEqual("aim build" in str(error.exception), built)
                            self.assertFalse(html.exists())

    def test_old_weights_do_not_pass_new_tests(self):
        rule = 'record P {{\n    m: u16le in 1..=5000\n}}\nframe p: P output 8 {{\n    if p.m <= {} {{\n' \
               '        print "{} zł"\n    }} else {{\n        print "{} zł"\n    }}\n}}\n'
        with folder() as d:
            source, weights, rows = d / "a.aim", d / "a.safetensors", d / "a.test.csv"
            source.write_text(rule.format(500, 9, 15), "utf-8")
            weights.write_bytes(aim_pack.load(source)[0])
            source.write_text(rule.format(1000, 12, 20), "utf-8")
            rows.write_text('{"m":1000},"12 zł"\n{"m":1001},"20 zł"\n', "utf-8")
            with self.assertRaisesRegex(ValueError, 'oczekuje "12 zł", model podaje "15 zł".*2 z 2.*aim build'):
                create(weights, d / "stary.html", cases=rows)
            self.assertFalse((d / "stary.html").exists())
            create(source, d / "nowy.html", cases=rows)
            weights.write_bytes(aim_pack.load(source)[0])
            create(weights, d / "nowy2.html", cases=rows)
            self.assertEqual((d / "nowy.html").read_text("utf-8").replace("<title>nowy", "<title>nowy2"),
                             (d / "nowy2.html").read_text("utf-8").replace("<title>nowy", "<title>nowy2"))

    def test_failed_write_leaves_no_partial_file(self):
        from unittest.mock import patch
        real = Path.open

        class FullDisk:
            def __init__(self, file):
                self.file = file

            def __enter__(self):
                return self

            def __exit__(self, *error):
                self.file.close()

            def write(self, data):
                self.file.write(data[:9000])
                raise OSError(28, "Brak miejsca")

        def limited(path, *args, **kw):
            file = real(path, *args, **kw)
            return FullDisk(file) if path.suffix == ".html" else file

        with folder() as d:
            with patch.object(Path, "open", limited), self.assertRaisesRegex(OSError, "Brak miejsca"):
                create(EX / "frames/ratio.aim", d / "a.html")
            self.assertFalse((d / "a.html").exists())
            with self.assertRaises(ValueError):
                create(EX / "frames/ratio.aim", d / "a.html", title="\ud800")
            self.assertFalse((d / "a.html").exists())
            create(EX / "frames/ratio.aim", d / "a.html")

    def test_layout_from_a_file_is_not_trusted(self):
        from unittest.mock import patch
        good = dict(offset=0, size=6, element="u8", shape=[6])
        bad = [[], 5, "abc", True, {"a": 5}, {"a": [1]}, {"a": {**good, "element": ["u8"]}}, {"a": {**good, "shape": 6}},
               {"a": {**good, "size": "6"}}, {"a": {**good, "size": 6.0}}, {"a": {**good, "shape": [[6]]}},
               {"a": {**good, "shape": [5]}}, {"a": {**good, "shape": [-6]}}, {"a": {**good, "offset": False}},
               {"a": {k: v for k, v in good.items() if k != "size"}}, {"a": {**good, "size": 0, "shape": [0]}}, {}]
        for layout in bad:
            with self.subTest(layout=layout), patch.object(aim_pack, "metadata", return_value={"aim.layout": json.dumps(layout)}):
                with self.assertRaises(ValueError):
                    aim_pack.fields(b"", 6)
        with patch.object(aim_pack, "metadata", return_value={"aim.layout": json.dumps({"a": good})}):
            self.assertEqual(aim_pack.fields(b"", 6)[0]["count"], 6)

    def test_exactness_limits(self):
        f = np.float32
        zero = np.zeros(1, f)
        s = f(2.) ** -75
        accepted = [([(np.array([[63, -5]], f), zero)], "f64"), ([(np.array([[.5, .25]], f), zero)], "f32"),
                    ([(np.array([[s]], f), zero), (np.array([[s]], f), zero)], "f64")]
        refused = [([(np.array([[1, 2.**-60]], f), zero)], "f64"), ([(np.array([[1, 2.**-20]], f), zero)], "f32"),
                   ([(np.array([[s]], f), zero), (np.array([[s]], f), zero)], "f32"),       # iloczyn znika
                   ([(np.array([[2.**126]], f), zero)], "f32")]                             # przepełnienie
        for layers, precision in accepted:
            self.assertTrue(exact(layers, precision))
        for layers, precision in refused:
            self.assertFalse(exact(layers, precision))
        plan = Plan(2, 1, {"m": (2, 1)}, "f64", version=2)
        label = plan.node("label", plan.node("call", "m"))
        plan.finish([[label, plan.node("true")]], plan.node("false"))
        with self.assertRaisesRegex(ValueError, "kolejności"):
            compile_plan(plan, {"m": refused[0][0]})

    def test_cli(self):
        import sys
        from unittest.mock import patch
        import aim
        with folder() as d:
            args = ["aim", "pack", str(EX / "frames/ratio.aim"), "--html", "-o", str(d / "r.html"), "--json"]
            stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
            with patch.object(sys, "argv", args), patch.object(sys, "stdout", stream), self.assertRaises(SystemExit) as end:
                aim.main()
            stream.flush()
            self.assertEqual(end.exception.code, 0)
            self.assertEqual(json.loads(stream.buffer.getvalue())["output"], str(d / "r.html"))


class DecideExamples(unittest.TestCase):
    source = """record Offer { selected: u8, costs: [[u16le; 2]; 2] }
decide r: Offer {
    propose i from 0..2
    check i == r.selected
    minimize r.costs[1][0]
    else infeasible
}
"""
    row = '{"costs":[[17,257],[300,65535]],"selected":1}'
    raw = '1 17 0 1 1 44 1 255 255'
    answer = ',"OPTIMAL 1 300\\n"\n'

    def setUp(self):
        self.root = self.enterContext(folder())
        self.program = self.root / "offer.aim"
        self.program.write_text(self.source, "utf-8")
        self.weights = self.program.with_suffix(".safetensors")
        self.weights.write_bytes(aim_pack.load(self.program)[0])
        self.cases = self.root / "offer.test.csv"

    def test_cli_json_and_bytes_produce_identical_html_from_source_and_weights(self):
        parser = argparse.ArgumentParser()
        aim_pack.register(parser.add_subparsers())
        pages = []
        for program in (self.program, self.weights):
            if program == self.weights:
                self.program.unlink()  # The weights must carry the complete field layout.
            for case in (self.row, self.raw):
                self.cases.write_text(case + self.answer, "utf-8-sig")
                output = self.root / f"{len(pages)}.html"
                args = parser.parse_args(["pack", str(program), "--examples", str(self.cases),
                                          "-o", str(output), "--json"])
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(aim_pack.command(args), 0)
                report = json.loads(out.getvalue())
                self.assertEqual((report["kind"], report["checks"]), ("decide", aim_pack.CHECKS + 1))
                pages.append(output.read_bytes())
        self.assertIn(b'"examples":[[1,17,0,1,1,44,1,255,255]]', pages[0])
        self.assertEqual(len(set(pages)), 1)

    def test_decide_rejects_bad_json_arrays_and_wrong_answers_at_original_line(self):
        output = self.root / "bad.html"
        bad = [(self.row[:-1] + self.answer, "Niepoprawne wejście JSON"),
               (self.row.replace("[300,65535]", "[300]") + self.answer, "tablicy"),
               (self.row.replace("65535", "65536") + self.answer, "zakresie"),
               (self.row.replace("selected", "other") + self.answer, "Nieznane pole"),
               (self.row + ',"INFEASIBLE\\n"\n', "Niezgodne odpowiedzi")]
        for program in (self.program, self.weights):
            for case, message in bad:
                self.cases.write_text(self.raw + self.answer + "\n" + case, "utf-8")
                with self.subTest(program=program.name, case=case):
                    with self.assertRaisesRegex(ValueError, "wiersz 3: .*" + message) as error:
                        create(program, output, cases=self.cases)
                    self.assertIn(str(self.cases), str(error.exception))
                    self.assertFalse(output.exists())

    def test_resolve_examples_use_declared_domain(self):
        self.program.write_text(self.source.replace("selected: u8", "selected: u8? in 0..3"), "utf-8")
        self.cases.write_text(self.row + self.answer, "utf-8")
        text, _ = aim_pack.page(self.program, cases=self.cases)
        self.assertIn('"resolve":true', text)
        self.assertIn('"domain":[0,3]', text)
        self.cases.write_text('\n' + self.row.replace('"selected":1', '"selected":3') + ',"INFEASIBLE\\n"\n',
                              "utf-8")
        with self.assertRaisesRegex(ValueError, "wiersz 2: .*selected.*0…2"):
            aim_pack.page(self.program, cases=self.cases)

    def test_missing_record_layout_does_not_fall_back_to_bytes(self):
        from safetensors.numpy import load, save
        self.program.write_text(ECHO, "utf-8")
        raw = aim_pack.load(self.program)[0]
        meta = aim_pack.metadata(raw, ".safetensors")
        del meta["aim.layout"]
        self.weights.write_bytes(save(load(raw), metadata=meta))
        self.cases.write_text("1 2 3 4 5 6,[1,2,3,4,5,6]\n", "utf-8")
        with self.assertRaisesRegex(ValueError, "aim.layout"):
            aim_pack.page(self.weights, cases=self.cases)


@unittest.skipUnless(shutil.which("node"), "Wykonanie strony wymaga Node.js")
class PackedPage(unittest.TestCase):
    def test_wait_for_slow_wasm_startup(self):
        with folder() as d:
            path = d / "slow.html"
            create(EX / "frames/ratio.aim", path)
            text = path.read_text("utf-8")
            start = "engine=(await WebAssembly.instantiate(code))"
            self.assertIn(start, text)
            delayed = "await new Promise(r=>setTimeout(r,400));" + start
            path.write_text(text.replace(start, delayed, 1), "utf-8")
            self.assertIsNotNone(open_pages(path)[0]["ready"])

    def test_examples_match_the_original_program(self):
        with folder() as d:
            paths = []
            for name in ("use11/pranie", "use10/zapasy", "lab10/rysik", "lab8/pairs", "decisions/order"):
                paths.append(d / (name.replace("/", "-") + ".html"))
                create(EX / f"{name}.aim", paths[-1], cases=EX / f"{name}.test.csv")
            create(EX / "frames/ratio.aim", d / "ratio.html")
            pages = open_pages(*paths, d / "ratio.html")
            for page in pages:
                self.assertIsNotNone(page["ready"], page)
            self.assertEqual(pages[0]["text"], "IGNORE state=0,0,0,0")
            self.assertEqual((pages[2]["head"], pages[2]["text"]), ("Wynik", "5"))

    def test_changing_the_input_mode_never_changes_data(self):
        with folder() as d:
            (d / "echo.aim").write_text(ECHO, "utf-8")
            create(d / "echo.aim", d / "echo.html")
            steps = [["65 66 0 0 0 0", "t"], ["32 32 32 0 0 0", "t"], ["9 0 0 0 0 0", "t"], ["239 187 191 66 0 0", "t"],
                     ["65 0 66 0 0 0", "t"], ["", "t"], ["255 0 0 0 0 0", "t"]]
            result = open_pages(d / "echo.html", steps=steps)[0]["steps"]
            self.assertEqual([x["text"] for x in result], ["AB", "   ", "\t", "\ufeffB", None, "", None])
            for (before, _), x in zip(steps, result):
                self.assertEqual(x["back"], before or "0 0 0 0 0 0")

    def test_text_fields_keep_line_breaks(self):
        # input zamienia wklejony LF na spację. textarea zostawia dane bez zmian.
        source = "record Row { a: u8, b: [u8; 1], c: [u8; 12], d: [u8; 13], e: u16le }\nframe r: Row output 1 { emit r.a }\n"
        with folder() as d:
            (d / "p.aim").write_text(source, "utf-8")
            create(d / "p.aim", d / "p.html")
            self.assertEqual(open_pages(d / "p.html")[0]["fields"], ["input", "textarea", "textarea", "textarea", "input"])

    def test_changed_module_stops_the_page(self):
        with folder() as d:
            create(EX / "lab10/rysik.aim", d / "a.html", cases=EX / "lab10/rysik.test.csv")
            text = (d / "a.html").read_text("utf-8")
            # Zmiana trafia w wagi, których nie używa żadna z prób kontrolnych.
            start = text.index('"wasm":"') + 20000
            (d / "b.html").write_text(text[:start] + "A" * 400 + text[start+400:], "utf-8")
            # Dobry moduł, ale inny wynik jednej próby.
            want = int(re.search(r'"want":\[(\d+)', text)[1])
            (d / "c.html").write_text(text.replace(f'"want":[{want}', f'"want":[{want ^ 1}'), "utf-8")
            weights, result = open_pages(d / "b.html", d / "c.html")
            for page, reason in ((weights, "uszkodzony"), (result, "w 1 z 270 prób")):
                self.assertIsNone(page["ready"])
                self.assertIn("Nie można", page["head"])
                self.assertIn(reason, page["raw"])

    def test_every_operation_matches_numpy(self):
        """Losowe programy ze wszystkimi działaniami ramek, poza score, którego pakowanie nie obsługuje."""
        from tests.pack_plans import random_plan, run_modules
        jobs, seen = [], set()
        for seed in range(150):
            rng = np.random.default_rng(seed)
            plan, nets = random_plan(rng, seen)
            rows = np.concatenate([rng.integers(0, 256, (30, plan.width)), rng.integers(0, 3, (30, plan.width))]).astype(np.uint8)
            try:
                module, spec = compile_plan(plan, nets)
            except ValueError:
                continue
            jobs.append((module, spec, rows, digest(*execute(plan, nets, rows))))
        self.assertGreater(len(jobs), 130)
        self.assertGreaterEqual(seen, {"abs", "argmax", "argmin", "call", "count", "digit", "label", "masked_sum", "max",
                                       "min", "not", "select", "sum", "vector", "/", "%", "*", "-", "+", "and", "or"})
        self.assertEqual(run_modules(jobs), 0)


class Recipe(unittest.TestCase):
    def test_samples_do_not_change(self):
        # Zmiana przepisu wymaga tej samej zmiany w sample() na stronie.
        self.assertEqual(samples(6, 4).tolist(), SAMPLES)


SAMPLES = [[124, 174, 95, 104, 114, 16], [1, 3, 0, 1, 1, 3], [0, 0, 0, 0, 0, 0], [49, 57, 55, 56, 50, 52]]

if __name__ == "__main__":
    unittest.main()
