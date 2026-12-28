"""Spakowane rekordy z zakresami i jednostkami w HTML i WebAssembly."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import aim_pack
from frame_io import metadata


SOURCE = """
record Pomiar {
    masa: u16le scale 1000 unit "kg" also "g" 1 in 0.001..=10.000
    sztuki: u8 in 1..=12
    temperatura: i16le scale 10 unit "°C" in -60.0..=60.0
    odczyt: u24le scale 1000 unit "kWh" also "Wh" 1 in 0.000..=16777.215
}
frame p: Pomiar output 32 {
    print raw(p.masa) print " " print p.sztuki print " "
    print raw(p.temperatura) print " " print raw(p.odczyt)
}
"""
ROW = dict(masa=dict(value="520", unit="g"), sztuki=1, temperatura=dict(value="-7.4", unit="°C"),
           odczyt=dict(value="1234.567", unit="kWh"))


# Mała atrapa DOM. Cały skrypt i moduł WebAssembly pochodzą z gotowego pliku HTML.
PAGE = r"""
const fs=require('node:fs'),assert=require('node:assert/strict');
const all={},make=()=>({value:'',dataset:{},append(...nodes){for(const n of nodes)if(n.id)all[n.id]=n;},
  setAttribute(k,v){this[k]=v;},removeAttribute(k){delete this[k];}});
const doc={getElementById:id=>all[id]??=make(),createElement:make,documentElement:make()};
const js=fs.readFileSync(process.argv[1],'utf8').match(/<script>([\s\S]*)<\/script>/)[1];
new Function('document','Option',js)(doc,function(t,v){this.text=t;this.value=v;});
const checks=Number(process.argv[2]),timeout=setTimeout(()=>{throw Error(all.raw?.textContent||'start');},5000);
function check(){
  if(!doc.documentElement.dataset.ready)return setImmediate(check);
  clearTimeout(timeout);
  assert.equal(doc.documentElement.dataset.ready,checks);
  const {f0,f1,f2,f3,u0,u3,c0,head,text,form,example}=all;
  const enter=(f,v)=>{f.value=v;form.oninput();};
  const choose=(u,v)=>{u.value=v;u.onchange();};
  const values=()=>[f0,f1,f2,f3].map(f=>f.value);
  if(checks===256){
    assert.deepEqual(values(),['','','','']);
    assert.equal(head.textContent,'Uzupełnij dane');
    choose(u0,'g');enter(f0,'520');enter(f1,'1');enter(f2,'-7,4');enter(f3,'1234.567');
    assert.equal(text.textContent,'520 1 -74 1234567');
    return;
  }
  assert.deepEqual(values(),['0,52','1','-7,4','1234,567']);
  assert.equal(c0.textContent,'= 520 g');
  choose(u0,'g');choose(u3,'Wh');
  assert.deepEqual(values(),['520','1','-7,4','1234567']);
  assert.equal(text.textContent,'520 1 -74 1234567');
  enter(f0,'10000');enter(f1,'12');enter(f2,'60');enter(f3,'16777215');
  assert.equal(text.textContent,'10000 12 600 16777215');
  choose(u0,'kg');choose(u3,'kWh');
  assert.deepEqual(values(),['10','12','60','16777,215']);
  for(const [f,v] of [[f0,'0'],[f0,'10.001'],[f1,'0'],[f1,'13'],[f1,'1,1'],[f2,'-60,1'],[f3,'16777.216']]){
    const old=f.value;enter(f,v);
    assert.equal(head.textContent,'Popraw dane');assert.equal(f['aria-invalid'],'true');
    enter(f,old);assert.equal(head.textContent,'Wynik');assert.equal(f['aria-invalid'],undefined);
  }
  for(const v of ['','0,520000000000000001','1.2,0','.5','1e0','+1','01','1.'+'0'.repeat(63)]){
    enter(f0,v);assert.equal(head.textContent,'Popraw dane');assert.equal(c0.textContent,'');
  }
  enter(f0,'0,0009');choose(u0,'g');
  assert.equal(u0.value,'kg');assert.equal(f0.value,'0,0009');assert.match(text.textContent,/0,001 kg/);
  enter(f0,'0.001'+'0'.repeat(59));enter(f2,'-60,0');enter(f3,'0');
  assert.equal(text.textContent,'1 12 -600 0');
  choose(u0,'g');choose(example,'0');
  assert.equal(u0.value,'kg');assert.equal(text.textContent,'520 1 -74 1234567');
}
check();
"""


class Pack18(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "pomiar.aim"
        self.source.write_text(SOURCE, "utf-8")
        self.cases = self.source.with_suffix(".test.csv")
        self.cases.write_text(json.dumps(ROW) + ',"520 1 -74 1234567"\n', "utf-8")

    def test_examples_are_encoded_from_the_model(self):
        raw, _ = aim_pack.load(self.source)
        weights = self.source.with_suffix(".safetensors")
        weights.write_bytes(raw)
        a = aim_pack.page(self.source, cases=self.cases)
        b = aim_pack.page(weights, cases=self.cases)
        self.assertEqual(a, b)
        self.assertIn('"examples":[[8,2,1,182,255,135,214,18]]', a[0])
        self.assertEqual(a[1]["checks"], 257)

    def test_invalid_example_leaves_no_output(self):
        for value in (dict(value="0,520", unit="kg"), dict(value="520", unit="mg"), 520):
            self.cases.write_text('\n' + json.dumps(dict(ROW, masa=value)) + ',"?"\n', "utf-8")
            with self.assertRaisesRegex(ValueError, "wiersz 2"):
                aim_pack.create(self.source, cases=self.cases)
            self.assertFalse(self.source.with_suffix(".html").exists())

    def test_no_silent_fallback_for_bad_measures(self):
        raw, _ = aim_pack.load(self.source)
        meta = metadata(raw, ".safetensors")
        for spec in ("{}", '{"masa":{"low":1,"high":999999}}', '{"brak":{"low":1,"high":2}}'):
            with patch.object(aim_pack, "metadata", return_value={**meta, "aim.measures": spec}):
                with self.assertRaises(ValueError):
                    aim_pack.fields(raw, 8)

    @unittest.skipUnless(shutil.which("node"), "Wykonanie strony wymaga Node.js")
    def test_wasm_form_with_and_without_examples(self):
        for cases, checks in ((None, 256), (self.cases, 257)):
            html = self.source.with_name(f"pomiar{checks}.html")
            aim_pack.create(self.source, html, cases=cases)
            run = subprocess.run([shutil.which("node"), "-e", PAGE, str(html), str(checks)],
                                 encoding="utf-8", capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
