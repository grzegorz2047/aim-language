"""Polecenia strony i wiersza poleceń na małej sieci: dane, serwer i komunikaty błędów."""

from http.client import HTTPConnection
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from netdbg import synthetic
from netdbg.server import make_server
from netdbg.session import Session


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.s = Session(synthetic.planted(), examples=[synthetic.SENTENCE])
        self.ids = self.s.run(synthetic.SENTENCE)["ids"]

    def test_compare_separates_cause_from_no_effect(self):
        hit = self.s.compare(self.ids, ["L1.H0=off"])
        self.assertTrue(hit["changed"])
        self.assertEqual((hit["word"], hit["after"][0]["word"]), ("dom", "lis"))
        dead = self.s.compare(self.ids, ["L2.H3=off"])
        self.assertTrue(dead["identical"] and not dead["changed"] and dead["max_change"] == 0)

    def test_verify_confirms_and_refutes(self):
        checks = [{"edit": e, "value": 1} for e in ("L1.H0[4]=off", "L2.H1[4]=off", "L1.H0[4:2]=off", "L1.H0[4:1]=off")]
        self.assertEqual([c["verdict"] for c in self.s.verify(self.ids, checks)],
                         ["potwierdzone", "bez wpływu", "potwierdzone", "bez wpływu"])
        # Ta sama zmiana z oczekiwaniem w drugą stronę nie jest potwierdzeniem.
        self.assertEqual(self.s.verify(self.ids, [{"edit": "L1.H0=off", "value": -1}])[0]["verdict"], "przeciwnie")

    def test_shown_parts_and_rest_give_the_whole(self):
        r = self.s.trail(self.ids, count=3)
        total = sum(p["value"] for p in r["parts"]) + r["rest"]["value"] + r["remainder"]
        self.assertAlmostEqual(total, r["target"]["logit"], places=9)

    def test_edited_map_and_watch(self):
        self.assertEqual(self.s.run(ids=self.ids, edits=["L1.H0=off"])["lens"][-1][4][0], "lis")
        w = self.s.watch(self.ids, 1, "mlp", 4)
        self.assertEqual((w["answers"][0]["word"], len(w["attention"]), len(w["attention"][0])), ("dom", 4, 5))

    def test_limits(self):
        for call in (lambda: self.s.run(""), lambda: self.s.run(ids=[999]), lambda: self.s.run(" ".join(["lis"] * 200)),
                     lambda: self.s.watch(self.ids, 5, "mlp", 0), lambda: self.s.stop([], ids=self.ids)):
            with self.assertRaises(ValueError):
                call()


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(Session(synthetic.planted()), 0)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def ask(self, method, path, body=None, **headers):
        c = HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **headers})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def call(self, name, **args):
        status, data = self.ask("POST", "/api/" + name, args)
        self.assertEqual(status, 200, data)
        return json.loads(data)

    def test_every_view(self):
        ids = self.call("run", text=synthetic.SENTENCE)["ids"]
        for name, args in {"info": {}, "watch": {"ids": ids, "layer": -1, "stage": "mlp", "pos": 0},
                           "here": {"ids": ids, "piece": "L1.H0", "pos": 4}, "trail": {"ids": ids, "path": [["L1.H0", 4]]},
                           "why": {"ids": ids, "piece": "L1.H0", "pos": 4, "source": 2}, "weights": {"piece": "L1.N3"},
                           "verify": {"ids": ids, "checks": [{"edit": "L1.H0=off"}]}, "compare": {"ids": ids, "edits": ["L1.H0=off"]},
                           "heads": {}, "findings": {}, "stop": {"ids": ids, "stops": ["L1"]}, "aim": {"ids": ids, "piece": "L1.H0"},
                           "load_findings": {"text": "[]"}}.items():
            with self.subTest(name):
                self.call(name, **args)

    def test_page_files_only(self):
        self.assertEqual(self.ask("GET", "/")[0], 200)
        for path in ("/../netdbg/model.py", "/netdbg/model.py", "/README.md"):
            self.assertEqual(self.ask("GET", path)[0], 404)

    def test_refuses_other_sites_and_wrong_requests(self):
        self.assertEqual(self.ask("GET", "/", Host="example.com")[0], 403)
        self.assertEqual(self.ask("POST", "/api/info", {}, Host="example.com:80")[0], 403)
        self.assertEqual(self.ask("POST", "/api/info", {}, **{"Content-Type": "text/plain"})[0], 400)
        for name, args, status in (("_trace", {"ids": [1]}, 404), ("run", {"nic": 1}, 400), ("run", {"text": "lis", "edits": ["źle"]}, 400)):
            code, data = self.ask("POST", "/api/" + name, args)
            self.assertEqual(code, status)
            self.assertIn("error", json.loads(data))


class CommandTest(unittest.TestCase):
    def run_it(self, *args):
        return subprocess.run([sys.executable, str(ROOT), "--siec", "mala", *args], capture_output=True, text=True, encoding="utf-8")

    def test_commands(self):
        s = synthetic.SENTENCE
        for args, part in ((["krok", s], "L2"), (["krok", s, "--stop", "L1.H0[4:2]>0.9"], "Policzone warstwy: 1 z 3"),
                           (["porownaj", s, "--zmiana", "L1.H0=off"], "zmieniła odpowiedź"),
                           (["slad", s, "--droga", "L1.H0:4"], "patrzy na słowo 2 „dom”"),
                           (["wagi", "L1.H0"], "Kopiuje słowa: tak"), (["kod", "L1.N3", s], "KOD DOKŁADNY"),
                           (["kod", "L0.H0", s, "--szkic"], "SZKIC")):
            r = self.run_it(*args)
            self.assertEqual((r.returncode, r.stderr), (0, ""), args)
            self.assertIn(part, r.stdout)
        self.assertEqual(json.loads(self.run_it("wagi", "L1.H0", "--json").stdout)["piece"], "L1.H0")

    def test_plain_errors(self):
        r = self.run_it("wagi", "L9.H9")
        self.assertEqual((r.returncode, r.stderr.strip()), (1, "Błąd: W tym modelu nie ma części L9.H9."))


if __name__ == "__main__":
    unittest.main()
