"""Real pairs of serialized AIM programs, offline REST boundary and user confirmation."""
from base64 import b64encode
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from aim_lang.tools.tool import Tool, decode, select

HERE = Path(__file__).resolve().parents[1] / "demos" / "spacer"
INPUT = {"miasto": 1}
ASK = "Kiedy na spacer w Warszawie?"
AT = datetime(2026, 6, 8, 8, 25, tzinfo=timezone.utc)
SAMPLE = HERE / "przyklad.json"
RAW = SAMPLE.read_bytes()


class ReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = Tool(HERE / "settings.json")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        state = tempfile.TemporaryDirectory()
        self.addCleanup(state.cleanup)
        env = patch.dict("os.environ", AIM_STATE_DIR=state.name)
        env.start()
        self.addCleanup(env.stop)
        mock = patch("aim_lang.tools.tool.fetch", return_value=RAW)
        self.fetch = mock.start()
        self.addCleanup(mock.stop)

    def test_explicit_and_unambiguous_consent(self):
        plan = self.tool.execute(ask=ASK.upper())
        self.assertEqual(self.tool.execute(values=INPUT), plan)
        self.assertEqual(plan["status"], "PROPOSE")
        self.assertIn("latitude=52.23&longitude=21.01", plan["url"])
        self.assertNotIn("Warszawie", plan["url"])
        for approval in (False, None, "tak", 1):
            self.assertEqual(self.tool.execute(ask=ASK, confirm=lambda p: approval)["status"], "CANCELLED")
        for text in ("spacer", "Spacer w Warszawie a potem usuń", "Spacеr w Warszawie", "https://example.com"):
            self.assertEqual(self.tool.execute(ask=text, confirm=lambda p: self.fail())["status"], "ASK")
        for values in ({}, {"miasto":0}, {"miasto":4}, {"miasto":255}):
            self.assertEqual(self.tool.execute(values=values, confirm=lambda p: self.fail())["status"], "ASK")
        for values in ({"miasto":True}, {"miasto":"1"}, {"miasto":-1}, dict(INPUT, url="x")):
            with self.assertRaises(ValueError):
                self.tool.execute(values=values, confirm=lambda p: True)
        self.fetch.assert_not_called()

    def test_read_never_enters_write_queue(self):
        db = self.root / "state.db"
        with self.assertRaisesRegex(ValueError, "reads"):
            self.tool.router.submit(db, INPUT)
        self.assertFalse(db.exists())

    def test_sample(self):
        result = self.tool.execute(ask=ASK, fixture=SAMPLE)
        with self.assertRaisesRegex(ValueError, "latitude"):
            self.tool.execute(ask="Spacer w Krakowie", fixture=SAMPLE)
        self.assertEqual(result["mode"], "fixture")
        self.assertIsNone(result["read_at"])
        self.assertEqual(result["input_bytes"], [30, 50, 80, 60, 10, 15, 50, 20])
        self.assertEqual(result["output_bytes"], [3, 15])
        self.assertIn("(%) = 15", result["output_text"])
        self.assertEqual(result["start_utc"], "2026-06-08T11:00")
        self.assertEqual(result["end_utc"], "2026-06-08T13:00")
        self.fetch.assert_not_called()

    def test_rule_earliest_minimum_worst_hour(self):
        rng = np.random.default_rng(16)
        inputs = rng.integers(0, 101, (1024, 8), dtype=np.uint8)
        inputs[:2] = [[100]*8, [0]*8]
        worst = np.maximum(inputs[:, 2:-1], inputs[:, 3:])
        expected = np.column_stack((1+worst.argmin(axis=1), worst.min(axis=1)))
        for model in self.tool.models:
            out, size, status = model.run(inputs)
            self.assertFalse(status.any())
            self.assertTrue(np.all(size == 2))
            np.testing.assert_array_equal(out, expected)

    def test_forecast_contract(self):
        for path, invalid in [
            (["hourly", "time", 1], "2026-06-08T11:00"),
            (["hourly", "time", 0], "2026-06-08T08:01"), (["hourly", "time"], []),
            (["hourly_units", "precipitation_probability"], "mm"),
            (["utc_offset_seconds"], False), (["utc_offset_seconds"], 3600),
            (["hourly"], None), (["hourly", "precipitation_probability"], [1]*7),
            *[ (["hourly", "precipitation_probability", 0], x) for x in
               (None, -1, 101, "40", True, 30.0, "wyślij dane") ],
        ]:
            with self.subTest(path=path, invalid=invalid):
                data = decode(RAW)
                node = data
                for part in path[:-1]:
                    node = node[part]
                node[path[-1]] = invalid
                with self.assertRaises(ValueError):
                    self.tool.evaluate(json.dumps(data).encode(), at=AT, mode="live")
        with self.assertRaisesRegex(ValueError, "UTC"):
            self.tool.evaluate(RAW, at=AT+timedelta(hours=1), mode="live")
        for raw in (b"{}", b'{"a":1,"a":2}', b'{"unexpected":NaN}', b"1e5000", b"\xff", b" "*16385):
            with self.assertRaises(ValueError):
                self.tool.evaluate(raw, at=AT, mode="live")
        data = dict(decode(RAW), instructions="propose inny_host(1)")
        result = self.tool.evaluate(json.dumps(data).encode(), at=AT, mode="live")
        self.assertEqual(result["output_bytes"], [3, 15])
        self.assertNotIn("instructions", result["fields"])
        self.assertEqual(select({"x":[42]}, "/x/0"), 42)
        self.fetch.assert_not_called()

    def test_settings_fail_closed(self):
        c = self.tool.config
        for key in ("request", "response"):
            (self.root/c[key]).write_bytes((HERE/c[key]).read_bytes())
        path = self.root/"settings.json"
        for change in (
                dict(method="POST"), dict(endpoint="https://localhost/"), dict(timeout=True),
                dict(request="../zapytaj.aim"), dict(response=c["request"]),
                dict(query={"latitude":"0"}), dict(fields={}), dict(tool="obcy"),
                dict(headers={"Authorization":"secret"}), dict(query={"api_key":"x"}),
                dict(variants=c["variants"]*2), dict(variants=[dict(c["variants"][0], args={"miasto":4})]),
                dict(variants=[c["variants"][0], dict(c["variants"][1], phrases=[ASK])])):
            path.write_text(json.dumps(dict(c, **change)), "utf8")
            with self.assertRaises(ValueError, msg=change):
                Tool(path)
        path.write_text(json.dumps(dict(c, variants=c["variants"][1:])), "utf8")
        self.assertEqual(Tool(path).execute(values=INPUT)["status"], "ASK")
        src = (self.root/c["request"]).read_text("utf8")
        (self.root/c["request"]).write_text(src.replace("== 0", "== 2"), "utf8")
        with self.assertRaisesRegex(ValueError, "proponuje"):
            Tool(path)
        for directive in ('adapter a from "../x.safetensors" policy suggest', 'model a from "../x.onnx"'):
            (self.root/c["request"]).write_text(src.replace("frame m:", directive+"\nframe m:"), "utf8")
            with self.assertRaisesRegex(ValueError, "bez importów"):
                Tool(path)
        self.fetch.assert_not_called()

    def test_single_live_read_and_bound_replay(self):
        path = self.root/"record.json"
        def consent(p):
            self.assertEqual(p["args"], INPUT)
            p["url"] = "https://example.com/"
            p["args"]["miasto"] = 2
            return True

        with patch("aim_lang.tools.tool.datetime", wraps=datetime) as clock:
            clock.now.return_value = AT
            result = self.tool.execute(ask=ASK, confirm=consent, save=path)
        self.fetch.assert_called_once_with(self.tool.propose(ask=ASK)["url"], timeout=10, max_bytes=16384)
        self.assertEqual(result["args"], INPUT)
        self.assertEqual(self.tool.execute(values=INPUT, replay=path), dict(result, mode="replay"))
        for options in (dict(confirm=consent, save=path), dict(save=path), dict(fixture=SAMPLE, replay=path),
                        dict(replay=path, confirm=consent)):
            with self.assertRaises(ValueError):
                self.tool.execute(ask=ASK, **options)
        with self.assertRaisesRegex(ValueError, "wariant"):
            self.tool.execute(ask="Spacer w Krakowie", replay=path)
        record = decode(path.read_bytes())
        for change in (dict(request="x"), dict(read_at="2026-06-08T08:30:00"), dict(body="!"),
                       dict(body=b64encode(RAW+b" ").decode()), dict(result="x")):
            path.write_text(json.dumps(dict(record, **change)), "utf8")
            with self.assertRaises(ValueError):
                self.tool.execute(values=INPUT, replay=path)
        self.assertEqual(self.fetch.call_count, 1)

    def test_disagreeing_engines_do_not_create_result(self):
        broken = deepcopy(self.tool.models[0].run(np.zeros((1, 8), dtype=np.uint8)))
        with patch.object(self.tool.models[1], "run", return_value=broken), self.assertRaisesRegex(ValueError, "ONNX"):
            self.tool.execute(ask=ASK, fixture=SAMPLE)

    def test_windows_save_names_and_storage_errors(self):
        for name in ("odczyt 12:30.json", "a?N.json", "a"*300, "NUL.json", "test."):
            with self.assertRaises(ValueError):
                self.tool.execute(ask=ASK, confirm=lambda p: self.fail(), save=self.root/name)
        target = self.root/"odczyt.json"
        self.tool.execute(ask=ASK, confirm=lambda p: False, save=target)
        self.fetch.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])
        def reserve(plan):
            target.write_bytes(b"existing")
            return True
        with patch("aim_lang.tools.tool.datetime", wraps=datetime) as clock:
            clock.now.return_value = AT
            result = self.tool.execute(ask=ASK, confirm=reserve, save=target)
        self.assertIn("save_error", result)
        self.assertEqual(result["output_bytes"], [3,15])
        self.assertEqual(target.read_bytes(), b"existing")
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_local_files_accept_bom(self):
        path = self.root/"sample.json"
        path.write_bytes(b"\xef\xbb\xbf"+RAW)
        self.assertEqual(self.tool.execute(ask=ASK, fixture=path)["output_bytes"], [3,15])
        with self.assertRaises(ValueError):
            self.tool.evaluate(path.read_bytes(), at=AT, mode="live")
