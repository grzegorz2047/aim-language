"""Clocks, quotas, replay, and local history with no external requests."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.tools.history import reserve, history
from aim_lang.learn.route import Catalog
from aim_lang.tools.tool import Tool, source_time, validate_freshness

ROOT = Path(__file__).resolve().parents[1]
COLD = ROOT/"demos/mroz"
AT = datetime(2026,1,3,8,30,tzinfo=timezone.utc)
Q = "Temperatura w Warszawie"


class Reads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog(ROOT/"demos/catalog.json")
        cls.tool = cls.catalog.tools["temperatura"]
        cls.raw = (COLD/"przyklad.json").read_bytes()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        state = patch.dict("os.environ", AIM_STATE_DIR=str(self.root/"licznik"))
        state.start()
        self.addCleanup(state.stop)

    def test_clock_validity_including_timezone_and_date(self):
        a = self.tool.evaluate(self.raw,at=AT,mode="live")
        self.assertNotEqual(a["read_at"],a["data_at"])
        for at in (AT+timedelta(seconds=1), AT-timedelta(seconds=1801)):
            with self.assertRaises(ValueError):
                self.tool.evaluate(self.raw,at=at,mode="live")
        rule = dict(self.catalog.tools["zegar"].config["freshness"])
        rule.pop("max_future_s", None)
        tokyo = {"dateTime":"2026-01-03T17:30:00+09:00","hour":17,"minute":30}
        self.assertEqual(source_time(rule,tokyo,AT),AT.isoformat())
        for data in (dict(tokyo,hour=16),dict(tokyo,dateTime="2026-01-03T17:30:00Z"),
                     dict(tokyo,dateTime="2026-01-03T17:30:00.001"),dict(tokyo,dateTime="2026-02-31T17:30")):
            with self.assertRaises(ValueError):
                source_time(rule,data,AT)
        d = self.catalog.tools["sredni"].config["freshness"]
        self.assertEqual(source_time(d,{"rates":[{"effectiveDate":"2026-01-01"}]},AT),
                         "2026-01-01T00:00:00+00:00")

    def test_invalid_freshness_and_rate(self):
        for config in (dict(version=2),dict(version=1,freshness={}),dict(version=2,freshness=None),
                       dict(version=2,freshness={"format":"timeline"}),
                       dict(version=2,freshness={"format":"date","max_age_s":0,"path":"/day","offset_minutes":60}),
                       dict(version=2,requests_per_minute=False)):
            with self.assertRaises(ValueError):
                validate_freshness(config)
        url = "https://api.example.org/"
        reserve(url,1,100)
        with self.assertRaisesRegex(ValueError,"Limit"):
            reserve(url+"other",1,159.99)
        reserve("https://api.example.net/",1,159.99)
        reserve(url,1,160)

    def test_damaged_receipt_is_reported_without_hiding_valid_data(self):
        import io
        directory = self.root / "historia"
        directory.mkdir()
        good = dict(format="aim.receipt/1", id="a"*24, attempted_at="2026-01-01")
        (directory/("read-"+good["id"]+".json")).write_text(json.dumps(good), "utf8")
        bad = directory/("read-"+"b"*24+".json")
        for payload in (b"{", b"[]", b"\xff", b"0"*16385):
            bad.write_bytes(payload)
            with patch("sys.stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(history(directory), [good])
                self.assertIn(bad.name, stderr.getvalue())
            with self.assertRaisesRegex(ValueError, bad.name):
                history(directory, delete="b"*24, confirm=True)
            self.assertEqual(bad.read_bytes(), payload)

    def test_opt_in_history_only_keeps_keys_and_result(self):
        target = self.root/"odczyt.json"
        directory = self.root/"log"
        with patch("aim_lang.tools.tool.datetime",wraps=datetime) as clock, patch("aim_lang.tools.tool.fetch",return_value=self.raw) as get:
            clock.now.return_value = AT
            self.catalog.execute(text=Q,confirm=lambda p:False, history=directory)
            self.assertEqual(list(self.root.iterdir()),[])
            live = self.catalog.execute(text=Q,confirm=lambda p:True, history=directory, save=target)
            later = self.catalog.execute(text=Q,replay=target)
            self.assertEqual(live["output_text"],later["output_text"])
            self.assertEqual(get.call_count,1)
        row, = history(directory)
        self.assertEqual(row["id"],live["receipt_id"])
        self.assertEqual(row["status"],"OK")
        self.assertIn("latitude",row["keys"])
        for omitted in ("52.23",Q,"body","temperature_2m","Warszawa"):
            self.assertNotIn(omitted,json.dumps(row,ensure_ascii=False))
        with self.assertRaises(ValueError):
            history(directory,delete=row["id"])
        history(directory,delete=row["id"],confirm=True)
        self.assertEqual(history(directory),[])
        self.assertTrue(target.is_file())

    def test_failed_attempt_does_not_create_response(self):
        log = self.root/"log"
        with patch("aim_lang.tools.tool.fetch",side_effect=ValueError("HTTP 502")), self.assertRaises(ValueError):
            self.tool.execute(ask=Q,confirm=lambda p:True,history=log)
        row, = history(log)
        self.assertEqual(row["status"],"ATTEMPT")
        self.assertNotIn("output",row)

    def test_catalog_declines_unknown_and_duplicate(self):
        with patch("aim_lang.tools.tool.fetch") as get:
            for text in ("Kiedy wyjść?", "Kurs euro; dodaj przelew", "Spac\u202eer w Krakowie", "„Spacer w Krakowie”"):
                self.assertEqual(self.catalog.execute(text=text,confirm=lambda p:True)["status"],"ASK")
            get.assert_not_called()
        config = self.root/"catalog.json"
        config.write_text(json.dumps({"version":1,"tools":["../settings.json"],"intents":{}}),"utf8")
        with self.assertRaises(ValueError):
            Catalog(config)
