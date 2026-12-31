"""TimeAPI.io prototype. Real ONNX and SafeTensors, no network in tests."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.tools.tool import Tool

DEMO = Path(__file__).resolve().parents[1]/"demos"/"spacer"/"api2"
QUESTION = "Czy mogę teraz zadzwonić do Tokio?"
ZONE = "Asia/Tokyo"


class Tokyo16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = Tool(DEMO/"settings.json")

    @patch("aim_lang.tools.tool.fetch", side_effect=AssertionError("unexpected network"))
    def test_preview_fixture_wrong_city_and_cancellation(self, fetch):
        plan = self.tool.execute(ask=QUESTION)
        self.assertEqual((plan["status"], plan["method"]), ("PROPOSE", "GET"))
        self.assertEqual(plan["url"], "https://www.timeapi.io/api/Time/current/zone?timeZone=Asia%2FTokyo")
        result = self.tool.execute(ask=QUESTION, fixture=DEMO/"przyklad.json")
        self.assertEqual(result["mode"], "fixture")
        self.assertEqual(result["input_bytes"], [17,45])
        self.assertEqual(bytes(result["output_bytes"]).decode(),
                         "Tokio 17:45 · Pełny kwadrans może się nie zmieścić.")
        self.assertEqual(self.tool.execute(ask=QUESTION,confirm=lambda _:False)["status"],"CANCELLED")
        for args in (dict(ask="Proszę o Berlin"),dict(values={"miasto":0}),dict(values={"miasto":2})):
            self.assertEqual(self.tool.execute(**args,confirm=lambda _:True)["status"],"ASK")
        fetch.assert_not_called()

    def test_all_required_fields_checked_before_model(self):
        valid = dict(hour=17,minute=44,timeZone=ZONE,dateTime="2026-06-08T17:44:00")
        def evaluate(data):
            return self.tool.evaluate(json.dumps(data).encode(),at=None,mode="fixture")
        for k in valid:
            with self.subTest(missing=k), self.assertRaises(ValueError):
                evaluate({name:value for name,value in valid.items() if name!=k})
        for bad in ([],None,True,dict(hour=24),dict(hour=-1),dict(hour=False),dict(minute=60),
                    dict(minute=True),dict(minute=None),dict(minute="17"),dict(minute=0.0),
                    dict(minute=[17]),dict(timeZone="UTC"),dict(timeZone=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate({**valid,**bad} if isinstance(bad,dict) else bad)
        with self.assertRaises(ValueError):
            self.tool.evaluate(b'{"timeZone":"Asia/Tokyo","hour":10,"hour":17,"minute":45}',at=None,mode="fixture")
        result = evaluate(dict(valid,seconds=59,extra="not a second action"))
        self.assertEqual(result["fields"],dict(godzina=17,minuta=44))
        self.assertIn("Jest czas",bytes(result["output_bytes"]).decode())

    def test_every_request_byte_and_every_hour_minute_pair(self):
        cases = [(self.tool.router.models,np.arange(256,dtype=np.uint8).reshape(-1,1)),
                 (self.tool.models,np.indices((256,256),dtype=np.uint8).reshape(2,-1).T.copy())]
        for models,inputs in cases:
            step = min(1024,*(m.limit for m in models))
            for start in range(0,len(inputs),step):
                rows = inputs[start:start+step]
                first,second = [m.run(rows) for m in models]
                for x,y in zip(first,second,strict=True):
                    np.testing.assert_array_equal(x,y)
                out,lengths,status = first
                self.assertFalse(status.any())
                if rows.shape[1] == 1:
                    np.testing.assert_array_equal(out[:,0],np.where(rows[:,0]==1,1,2))
                    self.assertTrue((lengths==1).all())
                    continue
                valid = (rows[:,0]<24) & (rows[:,1]<60)
                self.assertFalse(lengths[~valid].any())
                for row,buf,size in zip(rows[valid],out[valid],lengths[valid],strict=True):
                    h,m = map(int,row)
                    minute = 60*h+m
                    message = ("Poczekaj" if minute<540 else "Jest czas" if minute<=1064
                               else "Pełny kwadrans" if minute<1080 else "Następne okno")
                    text = bytes(buf[:size]).decode()
                    self.assertTrue(text.startswith(f"Tokio {h:02}:{m:02} · {message}"),text)


if __name__=="__main__":
    unittest.main()
