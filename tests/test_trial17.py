import unittest

from demos.proba17.pomiar import assess


class Trial(unittest.TestCase):
    def test_frozen_sources_are_evaluation_only(self):
        result = assess(True)
        self.assertEqual(result["excluded"],[])
        self.assertEqual(result["raw"],result["unique"])
        self.assertFalse(result["general_activation"])
        self.assertFalse(result["human_trial"])
        for values, wanted in ((result["project"],(27,0,193)),(result["unique"]["N1"],(45,27,148)),(result["previous"],(67,5,148)),
                               (result["unique"]["candidate"],(67,0,153))):
            self.assertEqual((values["correct"],values["wrong"],values["refused"]),wanted)
        self.assertEqual([p["candidate"]["correct"] for p in result["by_source"]],[38,29])
        self.assertEqual([p["correct"] for p in result["project_sources"]],[18,9])
        for r in result["rows"]:
            if r["candidate"] != "ASK":
                ev = r["evidence"]
                lo,hi = ev["span"]
                self.assertEqual(r["text"].encode()[lo:hi].decode(),ev["quote"])
