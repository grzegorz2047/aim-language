"""Półka CLI. Rzeczywiste modele SafeTensors i ONNX na tych samych wejściach."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from demos.polka.returns14 import Report, Question, COLUMNS, _csv, HERE, main, load, table

BOOK = load(HERE/"system.csv")
COUNT = load(HERE/"liczenie.csv")


def response(report, values):
    """values to sekwencja (magazyn, SKU, liczba, półka)."""
    by_key = {item.key:uid for uid,item in report.items.items()}
    return _csv(COLUMNS,((report.id,by_key[m,s],m,s,v,h) for m,s,v,h in values))


def indexed(text):
    return {(r["magazyn"],r["sku"]):r for r in table(text,";")[1]}


class PartialReturns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = Report(BOOK,COUNT)
        cls.single = response(cls.report,[("A1","000154",3,"")])

    def test_partial_one_and_all_untouched(self):
        r = self.report
        original = r.sheet()
        self.assertEqual(len(indexed(original)),6)
        self.assertTrue(all(not row["ilosc"] for row in indexed(original).values()))
        self.assertEqual(len(indexed(r.sheet(study=True))),8)
        text,summary = r.merge([self.single])
        self.assertEqual(summary,dict(report=r.id,rows=11,returned=1,outstanding=6))
        rows = indexed(text)
        self.assertEqual(len(rows),11)
        new = rows["A1","000154"]
        self.assertEqual([new[x] for x in ("system","spis","powtorka","stan_przed","stan_po")],
                         ["[3]","[0]","3","1","0"])
        for key,row in rows.items():
            if key != ("A1","000154"):
                self.assertEqual(row["powtorka"],"")
                self.assertEqual(row["stan_po"],row["stan_przed"])
        self.assertEqual(rows["A1","CZAPKA-12"]["spis"],"[8, 8]")
        self.assertEqual(rows["B2","SZAL-18"]["spis"],"[]")
        self.assertEqual(rows["B2","TORBA-01"]["stan_po"],"0")
        self.assertEqual(r.sheet(),original)

    def test_multiple_partial_returns_and_zero_is_a_measurement(self):
        other = response(self.report,[("A1","CZAPKA-12",8,""),("B2","SZAL-18",0,"")])
        merged,info = self.report.merge([self.single,other])
        self.assertEqual((info["returned"],info["outstanding"]),(3,5))
        self.assertEqual(indexed(merged)["B2","SZAL-18"]["roznica_po"],"-6")
        self.assertEqual(indexed(merged)["A1","CZAPKA-12"]["stan_po"],"0")
        self.assertEqual(self.report.merge([other,self.single])[0],merged)

    def test_foreign_source_changed_key_stale_options_and_conflict(self):
        r = self.report
        other = Report(BOOK,COUNT)
        self.assertNotEqual(r.id,other.id)
        restore = Report.restore(BOOK,COUNT,json.dumps(r.manifest))
        self.assertEqual(restore.sheet(),r.sheet())
        with self.assertRaises(Question):
            Report.restore(BOOK,COUNT.replace(";721",";720"),json.dumps(r.manifest))
        bad = json.loads(json.dumps(r.manifest))
        bad["options"]["percent"]=21
        with self.assertRaises(Question):
            Report.restore(BOOK,COUNT,json.dumps(bad))
        for text in (self.single.replace("000154","154"), self.single.replace("A1","B2"),
                     self.single.replace(";3;",";16777216;"),self.single.replace(";3;",";-1;"),
                     other.sheet(),self.single.replace(r.id,other.id),r.sheet()):
            with self.assertRaises(Question):
                r.merge([text])
        with self.assertRaises(Question):
            r.merge([self.single,self.single])
        with self.assertRaises(Question):
            r.merge([self.single,self.single.replace(";3;",";4;")],separate=True)

    def test_sum_only_named_separate_shelves_with_permission_and_range(self):
        def answer(n, label):
            return response(self.report,[("A1","000154",n,label)])
        a,b = answer(1,"I"),answer(2,"II")
        self.assertEqual(self.report.merge([a,b],separate=True),self.report.merge([self.single]))
        with self.assertRaises(Question):
            self.report.merge([a,b])
        for conflict in (a,answer(16777215,"II"),self.single):
            with self.assertRaises(Question):
                self.report.merge([a,conflict],separate=True)

    def test_unsafe_keys_and_thresholds(self):
        for sku in ("=AA","＠123","\u200bZ"," 065","A\u0301",""):
            with self.assertRaises(Question):
                Report(BOOK.replace("000154",sku),COUNT)
        for option in (dict(absolute=256),dict(percent=0),dict(seed=-1)):
            with self.assertRaises(ValueError):
                Report(BOOK,COUNT,**option)

    def test_partial_scoring_denominators_and_refusal_without_consent(self):
        r = self.report
        for consent in (None,True,"","someone-else"):
            with self.assertRaises(Question):
                r.assess([self.single],consent=consent)
        result = r.assess([self.single],consent=r.id)
        for key in ("rules","absolute"):
            head = result[key]["first"]["all"]
            self.assertEqual((head["planned"],head["checked"],head["unknown"],head["confirmed"]),(4,1,3,0))
        self.assertNotIn("000154",json.dumps(result))
        self.assertNotIn("TORBA",json.dumps(result))

    def test_complete_comparison_can_disprove_priority(self):
        # 20 dużych różnic po 2 szt. przy stanie 100, 20 małych przy stanie 1,
        # 6 niższych priorytetów i 4 pozycje zgodne. Wszystkie znane po powtórce.
        specs = [("L",20,100,98),("S",20,1,0),("M",6,50,49),("E",4,4,4)]
        left,right,answers = [],[],[]
        for prefix,n,book,count in specs:
            for i in range(n):
                sku = prefix+str(i)
                left.append(("A",sku,book))
                right.append(("A",sku,count))
                if prefix=="S":
                    actual = int(i!=0)
                elif sku=="L0":
                    actual = 101
                elif sku=="L1":
                    actual = 100
                elif sku=="E0":
                    actual = 5
                else:
                    actual = count
                answers.append(("A",sku,actual,""))
        cols = ["magazyn","sku","ilosc"]
        r = Report(_csv(cols,left),_csv(cols,right))
        self.assertEqual(len(r.study),50)
        self.assertTrue(set(r.sample).isdisjoint(r.heads["rules"]+r.heads["absolute"]))
        data = response(r,answers)
        result = r.assess([data],consent=r.id)
        rule,absolute = result["rules"],result["absolute"]
        self.assertEqual(rule["first"]["small"]["planned"],20)
        self.assertEqual(absolute["first"]["small"]["planned"],0)
        self.assertEqual([x["first"]["all"]["confirmed"] for x in (rule,absolute)],[1,18])
        self.assertEqual(absolute["first"]["all"]["reversed"],1)
        self.assertEqual([x["missed"]["all"]["confirmed"] for x in (rule,absolute)],[24,7])
        self.assertEqual(result["random_outside"]["all"]["hidden"],1)
        self.assertEqual(result["random_outside"]["small"]["planned"],4)
        self.assertEqual(result["random_outside"]["all"]["checked"],10)
        # Zmiana progów może zmienić próbę kontrolną. Porównujemy te same 46 różnic.
        discrepancies = [row for row in answers if not row[1].startswith("E")]
        before = indexed(r.merge([response(r,discrepancies)])[0])
        alternate = Report(_csv(cols,left),_csv(cols,right),percent=10,absolute=1)
        self.assertNotEqual(r.items[r.queue[0]].key,alternate.items[alternate.queue[0]].key)
        after = indexed(alternate.merge([response(alternate,discrepancies)])[0])
        for key,row in after.items():
            for field in ("system","spis","powtorka","stan_po","roznica_po"):
                self.assertEqual(row[field],before[key][field])

    def test_cli_no_partial_file_on_error_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as work,redirect_stdout(StringIO()),redirect_stderr(StringIO()) as err:
            base = Path(work)/"shift"
            self.assertEqual(main(["issue",str(base)]),0)
            report = Report.restore(BOOK,COUNT,load(base/"zlecenie.json"))
            answer = Path(work)/"answer.csv"
            answer.write_text(response(report,[("A1","000154",3,"")]),encoding="utf-8",newline="")
            output = Path(work)/"all.csv"
            args = ["merge",str(base),str(answer),"-o",str(output)]
            self.assertEqual(main(args[:3]+[str(answer)]+args[3:]),2)
            self.assertFalse(output.exists())
            self.assertEqual(main(args),0)
            data = output.read_bytes()
            self.assertEqual(main(args),1)
            self.assertEqual(output.read_bytes(),data)
            score = Path(work)/"scores.json"
            args = ["assess",str(base),str(answer),"-o",str(score),"--consent"]
            self.assertEqual(main(args+["wrong"]),2)
            self.assertIn("ASK",err.getvalue())
            self.assertFalse(score.exists())
            self.assertEqual(main(args+[report.id]),0)
            self.assertEqual(json.loads(load(score))["report"],report.id)


if __name__=="__main__":
    unittest.main()
