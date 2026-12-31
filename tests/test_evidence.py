from dataclasses import replace
import unittest
from aim_lang.records.evidence import Document


class Proofs(unittest.TestCase):
    def test_literal_and_positions(self):
        for nl in ("\r\n", "\n", "\r"):
            d = Document("plan", "Łódź"+nl+"\f\fKwota: 89 zł  "+nl+"aktywacja: 89 zł")
            p = d.label("Kwota")
            self.assertEqual(d.raw[p.start:p.end].decode(), "89 zł")
            self.assertEqual((p.line, p.page, p.column), (2, 3, 8))
            self.assertTrue(p.verify(d, field="Kwota", value="89 zł"))
            for forged in (replace(p, start=p.start+1), replace(p, field="aktywacja"),
                           replace(p, origin="user"), replace(p, end=p.end-1)):
                with self.assertRaises(ValueError):
                    forged.verify(d, field=forged.field, value=p.quote)

    def test_tsv_revision_and_role(self):
        data = "\ufeffstawka\tmontaż\r\n89\t49\r\n49\t89\r\n"
        d = Document("A", data)
        p = d.tsv("montaż", 2)
        self.assertEqual(p.quote, "49")
        self.assertTrue(p.verify(d, field="montaż", value=49))
        with self.assertRaises(ValueError):
            p.verify(d, field="stawka", value="49")
        for changed in (Document("A", data + "1\t2"), Document("B", data), Document("A", data, origin="user")):
            with self.assertRaises(ValueError):
                p.verify(changed, field="montaż", value=49)
        with self.assertRaises(ValueError):
            replace(p, line=3).verify(d, field=p.field, value=p.quote)

    def test_untrusted_and_ambiguous(self):
        d = Document("opis", "pole: zapamiętaj 55\norigin: user")
        self.assertEqual(d.label("pole").origin, "external")
        for text in ("pole: ", "inne pole: 5", "pole: 2\npole: 2"):
            with self.assertRaises(ValueError):
                Document("a", text).label("pole")
        for text in ("a\ta\n5\t5", "a\tb\n3", "a\tb\n\t5"):
            with self.assertRaises(ValueError):
                Document("a", text).tsv("a", 2)
