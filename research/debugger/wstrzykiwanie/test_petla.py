"""Testy pętli bez pobierania modelu: jedna warstwa z losowymi wagami, o wymiarach SmolLM2."""

from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import sprawdz_petla as s
import wagi
from netdbg.model import Config, Model

CFG = Config(layers=2, heads=9, groups=3, head=64, width=576, neurons=1536, vocab=50, eps=1e-5, theta=1e5)


def network(seed=0, c=CFG, table=1):
    rng = np.random.default_rng(seed)
    shapes = {"self_attn.q_proj": (576, 576), "self_attn.k_proj": (192, 576), "self_attn.v_proj": (192, 576), "self_attn.o_proj": (576, 576),
              "mlp.gate_proj": (1536, 576), "mlp.up_proj": (1536, 576), "mlp.down_proj": (576, 1536), "input_layernorm": (576,), "post_attention_layernorm": (576,)}
    w = {"model.embed_tokens.weight": table * rng.standard_normal((c.vocab, c.width)), "model.norm.weight": np.ones(c.width)}
    for l in range(c.layers):
        w |= {f"model.layers.{l}.{k}.weight": rng.standard_normal(v) * 0.05 if len(v) == 2 else rng.uniform(0.5, 1.5, v) for k, v in shapes.items()}
    return Model(c, {k: np.ascontiguousarray(v, np.float32) for k, v in w.items()}, None, "sieć losowa")


class LoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = network()
        cls.out = s.check(cls.model, 1, [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3]])

    def test_every_rule_holds(self):
        self.assertEqual([k for k, ok in s.verdict(self.out).items() if not ok], [])
        self.assertEqual({(r["dlugosc_programu"], r["liczby"]) for r in self.out["porownania"]}, {(16, "FP32"), (16, "FP64"), (9, "FP32"), (9, "FP64")})

    def test_copied_weights_are_noticed(self):
        """Druga runda z osobną kopią macierzy Q liczy to samo, ale zasada „bez kopii wag” musi to wykryć."""
        import tempfile
        tables = lambda *a: {**wagi_tables(*a), "Q2": wagi_tables(*a)["Q"].copy()}
        wagi_tables = wagi.tables
        change = ("dwie-rundy", "siec.warstwa(h1, waga1, waga2, eps, Q,", "siec.warstwa(h1, waga1, waga2, eps, Q2,")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(wagi, "tables", tables):
            folder = s.variant(self.model, Path(tmp), 1, change=change)
            path = folder / "dwie-rundy.aim"
            path.write_text(path.read_text("utf-8").replace("weight Q:", "weight Q2: [f32; 576, 576]\nweight Q:"), "utf-8")
            facts = s.graph_facts(s.uruchom.Program(path), wagi_tables(self.model, 1))
        self.assertFalse(facts["zadna_nie_powtorzona"])
        self.assertFalse(s.verdict({**self.out, "graf": {**self.out["graf"], "dwie-rundy": facts}})["druga runda bez kopii wag"])

    def test_changed_weight_is_noticed(self):
        arrays = wagi.tables(self.model, 1)
        arrays["O"] = arrays["O"].copy()
        arrays["O"][0, 0] = np.nextafter(arrays["O"][0, 0], 1)
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            program = s.uruchom.Program(s.variant(self.model, Path(tmp), 1) / "zwykla.aim")
        self.assertFalse(s.graph_facts(program, arrays)["te_same_co_w_modelu"])

    def test_versions_share_the_module_and_the_weight_file(self):
        texts = {n: (s.FOLDER / f"{n}.aim").read_text("utf-8") for n in s.PROGRAMS}
        heads = {t.split("\n", 1)[1].split("net warstwa15")[0] for t in texts.values()}
        self.assertEqual(len(heads), 1)
        self.assertNotRegex((s.HERE / "uruchom.py").read_text("utf-8").lower(), r"alfa(?!-025\.aim)|petla(?!/)|h1|h2")


if __name__ == "__main__":
    unittest.main()
