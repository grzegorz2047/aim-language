"""Każdy widok na małej sieci z ukrytą odpowiedzią i na sieci losowej, w której nie ma czego znaleźć."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netdbg import rules, synthetic
from netdbg.aimview import AimView
from netdbg.findings import Findings
from netdbg.model import Config, parse_piece
from netdbg.runner import Runner, parse_edit
from netdbg.static import Static
from netdbg.trail import Trail


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = synthetic.planted()
        cls.r = Runner(cls.m)
        cls.ids = cls.m.encode(synthetic.SENTENCE)
        cls.t = cls.r.run(cls.ids)
        cls.dom = cls.m.find_word("dom")

    def answer(self, *edits, ids=None):
        return self.m.word(self.r.run(ids or self.ids, edits).logits[-1].argmax())


class RunnerTest(Base):
    def test_hidden_answer(self):
        self.assertEqual(self.answer(), "dom")
        self.assertEqual(self.answer(ids=self.m.encode("ryba kot")), "mleko")

    def test_matches_the_reference_implementation(self):
        try:
            import torch
            from transformers import LlamaConfig, LlamaForCausalLM
        except ImportError:
            self.skipTest("brak torch lub transformers")
        c = self.m.cfg
        ref = LlamaForCausalLM(LlamaConfig(
            vocab_size=c.vocab, hidden_size=c.width, intermediate_size=c.neurons, num_hidden_layers=c.layers,
            num_attention_heads=c.heads, num_key_value_heads=c.groups, head_dim=c.head, rms_norm_eps=c.eps,
            rope_parameters={"rope_type": "default", "rope_theta": c.theta}, rope_theta=c.theta,
            tie_word_embeddings=True, attn_implementation="eager")).eval()
        state = {"model.embed_tokens.weight": self.m.emb, "model.norm.weight": self.m.norm}
        names = {"n1": "input_layernorm", "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
                 "o": "self_attn.o_proj", "n2": "post_attention_layernorm", "gate": "mlp.gate_proj",
                 "up": "mlp.up_proj", "down": "mlp.down_proj"}
        for l, L in enumerate(self.m.layers):
            state |= {f"model.layers.{l}.{long}.weight": getattr(L, short) for short, long in names.items()}
        state["lm_head.weight"] = self.m.emb
        ref.load_state_dict({k: torch.tensor(np.array(v)) for k, v in state.items()})
        with torch.no_grad():
            theirs = ref(torch.tensor([self.ids])).logits[0].numpy()
        self.assertLess(np.abs(theirs - self.t.logits).max(), 1e-4)

    def test_later_words_do_not_change_earlier_ones(self):
        short = self.r.run(self.ids[:3])
        np.testing.assert_allclose(short.logits, self.t.logits[:3], atol=1e-4)

    def test_switching_off(self):
        self.assertEqual(self.answer("L1.H0=off"), "lis")
        self.assertEqual(self.answer("L0.H0=off"), "lis")
        for other in ("L0.H2=off", "L1.H2=off", "L2.H0=off", "L1.N3=off"):
            self.assertEqual(self.answer(other), "dom", other)

    def test_cutting_one_connection(self):
        # Pełne wyłączenie L0.H0 i samo przecięcie do K psują odpowiedź. Przecięcie do V jej nie psuje.
        self.assertEqual(self.answer("L0.H0->L1.K0=off"), "lis")
        self.assertEqual(self.answer("L0.H0->L1.H0=off"), "lis")
        self.assertEqual(self.answer("L0.H0->L1.V0=off"), "dom")
        self.assertEqual(self.answer("L1.H0->out=off"), "lis")
        # Potrzebny jest tylko zapis przy słowie 2, bo tam poprzednie było „lis”.
        self.assertEqual(self.answer("L0.H0[2]->L1.K0=off"), "lis")
        self.assertEqual(self.answer("L0.H0[1]->L1.K0=off"), "dom")

    def test_dead_head_changes_no_bit(self):
        for edit in ("L2.H3=off", "L2.H3~poprzednie", "L1.H0*1"):
            np.testing.assert_array_equal(self.r.run(self.ids, [edit]).logits, self.t.logits, edit)

    def test_continuing_from_the_edit_equals_full_run(self):
        for edits in (["L1.H0=off"], ["L2.N5=3"], ["L1.R4[2]=1.5"], ["L1=off"], ["L1.MLP*0.5", "L2.H1=off"],
                      ["L0.H0->L1.K0=off"], ["L1.H0->out=off"], ["L1.H0[4:2]=off"], ["L1<-dom sad lis las las"]):
            full, short = self.r.run(self.ids, edits), self.r.run(self.ids, edits, base=self.t)
            np.testing.assert_array_equal(full.logits, short.logits, str(edits))
            self.assertFalse(np.array_equal(full.logits, self.t.logits), edits)

    def test_the_clean_run_is_not_modified(self):
        z = self.t.z[1].copy()
        self.r.run(self.ids, ["L1.H0=off", "L1.N3=4", "L1.H1[2:0]=off"], base=self.t)
        np.testing.assert_array_equal(z, self.t.z[1])

    def test_edit_only_at_one_word(self):
        t = self.r.run(self.ids, ["L1.H0[2]=off"])
        np.testing.assert_array_equal(t.logits[:2], self.t.logits[:2])
        np.testing.assert_array_equal(t.z[1][0, 2], 0)
        self.assertEqual(self.m.word(t.logits[-1].argmax()), "dom")

    def test_replacing_from_another_sentence(self):
        # W drugim zdaniu po „lis” stało „most”. Wynik głowicy z tamtego zdania przenosi tamtą odpowiedź.
        self.assertEqual(self.answer("L1.H0<-sad lis most las lis"), "most")
        self.assertEqual(self.answer("L2<-sad lis most las lis"), "most")
        with self.assertRaisesRegex(ValueError, "tej samej liczby"):
            self.answer("L1.H0<-sad lis")

    def test_neuron_and_state_values(self):
        self.assertEqual(self.answer("L1.N3=40"), "mleko")
        t = self.r.run(self.ids, ["L1.R7[4]=2.5"])
        self.assertEqual(t.resid[2][4, 7], 2.5)

    def test_wrong_edits(self):
        for text in ("", "L9.H0=off", "L1.H0", "L1.H9=off", "L1.H0=3", "L1.K0=off", "L1.N3[4:0]=off", "L1.H0~nic",
                     "L1.H0->L0.H0=off", "L1.H0->L1.H1=off", "L1.MLP->L1.N3=off", "L1.R3*2", "L1.H0<-", "L1.H0[a]=off"):
            with self.assertRaises(ValueError, msg=text):
                parse_edit(text, self.m.cfg)
        with self.assertRaisesRegex(ValueError, "spoza zdania"):
            self.r.run(self.ids, ["L1.H0[7]=off"])


class StopTest(Base):
    def stop(self, *stops, **kw):
        r = self.r.run_until(self.ids, stops, **kw)
        return (r["hit"], r.get("layer"), r.get("stage"), r.get("words")), r

    def test_conditions(self):
        self.assertEqual(self.stop("L1")[0], ("L1", 1, "mlp", [4]))
        self.assertEqual(self.stop("L1.H0[4:2]>0.9")[0], ("L1.H0[4:2]>0.9", 1, "uwaga", [4]))
        self.assertEqual(self.stop("slowo=dom")[0], ("slowo=dom", 0, "uwaga", [2]))
        self.assertEqual(self.stop("odpowiedz=dom")[0][1:3], (1, "mlp"))
        self.assertEqual(self.stop("odpowiedz[1]=dom")[0], (None, None, None, None))
        self.assertEqual(self.stop("odpowiedz[2]=dom")[0][1:], (0, "mlp", [2]))
        self.assertIsNone(self.stop("L1.N3>50")[0][0])
        value = float(self.t.resid[2][3, 5])
        self.assertEqual(self.stop(f"L1.R5[3]>{value - .01:f}")[0][3], [3])
        self.assertIsNone(self.stop(f"L1.R5[3]>{value + .01:f}")[0][0])

    def test_really_stops(self):
        _, r = self.stop("L0.H0[1:0]>0.9")
        self.assertEqual((len(r["trace"].attn), len(r["trace"].act)), (1, 0))

    def test_resume_and_new_words(self):
        self.assertIsNone(self.stop("L1", after=(1, "mlp"))[0][0])
        hit, r = self.stop("slowo=dom", after=(0, "uwaga"), max_new=1)
        self.assertEqual((hit[3], r["new"]), ([5], 1))

    def test_stop_with_edit(self):
        self.assertIsNone(self.stop("odpowiedz=dom", edits=["L1.H0=off"], max_new=0)[0][0])

    def test_wrong(self):
        for text in ("L1.H0", "L1.K0>1", "odpowiedz=nieznane i drugie", "L1.H0=1", "L7"):
            with self.assertRaises(ValueError, msg=text):
                self.stop(text)


class TrailTest(Base):
    def setUp(self):
        self.trail = Trail(self.r, self.t, self.dom)

    def test_parts_add_up(self):
        paths = [[], [("L1.H0", 4)], [("L2.MLP", 4)], [("L2.N5", 4)], [("L2.MLP", 4), ("L1.H0", 4)],
                 [("L2.MLP", 4), ("L1.H0", 4), ("L0.H0", 2)], [("L2.H0", 4), ("L1.MLP", 2), ("L1.H1", 2)]]
        for path in paths:
            node = self.trail.expand(path)
            self.assertLess(abs(node["remainder"]), 1e-5, path)
        self.assertEqual(self.trail.root["value"], float(self.t.logits[4, self.dom]))

    def test_root_against_direct_sum(self):
        # Niezależne sprawdzenie jednego składnika: stan bez tej części przy tej samej skali.
        d = self.trail.direction
        value = next(p["value"] for p in self.trail.root["parts"] if p["piece"] == "L1.H0")
        self.assertAlmostEqual(value, float(self.r.output(self.t, parse_piece("L1.H0"))[4] @ d), places=5)

    def test_finds_the_hidden_way(self):
        self.assertEqual(self.trail.root["parts"][0]["piece"], "L1.H0")
        node = self.trail.expand([("L1.H0", 4)])
        self.assertEqual((node["parts"][0]["piece"], node["parts"][0]["pos"]), ("emb", 2))
        self.assertGreater(node["sources"][2]["weight"], 0.95)
        why = self.trail.why_attention("L1.H0", 4, 2)
        self.assertEqual(why["key"]["parts"][0]["piece"], "L0.H0")
        self.assertEqual(why["query"]["parts"][0]["piece"], "emb")
        for side in ("key", "query"):
            self.assertLess(abs(why[side]["remainder"]), 1e-3)

    def test_neurons_add_up_to_their_mlp(self):
        ids = self.m.encode("ryba kot")
        trail = Trail(self.r, self.r.run(ids), self.m.find_word("mleko"))
        self.assertEqual(trail.root["parts"][0]["piece"], "L1.MLP")
        node = trail.expand([("L1.MLP", 1)])
        self.assertEqual(node["neurons"][0]["piece"], "L1.N3")
        one = trail.expand([("L1.N3", 1)])
        self.assertAlmostEqual(one["value"], node["neurons"][0]["value"], places=9)

    def test_contrast(self):
        other = self.m.find_word("sad")
        t = Trail(self.r, self.t, self.dom, contrast=other)
        self.assertAlmostEqual(t.root["value"], float(self.t.logits[4, self.dom]) - float(self.t.logits[4, other]), 5)
        for contrast in (other, "mean"):
            self.assertLess(abs(Trail(self.r, self.t, self.dom, contrast=contrast).root["remainder"]), 1e-5)

    def test_wrong_paths(self):
        for path in ([("L1.H0", 3)], [("L0.H0", 4), ("L1.H0", 4)], [("L1.H0", 4), ("L1.MLP", 2)], [("L1.K0", 4)]):
            with self.assertRaises(ValueError, msg=path):
                self.trail.expand(path)
        with self.assertRaisesRegex(ValueError, "czystym"):
            Trail(self.r, self.r.run(self.ids, ["L1.H0=off"]), self.dom)


def names(rows):
    return {(r["piece"], r.get("mine"), r.get("port")) for r in rows}


class StaticTest(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.s = Static(cls.m)

    def test_copying_and_matching(self):
        for l in range(3):
            for h in range(4):
                v = self.s.view(f"L{l}.H{h}")
                self.assertEqual(v["copying"]["verdict"] == "tak", (l, h) in ((1, 0), (2, 0)), v["piece"])
                self.assertEqual(v["matching"]["verdict"] == "tak", (l, h) == (1, 2), v["piece"])

    def test_connection_from_both_sides(self):
        self.assertIn(("L0.H0", "K", ""), names(self.s.view("L1.H0")["partners"]["earlier"][0]["found"]))
        self.assertIn(("L1.H0", "O", "K"), names(self.s.view("L0.H0")["partners"]["later"][0]["found"]))

    def test_repeats(self):
        head = self.s.view("L1.H0")["repeats"]
        for kind in ("output", "attention"):
            self.assertEqual([r["piece"] for r in head[kind]["found"]], ["L2.H0"])
        self.assertEqual([r["piece"] for r in self.s.view("L1.N3")["repeats"]["whole"]["found"]], ["L2.N5"])

    def test_words(self):
        v = self.s.view("L1.N3")
        self.assertEqual((v["gate"]["more"][0]["word"], v["down"]["more"][0]["word"]), ("kot", "mleko"))

    def test_shared_parts_and_dead_head(self):
        self.assertEqual(self.s.view("L1.K1")["part_of"], ["L1.H2", "L1.H3"])
        dead = self.s.view("L2.H3")
        self.assertEqual((dead["channels"], dead["copying"]["ranks"]), ([], None))
        json.dumps([self.s.view(p) for p in ("L2.H3", "L0.MLP", "L1.V0", "L1.N3", "L1.O2")], allow_nan=False)


class ControlTest(unittest.TestCase):
    """W sieci losowej nie ma mechanizmów. Każdy niepusty wynik byłby fałszywym alarmem."""

    def test_nothing_found(self):
        for seed in range(3):
            m = synthetic.control(seed)
            s = Static(m)
            pieces = [f"L{l}.H{h}" for l in range(3) for h in range(4)] + [f"L{l}.N{n}" for l in range(3) for n in (0, 7)]
            for piece in pieces:
                v = s.view(piece)
                with self.subTest(seed=seed, piece=piece):
                    for key in ("copying", "matching"):
                        self.assertEqual(v.get(key, {"verdict": "nie"})["verdict"], "nie")
                    for side in v["partners"].values():
                        self.assertEqual([x["found"] for x in side], [[], []])
                    self.assertEqual([x["found"] for x in v["repeats"].values()], [[], []])

    def test_no_edit_brings_the_hidden_answer(self):
        m = synthetic.control()
        r, ids = Runner(m), m.encode(synthetic.SENTENCE)
        self.assertNotEqual(m.word(r.run(ids).logits[-1].argmax()), "dom")
        self.assertLess(abs(Trail(r, r.run(ids), 3).root["remainder"]), 1e-5)


class AimTest(Base):
    def setUp(self):
        try:
            import onnx, onnxruntime, safetensors  # noqa: F401
        except ImportError:
            self.skipTest("brak zależności AIM")
        self.aim = AimView(self.r)

    def test_exact_code(self):
        for piece in ("L1.H0", "L0.H3", "L1.N3", "L2.MLP"):
            e = self.aim.exact(piece, self.t)
            self.assertTrue(e["exact"], (piece, e["f64"]))
            self.assertLess(e["f32"]["max"], 1e-4)

    def test_comparison_notices_a_change(self):
        # Kod z wagami innej głowicy nie może przejść porównania.
        real = self.aim._ours
        self.aim._ours = lambda piece, x: real(parse_piece("L1.H1"), x)
        self.assertFalse(self.aim.exact("L1.H0", self.t)["exact"])

    def test_every_rule_runs_exactly(self):
        for sentence in (synthetic.SENTENCE, "lis lis lis", "kot lis"):
            t = self.r.run(self.m.encode(sentence))
            for rule in rules.RULES:
                self.assertTrue(self.aim.sketch("L0.H0", t, rule)["code_matches_rule"], (sentence, rule))

    def test_sketch_of_the_hidden_heads(self):
        self.assertEqual(self.aim.sketch("L0.H0", self.t)["rule"], "poprzednie")
        self.assertEqual(self.answer("L0.H0~poprzednie"), "dom")
        self.assertEqual(self.answer("L1.H0~po_takim_samym"), "dom")
        self.assertEqual(self.answer("L1.H0~pierwsze"), "sad")

    def test_the_repository_compiler_reads_the_files(self):
        from aim_lang.net.syntax import format_net, parse_net
        net = parse_net(self.aim.program(parse_piece("L1.H0"), 5)[0])
        self.assertEqual(parse_net(format_net(net)), net)


class FindingsTest(Base):
    def rows(self, *rows):
        base = {"kind": "connection", "a": "L0.H0", "b": "L1.K0", "strength": 0.4, "certainty": 0.9, "pass": "any"}
        return Findings.parse(json.dumps([{**base, **r} for r in rows]), self.m.cfg)

    def test_reads_every_kind(self):
        f = self.rows({}, {"kind": "repeated_output", "b": "L2.H0"}, {"kind": "repeated_attention", "b": "L2.H0"},
                      {"kind": "repeated_neuron", "a": "L1.N3", "b": "L2.N5"}, {"kind": "copying", "b": None},
                      {"kind": "matching", "b": "", "pass": "own"}, {"kind": "shared_direction", "b": "L2.MLP.down"})
        self.assertEqual((len(f.rows), f.rejected), (7, []))
        self.assertEqual([r["kind"] for r in f.about("L2.MLP", self.m.cfg)], ["shared_direction"])

    def test_shared_k_reaches_every_head_of_the_group(self):
        f = self.rows({})
        self.assertEqual([len(f.about(p, self.m.cfg)) for p in ("L1.H0", "L1.H1", "L1.H2", "L1.K0", "L0.H0")],
                         [1, 1, 0, 1, 1])

    def test_bad_rows_are_reported_one_by_one(self):
        f = self.rows({}, {"kind": "inny"}, {"a": "L9.H0"}, {"a": 3}, {"b": None}, {"strength": "dużo"},
                      {"strength": True}, {"pass": "maybe"}, {"a": "L1.X2"}, {"kind": ["connection"]})
        self.assertEqual((len(f.rows), [r["id"] for r in f.rejected]), (1, list(range(1, 10))))
        for text in ("{}", "nie json"):
            with self.assertRaises(ValueError):
                Findings.parse(text, self.m.cfg)

    def test_the_invented_example_is_marked_and_valid(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "findings.wymyslone.json"
        cfg = Config(30, 9, 3, 64, 576, 1536, 49152, 1e-5, 1e5)
        f = Findings.read(path, cfg)
        self.assertEqual((f.rejected, {r["kind"] for r in f.rows}.__len__()), ([], 7))
        self.assertTrue(all(r["note"].startswith("WYMYŚLONE") for r in f.rows))


if __name__ == "__main__":
    unittest.main()
