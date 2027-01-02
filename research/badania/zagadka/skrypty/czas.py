"""Czas na sieci LOSOWEJ o ksztalcie SmolLM2-135M. Bez prawdziwych wag."""
from wspolne import *
from netdbg.model import Config, Model
import time
c = Config(layers=30, heads=9, groups=3, head=64, width=576, neurons=1536, vocab=49152, eps=1e-5, theta=1e5)
rng = np.random.default_rng(0); r = lambda *s: rng.standard_normal(s, np.float32) * 0.03
w = {"model.embed_tokens.weight": r(c.vocab, c.width), "model.norm.weight": np.ones(c.width, np.float32)}
for l in range(c.layers):
    for k, s in {"self_attn.q_proj": (576,576), "self_attn.k_proj": (192,576), "self_attn.v_proj": (192,576), "self_attn.o_proj": (576,576), "mlp.gate_proj": (1536,576), "mlp.up_proj": (1536,576), "mlp.down_proj": (576,1536)}.items(): w[f"model.layers.{l}.{k}.weight"] = r(*s)
    for k in ("input_layernorm", "post_attention_layernorm"): w[f"model.layers.{l}.{k}.weight"] = np.ones(576, np.float32)
m = Model(c, w, None, "losowa"); cs = Causes(m); B = Batch(m); bk = Backups(cs)
ids = np.concatenate([np.zeros((32,1),int), *[rng.integers(2, 49152, (32, 32))]*2], 1)
def t(f):
    a = time.perf_counter(); x = f(); return time.perf_counter() - a, x
tc, cl = t(lambda: B.clean(ids)); print("clean", round(tc, 2))
b = np.repeat(np.arange(32), 31); i = np.tile(np.arange(33, 64), 32); pl = b, i, ids[b, i+1]
for p in ("L0.H1", "L2.H3"):
    a, x = t(lambda: B.run(cl, {parse_piece(p): None})); l, _ = t(lambda: bk._ahead(x, pl)); k, _ = t(lambda: bk.look(cl, pl, {parse_piece(p): None}))
    print(p, "run", round(a, 2), "ahead", round(l, 2), "look", round(k, 2), "(run+ahead)/look", round((a+l)/k, 2))
print("miejsce 0: najwieksza roznica wzgl. miedzy ciagami", max(float(abs(x[:,0]-x[:1,0]).max()/abs(x[0,0]).max()) for x in cl.resid))
