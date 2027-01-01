"""K2 Horizon 3.7B w NumPy, z możliwością wyłączania głowic i podmiany ich wzorów. Tylko CPU.

Rachunek jest wspólny z nanbeige.py. Różnice: 36 warstw i jedno przejście, a norma działa osobno
na dwóch połowach zapisu. 15/8 to głowica 8 z warstwy 15, licząc od zera.
"""
import json
from pathlib import Path

import numpy as np

from nanbeige import Nanbeige, Weights

REVISION = "be17816c7c029f94a87ffd45602019cc1dfc750c"
WANTED = dict(attention_bias=False, attention_gate_func=None, hidden_act="silu", mova_num_experts=0, num_experts=0,
              query_key_norm=False, sliding_window=None, tie_word_embeddings=False)


class K2(Nanbeige):
    def __init__(self, folder):
        c = json.loads((Path(folder) / "config.json").read_text())
        rope = c["rope_parameters"]
        if {k: c[k] for k in WANTED} != WANTED or rope["rope_type"] != "default" or c["rope_head_dim"] != c["head_dim"]:
            raise ValueError("Nieobsługiwana odmiana modelu")
        self.real, self.loops, self.groups = c["num_hidden_layers"], 1, c["layernorm_num_groups"]
        self.L, self.H, self.KV = self.real, c["num_attention_heads"], c["num_key_value_heads"]
        self.d, self.dh, self.V = c["hidden_size"], c["head_dim"], c["vocab_size"]
        self.eps, self.w = np.float32(c["rms_norm_eps"]), Weights(folder)
        self.norm = self.w.get("model.norm.weight")
        self.freq = (1.0 / rope["rope_theta"] ** (np.arange(0, self.dh, 2, dtype=np.float32) / self.dh)).astype(np.float32)

    def scale(self, x):
        """Skala normy dla każdej liczby w zapisie. Każda grupa ma własną."""
        y = x.reshape(*x.shape[:-1], self.groups, -1)
        s = 1 / np.sqrt((y * y).mean(-1, keepdims=True) + self.eps)
        return np.broadcast_to(s, y.shape).reshape(x.shape)
