"""Wagi modelu z rodziny Llama w NumPy, tokenizer i nazwy części sieci."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
import re
import urllib.request

import numpy as np


REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
FILES = {  # Plik i jego SHA-256. Inna zawartość oznacza inny model.
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}
CHAT = ("<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"
        "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")


# Nazwy części. Jedna gramatyka dla strony, poleceń, zmian i znalezisk.

@dataclass(frozen=True)
class Piece:
    """Część sieci. kind: emb, out, H, Q, K, V, O, N, R, MLP, gate, up, down albo L (cała warstwa)."""
    kind: str
    layer: int = -1
    index: int = -1

    def __str__(self):
        if self.layer < 0:
            return self.kind
        if self.kind == "L":
            return f"L{self.layer}"
        if self.kind == "MLP":
            return f"L{self.layer}.MLP"
        if self.kind in ("gate", "up", "down"):
            return f"L{self.layer}.MLP.{self.kind}"
        return f"L{self.layer}.{self.kind}{self.index}"


_PIECE = re.compile(r"L(\d{1,4})(?:\.(?:([HQKVONR])(\d{1,6})|MLP(?:\.(gate|up|down))?))?\Z")


def parse_piece(text, cfg=None) -> Piece:
    """Odczytaj nazwę części. Z podaną konfiguracją sprawdź, czy taka część istnieje."""
    if not isinstance(text, str):
        raise ValueError(f"Nazwa części musi być tekstem, a nie {text!r}.")
    text = text.strip()
    if text in ("emb", "out"):
        return Piece(text)
    m = _PIECE.match(text)
    if not m:
        raise ValueError(f"Nie znam części {text!r}. Przykłady: L3.H1, L5.K2, L10.N17, L7.MLP, emb.")
    layer = int(m[1])
    if m[2]:
        piece = Piece(m[2], layer, int(m[3]))
    elif "MLP" in text:
        piece = Piece(m[4] or "MLP", layer)
    else:
        piece = Piece("L", layer)
    if cfg is not None:
        limit = {"H": cfg.heads, "Q": cfg.heads, "O": cfg.heads, "K": cfg.groups, "V": cfg.groups,
                 "N": cfg.neurons, "R": cfg.width}.get(piece.kind)
        if layer >= cfg.layers or limit is not None and piece.index >= limit:
            raise ValueError(f"W tym modelu nie ma części {text}.")
    return piece


@dataclass(frozen=True)
class Config:
    layers: int
    heads: int
    groups: int
    head: int
    width: int
    neurons: int
    vocab: int
    eps: float
    theta: float

    @classmethod
    def read(cls, c):
        wrong = [k for k, ok in (("hidden_act", "silu"), ("attention_bias", False), ("mlp_bias", False),
                                 ("rope_scaling", None), ("tie_word_embeddings", True),
                                 ("model_type", "llama")) if c.get(k, ok) != ok]
        if wrong or c.get("rope_interleaved"):
            raise ValueError(f"Nieobsługiwane ustawienia modelu: {', '.join(wrong) or 'rope_interleaved'}.")
        heads = c["num_attention_heads"]
        return cls(c["num_hidden_layers"], heads, c.get("num_key_value_heads", heads),
                   c.get("head_dim") or c["hidden_size"] // heads, c["hidden_size"],
                   c["intermediate_size"], c["vocab_size"], c["rms_norm_eps"], float(c["rope_theta"]))


def read_safetensors(path):
    """Wczytaj plik SafeTensors jako FP32. BF16 to górna połowa FP32, więc zamiana nic nie gubi."""
    path = Path(path)
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if size > 100_000_000:
            raise ValueError("Niepoprawny nagłówek SafeTensors.")
        header = json.loads(f.read(size))
    data = np.memmap(path, np.uint8, "r", offset=8 + size)
    result = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = data[a:b]
        if info["dtype"] == "BF16":
            array = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F32":
            array = np.frombuffer(raw, "<f4").copy()
        else:
            raise ValueError(f"Nieobsługiwany typ wagi {name}: {info['dtype']}.")
        result[name] = array.reshape(info["shape"])
    return result


class Layer:
    """Wagi jednej warstwy. Macierze mapują wektor kolumnowy: wynik = W @ x."""

    def __init__(self, w, prefix):
        part = {"n1": "input_layernorm", "q": "self_attn.q_proj", "k": "self_attn.k_proj",
                "v": "self_attn.v_proj", "o": "self_attn.o_proj", "n2": "post_attention_layernorm",
                "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
        for name, key in part.items():
            setattr(self, name, w[f"{prefix}.{key}.weight"])


class Model:
    def __init__(self, cfg, weights, tokenizer, name):
        self.cfg, self.tokenizer, self.name = cfg, tokenizer, name
        self.emb = weights["model.embed_tokens.weight"]
        self.norm = weights["model.norm.weight"]
        self.layers = [Layer(weights, f"model.layers.{i}") for i in range(cfg.layers)]
        if self.emb.shape != (cfg.vocab, cfg.width):
            raise ValueError("Rozmiar tabeli słów nie zgadza się z konfiguracją.")

    @classmethod
    def load(cls, folder):
        from tokenizers import Tokenizer
        folder = Path(folder)
        cfg = Config.read(json.loads((folder / "config.json").read_text("utf-8")))
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        return cls(cfg, read_safetensors(folder / "model.safetensors"), tokenizer, "SmolLM2-135M-Instruct")

    # Wagi jednej głowicy. Głowice z tej samej grupy dostają te same K i V.
    def group(self, head):
        return head * self.cfg.groups // self.cfg.heads

    def head(self, layer, head):
        L, n = self.layers[layer], self.cfg.head
        g = self.group(head)
        return (L.q[head * n:(head + 1) * n], L.k[g * n:(g + 1) * n],
                L.v[g * n:(g + 1) * n], L.o[:, head * n:(head + 1) * n])

    def encode(self, text, chat=False):
        ids = self.tokenizer.encode(CHAT.format(text) if chat else text, add_special_tokens=False).ids
        if not ids:
            raise ValueError("Wpisz zdanie.")
        return ids

    def word(self, i):
        """Token w postaci widocznej: spacja jako ␣, nowy wiersz jako ⏎."""
        text = self.tokenizer.decode([int(i)], skip_special_tokens=False)
        if "\ufffd" in text:  # Część znaku UTF-8. Pokaż surowy zapis tokenu.
            text = self.tokenizer.id_to_token(int(i)) or text
        return text.replace(" ", "␣").replace("\n", "⏎").replace("\t", "⇥") or f"<{int(i)}>"

    def find_word(self, text):
        """Znajdź token odpowiadający słowu. Przyjmij też zapis z ␣ lub sam numer z #."""
        if re.fullmatch(r"#\d+", text):
            i = int(text[1:])
            if i < self.cfg.vocab:
                return i
        ids = self.tokenizer.encode(text.replace("␣", " ").replace("⏎", "\n"), add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(f"{text!r} to {len(ids)} tokenów, a potrzebny jest dokładnie jeden. "
                             "Na początku słowa zwykle jest spacja (␣).")
        return ids[0]


def default_folder():
    return Path(os.environ.get("AIM_DEBUGGER_MODEL")
                or Path.home() / ".cache" / "aim-debugger" / f"SmolLM2-135M-Instruct-{REVISION[:12]}")


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(folder=None, log=print):
    """Zwróć katalog z modelem. Pobierz brakujące pliki i sprawdź ich skróty."""
    folder = Path(folder or default_folder())
    for name, digest in FILES.items():
        path = folder / name
        if path.exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        log(f"Pobieram {name} ({REPO}, rewizja {REVISION[:12]})…")
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}") as r, \
                part.open("wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        if _digest(part) != digest:
            part.unlink()
            raise ValueError(f"Pobrany plik {name} ma inny skrót SHA-256 niż oczekiwany.")
        part.replace(path)
    return folder


def rope(cfg, length):
    """Kosinusy i sinusy obrotów pozycji, liczone w FP32 tak jak w implementacji wzorcowej."""
    freq = 1.0 / (np.float32(cfg.theta) ** (np.arange(0, cfg.head, 2, dtype=np.float32) / cfg.head))
    angle = np.arange(length, dtype=np.float32)[:, None] * freq.astype(np.float32)
    angle = np.concatenate([angle, angle], -1)
    return np.cos(angle), np.sin(angle)


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + np.concatenate([-x[..., half:], x[..., :half]], -1) * sin


def silu(x):
    # Dla dużych ujemnych x wynik jest zerem, bez ostrzeżeń o przepełnieniu.
    return x / (1 + np.exp(-np.clip(x, -80, None)))


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def scale(x, eps):
    """Odwrotność długości (RMS) każdego wiersza."""
    return 1 / np.sqrt(np.mean(np.square(x), -1, dtype=x.dtype) + np.asarray(eps, x.dtype))


