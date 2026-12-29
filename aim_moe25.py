"""Wspólna ścieżka dostępu do projekcji ekspertów MoE w GGUF."""

from concurrent.futures import ThreadPoolExecutor
import re

from aim_experts25 import cache_expert, expert_path, read_expert


_NAME = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
_WIDTH = {12: 144, 13: 176, 14: 210}


def projection(tensor, index):
    """Wyznacz pozycję jednej macierzy z ostatniej osi tensora GGUF."""
    match = _NAME.fullmatch(tensor.name)
    if not match or tensor.typ not in _WIDTH or len(tensor.shape) != 3:
        raise ValueError("Nieobsługiwany tensor ekspertów.")
    cols, rows, experts = tensor.shape
    if (cols <= 0 or rows <= 0 or cols % 256 or cols * rows != 4096 * 256
            or tensor.offset < 0 or type(index) is not int or not 0 <= index < experts):
        raise ValueError("Niepoprawne wymiary lub numer eksperta.")
    stride = 4096 * _WIDTH[tensor.typ]
    if tensor.size != stride * experts:
        raise ValueError("Rozmiar danych ekspertów nie zgadza się z typem GGUF.")
    return tensor.offset + stride * index, stride


class ExpertStream:
    """Przechowuj w pamięci tylko projekcje wybrane dla bieżącego bloku.

    read_range zwraca oryginalne bajty wskazanego zakresu, np. z pliku GGUF.
    W trybie offline podaj wykaz SHA-256 z wcześniejszego przebiegu zamiast
    read_range. Nigdy nie zastępuj nieznanego eksperta wagami innego.
    """

    def __init__(self, tensors, cache_dir, *, read_range=None, digests=None,
                 mode="aim24", workers=4):
        self.tensors = tensors
        self.directory = cache_dir
        self.read_range = read_range
        self.mode = mode
        self.digests = dict(digests or {})
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.calls = []
        self.pending = {}
        self.block = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()

    def _read(self, tensor, index):
        offset, stride = projection(tensor, index)
        digest = self.digests.get((tensor.name, index))
        if digest is not None:
            path = expert_path(self.directory, tensor.typ, digest, mode=self.mode)
            data = read_expert(path, tensor.typ, digest)
        else:
            if self.read_range is None:
                raise ValueError(f"Brak projekcji {tensor.name} eksperta {index}.")
            raw = self.read_range(offset, stride)
            if len(raw) != stride:
                raise ValueError("Niepełna projekcja eksperta.")
            entry = cache_expert(self.directory, raw, tensor.typ, mode=self.mode)
            digest = entry.sha256
            data = entry.read()
            if data != raw:
                raise ValueError("Odtworzona projekcja różni się od oryginału.")
        return data, digest

    def load(self, name, indices, stride):
        """Pobierz unikalne macierze. Kolejność obliczeń ustala silnik GGML."""
        match = _NAME.fullmatch(name)
        if not match or name not in self.tensors:
            raise ValueError("Nieznany tensor MoE.")
        indices = tuple(indices)
        tensor = self.tensors[name]
        if (tensor.name != name or not indices or type(stride) is not int
                or any(projection(tensor, i)[1] != stride for i in indices)):
            raise ValueError("Niepoprawny krok danych lub brak aktywnych ekspertów.")
        unique = tuple(dict.fromkeys(indices))
        block = match[1]
        if self.block != block:
            if self.pending:
                raise ValueError("Nie wszystkie zaplanowane projekcje zostały użyte.")
            self.block = block
        # Standardowy FFN ma trzy projekcje korzystające z tych samych ID.
        # Pobierz je równolegle przy pierwszym wywołaniu.
        if not self.pending:
            names = [f"blk.{block}.ffn_{role}_exps.weight" for role in ("gate", "up", "down")]
            if any(k not in self.tensors or self.tensors[k].name != k for k in names):
                raise ValueError("Niekompletny zestaw trzech projekcji.")
            for key in names:
                t = self.tensors[key]
                for i in unique:
                    projection(t, i)
            self.pending = {(k, i): self.pool.submit(self._read, self.tensors[k], i)
                            for k in names for i in unique}
        if set(unique) != {i for k, i in self.pending if k == name}:
            raise ValueError("Niezgodny zestaw indeksów dla projekcji eksperta.")
        result = {}
        for i in unique:
            data, digest = self.pending.pop((name, i)).result()
            self.digests[name, i] = digest
            result[i] = data
        self.calls.append((name, indices))
        return result
