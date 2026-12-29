"""Wspólna ścieżka dostępu do projekcji ekspertów MoE w GGUF."""

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import sha256
import re
from threading import Lock
from time import perf_counter_ns

from aim_experts25 import cache_expert, expert_path, read_expert


_NAME = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
_WIDTH = {12: 144, 13: 176, 14: 210}
_ROLES = ("gate", "up", "down")


def _layer_limits(tensors, budget):
    """Rozdaj pełne trójki, potem pojedyncze projekcje, bez znajomości przyszłych wywołań."""
    sizes = {}
    for name, tensor in tensors.items():
        match = _NAME.fullmatch(name)
        if match and tensor.typ in _WIDTH:
            sizes.setdefault(match[1], {})[match[2]] = 4096 * _WIDTH[tensor.typ]
    widths = {b: sum(s.values()) for b, s in sizes.items() if len(s) == 3}
    if not widths:
        return {}
    whole, left = divmod(budget, sum(widths.values()))
    limits = {b: n * whole for b, n in widths.items()}
    # Jedna wspólna reszta zamiast niewykorzystanej końcówki w każdym bloku.
    blocks = sorted(widths, key=lambda b: (len(b), b))
    for role in _ROLES:
        for b in blocks:
            size = sizes[b][role]
            if size <= left:
                limits[b] += size
                left -= size
    return limits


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
    """Pobieraj zestaw projekcji bloku i opcjonalnie zachowuj zweryfikowane bajty.

    read_range zwraca oryginalne bajty wskazanego zakresu, np. z pliku GGUF.
    W trybie offline podaj wykaz SHA-256 z wcześniejszego przebiegu zamiast
    read_range. Tryb direct omija zapis i dekodowanie. Jeśli otrzymał wykaz,
    każdy wybrany ekspert musi w nim być. Bez wykazu ustala SHA przy pierwszym
    odczycie i porównuje kolejne odczyty z tym skrótem.

    memory_bytes ogranicza bajty GGUF utrzymywane między wywołaniami.
    lru zastępuje globalnie najdawniej używane projekcje. layers rezerwuje
    dla każdej warstwy część budżetu i preferuje początek listy routera.
    Zestaw roboczy gate/up/down i wyniki odbiorcy żyją osobno. calls zawiera
    początek śladu do call_limit wywołań. Licznik w stats() obejmuje cały przebieg.
    """

    def __init__(self, tensors, cache_dir=None, *, read_range=None, digests=None,
                 mode="aim24", workers=4, memory_bytes=0, memory_policy="lru",
                 call_limit=256):
        if type(call_limit) is not int or call_limit < 0:
            raise ValueError("Limit śladu musi być nieujemną liczbą całkowitą.")
        if type(memory_bytes) is not int or memory_bytes < 0:
            raise ValueError("Budżet pamięci projekcji musi być nieujemną liczbą bajtów.")
        if memory_policy not in ("lru", "layers"):
            raise ValueError("Polityka pamięci musi mieć wartość lru albo layers.")
        if mode not in ("direct", "zstd", "aim24", "raw"):
            raise ValueError("Nieznany tryb odczytu projekcji.")
        if mode == "direct" and not callable(read_range):
            raise ValueError("Tryb direct wymaga czytnika read_range.")
        if mode != "direct" and cache_dir is None:
            raise ValueError("Wymagany katalog projekcji.")
        self.tensors = dict(tensors)
        self._limits = (_layer_limits(self.tensors, memory_bytes)
                        if memory_policy == "layers" else None)
        self._selected = {}
        self.directory = cache_dir
        self.read_range = read_range
        self.mode = mode
        self._pinned = digests is not None
        self.digests = dict(digests or {})
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.calls = []
        self._call_limit = call_limit
        self.pending = {}
        self.block = None
        self._memory = OrderedDict()
        self._control = Lock()
        self._account = Lock()
        self._stats = dict(calls=0, memory_policy=memory_policy, memory_bytes=memory_bytes,
                           current_bytes=0, peak_bytes=0,
                           peak_batch_bytes=0, hits=0, misses=0, evictions=0,
                           admissions=0, bypasses=0,
                           read_bytes=0, source_bytes=0, cache_bytes=0,
                           read_ns=0, decode_ns=0, hash_ns=0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        with self._control:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pending.clear()
            self._memory.clear()
            self._selected.clear()
            with self._account:
                self._stats["current_bytes"] = 0

    def stats(self):
        """Liczniki od początku pracy, czasy sumowane po wątkach.

        Trafienia i chybienia liczymy dla unikalnych projekcji przy planowaniu.
        read_bytes to bajty pobrane przez read_range i odczytane z plików
        projekcji, bez wewnętrznych operacji tworzenia i kontroli zapisu.
        decode_ns obejmuje weryfikację pliku projekcji, hash_ns to SHA w direct.
        peak_batch_bytes opisuje logiczny rozmiar największego zestawu bloku.
        Może współdzielić pamięć z LRU, więc nie należy sumować obu szczytów.
        """
        with self._account:
            return self._stats.copy()

    def _observe(self, size, read_ns, decode_ns=0, *, source=False):
        with self._account:
            self._stats["source_bytes" if source else "cache_bytes"] += size
            self._stats["read_bytes"] += size
            self._stats["read_ns"] += read_ns
            self._stats["decode_ns"] += decode_ns

    def _read(self, tensor, index, digest):
        offset, stride = projection(tensor, index)
        if self.mode != "direct" and digest is not None:
            path = expert_path(self.directory, tensor.typ, digest, mode=self.mode)
            data = read_expert(path, tensor.typ, digest, observe=self._observe)
        else:
            if self.read_range is None:
                raise ValueError(f"Brak projekcji {tensor.name} eksperta {index}.")
            start = perf_counter_ns()
            raw = self.read_range(offset, stride)
            if not isinstance(raw, bytes):
                raise ValueError("Czytnik projekcji musi zwracać bytes.")
            self._observe(len(raw), perf_counter_ns() - start, source=True)
            if len(raw) != stride:
                raise ValueError("Niepełna projekcja eksperta.")
            if self.mode == "direct":
                start = perf_counter_ns()
                actual = sha256(raw).hexdigest()
                elapsed = perf_counter_ns() - start
                with self._account:
                    self._stats["hash_ns"] += elapsed
                if digest is not None and actual != digest:
                    raise ValueError(f"Niezgodny SHA-256 {tensor.name} eksperta {index}.")
                return raw, actual
            entry = cache_expert(self.directory, raw, tensor.typ, mode=self.mode)
            # cache_expert już zdekodował i porównał zapis bajt po bajcie,
            # także przy trafieniu na dysku. Ten odczyt ma oryginał w pamięci.
            return raw, entry.sha256
        return data, digest

    def _retain(self, key, item):
        # Kolejność LRU zależy od użycia, nie od kolejności zakończenia wątków.
        size = len(item[0])
        stats = self._stats
        with self._account:
            if size > stats["memory_bytes"] or (
                    self._limits is not None and key not in self._selected[self.block]):
                stats["bypasses"] += 1
                return
            previous = self._memory.pop(key, None)
            if previous is not None:
                stats["current_bytes"] -= len(previous[0])
            else:
                stats["admissions"] += 1
            while stats["current_bytes"] + size > stats["memory_bytes"]:
                _, removed = self._memory.popitem(last=False)
                stats["current_bytes"] -= len(removed[0])
                stats["evictions"] += 1
            self._memory[key] = item
            stats["current_bytes"] += size
            stats["peak_bytes"] = max(stats["peak_bytes"], stats["current_bytes"])

    def _select_layer(self, names, unique):
        # Kierujemy się wyłącznie kolejnością bieżącego wywołania routera.
        # Obsłuż bramkę, up i down pierwszego eksperta przed drugim ekspertem.
        left = self._limits[self.block]
        keep = set()
        for i in unique:
            for name in names:
                size = 4096 * _WIDTH[self.tensors[name].typ]
                if size <= left:
                    keep.add((name, i))
                    left -= size
        # Trafienia bieżącego kroku są już bezpieczne w pending.
        with self._account:
            for key in self._selected.get(self.block, set()) - keep:
                old = self._memory.pop(key, None)
                if old is not None:
                    self._stats["current_bytes"] -= len(old[0])
                    self._stats["evictions"] += 1
        self._selected[self.block] = keep

    def _schedule(self, names, unique):
        requests = {}
        batch_bytes = 0
        for name in names:
            for i in unique:
                batch_bytes += projection(self.tensors[name], i)[1]
                digest = self.digests.get((name, i))
                if self.mode == "direct" and self._pinned and (
                        not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
                    raise ValueError(f"Brak poprawnego SHA-256 {name} eksperta {i}.")
                requests[name, i] = digest
        hits = 0
        for key, digest in requests.items():
            saved = self._memory.get(key)
            if saved is not None and saved[1] == digest:
                ready = Future()
                ready.set_result(saved)
                self.pending[key] = ready
                hits += 1
            else:
                name, index = key
                self.pending[key] = self.pool.submit(self._read, self.tensors[name], index, digest)
        if self._limits is not None:
            self._select_layer(names, unique)
        with self._account:
            self._stats["peak_batch_bytes"] = max(self._stats["peak_batch_bytes"], batch_bytes)
            self._stats["hits"] += hits
            self._stats["misses"] += len(requests) - hits

    def _discard_batch(self):
        for task in self.pending.values():
            task.cancel()
        for task in self.pending.values():
            if not task.cancelled():
                task.exception()  # Dokończ rozpoczęte odczyty przed ponowną próbą.
        self.pending.clear()

    def load(self, name, indices, stride):
        """Pobierz unikalne macierze. Kolejność obliczeń ustala silnik GGML."""
        with self._control:
            return self._load(name, indices, stride)

    def _load(self, name, indices, stride):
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
            names = [f"blk.{block}.ffn_{role}_exps.weight" for role in _ROLES]
            if any(k not in self.tensors or self.tensors[k].name != k for k in names):
                raise ValueError("Niekompletny zestaw trzech projekcji.")
            try:
                self._schedule(names, unique)
            except BaseException:
                self._discard_batch()
                raise
        if set(unique) != {i for k, i in self.pending if k == name}:
            raise ValueError("Niezgodny zestaw indeksów dla projekcji eksperta.")
        try:
            ready = {i: self.pending[name, i].result() for i in unique}
        except BaseException:
            self._discard_batch()
            raise
        result = {}
        for i, item in ready.items():
            del self.pending[name, i]
            data, digest = item
            self.digests[name, i] = digest
            self._retain((name, i), item)
            result[i] = data
        if len(self.calls) < self._call_limit:
            self.calls.append((name, indices))
        with self._account:
            self._stats["calls"] += 1
        return result
