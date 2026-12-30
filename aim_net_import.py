"""Moduły sieci AIM: pliki .aim z samymi definicjami fn, wczytywane przez import."""

from pathlib import Path, PurePosixPath, PureWindowsPath

from aim_net_convert import read_limited


MAX_MODULES = 64
MAX_SOURCE = 1024 * 1024


class Modules:
    """Czytaj moduły z katalogu programu i jego podkatalogów, każdy plik raz."""

    def __init__(self, program):
        self.root = Path(program).resolve(strict=True).parent
        self.files = {}  # Ścieżka względem programu i dokładne bajty, które trafiły do sieci.
        self._parsed = {}
        self._remaining = MAX_SOURCE

    def __call__(self, spec, parse):
        if (not spec.endswith(".aim") or not spec.isprintable() or "\\" in spec or ":" in spec
                or PureWindowsPath(spec).anchor or ".." in spec.split("/")):
            raise ValueError("Import wymaga pliku .aim w katalogu programu. Użyj separatora /.")
        path = (self.root / spec).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Moduł {spec!r} prowadzi poza katalog programu.")
        name = path.relative_to(self.root).as_posix()
        if path.exists() and name != PurePosixPath(spec).as_posix():
            # Windows znajdzie też plik o innej wielkości liter, a Linux już nie.
            raise ValueError(f"Moduł {spec!r} to na dysku {name!r}. Podaj w import dokładnie tę ścieżkę.")
        if name in self._parsed:
            return self._parsed[name]
        if len(self._parsed) >= MAX_MODULES:
            raise ValueError(f"Sieć może importować do {MAX_MODULES} modułów.")
        if not path.is_file():
            raise ValueError(f"Nie znaleziono modułu {spec!r}.")
        if path.stat().st_size > self._remaining:
            raise ValueError("Moduły sieci przekraczają łącznie 1 MiB.")
        raw = read_limited(path, self._remaining)
        try:
            self._parsed[name] = parse(raw.decode("utf-8-sig"))
        except ValueError as exc:
            # Numer wiersza dotyczy modułu, a nie programu, który go importuje.
            raise ValueError(f"Moduł {name!r}, {exc}") from exc
        self._remaining -= len(raw)
        self.files[name] = raw
        return self._parsed[name]
