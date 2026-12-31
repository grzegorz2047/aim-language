"""Limity rozmiaru programu net. Domyślne chronią przed nieznanym plikiem, większe podaje użytkownik."""

from argparse import ArgumentTypeError
from dataclasses import dataclass
import re


MIB = 1 << 20
# Protobuf nie zapisze modelu ONNX o rozmiarze 2 GiB.
MAX_WEIGHTS = 2047 * MIB
MAX_STEPS = 65536


@dataclass(frozen=True)
class Limits:
    """Limit bajtów dotyczy wag i grafu razem, a limit działań programu po rozwinięciu fn.

    MAX_WEIGHTS i MAX_STEPS sprawdzają opcje poleceń, a nie ta klasa.
    """
    bytes: int = 64 * MIB
    steps: int = 2048

    @property
    def elements(self):
        """Najwięcej liczb w jednym tensorze, czyli tyle, ile f32 mieści się w limicie bajtów."""
        return self.bytes // 4

    def weights_error(self, what, need=None):
        """Podaj rozmiar i limit. Opcję wskaż tylko wtedy, gdy większy limit może wystarczyć."""
        if need is not None and need > MAX_WEIGHTS or self.bytes >= MAX_WEIGHTS:
            # Wymiary z pliku potrafią dać liczbę zbyt długą, żeby ją wypisywać.
            return ValueError(f"{what}. Program net może mieć najwyżej {MAX_WEIGHTS // MIB} MiB wag i grafu.")
        size = "" if need is None else f" Potrzeba co najmniej {_mib(need)} MiB."
        return ValueError(f"{what}.{size} Limit to {_mib(self.bytes)} MiB. Jeśli ufasz temu plikowi, "
                          f"podaj większy w --max-weights, np. --max-weights {self._example(need)}MiB.")

    def steps_error(self, what, need):
        if need > MAX_STEPS:
            # Kilka funkcji fn potrafi dać liczbę zbyt długą, żeby ją wypisywać.
            return ValueError(f"{what}. Limit to {self.steps}, a program net może mieć najwyżej {MAX_STEPS} działań.")
        return ValueError(f"{what}. Potrzeba {need}. Limit to {self.steps} działań. Jeśli ufasz temu plikowi, "
                          f"podaj większy w --max-steps, np. --max-steps {_power(max(need, self.steps + 1))}.")

    def _example(self, need):
        """Potęga dwójki większa od obecnego limitu i nie mniejsza niż znana potrzeba."""
        return min(_power(max(_mib(need or 0), self.bytes // MIB + 1)), MAX_WEIGHTS // MIB)


DEFAULT = Limits()


def _mib(size):
    return -(-size // MIB)


def _power(least):
    return 1 << (least - 1).bit_length()


def weights_value(text):
    match = re.fullmatch("([0-9]{1,6})(MiB|GiB)", text)
    size = int(match[1]) * (MIB if match[2] == "MiB" else 1024 * MIB) if match else 0
    if not DEFAULT.bytes <= size <= MAX_WEIGHTS:
        raise ArgumentTypeError(f"podaj od {DEFAULT.bytes // MIB}MiB do {MAX_WEIGHTS // MIB}MiB, np. 512MiB lub 1GiB")
    return size


def steps_value(text):
    steps = int(text) if re.fullmatch("[0-9]{1,6}", text) else 0
    if not DEFAULT.steps <= steps <= MAX_STEPS:
        raise ArgumentTypeError(f"podaj liczbę od {DEFAULT.steps} do {MAX_STEPS}")
    return steps


def add_options(parser):
    parser.add_argument("--max-weights", type=weights_value, metavar="ROZMIAR",
                        help="Większy limit wag i grafu programu net, np. 512MiB (domyślnie 64MiB)")
    parser.add_argument("--max-steps", type=steps_value, metavar="N",
                        help="Większy limit działań programu net po rozwinięciu fn (domyślnie 2048)")


def given(args):
    return any(getattr(args, key, None) is not None for key in ("max_weights", "max_steps"))


def from_args(args):
    return Limits(getattr(args, "max_weights", None) or DEFAULT.bytes,
                  getattr(args, "max_steps", None) or DEFAULT.steps)
