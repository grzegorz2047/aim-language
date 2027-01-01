"""Polecenia AIM 24 do pracy z pojedynczym GGUF."""
import argparse
import json
from pathlib import Path
import sys


class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        prefix, _, detail = message.partition(": ")
        if prefix == "the following arguments are required":
            raise ValueError(f"Brakuje wymaganych argumentów: {detail}.")
        if prefix == "unrecognized arguments":
            raise ValueError(f"Nieznana opcja lub argument: {detail}.")
        if prefix.startswith("argument "):
            option = prefix.removeprefix("argument ")
            if detail == "expected one argument":
                raise ValueError(f"Brak wartości opcji {option}.")
            if option in ("--max-mib", "--channel", "--max-tokens"):
                raise ValueError(f"Opcja {option} wymaga liczby całkowitej.")
            if option == "--pattern":
                raise ValueError("Nieznany wzorzec w opcji --pattern. Listę wzorców wyświetli aim gguf extract --help.")
        raise ValueError(message)


def _parser():
    from .filters import PATTERNS

    parser = _Parser(prog="aim gguf", description="Analiza i bezstratna kompresja GGUF v3 LE.")
    sub = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (
            ("fetch", "Pobierz dynamicznie plik modelu GGUF z adresu URL lub HuggingFace"),
            ("bind", "Powiąż dekoder GGUF qwen2 z grafem aim.gguf bez kopiowania wag"),
            ("run", "Zweryfikuj i uruchom powiązany program aim.gguf (.aim lub .onnx)"),
            ("bind-iq", "Powiąż Qwen2.5 32B IQ1_M z grafem AIM bez kopiowania wag"),
            ("discover", "Dopasuj reguły wag FP32 i wzorce czteroelementowych filtrów"),
            ("extract", "Zapisz i sprawdź samodzielny program AIM dla jednego kanału"),
            ("pack", "Utwórz archiwum .aimgg i sprawdź je bajt po bajcie"),
            ("verify", "Sprawdź archiwum, opcjonalnie porównaj z oryginalnym GGUF"),
            ("unpack", "Odtwórz plik .gguf i sprawdź sumy kontrolne")):
        cmd = sub.add_parser(action, help=help_text, description=help_text)
        if action == "fetch":
            cmd.add_argument("source", type=str, metavar="URL_LUB_REPO")
            cmd.add_argument("-o", "--output", type=Path, required=True, metavar="NOWY_PLIK")
            cmd.add_argument("--sha256", type=str, default=None, metavar="SKROT",
                             help="Opcjonalny oczekiwany skrót SHA-256 pliku GGUF")
            cmd.add_argument("--json", action="store_true", help="Wynik w formacie JSON")
            continue
        if action == "run":
            cmd.add_argument("source", type=Path, metavar="PROGRAM_AIM")
            cmd.add_argument("--tokens", type=str, default=None, metavar="ID,...",
                             help="Identyfikatory tokenów wejściowych oddzielone przecinkami")
            cmd.add_argument("--prompt", type=str, default=None, metavar="TEKST",
                             help="Tekst wejściowy UTF-8 kodowany słownikiem GGUF")
            cmd.add_argument("--max-tokens", type=int, default=16, metavar="N",
                             help="Maksymalna liczba nowych tokenów do wygenerowania (domyślnie 16)")
            cmd.add_argument("--json", action="store_true", help="Wynik w formacie JSON")
            continue
        cmd.add_argument("source", type=Path, metavar="ARCHIWUM" if action in ("unpack", "verify") else "MODEL")
        cmd.add_argument("--json", action="store_true", help="Wynik w formacie JSON")
        if action in ("bind", "bind-iq"):
            cmd.add_argument("--verify", action="store_true", help="Sprawdź istniejący graf, plan i wagi")
        if action == "bind":
            cmd.add_argument("-o", "--output", type=Path, default=None, metavar="PROGRAM_AIM")
        if action in ("pack", "unpack", "extract"):
            cmd.add_argument("-o", "--output", type=Path, required=True, metavar="NOWY_PLIK")
        if action in ("verify", "unpack"):
            cmd.add_argument("--against", type=Path, metavar="MODEL", help="Porównaj każdy bajt z tym plikiem")
        if action in ("pack", "unpack", "verify"):
            cmd.add_argument("--max-mib", type=int, default=32768, help="Limit odtworzonego GGUF w MiB (domyślnie 32768)")
        if action == "extract":
            cmd.add_argument("--tensor", required=True, help="Nazwa tensora F32 [4, N] w GGUF")
            cmd.add_argument("--channel", type=int, required=True, help="Numer kanału od zera")
            cmd.add_argument("--pattern", choices=["best", *PATTERNS], default="best",
                             help="Wzorzec lub best dla najmniejszego błędu współczynników")
    return parser


def _run(args):
    from .archive import pack, unpack, verify
    from .filters import discover, extract

    for path in vars(args).values():
        if isinstance(path, Path) and path.is_dir():
            raise ValueError(f"„{path}” jest katalogiem. Podaj ścieżkę do pliku.")
    if args.action == "fetch":
        from .bind import fetch_gguf
        return fetch_gguf(args.source, args.output, expected_sha256=args.sha256)
    if args.action == "bind":
        from .bind import bind_gguf
        return bind_gguf(args.source, output=args.output, verify=args.verify)
    if args.action == "run":
        from .bind import run_gguf_cli
        return run_gguf_cli(args.source, tokens_spec=args.tokens, prompt=args.prompt, max_tokens=args.max_tokens)
    if args.action == "bind-iq":
        from .iq import convert
        return convert(args.source, verify=args.verify)
    if args.action == "discover":
        return discover(args.source)
    if args.action == "extract":
        return extract(args.source, args.tensor, args.channel, args.pattern, args.output)
    if not 0 < args.max_mib < 1 << 43:
        raise ValueError("Podaj dodatni limit --max-mib mieszczący się w 63 bitach po przeliczeniu na bajty.")
    limit = args.max_mib << 20
    if args.action == "verify":
        return verify(args.source, args.against, limit=limit)
    suffix = ".aimgg" if args.action == "pack" else ".gguf"
    if args.output.suffix.lower() != suffix:
        raise ValueError(f"Wymagany plik wyjściowy {suffix}.")
    if args.action == "pack":
        info = pack(args.source, args.output, limit=limit)
    else:
        info = unpack(args.source, args.output, reference=args.against, limit=limit)
    return dict(info, output=str(args.output))


def _text(data):
    action = data["action"]
    if action == "fetch":
        return f'Pobrano {data["output"]} ({data["gguf_bytes"]} B, SHA-256: {data["gguf_sha256"]}).'
    if action == "run":
        return data["text"] if data["text"] else " ".join(map(str, data["generated_tokens"]))
    if action in ("bind", "bind-iq"):
        verb = "Sprawdzono" if data["verified_existing"] else "Zapisano"
        return (f'{verb} graf AIM i plan dla {data["tensors"]} tensorów. '
                f'Pliki dodatkowe zajmują {data["sidecar_bytes"]} B. '
                f'Kopia wag zajmuje {data["copied_weight_bytes"]} B. Zachowaj oryginalny plik GGUF.')
    if action == "discover":
        lines = [f'Tensory GGUF: {data["tensors"]}. Wartości FP32: {data["fp32_values"]}.']
        for rule, n in data["best_rule_values"].items():
            lines.append(f"  {rule}  {n} wartości")
        if data["fp32_tensors"]:
            lines.append(f'Wyjątki w najlepiej dopasowanych regułach: {data["best_rule_exceptions"]}.')
        stats = data["filters"]
        lines.append(f'Filtry ssm_conv1d w granicy 10% błędu wag: {stats["within_10pct"]}/{stats["tested"]}.')
        for name, row in stats["patterns"].items():
            if row["within_10pct"]:
                best = row["best"]
                lines.append(f'  {name}  {row["within_10pct"]}, najlepszy {best["tensor"]}, '
                             f'kanał {best["channel"]} (błąd {best["relative_l2"]:.3%})')
        return "\n".join(lines)
    if action == "extract":
        mode = data["pattern"] + " z poprawką" if data["used_pattern"] else "oryginalny wektor"
        return (f'{data["output"]} — {mode}. Wagi zgodne bitowo, '
                f'próby na CPU: {data["probes_passed"]}/6.')
    if data["identical"] is False:
        return f'Różnica względem wzorca na pozycji bajtowej {data["first_mismatch_byte"]} (od zera).'
    checked = "Zgodność ze wzorcem bajt po bajcie." if data["identical"] else "Integralność potwierdzona."
    return (f'{checked} GGUF: {data["original_bytes"]} B, archiwum: {data["archive_bytes"]} B.\n'
            f'SHA-256 GGUF: {data["sha256"]}')


def _safe(value):
    return "".join(c if c.isprintable() or c == "\n" else ascii(c)[1:-1] for c in value)


def main(argv):
    try:
        args = _parser().parse_args(argv)
        data = _run(args)
        data.update(action=args.action, ok=data.get("identical") is not False)
        code = 0 if data["ok"] else 1
    except (OSError, ValueError, OverflowError, ImportError, MemoryError) as exc:
        data = {"ok": False, "error": str(exc) or "Brak pamięci."}
        if isinstance(exc, FileNotFoundError):
            data["error"] = f"Nie znaleziono pliku „{exc.filename}”." if exc.filename else "Nie znaleziono pliku."
        elif isinstance(exc, ModuleNotFoundError) and exc.name in ("backports", "backports.zstd"):
            data["error"] = "Dla Pythona poniżej 3.14 zainstaluj backports.zstd lub zależności AIM 24."
        if getattr(exc, "__notes__", None):
            data["error"] = "\n".join([data["error"], *exc.__notes__])
        code = 2
    if "--json" in argv:
        print(json.dumps(data, ensure_ascii=True, indent=2, allow_nan=False))
    elif code == 2:
        print("aim gguf: " + _safe(data["error"].replace("\n", " ")), file=sys.stderr)
    else:
        print(_safe(_text(data)))
    return code
