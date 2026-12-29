"""Common D3D11 probe options. No GPU setup at import time."""

from pathlib import Path


def add_options(parser):
    parser.add_argument("--prefetch", action="store_true",
                        help="Predict and gather the next token in the D3D11 projection dispatch sequence")
    parser.add_argument("--mapped", type=Path, help="Prebuilt SmolLM2 session data")
    parser.add_argument("--mapped-sha256", help="Expected digest of the complete mapped file")


def validate(parser, args, *, d3d11):
    if (bool(args.mapped) != bool(args.mapped_sha256)
            or args.mapped and args.archive or (args.prefetch or args.mapped) and not d3d11):
        parser.error("Use --mapped and --mapped-sha256 together instead of --archive. "
                     "Mapping and prefetch require the D3D11 head.")


def body(args):
    if args.mapped:
        from tools.qwen4.smol_mapped import load
        return load(args.mapped, args.mapped_sha256)
    from tools.qwen4.smol_body import build
    return build(getattr(args, "model", None), archive=args.archive)


def head(args, table, device, dll, report):
    from tools.qwen4.smol_d3d11 import Head, PrefetchHead
    if args.prefetch:
        obj = PrefetchHead(table, device, dll, args.sha256)
        report["prefetch"] = obj.stats
        return obj
    return Head(table, device, dll, args.sha256)
