"""Run local greedy SmolLM2 on DirectML, optionally using the verified external layout."""
import argparse
from contextlib import nullcontext
import gc
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import bench_smol_pilot as pilot, smol_mapped
from tools.qwen4.atomic import write_report
from tools.qwen4.bench_smol_pilot import ref, external


ORT = "1.24.4"
DRIVER = "32.0.101.8860"
DEVICE = "Intel(R) Arc(TM) 130V GPU (8GB)"
CHECK_STEPS = 3
# Native FP32 capture, first three steps of the 32-token entry in profile A.
# The prefill digest covers all 32 positions. Each decode digest covers one.
PROFILE_SHA256 = "bfa68e3ae9ff673bcdabe55a6e32a83c57c9a51ef0b4fdfcbe8c5c9d70b6a1c5"
REFERENCE = dict(
    prompt_ids=[19556, 378, 4445, 2049, 7042, 281, 260, 5738, 30, 1814, 27616, 357, 5388, 253,
                1165, 5729, 411, 253, 4626, 30, 330, 16629, 34836, 253, 4141, 284, 9073, 288,
                260, 1867, 2853, 30],
    tokens=[378, 4445, 8976],
    logits_sha256=["8a4b5c8c0c55534dd55727d33cde10260082f0c2b42fc81d7e5bac55f0d6cb78",
                   "9ca1fcc6722d7b8f85ac58accaeec70f2e05397bb2c4867aae7393dcb79c801d",
                   "cf86f87355f4aec1a2993257ed86e3dda2226d522954727d318cc3ea39e7f9ae"])


def _device():
    device = pilot._controller()
    if (device["Name"] != DEVICE or device["DriverVersion"] != DRIVER
            or ref.smol.ort.__version__ != ORT):
        raise ValueError(f"Wariant oszczędny sprawdzono na {DEVICE}, sterownik {DRIVER}, ORT {ORT}.")
    return device["Name"]


def _open(path):
    session = ref.smol._session(str(path), 0, capture=True)
    return ref.StableIO(session, ref.CAPACITY)


def _predict(io, tokenizer, text, length, steps):
    run = ref.generate(io.session, tokenizer, text, length, steps, io=io)
    return {key: run[key] for key in ("prompt_ids", "tokens", "logits_sha256")}


def _complete(io, tokenizer, prompts, steps):
    results = []
    for text, length in prompts:
        data = _predict(io, tokenizer, text, length, steps)
        tokens = data["tokens"]
        visible = tokens[:tokens.index(2)] if 2 in tokens else tokens
        data["text"] = tokenizer.decode(visible, skip_special_tokens=True)
        results.append(data)
    return results


def _checked(path, tokenizer, probe, prompts, steps):
    io = _open(path)
    if _predict(io, tokenizer, probe, 32, CHECK_STEPS) != REFERENCE:
        raise ValueError("Niezgodne tokeny lub logity FP32 w próbie kontrolnej.")
    return _complete(io, tokenizer, prompts, steps)


def generate(args):
    saving = args.memory_saving is not None
    if args.check_original and (not saving or args.model is None):
        raise ValueError("--check-original wymaga --memory-saving i --model.")
    if not saving and args.model is None:
        raise ValueError("Podaj oryginalny plik ONNX przez --model.")
    from tokenizers import Tokenizer
    raw, probe, probe_ids = pilot._prompt(args.tokenizer, 32)
    if saving and probe_ids != REFERENCE["prompt_ids"]:
        raise ValueError("Wejście kontroli nie zgadza się z profilem ONNX.")
    tokenizer = Tokenizer.from_str(raw.decode("utf8"))
    prompts = [(text, len(tokenizer.encode(text, add_special_tokens=False).ids)) for text in args.prompt]
    if (not 2 <= args.steps <= 64 or not prompts or any(
            length < 1 or length+args.steps-1 > ref.CAPACITY for _, length in prompts)):
        raise ValueError("Potrzebne jest niepuste wejście, 2–64 kroki i do 256 pozycji łącznie.")
    device = _device() if saving else None
    report = dict(mode="memory-saving" if saving else "original", device=device,
                  ort=ref.smol.ort.__version__, provider=ref.smol.gpu.PROVIDER, device_index=0,
                  model_sha256=pilot.NATIVE, tokenizer_sha256=ref.smol.TOKENIZER,
                  steps=args.steps, optimization_accepted=False, preflight=None,
                  original_file_checked=args.model is not None, verified_against_original=False,
                  scope="Greedy completion, fixed steps, text up to EOS. A short preflight is prompt-specific.")
    lock = (open(args.model, "rb", opener=smol_mapped._read_only_handle)
            if args.model is not None and os.name == "nt" else nullcontext())
    with lock:
        if args.model is not None:
            ref.pin(args.model)
        if saving:
            with external.verified(args.memory_saving, pilot.CANDIDATE) as (path, info):
                report["completions"] = _checked(path, tokenizer, probe, prompts, args.steps)
                report.update(layout_sha256=info["sha256"],
                              preflight=dict(same_bits=True, profile_sha256=PROFILE_SHA256, **REFERENCE))
            if args.check_original:
                gc.collect()
                original = _checked(args.model, tokenizer, probe, prompts, args.steps)
                if original != report["completions"]:
                    raise ValueError("Odpowiedź lub logity różnią się od oryginału. Pominięto wyniki.")
                report["verified_against_original"] = True
        else:
            report["completions"] = _complete(_open(args.model), tokenizer, prompts, args.steps)
        if args.model is not None and (not saving or args.check_original):
            ref.pin(args.model)
    return report


def main(argv=None):
    if argv is None:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path,
                     help="Native ONNX. Omit with --memory-saving to avoid reading the original file")
    cli.add_argument("--tokenizer", type=Path, required=True)
    cli.add_argument("--prompt", required=True, action="append", help="Repeat to reuse one session")
    cli.add_argument("--steps", type=int, default=32)
    cli.add_argument("--memory-saving", type=Path, metavar="DIRECTORY",
                     help="Use one FP32 layout session after checking a pinned native reference")
    cli.add_argument("--check-original", action="store_true",
                     help="Compare all requested tokens and full logits with a separate native session")
    cli.add_argument("--report", type=Path, help="New local JSON file including prompt IDs and completions")
    args = cli.parse_args(argv)
    try:
        if args.report and (args.report.exists() or args.report.is_symlink() or not args.report.parent.is_dir()):
            raise ValueError("Wybierz nową nazwę raportu w istniejącym katalogu.")
        if args.memory_saving is not None and args.model is not None and not args.check_original:
            print("Podano --model. Program odczyta cały oryginał tylko do sprawdzenia sumy pliku. "
                  "Pomiń --model, aby uniknąć odczytu.", file=sys.stderr)
        report = generate(args)
        if args.report:
            write_report(args.report, report)
        print(f"SmolLM2 · {report['mode']} · {report['provider']}", file=sys.stderr)
        for completion in report["completions"]:
            print(completion["text"])
    except Exception as exc:
        print(f"Nie udało się wygenerować tekstu. {exc}", file=sys.stderr)
        if args.memory_saving is not None:
            print("Aby użyć oryginału, podaj --model bez --memory-saving i --check-original.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
