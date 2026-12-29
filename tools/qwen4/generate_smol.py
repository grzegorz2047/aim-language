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


def _reference(path, tokenizer, probe):
    # No native session or KV cache survives this call.
    return _predict(_open(path), tokenizer, probe, 32, CHECK_STEPS)


def _complete(io, tokenizer, prompts, steps):
    results = []
    for text, length in prompts:
        data = _predict(io, tokenizer, text, length, steps)
        tokens = data["tokens"]
        visible = tokens[:tokens.index(2)] if 2 in tokens else tokens
        data["text"] = tokenizer.decode(visible, skip_special_tokens=True)
        results.append(data)
    return results


def generate(args):
    from tokenizers import Tokenizer
    raw, probe, _ = pilot._prompt(args.tokenizer, 32)
    tokenizer = Tokenizer.from_str(raw.decode("utf8"))
    prompts = [(text, len(tokenizer.encode(text, add_special_tokens=False).ids)) for text in args.prompt]
    if (not 2 <= args.steps <= 64 or not prompts or any(
            length < 1 or length+args.steps-1 > ref.CAPACITY for _, length in prompts)):
        raise ValueError("Potrzebne jest niepuste wejście, 2–64 kroki i do 256 pozycji łącznie.")
    saving = args.memory_saving is not None
    device = _device() if saving else None
    report = dict(mode="memory-saving" if saving else "original", device=device,
                  ort=ref.smol.ort.__version__, provider=ref.smol.gpu.PROVIDER, device_index=0,
                  model_sha256=pilot.NATIVE, tokenizer_sha256=ref.smol.TOKENIZER,
                  steps=args.steps, optimization_accepted=False, preflight=None,
                  scope="Greedy completion, fixed steps, text up to EOS. A short preflight is prompt-specific.")
    lock = open(args.model, "rb", opener=smol_mapped._read_only_handle) if os.name == "nt" else nullcontext()
    with lock:
        ref.pin(args.model)
        if saving:
            with external.verified(args.memory_saving, pilot.CANDIDATE) as (path, info):
                baseline = _reference(args.model, tokenizer, probe)
                gc.collect()
                io = _open(path)
                check = _predict(io, tokenizer, probe, 32, CHECK_STEPS)
                if check != baseline:
                    raise ValueError("Niezgodne tokeny lub logity FP32 w próbie kontrolnej.")
                report.update(layout_sha256=info["sha256"], preflight=dict(same_bits=True, **check))
                report["completions"] = _complete(io, tokenizer, prompts, args.steps)
                del io
        else:
            report["completions"] = _complete(_open(args.model), tokenizer, prompts, args.steps)
        ref.pin(args.model)
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--tokenizer", type=Path, required=True)
    cli.add_argument("--prompt", required=True, action="append", help="Repeat to reuse one session")
    cli.add_argument("--steps", type=int, default=32)
    cli.add_argument("--memory-saving", type=Path, metavar="DIRECTORY",
                     help="Opt in to a prebuilt FP32 layout after a native bit check")
    cli.add_argument("--report", type=Path, help="New local JSON file including prompt IDs and completions")
    args = cli.parse_args(argv)
    try:
        if args.report and (args.report.exists() or args.report.is_symlink() or not args.report.parent.is_dir()):
            raise ValueError("Wybierz nową nazwę raportu w istniejącym katalogu.")
        report = generate(args)
        if args.report:
            write_report(args.report, report)
        print(f"SmolLM2 · {report['mode']} · {report['provider']}", file=sys.stderr)
        for completion in report["completions"]:
            print(completion["text"])
    except Exception as exc:
        print(f"Nie udało się wygenerować tekstu. {exc}", file=sys.stderr)
        if args.memory_saving is not None:
            print("Aby użyć oryginału, uruchom polecenie bez --memory-saving.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
