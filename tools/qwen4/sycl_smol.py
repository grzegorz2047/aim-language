"""Opt-in SmolLM2 FP32 on Intel Arc. The default CLI remains generate_smol.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.qwen4.atomic import write_report

ORIGINAL_TIMEOUT = 120  # seconds for the entire DirectML comparison

# DirectML 1.24.4, text A of native.json (SHA-256
# 01196917e56cdef231c2372b903eec79f7e8d59d08062968f579d0004006cc31).
# Each digest covers exactly one little-endian FP32 vocabulary row, even at prefill.
PROBES = {
    8: dict(
        ids=[
            45221, 260, 1573, 14249, 28, 2206, 761, 2049, 253, 10091, 3985, 351, 253,
            20933, 5605, 30, 657, 9318, 281, 260, 3891, 282, 260, 30525, 28, 3869,
            837, 260, 18157, 736, 1956, 418,
        ],
        tokens=[260, 1112, 282],
        logits=[
            "80cf33b760e214565872f6d06ac5ea777d52e0d81198ae5374cb60b0a7778a66",
            "431b0c3d3f3e46dd4bb309ac62311a2275d2440f059b5ce5befcc899e66a27c1",
            "743e3b4dbff48ae611af4c7c72b3bedf2e65f833c44150ffc2a12a004ce4ca22",
        ]),
    16: dict(
        ids=[
            45221, 260, 1573, 14249, 28, 2206, 761, 2049, 253, 10091, 3985, 351, 253,
            20933, 5605, 30, 657, 9318, 281, 260, 3891, 282, 260, 30525, 28, 3869,
            837, 260, 18157, 736, 1956, 418, 2976, 30, 6334, 81, 13197, 1130, 357,
            6757, 1092, 1041, 7062, 253, 1165, 21715, 13089, 2984, 656, 582, 7448, 30,
            378, 1941, 2972, 436, 4461, 30, 533, 260, 2437, 23404, 282, 874, 4302,
            2477, 3743, 357, 1137, 28, 8765, 1928, 260, 3985, 288, 260, 1055, 617,
            30058, 260, 2380, 282, 260, 34008, 30, 2306, 5328, 738, 260, 4433, 9160,
            30, 16291, 260, 19574, 10917, 284, 260, 7964, 47103, 327, 24847, 1041, 856,
            915, 963, 260, 3632, 30, 1385, 436, 787, 34008, 30, 1069, 761, 2473,
            357, 1187, 281, 2405, 288, 45762, 253, 12885, 1683, 260, 4869, 5595, 284,
            761, 2093, 1830, 357, 1056, 30, 330, 555, 351, 253, 19018, 8976, 19032,
            874, 284, 3413, 1991, 260, 9053, 1138, 436, 3459, 578, 30, 6334, 81,
            31656, 874, 1680, 284, 9073, 288, 260, 4887, 2120, 260, 6644, 30, 909,
            1012, 357, 6351, 28, 965, 2637, 253, 24501, 6945, 429, 260, 16264, 282,
            650, 5249, 33746, 30, 533, 260, 4177, 253, 811, 2643, 335, 253, 11636,
            6783, 2120, 253, 4505, 282,
        ],
        tokens=[21601, 30, 378],
        logits=[
            "ddc30099a8a17ed2cb04e67f1b1415e382005ae63ef9c8417d3e533fecadfb97",
            "e31dacf3602d3dbe5d8b8bf404e1cc03f59c5e8cd0f21bd2614febf1d57bc668",
            "8ef368bb8b084b213128c775a79eef04209d9c612075e8b5482a03ed790625a3",
        ]),
}


def inputs(tokenizer, prompts, steps):
    if not prompts or type(steps) is not int or not 1 <= steps <= 64:
        raise ValueError("Podaj tekst oraz od 1 do 64 kroków.")
    result = []
    for text in prompts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Podaj niepusty tekst.")
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not ids or len(ids) + steps - 1 > 256 or any(type(i) is not int or not 0 <= i < 49152 for i in ids):
            raise ValueError("Niepoprawne wejście. Liczba tokenów wejścia + kroki − 1 musi wynosić najwyżej 256.")
        result.append(ids)
    return result


def self_test(engine, widths):
    for width in sorted(set(widths)):
        ref = PROBES[width]
        result = engine.run(ref["ids"], 3)
        if result["tokens"] != ref["tokens"] or result["logits"] != ref["logits"]:
            raise ValueError(f"Niezgodność z ONNX w kontroli dla paczki {width}. Pominięto wyniki.")


def complete(engine, tokenizer, requests, steps):
    results = []
    for ids in requests:
        row = engine.run(ids, steps)
        tokens = row["tokens"]
        if len(tokens) != steps or len(row["logits"]) != steps:
            raise ValueError("Niepełna odpowiedź SYCL.")
        visible = tokens[:tokens.index(2)] if 2 in tokens else tokens
        results.append(dict(prompt_ids=ids, tokens=tokens, logits_sha256=row["logits"],
                            text=tokenizer.decode(visible, skip_special_tokens=True)))
    return results


def _worker_python():
    # As in multiprocessing on Windows, bypass the venv redirector. Otherwise
    # killing it on timeout can leave the actual Python worker holding pipes.
    base = getattr(sys, "_base_executable", sys.executable)
    if sys.platform == "win32" and os.path.normcase(base) != os.path.normcase(sys.executable):
        return base, dict(os.environ, __PYVENV_LAUNCHER__=sys.executable)
    return sys.executable, None


def check_original(args, results):
    # The worker tokenizes the original texts independently and uses native DirectML.
    executable, env = _worker_python()
    cmd = [executable, "-B", "-X", "utf8", str(Path(__file__).with_name("sycl_original.py")),
           str(args.model), str(args.weights / "tokenizer.json")]
    data = json.dumps(dict(prompts=args.prompt, steps=args.steps), ensure_ascii=True).encode("ascii")
    # Windows writes pipe input synchronously before waiting with a timeout.
    # A seekable, auto-deleted input also covers a worker stuck during import.
    with TemporaryFile() as request:
        request.write(data)
        request.seek(0)
        try:
            run = subprocess.run(cmd, stdin=request, env=env, capture_output=True,
                                 timeout=ORIGINAL_TIMEOUT, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Przekroczono limit {ORIGINAL_TIMEOUT} s kontroli ONNX. "
                             "Pominięto wszystkie odpowiedzi.") from exc
    if run.returncode:
        raise ValueError("Błąd osobnego procesu ONNX. " + run.stderr.decode("utf8", "replace")[-600:])
    original = json.loads(run.stdout)
    actual = [{k: row[k] for k in ("prompt_ids", "tokens", "logits_sha256")} for row in results]
    if actual != original:
        raise ValueError("Niezgodność wejścia, tokenów lub logitów z ONNX. Pominięto wszystkie odpowiedzi.")


def generate(args):
    if args.check_original != (args.model is not None):
        raise ValueError("Do porównania podaj razem --check-original i --model.")
    from tokenizers import Tokenizer
    from tools.qwen4 import sycl_engine as sycl, sycl_prepare as weights

    tokenizer = Tokenizer.from_str(weights.read_tokenizer(args.weights / "tokenizer.json").decode("utf8"))
    requests = inputs(tokenizer, args.prompt, args.steps)
    widths = sorted({sycl.batch(len(ids)) for ids in requests})
    with sycl.Engine(args.dll, args.runtime_dir, args.weights, unverified=args.unverified_build) as engine:
        if not engine.verified:
            print("UWAGA / WARNING: --unverified-build. Ta kompilacja nie przeszła pełnej kontroli. "
                  "This build has not passed the full audit.", file=sys.stderr)
        self_test(engine, widths)
        results = complete(engine, tokenizer, requests, args.steps)
        report = dict(mode="sycl", provider="SYCL", device=engine.device, model_sha256=weights.MODEL,
                      tokenizer_sha256=weights.TOKENIZER, dll_sha256=engine.dll_sha256,
                      build_verified=engine.verified, steps=args.steps, completions=results,
                      build_status="audited" if engine.verified else "unverified-build",
                      preflight=dict(batches=widths, steps=3, same_bits=True),
                      verified_against_original=False, optimization_accepted=False,
                      scope="Greedy, fixed steps, text before EOS. Last-position logits only.")
    if args.check_original:
        check_original(args, results)
        report["verified_against_original"] = True
    return report


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Compile a new DLL in an x64 VS 2022 shell")
    prepare = commands.add_parser("prepare", help="Create weights directly from the original ONNX")
    run = commands.add_parser("generate", allow_abbrev=False,
                              help="Generate on the tested GPU, with no automatic fallback")
    for mode in (build, run):
        mode.add_argument("--dll", type=Path, required=True)
        mode.add_argument("--runtime-dir", type=Path, required=True, help="Local DPC++ 7.2.1 bin directory")
    for mode in (prepare, run):
        mode.add_argument("--weights", type=Path, required=True, help="Prepared directory including tokenizer")
    prepare.add_argument("--model", type=Path, required=True)
    prepare.add_argument("--tokenizer", type=Path, required=True)
    run.add_argument("--prompt", required=True, action="append", help="Repeat to reuse the model")
    run.add_argument("--steps", type=int, default=32, help="1–64, with prompt length + steps − 1 ≤ 256")
    run.add_argument("--report", type=Path, help="New JSON file including prompt IDs and completions")
    run.add_argument("--unverified-build", action="store_true", help="Allow a locally rebuilt DLL after checking its manifest")
    run.add_argument("--check-original", action="store_true",
                     help=f"Compare all prompts in a separate ONNX Runtime DirectML process ({ORIGINAL_TIMEOUT}s timeout)")
    run.add_argument("--model", type=Path, help="Original model.onnx for --check-original only")
    return cli


def main(argv=None):
    if argv is None:
        for stream in (sys.stderr, sys.stdout):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
    args = parser().parse_args(argv)
    try:
        if args.command == "build":
            from tools.qwen4 import sycl_build
            sycl_build.build(args.dll, args.runtime_dir)
            print("SmolLM2 · SYCL · DLL + manifest", file=sys.stderr)
        elif args.command == "prepare":
            from tools.qwen4 import sycl_prepare
            sycl_prepare.prepare(args.model, args.tokenizer, args.weights)
            print("SmolLM2 · SYCL · weights + tokenizer + manifest", file=sys.stderr)
        else:
            if args.report and (args.report.exists() or args.report.is_symlink() or not args.report.parent.is_dir()):
                raise ValueError("Wybierz nową nazwę raportu w istniejącym katalogu.")
            report = generate(args)
            if args.report:
                write_report(args.report, report)
            print(f"SmolLM2 · SYCL · {report['build_status']}", file=sys.stderr)
            for item in report["completions"]:
                print(item["text"])
    except Exception as exc:
        print(f"SmolLM2 · {args.command} · {exc}", file=sys.stderr)
        if args.command == "generate":
            print("Przykład / Original ONNX example (2–64 steps):", file=sys.stderr)
            print(subprocess.list2cmdline([
                "python", "tools/qwen4/generate_smol.py", "--model", str(args.model or "model.onnx"),
                "--tokenizer", str(args.weights / "tokenizer.json"), "--prompt", "Once upon a time",
                "--steps", "32"]), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
