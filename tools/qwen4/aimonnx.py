"""Experimental SmolLM2 text completion from a verified AIMON archive or session image."""

import argparse
import gc
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4.smol_d3d11 import PrefetchHead
from tools.qwen4.smol_direct import body
from tools.qwen4.smol_resident import pin


_ONNX_BYTES = 540345794
_SPECIAL = range(17)  # IDs marked special in the pinned tokenizer.json.


def generate(graph, matrices, head, ids, steps, directory):
    # Feed the exact prompt one token at a time in both paths. Keep the
    # prediction for the final prompt position as the first completion token.
    total = len(ids) - 1 + steps
    session = smol._session(graph, 0, directory / "trace", external=matrices)
    matrices.clear()
    try:
        result = smol._generate(session, ids[0], total, shared_device=0, weights={}, head=head,
                                prompt_tail=ids[1:])
    finally:
        trace = session.end_profiling()
        del session
    placement = smol._placement(json.loads(Path(trace).read_text("utf8")), total)
    if not placement["heavy_on_gpu"]:
        raise RuntimeError("Unexpected CPU computation")
    if head is not None:
        stats = head.stats
        if (head.calls != dict(project=total, lookup=total) or stats["combined"] != total
                or stats["mismatches"] or stats["hits"] + stats["misses"] != total
                or not 1 <= stats["misses"] <= len(ids)):
            raise ValueError("Incomplete GPU prefetch or wrong token")
    return dict(predictions=result["tokens"], logits_sha256=result["logits_sha256"], placement=placement)


def completion(args, tokenizer):
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not ids and args.prompt:
        raise ValueError("No tokens remained after tokenizing the prompt. Check for control characters.")
    if (not ids or len(ids) + args.steps - 1 > 256
            or any(type(i) is not int or not 0 <= i < smol.VOCAB for i in ids)):
        raise ValueError("Need a nonempty prompt and at most 256 total GPU steps")
    if args.verify_onnx and (not args.verify_onnx.is_file() or args.verify_onnx.stat().st_size != _ONNX_BYTES):
        raise ValueError(f"--verify-onnx requires an existing {_ONNX_BYTES}-byte ONNX file")
    roundtrip = tokenizer.decode(ids, skip_special_tokens=False) == args.prompt
    special = [i for i in ids if i in _SPECIAL]
    if not roundtrip:
        print("Warning: decoded prompt differs from the original. The tokenizer may have removed "
              "control characters.", file=sys.stderr)
    if special:
        print(f"Warning: prompt contains special token IDs {special}.", file=sys.stderr)
    with smol.gpu._profile_directory() as tmp:
        graph, matrices, table, layout = body(args)
        head = PrefetchHead(table, 0, args.dll, args.sha256)
        del table
        candidate = generate(graph, matrices, head, ids, args.steps, tmp)
        del graph
        report = dict(optimization_accepted=False, source=layout["source"],
                      mapped=layout.get("mapped"), tokenizer_sha256=smol.TOKENIZER,
                      ort=smol.ort.__version__, provider=smol.gpu.PROVIDER, head=head.info,
                      prefetch=head.stats, prompt_ids=ids, candidate=candidate,
                      prompt_roundtrip=roundtrip, prompt_special_ids=special,
                      verified_against_onnx=False, scope="Greedy continuation, fixed step count, "
                      "no chat template. Output text ends at the first EOS. No speed claim.")
        del head
        if args.verify_onnx:
            gc.collect()
            pin(args.verify_onnx)
            with smol.gpu._profile_directory() as other:
                reference = generate(str(args.verify_onnx), {}, None, ids, args.steps, other)
            pin(args.verify_onnx)
            if any(reference[k] != candidate[k] for k in ("predictions", "logits_sha256")):
                raise ValueError("ONNX verification failed, suppressing the completion")
            report.update(verified_against_onnx=True, reference_placement=reference["placement"])
    tokens = candidate["predictions"][len(ids)-1:]
    if 2 in tokens:  # EOS in this pinned SmolLM2 export
        tokens = tokens[:tokens.index(2)]
    skipped = [i for i in tokens if i in _SPECIAL]
    if skipped:
        print(f"Warning: completion text omits special token IDs {skipped}.", file=sys.stderr)
    report.update(tokens=tokens, skipped_special_ids=skipped, text=tokenizer.decode(tokens, skip_special_tokens=True))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--mapped", type=Path)
    p.add_argument("--mapped-sha256")
    p.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer.json for the pinned model")
    p.add_argument("--dll", type=Path, required=True)
    p.add_argument("--sha256", required=True, help="Trusted local D3D11 head DLL digest")
    p.add_argument("--prompt", required=True)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--verify-onnx", type=Path, help="Also execute and compare the original model")
    p.add_argument("--output", type=Path, help="Optional new report including prompt IDs and generated text")
    args = p.parse_args(argv)
    if bool(args.mapped) != bool(args.mapped_sha256) or not 1 <= args.steps <= 64:
        p.error("Supply the digest with a mapped image and select 1 to 64 new tokens")
    if args.output and (args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()):
        p.error("Expected a new report in an existing directory")
    try:
        from tokenizers import Tokenizer
        data = smol._read(args.tokenizer, 2104556, smol.TOKENIZER)
        report = completion(args, Tokenizer.from_str(data.decode("utf8")))
    except Exception as exc:
        print(f"AIMONNX experimental runner failed: {exc}", file=sys.stderr)
        return 2
    status = 0
    if args.output:
        try:
            write_report(args.output, report)
        except Exception as exc:
            print(f"Completion generated but cannot save report: {exc}", file=sys.stderr)
            status = 2
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(report["text"], flush=True)
    except Exception as exc:
        print(f"Completion generated but cannot write stdout: {exc}", file=sys.stderr)
        status = 2
    return status


if __name__ == "__main__":
    sys.exit(main())
