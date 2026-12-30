"""One-command local comparison with mandatory validation of the AIM graph and GGUF.

Use from the AIM source root: python -m tools.qwen4.qwen2_iq_check --help
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import subprocess
import time

from tools.qwen4 import qwen2_compare32


VOCAB = 152064


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def snapshot(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("executables", type=Path, help="directory with 'native' and 'ref'")
    parser.add_argument("prompt", type=Path, help="ASCII decimal token IDs, whitespace separated")
    parser.add_argument("out", type=Path, help="a new directory")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args(argv)
    ref, aim = (args.executables / key for key in ("ref", "native"))
    plan = args.gguf.with_suffix(".plan")
    bound = [args.gguf, plan, args.gguf.with_suffix(".aim"), args.gguf.with_suffix(".aimdata"),
             args.prompt, ref, aim]
    def snapshots():
        return {str(p): snapshot(p) for p in bound}

    try:
        if args.out.exists() or args.out.is_symlink():
            raise ValueError("use a new output directory")
        if min(args.threads, args.steps, args.pairs) <= 0 or args.warmup < 0:
            raise ValueError("invalid test parameters")
        original = snapshots()
        if args.prompt.stat().st_size > 16384:
            raise ValueError("oversized prompt")
        ids = args.prompt.read_text(encoding="ascii").split()
        if (not ids or len(ids) + args.steps > 256 or
                any(not s.isdigit() or int(s) >= VOCAB for s in ids)):
            raise ValueError("bad IDs or more than 256 total positions")
        started = time.monotonic()
        # Do not keep the Python ONNX objects resident during the native runs.
        core = Path(__file__).resolve().parents[2] / "aim.py"
        proc = subprocess.run([sys.executable, str(core), "gguf", "bind-iq", str(args.gguf),
                               "--verify", "--json"], capture_output=True, check=False)
        if proc.returncode:
            raise ValueError((proc.stdout or proc.stderr).decode("utf-8", "replace"))
        integrity = json.loads(proc.stdout)
        if not (integrity["ok"] and integrity["verified_existing"]):
            raise ValueError("unverified IQ model")
        meta = dict(verification_s=time.monotonic() - started, graph=integrity,
                    os=platform.platform(), ref_sha256=digest(ref),
                    native_sha256=digest(aim), prompt_sha256=digest(args.prompt))
        if original != snapshots():
            raise ValueError("model, runner or prompt changed before the test")
        result = qwen2_compare32.main([
            "--ref", str(ref), "--aim", str(aim), "--gguf", str(args.gguf), "--plan", str(plan),
            "--threads", str(args.threads), "--steps", str(args.steps), "--prompt", str(args.prompt),
            "--pairs", str(args.pairs), "--warmup", str(args.warmup), "--out", str(args.out)])
        if result == 2:
            return 2
        try:
            meta["inputs_unchanged"] = original == snapshots()
        except OSError:
            meta["inputs_unchanged"] = False
        meta["accepted"] = result == 0 and meta["inputs_unchanged"]
        with (args.out / "integrity.json").open("x", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        if not meta["inputs_unchanged"]:
            raise ValueError("model, runner or prompt changed during measurement")
        return result
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Invalid experiment: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
