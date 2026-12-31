"""One-command local comparison with mandatory validation of the AIM graph and GGUF.

Use from the AIM source root: python -m tools.qwen4.qwen2_iq_check --help
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys
import subprocess
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.qwen4 import qwen2_compare32


VOCAB = 152064


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def snapshot(path, *, follow=True):
    st = path.stat(follow_symlinks=follow)
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def runtime_files(executables):
    """Track every local shared library and alias from qwen2_iq_build.sh."""
    libraries, targets = {}, {}
    for path in sorted((executables / "build/bin").iterdir()):
        if not path.match("lib*.so*"):
            continue
        if not path.is_file():
            raise ValueError(f"invalid shared library: {path.name}")
        target = path.resolve(strict=True)
        if target not in targets:
            targets[target] = dict(sha256=digest(target), target=str(target), stat=snapshot(target))
        record = dict(targets[target])
        if path.is_symlink():
            record.update(link=str(path.readlink()), link_stat=snapshot(path, follow=False))
        libraries[path.name] = record
    if not libraries:
        raise ValueError("no shared libraries in build/bin")
    return libraries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("executables", type=Path, help="directory with 'native' and 'ref'")
    parser.add_argument("prompt", type=Path, help="ASCII decimal token IDs, whitespace separated")
    parser.add_argument("out", type=Path, help="a new directory")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--steps", type=int, default=8,
                        help="decode calls after the prompt. The run predicts one more token than this")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=900, help="seconds per measurement process")
    args = parser.parse_args(argv)
    ref, aim = (args.executables / key for key in ("ref", "native"))
    plan = args.gguf.with_suffix(".plan")
    bound = [args.gguf, plan, args.gguf.with_suffix(".aim"), args.gguf.with_suffix(".aimdata"),
             args.prompt, ref, aim]
    def snapshots():
        return {str(p): snapshot(p) for p in bound}, runtime_files(args.executables)

    try:
        if args.out.exists() or args.out.is_symlink():
            raise ValueError("use a new output directory")
        if min(args.threads, args.steps, args.pairs) <= 0 or args.warmup < 0:
            raise ValueError("invalid test parameters")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("timeout must be positive and finite")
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
            raise ValueError(json.loads(proc.stdout)["error"] if proc.stdout
                             else proc.stderr.decode("utf-8", "replace"))
        integrity = json.loads(proc.stdout)
        if not (integrity["ok"] and integrity["verified_existing"]):
            raise ValueError("unverified IQ model")
        meta = dict(verification_s=time.monotonic() - started, graph=integrity,
                    os=platform.platform(), ref_sha256=digest(ref),
                    native_sha256=digest(aim), prompt_sha256=digest(args.prompt),
                    libraries=original[1])
        if original != snapshots():
            raise ValueError("model, runner, library or prompt changed before the test")
        result = qwen2_compare32.main([
            "--ref", str(ref), "--aim", str(aim), "--gguf", str(args.gguf), "--plan", str(plan),
            "--threads", str(args.threads), "--steps", str(args.steps), "--prompt", str(args.prompt),
            "--pairs", str(args.pairs), "--warmup", str(args.warmup), "--timeout", str(args.timeout),
            "--out", str(args.out)])
        if result == 2:
            return 2
        try:
            meta["inputs_unchanged"] = original == snapshots()
        except (OSError, ValueError):
            meta["inputs_unchanged"] = False
        meta["accepted"] = result == 0 and meta["inputs_unchanged"]
        with (args.out / "integrity.json").open("x", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        if not meta["inputs_unchanged"]:
            raise ValueError("model, runner, library or prompt changed during measurement")
        return result
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Invalid experiment: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
