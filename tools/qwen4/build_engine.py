"""Build the standalone GGML CPU hook on Windows x64, fully offline.

Examples provisioned for a local worktree, relative to this script's folder:
    python -B build_engine.py --verify
    python -B build_engine.py --output engine_test.dll --self-test
    python -B build_engine.py
No model, llama-server process, network or administrator access is required.
"""
import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REVISION = "fd36a77cf"
GGML_VERSION = "1.3.0"
HEADERS = {
    "ggml-alloc.h": "d759012aa9a7ec0bc9b23a690d17bb42d56d839b2131d7ac3e65d45f764eac84",
    "ggml-backend.h": "9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482",
    "ggml-cpu.h": "316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e",
    "ggml-opt.h": "3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2",
    "ggml.h": "08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159",
    "gguf.h": "108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa",
    "llama.h": "4d2c00a800b151d3a34c0103a13a20c21f884b5fa22cd6df9b44a1f9e9bb4914",
}
DLLS = {
    "llama.dll": "5ed9469979b592a661ab6518bfc97db3e72899f4e07733b12b939cd9d19ff329",
    "ggml.dll": "276b7b5d81ed48c56bd4d50faa963419ab3481bbb7d96aa14153805cea3588a6",
    "ggml-base.dll": "494d3e4d3c3b600a86b5aa0a8ad534b49c6c56a2168de3b44e96098eefbcab9a",
    "libomp.dll": "1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40",
    "ggml-cpu-alderlake.dll": "07affc3909ea822d394d5bf5eddfabcb017aa7d7179a287f4188b494c531aecc",
    "ggml-cpu-cannonlake.dll": "dbf17e92762991b9a23153005ef07d3d1a2cc7d0989781d10c3b30753bcd7e35",
    "ggml-cpu-cascadelake.dll": "4073a391294f582cfcf6c9d5fc0542fb509bb7d38db389556ed8a421fa09ccbd",
    "ggml-cpu-cooperlake.dll": "0407c3cdee99d977054239623415fd4d52ff4de3f02a73c8f2981fa4ff18267c",
    "ggml-cpu-haswell.dll": "cb2c514f0bfa8b21046968e5793bd142e45c500029248a9ea67dbf62191f4e0e",
    "ggml-cpu-icelake.dll": "b69f67cab38c0b376087252dfb7b734702296d6adb5aa7715cf044d3cc73bd7c",
    "ggml-cpu-ivybridge.dll": "77365fe4204254f464bbd4beff616283b4163529edc7e41f13ecc857c0b03679",
    "ggml-cpu-piledriver.dll": "ef9870e3d0ebd6abd3bb52ef9003299836b82c5ae1db392ebdc921f8e710d77c",
    "ggml-cpu-sandybridge.dll": "ca46dcf62e3571c5fa375e23d597e54999f709ec4623a22667df7f965992899b",
    "ggml-cpu-sapphirerapids.dll": "3f8ce1dc488193e7dfe1db2c2bbd2a4b53e7ec1c259533283120ad2bff372e8a",
    "ggml-cpu-skylakex.dll": "0492a7d4ce95c182f17cd04ed149f95a4e1292c48553277b56a1f091a8f7b2e4",
    "ggml-cpu-sse42.dll": "3da733a3217ed78301b27b7fcaadf4779a8774d3fdc778574ed20ce5ed586897",
    "ggml-cpu-x64.dll": "1dc907c3651491bf5adca76863fce23d389550a2b068b54c5b17ee649a54642d",
    "ggml-cpu-zen4.dll": "902e31f1fbe21a688bc824106978c21fba99c77c85aba25e70a07bc110936007",
    "ggml-rpc.dll": "0c1f7dc46b18bb9cb2b1e1bd1af890117966877420c873c92f81cd985b2d7460",
    "ggml-vulkan.dll": "ddc60c5606c6018e32703955d93fe917952d634b434ca2e53d364125042e34a3",
}
LINK = ("llama.dll", "ggml.dll", "ggml-base.dll")


def _directory(variable, candidates):
    if variable in os.environ:
        return Path(os.environ[variable]).resolve()
    for parent in (HERE, *HERE.parents):
        for candidate in candidates:
            if (parent / candidate).is_dir():
                return (parent / candidate).resolve()
    return HERE / candidates[0]


def library_dir():
    return _directory("AIM_LLAMA_LIB", ["aim/dist/duet-local", "dist/duet-local"])


def include_dir():
    return _directory("AIM_LLAMA_INCLUDE", [
        "aim-work-24.0/dist/analiza-qwen/szlak/include", "dist/analiza-qwen/szlak/include",
    ])


def _sha(path, header=False):
    data = path.read_bytes()
    if header:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _verify(path, expected, header=False):
    got = _sha(path, header)
    if got != expected:
        raise ValueError(f"{path}: SHA-256 {got}, expected {expected}")


def verify_runtime(lib):
    """Check all local GGML backend candidates before calling any exports."""
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("Requires Windows and 64-bit Python")
    lib = Path(lib).resolve()
    files = set(LINK) | {"libomp.dll"}
    files.update(p.name.lower() for p in lib.glob("ggml-*.dll"))
    if not any(f.startswith("ggml-cpu-") for f in files):
        raise ValueError(f"No GGML CPU backend in {lib}")
    for name in sorted(files):
        if name not in DLLS:
            raise ValueError(f"unrecognized GGML backend: {lib / name}")
        _verify(lib / name, DLLS[name])
    with os.add_dll_directory(str(lib)):
        base = ctypes.CDLL(str(lib / "ggml-base.dll"))
        for symbol, expected in (("ggml_version", GGML_VERSION), ("ggml_commit", REVISION)):
            f = getattr(base, symbol)
            f.argtypes = []
            f.restype = ctypes.c_char_p
            actual = f().decode("ascii")
            if actual != expected:
                raise RuntimeError(f"{symbol} returned {actual}, expected {expected}")
    return len(files)


def build(gcc, src, tmp, headers, lib):
    command = [gcc, "-shared", "-O2", "-Wall", "-static-libgcc",
               "-Wl,--no-insert-timestamp", "-I", str(headers),
               src + ".c", "-o", src + ".dll", *(str(lib / name) for name in LINK)]
    subprocess.run(command, cwd=tmp, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib-dir", type=Path, default=library_dir())
    parser.add_argument("--include-dir", type=Path, default=include_dir())
    parser.add_argument("--gcc", default="gcc")
    parser.add_argument("--output", type=Path, default=HERE / "engine.dll")
    parser.add_argument("--verify", action="store_true", help="check inputs only")
    parser.add_argument("--force", action="store_true", help="replace an existing output")
    parser.add_argument("--self-test", action="store_true", help="run a synthetic GGML graph")
    args = parser.parse_args()
    lib = args.lib_dir.resolve()
    inc = args.include_dir.resolve()
    n = verify_runtime(lib)
    for name, digest in HEADERS.items():
        _verify(inc / name, digest, header=True)
    print(f"GGML {GGML_VERSION} {REVISION} | {n} DLLs {lib} | {len(HEADERS)} headers {inc}")
    gcc = shutil.which(args.gcc)
    if not gcc:
        parser.error("GCC not found")
    target = subprocess.check_output([gcc, "-dumpmachine"], text=True).strip()
    if target != "x86_64-w64-mingw32":
        parser.error(f"unexpected compiler target {target}")
    print(subprocess.check_output([gcc, "--version"], text=True).splitlines()[0], flush=True)
    if args.verify:
        return
    out = args.output.resolve()
    if out.suffix.lower() != ".dll" or out.name.lower() in DLLS:
        parser.error("output must be a separate bridge DLL")
    if out.exists() and not args.force:
        parser.error(f"{out} exists, choose another --output or use --force after closing it")
    with tempfile.TemporaryDirectory(prefix="aim-bridge-", dir=out.parent) as temp:
        tmp = Path(temp)
        for name in HEADERS:
            shutil.copyfile(inc / name, tmp / name)
        shutil.copyfile(HERE / "engine.c", tmp / "engine.c")
        build(gcc, "engine", tmp, tmp, lib)
        if args.self_test:
            for name in ("engine_check.c", "engine_check.py", "engine.py", "build_engine.py"):
                shutil.copyfile(HERE / name, tmp / name)
            build(gcc, "engine_check", tmp, tmp, lib)
            env = dict(os.environ, AIM_LLAMA_LIB=str(lib))
            subprocess.run([sys.executable, "-B", "engine_check.py"], cwd=tmp, env=env, check=True)
        if args.force:
            (tmp / "engine.dll").replace(out)
        else:
            (tmp / "engine.dll").rename(out)
    print(f"{_sha(out)}  {out}")


if __name__ == "__main__":
    main()
