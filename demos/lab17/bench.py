"""Porównanie wyboru ciągłego przedziału w AIM, JS i C. Nie pobiera zależności."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
SEED = 170317


def toolchain():
    node, cc = shutil.which("node"), shutil.which("gcc")
    if not node or not cc:
        raise FileNotFoundError("Potrzebne są Node.js i gcc.")
    version = subprocess.check_output([node, "-p", "process.versions.node"], text=True).strip()
    if os.name == "nt":
        default = Path(os.environ["LOCALAPPDATA"]) / "node-gyp" / "Cache" / version
    else:
        default = Path(node).resolve().parents[1]
    root = Path(os.environ.get("NODE_ROOT", default))
    include = root / "include" / "node"
    if not (include / "node_api.h").is_file():
        raise FileNotFoundError("Nie znaleziono NODE_ROOT/include/node/node_api.h dla Node " + version)
    flags = ["-O3", "-march=native", "-std=c11", "-shared", "-fopt-info-vec-optimized"]
    libs = []
    if os.name == "nt":
        lib = root / "x64" / "node.lib"
        if not lib.is_file():
            raise FileNotFoundError("Brak NODE_ROOT/x64/node.lib")
        libs.append(str(lib))
    else:
        flags.append("-fPIC")
    return node, cc, include, libs, flags


def run(measure=False):
    node, cc, include, libs, flags = toolchain()
    prep = {}
    if measure:
        import runpy
        start = perf_counter()
        build = runpy.run_path(str(HERE / "build_windows.py"))["build"]
        prep["compilerImportMs"] = (perf_counter()-start)*1000
        for name in ("direct", "profile"):
            start = perf_counter()
            files = build(name == "profile")
            prep[name + "BuildMs"] = (perf_counter()-start)*1000
            for ext, raw in files.items():
                delivered = (HERE / f"{name}.{ext}").read_bytes()
                if ext in ("aim", "json"):
                    delivered = delivered.replace(b"\r\n", b"\n")
                if delivered != raw:
                    raise ValueError(f"Odtwórz pliki przez build_windows.py, zmieniono {name}.{ext}")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        native = Path(tmp) / "lab.node"
        start = perf_counter()
        proc = subprocess.run([cc, *flags, "-I"+str(include), "native.c", *libs, "-o", str(native)],
                              text=True, capture_output=True, cwd=HERE)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        prep["nativeBuildMs"] = (perf_counter()-start)*1000
        raw = subprocess.check_output([node, "--single-threaded", "bench.mjs", str(native),
                                       "measure" if measure else "check", str(SEED)], cwd=HERE)
        result = json.loads(raw)
        result.update(build=prep, gcc=subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
                      flags=flags, vectorization=proc.stderr.splitlines())
        result["sha256"] = {file: hashlib.sha256((HERE / file).read_bytes()).hexdigest() for file in
                            ("native.c", "direct.wasm", "profile.wasm", "bench.mjs", "build_windows.py")}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Porównaj wyniki bez serii pomiarowych.")
    cli.add_argument("--output", type=Path, help="Zapisz środowisko i wszystkie obserwacje jako JSON.")
    args = cli.parse_args()
    results = run(not args.check)
    if args.output:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", "utf8")
    print(results["env"], "brzegi na wariant", results["edge"])
    if results["cases"]:
        methods = list(results["cases"][0]["stats"])
        print("Q", *methods)
        for case in results["cases"]:
            print(case["q"], *(f"{case['stats'][name]['median']:.4f}" for name in methods))
