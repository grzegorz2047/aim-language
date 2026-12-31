"""Package the real compiler as Python source plus the portable ONNX wire schema."""
import hashlib
from importlib.metadata import distribution
import json
from pathlib import Path
import urllib.request
from zipfile import ZipFile, ZipInfo

from onnx import onnx_ml_pb2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist/pages-catalog"
RUNTIME = ROOT / "site/node_modules/pyodide"
MODULES = """core/compiler core/contracts core/integers core/memory core/model_onnx core/models core/network
core/onnx_export core/onnx_learning core/onnx_safety core/optimizer core/runtime core/sparse
core/syntax core/training frames/compiler frames/ir frames/onnx_graph frames/program
generation/model generation/onnx_graph generation/program planning/graph planning/graph_onnx
planning/planner planning/training recognition/graph recognition/program recognition/report
recognition/runtime records/axes records/axes_onnx records/batch records/decisions records/evidence
records/extensions records/measures records/offers records/pipeline records/probe records/raster
records/resolve records/source records/why""".split()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    spec = json.loads((RUNTIME / "pyodide-lock.json").read_text("utf8"))
    version = json.loads((RUNTIME / "package.json").read_text("utf8"))["version"]
    notices = [f"Pyodide {version} · unmodified distribution\nhttps://github.com/pyodide/pyodide/tree/{version}",
               (ROOT / "site/pyodide-license.txt").read_text("utf8")]
    for name in ("numpy", "safetensors", "protobuf"):
        pkg = spec["packages"][name]
        file = RUNTIME / pkg["file_name"]
        if not file.exists():
            url = f"https://cdn.jsdelivr.net/pyodide/v{version}/full/{file.name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = response.read(12*1024*1024)
            if hashlib.sha256(raw).hexdigest() != pkg["sha256"]:
                raise ValueError(f"Bad package {name}")
            file.write_bytes(raw)
        if hashlib.sha256(file.read_bytes()).hexdigest() != pkg["sha256"]:
            raise ValueError(f"Modified package {name}")
        with ZipFile(file) as wheel:
            notices.extend(name + "\n" + wheel.read(n).decode("utf8", "replace")
                           for n in wheel.namelist() if ".dist-info/licenses/" in n and not n.endswith("/"))
    pkg = distribution("onnx")
    notices.append("ONNX schema\n" + next(pkg.locate_file(n) for n in pkg.files if
                   str(n).endswith(".dist-info/licenses/LICENSE")).read_text("utf8"))
    (OUT / "runtime-licenses.txt").write_text("\n\n".join(notices), encoding="utf8", newline="\n")
    with ZipFile(OUT / "aim-compiler.zip","w") as archive:
        def add(name, raw):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, raw)
        folders = {name.split("/")[0] for name in MODULES}
        for name in ("__init__", *(folder + "/__init__" for folder in sorted(folders)), *MODULES):
            file = f"aim_lang/{name}.py"
            add(file, (ROOT / file).read_text("utf8").encode())
        for key in ("onnx_web.py", "play.py"):
            add(key, (ROOT / "site/python" / key).read_text("utf8").encode())
        add("onnx.pb", onnx_ml_pb2.DESCRIPTOR.serialized_pb)


if __name__ == "__main__":
    main()
