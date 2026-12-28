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
MODULES = """aim_evidence aim_offers aim_why aim_batch aim_extensions aim_pipeline aim_raster aim_probe aim_measures aim_records aim_resolve axes axes_onnx
compiler contracts decisions frame_compiler frame_io frame_ir frame_onnx generation generation_model
generation_onnx integers memory model_onnx models network onnx_export onnx_learning onnx_safety
optimizer planner planner_graph planner_graph_onnx planner_training recognition recognition_graph
recognition_report recognition_runtime runtime sparse syntax training""".split()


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
        for key in MODULES:
            add(key + ".py", (ROOT / (key+".py")).read_text("utf8").encode())
        for key in ("onnx_web.py", "play.py"):
            add(key, (ROOT / "site/python" / key).read_text("utf8").encode())
        add("onnx.pb", onnx_ml_pb2.DESCRIPTOR.serialized_pb)


if __name__ == "__main__":
    main()
