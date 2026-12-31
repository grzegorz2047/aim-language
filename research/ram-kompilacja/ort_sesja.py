"""Ile RAM potrzebuje sam ONNX Runtime do utworzenia sesji. Bajty w pamięci albo ścieżka pliku.

  python ort_sesja.py KATALOG   # katalog z gotowymi plikami p.onnx z pomiar.py
"""

from pathlib import Path
import subprocess
import sys
import time


def status(key):
    with open("/proc/self/status", encoding="ascii") as stream:
        return next(int(line.split()[1]) / 1024 for line in stream if line.startswith(key + ":"))


def one(path, mode, options):
    import onnxruntime as ort

    settings = ort.SessionOptions()
    settings.intra_op_num_threads = settings.inter_op_num_threads = 1
    settings.log_severity_level = 4
    if "bez-prepack" in options:
        settings.add_session_config_entry("session.disable_prepacking", "1")
    if "bez-optymalizacji" in options:
        settings.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    base = status("VmRSS")
    source = Path(path).read_bytes() if mode == "bajty" else path
    start = time.perf_counter()
    session = ort.InferenceSession(source, settings, providers=["CPUExecutionProvider"])
    seconds = time.perf_counter() - start
    size = Path(path).stat().st_size / 2**20
    print(f"{Path(path).parent.name:<12} {mode:<8} {options:<18} szczyt {(status('VmHWM') - base) / size:4.2f}× "
          f"po {(status('VmRSS') - base) / size:4.2f}×  {seconds:.2f} s")
    del session


if __name__ == "__main__":
    if len(sys.argv) > 2:
        one(*sys.argv[1:])
    else:
        print("Krotności rozmiaru modelu ponad stan po imporcie. W trybie bajty 1× to sam odczytany plik.")
        for folder in ("jedna_128", "tablica_128", "wiele_128", "smol_513"):
            for mode in ("bajty", "ścieżka"):
                for options in ("zwykłe", "bez-prepack", "bez-optymalizacji"):
                    subprocess.run([sys.executable, __file__, f"{sys.argv[1]}/{folder}/p.onnx", mode, options], check=True)
