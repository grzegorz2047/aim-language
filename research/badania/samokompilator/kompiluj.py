"""Kompiluje plik .aim samymi wagami kompilator.onnx, bez kompilatora AIM w Pythonie.
Użycie: python kompiluj.py program.aim wynik.safetensors"""
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from safetensors.numpy import load

source, target = Path(sys.argv[1]), Path(sys.argv[2])
program = source.read_bytes()
if not program.isascii():  # bajt 128 w źródle uruchomiłby zapis dwa razy
    sys.exit("Źródło może zawierać tylko znaki ASCII.")
model = ort.InferenceSession(str(Path(__file__).with_name("kompilator.onnx")), providers=["CPUExecutionProvider"])
# Bajt 128 kończy źródło. Model kopiuje go do zapisu liczby 1,0.
data = np.frombuffer(program+b"\x80", dtype=np.uint8)
out = dict(zip((x.name for x in model.get_outputs()), model.run(None, {"input": data})))
result = out["output"].tobytes()
if int(out.get("status", 0)) or result.startswith(b"BLAD"):
    sys.exit(result.decode() or "Błąd wykonania modelu")
load(result)  # odrzuć niepełny lub uszkodzony plik przed zapisem
with target.open("xb") as file:
    file.write(result)
print(f"{target} ({len(result)} B)")
