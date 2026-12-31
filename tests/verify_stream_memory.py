from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aim_lang.core.compiler import compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.profiling import peak_bytes
from aim_lang.core.streaming import Stream


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Measure a stream without accumulating the output.")
    parser.add_argument("format", choices=("safetensors", "onnx"))
    parser.add_argument("chunks", type=int)
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("Podaj liczbę porcji większą od zera.")
    weights = compile_source("for b in input { print b }", optimize=True)
    if args.format == "onnx":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        graph = export_onnx(weights, stream=True)
        s = Stream(ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"]))
    else:
        from safetensors.numpy import load
        from aim_lang.core.sparse import save_program
        s = Stream(load(save_program(weights)))
    block = bytes(range(64))
    start = time.perf_counter()
    for _ in range(args.chunks):
        if s.feed(block) != block:
            raise RuntimeError("Program zmienił bajty.")
    if s.feed(final=True) or not s.halted:
        raise RuntimeError("Błędny koniec strumienia.")
    print(args.format, args.chunks * len(block), peak_bytes(), round(time.perf_counter() - start, 4))


if __name__ == "__main__":
    main()
