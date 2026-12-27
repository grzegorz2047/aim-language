"""Stateful execution of AIM programs with an explicit end-of-input signal."""
from pathlib import Path
import shutil
import tempfile

import numpy as np

from runtime import prepare_cell, run_chunk, steps_per_token, _check_status


class Stream:
    """One logical stream, backed by tensors or an ONNX Runtime session."""

    def __init__(self, model):
        if isinstance(model, dict):
            self.session = None
            self.cell = prepare_cell(model)
            self.initial = self.cell[0]
            self.budget = steps_per_token(model)
            self.checked = "steps_per_token" in model
            self.width = self.initial.size
        else:
            self.session = model
            ports = {entry.name for entry in model.get_inputs()}
            outputs = {entry.name: entry for entry in model.get_outputs()}
            if (ports != {"input", "state", "final"} or
                    outputs.keys() != {"output", "status", "state_out", "halted"}):
                raise ValueError("ONNX wymaga kompilacji z opcją --stream.")
            self.initial = np.empty(0, dtype=np.float32)
            self.width, = outputs["state_out"].shape
        self.reset()

    @classmethod
    def open(cls, path):
        path = Path(path)
        if path.suffix.lower() == ".onnx":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            try:
                session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            except Exception as error:
                raise ValueError(f"Błąd ładowania strumieniowego ONNX: {error}") from error
            return cls(session)
        if path.suffix.lower() == ".safetensors":
            from safetensors import SafetensorError
            from safetensors.numpy import load
            try:
                return cls(load(path.read_bytes()))
            except SafetensorError as error:
                raise ValueError(f"Błędne wagi: {error}") from error
        raise ValueError("Oczekiwano pliku .onnx lub .safetensors.")

    def reset(self):
        self._state = self.initial.copy()
        self.halted = False
        self.failed = False

    def feed(self, data=b"", *, final=False):
        if self.failed:
            raise ValueError("Strumień po błędzie wymaga reset().")
        if self.halted:
            return b""
        if not isinstance(data, bytes) or type(final) is not bool:
            raise ValueError("Podaj bajty i znacznik final typu bool.")
        try:
            if self.session is None:
                result, state, done = run_chunk(self.cell, self._state, data, final,
                                                self.budget, self.checked)
            else:
                feeds = {"input": np.frombuffer(data, np.uint8), "state": self._state,
                         "final": np.array(final, np.bool_)}
                try:
                    output, status, state, stop = self.session.run(
                        ["output", "status", "state_out", "halted"], feeds)
                except Exception as error:
                    raise ValueError(f"Błąd wykonania ONNX: {error}") from error
                _check_status(status.item())
                result, done = output.tobytes(), bool(stop.item())
            if (state.shape != (self.width,) or state.dtype != np.float32
                    or not np.isfinite(state).all()):
                raise ValueError("Model zwrócił uszkodzony stan.")
            if final and not done:
                raise ValueError("Koniec danych bez sygnału STOP.")
        except (ValueError, IndexError, OverflowError):
            self.failed = True
            raise
        self._state = state
        self.halted = done
        return result


def run_stream(path, source, output, size=64, *, live=False):
    """Atomic by default. Bound memory by writing uncommitted output to disk."""
    if not 1 <= size <= 1048576:
        raise ValueError("Rozmiar porcji musi należeć do zakresu 1…1048576.")
    stream = Stream.open(path)

    def transfer(sink):
        read = getattr(source, "read1", source.read)
        while not stream.halted:
            chunk = read(size)
            result = stream.feed(chunk, final=not chunk)
            if result:
                sink.write(result)
                if live:
                    sink.flush()

    if live:
        transfer(output)
    else:
        with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as buffer:
            transfer(buffer)
            buffer.seek(0)
            shutil.copyfileobj(buffer, output)
