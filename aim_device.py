"""Per-run ONNX provider selection. Never relabel a CPU-only session as GPU."""
from collections import Counter
from contextvars import ContextVar
import sys

DEVICE = ContextVar("aim_device", default="cpu")
PROVIDERS = {"cuda":"CUDAExecutionProvider", "directml":"DmlExecutionProvider"}
CHOICES = ("cpu", "gpu", *PROVIDERS)


def available():
    import onnxruntime as rt
    installed = rt.get_available_providers()
    return ["cpu"] + [name for name, provider in PROVIDERS.items() if provider in installed]


def select(device, path):
    if device == "cpu":
        return device
    if path.suffix.lower() != ".onnx":
        raise ValueError("GPU wymaga pliku .onnx. Dla SafeTensors wybierz --device cpu.")
    candidates = available()[1:]
    if device == "gpu" and candidates:
        device = candidates[0]
    if device not in candidates:
        raise ValueError(f"Brak wykonawcy {device}. Sprawdź aim devices lub wybierz --device cpu.")
    return device


def session(rt, graph, opts, **kwargs):
    device = DEVICE.get()
    if device == "cpu":
        return rt.InferenceSession(graph, opts, providers=["CPUExecutionProvider"], **kwargs)
    provider = PROVIDERS[device]
    try:
        if device == "directml":
            opts.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL
            opts.enable_mem_pattern = False
        opts.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
        sess = rt.InferenceSession(graph, opts, providers=[provider, "CPUExecutionProvider"], **kwargs)
        sess.disable_fallback()
        if provider not in sess.get_providers():
            raise ValueError(f"Nie uruchomiono {provider}.")
        if not hasattr(sess, "get_provider_graph_assignment_info"):
            raise ValueError("Wymagany ONNX Runtime z raportem przydziału węzłów.")
        counts = Counter()
        for subgraph in sess.get_provider_graph_assignment_info():
            counts[subgraph.ep_name] += len(subgraph.get_nodes())
        if not counts[provider]:
            raise ValueError(f"Ten model nie otrzymał żadnego węzła na {provider}.")
    except Exception as exc:
        raise ValueError(f"Nie można użyć GPU. {exc} Możesz wybrać --device cpu.") from exc
    print(f"AIM • {provider} • przydzielone węzły GPU {counts[provider]}, CPU {counts['CPUExecutionProvider']}",
          file=sys.stderr)
    return sess
