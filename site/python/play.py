"""Compile only text parsed by AIM. User source is never Python code."""
import json
from pathlib import Path
import onnx_web as onnx
from aim_lang.records.extensions import compile_pair, source_kind
from aim_lang.frames.program import frame_source, plan_source
from aim_lang.core.compiler import compile_source
from aim_lang.frames.compiler import compile_frames
from aim_lang.core.sparse import output_pair


_offers = None


def offer(request):
    global _offers
    from aim_lang.records.offers import Offers
    if _offers is None:
        _offers = Offers(backend="safetensors")
    data = json.loads(request)
    if not isinstance(data, list) or len(data) != 2 or data[0] not in ("form", "ask", "document"):
        raise ValueError("Nieznany rodzaj pytania.")
    kind, payload = data
    if not isinstance(payload, dict if kind=="form" else str):
        raise ValueError("Nieprawidłowe dane oferty.")
    action = {"form": _offers.form, "ask": _offers.ask, "document": _offers.document}[kind]
    return json.dumps(action(payload), ensure_ascii=False)


def compile_project():
    root = Path("/project")
    path = root / "main.aim"
    if path.stat().st_size > 65536:
        raise ValueError("Kod może mieć do 64 KiB.")
    source = path.read_text("utf-8-sig")
    if not source.strip():
        raise ValueError("Wpisz kod programu AIM.")
    warnings = []
    language = source_kind(source)
    if language:
        safe, raw = compile_pair(source, root)
    elif frame_source(path):
        safe, raw = compile_frames(source, root, warnings=warnings)
    elif plan_source(path):
        from aim_lang.planning.planner import parse_plan
        safe, raw = parse_plan(source, root).compile()
    else:
        weights = compile_source(source, base_dir=root, optimize=True, layout="sparse", warnings_out=warnings)
        safe, raw = output_pair(weights)
    if max(len(raw), len(safe)) > 16 * 1024**2:
        raise ValueError("Model przekracza 16 MiB. Użyj kompilatora na komputerze.")
    model = onnx.load_model_from_string(raw)
    meta = {p.key:p.value for p in model.metadata_props}
    def port(t):
        dtype = onnx.types[t.type.tensor_type.elem_type].name
        dims = [d.dim_value if d.HasField("dim_value") else d.dim_param or "?" for d in t.type.tensor_type.shape.dim]
        return dict(name=t.name, type=dtype, shape=dims, flex=bool(dims and isinstance(dims[0],str)))
    Path("/out.onnx").write_bytes(raw)
    Path("/out.safetensors").write_bytes(safe)
    return json.dumps(dict(kind=meta.get("aim.kind", "sequential"), inputs=list(map(port, model.graph.input)),
                           outputs=list(map(port,model.graph.output)), nodes=len(model.graph.node),
                           warnings=[str(w) for w in warnings]))
