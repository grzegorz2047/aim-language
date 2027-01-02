import hashlib, importlib.util, json, sys
from collections import Counter
import onnx
spec = importlib.util.spec_from_file_location("ocena2", sys.argv[1]); o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)
out = {}
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    data = open(path, "rb").read()
    m = onnx.load(path, load_external_data=False)
    refs, named, rows, single = o.references(m)
    refs_u, named_u, rows_u, single_u = o.references(m, unfused=True)
    split = sum(1 for _, _, role, _ in rows_u if role == "norma")
    out[name] = {
        "sha256": hashlib.sha256(data).hexdigest(), "bajty": len(data),
        "producer": f"{m.producer_name} {m.producer_version}".strip(),
        "opset": sorted((x.domain or "ai.onnx", x.version) for x in m.opset_import),
        "węzły": len(m.graph.node),
        "operatory": dict(Counter((n.domain + ":" if n.domain else "") + n.op_type for n in m.graph.node).most_common()),
        "nazwane_węzły": round(named, 3), "do_oceny": named >= 0.9,
        "rozbite_węzły_Skip": split,
        "rodzaje": {r: {"egzemplarze": len(v), "węzły": sorted(len(x) for x in v)} for r, v in sorted(refs.items())},
        "pominięte_warstwy": single,
    }
print(json.dumps(out, ensure_ascii=False, indent=1))
