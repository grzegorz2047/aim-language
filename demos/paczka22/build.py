"""Sprawdź 120 wersji źródeł w CLI i zbuduj samodzielny HTML z Wasm."""
import argparse
import base64
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.assistant.binding import main, models
from aim_lang.records.extensions import compile_pair, FORMATS
from aim_lang.tools.wasm import compile_plan
from demos.paczka22.scenarios import DAY, scenario, TITLES


def check(ok, message):
    if not ok:
        raise ValueError(message)


def collect():
    """Publiczny zestaw ćwiczeń. Zawiera wyłącznie dowody, które wolno pokazać."""
    digest = None
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i in range(30):
            for variant in range(4):
                expected = scenario(folder, i, variant)
                if i == 0 and variant == 0:
                    for p in folder.iterdir():
                        check((HERE / p.name).read_bytes() == p.read_bytes(), f"Niezgodny przykład {p.name}.")
                with redirect_stdout(io.StringIO()) as stream:
                    status = main([str(folder / "binding.json"), "--json", "--today", DAY,
                                   "--set", "przyjazd=" + expected["arrival"]])
                check(status == 0, f"Błąd CLI w próbie {i+1}/{variant}.")
                result = json.loads(stream.getvalue())
                check(result["day"] == result["today"] == DAY and result["simulated_today"],
                      "Niewłaściwe daty symulacji.")
                evidence = {}
                for name, proof in result["evidence"].items():
                    if proof["origin"] == "user":
                        continue
                    evidence[name] = []
                    for claim in proof["claims"]:
                        raw = (folder / (claim["source_id"] + ".csv")).read_bytes()
                        start, end = claim["span"]
                        check(sha256(raw).hexdigest() == claim["source_sha256"]
                              and raw[start:end].decode() == claim["quote"], "Niezgodny dowód.")
                        evidence[name].append({k: claim[k] for k in
                                              ("source_id", "claim_id", "source_sha256", "quote")})
                ids = sorted(c["claim_id"] for claims in evidence.values() for c in claims)
                actual = {k: result[k] for k in ("decision", "reason", "output")}
                actual.update(claims=ids, arrival=expected["arrival"])
                check(actual == expected, f"Próba {i+1}/{variant} · {actual} zamiast {expected}.")
                if result["output"] is not None:
                    digest = digest or result["models"]
                    check(result["models"] == digest, "Wagi zmieniły się podczas próby.")
                yield dict(arrival=expected["arrival"], decision=result["decision"], reason=result["reason"],
                           field=result["field"],
                           fields={k: v for k, v in result["fields"].items() if k != "przyjazd"},
                           evidence=evidence, manifest=result["manifest_sha256"])


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


def build(path):
    cases = list(collect())
    source = (HERE / "odbior.aim").read_text("utf8")
    model = models(source)[0]
    wasm, meta = compile_plan(model.plan, model.networks)
    weights = {ext: b64(raw) for ext, raw in zip(FORMATS, compile_pair(source))}
    data = dict(meta, wasm=b64(wasm), weights=weights, cases=cases, source=source,
                titles=TITLES, day=DAY, today=DAY, zone="Europe/Warsaw")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (HERE / "index.html").read_text("utf8").replace("__DATA__", payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(html.encode())
    print(f"{path} · 30/30 zestawów CLI, ONNX i SafeTensors. Uruchom check.cjs dla Wasm.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
