"""Spakuj źródła kompilatora i wykonawcy AIM do jednego pliku .pyz."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo


DEMO = ("__init__.py", "manifest.json", "lexicon.json", "features.json", "language.onnx",
        "language.safetensors", "marks.onnx", "marks.safetensors", "notes.onnx")

MODULES = (
    "aim_gguf24.py", "aim_rules24.py", "aim_quant24.py", "aim_archive24.py", "aim_filters24.py", "aim_gguf_cli.py",
    "aim_net.py", "aim_net_build.py", "aim_net_convert.py", "aim_net_verify.py", "aim_net_cli.py",
    "aim_net_discover.py", "aim_net_memory.py",
    "aim_net_multi25.py", "aim_net_external25.py", "aim_net_ops25.py",
    "aim_matrix25.py", "aim_outer25.py",
    "aim_experts25.py", "aim_moe25.py", "aim_shared25.py", "aim_align25.py", "aim_rowdelta25.py", "aim_subspace25.py",
    "aim_facts21.py",
    "aim_dialog21.py",
    "aim_dialog21_js.py",
    "aim_project21.py",
    "aim_project_cli.py",
    "aim_pack21.py",
    "aim_binding22.py",
    "aim_replace221.py",
    "aim_binding_tests221.py",
    "aim_discovery.py",
    "aim_pack221.py",
    "aim_assistant_cli.py",
    "aim_assistant20.py",
    "aim_semantic20.py",
    "aim_refresh20.py",
    "aim_sources_cli.py",
    "aim_sources19.py",
    "aim_sources19_model.py",
    "aim_learn17.py",
    "aim_reader17.py",
    "aim_guard17.py",
    "aim_route17.py",
    "aim_serve16.py",
    "aim_history16.py",
    "aim_http16.py",
    "aim_tool16.py",
    "aim_actions14.py",
    "aim_csv14.py",
    "aim_evolve.py",
    "aim_evolve_model.py",
    "aim_notes15.py",
    "aim_pack_decide.py",
    "aim_schema.py",
    "aim_values.py",
    "aim_measures.py",
    "aim_table14.py",
    "aim_table_ui.py",
    "aim_agreement.py",
    "aim_chat_reader.py",
    "aim_probe.py",
    "aim_device.py",
    "aim_diff13.py",
    "aim_generations.py",
    "aim_generations_chat.py",
    "aim_generations_model.py",
    "aim_wasm.py",
    "aim_pack_seq.py",
    "aim_pack.py",
    "aim_evidence.py",
    "aim_resolve.py",
    "aim_offers.py",
    "aim_chat.py",
    "aim_chat_model.py",
    "aim_memory.py",
    "aim_memory_candidate.py",
    "aim_memory_bundle.py",
    "aim_study.py",
    "aim_bundle.py",
    "aim_cost.py",
    "aim_cost_eval.py",
    "aim_cost_int.py",
    "aim_text.py",
    "aim_text_profile.py",
    "aim_text_cli.py",
    "aim_text_model.py",
    "aim_text_train.py",
    "aim_text_tune.py",
    "aim_text_queue.py",
    "aim_assets.py",
    "aim_studio.py",
    "aim_batch.py",
    "aim_pipeline.py",
    "aim_raster.py",
    "generation.py",
    "generation_model.py",
    "generation_onnx.py",
    "generation_lab.py",
    "aim_extensions.py",
    "aim_records.py",
    "decisions.py",
    "axes.py",
    "axes_onnx.py",
    "aim_why.py",
    "onnx_safety.py",
    "recognition.py",
    "recognition_graph.py",
    "recognition_runtime.py",
    "recognition_report.py",
    "program_tests.py", "planner.py", "planner_graph.py", "planner_graph_onnx.py", "planner_training.py",
    "LICENSE", "frame_io.py", "frame_ir.py", "frame_compiler.py", "frame_onnx.py",
    "aim.py", "compiler.py", "integers.py", "memory.py", "model_onnx.py",
    "models.py", "network.py", "onnx_export.py", "optimizer.py", "runtime.py",
    "syntax.py", "training.py", "sparse.py", "streaming.py", "contracts.py",
    "evaluation.py", "replacement.py", "audit.py", "onnx_learning.py", "tuning.py", "promotion.py", "profiling.py",
)

# Uruchom oryginalny punkt wejścia, łącznie z ustawieniami UTF-8 dla obu strumieni.
ENTRYPOINT = '''from runpy import run_module

if __name__ == "__main__":
    run_module("aim", run_name="__main__")
'''


def build(output: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        archive = Path(temp) / "aim.pyz"
        with ZipFile(archive, "w") as package:
            for name in ("__main__.py", *MODULES):
                source = ENTRYPOINT if name == "__main__.py" else (root / name).read_text("utf-8")
                # ZipInfo domyślnie ustawia stałą datę 1980-01-01 i zapis bez kompresji.
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                package.writestr(entry, source)
            for name in ("__init__.py", "biblioteka.py", "mentor.py", "uczen.py", "qwen_local.py", "zrodla.py", "uczen.aim"):
                entry = ZipInfo("aim_library/" + name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                package.writestr(entry, (root / "demos/biblioteka18" / name).read_text("utf-8"))
            for name in DEMO:
                entry = ZipInfo("aim_demo/" + name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                package.writestr(entry, (root / "examples/text9/model" / name).read_bytes())
        archive.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist/aim.pyz"))
    args = parser.parse_args()
    try:
        build(args.output)
    except OSError as error:
        parser.exit(1, f"package_aim: {error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
