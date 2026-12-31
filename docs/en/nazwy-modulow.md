# New module names

Up to version 25.0.1 the Python modules of AIM lay in the root folder. Now they are in `aim_lang`, and the old names no longer work. The `aim` command, `python aim.py`, file formats and saved projects stay the same.

If you import AIM in your own script, change the name. For example, `from aim_extensions import compile_pair` is now:

```python
from aim_lang.records.extensions import compile_pair
```

Instead of `python -m aim_text` use `python aim.py text` or, after installation, `aim text`.

| Old name | New name |
|---|---|
| `aim_assistant20` | `aim_lang.assistant.core` |
| `aim_assistant_cli` | `aim_lang.assistant.cli` |
| `aim_binding22` | `aim_lang.assistant.binding` |
| `aim_binding_tests221` | `aim_lang.assistant.binding_tests` |
| `aim_dialog21` | `aim_lang.assistant.dialog` |
| `aim_dialog21_js` | `aim_lang.assistant.dialog_js` |
| `aim_discovery` | `aim_lang.assistant.discovery` |
| `aim_facts21` | `aim_lang.assistant.facts` |
| `aim_pack21` | `aim_lang.assistant.pack` |
| `aim_pack221` | `aim_lang.assistant.binding_pack` |
| `aim_project21` | `aim_lang.assistant.project` |
| `aim_project_cli` | `aim_lang.assistant.project_cli` |
| `aim_refresh20` | `aim_lang.assistant.refresh` |
| `aim_replace221` | `aim_lang.assistant.replace` |
| `aim_semantic20` | `aim_lang.assistant.semantic` |
| `aim_sources19` | `aim_lang.assistant.sources` |
| `aim_sources19_model` | `aim_lang.assistant.sources_model` |
| `aim_sources_cli` | `aim_lang.assistant.sources_cli` |
| `aim_chat` | `aim_lang.chat.session` |
| `aim_chat_model` | `aim_lang.chat.model` |
| `aim_chat_reader` | `aim_lang.chat.reader` |
| `aim_memory` | `aim_lang.chat.memory` |
| `aim_memory_bundle` | `aim_lang.chat.bundle` |
| `aim_memory_candidate` | `aim_lang.chat.candidate` |
| `aim_study` | `aim_lang.chat.study` |
| `aim_bundle` | `aim_lang.core.bundle` |
| `aim_device` | `aim_lang.core.device` |
| `audit` | `aim_lang.core.audit` |
| `compiler` | `aim_lang.core.compiler` |
| `contracts` | `aim_lang.core.contracts` |
| `evaluation` | `aim_lang.core.evaluation` |
| `integers` | `aim_lang.core.integers` |
| `memory` | `aim_lang.core.memory` |
| `model_onnx` | `aim_lang.core.model_onnx` |
| `models` | `aim_lang.core.models` |
| `network` | `aim_lang.core.network` |
| `onnx_export` | `aim_lang.core.onnx_export` |
| `onnx_learning` | `aim_lang.core.onnx_learning` |
| `onnx_safety` | `aim_lang.core.onnx_safety` |
| `optimizer` | `aim_lang.core.optimizer` |
| `profiling` | `aim_lang.core.profiling` |
| `program_tests` | `aim_lang.core.program_tests` |
| `promotion` | `aim_lang.core.promotion` |
| `replacement` | `aim_lang.core.replacement` |
| `runtime` | `aim_lang.core.runtime` |
| `sparse` | `aim_lang.core.sparse` |
| `streaming` | `aim_lang.core.streaming` |
| `syntax` | `aim_lang.core.syntax` |
| `training` | `aim_lang.core.training` |
| `tuning` | `aim_lang.core.tuning` |
| `frame_compiler` | `aim_lang.frames.compiler` |
| `frame_io` | `aim_lang.frames.program` |
| `frame_ir` | `aim_lang.frames.ir` |
| `frame_onnx` | `aim_lang.frames.onnx_graph` |
| `generation` | `aim_lang.generation.program` |
| `generation_lab` | `aim_lang.generation.lab` |
| `generation_model` | `aim_lang.generation.model` |
| `generation_onnx` | `aim_lang.generation.onnx_graph` |
| `aim_diff13` | `aim_lang.learn.diff` |
| `aim_evolve` | `aim_lang.learn.evolve` |
| `aim_evolve_model` | `aim_lang.learn.evolve_model` |
| `aim_generations` | `aim_lang.learn.generations` |
| `aim_generations_chat` | `aim_lang.learn.generations_chat` |
| `aim_generations_model` | `aim_lang.learn.generations_model` |
| `aim_guard17` | `aim_lang.learn.guard` |
| `aim_learn17` | `aim_lang.learn.project` |
| `aim_notes15` | `aim_lang.learn.notes` |
| `aim_reader17` | `aim_lang.learn.reader` |
| `aim_route17` | `aim_lang.learn.route` |
| `aim_matrix25` | `aim_lang.net.matrix` |
| `aim_net` | `aim_lang.net.syntax` |
| `aim_net_build` | `aim_lang.net.build` |
| `aim_net_cli` | `aim_lang.net.cli` |
| `aim_net_convert` | `aim_lang.net.convert` |
| `aim_net_discover` | `aim_lang.net.discover` |
| `aim_net_external25` | `aim_lang.net.external` |
| `aim_net_import` | `aim_lang.net.modules` |
| `aim_net_memory` | `aim_lang.net.memory` |
| `aim_net_multi25` | `aim_lang.net.multi` |
| `aim_net_ops25` | `aim_lang.net.ops` |
| `aim_net_verify` | `aim_lang.net.verify` |
| `aim_outer25` | `aim_lang.net.outer` |
| `planner` | `aim_lang.planning.planner` |
| `planner_graph` | `aim_lang.planning.graph` |
| `planner_graph_onnx` | `aim_lang.planning.graph_onnx` |
| `planner_training` | `aim_lang.planning.training` |
| `recognition` | `aim_lang.recognition.program` |
| `recognition_graph` | `aim_lang.recognition.graph` |
| `recognition_report` | `aim_lang.recognition.report` |
| `recognition_runtime` | `aim_lang.recognition.runtime` |
| `aim_agreement` | `aim_lang.records.agreement` |
| `aim_batch` | `aim_lang.records.batch` |
| `aim_evidence` | `aim_lang.records.evidence` |
| `aim_extensions` | `aim_lang.records.extensions` |
| `aim_measures` | `aim_lang.records.measures` |
| `aim_offers` | `aim_lang.records.offers` |
| `aim_pipeline` | `aim_lang.records.pipeline` |
| `aim_probe` | `aim_lang.records.probe` |
| `aim_raster` | `aim_lang.records.raster` |
| `aim_records` | `aim_lang.records.source` |
| `aim_resolve` | `aim_lang.records.resolve` |
| `aim_schema` | `aim_lang.records.schema` |
| `aim_values` | `aim_lang.records.values` |
| `aim_why` | `aim_lang.records.why` |
| `axes` | `aim_lang.records.axes` |
| `axes_onnx` | `aim_lang.records.axes_onnx` |
| `decisions` | `aim_lang.records.decisions` |
| `aim_assets` | `aim_lang.text.assets` |
| `aim_studio` | `aim_lang.text.studio` |
| `aim_text` | `aim_lang.text.editor` |
| `aim_text_cli` | `aim_lang.text.cli` |
| `aim_text_model` | `aim_lang.text.model` |
| `aim_text_profile` | `aim_lang.text.profile` |
| `aim_text_queue` | `aim_lang.text.queue` |
| `aim_text_train` | `aim_lang.text.train` |
| `aim_text_tune` | `aim_lang.text.tune` |
| `aim_actions14` | `aim_lang.tools.actions` |
| `aim_cost` | `aim_lang.tools.cost` |
| `aim_cost_eval` | `aim_lang.tools.cost_eval` |
| `aim_cost_int` | `aim_lang.tools.cost_int` |
| `aim_csv14` | `aim_lang.tools.csv_lookup` |
| `aim_history16` | `aim_lang.tools.history` |
| `aim_http16` | `aim_lang.tools.transport` |
| `aim_pack` | `aim_lang.tools.page` |
| `aim_pack_decide` | `aim_lang.tools.page_decide` |
| `aim_pack_seq` | `aim_lang.tools.page_sequence` |
| `aim_serve16` | `aim_lang.tools.serve` |
| `aim_table14` | `aim_lang.tools.table` |
| `aim_table_ui` | `aim_lang.tools.table_page` |
| `aim_tool16` | `aim_lang.tools.tool` |
| `aim_wasm` | `aim_lang.tools.wasm` |
| `aim_archive24` | `aim_lang.weights.archive` |
| `aim_filters24` | `aim_lang.weights.filters` |
| `aim_gguf24` | `aim_lang.weights.gguf` |
| `aim_gguf_cli` | `aim_lang.weights.cli` |
| `aim_quant24` | `aim_lang.weights.quant` |
| `aim_rules24` | `aim_lang.weights.rules` |
| `aim_align25` | `tools.qwen4.align` |
| `aim_experts25` | `tools.qwen4.experts` |
| `aim_moe25` | `tools.qwen4.moe` |
| `aim_rowdelta25` | `tools.qwen4.rowdelta` |
| `aim_shared25` | `tools.qwen4.shared` |
| `aim_subspace25` | `tools.qwen4.subspace` |

## Frozen trials

Some demos record checksums of their code from the day of the trial. In these files only module names and paths changed. `tests/test_frozen_names.py` turns the new names back into the old ones and checks that the result still has the original checksum. The original files are in the tag `v25.0.1`.
