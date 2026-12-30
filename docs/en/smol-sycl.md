# Opt-in SmolLM2 generation on SYCL

[Polski](../smol-sycl.md)

Use [sycl_smol.py](../../tools/qwen4/sycl_smol.py) to complete text locally with SmolLM2-135M-Instruct. The experimental command performs greedy decoding without a chat template. AIM continues to use ONNX by default.

## Upgrading to Dev6.71

**Choose a new output directory for `WORK` and run both `build` and `prepare` again from the same checkout.** The program rejects old DLLs, `smol-sycl-1` weights and mixed versions. It leaves existing files untouched. The `--unverified-build` option cannot migrate an old build.

During generation the GPU holds one vocabulary table in AIM A format. Prompt processing and subsequent decoding read token embeddings from this table. The output head scores possible next tokens directly from the same packed 8 × 64 tiles. The DLL contains only variant b from Dev6.70. No new option is needed. The `generate` command never materializes the full dense vocabulary table in system or GPU memory.

## Prerequisites

* 64-bit Windows, Intel Arc 130V (8 GB), Windows driver 32.0.101.8860, identified by SYCL as 1.15.38308. The program refuses other devices and drivers and shows an example of the original ONNX command.
* Local DPC++ 7.2.1, Visual Studio 2022 with x64 C++ tools and the Windows SDK. The test used MSVC 14.44.35207 and SDK 10.0.26100.0. [sycl_build.py](../../tools/qwen4/sycl_build.py) pins the four runtime libraries from the compiler's `bin` directory.
* 64-bit Python. Preparation uses NumPy, ONNX and safetensors. Generation requires NumPy and tokenizers. The GPU check used Python 3.14, NumPy 2.5.5 and tokenizers 0.22.1. Only the optional comparison and original command require ONNX Runtime DirectML 1.24.4. The tool does not install dependencies or download files.
* The original local FP32 `model.onnx`, SHA-256 `1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71`, and its `tokenizer.json`, SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`.

## Three commands

Open the **x64 Native Tools Command Prompt for VS 2022** at the repository root and select your Python environment. Replace the sample paths with those on your computer. Choose a new directory for `WORK`. Check the exit status of each command before continuing.

**Verified build.** By default the program requires the DLL digest that passed all 109 GPU cases. The flags `-ffile-prefix-map=<source directory>=.` and `-Xlinker /Brepro` remove the source directory and timestamp as sources of variation. The manifest uses the placeholder `<source>` for the local directory. A different compiler, MSVC or SDK version can still change the digest.

The destination directory and DLL filename can contain Polish characters. The compiler uses a temporary directory with an ASCII path. The program first tries the output directory, then the system temporary directory. If neither provides a writable ASCII path, set `TMP` and `TEMP` to an existing writable directory with an ASCII path.

For generation, leave `UR_ADAPTERS_FORCE_LOAD`, `UR_ADAPTERS_SEARCH_PATH` and `UR_ENABLE_LAYERS` unset. They could change the driver or add extra layers. If the check refuses the environment, use a clean shell.

~~~bat
set "BIN=E:\dpcpp\bin"
set "SRC=E:\models\SmolLM2-135M-Instruct"
set "MODEL=%SRC%\onnx\model.onnx"
set "WORK=E:\smol-run-v2"
set "DLL=%WORK%\smol.dll"
set "W=%WORK%\weights"
set "CLI=tools\qwen4\sycl_smol.py"

python "%CLI%" build --dll "%DLL%" --runtime-dir "%BIN%"
python "%CLI%" prepare --model "%MODEL%" --tokenizer "%SRC%\tokenizer.json" --weights "%W%"
python "%CLI%" generate --dll "%DLL%" --runtime-dir "%BIN%" --weights "%W%" --prompt "The river flows" --steps 32
~~~

1. `build` writes the DLL and a sibling `smol.dll.json` in the `smol-sycl-build-v2` format with the compiler version, flags, and digests for the sources, binary and four runtimes. Keep the sources in the repository and the manifest beside the DLL. The flags `-ffp-contract=off -fno-fast-math` preserve FP32 behavior.
2. `prepare` reads the original ONNX without creating a runtime session. The same encoder packs the 210 matrices into `tiles.aiproj` and the vocabulary table into `extra.bin` after the scales and RoPE table. Preparation uses temporary arrays in RAM. The program checks the weight and tokenizer digests against constants in [sycl_prepare.py](../../tools/qwen4/sycl_prepare.py) before publishing the directory with its `smol-sycl-2` file `manifest.json`.
3. `generate` uploads the checked weights in chunks. Before returning any completions it runs a three-step ONNX reference check for every batch width needed. The current policy uses 8 for prompts of 1–32 tokens and 16 for longer prompts. The `down` projection uses 1, 16, 8, 2 and 1 reduction chains for lengths 1, 2–4, 5–16, 17–32 and 33–256 respectively. The batch threshold is an experimental choice. Its optimality across input lengths has not been measured.

For a trusted local build with a different digest, you may explicitly pass `--unverified-build`. The warning on stderr and the `unverified-build` status in the report indicate that the DLL has not passed the full audit. Manifest, file, environment, device and reference checks remain mandatory.

## Multiple prompts and comparison

~~~bat
python "%CLI%" generate --dll "%DLL%" --runtime-dir "%BIN%" --weights "%W%" --prompt "The river flows" --prompt "W małym ogrodzie za domem rosną" --steps 32 --check-original --model "%MODEL%" --report "%WORK%\answers.json"
~~~

Each `--prompt` starts with an empty KV cache. Use nonempty prompts and 1–64 steps (default 32). Input token count + steps − 1 must be at most 256. Oversized requests fail without truncation. All steps run, and the visible text stops just before the first EOS. The mode and diagnostics go to stderr, completions to stdout. Use a new report filename. Reports include prompt IDs and completions, so protect them as you would the original prompts.

`--check-original --model` runs DirectML in a separate process after the SYCL model has closed. For every prompt it compares the independently tokenized input, generated tokens and last-position logit digests at each step. The worker has 120 seconds for all prompts combined. A timeout, worker error or mismatch withholds every completion and the output report. Omit both arguments for ordinary use.

## Return to original ONNX

~~~bat
python tools\qwen4\generate_smol.py --model "%MODEL%" --tokenizer "%SRC%\tokenizer.json" --prompt "The river flows" --steps 32
~~~

This command requires at least two steps. There is no AIM configuration to restore.

## Dev6.71 · Packed vocabulary library

Two builds from different source directories to separate output directories produced identical DLLs (862,720 bytes) and identical `smol.dll.json` files.

| File or payload | SHA-256 |
|---|---|
| `smol.dll` | `7a54dfabe0bff15c887557a15894dae63b297d4bb7b07cfa9384ae2ff17aa667` |
| `weights/manifest.json` | `41cb97b2cfe796e6aecc6c4ca53ea4cd791ab2dfb8418f2e83e516997e0bdffc` |
| AIM A vocabulary table in `extra.bin` (43,208,960 bytes) | `0f0977c90910a970c39cf7923030aad0ab242ee81961aec01b880e95a44c1c27` |

In an independent check on this laptop, the one-time Dev6.71 `prepare` command peaked at about 851 MiB of process memory. The encoder uses temporary arrays in RAM and builds the package without loading the DLL. Generation keeps one packed vocabulary table on the GPU. The audit function `tied_columns` reads up to 256 columns at a time. The `generate` command never calls it.

The 30 December 2026 trial on the Intel Arc 130V used the `7a54dfab…` DLL above and the `smol-sycl-2` package.

* All 49,152 columns read on the GPU matched the dense reference bit for bit. All 109 cases (5,939 steps) matched recorded ONNX DirectML results exactly for tokens, full prompt logits, per-step logits and active KV at every step. The audit process peaked at 679.55 MiB.
* For inputs of 17, 8 and 201 tokens, `generate --check-original` matched input IDs, generated tokens and last-position logits from a separate ONNX process. Ordinary `generate` on inputs of 32, 200 and 10 tokens without ONNX peaked at **600.02 MiB**, below the 700 MiB limit. Both commands ran 56 steps per prompt without `--unverified-build`.
* Two warm-up pairs preceded six alternating pairs of fresh processes against the previous DLL `fe3cf24d…` identified below. The lowest peak for the previous version was 648.05 MiB. The highest peak for this version was 637.07 MiB. The **10.98 MiB** gap exceeded the required 10 MiB. These peaks cover the full process lifetime including verification buffers.
* In this trial, generation met the preset threshold of 97% of the previous library’s throughput for both input lengths (32 and 200 tokens). The comparison used the geometric mean of throughput ratios over the 55 tokens after the first. CPU load exceeded 40% in three windows. The paired protocol recorded CPU load for information and included all six pairs.

This DLL has no throughput series against ONNX. Peak process working set and shared GPU memory can overlap. Do not add them.

## Archive · Series 6.62 with the dense vocabulary table

The following measurements apply only to the earlier DLL with SHA-256 `fe3cf24d280d4e9b0690238ab8982989c95733879f1bd33993b4ce1ee6d59e01`. One series on a single Intel Arc 130V laptop compared it with two ONNX DirectML controls. Each response used 56 steps. The table shows geometric means for the warmed-up model and the highest process peaks across 12 valid triplets.

| Measurement | Input tokens | ONNX DirectML | SYCL with dense vocabulary table |
|---|---:|---:|---:|
| Tokens per second after the first token | 32 | 100.05 and 99.40 | 133.48 |
| Tokens per second after the first token | 200 | 98.82 and 99.39 | 129.87 |
| Time to first token | 32 | 23.93 and 24.34 ms | 18.38 ms |
| Time to first token | 200 | 101.69 and 95.91 ms | 56.00 ms |
| Peak process working set | both | 1,286.21 and 1,285.43 MiB | 649.30 MiB |

Each triplet used three fresh processes. One of 13 attempts was excluded for CPU load (42.86% against a 40% limit). The series passed under v3 and was inconclusive under v2. DirectML read logits for all input positions and SYCL read only the last row. Timings exclude process launch and weight loading. Peak memory includes both loading and verification buffers.

## Tests without a GPU

Run the GPU-free tests from the repository root.

~~~bat
python -W error -m unittest discover -s tests -p "test_sycl*.py"
~~~
