# Opt-in SmolLM2 generation on SYCL

[Polski](../smol-sycl.md)

Use [sycl_smol.py](../../tools/qwen4/sycl_smol.py) to complete text locally with SmolLM2-135M-Instruct. The experimental command performs greedy decoding without a chat template. AIM continues to use ONNX by default.

## Prerequisites

* 64-bit Windows, Intel Arc 130V (8 GB), Windows driver 32.0.101.8860, identified by SYCL as 1.15.38308. The program refuses other devices and drivers and shows an example of the original ONNX command.
* Local DPC++ 7.2.1, Visual Studio 2022 with x64 C++ tools and the Windows SDK. The test used MSVC 14.44.35207 and SDK 10.0.26100.0. [sycl_build.py](../../tools/qwen4/sycl_build.py) pins the four runtime libraries from the compiler's `bin` directory.
* 64-bit Python. Preparation uses NumPy, ONNX and safetensors. Generation requires NumPy and tokenizers. The GPU check used Python 3.14, NumPy 2.5.5 and tokenizers 0.22.1. Only the optional comparison and original command require ONNX Runtime DirectML 1.24.4. The tool does not install dependencies or download files.
* The original local FP32 `model.onnx`, SHA-256 `1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71`, and its `tokenizer.json`, SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`.

## Three commands

Open the **x64 Native Tools Command Prompt for VS 2022** at the repository root and select your Python environment. Replace the sample paths with those on your computer. Choose a new directory for `WORK`. Check the exit status of each command before continuing.

**Verified build.** By default the program requires the DLL digest that passed all 109 GPU cases. The flags `-ffile-prefix-map=<source directory>=.` and `-Xlinker /Brepro` remove the source directory and timestamp as sources of variation. The manifest uses the placeholder `<source>` for the local directory. Building in two different locations produced identical files. A different compiler, MSVC or SDK version can still change the digest.

The destination directory and DLL filename can contain Polish characters. The compiler uses a temporary directory with an ASCII path. The program first tries the output directory, then the system temporary directory. If neither provides a writable ASCII path, set `TMP` and `TEMP` to an existing writable directory with an ASCII path.

For generation, leave `UR_ADAPTERS_FORCE_LOAD`, `UR_ADAPTERS_SEARCH_PATH` and `UR_ENABLE_LAYERS` unset. They could change the driver or add extra layers. If the check refuses the environment, use a clean shell.

~~~bat
set "BIN=E:\dpcpp\bin"
set "SRC=E:\models\SmolLM2-135M-Instruct"
set "MODEL=%SRC%\onnx\model.onnx"
set "WORK=E:\smol-run"
set "DLL=%WORK%\smol.dll"
set "W=%WORK%\weights"
set "CLI=tools\qwen4\sycl_smol.py"

python "%CLI%" build --dll "%DLL%" --runtime-dir "%BIN%"
python "%CLI%" prepare --model "%MODEL%" --tokenizer "%SRC%\tokenizer.json" --weights "%W%"
python "%CLI%" generate --dll "%DLL%" --runtime-dir "%BIN%" --weights "%W%" --prompt "The river flows" --steps 32
~~~

1. `build` writes the DLL and a sibling `smol.dll.json` with the compiler version, flags, and digests for the sources, binary and four runtimes. Keep the sources in the repository and the manifest beside the DLL. The flags `-ffp-contract=off -fno-fast-math` preserve FP32 behavior.
2. `prepare` reads the original ONNX without creating a runtime session. It writes `tiles.aiproj`, `extra.bin`, the tokenizer and a manifest to a temporary directory, verifies the digests and publishes the completed directory in one step. Existing destinations are refused.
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

## Current library results

Two `build` commands using different source and output directories, including an output path with a Polish character, produced byte-identical DLLs of 827,904 bytes and matching manifests. The SHA-256 digest is `fe3cf24d280d4e9b0690238ab8982989c95733879f1bd33993b4ce1ee6d59e01`. Both DLLs were checked for private paths and the account name.

* All 109 cases (5,939 predictions) matched ONNX for tokens, last-position logits, active KV at every step and all prefill logits. The audit process peaked at 606.88 MiB.
* One `--check-original` invocation verified three prompts of 17, 8 and 201 tokens using the default DLL check and both batch widths. The longest prompt used exactly 256 positions with 56 steps.
* One invocation for 32, 200 and 10 tokens, 56 steps each, with the built-in reference check and no separate ONNX session, reached **612.32 MiB** peak working set against a limit below 700 MiB.

## Speed and memory of the current library

**On one laptop with Intel Arc 130V, the SYCL mode generated on average 31–34% more tokens per second than the original ONNX model run through DirectML.** We measured the library with the digest above on 30 December 2026 (series 6.62). Peak process memory was about half as high.

| Measurement | Input tokens | ONNX, two controls of 12 processes each | AIM SYCL, 12 processes |
|---|---:|---:|---:|
| Tokens per second after the first token | 32 | 100.05 and 99.40 | **133.48** |
| Tokens per second after the first token | 200 | 98.82 and 99.39 | **129.87** |
| Time to first token | 32 | 23.93 and 24.34 ms | **18.38 ms** |
| Time to first token | 200 | 101.69 and 95.91 ms | **56.00 ms** |
| Whole answer, 56 tokens | 32 | 573.7 and 577.8 ms | **430.5 ms** |
| Whole answer, 56 tokens | 200 | 661.2 and 650.6 ms | **479.6 ms** |
| Peak process working set | both | 1,286.21 and 1,285.43 MiB | **649.30 MiB** |

Speeds and times are geometric means of 12 valid triplets. The memory row shows the highest peak in those triplets. Each triplet ran two ONNX processes and one SYCL process, all newly started. Each process answered two warm-up requests and two measured requests per length. There was one series. One of its 13 attempts was rejected and repeated because CPU load reached 42.86% against a limit of 40%.

The rules were fixed before the measurement. They allowed SYCL to be at most 1% slower than ONNX in tokens per second, after a correction for differences between the two ONNX controls. SYCL also had to be no slower to the first token and stay below 700 MiB. The result met all of these conditions. Under an earlier, stricter version of the rules the same data would be inconclusive, because the two ONNX controls were not stable enough.

All 352 answers, 120 from SYCL and 232 from ONNX, matched the saved ONNX reference. This includes a short trial before the series, the warm-ups and the rejected attempt. The answers repeat the same two texts, so they show repeatability. The 109 cases above cover more inputs. We compared the token IDs, a digest of the last-position logits at each step and the final active KV.

Keep these limits in mind.

* The result covers one model, two texts, greedy decoding and one laptop on mains power with one driver version. It says nothing about other models or graphics cards.
* The times describe a warmed-up model. They leave out process launch and model loading. The peak working set covers the whole process, including loading and up to about 32 MiB of buffers for checking the answers. The ordinary command described above works without these buffers and peaked at 612.32 MiB. The peak does not show total GPU memory.
* For the first token, DirectML returns logits for every input position, 37.5 MiB at 200 tokens. The SYCL mode returns only the last row. This may explain part of its advantage.
* All variants sped up during the series. With 32 input tokens, SYCL went from 111 to about 140 tokens per second and ONNX from about 91 to 104. The SYCL lead changed too. It was about 20–22% in the first triplet and reached 41% in a later one, so 31–34% is an average, not a guaranteed gain.

The raw records are not in this repository. Timings in the sections below refer to earlier builds.

## Earlier research measurements

Two prefixes of one text (32 and 200 tokens), 56 steps, the same GPU and driver. Each triplet used two original ONNX controls and one SYCL process. These earlier experiments measured requests after warm-up.

| Series | Valid / attempted | Result |
|---|---:|---|
| 6.47 | 12 / 14 | Inconclusive time to first token |
| 6.47b | 12 / 13 | Met throughput, latency and memory requirements |
| 6.48 + 6.49, first | 0 / 2 | Stopped due to CPU load |
| 6.48 + 6.49, up to 18 attempts | 12 / 13 | Met throughput, latency and memory requirements |

At 200 input tokens, time to first token in 6.47b was 54.56 ms against 76.23 and 80.73 ms for ONNX (28–32% shorter). In the 6.48 + 6.49 series of up to 18 attempts it was 55.12 ms against 108.47 and 109.67 ms (49–50% shorter). ONNX was considerably slower in that series. Separately measured SYCL initialization took 553 and 700 ms respectively against 1,346–1,389 and 1,477–1,501 ms for ONNX. Initialization includes every attempt. Warm measurements use valid attempts only.

Peak process working set and shared GPU memory can overlap. Do not add them. The other lengths were checked for correctness only.

## Previous library and its measurements

The DLL with SHA-256 `935bc30073834656463b846f7adc19623e301fd78237ebf1e5c0a8e1c6c99eec` matched **109 of 109** cases (5,939 predictions). The comparison covered tokens, last-position logits and active KV at each step, plus all prefill logits from the original ONNX. The fast path ran first, then prefill was repeated. Incremental hashing read one logit row or one KV layer at a time, avoiding a full trace buffer. The audit process peaked at 691.92 MiB.

Three new prompts (17, 8 and 201 tokens, including Polish text) passed `--check-original` individually and together. The 201-token prompt used exactly 256 positions with 56 steps. Five fresh processes with the built-in reference check and without `--check-original` gave these peak working sets.

| Input tokens | Steps | Peak [MiB] |
|---|---:|---:|
| 10 | 56 | 612.18 |
| 32 | 56 | 612.17 |
| 200 | 56 | 612.19 |
| 256 | 1 | 612.16 |
| 32, 200 and 10 together | 56 per prompt | 612.88 |

### Whole-command time for the previous library

One descriptive trial took 38.88 seconds. Three fresh processes per variant and input length alternated, starting with SYCL for 32 and ONNX for 200. The external timer covered process launch through exit, including Python startup, file checks, initialization, 56 steps and report writing. Only the SYCL command ran an extra reference check. All measurements were retained. System CPU load ranged from 19.59 to 35.42%.

| Input | ONNX median | SYCL median | Time reduction |
|---|---:|---:|---:|
| 32 | 4.572 s | 1.648 s | 63.95% |
| 200 | 4.764 s | 1.755 s | 63.17% |

These medians describe one-off CLI usage. They do not measure warm throughput or establish a new statistical verdict.

Run the GPU-free tests from the repository root.

~~~bat
python -W error -m unittest discover -s tests -p "test_sycl*.py"
~~~
