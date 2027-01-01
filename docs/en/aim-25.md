# AIM 25.0 · What's new and how to start

**English** · [Polski](../aim-25.md)

Programs from AIM 24.0.1 work without changes. The new version helps you read ONNX models as code and choose the best item from a list. Moving to 25.0 does not require replacing a working ONNX engine. Keep your original models and data.

## Fixes in 25.0.1

### Which ONNX files to rebuild

Check programs that multiply the result of integer division, such as `1 / x * 6`. When `x=2`, integer division gives 0, so the result is 0. With default optimizations on the CPU, ONNX Runtime 1.32.0 could rewrite the expression as `6 / x` and return 3.

- For `frame`, including frames with a `record` input, the error occurred when the batch dimension was fixed at `B=1` during session creation. Passing a single row to a session with dynamic `B` leaves the batch size flexible.
- For `raster` and `decide`, the error also occurred in a default session **without setting `B=1`**. The input to a `raster` program has no batch dimension.

Also check expressions with `+ 0`, `- 0`, `/ 1` or a sum with a single term between division and multiplication, such as `sum(i in 0..1, 1 / (p.a + 1)) * p.b`. The optimizer can first remove an operation that leaves the value unchanged, then combine the division and multiplication.

If your program includes these calculations, keep the previous files and copy the sources to a separate folder. In that folder, run `aim build program.aim` with AIM 25.0.1 or later, replacing `program.aim` with your file name. Check the new ONNX file in your application using its usual session settings. Updating AIM alone leaves previously exported files unchanged.

### Other fixes

- **Network output.** `aim run --tensor` checks the type and dimensions of the result before printing it. A mismatch causes exit code 1. With `--json` the response contains `ok=false` and an error message without the `output` field.
- **HTML forms.** If a single threshold would suggest a choice for values excluded by `require`, the form asks you to fill in the field. Repeat `aim pack` with a new file name to update the form.
- **Large CSV files.** For `frame` programs, `aim verify --rows` compares models in batches. The output buffer spills to a temporary file above 1 MiB. An invalid CSV row still prevents any output from being published.
- **HTML tests.** Tests wait for the outcome of WebAssembly initialization, including slower startups.

## First try

Run the commands in the repository folder, in an active environment with Python 3.10 or newer. Use a new folder for the results. The convert and build commands refuse to overwrite files.

```sh
python -m pip install .
aim --version
mkdir proba-25
aim convert examples/lab2/fields.batch4.onnx --strict -o proba-25/pola.aim
aim build proba-25/pola.aim
aim verify proba-25/pola.safetensors --against examples/lab2/fields.batch4.onnx --json
```

`aim --version` prints `AIM Language 26.0.0` or later. Open `pola.aim`. Four layers call one function, `gemm_relu`, each with its own weights. In the file `pola.report.json`, check `discovery.functions`, `weight_encoding`, `structure.exact` and `verification.exact`.

On a CPU with ONNX Runtime 1.32.0, this example passed 16 automatic checks bit for bit, for 11 operations and the final result. The code with the weights file took 272,824 B, and with `--flat` 304,953 B. The size depends on the program name, among other things. These are file sizes. Actual memory use has to be measured separately.

**Try an error.** In the source `pola.aim`, change `relu(v1)` to `identity(v1)`. Check the edited source with the command `aim verify proba-25/pola.aim --against examples/lab2/fields.batch4.onnx --json`. Expect exit code 1, `structure.exact = false` and the first difference shown in `verification.first_mismatch`. The earlier SafeTensors file keeps the previous version of the function.

## What the new features do and where their limits are

| Feature | What we check | Limits of the result |
|---|---|---|
| [Functions in `net` code](funkcje-net-25.md) | The converter extracts repeated parts and compares the structure, weights and calculations on samples. | One input with fixed dimensions and one output, or [several outputs](../onnx-net-23.md#kilka-wyjść) since after release 26.0 (guide in Polish). The suggested name describes the structure. An experiment is needed to establish the role of a learned function. |
| [Rebuilding FP32 matrices](../macierz-net-25.md) | AIM checks all bits, including the sign of zero. If this does not save any space, it keeps the full arrays. | After building ONNX, the matrices have their full size. `--flat` also turns off extracting functions. |
| [A graph with state and many ports](multi-net-25.md) | `--multi` checks that the graph is rebuilt. `source_bytes_exact` refers to the bytes of the ONNX file. A change to a protected range of weights blocks the build. | Without the weights you can view the code. After adding the missing weights, run the conversion again. `inference_verified` and `optimization_enabled` stay false. |
| [Offer index](aim-6.0.md#choosing-an-offer-by-index) and [HTML forms](pakowanie-html.md) | We check the index range, ties, the case with no allowed option, and whether the JSON examples match the program's result. | The declared array bounds apply. A wrong answer in the examples blocks saving the page. |

To verify your own model, add samples with [`--cases` and `--with-probes`](../onnx-net-23.md). If verification finds a mismatch, or a comparison is not possible, keep the original ONNX file as the basis for calculations.

## Checking both packages

After installing from the current folder, run the commands below. The test runs the installed module and the `.pyz` archive in separate temporary folders with Python isolation. It checks the version, the list of runtime modules, conversion and detecting a changed function, rebuilding the ONNX bytes with `--multi`, and packing a form.

```sh
python tools/package_aim.py
python -I tools/check_distribution25.py
python -m unittest tests.test_net_functions25 tests.test_matrix25 tests.test_net_multi25 tests.test_net_external25 tests.test_proposal_index25 tests.test_pack
aim test examples/decisions/delivery-index.aim examples/decisions/delivery-index.test.csv
aim pack examples/decisions/delivery-index.aim --examples examples/decisions/delivery-index.test.csv -o proba-25/oferty.html
```

[CI](../../.github/workflows/test.yml) runs the same tests on Windows and Linux. We keep the regression tests from 24.0.1 for large costs, sampling phrases with a byte limit and empty data batches.

## What we are still studying

The `--lower-op` option remains [experimental](multi-net-25.md#expanding-one-operator). You have to choose it explicitly when converting with `--multi`. Changing operators can change rounding.

The research on [Qwen4](../eksperci-25.md), [SmolLM2 on Intel Arc](../tekst-smol-25.md) and [larger parts of graphs](../funkcje-aimonnx-25.md) is available in the repository. The CLI packages leave out the `tools/` folder, including the experimental modules in `tools/qwen4`. AIM 25.0 does not guarantee RAM savings, a generation speed, or running the full Qwen4 on a GPU or NPU.
