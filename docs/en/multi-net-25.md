# Graphs with state and several outputs

**English** · [Polski](../multi-net-25.md)

In a model that generates text, one step can return both a result and the memory needed in the next step. In `net multi` mode, AIM writes each of these connections in the code. You can view and edit the graph even if the local engine cannot run all of its operators.

## First try

In the repository folder, create a small graph and three sets of inputs. Use a new or empty destination folder. Conversion and build refuse to overwrite files.

```powershell
python -c "from tests.test_bench_gpu25 import write_fixture; write_fixture('dist/multi')"
python aim.py convert dist/multi/original.onnx --multi -o dist/multi/wynik.aim
python aim.py inspect dist/multi/wynik.aim --json
python aim.py check dist/multi/wynik.aim
python aim.py build dist/multi/wynik.aim
```

In `wynik.aim` (the name means "result"), after the header and the data declaration, you will find the program below. The example here has fewer line breaks than the file.

```aim-net
net state(x: [f32; "N", 4], past: [f32; 1, 4]) -> ([f32; "N", 4], [f32; 1, 4]) {
    let scores = Add(x, past)
    let present = ReduceMean(scores, axes=[0], keepdims=1)
    return (scores, present)
}
```

The first step has three rows. We add the previous state to each of them and remember the mean of the columns. The next two steps get one new row each. After the third step, `present` has the value `[11, 5, 8, 15]`. Every new repetition starts from a copy of the initial state.

## How to read and change the code

- The header `opset 17 ir 9 multi` turns on this variant of the syntax. The optional `domain "com.microsoft" 1` gives the version of an additional domain.
- The type `[bf16; "batch", ?, 128]` means BF16 with a named batch dimension, an unknown dimension and a dimension of 128. `[f32]` is a scalar, and `[f32; *]` means an unknown number of dimensions.
- The notation `let (y, present) = com.microsoft.CausalConvWithState(x, w, ?, past)` leaves the third place empty for an optional argument. Omitted outputs are kept in the same way. Names such as `"past.0.conv"` are identifiers. After `@` you can give the original name of the node.
- The literal `Constant(value=i64 [-1])` contains a vector of length one. `Constant(value=i64 -1)` contains a scalar. The string after the word `tensor` keeps the bytes of a single TensorProto in hexadecimal.
- The attribute `f32bits "ff800000"` keeps the exact representation of minus infinity. The same syntax is used to carry the bits of NaN. Ordinary numbers outside the FP32 range are rejected.
- The names of operators and attributes match ONNX. We keep the order of arguments and outputs. Each output name can be defined only once.
- Plain `aim convert` still extracts functions and runs the same trials as before. The `--multi` option is a separate mode for analysing the structure. It cannot be combined with `--flat`, `--strict`, `--cases`, `--with-probes`, `--names` or `--names-template`. The `--blocks` option works only with `--multi`.

## Your own functions and modules

You can name a repeated part of a large graph and write it once. Put `fn` definitions after the weights, before `net`. A function can return several results.

```aim-net
fn dodaj_stan(x: [f32; "n", 4], stan: [f32; 1, 4]) -> ([f32; "n", 4], [f32; 1, 4]) {
    let suma = Add(x, stan)
    let nowy = ReduceMean(suma, axes=[0], keepdims=1)
    return (suma, nowy)
}
```

In `net`, call it with `let (scores, present) = dodaj_stan(x, past)`. You can also move it to a file `stan.aim`. Then add `import "stan.aim" as stan` before `weights`, and call `stan.dodaj_stan(x, past)` in `net`. [The rules for folders, limits and imports](funkcje-net-25.md) are the same as in plain `net`.

- The name of a function and an alias start with a lowercase letter or `_`. This way they cannot hide an ONNX operator. The names `com`, `onnx` and `aim` are also taken.
- A function sees only its own parameters and must use each of them. It can call functions written above it in the same file and, in the main program, imported functions too. Its operations have no `@` labels.
- A call gives all the arguments and names all the results, without `?`.
- `build` puts the function body in place of each call. Returned results get their ONNX names from the call. A value that the function does not return, for example `roznica`, gets the name `y.roznica` in a call whose first result is `y`, so it is easy to find in a graph viewer. The limits of 65,536 operations and 64 MiB apply to the expanded code. There can also be at most 65,536 function calls, counting inner ones, and 64 levels.
- `check` compares the types and dimensions at the boundary of each function with what ONNX can work out. Within one call, the same dimension name must mean the same number. Dimensions that ONNX does not know are not checked.
- If a function you call uses a `com.microsoft` operator, the main program must have the line `domain "com.microsoft" 1`. It goes right after the header, before any `import`.
- The `functions` field in the `inspect --json` report gives the number of calls of each function after expansion, including calls inside other functions. The `--multi` converter does not extract functions by itself.

## What exactly we check

The `.aimdata` file contains initializers, descriptions of the ranges of external weights, information about intermediate tensors, and metadata. It does not contain the nodes, inputs or outputs of the graph. AIM rebuilds them from the code. For `multi`, the `build` command saves only ONNX. The resulting file may still need external weights.

| Field in the report | Meaning |
|---|---|
| `roundtrip_exact` | The assembled graph is identical to the graph passed for saving, after expansion if there was any. |
| `original_graph_exact` | The assembled graph matches the original ModelProto. |
| `source_bytes_exact` | The bytes of the rebuilt ONNX match the bytes of the input file. This does not cover separate weight files. |
| `weights_verified` | During conversion, hashes could be assigned to all ranges, and they must be checked again during the build. `inspect` on its own does not read external weights. |
| `expansion_spans` | For each change, gives the number of the original node, and the start and length of the fragment that replaces it. Indices start from zero. |
| `constant_scalar_annotations` | Points to intermediate integer constants with the shape of a vector that the exporter described as scalars. We found 21 such annotations in the AMD graph. The exception does not cover graph outputs. |
| `inference_verified`, `optimization_enabled` | They stay false in the conversion report. The results of calculations and the time need an independent trial. |

The importer supports a single graph with dense initializers. The limits are 64 MiB per graph file, auxiliary data file or source file, up to 65,536 nodes and the same number of weights, and 128 GiB of total length of external ranges. Weight files are read in chunks. If a byte has changed in a range that is used, AIM refuses to build. The marker `sha256 ?` on its own means that the file was missing during conversion. You can then view the code. To build it, add the missing weights, repeat the conversion to a new file and keep the folder layout of the weights next to the AIM program as well.

`check` and `build` check the structure, the embedded weights and the hashes. They compare the declarations with the types and shapes that ONNX can infer without the intermediate annotations. For this check, a copy of the graph contains declarations instead of external files. Give a direct path to a model with external weights, so that the base folder is unambiguous. The check does not confirm that kernels are available for the `com.microsoft` domain or for the ORT extension `SimplifiedLayerNormalization`.

In the copy used for the check, AIM separates extension nodes from standard operators, so that an unavailable schema does not hide errors in an independent part of the graph. Types and dimensions after an unknown operator may stay unresolved. When ONNX inference and ORT execution round a size differently, AIM leaves that dimension unknown. This applies, among others, to a non-integer scale in `Resize` and to some variants of `ceil_mode` in older versions of `MaxPool`. The code and the resulting file keep the original operators.

## Expanding one operator

```powershell
python aim.py convert text.onnx --multi --lower-op GatedRMSNorm -o norm.aim
```

You can repeat the `--lower-op` option. There are experimental rules for `GatedRMSNorm`, `CausalConvWithState`, `BranchwiseRMSNorm`, `ScaledSiLU` and `GatedAdd`. They are based on the [ONNX Runtime operator schemas](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md). The converter keeps unsupported variants. It reports an error if it has not expanded any occurrence of the given name. It checks the boundaries of each expansion, the original ports and weights, and the order and full text of the remaining instructions.

For `GatedRMSNorm`, we divide the last dimension into groups as wide as the weight vector. Within a group, we sum the squares in the order of the elements, divide by the width and add epsilon. We multiply the data by the reciprocal of the square root, the scale and the result of the gate. On the CPU we studied, an explicit `Reciprocal` keeps the rounding before the multiplication. The engine was able to merge plain `Div(1, x)` and `Mul` into one division. This changed one FP16 result in the AMD sample.

## Repeated blocks (report)

```powershell
python aim.py convert model.onnx --multi --blocks -o model.aim
```

The `--blocks` option adds a `blocks` field to the report. The `.aim` code and the data stay the same. The report lists repeated blocks at four levels: layers, parts, fragments and single operators. For each kind of block it gives the number of nodes, the number of occurrences and the node numbers. It also says how many different weight sets the block uses. A set means the same tensors in the same places of the block. Fewer sets than occurrences means shared weights, for example a loop over the same layers.

Some exports merge the residual addition and the norm into one operator (`SkipSimplifiedLayerNormalization`, `SkipLayerNormalization`). Then the first layer looks different from the others. If the graph has such operators, the report also has a `blocks_unfused` field. It is the same measurement on a graph in which each such operator is split into an addition and a norm. Node numbers in this field refer to the split graph, and the `origin` list gives the original node and its role. An operator without an `epsilon` attribute gives a norm with epsilon 1e-12, because that is the ONNX Runtime default.

The method uses only the connections in the graph. It does not depend on names (of nodes, values, weights, inputs and outputs) or on the order of nodes in the file. It cuts the model at points that every path from the input to the result passes through. The signature of a block depends on the operations, the attributes, the weight shapes and small integer constants, including those from `Constant` nodes. It does not depend on weight values or on the order of arguments of commutative operations such as `Add` and `Mul`.

The report is only a hint. Nothing checks it, and it does not change the code. The same signature does not mean that the order of operations may change: in floating point, adding in a different order can give a different result. The code keeps the order of the original. The method finds layers with a single residual path well. It is weaker when several branches are computed in parallel, or when the export merges the addition into the norm.

Shape is not data. The output of `Shape` and `Size`, and nodes computed only from such outputs (for example a mask made from the input length), do not split the model into segments. They belong to the block that uses them; when many layers use them, they stay outside the layers. The exception is the shape of an operator whose size depends on values (`NonZero`, `Compress`, `Unique`, `TopK`, `Loop`, `Scan`).

When `--multi` cannot rebuild the graph (for example the graph has `If` nodes), `--blocks` still computes the blocks report on the ONNX graph itself. No `.aim` code is written then. The report has the fields `multi_error` and `code_written: false`, and the command exits with code 1.

## Test on a GPU

Run it in an environment that contains NumPy, ONNX and ONNX Runtime with DirectML.

```powershell
python tools/bench_onnx_gpu25.py dist/multi/original.onnx dist/multi/wynik.onnx --steps dist/multi/prefill.npz dist/multi/decode1.npz dist/multi/decode2.npz --state present=past --report dist/multi/arc.json
```

The first NPZ must contain all inputs. The next ones leave out the ports fed by `--state WYJŚCIE=WEJŚCIE` (output=input). You can repeat the rule for several connections. Each session passes on its own outputs. The profile must confirm the GPU in every step. The test checks the type, shape and bits of every output, including the state. For now it accepts only graphs with embedded weights.

We measure the time of the first call of a warmed-up session and the sum of the following calls, with transfers through the host. Checking the hashes is outside the measurement. In each of the four series of 16 pairs, both median times of AIM must be at most equal to the times of the original. A mixed result, `inconclusive`, and a slowdown, `slower`, return code 1. The measurement does not cover creating the session, tokenisation or choosing the token. A full test of generation speed needs further work.

A slowdown of one phase in all series is enough for the timing result to be `slower`. In static mode, too, we check every result after the clock has stopped. This matters because successive calls of the same graph on a GPU can differ in bits.

The A/A control trial also covers graphs that differ only in descriptions, in the name or version of the producer, in the version number and domain of the model, in the names of graphs and nodes, and in the fields `author`, `version`, `description`, `license`, `license_url`. Operator domains still matter. The status `identical` and code 1 prevent a random difference in time from being counted as a speed-up. If the change concerns only other metadata, for example `tuning_results`, the result has the status `inconclusive` with the reason `metadata_only`. The field `timing_status` shows how the times were classified. A data or execution error has code 2.

## Dev4 results on Intel Arc 130V

| Qwen4 graph | Nodes | Inputs / outputs | External ranges | Nodes expanded experimentally |
|---|---:|---:|---:|---:|
| [AMD INT4](https://huggingface.co/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32/tree/ddd740721c058a6cb261f39b37251c7f224fc874) | 2062 | 99 / 93 | 1399 | 263 |
| [tlwu UD_Q4_K_XL](https://huggingface.co/tlwu/Qwen4-35B-A3B-ONNX/tree/6d6475a478d7f07b6e49521d65fde45dcb771162/UD_Q4_K_XL_dflash2) | 841 | 124 / 192 | 711 | 31 |

Without expansions, both graph files were rebuilt byte for byte. The experimental variants have 7823 and 2825 nodes respectively. The tlwu graph lacks information about the dimensions of the inputs of `GatedRMSNorm` and `GatedAdd`. We keep these operators, because an expansion could allow broadcasting of dimensions that the original rejects. We have not shown any RAM savings yet.

On synthetic data, we checked 14 variants of five operators. After expansion, all of them ran on Arc without falling back to the CPU. For 6 of 14, all bits matched the native execution on the CPU. When both versions ran on the CPU, we got such a match in 12 of 14 variants. The results apply to specific inputs and engine versions.

From the first AMD layer, we downloaded three weight ranges with a total length of 82,176 B. The activations and the initial state were synthetic. We compared the expansions with the original operators on the CPU in ONNX Runtime 1.32.0. On the CPU, all results of both fragments matched bit for bit for this sample. On Arc with DirectML 1.24.4, one of the 12,288 normalisation values and three of the 40,960 convolution results were different. Each difference was one FP16 step. All 73,728 values of the passed state matched. The differences started in `Reciprocal` and `Exp`. In one convolution channel, the difference after `Exp` disappeared after the addition and appeared again in `Div`.

The local DirectML did not register either of the original operators. A measurement of three steps of the small graph from the example confirmed a bit for bit match on the GPU, but the times were mixed even for the same ONNX bytes. **The Qwen4 optimisation stays turned off.** To turn it on, we need the full original on the same GPU, identical bits, no increase in the time to the first token and no drop in the speed of further generation.

Separately, we checked Vulkan in llama.cpp on a complete Qwen2.5 0.5B GGUF. The engine placed 25 of 25 layers on Arc and generated two tokens. The trial confirms that this path works on the laptop. It did not cover Qwen4 or a comparison with ONNX.
