# Format and execution of an AIM model

**English** · [Polski](../format.md)

**Arrays since stage 18.1** · With an [element constraint](../jezyk-18-1.md), the entry in `aim.measures` describes one common integer range for all elements of a given field. In plan v3, each occurrence of an element in byte order has its own `bound`, also when the program does not read that position. `aim inspect` shows the minimum version of the units reader in `minimum_reader`.

**Records with ranges since 18.0** · `aim.format=18` adds the map `aim.measures` to the unchanged `aim.layout`. Each constrained field has integer bounds `low` and `high`, both inclusive. With a scale, the map also contains `scale`, `unit` and `units` with the multiplying conversion factors. In SafeTensors, plan v3 contains a `bound` operation for each such field. ONNX has equivalent comparisons in the graph. A row outside the range returns status 1, length 0 and a zeroed buffer. This error takes priority over status 3. The other rows work independently. The description of units is used to encode the input. It does not confirm where the graph came from. See the [examples](miary-18.md).

The optional `aim.teacher` on an ordinary record points to a local teacher. The graph itself does not load additional models and does not open a network connection. [Running and importing](../nauka-18.md).

**Records since 15.2** · An `i16le` number takes two bytes in two's complement, least significant byte first. The range is −32,768…32,767. The bytes `233 255` mean −23. The agreed scale is set by the [settings file](../rest-16.md). For division, multiplication and remainder, work on the absolute value `abs(x)`, and handle the sign with a separate condition. Action fields and fields with a domain to be filled in need unsigned types.

**Reads since 16.0** · The `aim.action` field in format 15 for a [read](../../demos/spacer/README.md) has the additional attribute `"effect":"reads"`. The 15.0 reader rejects this variant because of the extra field. Records with `changes` keep their existing metadata without `effect`. A proposal code does not authorise a connection.

**Format 15** · A [record with an action](../schemat.md) has `aim.kind=record`, `aim.format=15` and the field `aim.action` with a name and ordered parameters and ranges. An older reader rejects this format. An output that is one byte long with code 1 means a proposal, and codes from 2 upwards point to successive parameters to be filled in. The model itself does not carry anything out. `aim action` handles consent for a local entry. A record without an action keeps format 6. A `u24le` scalar takes three bytes, least significant first.

**Format 7** · In a [pipeline](../aim-7.0.md), seven ports cover the report, the text and the image. The [generator](../generowanie.md) has separate ports for the bytes, the length, the status and the path. The [raster](../raster.md) takes `uint8[N]` and returns `uint8[H,W]`. The choice of runtime depends on the file extension, and the choice of program kind on `aim.kind`.

**Format 6** · `aim.kind` distinguishes `record`, `decide` and `recognize`. The [field layout and decision ports](aim-6.0.md) and the [input and ports of the reader](../odczyt.md) apply to ONNX and SafeTensors. The field `aim.layout` describes the layout of the record. Every program takes `uint8[B,W]`. Use `aim inspect` to read the batch limits.

**Format 5** · A program with `aim.kind=plan` stores `aim.mode`, the constants of the constraints and, optionally, `proposer.weight`. The [description of ports and tie-breaking rules](../planista-graf.md) and the [verification of changes](../aim-5.0.md) apply to both representations. A separate check graph, `aim.kind=verifier`, serves only to check the lower bound in ONNX Runtime.

**Format 4** · A program with the declaration `frame nazwa: [u8; F] output M { ... }` has independent records (`nazwa` stands for a name). The [frame rules](../ramki.md) and the [handling of data chunks](../aim-4.0.md) apply. The sections below describe sequential programs.

The compiler creates one ONNX file and one SafeTensors file for a program. Both contain the full set of weights the program needs. The ONNX file also contains the execution graph. To run the SafeTensors version, use the function `infer` from [aim_lang/core/runtime.py](../../aim_lang/core/runtime.py), which relies on NumPy. Each call starts from the initial state.

## How to recognise the files

| Example file | Input | Output |
|---|---|---|
| [hello.onnx](../../examples/hello.onnx) | `input` as a vector of bytes | `output` as a vector of bytes |
| [sort.opt.onnx](../../examples/sort.opt.onnx) | `input` as a vector of bytes | `output` and the scalar `status` |
| [train.onnx](../../examples/train.onnx) | `input` as a vector of RGB bytes | `output` and the scalar `status` |
| [train.classifier.onnx](../../examples/train.classifier.onnx) | One sample, `float32[1,3]` | Raw scores of six classes, `float32[1,6]` |

The last row describes the classifier alone, which you can [import into another program](../modele.md). A compiled program also contains the input rules, the decisions and the formatting of the answer.

## Running ONNX on its own

In the repository folder, run the script below in Python with NumPy and ONNX Runtime. You can also copy just `hybrid.onnx` and adjust the path. The program uses both built-in classifiers. The text in `ValueError` means "AIM error, code".

```python
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession("examples/hybrid.onnx", providers=["CPUExecutionProvider"])
pixels = bytes([230, 32, 55, 128, 128, 128])
output, *status = model.run(None, {"input": np.frombuffer(pixels, dtype=np.uint8)})
if status and status[0].item() != 0:
    raise ValueError(f"Błąd AIM, kod {status[0].item()}")
print(output.tobytes().decode("utf-8"), end="")
```

The result is the lines `czerwony 98%` (red) and `nie wiem 33%` (I don't know). For binary output, keep `output.tobytes()` without decoding it. The graph uses standard ONNX operators, opset 17 and IR 8. The execution environment must support operators such as `Loop` and `Compress`, and for programs with classifiers also `If`. The score calculations use `float64` operations. The examples were checked on a CPU.

A program takes `uint8[N]` for N ≥ 0. It returns `uint8[M]` for M ≥ 0. Programs with a `while` loop, division, remainder, a dynamic index or learning at run time also return `status` of type `int64` with a scalar shape. If there is an error, the whole byte result is empty. A correct program may also print nothing.

| Status | Meaning |
|---:|---|
| 0 | Success |
| 1 | Index out of range |
| 2 | The loop condition is still true after the limit is used up |
| 3 | Division or remainder of a division by zero |
| 4 | A `learn` label outside the available classes |
| 5 | A network being taught produced a result outside the range of `float32`. Go back to a correct state. |
| −1 | The network did not execute STOP before the end of the step budget |

## Running SafeTensors on its own

For the dense layout, you only need the program file, [aim_lang/core/runtime.py](../../aim_lang/core/runtime.py) and the NumPy and SafeTensors libraries. For the sparse layout, also copy the file [aim_lang/core/sparse.py](../../aim_lang/core/sparse.py). Keep the `aim_lang/core` folders. The function `infer` returns bytes, or raises `ValueError` when there is an execution error.

```python
from safetensors.numpy import load_file
from aim_lang.core.runtime import infer

weights = load_file("examples/hybrid.safetensors")
pixels = bytes([230, 32, 55, 128, 128, 128])
print(infer(weights, pixels).decode("utf-8"), end="")
```

### One step of the network

1. Set the state `h` to `h0` and the input cursor to 0. For each step, read the byte under the cursor. At the end of the data, use the value 256. The vector `x` contains the nine bits of this value, starting from the lowest.
2. Compute the prediction fields `p` described below. For a program without classifiers, this vector is empty.
3. Compute `r = ReLU(concat(h, x, p) @ W + b)` and `z = r @ V`. Before the loop, convert the control coefficients stored as `int8` or `int16` to `float32`. Multiplication and addition in the cell take place in `float32`.
4. The first H numbers of `z` are the new state. The next eight encode a byte, starting from the lowest bit. The last three numbers are the signals to print the byte, move the cursor by one and stop.
5. If the stop signal is 0, start the next step. Otherwise, the value of the signal minus 1 gives the status. If the steps run out, return status −1. Buffer the result until the run ends successfully.

H is the length of `h0`, and R is the length of `b`. The shapes of the matrices are `W[H + 9 + P, R]` and `V[R, H + 11]`, where P is the length of `p`. The step limit is `B × (N + 1)`. B comes from the scalar tensor `steps_per_token` of type `int64`, and equals H when this tensor is missing.

### Classifiers in a program

Tensor names start with `model.i.`, where `i` is a successive number from 0. Layer `j` has a pair of `layers.j.weight` with the shape `[wyjścia, wejścia]` (outputs, inputs) and `layers.j.bias` with the shape `[wyjścia]` (outputs). Both arrays have the type `float32`. Instead of its own layers, an ensemble has a vector `members` of type `int64` with the indexes of the networks.

Each model or ensemble that is called directly has a vector `steps`, which contains K positions in the state `h`, and `inputs[K, liczba cech, 8]`, where `liczba cech` is the number of features. Both tensors have the type `int64`. Networks used only as members of an ensemble have no calls of their own.

The fields in `p` appear in the order of the indexes of the models that have `steps`. For each resulting class, a number written in `ceil(log2(C))` bits is enough, where C is the number of classes. If there is a scalar `percent` of type `float64` with the value 100, seven more bits are used for the score. In a step without an active call, the whole field is zero.

When `h[steps[k]]` is active, `inputs[k]` points to the addresses of bits in `concat(h, x, [0, 1])`. Put each feature together from eight bits, starting from the lowest. Pass the features to the network or to all members of the ensemble. Apply the [prediction rules](specyfikacja.md#7-classifiers-ensembles-and-training) and write the class number, then the score if there is one. Both numbers are written starting from the lowest bit.

## Program format 2

A program without the new model declarations keeps the text field `aim.format` with the value `2` in the SafeTensors metadata and in the ONNX `metadata_props`. This is the version of the program format. To read the version of the compiler, use `aim --version`. Earlier files without this marking can still be run. The field `format_version` in the `inspect --json` report then has the value `null`.

- In the dense variant, the matrices W and V described above apply. In the sparse variant, three vectors `.row`, `.col`, `.values` replace each matrix, following the [description of COO coordinates](../rzadkie-wagi.md#jak-odczytać-plik). ONNX then also uses `ScatterElements` with summation.
- ONNX with the `--stream` option contains [ports for passing the state](../strumienie.md#protokół-onnx-bez-aim). When a chunk ends without the end-of-input flag, execution is paused. An ordinary run still processes the whole input in one call.
- The field `aim.contract` is an optional description of the models in a program. We store UTF-8 JSON as a uint8 vector in SafeTensors and as text in the ONNX metadata. In format 2, the schema of the description has its own version, 1. For a program, it contains a list `models` with the elements `index`, `name` and `schema`. `schema` contains `input` with the value `u8`, and the ordered lists `features` and `classes`. The model number points to the prefix `model.i.layers.`. The [rules for matching names and order](../ocena.md) apply. Replacement does not change the structure of the program or this description.

## Program format 3

The entry `aim.format = "3"` applies when a program uses a classifier marked as `adaptive` or `immutable`. It is enough to call such a classifier, even without teaching it. Other programs still produce format 2. Compiler 3.0 can read earlier files. For a program in format 3, use the new AIM environment or ONNX Runtime on its own. Check the model with `aim inspect program.onnx --json`.

- Version 2 of the `aim.contract` description adds a field `policy` to each model entry. Its value is `replaceable`, `immutable` or `adaptive`. An entry with constraints and without names of features or classes has the value `schema: null`. Such a network cannot be transferred with `promote`. Standalone classifiers meant for import stay with version 1 of the description schema.
- The instructions `learn` and `teach` introduce a tensor `model.i.teach` of type `int64[K,9]` for each student. Each row corresponds to one of the K calls of the model. The first column is a flag, 0 for a read or 1 for a correction. The next eight columns point to the addresses of the label bits, starting from the lowest, in the same source vector as `inputs`. For a read, their contents are ignored.
- The state starts with H control elements, followed by the active parameters of the last layers of the students. The [order and the ONNX ports](../onnx-uczenie.md) follow the [update rule](../algorytm-uczenia.md). `inspect` prints `control_state` and `learning_state` separately. The length of the learning memory does not increase the step budget. In the streaming version, after an error, a program that learns returns an empty result, a non-zero status and the state from the start of the chunk.
- A [state file](../stan.md) has a separate marking, `aim.state = "1"`. It is tied to the program file and also contains the execution position. The [promote](../promocja.md) command transfers only the chosen parameters to a new program.

## Compatibility between versions

The criterion for language conformance is the behaviour described in the [specification](specyfikacja.md) and checked by the [test cases](../../conformance/README.md). Two implementations can have different network sizes and weight layouts. [Migration from 1.0 to 2.0](../migracja.md) describes how the earlier format was introduced. Software that uses only the ONNX inputs and outputs does not need to know this layout.
