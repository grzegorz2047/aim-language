# How an AIM model works

**English** · [Polski](../jak-dziala.md)

This page shows what is inside the files that AIM creates and how to use them without AIM. You do not need this knowledge to write programs.

## The smallest program

The file [examples/hello.aim](../../examples/hello.aim) contains one line.

```aim
print "hello world"
```
<!-- output: "hello world" -->

On Windows with Python installed, open PowerShell in the folder of the repository or the unpacked package, next to the file `aim.cmd`. The examples were tested on Python 3.14. The first time, create an environment and install the dependencies from [requirements.txt](../../requirements.txt).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Compile the program and run the model. The `aim.cmd` script uses the local `.venv` environment. After you activate the environment, you can also call the compiler with `python aim.py`.

```powershell
.\aim.cmd build .\examples\hello.aim
.\aim.cmd run .\examples\hello.onnx
```

The output is exactly `hello world`, without an extra newline character. Compilation saves two independent files next to the source and replaces their previous versions.

| File | Contents | Execution |
|---|---|---|
| [hello.safetensors](../../examples/hello.safetensors) | Four explicit tensors, 552 float32 parameters | The general function `infer` from [aim_lang/core/runtime.py](../../aim_lang/core/runtime.py) and NumPy |
| [hello.onnx](../../examples/hello.onnx) | The same weights, the computation graph and the input/output loop | ONNX Runtime, one call |

Neither of these files needs the source, the other file or network access. SafeTensors stores only numbers and a description of the tensors. ONNX also contains the way to use them. Both formats let you read and change the weights.

## Running a model without AIM

Copy just `hello.onnx` to the folder with the script below. NumPy and ONNX Runtime are enough. For a model with input, replace `b""` with the bytes you choose.

```python
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession("hello.onnx", providers=["CPUExecutionProvider"])
data = np.frombuffer(b"", dtype=np.uint8)
result, = model.run(["output"], {"input": data})
print(result.tobytes().decode("utf-8"))
```

In models with a `while` loop or dynamic access to arrays, ONNX also returns a `status` code. Check it before you use the result. Code 0 means success. The [instructions for running a model and the list of errors](../pamiec.md#uruchamianie-modelu-poza-aim) also contain an example for ONNX Runtime. The `aim run` command checks the code automatically.

## How code becomes weights

1. The [parser](../../aim_lang/core/syntax.py) collects the function headers. The [compiler](../../aim_lang/core/compiler.py) expands every call at the place where it is used and breaks the program down into steps. Each byte of a literal has its own step, and a condition points to two possible continuations. A `for` loop moves on to the next byte. A `while` loop goes back to checking the condition. At the end there is a STOP step.
2. The state vector `h` contains one active position of the program, flags, bits of numbers and arrays, loop counters and working decimal digits. The input `x` is the eight bits of the current byte, from the lowest to the highest, and an end-of-input marker.
3. When the program calls a classifier or an ensemble, the networks compute the class scores from the arguments. The bits of the number of the winning class and, optionally, seven bits of the score go to the end of `x`. In the other steps these places contain zeros.
4. In every step the network computes the same two control layers. The symbol `@` means matrix multiplication, and `ReLU` replaces negative numbers with zero.

```text
h = h0
r = ReLU(concat(h, x) @ W + b)
z = r @ V
z = [następny stan h | 8 bitów bajtu | wypisz | przesuń wejście | stop]
```

The last line lists the parts of `z`: the next state `h`, the 8 bits of the byte, and the signals "print", "advance the input" and "stop".

For example, the neuron `ReLU(p + f - 1)` takes the value 1 exactly when step `p` is active and flag `f` is set. The projection `V` sends the result to the right position of the next state. To compare a byte, a neuron checks eight bits at once. The weights also encode the output and the stop.

| Tensor | Shape | Role |
|---|---|---|
| `h0` | `[H]` | Initial position and flag values |
| `W` | `[H + 9 + P, R]` | Connections of the state, input and predictions with the ReLU neurons |
| `b` | `[R]` | Threshold biases |
| `V` | `[R, H + 11]` | Projection onto the next state, data and three control signals |
| `steps_per_token` | int64 scalar | Optional step budget for models with a `while` loop or a variable index |
| `model.i.layers.j.weight`, `model.i.layers.j.bias` | `[wyjścia, wejścia]`, `[wyjścia]` | Weights and biases of layer `j` of classifier `i`. The shapes read `[outputs, inputs]` and `[outputs]`. |
| `model.i.steps`, `model.i.inputs` | `[K]`, `[K, cechy, 8]` | Positions of the `K` calls and the addresses of the bits of their arguments. `cechy` means features. |
| `model.i.members` | int64 vector | Indices of the classifiers in an ensemble. An ensemble and separate calls of the same classifier share weights. |
| `model.i.percent` | float64 scalar | The scale 100 for predictions that also return a percentage score |

`H` is the length of the state, and `R` is the number of neurons in the hidden layer. `P` is the total width of the fields for the class numbers and scores of the models and ensembles that are called. In `hello.aim` we have `H = R = 12` and `P = 0`. The model performs 11 printing steps and one STOP step. The two consecutive letters `l` are produced in different states. Running the model does not need the parser or the AIM source code. The [ONNX exporter](../../aim_lang/core/onnx_export.py) puts the same cell in the graph, together with input and output handling.

## An experiment with weights

Run the code below in the repository folder. Changing one coefficient in memory turns the first `h` (104) into `i` (105). The Polish comment in the code says "the lowest bit of the first byte".

```python
from safetensors.numpy import load_file
from aim_lang.core.runtime import infer

w = load_file("examples/hello.safetensors")
print(infer(w))                        # b'hello world'
w["V"][0, w["h0"].size] = 1            # najmłodszy bit pierwszego bajtu
print(infer(w))                        # b'iello world'
```

## Limits of execution

The control part is a recurrent network with finite memory. The input can have a variable length, but the size of the state is fixed at compilation. Functions have a statically allocated place in the model. AIM does not support a stack, unlimited counters or recursion.

Training and import cover small classifiers with 1 to 8 fully connected layers and ReLU between the layers. The input data is whole numbers from 0 to 255. A classifier can be wrong, even after a correction. When class scores are very close, `float32` rounding can affect the choice of class or the percentage score. AIM does not support arbitrary ONNX graphs or large language models.

For `N` bytes, execution takes at most `B × (N + 1)` steps. The value of `B` is `steps_per_token`, or the state length `H` in models without this field. The compiler takes the limits of nested loops into account. ONNX collects the results of the steps before it filters out the empty ones. In [streaming mode](../strumienie.md) this applies to one chunk. The compiler can generate up to 32,768 neurons within the [resource budgets](../skalowanie.md). By default, above 2048 neurons it switches to sparse storage.

## Tests

The [1.0 and 2.0 conformance suites](../../conformance/README.md) and the [3.0 suite](../../conformance/3.0.md) cover 67 cases in total. You can use the files [cases.json](../../conformance/cases.json), [cases-2.0.json](../../conformance/cases-2.0.json) and [cases-3.0.json](../../conformance/cases-3.0.json) when you create your own AIM compiler or runtime. The command below runs this suite together with the other tests.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests compare the execution of SafeTensors and ONNX models, run them after the temporary source and the imported weights have been removed, check every possible byte, and modify weights without compiling again. They also cover retraining both RGB classifiers in a temporary folder and comparing the decisions of an ensemble with calculations in NumPy. The `aim` blocks in this file and in the guides are compiled and executed in both formats.

Longer tests check the sums and differences of all 65,536 pairs of bytes, and the sorting of all 511 sequences made of the values 0 and 255 with a length of up to eight bytes. After you change the compiler, rebuild the models first.

```powershell
.\aim.cmd build .\examples\calc.aim
.\.venv\Scripts\python.exe tests\verify_u8.py
.\aim.cmd build .\examples\sort.aim
.\.venv\Scripts\python.exe tests\verify_sort.py
```

### Adding new features

With every new language feature, include a usage example with the expected output, a test that it works correctly in both formats, and tests of edge cases. If the change introduces new compilation errors, also show how to fix the user's code.

In the README file or in a guide in `docs/`, mark the code block as `aim`. Directly below it, add the comment `<!-- output: "wynik" -->`, and for programs with input also `<!-- input: "tekst" -->`. Here `wynik` stands for the output and `tekst` for the input text. The values are JSON strings. Write the newline character as `\n`. The documentation tests run each block separately and compare the exact bytes.
