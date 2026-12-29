# Functions in net programs

**English** · [Polski](../funkcje-net-25.md)

Since AIM 25.0 the converter finds repeated calculations by itself and suggests function names based on their structure. You can read one function, see which weights it is called with, and check what changes when you edit a single operation.

## From a graph to functions

In the AIM source folder, create a new folder for the results. The commands do not overwrite files.

```sh
mkdir proba25
python aim.py convert examples/lab2/fields.batch4.onnx --strict -o proba25/pola.aim
python aim.py check proba25/pola.aim
python aim.py build proba25/pola.aim
python aim.py verify proba25/pola.safetensors --against examples/lab2/fields.batch4.onnx
python aim.py convert examples/lab2/fields.batch4.onnx --flat -o proba25/osobno.aim
```

In `pola.aim`, the four middle layers use the same function. Each one passes its own matrix and bias.

```aim-net
fn gemm_relu(x: [f32; 4, 128], p1: [f32; 128, 128], p2: [f32; 128]) -> [f32; 4, 128] {
    let v1 = gemm(x, p1, p2, transB=1)
    let wynik = relu(v1)
    return wynik
}
```

Change `relu(v1)` in the function to `identity(v1)` and run the command below. It checks the edited source file. A package built earlier does not change after the edit.

```sh
python aim.py verify proba25/pola.aim --against examples/lab2/fields.batch4.onnx --json
```

The structure check detects a change in layers 3, 5, 7 and 9, counting from zero. You will find the first difference in the results of the checks in `verification.first_mismatch`. You can add your own data with the [verification options](../onnx-net-23.md) `--cases dane.npy --with-probes`.

## Syntax and execution

- Put `fn` definitions after the declarations of weights and `graph` fragments, before `net`. Give at least one parameter, the tensor types and the result type. Every call must match them, including the dimensions.
- The function body can use the parameters and the local results of earlier `let` lines. Pass weights explicitly. A function must use all its parameters and return the result of the last operation. A call has the form `let y = nazwa(x, w)`.
- Functions are called from `net`. There is no recursion, and no calls to other functions or `graph` inside `fn`. The compiler expands calls where they are used. A limit of 2048 operations after expansion applies.
- Each automatically extracted fragment has from 2 to 16 consecutive operations, at most 12 external arguments and one result visible outside it. Operations with more than 32 arguments and `graph` fragments stay outside functions. Shorter parts of longer repetitions can also be extracted.
- The converter compares operators, attributes, the order and sharing of arguments, types and dimensions. The names and values of weights can differ. Candidates must occur at least twice without overlapping. Groups that cover the most operations come first, and in a tie, those repeated more often. The choice is greedy. Repetitions interleaved with operations from other branches may go undetected.
- The name is made from the first operators. Such a match shows a common way of calculating. Establishing the role of learned parameters needs a separate experiment. The [limits of the ONNX converter](../onnx-net-23.md) still apply, including one input, one output, fixed shapes and 64 MiB. The `--strict` option excludes `graph`, and `--flat` turns off extracting functions and encoding matrices.

## How to read the report

`pola.report.json` contains a `discovery` section. Each function has a list of operators, the number of calls and the starting step numbers `start_steps`, counted from 1 in the original graph. `signature` identifies the arrangement of calculations and the opset, regardless of names and the numbers stored in the weights. You can find the same signature in `examples/roadmap/fields-4.onnx`. Two functions with the same signature can give different results with different weights.

`expanded_steps` counts all operations after expansion, `net_steps` counts the instructions in the main program, and `body_steps` adds up the lengths of the definitions. `source_bytes` and `flat_bytes` compare the UTF-8 code for the same program name. Declarations of functions and of how to rebuild the weights can make the source longer. [The weight_encoding section](../macierz-net-25.md) also compares whole sets of files. After rebuilding, the weight values and the number of operations performed stay the same.

## How much memory the data needs

The `memory` section describes the tensors statically, in the order of the original graph. `peak_step_scope` has the value `expanded`. Step 0 means the input, step 1 the first operation. For each operation we count a separate result tensor before the arguments used for the last time are released.

| Field | Meaning |
|---|---|
| `weights_bytes` | Bytes of weight data together with ONNX constants, without file headers |
| `duplicate_weights_bytes` | Surplus copies with the same type, the same shape and all bits identical. Each group is shown in `duplicate_groups` |
| `unique_weights_bytes` | The total when one weight is counted for each such group. The converter keeps the original copies |
| `activation_bytes` | The total size of the input and successive results, excluding constants counted as weights |
| `peak_live_activation_bytes`, `peak_step` | The first peak when tensors are released after their last use, including the input |
| `peak_with_input_bytes`, `peak_with_input_step` | The variant in which the caller keeps the input until the end |

The runtime can share buffers, change the order, merge operations or prepare additional copies of weights. These figures also leave out working buffers, the peak during loading and the model state between calls. Actual RAM use has to be measured separately, including during initialisation. Extracting an `fn` does not save RAM by itself.
