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
- You can call a function from `net` or from another function written below it ([example](#a-function-inside-a-function)). Only `net` can use `graph` fragments. The compiler expands calls where they are used. The limits are 2048 operations after expansion and 64 levels of functions. The function definitions themselves can also have at most 2048 steps in total, counting operations and calls. You can raise the limit of 2048 with the [`--max-steps`](../onnx-net-23.md#większe-sieci) option.
- Each automatically extracted fragment has from 2 to 16 consecutive operations, at most 12 external arguments and one result visible outside it. Operations with more than 32 arguments and `graph` fragments stay outside functions. Shorter parts of longer repetitions can also be extracted.
- The converter compares operators, attributes, the order and sharing of arguments, types and dimensions. The names and values of weights can differ. Candidates must occur at least twice without overlapping. Groups that cover the most operations come first, and in a tie, those repeated more often. The choice is greedy. Repetitions interleaved with operations from other branches may go undetected.
- The name is made from the first operators. Such a match shows a common way of calculating. Establishing the role of learned parameters needs a separate experiment. The [limits of the ONNX converter](../onnx-net-23.md) still apply, including one input, one output, fixed shapes and 64 MiB by default. The `--strict` option excludes `graph`, and `--flat` turns off extracting functions and encoding matrices.

## A function inside a function

You can move a repeated step into a small function and use it in a larger one.

```aim-net
fn modul(a: [f32; 2]) -> [f32; 2] {
    let n = neg(a)
    let m = abs(n)
    return m
}
fn odleglosc(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let r = a - b
    let y = modul(r)
    return y
}
```

`modul` means "absolute value" and `odleglosc` means "distance".

- A function calls only functions written **above** it in the same file. So it cannot call itself, not even through another function, and the number of operations is known before the program runs.
- Functions in the main program can also call imported functions, for example `glowica.przenies(x, wzor, v, o)`.
- Splitting code into functions does not change the calculations. You get the same operations in the same order as if all the code were written in `net`.
- Types and dimensions are checked at the boundary of every call, including inner ones. The error usually gives the name of the function and the parameter. If wrong dimensions make the operation itself impossible, you will see a message from ONNX.
- Every function in the main program must be needed for the result of `net`, directly or through another function.

## Functions from other files

You can split a larger network into several `.aim` files. The main program imports modules right after the `opset` line, and calls a function with the alias, a dot and the name.

```aim-net
opset 17 ir 8

import "glowica.aim" as glowica
import "powtorzenia.aim" as powtorzenia
```

The whole example is in `examples/net/uwaga` ("uwaga" means "attention"). One attention head, `glowica.glowa`, picks words using weights and is built from two smaller functions. The weights in the example are random, so this choice has no meaning. The other uses a readable function, `powtorzenia.ostatnie_takie_samo`, which points to the last earlier occurrence of the same word.

```sh
python aim.py check examples/net/uwaga/uwaga.aim
```

- A module contains only `fn` definitions. The `opset` version, the weights and `net` belong to the main program ([how to write weights and operations](../onnx-net-23.md), in Polish), so run `check` on that file. Run on the module alone, it reads the file as an ordinary AIM program and reports a type error.
- Modules must be in the program's folder or its subfolders. Write each path exactly as it is on disk, including upper and lower case, with `/` and without `..`. The limit is 64 modules and 1 MiB of code in total.
- Every import must be used. A module can also have functions that the program does not call. AIM checks their syntax, and checks types and operations only when they are used.
- A module cannot import other modules. Its functions call only functions written above them in the same file. A function called inside a module needs a name different from operations such as `relu`.
- `aim build` puts the functions that are used into the `.safetensors` package, under names such as `glowica__przenies`. The package works without the module files. The `verify --json` report gives the SHA-256 hash of each module in the `files` field.
- If a module has a syntax error or an unknown value name, the message gives the place of the import, then the module file and the line, for example `4:8  Moduł 'glowica.aim', 5:23` ("Moduł" means "module"). An unknown operation is described with the function name, for example `glowica__przenies`. Errors in attributes and shapes come from ONNX, without a line.

[Large `net multi` networks](multi-net-25.md) have their own functions. They use ONNX operator names, so the two kinds of network need separate modules.

## Your own function names

AIM names the functions it finds after their first operations, for example `gemm_relu`. Such a name says what the function calculates, but not what for. You can give your own names and descriptions in a JSON file. The example uses the `proba25` folder from the start of this page.

1. Add `--names-template` when you convert. AIM writes a file for you to fill in.

   ```sh
   python aim.py convert examples/lab2/fields.batch4.onnx -o proba25/przed.aim --names-template proba25/nazwy.json
   ```

2. Change `name` and add a `description`. You will find the function with that name in `przed.aim`. Leave `signature` as it is, because it points to the right function.

   ```json
   {
     "version": 1,
     "functions": [
       {
         "signature": "ff7908c389974af0f0a63e8dba4cf57988648ca3e19e9599aeb94f06526fd631",
         "name": "hidden_layer",
         "description": "Multiplies the input by the weights, adds the bias and sets negative values to zero."
       }
     ]
   }
   ```

3. Convert the model again, to a new file.

   ```sh
   python aim.py convert examples/lab2/fields.batch4.onnx -o proba25/po.aim --names proba25/nazwy.json
   ```

In `po.aim` the function is called `hidden_layer`, with the comment `# Opis (AIM go nie sprawdza): …` above it, which means "Description (not checked by AIM)". The calculations, weights and results do not change. As always, the conversion compares them with the original. The `.safetensors` package from `aim build` also contains the program code, so it becomes a different file when names change.

You can fill in the file by hand or ask a language model to do it. Give it `przed.aim` and `nazwy.json`. AIM checks that a name is valid, but not that the name and description are true. Read them before you use them.

- The same file works for other models if they have the same function, with the same dimensions and `opset` version. AIM skips entries that a model does not use and lists them in the report, in `discovery.names.unused`. If no entry matches, nothing is converted.
- A name can have up to 80 characters: letters without accents, digits and `_`, and cannot start with a digit. It must differ from AIM keywords such as `net` and from the names of operations, weights and values in the program. A description is one line of up to 2000 characters.
- A name from the file comes first. If AIM gave the same name to another function, that other function gets the next number, for example `gemm_relu_3`.
- For each function named from the file, the report also gives the name generated by AIM, in `generated_name`.
- You can use both options together. The new file then keeps all the earlier entries and adds the functions that were not in them.
- The options do not work with `--flat` and `--multi`, because these modes do not extract functions.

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
