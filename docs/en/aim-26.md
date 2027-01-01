# AIM 26.0 · What's new and how to start

**English** · [Polski](../aim-26.md)

You can still open your programs, models and saved projects from AIM 25.0.1 with the `aim` command, without migration. You do not need to rebuild ONNX files made with 25.0.1. **Do you import AIM modules in your own script, or start them by name in the terminal?** [Change the names](#new-names-of-python-modules) before you update.

## Functions in separate files

A larger network can now be split into several `.aim` files. The main program imports modules with `import "glowica.aim" as glowica` and calls their functions. `aim build` puts the functions that are used into the model, so the finished model does not need the imported `.aim` files. A large `net multi` graph may still need its separate weight files.

Try the example with two attention heads, one with weights and one written as a readable function. Run this in the folder with the source code:

```sh
aim check examples/net/uwaga/uwaga.aim
aim build examples/net/uwaga/uwaga.aim
```

[Rules for modules in `net`](funkcje-net-25.md#functions-from-other-files) · [Your own functions in large `net multi` graphs](multi-net-25.md#your-own-functions-and-modules)

## ONNX models keep their names

- `aim convert` keeps the names of inputs and outputs that can be written in AIM. When a name has to change, for example `input.1`, the command prints the old and the new name.
- `convert` and `verify` report the metadata that a `net` program does not store, such as class names.
- Comments in `net` programs also end at a single carriage return (CR), the line ending of very old Mac files. Earlier, AIM skipped the text after it. If your file has such line endings, check what follows the comments. Files with Windows and Linux line endings work as before.

[What to check before you replace a model, in Polish](../onnx-net-23.md#co-sprawdzić-przed-podmianą-modelu-w-aplikacji)

## New names of Python modules

The library modules are now in the `aim_lang` package. The old names, such as `aim_extensions` or `runtime`, no longer work. The `aim` command and `python aim.py` stay the same.

In your own script, use the new name:

```python
from aim_lang.records.extensions import compile_pair
```

Older guides also started two modules directly in the terminal. Use these commands instead:

| Up to 25.0.1 | Now |
|---|---|
| `python -m aim_text` | `aim text` |
| `python aim_cost.py` | `aim cost` |

In the folder with the source code, `python aim.py text` and `python aim.py cost` work as well. Six experimental Qwen4 tools moved to `tools/qwen4`. They come only with the source code. [Table of all old and new names](nazwy-modulow.md)

## For Intel Arc 130V owners

The source code includes an experimental mode that generates text with SmolLM2-135M through SYCL. It works with one card and one driver version, and you have to build it yourself. It is not part of the installed AIM, which still uses ONNX. [Requirements and steps](smol-sycl.md)

## UTF-8 byte vectors and `weights int8` in frames

In `frame`, `record` and `decide` programs, new UTF-8 byte vector operations give identical results in NumPy, ONNX Runtime and WebAssembly:

- `trim_prefix(a, b)` removes from the start of `a` the longest contiguous prefix (at least 4 bytes, on word boundaries) found in `b` and pads the tail with zeros.
- `overlap(a, b)` returns the percentage (`0…100`) of normalized 4-byte windows of `a` that occur in `b`.
- `ngrams(vector, K)` hashes character 3-grams and 4-grams into `K` buckets (`8…256`), and `computed_vector[i]` reads a single byte from a computed vector.
- `margin(model(...))` returns the normalized gap between the top two logits (`0…100`), while `weights int8` and `text_ngrams K` in `train` produce a classifier ready for `aim pack` without distorting `score`.

## Before you update

Keep a copy of your programs and models. If you are moving from 25.0 or older, check [which ONNX files to rebuild](aim-25.md#which-onnx-files-to-rebuild).
