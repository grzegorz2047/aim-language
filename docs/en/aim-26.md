# AIM 26.0 · What's new and how to start

**English** · [Polski](../aim-26.md)

Programs, models and saved projects from AIM 25.0.1 work without changes. You do not need to rebuild ONNX files made with 25.0.1. **If your own Python script imports AIM modules, change the names in it** before you update.

## Functions in separate files

A larger network can now be split into several `.aim` files. The main program imports modules with `import "glowica.aim" as glowica` and calls their functions. `aim build` puts the functions that are used into the model, so the finished file works without the modules.

Try the example with two attention heads, one with weights and one written as a readable function. Run this in the folder with the source code:

```sh
aim check examples/net/uwaga/uwaga.aim
aim build examples/net/uwaga/uwaga.aim
```

[Rules for modules in `net`](funkcje-net-25.md#functions-from-other-files) · [Your own functions in large `net multi` graphs](multi-net-25.md#your-own-functions-and-modules)

## ONNX models keep their names

- `aim convert` keeps the names of inputs and outputs that can be written in AIM. When a name has to change, for example `input.1`, the command prints the old and the new name.
- `convert` and `verify` report the metadata that a `net` program does not store, such as class names.
- Comments in `net` programs end correctly in files with old Mac line endings as well.

[What to check before you replace a model, in Polish](../onnx-net-23.md#co-sprawdzić-przed-podmianą-modelu-w-aplikacji)

## New names of Python modules

All modules are now in the `aim_lang` package. The old names, such as `aim_extensions` or `runtime`, no longer work. The `aim` command and `python aim.py` stay the same.

```python
from aim_lang.records.extensions import compile_pair
```

[Table of all old and new names](nazwy-modulow.md)

## For Intel Arc 130V owners

The source code includes an experimental mode that generates text with SmolLM2-135M through SYCL. It works with one card and one driver version, and you have to build it yourself. It is not part of the installed AIM, which still uses ONNX. [Requirements and steps](smol-sycl.md)

## Before you update

Keep a copy of your programs and models. If you are moving from 25.0 or older, check [which ONNX files to rebuild](aim-25.md#which-onnx-files-to-rebuild).
