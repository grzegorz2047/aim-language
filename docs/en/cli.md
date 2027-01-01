# AIM Language 26.0 from installation to running a program

**English** · [Polski](../cli.md)

**AIM 24.0** · [GGUF archives, discovering patterns, and filters with `vector_f32` vectors](../gguf-24.md)

**AIM 23.0** · [Converting ONNX to net code, hybrid storage and comparing layers](../onnx-net-23.md)

**AIM 22.2** · [Which test suites were skipped and how to run them](aim-222.md) · [Testing functions and whole programs](test-programu.md)

**AIM 22.1** · [`aim bind --check` and `aim test` for bindings](../testy-wiazan-221.md) · [How to read evidence](../wybor-221.md) · [`aim sources replace`](../aktualizacja-221.md) · [`aim pack binding.json`](../pakowanie-221.md) · [Dates in a conversation](../daty-221.md)

**AIM 22.0** · [Fill in a record with aim bind](../paczka-22.md) · [Three kinds of corrections](../odswiez-22.md) · [Compare suggestions](../badanie-22.md)

**AIM 21.0** · [An assistant in an .aim file, tests and an HTML package](../aim-21.md) · [Add a source or move a project from 20.0](../fakty-21.md) · [A conversation step by step](../rozmowa-21.md)

**AIM 20.0** · [Chat and learning](../aim-20.md) · [Many sources](../aim-19.md) · [Text library](std-text.md) · [Try the filter in your browser](https://grzegorz2047.pl/aim-language/kurs.html#filtr)

[Download the project as a ZIP](https://github.com/grzegorz2047/aim-language/archive/refs/heads/main.zip) and unpack it, or use `git clone`. Open a terminal in the folder that contains [aim.py](../../aim.py), [requirements.txt](../../requirements.txt) and [the examples](../../examples). A CPU is enough to run it. The code uses the syntax of Python 3.10 or newer. Install a version of Python for which the NumPy, ONNX, ONNX Runtime and SafeTensors libraries are available. The package was checked on Windows with Python 3.12 and 3.14, and on Linux with 3.12.

In version 18.0, start with [a model with units and JSON tests](../aim-18.md). In AIM Lab, the `aim mentor` command chooses a passage from your data and passes its number to the program. The `aim library` command creates and compares models trained on quotations. See [importing Qwen](../nauka-18.md).

## Windows and PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\aim.cmd --version
.\aim.cmd check .\examples\hello.aim
.\aim.cmd verify .\examples\hello.aim
```

The result of the last command is `hello world`. The `verify` command compiles the program in memory, so the example files stay unchanged. The `aim.cmd` script looks for Python in the local `.venv` folder. If it does not find it there, it uses the `python` command from the system path. For `run` and `devices`, the interpreter from `.venv-directml` comes first if it exists. [How to choose a device](../urzadzenia.md).

## Linux and macOS

Use `python aim.py` directly in an environment with the dependencies installed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python aim.py --version
python aim.py verify examples/hello.aim
```

## Installing the aim command

Install the `aim` command if you are starting with [the first program in the README](../../README.md#your-first-program-what-does-delivery-cost) or want to work in your own folder. This part is enough, without the two previous ones. You need Python 3.10 or newer and an internet connection to download the libraries.

1. [Download the project as a ZIP](https://github.com/grzegorz2047/aim-language/archive/refs/heads/main.zip) and unpack it.
2. Open a terminal in the unpacked folder, the one with the `aim.py` file.
3. Run the commands for your system.

On Windows, use PowerShell.

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;" + $env:Path
python -m pip install .
aim --version
```

On Linux or macOS:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
aim --version
```

The last command prints the version number. From now on `aim` works in this window from any folder. In a new window, go back to the project folder and repeat only the second line. On Windows that line replaces the `Activate.ps1` script, which the system may block.

The examples stay in the project folder. After changing the source code, delete the `build` folder if it exists and run `python -m pip install .` again. Otherwise the installation may contain files that were removed from the source code. The AIM modules are in the `aim_lang` package. If your script imports them under their old names, such as `runtime`, see the [new module names](nazwy-modulow.md). The `aim.cmd` and `python aim.py` commands from the previous parts use the project files directly and do not need this installation.

**Special characters on Windows** · The `aim.cmd` script is run by the `cmd.exe` shell, which may interpret the characters `&`, `|`, `<`, `>`, `^` and `%NAZWA%` before AIM receives the arguments. The text `AT&T` may be cut off, `kg>plik.txt` may overwrite a file, and the part after `&` may run a command. When the text contains such characters or comes from someone else, use `.\.venv\Scripts\python.exe aim.py run program.onnx 'AT&T'` directly, or the `aim` command installed by pip. In PowerShell, put the text in single quotes. In Python scripts, pass the arguments as a list to `subprocess.run`. Pass binary data and longer texts through `--stdin` from a file opened in binary mode. In Windows PowerShell 5.1, a pipe from `Get-Content` may turn Polish letters into `?` and add a line ending. The Python example below passes the file `tekst.txt` without changing any bytes. Build the model first with `python aim.py build demos/tekst17/filtr.aim` in the active environment.

```python
import subprocess
import sys

with open("tekst.txt", "rb") as dane:
    subprocess.run([sys.executable, "aim.py", "run", "demos/tekst17/filtr.onnx", "--stdin"],
                   stdin=dane, check=True)
```

## First input data

Open [filtr.aim](../../demos/tekst17/filtr.aim). The line `let kod = remove_spaces(input)` describes how to process the text you give. Only `print kod` prints the result. Try two different inputs without saving any weight files.

In PowerShell, use Python from the environment you created.

```powershell
.\.venv\Scripts\python.exe aim.py verify demos/tekst17/filtr.aim 'A 1 2'
.\.venv\Scripts\python.exe aim.py verify demos/tekst17/filtr.aim 'Ł ó d ź'
```

On Linux or macOS, use the active environment.

```sh
python aim.py verify demos/tekst17/filtr.aim 'A 1 2'
python aim.py verify demos/tekst17/filtr.aim 'Ł ó d ź'
```

The expected results are `A12` and `Łódź`. You give the text after the source name, as one argument. If it starts with a hyphen, put a separate `--` before it, for example `python aim.py verify demos/tekst17/filtr.aim -- '- A 1'` in the active environment. The result is `-A1`. See also [tests with expected results](test-programu.md).

## One record with field names

[The delivery example](../../demos/grocy) contains a model that takes the quantity of a product, and a description of the units. Run it without counting bytes by hand. In the active environment, run the commands below one after another.

```sh
python aim.py build demos/grocy/dostawa.aim
python aim.py run demos/grocy/dostawa.onnx --values "@demos/grocy/pack.json" --units demos/grocy/units.json --json
python aim.py run demos/grocy/dostawa.safetensors --values "@demos/grocy/pack.json" --units demos/grocy/units.json --json
```

[pack.json](../../demos/grocy/pack.json) contains one pack. [The conversion file](../../demos/grocy/units.json) defines it as 500 grams. Both results contain `status` equal to `0` and `bytes` equal to `[1]`. This is the code of a proposal to accept the delivery. The `run` command does not record it in the stock system. For a local log, use [aim action](../schemat.md).

You can run the same model without the conversion file. Save one object `{"quantity":500}` in `dane.json` and run `python aim.py run demos/grocy/dostawa.onnx --values "@dane.json" --json`. In Bash you can also give `--values '{"quantity":500}'` directly. In Windows PowerShell it is easiest to use a file, so that the quotation marks are kept.

- Since 17.3, `aim run --values` reads the field layout from an ONNX or SafeTensors model. It supports `record`, also with `action`, and `decide` with a description of fields. The source file is needed when building. To run the model, you only need the weights, the data and the unit conversions, if any.
- Give all the fields of one record. The keys can be in any order. Use whole numbers and JSON arrays with the exact dimensions. `i16le` fields also accept negative numbers. The files for `run --values` and `run --units` can be up to 1 MiB each. Save them as UTF-8, or as UTF-16 with a BOM.
- Since 18.0, [fields with a scale](../schemat.md#miary-zapisane-w-modelu) need an object with a text value and a unit, for example `{"masa":{"value":"0.750","unit":"kg"}}`. Models that declare `in` ranges or a scale reject an additional `--units`.
- An unknown field name, a repeated key, a wrong type or a value out of range causes an error with process exit code `1`. Conflicting options, for example `--values` and `--bytes`, give `2`. A missing field, `null` or a unit that needs clarification means `ASK` and process exit code `3`. With the `--json` option, the response contains `status` equal to `"ASK"`, `field` and `question`. In this case AIM does not run the model.
- With valid data, the result is the same as running the same weights on bytes. Without `--json`, the text or bytes go straight to the output. Use `--json` to look at binary data.

## Commands

In the table below, `aim` means the installed command or a call through `python aim.py` in the active environment. In PowerShell you can use `.\.venv\Scripts\python.exe aim.py`. You can get help for every command, for example `aim build --help`. In the command patterns on this page, `TESTY` stands for tests, `PLIK` for a file, `DANE` for data, `ŹRÓDŁO` for the source and `KATALOG` for a folder.

| Command | Result |
|---|---|
| `aim test` | Finds `*.test.aim` files in the current folder and its subfolders. Shows failed assertions and suggests how to run the skipped test suites. |
| `aim test demos/tekst172 -k numery --json` | Selects tests by part of their name and also gives `skipped` and `hints` in JSON. |
| `aim run MODEL.onnx --values "@dane.json"` | [Passes data by field name](#one-record-with-field-names) using the layout stored in the model. |
| `aim test PROGRAM.aim TESTY.csv` | Compares the results of the whole program with a table. Run CSV files explicitly. |
| `aim check program.aim` | [Checks](../sprawdzanie.md) the code, network size, imports and datasets. Skips training and execution. |
| `aim verify demos/tekst17/filtr.aim "A 1 2"` | Runs the program on the given input in both formats, with and without optimisation. Returns one common result. |
| `aim build program.aim` | Saves `program.onnx` and `program.safetensors` next to the source. For `train` blocks in a sequential program, it also saves the classifiers. In a frame program, save them with the `train` command. In both cases it prints the training and validation accuracy. |
| `aim build siec.aim --max-weights 512MiB --max-steps 8192` | Builds [a larger `net` program](../onnx-net-23.md#większe-sieci) (guide in Polish). The default limits are 64 MiB of weights with the graph and 2048 operations. |
| `aim verify siec.aim --against wzorzec.onnx --cases dane.npy` | [Compares a `net` program with a model](../onnx-net-23.md#jak-ocenić-wynik) on your data, layer by layer (guide in Polish). Exit code 1 means a difference and 2 a refusal or an inconclusive result. |
| `aim convert model.onnx --dim seq_len=32 -o siec.aim` | Turns a network saved for any length into [a `net` program for one length](../onnx-net-23.md#sieć-dla-dowolnej-długości) (guide in Polish). Pass the same option to `aim verify`. |
| `aim run siec.aim --tensor '[[2,-4,1,0]]'` | Runs a `net` program on the given input. With [several outputs](../onnx-net-23.md#kilka-wyjść) it prints a JSON object with the output names (guide in Polish). |
| `aim verify siec.aim --against wzorzec.onnx --require-branches` | Also exits with code 2 when a network has an [`if` condition](../onnx-net-23.md#warunek-if) and no sample took one of its branches (guide in Polish). |
| `aim build -O program.aim` | Saves [smaller program files](../optymalizacja.md) ending in `.opt.onnx` and `.opt.safetensors`. |
| `aim train program.aim` | [Trains](trening.md) the classifiers and saves two files for each, for example `program.rgb.onnx` and `program.rgb.safetensors`. |
| `aim profile program.aim --json` | [Measures time, size and process memory](../profilowanie.md). |
| `aim inspect program.onnx --json` | Gives [the properties of a program or classifier](../profilowanie.md). |
| `aim build -O --layout auto program.aim` | Chooses [the smaller matrix variant](../rzadkie-wagi.md) for each format. |
| `aim build --stream program.aim` | Saves [a model that works in chunks](../strumienie.md) ending in `.stream.onnx`, and its SafeTensors counterpart. |
| `aim run program.stream.onnx --chunk-size 64 --stdin` | Reads at most 64 bytes per chunk. Add `--live` if you accept output being printed early. |
| `aim evaluate program.onnx test.csv --model rgb --threshold 90` | [Evaluates a classifier](../ocena.md) on independent data and counts rejected decisions. |
| `aim replace program.onnx rgb nowy.safetensors` | Saves [a copy with a new classifier](../wymiana.md) and keeps the original. |
| `aim audit program.onnx program.updated.onnx --model rgb --require-change` | [Checks the scope of changes](../audyt.md). The `--require-change` option requires at least one weight or bias value to change. |
| `aim run program.stream.onnx --save-state sesja.state --bytes 100 1` | [Saves the state](../wznawianie.md) after a chunk without an end-of-data signal. |
| `aim run program.stream.onnx --resume sesja.state --bytes 100 255` | Resumes the same program and ends the input if `--save-state` is left out. |
| `aim tune program.aim --model sensor --hidden 0 4 8` | [Compares networks](../dobor.md) on validation data and exports the chosen classifier. |
| `aim promote program.stream.onnx sesja.state --model sensor --validate control.csv` | [Moves learned parameters](../promocja.md) to a new copy after an audit and validation. Use `--per-class` to check each class separately. |
| `aim run program.onnx "Łucja"` | Runs the model alone on text encoded in UTF-8. |
| `aim run program.safetensors --stdin --trace` | Reads bytes until the end of the stream and shows the network steps separately. Tracing is available in SafeTensors. |

The `build` and `train` commands replace earlier output files with the same names. Keep imported models in a separate folder. Paths in AIM code are relative to the source file. For example, in the `examples` folder, `"models/color.onnx"` points to [a classifier](../../examples/models/color.onnx). In strings, use the slash `/` or a double `\\`.

### Input and result

For sequential programs, `run` and `verify` without data use empty input. Choose at most one way of giving the data. The text `42` consists of bytes 52 and 50, while `--bytes 42` passes a single byte 42. For binary files, use `--stdin` in a shell that preserves raw bytes. The program prints exact bytes to stdout. Diagnostics go to stderr. Process exit code 0 means success, 1 an error in the program or a file, 2 a syntax error in the command. [ONNX model statuses](format.md) are a separate interface.

[Working with frames](../aim-4.0.md) covers `--target frames`, `--rows PLIK.csv`, `--rows-json`, `--precision`, saving the state and `train --batch N`.

[Planning](../aim-5.0.md) covers `check`, `build --target plan`, `train`, `run` and `verify` with `--jobs` and an optional `--deadline`. You can load the `--json` result into the [printer view](../widok-planu.md). You update the weights with `improve-plan` and check the result with `audit --model proposer`.

[Unit tests and program cases](test-programu.md) work in both weight formats. Run `aim test demos/tekst17/tekst.test.aim` for named function tests. The command `aim test PROGRAM.aim TESTY.csv` checks the output of the whole program.

Give full option names. Abbreviations, for example `--rows-j`, end with an error and code 2, so a typo does not turn on a different option. `run --rows PLIK.csv` and `verify --rows PLIK.csv` read the same records from a file. `verify` also compares both formats. To check expected results, use `aim test`.

## The compiler in one file

[The packaging script](../../tools/package_aim.py) creates a portable `.pyz` archive of the Python code. Run the following commands in the repository folder.

```powershell
.\.venv\Scripts\python.exe .\tools\package_aim.py --output .\dist\aim-26.0.pyz
.\.venv\Scripts\python.exe .\dist\aim-26.0.pyz --version
.\.venv\Scripts\python.exe .\dist\aim-26.0.pyz verify .\examples\train.aim --bytes 230 32 55
```

The last command returns `2`. To move the tool, copy the `.pyz` file and `requirements.txt`. On the other machine, install the dependencies in a Python environment. To compile your own program, include its source, the imported models and any CSV files. To run a finished program, choose just one [output file](format.md).

## Downloading, binding and running GGUF (`qwen2`)

The `aim gguf fetch`, `aim gguf bind` and `aim gguf run` commands (as well as `aim run`) download a `qwen2` GGUF v3 model, bind it without copying weights into a `domain "aim.gguf" 1` graph (types `F32`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), and execute it after checking SHA-256 digests:

```sh
python aim.py gguf fetch Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf -o qwen25.gguf
python aim.py gguf bind qwen25.gguf -o qwen25.aim
python aim.py check qwen25.aim
python aim.py run qwen25.aim --tensor "[1, 2, 3]" --json
python aim.py gguf run qwen25.aim --prompt "Cześć!" --max-tokens 16
```

The `--tokens` and `--tensor` options accept exact token IDs, while `--prompt` applies the `qwen2` pre-tokenizer and BPE vocabulary stored in the GGUF header. The Python CPU executor streams and unpacks quantized matrices from disk at every step so it does not load the entire model as FP32 into RAM (for a 1.5B model this takes roughly 10–25 s per token and is intended for reference verification and short checks; use the in-memory WebAssembly SIMD128 kernel for interactive generation).

## Guides by release

**AIM 18.0** · [Units and ranges](miary-18.md) · [Data in JSON](../schemat.md) · [Record tests](test-programu.md#records-with-field-names-in-a-test-file)

**AIM 17.0** · [Guide](../aim-17.md) · [aim learn](../nauka-17.md) · [Your own phrases](../trasy-17.md) · [aim serve](../serwer-16.md) · [aim history](../historia-16.md)

**AIM 16.0** · [REST catalogue and new settings](../rest-16.md) · [aim tool](../../demos/spacer/README.md) downloads a JSON response after you agree to a specific read. In the current source code, run `python aim.py tool --settings demos/spacer/settings.json --ask "Kiedy na spacer w Warszawie?"`. The question means "When to go for a walk in Warsaw?". The command on its own shows a proposal without contacting the network. Add `--fixture demos/spacer/przyklad.json` for an offline trial, or `--live` for one read after confirmation.

**AIM 15.0** · [Guide and examples](../aim-15.md) · [aim evolve and aim diff --project](../ewolucja.md)

**AIM 14.0** · [aim pack --from-csv](../tabela.md) · [aim schema and aim action](../schemat.md) · [aim csv-check](../kolumny.md)

**AIM 13.0** · [Guide and examples](../aim-13.md) · [aim pack](pakowanie-html.md) · [aim diff](../porownanie-13.md) · [aim generation](../pokolenia.md) · [aim devices and run --device](../urzadzenia.md)

**AIM 12.0** · [aim agree](../reguly12.md) · [adapter and probe](../adaptery.md) · [chat](../czat12.md)

**AIM 11.0** · [aim chat](../pamiec-10.1.md) learns names after confirmation. [Check a candidate](../kandydat-10.2.md), [export the weights or undo a change](../wersje-11.md). [aim study](../proba-11.md) is for a separate assessment of usefulness. Chat and general learning are experimental.

**AIM 10.0** · [aim offers](../oferty.md) compares costs, [aim resolve](../braki.md) explains the effect of missing data, [aim evidence](../dowody.md) checks quotations. In your browser, try the [Playground](playground.md) or the [full catalogue](../katalog.md).

**AIM 9.0** · [Explaining decisions with aim why](../dlaczego-nie.md) · [Stable aim text commands](../tekst-edytor.md) and [training from an .aim declaration](../tekst-model.md). `aim text studio` opens the experimental [Notepad](../notatnik.md). The context network is experimental. To see the details of the options, use `aim text --help` and `aim text scan --help`.

**AIM 8.0** · [Named ports and lengths](../porty-7.md), [batches with the --shared parameter](../partie-7.md), [aim cost](../koszt-modelu.md), [aim bundle and aim inspect KATALOG](../pakiet.md). [Migration from 7.0](../aim-7.0.1.md).

**AIM 7.0** · [Joining steps](../aim-7.0.md), [the generator](../generowanie.md) and [raster](../raster.md) work with `check`, `build`, `test`, `verify`, `inspect` and `run`. For a card or an image, pass one record through `--bytes` or `--stdin`. The command `aim writer --help` describes training, tracing and auditing.

**AIM 6.0** · `aim build` recognises [record, decide](aim-6.0.md) and [recognize](../odczyt.md) from the source code. Use `aim inspect MODEL`, `aim run MODEL --rows DANE.csv --json`, `aim verify ŹRÓDŁO.aim --rows DANE.csv --json` and `aim reader --help`. An error in a row gives exit code 1. Check the `status` of every response.
