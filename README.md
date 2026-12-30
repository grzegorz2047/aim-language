# AIM Language

**English** · [Polski](README.pl.md)

**Write a rule in a few lines and get a ready-made calculator that works offline.**

AIM is a small programming language. You describe what a program should answer, for example "a parcel up to 500 g costs 9 zł, a heavier one costs 15 zł". AIM checks the answers against your own examples and turns the program into a single file. You can choose between:

- **an HTML page** with a form that you open in a browser and send to someone like any other file,
- **an ONNX model**, a file in a format used for neural networks. You can run it in your own program without installing AIM.

Rules like these need no training and no graphics card. When rules are not enough, for example to recognise colours, you can add a small neural network trained on data from a CSV file.

## Try it in your browser

There is nothing to install. Everything is computed on your device. The home page, the playground and the catalogue open in English or Polish, depending on your browser. The example programs and the apps are in Polish.

- **[Start the course](https://grzegorz2047.pl/aim-language/kurs.html)**. Short lessons with code you can change right away.
- **[Write your own program](https://grzegorz2047.pl/aim-language/playground.html)** and download the finished model.
- **[Browse the examples](https://grzegorz2047.pl/aim-language/katalog.html)** and try them on your own data.

## Your first program: what does delivery cost?

Suppose delivery of a parcel up to and including 500 g costs 9 zł, and a heavier one costs 15 zł (złoty, the Polish currency). The calculator you are about to make shows the price for the weight you enter.

The code on this page uses Polish names: `dostawa` means delivery, `Paczka` means parcel and `masa_g` is the weight in grams. You can use your own names. AIM commands print their messages in Polish.

**Before you start,** [install AIM](#installation). The command `aim --version` should print the version number. In the same terminal window, create an empty folder and go to it.

```sh
mkdir dostawa
cd dostawa
```

Save two UTF-8 files in it. In Notepad, choose **All files** as the type when saving, otherwise you get `dostawa.aim.txt`.

**1. Write the rule in `dostawa.aim`.** The field `masa_g` accepts a whole number from 1 to 5000. The `frame` block computes the answer for one parcel, and `output 8` allows an answer of up to 8 bytes. `u16le` is a number type from 0 to 65535, and `1..=5000` narrows that range.

```aim-record
record Paczka {
    masa_g: u16le in 1..=5000
}
frame p: Paczka output 8 {
    if p.masa_g <= 500 {
        print "9 zł"
    } else {
        print "15 zł"
    }
}
```

**2. Check the price boundary.** In `dostawa.test.csv`, write three pairs of input data and expected answers, without a header.

```csv
{"masa_g":499},"9 zł"
{"masa_g":500},"9 zł"
{"masa_g":501},"15 zł"
```

```sh
aim test dostawa.aim dostawa.test.csv
```

The expected result is `3/3 zgodne`, which means that 3 of 3 answers match. Give both file names. `aim test` on its own looks for [tests of another kind](docs/en/aim-222.md) and ends with an error here.

**3. Create the offline form.**

```sh
aim pack dostawa.aim --examples dostawa.test.csv -o dostawa.html
```

AIM compares the answers with your tests once more and saves a form with the example inputs. If any answer differs, no file is created. Open `dostawa.html` in a browser. You will see the first example with a weight of `499` g. Enter `500`, then `501`, and watch the price change from `9 zł` to `15 zł`. To share the calculator, you only need to send the HTML file.

**4. Change the prices.** Edit the boundary and the prices in `dostawa.aim`. A longer answer, for example `12,99 zł`, needs a higher limit. In that case change `output 8` to `output 16`. Polish letters take two bytes each. In `dostawa.test.csv`, change the weights and the expected answers. If the boundary moves to 2000 g, for example, check 1999, 2000 and 2001 g. **Tests with the old weights may pass even though the new boundary is wrong.** Take the expected answers from your price list, not from the program's output.

Then repeat `aim test` and `aim pack`. Give a new name in `-o`, for example `dostawa-2.html`, because AIM does not overwrite an existing file. Open the new form and check the same three weights in it.

**Model files.** The calculator does not need them. To use the model in another program, `aim build dostawa.aim` saves `dostawa.onnx` and `dostawa.safetensors`. These files do not update themselves, so repeat `aim build` after every change to `dostawa.aim`.

[How the form works](docs/en/pakowanie-html.md) · [Add units and a choice between g and kg](docs/en/miary-18.md#accept-grams-or-kilograms) · [Check which tests were run](docs/en/aim-222.md)

## Installation

You need Python 3.10 or newer and an internet connection to download the libraries. [Download the project as a ZIP](https://github.com/grzegorz2047/aim-language/archive/refs/heads/main.zip), unpack it and open a terminal in the folder that contains `aim.py`.

On Windows, use PowerShell.

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;" + $env:Path
python -m pip install .
aim --version
```

On Linux and macOS:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
aim --version
```

[What to do in a new terminal window, and the list of commands](docs/en/cli.md#installing-the-aim-command)

## Examples worth a look

These pages are in Polish.

| Example | What you will see |
|---|---|
| [Photo mosaic](https://grzegorz2047.pl/aim-language/mozaika.html) | A photo turns into a bead pattern with a list of the colours you need. |
| [Rysik (stylus)](https://grzegorz2047.pl/aim-language/rysik.html) | You draw a simple symbol, and the program recognises it and turns it into a smooth icon. |
| [What should I cook today?](https://grzegorz2047.pl/aim-language/okruch.html) | A plan for two meals from what you have in the kitchen. |
| [Docinka (cutting plan)](https://grzegorz2047.pl/aim-language/docinka.html) | A plan for cutting strips of wood that makes use of offcuts. |
| [When should I go for a walk?](https://grzegorz2047.pl/aim-language/spacer.html) | The program downloads the forecast and finds the nearest two hours with the lowest risk of rain. |
| [Find sound in a recording](https://grzegorz2047.pl/aim-language/nagrania.html) | You jump straight to the places where something can be heard. |

This program joins an order number that was copied from two lines.

```aim
import "std:text"

fn scal_numer(kopia: text) -> text {
    return remove_spaces(normalize_spaces(kopia))
}

print scal_numer(input)
```
<!-- output: "ZAM-0073/Ł" -->
<!-- input: "ZAM-00\n 73/Ł" -->

`ZAM-00` followed by ` 73/Ł` on the next line becomes `ZAM-0073/Ł`. [Run it in the course](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia).

## Fixes in 25.0.1

If a `frame`, `raster` or `decide` program multiplies the result of integer division, [check when to rebuild your ONNX file](docs/en/aim-25.md#fixes-in-2501). For `raster` and `decide`, the error could occur even without setting `B=1`. Also regenerate decision forms with optional fields if a `require` condition excludes some of their values.

## What's new in 25.0

- **Choosing the best offer.** Put prices and delivery times in arrays, and the program [returns the number of the best offer](docs/en/aim-6.0.md#choosing-an-offer-by-index). You can [turn it into an HTML form](docs/en/pakowanie-html.md) checked against your examples.
- **Shorter code from an ONNX model.** `aim convert` [writes repeated calculations as a single function](docs/en/funkcje-net-25.md). It also checks whether the weights can be stored in fewer bytes without changing a single bit.
- **Larger ONNX graphs.** The `--multi` option shows [a model with several inputs and memory](docs/en/multi-net-25.md) and rebuilds the same graph when you have all the weights. It does not check the model's calculations yet.

Programs from 24.0.1 work without changes. [First steps and limits](docs/en/aim-25.md) · [Full list of changes](https://github.com/grzegorz2047/aim-language/releases/tag/v25.0) · [Guides to earlier versions, in Polish](docs/przewodniki.md)

**Do you have ONNX files built with AIM 24.0 or earlier?** Some of them could return wrong results in ONNX Runtime 1.24.4. [Check whether this affects your file](https://github.com/grzegorz2047/aim-language/releases/tag/v24.0.1).

## Where to go next

| I want to | Guide |
|---|---|
| Learn step by step | [Course with exercises](https://grzegorz2047.pl/aim-language/kurs.html) |
| See short code examples | [AIM by example](docs/en/jezyk-w-przykladach.md) |
| Test my programs | [Tests](docs/en/test-programu.md) |
| Make a form with units | [Units and ranges](docs/en/miary-18.md) |
| Clean up or check text | [Text library](docs/en/std-text.md) |
| Train a small network on a CSV file | [Training](docs/en/trening.md) |
| Get "I don't know" instead of a guess | [Rules and models together](docs/en/hybrydy.md) |
| Run a model without AIM | [Format and execution](docs/en/format.md#running-onnx-on-its-own) |
| See all commands | [Commands and installation](docs/en/cli.md) |
| Look up the exact rules of the language | [Specification](docs/en/specyfikacja.md) |
| Find out what is inside a model file | [How an AIM model works](docs/en/jak-dziala.md) |

Pages that have not been translated yet are in Polish.

## What AIM does not do

- **It is not a language model like ChatGPT.** It creates small programs with a clearly defined task.
- **It does not replace a general-purpose programming language.** A program has a fixed amount of memory and a step limit. There is no recursion.
- **It does not train large networks.** Training covers small classifiers. Such a network can be wrong, so check it on your own data.
- **Some examples are experiments.** This includes learning from corrections and conversations with an assistant.

[When AIM is a good choice](docs/en/zastosowanie.md)

## Project development

You can run the research tools below from the source code. They are not part of the installed AIM. The GPU results come from specific tests on one device. Most of these pages are in Polish.

- [Loading Qwen4 experts on demand](docs/eksperci-25.md) rebuilds the GGUF blocks chosen by the router and uses the llama.cpp CPU kernels. The experiment needs a separate bridge for Windows.
- Dev5 adds [an expert buffer with a RAM limit](docs/bufor-25.md). We compared [eight Qwen4 steps](docs/trasy-25.md) with llama.cpp on the CPU, and [the repeatability of calculations on Intel Arc](docs/matmul-25.md).
- In Dev6 we study [a reversible way to store expert weights](docs/grupy-25.md), [matching SwiGLU neurons](docs/neurony-25.md), [FFN subspaces](docs/podprzestrzenie-25.md) and [SmolLM2 generation on Intel Arc](docs/smol-25.md).
- In Dev6.7 you can look at [similar parts of large ONNX graphs](docs/funkcje-aimonnx-25.md) and [SmolLM2 running on the GPU](docs/tekst-smol-25.md). The original ONNX file is used by default.
- [Opt-in SmolLM2 on SYCL](docs/en/smol-sycl.md) covers building the library, preparing weights and checking answers against ONNX on Intel Arc 130V. In [a test on one laptop](docs/en/smol-sycl.md#speed-and-memory-of-the-current-library) with two prompts, the warmed-up SYCL mode generated on average 31–34% more tokens per second than the original ONNX model run through DirectML. Peak process memory was about half as high, and the answers matched ONNX exactly. The program runs only on this card with one driver version. AIM still uses ONNX by default.

[How to run the tests](docs/en/jak-dziala.md#tests) · [Conformance suites, in Polish](conformance/README.md) · [Work history, in Polish](docs/postepy.md)

## License

Copyright 2026 grzegorz2047. The project is available under the [Apache License 2.0](LICENSE). The UCI digits dataset is downloaded separately and has its own CC BY 4.0 license, described in the [guide to digits](docs/en/cyfry.md).
