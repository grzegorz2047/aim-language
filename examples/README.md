# AIM example programs

**English** · [Polski](README.pl.md)

The easiest way to try them is [in your browser](https://grzegorz2047.pl/aim-language/katalog.html), with nothing to install. Choose a program, change the data and run it.

On your own computer, [install AIM](../README.md#installation) and type this in the main project folder:

```sh
aim run examples/greet.onnx Ola
```

You will see `Cześć, Ola!`, which means "Hi, Ola!". After you change the code in `greet.aim`, build the program again with `aim build examples/greet.aim`.

Each folder in the tables has a link to its guide. Most guides are in Polish. Folders named `lab`, `use` and `roadmap` come from successive stages of development, and the number is usually a trial or version number.

## Start here

| Example | What it does |
|---|---|
| [hello.aim](hello.aim) | The shortest program. It prints one line of text. |
| [greet.aim](greet.aim) | Reads a name and prints a greeting in Polish. |
| [dostawa.aim](dostawa.aim) | Gives a delivery price that depends on the weight of a package. The file `dostawa.test.csv` contains tests. |
| [calc.aim](calc.aim) | The sum and difference of two numbers. |
| [functions.aim](functions.aim) | Your own functions. The smallest and the largest of the given numbers. |
| [sort.aim](sort.aim) | An array in which the program sorts up to eight numbers. |
| [histogram.aim](histogram.aim) | Counts zeros, ones, twos and threes. |
| [count.aim](count.aim) | Counts the capital letters A in a text. |
| [spaces.aim](spaces.aim) | Leaves one space in place of several. |
| [parity.aim](parity.aim) | Checks whether the number of ones is even. |

## A neural network inside a program

| Example | What it does | Guide |
|---|---|---|
| [color.aim](color.aim) | Asks a ready network for the name of a colour. The network is in the `models` folder. | [Read](../docs/en/jezyk-w-przykladach.md) |
| [hybrid.aim](hybrid.aim) | Two networks judge the same colour. When their joint score is below 80%, the program says it does not know. | [Read](../docs/en/hybrydy.md) |
| [train.aim](train.aim) | Trains a network on a small table, `data/colors.csv`. | [Read](../docs/en/trening.md) |
| [digits](digits) | Reading digits from 8 × 8 images and correcting the model after a mistake. | [Read](../docs/en/cyfry.md) |
| [symbols](symbols) | Plus, minus and times signs. Compares weaker and better training. | [Read (Polish)](../docs/symbole.md) |
| [adaptive](adaptive) | A model that improves while it runs. | [Read (Polish)](../docs/aim-3.0.md) |
| [tuning](tuning) | AIM chooses the size of the network by itself. | [Read (Polish)](../docs/dobor.md) |
| [quality](quality) | Files for practising how to evaluate and replace a model. | [Read (Polish)](../docs/ocena.md), [more](../docs/wymiana.md) |
| [models](models) | Ready networks for `color.aim` and `hybrid.aim`. | [Read (Polish)](../docs/modele.md) |
| [data](data) | Tables of colours for training and for checking. | [Read](../docs/en/trening.md) |

## Larger programs

| Example | What it does | Guide |
|---|---|---|
| [modules](modules) | A program split into three files joined with `import`. | [Read (Polish)](../docs/moduly.md) |
| [frames](frames) | Many records at once. An error in one does not spoil the others. | [Read (Polish)](../docs/ramki.md) |
| [batch](batch) | One run gives results for many rows. | [Read (Polish)](../docs/partie-7.md) |
| [pipeline](pipeline) | Several models joined into one file. | [Read (Polish)](../docs/karta.md) |
| [decisions](decisions) | Choosing the best option, for example what to pack into a crate. | [Read](../docs/en/aim-6.0.md) |
| [planning](planning) | Splitting orders between two printers before a deadline. | [Read (Polish)](../docs/aim-5.0.md) |
| [recognition](recognition) | A number read from images, where a check digit reveals a mistake. | [Read (Polish)](../docs/odczyt.md) |
| [generation](generation) | A short message made from a number and a time. | [Read (Polish)](../docs/generowanie.md) |
| [raster](raster) | Images calculated from a few numbers: an aurora and a chart. | [Read (Polish)](../docs/raster.md) |
| [indicator](indicator) | An indicator light that ignores a single flash. | [Read (Polish)](../docs/wskaznik.md) |
| [offers](offers) | Comparing two subscriptions with fees. | [Read (Polish)](../docs/oferty.md) |

## A network written as code

| Example | What it does | Guide |
|---|---|---|
| [net/energia.aim](net/energia.aim) | The smallest `net` program. The sum of the squares of three numbers. | [Read (Polish)](../docs/onnx-net-23.md) |
| [net/glosnosc.aim](net/glosnosc.aim) | A network with an `if` condition. Turns down a signal that is too loud and leaves a quiet one unchanged. | [Read (Polish)](../docs/onnx-net-23.md#warunek-if) |
| [net/pomiar.aim](net/pomiar.aim) | A network with two outputs. Gives the highest and the average loudness of a signal. | [Read (Polish)](../docs/onnx-net-23.md#kilka-wyjść) |
| [net/uwaga](net/uwaga) | Two attention heads, the parts of a language model that pick the important words. One has random weights, the other finds the last repetition of a word. The code is in three files, and functions call other functions. | [Read](../docs/en/funkcje-net-25.md) |

## Small apps

| Example | What it does | Guide |
|---|---|---|
| [lab6](lab6) | Sorts notes after a meeting. | [Read (Polish)](../docs/laboratorium-6.md) |
| [lab7](lab7) | Ogonek. Adds Polish letters with accents. | [Read (Polish)](../docs/laboratorium-7.md) |
| [lab8](lab8) | Dublety. Finds photos that are almost the same. | [Read (Polish)](../docs/laboratorium-8.md) |
| [lab9](lab9) | Pauza. Shortens silence in a recording. | [Read (Polish)](../docs/laboratorium-9.md) |
| [lab10](lab10) | Rysik. Turns a sketch into an icon. | [Read (Polish)](../docs/laboratorium-10.md) |
| [lab5](lab5) | A bead mosaic made from a photo. | [Read (Polish)](../docs/laboratorium-5.md) |
| [lab3](lab3) | A game about a shoal of fish. AIM steers every fish. | [Read (Polish)](../docs/laboratorium-3.md) |
| [lab4](lab4) | An aurora drawn pixel by pixel. | [Read (Polish)](../docs/laboratorium-4.md) |
| [text9](text9) | A text editor that corrects Polish. | [Read (Polish)](../docs/tekst-edytor.md) |
| [roadmap10](roadmap10) | A chat about a travel plan and a night shift calculator. | [Read (Polish)](../docs/czat-podroz.md), [more](../docs/nocna-zmiana.md) |
| [use10](use10) | Kitchen supplies, the size of a cake tin and searching a set of rules. | [Read (Polish)](../docs/uzytkowe-10.md) |
| [use11](use11) | Unit prices, a washing machine log and what happens when the clock is set back. | [Read (Polish)](../docs/uzytkowe-11.md), [more](../docs/zegar.md) |
| [use13](use13) | Eight short tasks, for example a bus departure, recipe measures and checking that an entry was really added to a list. | [Read (Polish)](../docs/aim-13.md) |

## Measurements and trials

| Example | What it does | Guide |
|---|---|---|
| [lab](lab) | The first print shop planner and its measurements. | [Read (Polish)](../docs/laboratorium.md) |
| [lab2](lab2) | Drawing digits in a text file. Other examples use its network. | [Read (Polish)](../docs/laboratorium-2.md) |
| [lab11](lab11) | A trial of adapting Rysik to one person. | [Read (Polish)](../docs/laboratorium-11.md) |
| [lab12](lab12) | The longest task time that still meets the deadline. Compared with C. | [Read (Polish)](../docs/laboratorium-12.md) |
| [lab13](lab13) | Results of the Duet trial, where Qwen reads a note and AIM makes the plan. | [Read (Polish)](../docs/laboratorium-13.md) |
| [benchmarks](benchmarks) | A fixed set of programs for comparing AIM versions. | [Read (Polish)](../docs/baseline.md) |
| [performance](performance) | The run time of whole programs. | [Read (Polish)](../docs/aim-4.0.md) |
| [cost](cost) | The cost of the Ogonek model: its size and number of operations. | [Read (Polish)](../docs/koszt-modelu.md) |
| [evaluation9](evaluation9) | The protocol and results of the version 9 evaluation. | [Read (Polish)](../docs/ocena-9.md) |
| [usability9](usability9) | Tasks for a trial with users. | [Read (Polish)](../docs/proba-uzytkownikow.md) |
| [roadmap](roadmap) | Prototypes made while planning later versions. | [Read (Polish)](../docs/plan-6.0.md) |
| [roadmap12](roadmap12) | A trial of understanding different questions and of rules that agree. | [Read (Polish)](../docs/proba-regul-12.md), [more](../docs/proba-fraz-12.md) |
| [roadmap13](roadmap13) | A trial of predicting packing time. | [Read (Polish)](../docs/paczki-13.md) |

## Files next to the programs

- `.aim` is the code that you can read and change.
- `.safetensors` and `.onnx` files with the same name as a program are that program after `aim build`. Other files of these types hold weights or ready networks.
- `.test.csv` contains data and expected results for `aim test`.
- `reference.c` and `bench.py` are used for measurements. You do not need them to run the program.
