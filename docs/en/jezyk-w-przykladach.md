# AIM by example

**English** · [Polski](../jezyk-w-przykladach.md)

You can copy and run every piece of code on this page. The project tests check the results shown here. If you are just starting, first build the [delivery calculator](../../README.md#your-first-program-what-does-delivery-cost). To try the code without installing anything, use the [editor](https://grzegorz2047.pl/aim-language/playground.html).

Run the commands that start with `.\aim.cmd` on Windows, in the project folder. After [installation](cli.md) you can write `aim` instead.

## Calculator

This program prints the sum, a space and the difference. The result can go above 255 or below zero.

```aim
let a: u8 = 10
let b: u8 = 250
print a + b
print " "
print a - b
```
<!-- output: "260 -240" -->

The ready-made [calc.aim](../../examples/calc.aim) reads pairs of bytes while it runs. Compile it once and run it with different numbers.

```powershell
.\aim.cmd --version
.\aim.cmd build .\examples\calc.aim
.\aim.cmd run .\examples\calc.onnx --bytes 10 250           # 260 -240
.\aim.cmd run .\examples\calc.safetensors --bytes 255 1    # 256 254
```

The `--bytes` option passes each number from 0 to 255 as one byte. The text argument `10` passes two UTF-8 bytes, one for the digit `1` and one for the digit `0`. See the [examples of calculations and overflow handling](../liczby.md) and the [description of how the arithmetic circuit works](../arytmetyka.md).

## A program with memory

[parity.aim](../../examples/parity.aim) tells you whether the text contained an odd number of `1` characters. A flag changes its value at each such character. The other bytes do not change it. The program prints `nieparzysta` for odd and `parzysta` for even.

```aim
let odd = false
for b in input {
    if b == "1" {
        odd = !odd
    }
}
if odd {
    print "nieparzysta"
} else {
    print "parzysta"
}
```
<!-- output: "parzysta" -->
<!-- input: "101" -->

```powershell
.\aim.cmd run .\examples\parity.onnx 101           # parzysta
.\aim.cmd run .\examples\parity.onnx 111           # nieparzysta
.\aim.cmd run .\examples\greet.safetensors "Łucja" # Cześć, Łucja!
.\aim.cmd run .\examples\spaces.onnx "a    b   c"  # a b c
.\aim.cmd run .\examples\count.onnx BANANA         # 3
.\aim.cmd run .\examples\hello.safetensors --trace
```

Both inputs of the parity test have the same length and the same last character. The result depends on the state remembered while reading. For SafeTensors, the `--trace` option shows the step number, the input position, the indices of the active state components and the event on stderr. The normal result goes to stdout. Instead of a text argument you can give `--stdin` to read bytes until the end of the stream.

## Memory and loops

Each cell of the array below holds one number. The program starts from the length of the array and lowers the index by one before each read. The result is `247`.

```aim
let values: [u8; 3] = [7, 4, 2]
let i: u8 = len(values)
while i > 0 limit 3 {
    i = wrap(i - 1)
    print values[i]
}
```
<!-- output: "247" -->

The ready-made [sort.aim](../../examples/sort.aim) uses insertion sort on up to eight numbers from 0 to 255. [histogram.aim](../../examples/histogram.aim) counts how many times the values 0, 1, 2 and 3 occur. Every run starts with fresh memory.

```powershell
.\aim.cmd --version
.\aim.cmd build .\examples\sort.aim
.\aim.cmd run .\examples\sort.onnx --bytes 7 0 2 255 3 80 7 1
.\aim.cmd run .\examples\histogram.safetensors --bytes 2 0 2 3
```

Sorting returns `0 1 2 3 7 7 80 255`. The histogram returns `1 0 2 1`, because the number 2 occurred twice and the number 1 did not occur at all. The [guide to memory](../pamiec.md) shows how to check indices and choose a loop limit.

## Functions

The function `larger` receives two bytes and returns the larger one. In the loop we compare each byte with the largest value read so far. For the text `ABC` the model prints `67`, which is the byte value of the letter `C`.

```aim
fn larger(a: u8, b: u8) -> u8 {
    if a > b { return a }
    return b
}

fn main() {
    let best: u8 = 0
    for b in input {
        best = larger(best, b)
    }
    print best
}
```
<!-- output: "67" -->
<!-- input: "ABC" -->

The full example [functions.aim](../../examples/functions.aim) computes the minimum, the maximum and the range. To run it, enter the commands below in PowerShell.

```powershell
.\aim.cmd build .\examples\functions.aim
.\aim.cmd run .\examples\functions.onnx --bytes 12 4 25 9
.\aim.cmd run .\examples\functions.safetensors --bytes 12 4 25 9
```

In both cases the result is `min = 4, max = 25, rozstęp = 21`, where `rozstęp` means range. The [guide to functions](../funkcje.md) also shows logical arguments, local variables, procedures and error handling.

## Processing text in the browser

[Open the text filter](https://grzegorz2047.pl/aim-language/kurs.html#filtr), type `A 1 2` and choose **Wypróbuj kod** (Try the code). You get `A12`. After you open the editor, the same button is labelled **Uruchom** (Run).

```aim
import "std:text"

let kod = remove_spaces(input)
print kod
```
<!-- output: "A12" -->
<!-- input: "A 1 2" -->

The expression `remove_spaces(input)` removes ordinary spaces. Only `print kod` prints the result. After [installation](cli.md), check the functions and the whole program in the repository folder.

```sh
aim test demos/tekst17/tekst.test.aim
aim test demos/tekst17/filtr.aim demos/tekst17/filtr.test.csv
```

Both commands should print `8/8 zgodne` (8 of 8 match). [Write your own test](test-programu.md) · [About the standard library](std-text.md) · [Tidy up spacing](https://grzegorz2047.pl/aim-language/kurs.html#odstepy) · [Pick out digits](https://grzegorz2047.pl/aim-language/kurs.html#cyfry)

## Your own text functions and tests

[Join an order number split across two lines](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia). The function returns a value. The caller decides where to use it.

```aim
import "std:text"

fn scal_numer(kopia: text) -> text {
    return remove_spaces(normalize_spaces(kopia))
}

print scal_numer(input)
```
<!-- output: "ZAM-0073/Ł" -->
<!-- input: "ZAM-00\n 73/Ł" -->

[See the tests of this function](../../demos/tekst172/numery.test.aim). Each row of the table checks the result and also checks that cleaning it again leaves it unchanged. In the repository folder, run `aim test demos/tekst172` (12 assertions) or `aim test` (all `*.test.aim` files). The command `aim test demos/tekst172 -k numery --json` selects a test by name and creates a report for CI.

[How to write your own functions](../funkcje.md) · [Lesson on assertions](https://grzegorz2047.pl/aim-language/kurs.html#testy-funkcji)

## Calling a trained model

Save this example in the main folder of the repository. The classifier takes three numbers from the range 0–255, one for each component of an RGB colour. Class 2 means red. The program prints `czerwony` (red) or `inny kolor` (another colour).

```aim
model color from "examples/models/color.safetensors"

if color(230, 32, 55) == 2 {
    print "czerwony"
} else {
    print "inny kolor"
}
```
<!-- output: "czerwony" -->

The full example [color.aim](../../examples/color.aim) reads one group of three bytes after another. For the six numbers below it returns `czerwony` and then `niebieski` (blue), each on its own line.

```powershell
.\aim.cmd inspect .\examples\models\color.safetensors
.\aim.cmd build .\examples\color.aim
.\aim.cmd run .\examples\color.onnx --bytes 230 32 55 42 71 238
.\aim.cmd run .\examples\color.safetensors --bytes 230 32 55 42 71 238
```

The folder [examples/models](../../examples/models) contains the trained classifier, and [examples](../../examples) contains the whole compiled program. To run it, you only need one output file and a suitable runtime. The [guide](../modele.md) explains how to import from SafeTensors and ONNX, repeat the training on a CPU and prepare your own weights.

## Training from a CSV file

Save this example in the main folder of the repository. The classifier learns six colours from the three RGB components. For a red pixel it returns the class index `2`.

```aim
model classifier {
    input 3
    hidden 12 relu
    output 6
}

train classifier from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
    validate "examples/data/colors_test.csv"
}

print classifier(230, 32, 55)
```
<!-- output: "2" -->

The [ready-made program](../../examples/train.aim) reads one pixel after another from the input. The `build` command trains the classifier on the CPU and creates a program with the weights built in. It also saves the classifier separately so that you can use it again. The `train` command saves only the classifiers. The example works locally and does not need to download any data.

```powershell
.\aim.cmd build .\examples\train.aim
.\aim.cmd run .\examples\train.onnx --bytes 230 32 55 42 71 238
.\aim.cmd inspect .\examples\train.classifier.safetensors
```

The result is the numbers `2` and `4` on separate lines. The [guide to training](trening.md) describes the CSV format, validation on a separate dataset and the use of saved weights in another program.

## When the program answers "I don't know"

Both classifiers in this example know six colours. For a grey pixel, each of them points to a different class. The program accepts the answer of the ensemble only when the score of the chosen class reaches 80%. Otherwise it prints `nie wiem` (I don't know). Save the example in the main folder of the repository.

```aim
model neural from "examples/models/color.onnx"
model linear from "examples/models/color_alt.safetensors"
ensemble colors = [neural, linear]

let (id, score) = colors(128, 128, 128)
if score >= 80 {
    print id
} else {
    print "nie wiem"
}
```
<!-- output: "nie wiem" -->

The [full example](../../examples/hybrid.aim) reads one pixel after another from the input and adds a percentage score. You can run it in both formats.

```powershell
.\aim.cmd build .\examples\hybrid.aim
.\aim.cmd run .\examples\hybrid.onnx --bytes 230 32 55 128 128 128 42 71 238
.\aim.cmd run .\examples\hybrid.safetensors --bytes 230 32 55 128 128 128 42 71 238
```

The output says red, I don't know and blue.

```text
czerwony 98%
nie wiem 33%
niebieski 99%
```

The percentage comes from the scores of the models. You need to check on data from your intended use whether it matches the real accuracy. The [guide to hybrid decisions](hybrydy.md) shows how the score is computed, how to choose the threshold and how to reuse variables in a loop.

## Checking a program before saving it

The `check` command checks the syntax, types, limits, models and CSV files without training. The `verify` command compiles the program in memory and compares the result for the given input in both formats, with and without optimisation. The [guide to checking](../sprawdzanie.md) also shows how to read the errors.

```powershell
.\aim.cmd check .\examples\train.aim
.\aim.cmd verify .\examples\sort.aim --bytes 7 0 2 255 3 80 7 1
```

## Smaller output files

The `-O` option saves a smaller program as `.opt.onnx` and `.opt.safetensors`. For sorting, the size of the ONNX file dropped from 2,431,485 to 608,991 bytes. The compiler keeps the learned parameters of the classifiers. The [optimisation guide](../optymalizacja.md) describes how the weights are stored and compares the sizes.

```powershell
.\aim.cmd build -O .\examples\sort.aim
.\aim.cmd run .\examples\sort.opt.onnx --bytes 7 0 2 255 3 80 7 1
```

## Syntax

| Code | What it does |
|---|---|
| `print "tekst"` | Prints UTF-8 bytes. Strings support JSON escape sequences, including `\n` and `\"`. |
| `let seen = false` | Declares a logical flag at the top level. The initial value is `true` or `false`. |
| `let x: i8 = -3` | Declares a signed number. Unsigned types have the prefix `u`. |
| `let sum = x + 5` | Chooses the number of bits to fit the range of the result. |
| `x = wrap(x - 1)` | Stores only the bits that fit in the type of the variable. |
| `if x >= 0 { print x }` | Compares numbers and prints the result in decimal. |
| `fn inc(x: u8) -> u9 { return x + 1 }` | Defines a function with one argument and a numeric result. |
| `let y = inc(255)` | Stores the result of the call in a variable. |
| `fn show(x: u8) { print x }` | Defines a procedure. Call it as a separate statement, for example `show(7)`. |
| `fn main() { … }` | Optional entry point. You can also write statements at file level and leave out `main`. |
| `model color from "models/color.onnx"` | Loads a classifier at compile time. The path is relative to the source file. |
| `model color { input 3 hidden 12 relu output 6 }` | Defines a classifier to be trained in AIM. |
| `train color from "colors.csv" { epochs 250 learning_rate 0.5 }` | Trains the model on CSV data during the build. |
| `let id = color(42, 71, 238)` | Stores the number of the class with the highest score. In a tie it chooses the lowest number. |
| `ensemble colors = [neural, linear]` | Combines classifiers with matching inputs and classes by averaging the softmax scores separately for each class. |
| `let (id, score) = colors(42, 71, 238)` | Creates two variables, for the class number and for a score from 0 to 100. It also works with a single model. |
| `(id, score) = colors(r, g, b)` | Updates two existing numeric variables after a single call. |
| `seen = !seen` | Assigns the result of a logical expression. |
| `if seen { … } else { … }` | Chooses a block. The `else` part is optional. Conditions can be nested. |
| `for b in input { … }` | Goes through the bytes of the input once. One such loop is allowed, at the top level. |
| `let a: [u8; 4] = [0; 4]` | Creates four counters with the initial value 0. |
| `a[i] = 5`, `print a[i]` | Writes and reads the cell with index `i`. The first index is 0. |
| `len(a)` | Returns the length of the array. |
| `while i < len(a) limit 4 { … }` | Checks the condition before every iteration. Without `limit` it allows up to 256 iterations. |
| `print b` | Copies the current byte. It also works for binary data. |
| `b == "1"`, `b != 49` | The character `1` has code 49, so `b == "1"` and `b == 49` are equivalent. The condition `b == 1` checks for a different byte. |
| `# komentarz` | Skips the rest of the line. Semicolons after statements are optional. |

Texts can contain any UTF-8 characters, but the loop reads one byte at a time. For example, `ą` has two bytes, so `print "ą"` is correct, while `b == "ą"` causes a compilation error.
