# Text filters with `std:text`

**English** · [Polski](../std-text.md)

In the [lesson about the filter](https://grzegorz2047.pl/aim-language/kurs.html#filtr), type `A 1 2` in the field **Tekst wejściowy** (Input text). Choose **Wypróbuj kod** (Try the code). You get `A12`.

```aim
import "std:text"

let kod = remove_spaces(input)
print kod
```
<!-- output: "A12" -->
<!-- input: "A 1 2" -->

1. `import "std:text"` gives you functions that are built into the compiler. You do not need to download a module.
2. `input` is the input of the program. `remove_spaces(input)` describes how to remove ordinary spaces. `let kod` gives the result a name.
3. `print kod` reads the stream, applies the filter and prints the result. It does not add a line ending.

Choose **Edytuj kod** (Edit the code) and replace the last line with the statement `print "Gotowe"`. You will see only `Gotowe` (Done). A filter that is not used does not read any data. The compiler may warn you about unused text.

Click **Sprawdź 8 przypadków** (Check 8 cases) to compare your program with the expected answers for eight inputs in ONNX. The panel also shows tabs, line breaks and empty strings. Use **Przywróć** (Restore) to go back to the original example.

## Choose an operation

| Function | Example call | Result |
|---|---|---|
| [Remove ordinary spaces](https://grzegorz2047.pl/aim-language/kurs.html#filtr) | `remove_spaces("Ł ó d ź")` | `Łódź` |
| [Tidy up spacing](https://grzegorz2047.pl/aim-language/kurs.html#odstepy) | `normalize_spaces("  ul.\n Długa   2 ")` | `ul. Długa 2` |
| [Extract digits](https://grzegorz2047.pl/aim-language/kurs.html#cyfry) | `digits_only("PL-007 42")` | `00742` |

- `remove_spaces` removes only the space U+0020. It keeps tabs, line endings and non-breaking spaces.
- `normalize_spaces` drops ASCII whitespace at both ends. Inside the text it replaces each group with a single space. It recognises the space and the characters with codes 9–13. It keeps non-breaking spaces.
- `digits_only` keeps only the ASCII digits from `0` to `9`, including zeros at the beginning. Be careful with amounts of money. `-12,50` becomes `1250`.

## Combine filters and choose what to print

The program below removes ordinary spaces and then turns the line break into a single space. It puts the result in square brackets.

```aim
import "std:text"

let kod = remove_spaces(input)
let wiersz = normalize_spaces(kod)
print "["
print wiersz
print "]"
```
<!-- output: "[A1 B2]" -->
<!-- input: " A 1\n B 2 " -->

Swap the order of the filters. For the same input, `remove_spaces(normalize_spaces(input))` returns `A1B2`. The first step turned the line ending into a space, and the second removed all the spaces.

## How to pass and return text

When an order number copied from a PDF breaks in the middle, join the parts without removing letters, zeros or slashes. [Run the example in your browser](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia).

```aim
import "std:text"

fn scal_numer(kopia: text) -> text {
    return remove_spaces(normalize_spaces(kopia))
}

let numer: text = scal_numer(input)
print numer
```
<!-- output: "ZAM-0073/Ł" -->
<!-- input: "ZAM-00\n 73/Ł" -->

The parameter `kopia` receives the text. The function selects the result with `return`. Only `print` sends it to the output. If you remove this statement, the model prints nothing. The form `let numer = scal_numer(input)` gives the same type. A non-breaking space stays in the number, because both filters keep it.

In the [module](../../demos/tekst172/numery.aim), leave the import and the function definition. In a [separate file](../../demos/tekst172/numery.test.aim) you can check the result without a `print` statement. From the repository folder, run `aim test demos/tekst172`. You get `12/12 zgodne` (12 of 12 match). [Go to the guide to writing tests](test-programu.md).

## How to examine the contents of text

A function with a `text` parameter can also return a number or a flag. The one below looks for the letter X in the number and stops as soon as it finds one. The program prints `tak` (yes) or `nie` (no).

```aim
fn zawiera_x(numer: text) -> bool {
    for b in numer {
        if b == "X" { return true }
    }
    return false
}

if zawiera_x(input) { print "tak" } else { print "nie" }
```
<!-- output: "tak" -->
<!-- input: "Ł-7X" -->

`for b in numer` goes through the UTF-8 bytes. For example, `Ł` takes two bytes. Such a loop is useful for checking for an ASCII separator, but the number of iterations is not the number of letters. In a loop over a literal the limit is 256 bytes after the filters are applied. Pass longer text through `input`.

## When you can repeat a result

A string in quotation marks is known at compile time. You can use it many times, also next to data given when the program runs.

```aim
import "std:text"

let znak = remove_spaces(" * ")
print znak
print digits_only(input)
print znak
```
<!-- output: "*00742*" -->
<!-- input: "PL-007 42" -->

`input` is a single stream. You can combine several filters and give names to the results. In the whole program, choose one place that uses up the input. This can be `print input`, a `print` of text that depends on the input, or the loop `for b in input`. The reading can also happen inside a function to which you explicitly pass the text. Put the reading, or the call to that function, directly at file level or in `fn main()`. Reading the input a second time causes a compilation error, also when you use a different name.

A name given to text with `let` is immutable. You can pass the text to any number of filters and functions of your own. Passing text does not copy the stream. A function with the result `-> text` cannot read the text in a loop or run `print`, `learn` or `teach`, not even indirectly. The operators for adding and comparing texts are not available in program code.

In an early example on the website, the call `remove_spaces()` read and printed the text by itself. This form still works, with a warning. Replace it with `print remove_spaces(input)`, or separate the calculation from the printing as in the first example. Change the other two filters in the same way.

## How print works

For the input `A`, the forms below give different results.

| Code | Result | Why |
|---|---|---|
| `print input` | `A` | Copies the whole stream. |
| `for b in input { print b }` | `A` | The current byte of the loop, on its own, goes to the output without conversion. |
| `for b in input { print b + 0 }` | `65` | The operation gives a number, which `print` writes in decimal. |
| `fn f(b: u8) { print b }` called by `for b in input { f(b) }` | `65` | A function parameter is an ordinary number, even if it has the same name as the byte of the loop. |

In the course, edit the field below the code. If you change the text while the program is running, the previous attempt stops. Choose **Uruchom** (Run) again. The **Bajty** (Bytes) option lets you look at the encoding. If data could be lost, the editor keeps the current format. In the examples with numbers, choose **Pola** (Fields). For example, in the [thermometer](https://grzegorz2047.pl/aim-language/kurs.html#liczby-ujemne) you enter `-2,3`. After you change the types of the record in the code, the built-in form still matches the original lesson.

## Run and test locally

After [installation](cli.md), open PowerShell in the repository folder. Use [filtr.aim](../../demos/tekst17/filtr.aim), [odstepy.aim](../../demos/tekst17/odstepy.aim) and [cyfry.aim](../../demos/tekst17/cyfry.aim).

```powershell
.\.venv\Scripts\python.exe aim.py verify demos/tekst17/filtr.aim "A 1 2"
.\.venv\Scripts\python.exe aim.py test demos/tekst17/tekst.test.aim
.\.venv\Scripts\python.exe aim.py test demos/tekst17/filtr.aim demos/tekst17/filtr.test.csv
```

The first command checks the result `A12` in both formats, with and without optimisation. The next two check the [functions and the whole program](test-programu.md). Each of them should print `8/8 zgodne`.

To save the model, run the commands below. `build` saves the files next to the source and replaces earlier weights with the same names. The `run` calls that follow use the finished model.

```powershell
.\.venv\Scripts\python.exe aim.py build demos/tekst17/filtr.aim
.\.venv\Scripts\python.exe aim.py run demos/tekst17/filtr.onnx "Ł ó d ź"
.\.venv\Scripts\python.exe aim.py run demos/tekst17/filtr.safetensors "Ł ó d ź"
```

Both versions return `Łódź`. For text that contains characters such as `&`, `>` or `%`, keep calling Python directly in PowerShell. The [aim.cmd script](cli.md) additionally passes the arguments to the Windows shell.
