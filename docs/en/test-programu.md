# Unit tests and whole-program tests in AIM

**English** · [Polski](../test-programu.md)

Choose a unit test when you want to check the value a function returns. Use a CSV file when the whole output of the program matters, including spaces and line endings. The `aim test` command checks **SafeTensors and ONNX**. Each check starts from the initial state and counts once, even if both formats return a wrong result.

## Run the ready-made tests

After [installing AIM](cli.md), open a terminal in the repository folder. If you work without the installed `aim` command, replace it with `python aim.py` in the active environment, or with `.\.venv\Scripts\python.exe aim.py` in PowerShell.

[The order number example](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia) removes the spacing left after copying a number from a PDF. Try the three commands in turn.

```sh
aim test demos/tekst172
aim test demos/tekst172 -k numery
aim test demos/tekst172/numer-zamowienia.aim demos/tekst172/numer-zamowienia.test.csv
```

| Result | What you check |
|---|---|
| `12/12 zgodne, pominięte zestawy: 1` | (12 of 12 match, skipped test suites: 1.) [The function tests](../../demos/tekst172/numery.test.aim) import [the module with the scal_numer function](../../demos/tekst172/numery.aim). The first block checks five pairs of data, twice each. The second adds two assertions. |
| `10/10 zgodne, pominięte zestawy: 1` | Only the name of the first block matches the pattern `numery`. |
| `6/6 zgodne` | [The program](../../demos/tekst172/numer-zamowienia.aim) prints exactly the expected text for all [six inputs from the CSV file](../../demos/tekst172/numer-zamowienia.test.csv). |

To see the report after an error, copy the folder `demos/tekst172` to a new folder `proba`. In the copy of `numery.test.aim`, change the first expected result from `"ZAM-0073/Ł"` to `"BŁĄD"`. Run `aim test proba`. In the report you will find the name of the test, the position of the assertion, the number of the data row, and the expected and actual values. The remaining assertions run too. Use `aim test proba --json` to check that `passed` is 11 and `failed` is 1.

When two results look identical, check the position of the first difference. The message `pozycja 3, oczekiwano U+0020, otrzymano U+00A0` (position 3, expected U+0020, got U+00A0) means that a non-breaking space appeared instead of an ordinary space. AIM counts Unicode code points from one. `koniec tekstu` (end of text) shows that one string ended earlier.

## Unit tests for functions

In a new file `kod.test.aim`, import [the filter library](std-text.md). In a `test` block, describe the behaviour you expect. Each `assert` is a separate check, called an assertion. The name of the test below means "remove only ordinary spaces".

```aim-test
import "std:text"

test "usuń tylko zwykłe spacje" {
    assert remove_spaces("A 1 2") == "A12"
    assert remove_spaces("A\t B") == "A\tB"
}
```

Run `aim test kod.test.aim`. You will get `2/2 zgodne`. The second assertion detects tabs being removed by accident.

### Check your own function

Separate the rule from the program that takes the data and prints the answer. Save these functions in the module `paczka.aim`, without `main` and without calls at file level. `pasuje` means "fits", `dlugosc` "length" and `iloraz` "quotient".

```aim
fn pasuje(dlugosc: u8, limit: u8) -> bool {
    return dlugosc <= limit
}

fn iloraz(a: u8, b: u8) -> u8 {
    return a / b
}
```
<!-- output: "" -->

Next to it, create `paczka.test.aim`. The first two assertions check the limit on the length of a parcel. The third expects that an attempt to divide by zero returns the status `!3`.

```aim-test
import "paczka.aim"

test "długość paczki" {
    assert pasuje(40, 40) == true
    assert pasuje(41, 40) == false
}

test "zerowa pojemność" {
    assert iloraz(5, 0) == !3
}
```

Run `aim test paczka.test.aim`. You will get `3/3 zgodne`. In the module, change `<=` to `<` and check that the first case reports a difference. Then restore `<=`. You can import the same module into the actual program. Files with `test` blocks are run by the `aim test` command. Assertions stay outside the weights of the program.

### Repeat the checks for many inputs

Save the test suite below as `kody.test.aim`. In each data row, the first value goes to `kopia` (the copied text) and the second to `wynik` (the result). The first assertion combines two functions. The second checks whether a finished code can safely be processed again.

```aim-test
import "std:text"

test "kody z kilku wierszy" (kopia, wynik) in [
    ("ZAM-00\n 73/Ł", "ZAM-0073/Ł"),
    (" R/00\t9 - B ", "R/009-B"),
    ("", ""),
] {
    assert remove_spaces(normalize_spaces(kopia)) == wynik
    assert remove_spaces(normalize_spaces(wynik)) == wynik
}
```

Run `aim test kody.test.aim`. Three rows with two assertions each give `6/6 zgodne`. When the expected result is the same for every input, one column is enough, for example `test "puste" (s) in ["", "  ", "\t\n"] { assert normalize_spaces(s) == "" }`. You can also write the column name and each row as a one-element tuple with a comma, for example `(s,) in [("",), ("  ",), ("\t\n",)]`.

### What you can check

- Put imports at the start of the file. Give tests unique, non-empty names. AIM compares them within a file after Unicode normalisation to NFC, and letter case matters. Every block needs at least one assertion.
- In a table, give at least one row and one value per column. Column names must be different. Use each of them in at least one assertion.
- On the left side of `==`, call a function. You can nest calls. When an argument of a function that returns text needs a loop over text, check the result of the loop in a separate assertion and pass the expected value to the next one. Put calculations such as `x + 1` in a function. On the right, give the expected literal, a status or a data column. Comparing text with `==` in an assertion is part of the test syntax.
- Arguments and results can be text, whole numbers and logical values. Keep the type and range declared in the function. The text `"1"`, the number `1` and `true` are different values. An error status can only be an expected result.
- If you give text on the left side of an assertion, AIM makes one pass for each text argument, including an empty one or one nested in another call. In each pass a different argument goes to the model through `input`, and the others are literals. With three such arguments, all three passes must give the expected result in both formats. The report counts one assertion.
- In each pass you can read a stream only once. If a function reads the same parameter in two loops, it may work for a constant string and still fail the unit test. The test also checks use with `input`. In that case, combine both operations in one loop. If a `for` loop goes over a text literal, the literal cannot be longer than 256 bytes of UTF-8. The limit also applies to an argument that is a literal in a given pass.
- A function that returns `text` describes its result with `return` and cannot print it with `print`. In a function that returns a number or `bool`, the assertion checks the value of `return` regardless of what is printed. Check procedures without a result, array arguments and modules with training by testing the whole program.

## Run a folder and read the report

```sh
aim test
aim test demos/tekst172/numery.test.aim -k numery
aim test demos/tekst172 --json
```

`aim test` starts in the current folder. You can give a different path. AIM searches the subfolders and runs `*.test.aim` files in path order. It skips names that start with a dot, symbolic links, Windows junctions and the folders `build`, `dist`, `venv`, `node_modules`, `__pycache__` and `*.egg-info`. **Run CSV files separately**, together with the program they belong to.

For a pair of `X.aim` and `X.test.csv`, AIM shows the command that checks the whole program. See [how to recognise skipped test suites and hints](aim-222.md). When a folder contains only a pair with a CSV file, `aim test` on its own returns code 1, because it did not run any unit tests.

The `-k` option selects blocks by part of the test name. Letter case does not matter. AIM takes equivalent spellings of Unicode characters into account. The filter applies to unit tests. A syntax error in a file may prevent a block from running, but the other files are still checked.

| Exit code | Meaning |
|---|---|
| `0` | All selected checks succeeded. |
| `1` | There was an error or no tests were found. This also applies to an empty folder and to no matches for `-k`. |
| `2` | Invalid command arguments, for example using `-k` together with a CSV file. |

The ordinary report prints a successful result to standard output, and errors, warnings and hints to the diagnostic stream. A compiler warning alone does not change the exit code. In scripts and CI, use `--json`. On standard output you get one object with the fields `ok`, `passed`, `failed`, `total`, `errors`, `warnings` and a `files` list with the results of each file. In every item of the list, the `path` field uses the separator `/`, also on Windows.

Since 22.2 the report also contains `skipped` (skipped test suites) and `hints`. Both lists stay visible with `-k`. The `args` field holds the arguments to pass directly to a process, or `null` if some data has to be filled in. When you explicitly give a test file, or a program with a CSV file, both lists are empty. [Binding tests](../testy-wiazan-221.md) and [conversation tests](../aim-21.md) have separate reports.

**Check `ok` or the exit code.** The counters refer to assertions or CSV rows. With a syntax error in a whole file, the number of failed assertions `failed` may be zero. You will then find the cause in `errors`, and `ok` will be `false`.

### Several paths in one run

Since 17.3 you can combine folders and test files. The example below checks two test suites.

```sh
aim test demos/tekst17/tekst.test.aim demos/tekst172 --json
```

AIM also recognises the ending `.Test.aim`. If you give the same path both separately and through a folder, the file runs once. A missing file means an error for the whole call, and the other paths are still checked. You will also see compiler warnings in reports from CSV files, including in `warnings` of the `--json` result.

## Testing a whole program with a CSV file

In the repository folder, run the command

```sh
aim test demos/tekst17/filtr.aim demos/tekst17/filtr.test.csv
```

You will get `8/8 zgodne`. AIM compiles the program in memory, checks each pair of data in both formats and collects the errors from successive rows. Existing weight files stay unchanged.

In [the lesson about the filter](https://grzegorz2047.pl/aim-language/kurs.html#filtr), choose **Sprawdź 8 przypadków** (Check 8 cases). The page runs the current code in ONNX on the same inputs. Replace the program with `print input`, check the differences, then choose **Przywróć** (Restore). The tests do not change the text typed in the input field.

The first four rows of [filtr.test.csv](../../demos/tekst17/filtr.test.csv) look like this.

```text
"A 1 2","A12"
"  Ł ó d ź  🚲  ","Łódź🚲"
"A, \"B C\"","A,\"BC\""
"A \t B \n","A\tB\n"
```

Save the file in UTF-8 without a header and without empty lines. After the program name you can give a `.csv` or `.txt` file with the same syntax. Each pair fits on one physical line. Use two JSON strings separated by a comma. Inside a string, a comma remains part of the text. Write a quotation mark as `\"`, a tab as `\t` and a line ending as `\n`. Empty text is `""`. An ordinary export from a spreadsheet may double the quotation marks, so check the file in a text editor.

## Records with field names in a test file

Since 17.4 you can write one JSON object in the first column. In [the program about washing a car](../../demos/mycie/mycie.aim), the temperature (`temperatura`) is given in tenths of a degree, and the wind gust (`poryw`) in tenths of km/h. For −7.4 °C and 18 km/h, enter `-74` and `180` respectively. Save the file `pogoda.test.csv` in UTF-8 in the repository folder. The expected text means "Do not wash, the water may freeze."

```text
{"poryw":180,"temperatura":-74},"-7,4 °C · Nie myj, woda może zamarznąć."
182 255 180 0,"-7,4 °C · Nie myj, woda może zamarznąć."
{"temperatura":601,"poryw":400},""
```

```sh
aim test demos/mycie/mycie.aim pogoda.test.csv
```

The result is `3/3 zgodne`. The first and second rows pass the same data to both models. The first is easier to read, and the second checks the exact byte layout. The last test checks that this program stays silent at 60.1 °C.

The comma that separates the input from the result comes only after the whole object. You can change the order of the keys and use arrays, for example `{"odczyty":[10,20]}` for the field `odczyty:[u8;2]`. An object works with `record`, also with `action`, or with `decide` with a description of fields. Give the complete data. The test file does not use an external `--units`. If you enter a wrong field, AIM points to the row and reports a data error before the model runs. An expected status of `!1` does not make such a row pass.

### Tests with units and ranges

For [the file towar.aim](../schemat.md#miary-zapisane-w-modelu), save the cases below as `towar.test.csv` and run `aim test towar.aim towar.test.csv`. You will get `4/4 zgodne`.

```text
{"sztuki":7,"masa":{"value":"0.750","unit":"kg"}},"750 g x 7"
{"masa":{"unit":"g","value":"750"},"sztuki":7},"750 g x 7"
238 2 7 0,"750 g x 7"
0 0 7 0,!1
```

The first three rows check equivalent ways of writing the data. In the last one, the raw bytes mean zero mass, so the model returns status `1`. Writing zero in a named field would stop the test earlier, at the data checking stage. Use bytes when you want to test only how the weights react to a value out of range.

## Numbers and statuses

[The example file](../../examples/frames/ratio.test.csv) contains five checks of [a frame that divides two numbers](../../examples/frames/ratio.aim).

```sh
aim test examples/frames/ratio.aim examples/frames/ratio.test.csv
```

```text
8 2,"4\n"
8 0,!3
0 0,""
255 1,"255\n"
1 2,"0\n"
```

- **Binary input** is written as decimal bytes from 0 to 255 separated by spaces. `8 2` means two bytes, and `"8 2"` means text three bytes long. For `frame`, the length must match one frame. For a sequential program you can leave the field empty, for example `,"Hello world"`.
- **Expected text** is a JSON string. The comparison covers all UTF-8 bytes, including spaces and the final newline character. `"4\n"` means the digit 4 and LF.
- **Expected binary data** is written as a JSON array of bytes. The row `1,[0,255,128]` checks exactly three bytes, including two that cannot be read on their own as UTF-8 text. `[]` means output of length zero.
- **Expected status** is written without quotation marks. The row `8 0,!3` requires a division by zero to be reported. `"!3"` checks the literal text made of an exclamation mark and a digit.

| Status | Meaning |
|---|---|
| `!1` | Array index out of range, or field value outside its `in` range |
| `!2` | Loop limit exceeded |
| `!3` | Division or remainder by zero |
| `!4` | Training label outside the range of classes |
| `!5` | Numeric range of an adaptive model exceeded |
| `!-1` | No end signal within the step limit |

You can expect these statuses on the right side of `assert` or in the result column. Which statuses are available depends on the kind of program. In a CSV file for [number reading](../odczyt.md) you can also check the code `!6`. For [decisions](aim-6.0.md), the expected result is the full line of text with the verdict, including the final LF. The command does not support `plan` programs.

## Calling from Python

The functions `program_tests.run_units(path, match=None)` and `program_tests.run_program(source_path, csv_path)` return a triple `(passed, total, errors)`. You can also pass a list to `run_units` and `run_program` with `warnings=lista` to collect compiler warnings. In the older interface, `test_units` and `test_program`, the result is the number of passed checks or a `ValueError` exception. The `test_program` function stops at the first CSV error.
