# AIM Playground • from code to open weights

**English** · [Polski](../playground.md)

[Open the Playground](https://grzegorz2047.pl/aim-language/playground.html#hello.aim). In this tab you write a program, compile it to ONNX and SafeTensors, and check the result on your own data. All you need is an up-to-date browser that supports JavaScript modules, Web Workers and WebAssembly SIMD. The first time you open it, you need a network connection. You do not need an account or a local Python installation.

The names of buttons and fields are given here in Polish, with the English meaning in brackets.

## Your first program

1. In the **Hello world** example, replace the text in quotation marks with your own, for example `print "Dzień dobry!"` (good morning). Leave **Dane wejściowe** (input data) empty.
2. Press **Kompiluj i uruchom** (compile and run), or **Ctrl + Enter** on a PC or **⌘ + Enter** on a Mac. The first compilation loads additional files. In the **Wynik** (result) field you will see `Dzień dobry!`.
3. Click **Zapisz kod** (save code). This downloads the file `hello.aim`. In the **Otwarte wagi** (open weights) section, choose **ONNX** and **SafeTensors** separately to keep both versions of the program. Each button downloads one file.

The quotation marks in `print "Dzień dobry!"` mean a fixed string. If you want to print the text from the **Dane wejściowe** field, use `print input`. The code `print "input"` prints the word `input` literally.

In the [lesson about input](https://grzegorz2047.pl/aim-language/kurs.html#wejscie) you can replace `Ola` with your own name right away in the **Tekst wejściowy** (input text) field. Type `Ewa` and choose **Wypróbuj kod** (try the code). You will get `[Ewa]`. With the **Edytuj kod** (edit code) button you can also change the program itself before you run it.

## The same model, different answers

Choose [Powitanie (greeting)](https://grzegorz2047.pl/aim-language/playground.html#greet.aim). In the **Dane wejściowe** field, leave the **Tekst UTF-8** (UTF-8 text) mode on. Type `Łucjo 🌍` and compile. You will get `Cześć, Łucjo 🌍!`, where `Cześć` means hello. Replace the data with the word `Anno` and choose **Uruchom ponownie** (run again). Now the same model answers `Cześć, Anno!`.

Change the code to the one below, and leave `Anno` in the data field.

```aim
print "AIM → "
print input
print "!"
```
<!-- output: "AIM → Anno!" -->
<!-- input: "Anno" -->

Editing the code invalidates the previous models. Compile again. The result is `AIM → Anno!`. The instruction `print input` copies the whole input in one pass, and also keeps multi-byte UTF-8 characters.

**Optionally**, check the encoding. Change the mode to **Bajty** (bytes). The field shows `65 110 110 111`. Replace these numbers with `197 129` and choose **Uruchom ponownie**. You will see `AIM → Ł!`. When you go back to **Tekst UTF-8**, `Ł` appears in the data field.

If you download both models after this change, you can also check them from the terminal once you have [installed AIM](cli.md). Adjust the names to the files saved by your browser.

```sh
aim run greet.onnx Test
aim run greet.safetensors Test
```

Both should answer `AIM → Test!`. You can also run the ONNX graph itself with ONNX Runtime. The SafeTensors file contains the weights and a description of the calculations that AIM reads.

## How to enter data

Choose **Własny program** (your own program) from the list of examples. You will get a loop that copies the input. Type `Ola` and run it. In **Tekst UTF-8** mode you type as usual. Spaces at the start and end, tabs and new lines all go to the program. The counter below the field shows the size in bytes. For `Ola` it is 3 B, for `Ł` it is 2 B.

The views show the same data. The text `65` is two characters, that is the bytes `54 53`. The single byte `65` is the letter `A`. Changing the view keeps even a UTF-8 BOM marker at the start. In **Bajty** mode, enter the value `255` and try to switch the view. This byte on its own is not valid UTF-8. The field keeps the value and the previous mode. The CR character (`13`) is protected in a similar way, because the browser's text field would turn it into a new line LF (`10`). Enter data with CRLF line endings as the bytes `13 10`.

Text examples and your own sequential files start in the text view. Examples with numbers, frames or records open in bytes. When you replace the code in the editor and there is already data in the field, its format is kept. For your own program that reads numbers, choose **Bajty** before you enter them.

## Change text before printing it

In **Tekst UTF-8** mode, type `PL-007 42`. Replace the code in the editor with the program below and choose **Kompiluj i uruchom**.

```aim
import "std:text"

let numer = digits_only(input)
print "Numer "
print numer
```
<!-- output: "Numer 00742" -->
<!-- input: "PL-007 42" -->

The result is `Numer 00742` (`Numer` means number). The function `digits_only` keeps the digits from `0` to `9`, including zeros at the start. If you delete the last `print numer`, you will see only the text `Numer ` with a space at the end. The [text library](std-text.md) is part of the compiler. You do not attach any file for this import.

## What to try next

The easiest way to compare subscription plans is [Oferty (offers)](https://grzegorz2047.pl/aim-language/oferty.html). You enter amounts in złoty (zł, the Polish currency), and you can leave an unknown router price empty. Enter 7.95 zł and then 7.96 zł in the [example with a correction](../katalog.md#oferty--kiedy-brakuje-ceny-routera).

The table below is useful for checking these calculations in the Playground and for getting to know the data format of the model.

| Example | Data in **Bajty** mode | What to check |
|---|---|---|
| [Division row by row](https://grzegorz2047.pl/aim-language/playground.html#frames/ratio.aim) | `8 2 6 3 8 0` | The first two pairs give 4 and 2. Expand **Dane wyjściowe** (output data). The statuses `0 0 3` point to division by zero in the third row. |
| [Chart of printer work](https://grzegorz2047.pl/aim-language/playground.html#raster/load_chart.aim) | `220 100 170 2` | The red part of the first bar goes past the deadline. Change 220 to 120. The last byte on its own sets the colour of the bottom rating bar. |
| [Comparison of plans](https://grzegorz2047.pl/aim-language/playground.html#offers/porownaj.aim) | `220 30 244 26 24 36 19 27 3 1` | The result `2 1 189580` points to the new offer and gives the cost in grosze. Replace 27 with 28. Now `2 0 189600` points to the current offer. |

In the last row, pairs of bytes encode amounts in grosze (1 zł is 100 grosze). The fields in order are the current rate of 79 zł (`220 30`), the new rate of 69 zł (`244 26`), the length of the contract (`24` months), activation at 49 zł (`36 19`), the router at 7.95 zł (`27 3`) and monthly payment for the router (`1`). In the pair `27 3`, the lower byte comes first. You get 27 + 3 × 256 = 795 grosze. Changing 27 to 28 raises the router fee by one grosz per month.

In [Rysik (stylus)](https://grzegorz2047.pl/aim-language/rysik.html) you prepare the input with a freehand sketch and download an SVG icon. The [catalogue](../katalog.md) explains these examples and lets you run all 92 ready-made models.

## Your own file and dependencies

**Otwórz .aim** (open .aim) loads one source file in UTF-8. You can also replace the whole content of the editor. When the program refers to other files, use **Dołącz pliki** (attach files). Choose the full set at once. A new choice replaces the previous one. **Usuń pliki** (remove files) detaches the dependencies from the project in the tab. The files on your device stay unchanged.

For example, save a file `lib.aim` with one function on your computer.

```aim-project
fn twice(x: u8) -> u16 { return x * 2 }
```

In the editor, enter the main program, attach `lib.aim` and compile. The input data can stay empty.

```aim-project
import "lib.aim"
fn main() { print twice(7) }
```

The result is `14`. When you save the code, keep the attached files too. **Zapisz kod** downloads only the text from the editor. For example, to compile [Rysik](https://grzegorz2047.pl/aim-language/playground.html#lab10/rysik.aim) on your own, you also need the [centers.safetensors classifier](../../examples/lab10/centers.safetensors).

## How execution works and where the limits are

In the **Przykład** (example) list you will find programs that do not need additional files. The **Edytuj kod** button in the catalogue also opens sources from outside this list, with the original starting data. It does not carry over changes from the form. Some programs need external weights, training, imports or several inputs. For such tasks you also have the [local compiler](cli.md).

| Element | Limit |
|---|---|
| Main code | Up to 64 KiB after encoding in UTF-8. In the working folder it is named `main.aim`. |
| Dependencies | Up to 16 files with a total size of up to 8 MiB. Extensions `.aim`, `.csv`, `.txt`, `.json`, `.safetensors` or `.onnx`. Use unique names in one folder. The name `main.aim` is reserved. |
| Compilation | Up to 90 seconds, including starting the environment. Each resulting model can have up to 16 MiB. |
| Execution | Up to 30 seconds. The Playground form supports one input port. After a successful compilation you can download the weights even if there is a data error or there are several inputs. |
| Data | For bytes, use whole numbers from 0 to 255 separated by spaces or commas. A stream can have up to 4096 bytes. For a variable batch `B`, give 1 to 64 full rows. A fixed shape needs the exact number of values. |

**Przerwij** (stop) or **Esc** stops the work in progress. If only the data has changed, use **Uruchom ponownie**. After you change the code or the dependencies, choose **Kompiluj i uruchom**.

The AIM compiler runs in a separate browser thread through Pyodide. It creates both models. ONNX Runtime Web runs the ONNX graph on the user's data. The time shown next to the result covers preparing the session and the calculations, without the earlier compilation. **Otwarte wagi** shows the names, types and dimensions of the inputs and outputs. Expand **Dane wyjściowe** when you need all the numbers, including the lengths and statuses of individual answers.

## Offline and without losing your work

1. While you are connected, click **Pobierz offline** (download for offline use) at the bottom of the page. Allow the site to store data. The whole AIM package is about 37 MiB.
2. Wait for **Gotowe offline** (ready offline). Save a bookmark to the Playground. Also keep the code you are editing, the dependencies and the weights on your device. The offline package contains the application and the examples. It does not save your project.
3. Disconnect from the network and open the bookmark again in the same browser and the same profile. Change the text in Hello world and compile. When you are connected again, use **Sprawdź aktualizację** (check for an update). If you clear the site's data, download the package again.

The code and data are processed locally. A downloaded model can contain literals from the program and weights learned from the attached data. Check the contents of the files before you pass them on. The downloaded package also contains the AIM course and handbook. Links to the GitHub repository and to external sites need a connection.
