# An AIM program in a single HTML file

**English** · [Polski](../pakowanie-html.md)

**The `aim pack` command saves a program as a single page that works without installation and without the internet.** The file contains the weights, the runtime and the interface for entering data. The command works after you [install the CLI](cli.md).

Since version 14 you can also [build an application from a CSV file](../tabela.md) and pack a `decide` rule with optional `resolve` fields. For an `action`, the HTML page shows the proposed action without carrying it out. To make a local entry, use [aim action](../schemat.md).

## Your first program

```sh
aim pack examples/hello.aim --html -o start.html
aim pack examples/greet.aim --html -o powitanie.html
```

When you open the first page, you see `hello world`. On the second one, type your name and choose **Uruchom** (Run). The contents of the input field go as UTF-8 or as bytes to a sequential network in JavaScript. The page computes everything from the initial weights each time you click. You can also pack a sequential SafeTensors file. This variant supports programs without additional classifiers and without an imported stream state. The budget is up to 4096 bytes of input, 64 KiB of answer, one million steps and 60 million units of work, calculated from the dimensions and the number of edges. In large programs, for example sorting, the work limit can stop the program after just a few bytes. In that case use `aim run` in the terminal.

## A form for a frame in WebAssembly

Since AIM 25.0 a `decide` form accepts the same [named JSON records](../../examples/decisions/delivery-index.test.csv) as `aim test`, also for array fields. The layout is read from the program or from ready-made SafeTensors weights. The order of the keys in the JSON object does not change the order of the bytes.

```sh
aim test examples/decisions/delivery-index.aim examples/decisions/delivery-index.test.csv
aim pack examples/decisions/delivery-index.aim --examples examples/decisions/delivery-index.test.csv -o dostawa.html
```

Choose the first example, then the second. When the deadline is extended from two to five days, the cheaper offer with index 1 should win. The last example shows a case with no solution.

```sh
aim pack examples/use11/pranie.aim --html -o pranie.html --title "Pranie gotowe" --examples examples/use11/pranie.test.csv
```

Open `pranie.html` in a browser, then choose a ready-made example or change the numbers. The result is recalculated immediately.

| Option | What it does |
|---|---|
| `--html` | The output format. It is the only one for now, so you can leave it out. |
| `-o PLIK.html` | The file name. By default it is the name of the program with the extension `.html`, next to the program. An existing file is not overwritten. |
| `--title` | The heading of the page |
| `--examples TESTY.csv` | For a frame and for `decide`. Up to 100 inputs from the first column of the [test file](test-programu.md). AIM compares the answers of the model with the second column and does not save the page if there is a difference. **This data ends up in the page**, so do not add anything private. |
| `--json` | The size, and the number of states and neurons for a sequence. For a frame, also the hash of the weights, the number of trials and the number of different results |

## A form with units and a range

Save the program [`masa.aim` from the lesson on units](miary-18.md#accept-grams-or-kilograms). Enter the command below in the terminal. The title `Masa przesyłki` means "Parcel mass".

```sh
aim pack masa.aim -o masa.html --title "Masa przesyłki"
```

Open `masa.html`. Next to the field **masa** (mass) you find the allowed range from 0.001 to 10 kg. Enter `0,520` or `0.520`. You see the result `520 g`. Choose **g** from the list. The value in the field changes to `520`, and the result stays the same. To enter a different mass directly in grams, you can also choose the unit before you type the number.

Enter `520,1` g. This program has a precision of one gram, so the form shows the required step. Correct the value or clear the field before you change the unit. When the data is invalid, the form removes the previous result. For an ordinary field with a range, for example `sztuki: u8 in 1..=12`, enter whole numbers.

### Add ready-made examples

If you want to show a result as soon as the page opens, save two rows in `masa.test.csv`. In the JSON object, give the number as text in the field `value` and the unit in the field `unit`. Separate the fractional part with a point. A decimal comma works in the form.

```text
{"masa":{"value":"0.520","unit":"kg"}},"520 g"
{"masa":{"value":"750","unit":"g"}},"750 g"
```

```sh
aim test masa.aim masa.test.csv
aim pack masa.aim -o masa-przyklady.html --examples masa.test.csv
```

The first command checks the expected answers. The second adds the inputs to the page. The page runs the program and shows the fields in the main units, so for the second example you see `0,75` kg in the field. Without `--examples`, the fields with a declared range wait for you to enter a value. Ready-made `.safetensors` weights contain the ranges and the conversion factors, so you can also pack them without the source file.

### Pack the current program

`aim pack program.aim` builds the model from scratch every time. `aim pack program.safetensors` packs the model that was built last and does not look at the `.aim` file. So repeat `aim build` after you change the program.

With `--examples` AIM detects a difference that is covered by the tests. It shows the row, the expected answer and the answer of the model, and does not save the page. This check cannot catch a change that the tests do not cover, and it does not help when you pack without `--examples`. Unlike `aim test`, the `aim pack` command skips empty lines in the test file.

## What you can pack

Apart from the sequences described above, a `frame` program or a `record` with one frame is supported, from an `.aim` source or from a ready-made `.safetensors` file. The source and the comments do not go into the page. The field names, weights and constants can be read from it.

Things that are not supported include `score`, `raster`, `batch`, `pipeline`, resuming a stream and additional classifiers in a sequence. The command then ends with an error and does not save a file. You can enter a field made of bytes as numbers or as UTF-8 text, and the rest of the field is then zeros. A line ending in the text is always a single byte 10. Enter byte 13 in the number mode. If changing the way you enter data would change the data, the page does not make the change. The page shows a result of one byte both as a number and as a character.

## How the check of WebAssembly frames works

- **During packing** AIM checks that the sums of products are exact for every order of addition. If this cannot be guaranteed, it refuses. Integer weights and networks trained with `weights int8` pass this check, while raw fractional `f32` weights often do not. To read the top-two class gap inside a packed frame, use `margin(model(...))`.
- **Every time it is opened**, the page checks the checksum of the whole module and compares 256 fixed trials and the examples you gave with the results of the packed model. If there is a difference, the program does not start. This check does not know whether the model matches the current version of the `.aim` file.
- The number of **different results** in the summary tells you how much the trials show. When it is small, add `--examples`.

The checksum helps to detect accidental damage. Anyone who changes the file can change the checksum too.

## Where it will not work

- An iPhone or iPad usually shows only a preview of a local HTML file. Put the page on a website and open it from there.
- Email and messaging apps often block HTML attachments. On Android, opening the file depends on the app.
- JavaScript is required. Frames also need WebAssembly.

The page contains no code that sends anything, and the browser rules additionally block downloading and sending data in the background.

Run the tests with the command `python -m unittest tests.test_pack tests.test_pack_seq tests.test_pack18`. Running the pages requires Node.js, and without it these tests are skipped.
