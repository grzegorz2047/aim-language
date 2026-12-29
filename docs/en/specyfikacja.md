# AIM Language 24.0: language specification

**English** · [Polski](../specyfikacja.md)

This specification describes programs that read and print bytes. Their syntax and model formats remain the same as in 22.1. `net` programs with tensor inputs have a separate description. The [`net` syntax and ONNX conversion](../onnx-net-23.md) come from 23.0, and [`vector_f32` constants and GGUF archives](../gguf-24.md) from 24.0. The [changes in 22.2](aim-222.md) cover test reporting and compiler messages.

[Changes in 22.1](../aim-221.md) · [Selection and skipped entries](../wybor-221.md) · [Updating sources](../aktualizacja-221.md) · [Day and month](../daty-221.md) · [Minutes, tests and source checks](../testy-wiazan-221.md) · [Offline form](../pakowanie-221.md)

The version of the binding schema is still 22, and the version of the manifest is still 19. A user field of type `integer` also accepts the unit `min` with scale 1. A `minute` field means a time of day on a given day and in a given time zone. A binding field can have a `label` with a non-empty caption for the HTML form.

[Binding facts to record fields](../paczka-22.md) · [Updating sources and lessons](../odswiez-22.md)

[The assistant and fact goals](../fakty-21.md) · [Conversation state and dates](../rozmowa-21.md) · [Conversation test and export](../aim-21.md)

[Ranges, scales and raw](miary-18.md) · [Importing a classifier and a teacher](../nauka-18.md) · [Stages 17.3–18.0](../aim-18.md)

[Input, text and printing](std-text.md) · [Function and program tests](test-programu.md) · [Tools and learning from corrections](../aim-17.md)

[Rules and the u24le representation](../kolumny.md) · [Schema, action, propose and ask](../schemat.md) · [Decision profiles](../ewolucja.md)

In a sequence and in a frame, `else if warunek { ... }` is the same as the nested form `else { if warunek { ... } }` (`warunek` stands for a condition). A `u24le` record scalar takes three bytes with the successive weights 1, 256 and 65,536. The optional declaration `action nazwa(pole: minimum..=maksimum) changes` binds 1–32 scalar parameters to record fields. In an `output 1` frame, use `propose nazwa(r.pole)` or `ask pole`. In these patterns `nazwa` stands for a name and `pole` for a field. Confirmation is handled by the application, outside the model.

[Record operations in AIM 11.2–12.0](../adaptery.md) · [The generation declaration for packing in AIM 13.0](../pokolenia.md)


**AIM 7.0** · A file starts with [pipeline](../aim-7.0.md), [generate](../generowanie.md) or [raster](../raster.md) if you are creating a chain of steps, a constrained generator or an array of pixels, respectively. Earlier kinds of programs work without changes.

**AIM 6.0** · [Records, functions, loops and selection rules](aim-6.0.md) and [recognition with a check rule](../odczyt.md) introduce separate kinds of programs. Start the file with `record` or `recognize`, respectively.

**Format 5** · A [planning declaration](../aim-5.0.md) fills the whole file. The order of the clauses is written below. Every semicolon in the clauses and after the closing brace is optional. In this declaration, `nat` consists of at most ten ASCII digits with a value of up to 4,294,967,295. The `workspace` limit in the `reference` and `exact` modes must be at least 3061. The `reference` mode does not accept a proposal (the `proposal` clause).

```text
plan-program = "plan" id "{" "jobs" "24" [";"] "machines" "2" [";"]
               "minimize" "makespan" [";"] "mode" ("fast" | "reference" | "exact") [";"]
               "workspace" nat [";"] [proposal [";"]] "}" [";"] .
proposal     = "proposer" "from" string
             | "train" "proposer" "from" string "validate" string "seed" nat .
```

**Format 4** · A program with the declaration `frame nazwa: [u8; F] output M { ... }` has independent records. The [frame rules](../ramki.md) and the [handling of data chunks](../aim-4.0.md) apply. The sections below describe sequential programs.

An AIM program takes a sequence of bytes and returns a sequence of bytes or an error. The compiler encodes the instructions in the weights of a neural network. It can also include classifiers loaded from files or trained on CSV data. The state of the program changes while it runs. Since version 2.6, this state can also contain the parameters of the last layer of classifiers that are being taught. The control weights stay constant.

The rules below define how a program behaves regardless of the weight format. [Model format](format.md) describes execution in SafeTensors and ONNX. Every example in this document is a complete `.aim` file placed in the root folder of the project. After [installation](cli.md), run it with `.\aim.cmd verify plik.aim`, where `plik.aim` is the name of your file. For the example with a filter, also give the text, for example `.\aim.cmd verify plik.aim "A 1 2"`.

Since version 2.1, the compiler also gives [warnings about how digits are written and more precise parameter errors](../sprawdzanie.md). Files that use the new model declarations have format 3.

## 1. Source notation

A file is encoded in UTF-8 with an optional BOM. Letter case matters. White space separates tokens. Outside a string, the `#` character starts a comment that runs to the end of the line. A new line does not end an expression. After `let x = 5`, the line `print x` followed by the line `-1` prints `4`. To print two numbers, use two `print` instructions. You can add a semicolon after an instruction, an import or a declaration.

The grammar in this document uses Polish names for its symbols. The English meaning is given next to each block or in the tables.

| Symbol | Meaning |
|---|---|
| `id` | A name that starts with a Unicode letter or `_`. Letters, digits and `_` are allowed after that. Examples are `licznik`, `żółty` and `_x2`. Names are compared without text normalisation. |
| `nat` | At least one ASCII decimal digit `0–9` or another Unicode decimal digit. Since 2.1, digits outside ASCII cause a warning. In a numeric expression, the value of a literal before the minus is applied is at most 2⁶⁴ − 1. |
| `napis` | A string in double quotes with JSON escape rules, for example `"A\n"`. After decoding, it must be valid UTF-8 text. |
| `typ` | A type: `bool`, `u1`…`u64` or `i2`…`i64`. |

The names `let`, `true`, `false`, `if`, `else`, `for`, `in`, `input` and `print` are reserved. Other syntax words are recognised by context. Avoid using them as names. A function cannot be called `fn`, `return` or `wrap`. For models and ensembles, `main`, `while` and `len` are also reserved.

## 2. Program structure and modules

In the EBNF grammar, quotation marks mean literal tokens, square brackets mean an optional part, braces mean any number of repetitions, and a vertical bar means a choice. The rules about types and places of use narrow this grammar.

```ebnf
plik        = { ( definicja | instrukcja ) [ ";" ] }
modul       = { definicja [ ";" ] }
definicja   = "import" napis | funkcja | model | zespol | trening
funkcja     = [ "immutable" ] "fn" id "(" [ parametr { "," parametr } ] ")" [ "->" typWyniku ] blok
typWyniku   = typ | "text"
parametr    = id ":" ( typWyniku | typTablicy )
typTablicy  = "[" typ ";" nat "]"
blok        = "{" { instrukcja [ ";" ] } "}"
instrukcja  = "let" ( id [ ":" typ ] "=" wartosc | tablica | para )
            | id [ "[" liczba "]" ] "=" wartosc
            | para | wywolanie | "return" [ wartosc | tekst ]
            | "let" id [ ":" "text" ] "=" tekst
            | "print" ( tekst | liczba )
            | "if" warunek blok [ "else" blok ]
            | "while" warunek [ "limit" nat ] blok
            | "for" id "in" tekst blok
            | "learn" wywolanie "=" liczba
            | "teach" id "from" wywolanie "threshold" nat
tekst       = napis | "input" | id | wywolanie | "(" tekst ")"
para        = "(" id "," id ")" "=" wywolanie
tablica     = id ":" typTablicy "=" "[" wartosc ( ";" nat | { "," wartosc } ) "]"
```

The symbols mean: `plik` file, `modul` module, `definicja` definition, `funkcja` function, `typWyniku` result type, `parametr` parameter, `typTablicy` array type, `blok` block, `instrukcja` instruction, `wartosc` value, `liczba` number, `warunek` condition, `tekst` text, `para` pair, `tablica` array, `wywolanie` call, `zespol` ensemble and `trening` training.

**Entry point.** Execution starts from the first instruction at the top level of the main file. Instead of such instructions, you can define `fn main() { … }`. AIM then calls this procedure automatically once, and allows only definitions at the top level of the file. Calling `main` explicitly is an error.

**Text.** In a sequential program, `import "std:text"` provides three [text filters](std-text.md). Each one takes one text and returns text. `let` binds an immutable name to the text without reading or printing it. Text literals can be used many times. When an expression depends on `input`, the compiler combines the filters into a single loop at the place where the input is read. Reading the same stream a second time is an error. Since 17.2, `text` can be given as the type of a parameter, of a function result and of a name in `let`. An array of texts is not allowed. The prefix `std:` is reserved for built-in modules.

```aim
import "std:text"

let kod = remove_spaces(input)
print kod
```
<!-- output: "A12" -->
<!-- input: "A 1 2" -->

**Compatibility.** The old standalone form without an argument, for example `remove_spaces()`, is deprecated. It compiles with a warning, in the same way as `print remove_spaces(input)`.

**Function tests.** You pass a [separate test file](test-programu.md) to the `aim test` command without a CSV file. It consists of imports followed by at least one named test. The `test` rule in the condition grammar below applies only to conditions in a program.

```ebnf
zestaw      = { "import" napis [ ";" ] } przypadek { przypadek }
przypadek   = "test" napis [ tabela ] "{" asercja { asercja } "}" [ ";" ]
tabela      = "(" id ( [ "," ] | "," id { "," id } ) ")" "in"
              "[" wiersz { "," wiersz } [ "," ] "]"
wiersz      = literal | "(" literal ( [ "," ] | "," literal { "," literal } ) ")"
asercja     = "assert" proba "==" ( literal | id ) [ ";" ]
proba       = id "(" [ dane { "," dane } ] ")"
dane        = literal | id | proba
literal     = napis | "true" | "false" | [ "-" ] nat | status
status      = "!" ( "-1" | "1" | "2" | "3" | "4" | "5" )
```

Here `zestaw` is a test file, `przypadek` a test case, `tabela` a table, `wiersz` a row, `asercja` an assertion, `proba` a trial call and `dane` the data passed to it.

A row must have exactly as many values as there are columns. A literal alone, without parentheses, is allowed for a single column. Every column must appear in an assertion. A status is allowed only as the expected result, also through a column. When there are several text arguments, each position in turn goes to the model input, and the others are literals. All runs of one assertion in a given row count as one check.

**Import.** `import "lib/pixels.aim"` includes the definitions from a local [module](../moduly.md) and its dependencies. A module has the extension `.aim` and cannot contain `main` or instructions at the top level of the file. Relative paths to modules, models and CSV data start from the folder of the file that contains the path. They are non-empty strings without control characters. Use `/` or `\\` as the separator. The same module, after its path is resolved, is included only once. An import cycle is an error.

**Names.** Functions, models and ensembles share one namespace that covers all included files. Their definitions can appear in any order, only at the top level of a file. A variable must be initialised when it is declared, and it is visible from its declaration onwards in its main program or function. `let` is allowed directly at the top level of the main file or in a function body, outside the blocks of conditions and loops. Within the same scope, the names of parameters and variables must be unique.

```aim
import "examples/modules/frame.aim"
import "examples/modules/decision.aim"

fn main() {
    let pixel: [u8; 3] = [230, 32, 55]
    if complete(pixel, 3) { decide(pixel) }
}
```
<!-- output: "2\n" -->

For this data, `complete` checks whether the array contains three components. `decide` prints the class number `2` and an end of line. The [guide to modules](../moduly.md) explains how both functions and the threshold of 80 work.

## 3. Expressions and types

```ebnf
wartosc     = liczba | warunek | "wrap" "(" liczba ")"
liczba      = iloczyn { ( "+" | "-" ) iloczyn }
iloczyn     = atom { ( "*" | "/" | "%" ) atom }
atom        = nat | "-" atom | "(" liczba ")" | "len" "(" id ")"
            | id [ "[" liczba "]" ] | wywolanie
warunek     = koniunkcja { "||" koniunkcja }
koniunkcja  = test { "&&" test }
test        = [ "!" ] ( "true" | "false" | id [ "[" liczba "]" ] | wywolanie
            | "(" warunek ")" | liczba porownanie ( liczba | napis ) )
porownanie  = "==" | "!=" | "<" | "<=" | ">" | ">="
wywolanie   = id "(" [ argument { "," argument } ] ")"
argument    = liczba | warunek | id | tekst
```

The symbols mean: `wartosc` value, `liczba` number, `iloczyn` product, `warunek` condition, `koniunkcja` conjunction, `porownanie` comparison, `wywolanie` call and `argument` argument.

**Numbers.** The type `uN` covers 0 to 2ᴺ − 1. The type `iN` covers −2ᴺ⁻¹ to 2ᴺ⁻¹ − 1. Parentheses group numbers or conditions. The order of binding, from the strongest, is unary minus, `* / %`, `+ -`, a single comparison, the negation `!`, `&&`, `||`. Binary operations with equal precedence are carried out from left to right. The notation `!x < y` means `!(x < y)`.

**Ranges.** The compiler takes the exact value of a literal and the full range of a variable's type. An `if` condition does not narrow the static range. The rules below apply to a left argument `[a,b]` and a right argument `[c,d]`. In the table, `floor` means rounding down.

| Operation | Range of the result | Restrictions |
|---|---|---|
| `+` | `[a+c, b+d]` | Both arguments are integers. |
| `-` | `[a-d, b-c]` | Unary `-x` works like `0-x`. |
| `*` | `[a*c, b*d]` | Both ranges must fit in 0…255. |
| `/` | `[floor(a/d), floor(b/max(1,c))]` for `d > 0` | Both ranges must fit in 0…255. The result is the integer quotient. |
| `%` | `[0, min(b,d-1)]` for `d > 0` | Both ranges must fit in 0…255. The result is the remainder of the division. |

At run time, `/` and `%` with a zero divisor return an error with status 3. This also applies to the literal `0`. When `d = 0`, the compiler checks types with the range `[0,b]` for the quotient and `[0,0]` for the remainder. Neither of these operations can then succeed, but a condition may cause the operation to be skipped.

```aim
let a: u8 = 17
let b: u8 = 5
let iloczyn = a * b
if b != 0 && a % b > 0 {
    print iloczyn
    print " "
    print a / b
    print " "
    print a % b
}
```
<!-- output: "85 3 2" -->

**Assigning a number.** For `let` without a type, the compiler chooses the smallest width that holds the whole range, signed if the lower bound is negative. The result can have more than 64 bits. For example, for two `u8` values the sum needs `u9`, the difference `i9`, and the product `u16`. The next operation follows the same rules. For example, `a * b / 2` for `u8` variables is a compilation error, because the range of the product goes beyond 0…255.

The whole range of the source must fit in the target type. This also applies to a numeric argument and to a function result. An explicit `wrap(e)` keeps the lowest N bits of the value `e`. For `iN`, it interprets them in two's complement. `wrap` can be the whole right-hand side of a write to a number of a known type, including the initialiser of an array element, or the whole numeric result of `return`.

```aim
let x: i8 = 127
x = wrap(x + 1)
print x
```
<!-- output: "-128" -->

**Logic.** A condition has the type `bool`. A number needs an explicit comparison. There is no implicit conversion between `bool` and a number. The value `false` on the left side of `&&` ends the evaluation of that conjunction. The value `true` on the left side of `||` ends the evaluation of that disjunction. The skipped part still goes through syntax and type checks. No function call, dynamic index check or division is carried out in it. The [guide to operators](../operatory.md) shows more examples.

```aim
let n: u8 = 0
if n == 0 || 100 / n > 10 { print "ok" }
```
<!-- output: "ok" -->

## 4. Functions and control flow

- Arguments are evaluated from left to right. Numbers and flags are passed by value, arrays by read access. Texts keep their link to the source and to the description of the filters. The number of arguments and their types must match the parameters. Functions do not see the variables of the main program. Each call initialises the local variables again. Direct and indirect recursion is forbidden, also between modules.
- The `return` branch for a `text` result is chosen at the moment of the call. A function with such a result, and the expressions that compute its arguments, cannot print, execute `learn` or `teach`, or consume input. The body of a function that returns text cannot iterate over text either. The result expression can contain up to 256 variants after nested calls are expanded.
- A function with `-> typWyniku` (a result type) must return a value that matches the declaration on every path, and its result must be used. `return` ends the call immediately. A `return` that appears only in a loop is not enough to guarantee a result. A procedure without `->` is called as an instruction. It ends at the end of its body or at a `return` without a value, after which you must close the block or use a semicolon.
- `if` executes its block when the condition is true, or the optional `else` block when it is false.
- `while` checks the condition before each execution of the body. The default limit is 256, and an explicit `limit K` allows 0…65535. After K iterations, another true condition causes an error. A false one ends the loop normally. `while` loops can be nested.

## 5. Arrays

An array has 1 to 256 elements of one scalar type. The initialiser gives exactly that many values, or one value and the number of repetitions. In the notation `[e; N]`, the expression `e` is evaluated once. `len(a)` is a constant equal to the length of the array. A user function called `len` with a single array parameter is forbidden.

The parameter `a: [typ; N]` (where `typ` is a type) requires the name of a whole array with exactly this element type and length. A function can read the current elements and pass the array on. Writing to an array parameter is a compilation error. A single element `a[i]` can be passed as a scalar argument. A function cannot return an array.

An index must be an integer from zero to `len(a) - 1`. Reading and writing use the same bounds. An invalid index whose value is known statically is a compilation error. A dynamic index is checked at run time.

```aim
fn first_positive(a: [u4; 3]) -> u4 {
    let i: u2 = 0
    while i < len(a) limit 3 {
        if a[i] > 0 { return a[i] }
        i = wrap(i + 1)
    }
    return 0
}

let values: [u4; 3] = [0, 7, 5]
print first_positive(values)
```
<!-- output: "7" -->

## 6. Input and output

`print input` copies the whole input. This instruction, and `print` with the result of a filter that depends on `input`, have the same restriction as `for b in input`. Only one read is allowed in the main program.

Your own function receives text through a parameter, for example `s: text`. `for b in s` or `print s` can read the stream passed to it if the call is outside a loop and outside a conditional block. The compiler also counts such reads when text is passed through further functions. A `for` over a literal, or over the result of filtering one, has a limit of 256 bytes of UTF-8. The same `u8` range applies regardless of what the string contains. The loop variable becomes visible only in the loop body. The expression after `in` cannot refer to it.

The loop `for b in input` is optional. It can appear only once, directly at the top level of the main program or in `main`. It goes through the bytes in input order. For empty input, it skips the body. The current byte `b` is available only inside the loop and has the range of `u8`. When it is on the left side of a comparison, you can use a string that encodes exactly one byte on the right, for example `b == "A"`. For `b == stała` and `b != stała` (`stała` is a constant), a numeric literal must be within 0…255.

`print` appends the result without a separator and without an end of line. A string gives UTF-8 bytes, a number gives ASCII decimal digits with a minus if needed, and the current byte of the loop on its own gives one raw byte. `print b + 0` prints the numeric value. An ordinary `u8` variable or parameter is also a number, so after you pass the byte `A` to `fn f(b: u8) { print b }`, the result is `65`. To print a flag, choose a string with `if`.

```aim
for b in input {
    print b
    print "="
    print b + 0
    print "\n"
}
```
<!-- output: "A=65\nB=66\n" -->
<!-- input: "AB" -->

### Processing in chunks

Every independent run starts from the initial state. In [streaming mode](../strumienie.md), successive chunks of one input share the state. The end of a chunk does not end the loop over the input. An empty chunk without an end marker does not execute any step. After passing all the bytes, you must mark the end of the input with `final = true`, also when the last chunk is empty. A program can stop earlier, for example through `return` from `main`.

For the same model and the same bytes, a successful run gives the same combined result however the input is split into chunks. Status 0 with `halted = false` means that the program is waiting for more data, and with `halted = true` that it has ended successfully. After an error or a stop, the next independent stream needs the initial state again. Do not move states between different models or versions of weights.

SafeTensors keeps the same tensors for both modes. An ONNX export with `--stream` adds the inputs `state` and `final` and the outputs `state_out` and `halted`. The [ONNX interface](../strumienie.md#protokół-onnx-bez-aim) describes how to pass the state and handle the end of the input.

## 7. Classifiers, ensembles and training

```ebnf
model       = [ "immutable" | "adaptive" ] "model" id ( "from" napis | "{" "input" nat [ ";" ]
              { "hidden" nat "relu" [ ";" ] } "output" nat [ ";" ] "}" )
zespol      = "ensemble" id "=" "[" id "," id { "," id } "]"
trening     = "train" id "from" napis "{" { opcja [ ";" ] } "}"
opcja       = "epochs" nat | "learning_rate" nat [ "." nat ]
            | "seed" nat | "validate" napis
            | "classes" "[" napis "," napis { "," napis } "]"
```

Here `zespol` is an ensemble, `trening` is training and `opcja` is an option.

**Model.** `model … from` loads a local SafeTensors or ONNX classifier. It accepts a [chain of dense layers](../modele.md#jak-przygotować-własny-klasyfikator) with `float32` weights, ReLU activation between layers and raw class scores at the output. 1…256 inputs and 2…256 output classes are allowed. You can leave out hidden layers or give up to seven, each with a width of 1…256. This also applies to models declared locally.

**Call.** For N inputs, pass N numeric expressions with ranges that fit in 0…255, or one array of type `[u8; N]`. The array elements correspond to the features in index order from zero. The author of the model decides the order of the features. The names of variables and function parameters do not rearrange the arguments automatically.

**Prediction.** The result is a class index from 0 to `C - 1` for C classes. The highest score wins, and in a tie the lowest index wins. The notation `let (id, p) = modelName(...)` also returns a score of 0…100 in the type `u7`. Without `let`, both numeric variables must already exist, have different names and be able to hold the ranges of the results.

**Ensemble.** `ensemble` needs at least two different model names with the same number of inputs and classes. Nesting ensembles is forbidden. All models in an ensemble have identical descriptions of features and classes, including their order, or none of them has a description. In the second case, the author of the program makes sure that the meaning and order of the data match.

A single network chooses a class from its logits. An ensemble averages the softmax distributions of all its members class by class, with equal weights. The score is `floor(100 × p + 0,5)` (the `0,5` is a decimal 0.5) for the highest value in the distribution of a single network or in the average of the ensemble. Softmax is computed in `float64` after the maximum is subtracted. Differences in the rounding of `float32` logits can affect decisions close to a class boundary. The value of the score does not guarantee any particular accuracy on new data. In the example below, `nie wiem` means "I don't know".

```aim
model a from "examples/models/color.safetensors"
model b from "examples/models/color_alt.safetensors"
ensemble mix = [a, b]
let rgb: [u8; 3] = [128, 128, 128]
let (label, score) = mix(rgb)
if score >= 80 { print label } else { print "nie wiem" }
```
<!-- output: "nie wiem" -->

**Training.** A local architecture definition needs exactly one `train` block with the same name. An imported classifier and an ensemble cannot be trained. Give the options in any order, each at most once. Training finishes before the program runs.

| Option | Allowed values |
|---|---|
| `epochs` | A required integer, 1…100,000. |
| `learning_rate` | A required number greater than zero and not greater than 1. A point separates the fractional part. |
| `seed` | An integer 0…2³² − 1, 42 by default. |
| `validate` | The path to another CSV file, used only for evaluation. |
| `classes` | A list of exactly C class names, in order from class 0 to `C - 1`. It requires a CSV header. |

The [training data](trening.md#preparing-your-own-csv-files) is 1…100,000 CSV records in UTF-8. Each record contains N input values 0…255 and a class number in the last column. The separator is a comma. An optional header needs unique, non-empty names and `label` as the last field. Training needs samples of all classes. Validation data has the same column layout and the same header, or both files leave it out. The validation set can leave out some classes. The class names in the example below are Polish colour names: black, white, red, green, blue and yellow.

```aim
model rgb { input 3 hidden 12 relu output 6 }
train rgb from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
    classes ["czarny", "biały", "czerwony", "zielony", "niebieski", "żółty"]
    validate "examples/data/colors_test.csv"
}
print rgb(42, 71, 238)
```
<!-- output: "4" -->

**Description of features and classes.** When `classes` is given, the compiler includes the feature names from the header of the training CSV and the class names from the code. Each name must contain 1…128 printable characters, without white space at the beginning or end. Names must be unique within their list. The name `label` is reserved for the last CSV column. Without `classes`, a locally trained classifier has no description, even if the CSV contains a header. An import from a file keeps the description when there is one.

The description lets you [evaluate](../ocena.md) a particular network in a program and [replace its weights](../wymiana.md) in a new file without rebuilding the logic. Replacement requires matching names and order of features and classes, and matching types and sizes of all layers. It covers all references to the same network, also in ensembles. Check again how the rules that use its results behave.

**Reference training.** The compiler standardises the features on the training data and performs one gradient descent step per epoch for the mean cross-entropy. The standardisation is included in the first layer. A seed makes training easier to repeat, but it does not guarantee weights that are identical bit for bit on different platforms.

## 8. Errors and limits

Syntax errors, unknown names, mismatched types or ranges, invalid dependencies and exceeded compilation limits stop the program from being created. The compiler also checks unused function definitions. Functions that are not called do not increase the size of the network or its step budget.

| Execution status | Meaning |
|---:|---|
| 0 | Success, or waiting for the next chunk. An empty result is allowed. |
| 1 | A dynamic index outside the array. |
| 2 | A `while` condition that is still true after the limit is used up. |
| 3 | Division or modulo by zero. |
| 4 | An invalid label passed to `learn`. |
| 5 | A network being taught produced a result outside the range of `float32`. |
| −1 | The step budget ran out without the required stop or move to the next chunk. |

In a one-off run, and in the default chunked run in the CLI, an error invalidates the whole result, including bytes printed earlier. With `--live`, and when you receive successive chunks directly from the model, an error invalidates the current chunk. The receiver may already have the bytes from earlier successful chunks.

An ordinary ONNX graph without `while`, dynamic indexing, division and modulo may have no separate status output. A streaming graph always returns a status. The model status and the process exit code are separate values. The `aim run` command returns process code 1 when the program ends with an execution error.

### Limits of the reference compiler

| Resource | Maximum |
|---|---:|
| Depth of the import chain | 64 |
| Nesting of blocks and expressions | 64 levels each |
| Program state `H` | 8192 elements |
| ReLU layer that controls the program, `R` | 32,768 neurons |
| Components of the `W` and `V` connections before repeated ones are summed | 1,000,000 |
| Dense tensors `h0`, `W`, `b`, `V` counted as `float32` | 32 MiB |
| Argument addresses and call sites of classifiers | 32 MiB |
| File of a single imported classifier | 8 MiB |
| Step budget per byte or end-of-input marker | 10,000,000 |

When the compiler expands a function call, it counts the surrounding blocks, expressions and calls towards the nesting limit. It checks the structure of the network before optimisation and training. The [guide to larger programs](../skalowanie.md) shows how to reduce the number of connections and the size of the state.

The budget `B` is stored in `steps_per_token`, and when this field is missing, it equals `H`. For N bytes, the limit of a one-off run is `B × (N + 1)`. For a chunk of N bytes, the limit is `B × N`, increased by `B` only when there is an end-of-input marker. The compiler takes the limits of nested loops into account.

## 9. Learning at run time and update rules

- You can put `adaptive` or `immutable` before `model`. A program can teach only an `adaptive` model. The instruction `learn nazwa(argumenty) = etykieta` (name, arguments, label) takes the same arguments as an ordinary prediction, including a whole vector. The label is an expression with a range that fits in 0…255. A constant outside the set of classes is a compilation error. Other invalid labels stop the program with status 4.
- Each execution of the instruction corrects a wrong decision according to the [update rule of the last layer](../algorytm-uczenia.md). Later calls to this model, also in ensembles, use the new weights. The instruction does not print a result. The states of individual streams stay separate. An invalid numeric result of the layer being taught stops the program with status 5.
- The instruction `teach uczeń from nauczyciel(argumenty) threshold N` (`uczeń` is the student, `nauczyciel` the teacher) evaluates the arguments once and runs the teacher's prediction. If the rounded score is at least N, the same vector and the class number go to `learn`. N is an integer constant from 0…100. The teacher can be an ensemble. The student cannot belong to it or teach itself. All participants need matching descriptions of features and classes.
- `immutable fn` rules out direct and indirect dependencies on models other than `immutable` ones, including updates. The caller's arguments remain input data. The rule also applies to imported definitions. The [guide](../niezmienne.md) describes how the constraints apply when weights are replaced.
- Reading predictions alone does not cause corrections. A program starts with the weights in the file, unless you give it a saved state. After the run, you can keep the current state through the API. Changing the initial parameters in a new copy needs a separate step, for example [promote](../promocja.md).

## 10. Compatibility with AIM 1.0

- Programs in the [AIM 1.0 syntax](https://github.com/grzegorz2047/aim-language/blob/v1.0/docs/specyfikacja.md) keep their rules for calculations and input handling. Without the new options, existing scalar calls and models without class descriptions are still allowed. The [conformance tests](../../conformance/README.md) compare output bytes and statuses.
- The 2.0 runtime reads SafeTensors and ONNX programs from version 1.0. You can pass a SafeTensors file to the streaming runtime. To split input into chunks with ONNX, build the graph again with `--stream`.
- For programs with up to 2048 ReLU neurons that fit in the budget for dense tensors, the compiler keeps the dense layout by default. When either threshold is exceeded, it uses the [sparse layout](../rzadkie-wagi.md) by default. The option `--layout auto` compares the sizes of the available representations separately for both formats. Forcing `--layout dense` is subject to the 32 MiB limit.
- The 1.0 runtime does not support sparse SafeTensors tensors or the streaming interface. To deploy new programs, use a runtime that matches the version of their format. Matching results do not require an identical layout or number of weights.
