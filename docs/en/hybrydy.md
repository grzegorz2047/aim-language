# Combining classifiers and rules in AIM Language

**English** · [Polski](../hybrydy.md)

What should a program do when it gets a grey pixel, but it knows only six colours and grey is not one of them? In AIM you can combine the scores of two networks and set a threshold below which the program answers "I don't know".

## Run the ready-made example

After [installing the dependencies](cli.md), open PowerShell in the repository folder. The program [hybrid.aim](../../examples/hybrid.aim) reads three bytes at a time in the order R, G, B. Give it a red, a grey and a blue pixel, one after another.

```powershell
.\aim.cmd build .\examples\hybrid.aim
.\aim.cmd run .\examples\hybrid.onnx --bytes 230 32 55 128 128 128 42 71 238
```

The output contains one line per pixel. The program answers in Polish: `czerwony` is red, `niebieski` is blue, and `nie wiem` means "I don't know".

```text
czerwony 98%
nie wiem 33%
niebieski 99%
```

If one or two components are missing at the end, the program adds the line `Brakuje składowych RGB` (RGB components are missing). You can pass the same data to `examples/hybrid.safetensors`.

## Class and score of a single model

Each AIM block below is a separate program. Save the example you choose as `piksel.aim` in the main folder of the repository, so that the paths to the [RGB classifiers](../modele.md) point to the right files.

```aim
model a from "examples/models/color.safetensors"

let (label, score) = a(128, 128, 128)
print label
print " "
print score
print "%"
```
<!-- output: "4 42%" -->

The first number is the class index. Here `4` means blue. The second number is the score of the winning class in per cent. The variable `score` has the type `u7`, and the model returns values from 0 to 100. The notation `let (label, score)` creates both variables at once.

## Two models and one threshold

The `ensemble` declaration creates an ensemble of classifiers. In this example the ensemble scores a grey pixel, and the program prints the class number only when the score is at least 80%.

```aim
model a from "examples/models/color.safetensors"
model b from "examples/models/color_alt.safetensors"
ensemble mix = [a, b]

let (label, score) = mix(128, 128, 128)
if score >= 80 {
    print label
} else {
    print "nie wiem"
}
print " "
print score
print "%"
```
<!-- output: "nie wiem 33%" -->

The threshold of 80 is a decision of the program's author. You can change it in the `if` condition. When you choose your own threshold, use labelled data from the intended use to check how many wrong recognitions you accept and how many answers you reject. A score of 80% does not in itself guarantee 80 correct decisions out of 100. That would require checking the calibration of the model on such data.

The condition works on the score rounded to a whole percentage. For example, the pixel `25, 30, 105` gets about 79.56%, so `score` is 80 and the program accepts the class. For the pixel `78, 109, 12` the score is 79 and the program answers "I don't know".

On [384 test samples](../../tests/test_color.py), changing the threshold gives the following results. Each sample was made from one of the six known colours by changing the RGB components. In this set, all accepted answers were correct. A high threshold also rejected many correct recognitions. To assess how unknown colours are recognised, you need separate data from outside the palette.

| Minimum score | Colour given | "I don't know" |
|---:|---:|---:|
| 70 | 349 | 35 |
| 80 | 197 | 187 |
| 90 | 115 | 269 |

If the class index is enough for you, use the call in an ordinary expression. You can combine weights in the ONNX and SafeTensors formats.

```aim
model a from "examples/models/color.onnx"
model b from "examples/models/color_alt.safetensors"
ensemble mix = [a, b]

print mix(230, 32, 55)
```
<!-- output: "2" -->

Three rules apply when you create an ensemble.

1. Put the declaration at file level and list at least two different model names. Ensembles cannot be nested.
2. All models must have the same number of inputs and the same number of classes. The inner layers can differ.
3. Check the meaning and order of the inputs and classes in every model. Matching dimensions will not reveal that the RGB channels were swapped to BGR or that the colours are numbered differently.

## Updating both values in a loop

When the variables already exist, leave out `let`. Choose two different numeric variables that can hold the class index and the score. Below, each byte means brightness. The program passes its value to all three channels.

```aim
model a from "examples/models/color.safetensors"

let label: u8 = 0
let score: u7 = 0
for v in input {
    (label, score) = a(v, v, v)
    print label
    print " "
    print score
    print "%\n"
}
```
<!-- output: "0 100%\n0 94%\n" -->
<!-- input: "\u0000P" -->

After you save the example in `piksel.aim`, give two brightness values with `--bytes`.

```powershell
.\aim.cmd build .\piksel.aim
.\aim.cmd run .\piksel.safetensors --bytes 0 80
```

Both samples get class 0, which is black. The score changes from 100% to 94%.

## How an ensemble computes the score

Each network computes raw class scores in `float32` precision. AIM subtracts the largest score before exponentiation and computes the softmax function in `float64` precision. This way even large values can be converted into a probability distribution.

The ensemble computes the mean for **each class separately**, giving every model the same weight. Then it chooses the largest mean. In a tie, the class with the lowest index wins. Only now does AIM round the score to a whole percentage, using the rule `floor(100 × p + 0,5)`. The comma in `0,5` is a decimal comma, so it means 0.5. For a single model, it applies the same rule to the largest softmax value. With 256 equally likely classes, the highest score is about 0.39%, so the program gets class 0 and a score of 0%.

| RGB | Network with ReLU | Linear model | Ensemble |
|---|---|---|---|
| 230, 32, 55 | red 100% | red 97% | red 98% |
| 128, 128, 128 | blue 42% | white 24% | blue 33% |
| 42, 71, 238 | blue 100% | blue 97% | blue 99% |
| 255, 128, 0 | red 70% | yellow 58% | red 56% |

The last row shows why the mean of the displayed percentages would give a wrong result. The score of 58% is for yellow. To compute the result for red, AIM uses the score of red in both networks.

## Common errors

| Problem | How to fix it |
|---|---|
| The type of the variable is too narrow for the score | Use at least `u7`. A `u6` variable holds at most 63. |
| One of the variables already exists | Declare both before the loop, and in its body save the result with `(label, score) = mix(...)`. |
| The pair comes from an ordinary function | Take the pair directly from the call of a model or an ensemble. AIM functions return at most one value. |
| The models have different dimensions | Run `aim inspect` for each input file. Check the number of inputs and classes, and then their order in the training code. |

## How to rebuild the second model

The first network has 12 hidden neurons with ReLU activation. The second classifier is a logistic regression with 24 parameters and no hidden layer. Both models take three bytes and use the same order of the six classes.

The [training script](../../examples/models/train_color.py) with the `--alt` option draws a separate set of 768 synthetic RGB samples with the seed 2026. It starts from zero weights and performs 250 steps of gradient descent. Then it saves only `color_alt.safetensors`. To keep the included weights and save the new file separately, use `--output-dir`. In the commands below, the folder `moje-modele` means "my models".

```powershell
.\.venv\Scripts\python.exe .\examples\models\train_color.py --alt --output-dir .\moje-modele
.\aim.cmd inspect .\moje-modele\color_alt.safetensors
```

To use the new weights, change the path in the `model b` declaration and compile the program again.
