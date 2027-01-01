# Training a classifier in AIM Language

**English** · [Polski](../trening.md)

In a single `.aim` file you can describe a network, point to training examples and write a program that uses its decisions. **Training happens during compilation.** The next time you run the model, it uses the saved weights. Giving new data with `run` does not change these weights.

## From a CSV file to a working program

After [installing the dependencies](cli.md), open PowerShell in the repository folder. The ready-made [train.aim](../../examples/train.aim) learns to recognise six colours, and then reads three bytes at a time in the order R, G, B.

```powershell
.\aim.cmd build .\examples\train.aim
.\aim.cmd run .\examples\train.onnx --bytes 230 32 55 42 71 238
```

The first three bytes describe a red pixel, the next three a blue one. The program prints the class number of each pixel on a separate line.

```text
2
4
```

You can change the data after `--bytes` and repeat just `run`. Empty input gives empty output. When one or two bytes are left at the end, the program adds the line `Brakuje składowych RGB` (RGB components are missing).

To compare the quality of classifiers on another dataset, add class names to the training and use the [`evaluate` command](../ocena.md). The description lets you check whether the models in an ensemble use the same order of features and classes.

## What the compiler saves

The `build` command saves, next to the source, the program with built-in weights and a separate classifier that you can use in another program.

| Files in the `examples` folder | Contents | How to use them |
|---|---|---|
| `train.onnx`, `train.safetensors` | A program that reads bytes, classifies pixels and prints the results | Choose one file and run it with `aim run`. |
| `train.classifier.onnx`, `train.classifier.safetensors` | The trained network named `classifier` | Check it with `aim inspect` or import it with `model … from`. |

If you need only the classifier, use the `train` command. It trains the network and saves both files with `.classifier` in the name. It does not create or update the files of the whole program.

```powershell
.\aim.cmd train .\examples\train.aim
.\aim.cmd inspect .\examples\train.classifier.safetensors
```

In another `.aim` file in the `examples` folder, you can now declare `model color from "train.classifier.safetensors"` and call `color(230, 32, 55)`. You will find more details in the [guide to importing models](../modele.md).

## Your own program that learns from data

Each AIM block below is an independent program. Save the example you choose as `piksel.aim` in the main folder of the repository. Paths to the data are relative to the source file.

```aim
model classifier {
    input 3
    hidden 12 relu
    output 6
}

train classifier from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
    seed 42
    validate "examples/data/colors_test.csv"
}

print classifier(230, 32, 55)
```
<!-- output: "2" -->

```powershell
.\aim.cmd build .\piksel.aim
.\aim.cmd run .\piksel.safetensors
```

The program returns `2`. The `model` declaration sets three input features, one hidden layer with 12 ReLU neurons and six output classes. The `train` block points to the data and the training settings. Put both blocks at file level, outside functions.

| Setting | Meaning |
|---|---|
| `epochs` | Required number of passes through the training set, from 1 to 100,000. In each epoch, AIM updates the weights once, based on all examples. |
| `learning_rate` | Required rate, greater than 0 and not greater than 1. Write fractions with a decimal point. Too large a step can make learning harder. |
| `seed` | Optional random seed from 0 to 4,294,967,295. The default value is 42. A fixed seed makes it easier to repeat an experiment. |
| `validate` | Optional path to a separate dataset used to evaluate the trained network. |
| `weights` | Optional weight format: `f32` (default) or `int8`. The `int8` setting stores weights as dyadic multiples `q · 2^e` (`-127…127`), keeping the original logit scale while making multi-layer frames exact for WebAssembly packing. |
| `text_ngrams` | Optional UTF-8 character n-gram bucket count from 8 to 256 (equal to `input`). Trains the classifier directly on a two-column CSV file (`text,label`) with the same hashing as `ngrams(vector, K)`. |

A model can have from 1 to 256 inputs and from 2 to 256 classes. You can add up to seven `hidden` layers of 1 to 256 neurons, or leave them all out. The linear classifier below uses the default seed and skips validation.

```aim
model linear {
    input 3
    output 6
}

train linear from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
}

print linear(42, 71, 238)
```
<!-- output: "4" -->

## Preparing your own CSV files

The [training set](../../examples/data/colors.csv) contains 48 hand-picked, synthetic RGB samples, eight per class. The [validation set](../../examples/data/colors_test.csv) contains 18 other samples, three per class. Below is one training row for each colour.

```csv
r,g,b,label
0,0,0,0
255,255,255,1
255,0,0,2
0,255,0,3
0,0,255,4
255,255,0,5
```

The class numbers are the same in both files. Class 0 means black, 1 white, 2 red, 3 green, 4 blue, and 5 yellow. Keep the same numbering in the program that interprets the result.

1. Save from 1 to 100,000 rows of data in UTF-8 with commas as separators. The BOM marker at the start is optional. AIM skips empty lines and removes whitespace around fields.
2. In each row of data, put exactly as many features as you give in `input`, and the class index at the end. Use unsigned decimal whole numbers. Features are in the range 0 to 255.
3. The header is optional. If you add it, give the columns non-empty, unique names, and name the last one exactly `label`.
4. Include every class from 0 to `output − 1` in the training. Keep the order of features constant, also when you call the model.
5. If you use `validate`, prepare a separate, non-empty file. Both files must have an identical header, or both must leave it out. Validation can cover only some of the classes.

## How training works

AIM computes the mean and standard deviation of each feature from the training data. It subtracts the mean from the value and divides the difference by the deviation. For a constant column it uses a divisor of 1. During export it includes this conversion in the weights and biases of the first layer. That is why you still pass ordinary bytes to the finished model.

In each epoch, AIM computes the probability distribution of the classes with the softmax function and measures the error with cross-entropy. Then it corrects the weights with the gradient descent method. It computes accuracy for the final `float32` parameters.

## How to read the results

**Training accuracy** measures the share of correct classifications among the examples used to fit the weights. **Validation accuracy** measures the same on separate data that does not change the weights. When the first value is high and the second is clearly lower, check the variety of the examples, the correctness of the labels and the order of the features.

In a trial with the settings from `train.aim`, the model correctly recognised 48 of 48 training samples and 18 of 18 validation samples. Both sets are small and contain colours close to the six reference colours. This result does not guarantee good classification of other shades. Before you use the model on new data, check edge cases and consider a [threshold for rejecting uncertain decisions](hybrydy.md). After you change the CSV or the settings, run `build` again so that the program uses the new weights.
