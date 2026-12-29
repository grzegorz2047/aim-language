# A reader of digits from a form in AIM 2.3

**English** · [Polski](../cyfry.md)

The [`reader.aim` program](../../examples/digits/reader.aim) reads the fields of a form one after another. In each field it expects a single handwritten digit. It checks the range of values, recognises an empty field, runs a classifier, and marks decisions with a score below 90% with the character `?`. After compilation, all these rules and weights go into a single ONNX or SafeTensors file.

The input consists of fields that have already been cut out and centred. With your own scan, you first need to find the fields, extract the characters and scale them to the right form.

## 1. Prepare the data locally

Download the [original ZIP archive from UCI](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) and save it, for example, as `uci-digits.zip` next to `aim.cmd`. You do not need to unpack it. The rest of the work is done without a network connection.

After [installing the dependencies](cli.md), run the command below in PowerShell in the repository folder. In an active environment on Linux or macOS, use `python` instead of `.\.venv\Scripts\python.exe`, and `python aim.py` instead of `.\aim.cmd`.

```powershell
.\.venv\Scripts\python.exe examples/digits/prepare.py uci-digits.zip
```

The [preparation script](../../examples/digits/prepare.py) reads only `optdigits.tra` and `optdigits.tes` from the archive. It checks the number of rows, the number of columns and the ranges of values. It keeps the split, the order and the values, and adds the headers `r0c0`…`r7c7`, `label`. In the new folder `dist/digits` it puts the files `train.csv`, `test.csv` and a copy of `reader.aim`. If the folder already exists, choose a new path with `--output` and use it in all commands.

## 2. Train and build the program

```powershell
.\aim.cmd check dist/digits/reader.aim
.\aim.cmd build --layout sparse -O dist/digits/reader.aim
```

The classifier has 64 inputs, a hidden layer with 64 ReLU neurons and 10 outputs for the digits from 0 to 9. Training covers 200 epochs with `learning_rate 0.5` and `seed 42`. It uses only the 3823 training examples. The file `test.csv` takes no part in training.

The full programs are `reader.opt.onnx` and `reader.opt.safetensors`. The files `reader.digit.onnx` and `reader.digit.safetensors` contain only the classifier. You can evaluate it separately or [replace it in a copy of the program](../wymiana.md).

## 3. Run the standalone ONNX

```powershell
.\.venv\Scripts\python.exe examples/digits/demo.py dist/digits/reader.opt.onnx dist/digits/test.csv
```

The [demo script](../../examples/digits/demo.py) needs Python, NumPy, ONNX Runtime, the full ONNX file and sample data. It passes the first five fields in one call, without labels. It adds the correct answers next to the result only when displaying it. With the `--count` option you can choose from 1 to 32 fields. In the test we ran, the result looked like this.

| Field | Correct digit | Reading |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | 1 | 1 |
| 3 | 2 | ? |
| 4 | 3 | 3 |
| 5 | 4 | 4 |

### Format of your own input

A single field takes 64 raw bytes. Divide a binary 32 × 32 image into 4 × 4 blocks and count the pixels of the character in each block. Pass the results, from 0 to 16, as an 8 × 8 grid, row by row, from left to right. The background has the value 0. For the next field, add the next 64 bytes without separators. Do not add labels or headers. The [UCI dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) uses this representation.

| Output line | Interpretation |
|---|---|
| `0`…`9` | The classifier got a score of at least 90%. |
| `?` | A lower score. Send the field to be read again. |
| `BLANK` | All 64 bytes are zero. |
| `INVALID` | At least one byte of a full field is greater than 16. The next field keeps its position. |
| `INCOMPLETE` | From 1 to 63 bytes were left at the end of the data. |

Empty input gives empty output. Each answer ends with an LF byte. You can also pass raw data to `aim run` with `--stdin` in an environment that preserves bytes. When written as text, the number 16 takes two ASCII bytes, so such a file does not meet the requirements of the reader.

## 4. Evaluate the network on 1797 test fields

```powershell
.\aim.cmd evaluate dist/digits/reader.opt.onnx dist/digits/test.csv --model digit --threshold 90
.\aim.cmd evaluate dist/digits/reader.opt.safetensors dist/digits/test.csv --model digit --threshold 90 --json
```

The [`evaluate`](../ocena.md) command reads the classifier's weights from the chosen file and computes the decisions in NumPy for the whole dataset. This measurement is about recognising digits. The separate demo from step 3 checks the execution of the whole application in ONNX Runtime on a small sample.

| Measure in the local test | Result |
|---|---:|
| Correct decisions before rejection | 1720 / 1797 (95.72%) |
| Accepted at the 90% threshold | 1574 / 1797 |
| Sent to be read again | 223 / 1797 |
| Correct among the accepted | 1565 / 1574 (99.43%) |
| Wrong among the accepted | 9 |

The threshold is applied after the largest softmax value has been rounded to AIM's whole percentage score. A score of 90% is not a guarantee of accuracy. Both versions of the file gave the same results with the same training. On other hardware, rounding can change individual decisions. When you plan to tune the threshold or the parameters, set aside part of the training set for validation, and keep the test set for the final measurement.

The trial covers isolated digits in the UCI representation. It does not measure how well fields are found on a page, how well letters are read, or how the reader copes with photos from a phone. The [tests on local synthetic data](../../tests/test_digits.py) check that empty, damaged and incomplete fields are handled correctly. You can run them without the UCI archive.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_digits
```

## 5. Check the reading through the whole ONNX program

Build the version with explicit state. Run the longer [test of the whole application](../../tests/verify_digits.py) if you want to repeat the measurement in ONNX Runtime. The script does not import the compiler.

```powershell
.\aim.cmd build --layout sparse -O --stream dist/digits/reader.aim
.\.venv\Scripts\python.exe tests/verify_digits.py dist/digits/reader.opt.stream.onnx dist/digits/test.csv --jobs 3
```

The script divides the dataset into independent groups of up to 100 fields. Each group starts in the initial state and goes through the graph in chunks of 251 bytes. This way the chunk boundaries cut across the images, which are 64 bytes long. A run on the CPU with three processes gave 1565 correct acceptances, 9 wrong ones and 223 question marks. The check covers the input rules, the threshold and the formatting. For this example, the regression criteria are at least 1500 accepted fields and at least 98% accuracy among them.

## Source and terms of use of the data

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI Machine Learning Repository, [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. The authors split the dataset by writer. Samples from 30 people are used for training, and samples from 13 others for the test. The repository contains the code that converts the data to CSV with headers. You download the data directly from UCI.
