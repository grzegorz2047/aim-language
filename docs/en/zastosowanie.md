# When AIM is worth using

**English** · [Polski](../zastosowanie.md)

Imagine a station that reads paper forms and has no network access. The scanner already delivers the fields cut out, and the station's software accepts updates as a single ONNX file. The supplier wants to improve handwriting recognition without changing the rules for empty fields, invalid data and uncertain decisions.

In the [source of the reader](../../examples/digits/reader.aim), you write the rules once. The compiler encodes them in the control weights and includes the trained classifier. To read the fields, you only need ONNX Runtime on a CPU and an application that passes in the bytes and receives the result and the status. The device does not need the compiler, a CSV file or extensions with custom operators. In the [streaming](../strumienie.md) variant, the application also passes the state between calls.

## How to check whether it works

1. Go through the [example with digits](cyfry.md). The first five fields give `0`, `1`, `?`, `3`, `4` in turn. The third character is sent to be read again. Only the script that presents the result knows the expected value.
2. Assess the cost of checking by hand. On 1797 fields from the [UCI dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), a threshold of 90 sent 223 to be checked. Of the 1574 accepted readings, 9 were wrong. If every mistake has serious consequences, a threshold alone is not enough.
3. Practise an update without building the program again. In the [example with signs](../symbole.md), prepare both sets of weights and carry out steps 1 and 2. The commands below check the scope of the changes and the quality of the new network in the same PowerShell window.

```powershell
.\aim.cmd audit "$d/reader.opt.stream.onnx" "$d/reader.opt.stream.updated.onnx" --model symbol --require-change
.\aim.cmd evaluate "$d/reader.opt.stream.updated.onnx" "$d/data/test.csv" --model symbol --threshold 90
```

The [audit](../audyt.md) should confirm that only the parameters of the `symbol` network have changed. On the synthetic test, the second network recognised 90 of 90 images correctly, 88 of them with a score of at least 90. Finally, carry out step 3 of the example with signs. It also checks how empty and incomplete input is handled in ONNX alone.

## Limits of use

The digit reader takes 64 bytes at a time, with values from 0 to 16. Finding the fields on the page and preparing them from the scan is still the job of the input system. The UCI results do not let you predict the number of errors on the forms of a particular company. Before deployment, check samples from the target scanner and from people other than those whose handwriting was used for training.

AIM has limited memory and a limited number of steps per byte. If what matters most is how fast simple rules run, [measure the time and memory](../profilowanie.md) on the target device. A sparse model can be much smaller but take longer to run.

## What sets AIM apart

Compiling a program into weights has been done before. [Tracr](https://github.com/google-deepmind/tracr) turns RASP programs into transformer weights. [Percepta](https://github.com/Percepta-Core/transformer-vm) describes running programs in a machine based on a transformer. [Hummingbird](https://github.com/microsoft/hummingbird) converts trained classical machine learning models into tensor computations. You can also [build and combine ONNX graphs yourself](https://onnx.ai/onnx/intro/converters.html).

In AIM, you can describe stream handling, decision rules and training in one project, then replace only the chosen classifier and compare both versions without the sources. This is a practical feature of the toolkit. We have found no grounds for claiming that this task cannot be done in another language.
