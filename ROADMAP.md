# AIM · An informal roadmap

**English** · [Polski](ROADMAP.pl.md) · [Introduction to AIM](README.md)

**We want to make a trained model as easy to read and change as a program.** Imagine opening a model, finding the part responsible for a specific behavior and replacing it with a few lines of code. AIM would show you which answers changed, how much memory you saved and how fast the whole model runs.

This is a research direction and a set of proposed experiments. Results may change the order of the work. There are no release dates attached.

## From a graph to a function

[AIM 26.0](docs/en/aim-26.md) already supports the first few steps.

1. [Open a supported ONNX model](docs/onnx-net-23.md) with `aim convert`. You get network code and weights. AIM can store the weights separately in a `.safetensors` file. The `--strict` option requires every operation to be expressed in AIM code.
2. [Find repeated computations](docs/funkcje-aimonnx-25.md). Write a function once, import it from another file and call it with different weights, including in `net multi`. Shorter code alone does not reduce the size of the weights.
3. Build the model with `aim build` and compare it with the original using `aim verify`. Agreement covers the inputs tested. A proof for all inputs would require a separate argument.

The next step is to understand **what the learned weights do**. We want a single AIM program to combine readable functions, conditions and the computations that still need weights. [A small two-head example](examples/net/uwaga/uwaga.aim) illustrates the split using random weights.

## What a discovered rule can look like

In a separate experiment, we ran all 30 layers of SmolLM2-135M-Instruct in one AIM program with real weights and functions. One rule approximated the attention pattern of head 8 in layer 6. Both indices start at zero.

At the last token of “The cat came home”, the rule combines three vectors. The coefficients below are rounded.

| Component | Share |
|---|---:|
| Value at the current token | 22.54% |
| Value at the first token of the text | 24.64% |
| Mean of the values from the beginning through the current token | 52.82% |

Learned weights still compute each token’s value vector and transform the head’s output. The rule decides how to combine the values. A single word can occupy several token positions.

We evaluated four rules in Python on 160 new articles and 40 conversations. Only this one beat all three controls on both sets. The controls were zeroing the head, using a mean attention pattern and borrowing a rule from another head. On the articles, the original model still predicted the next token better by 0.002844 nats per token in negative log-likelihood (NLL). Lower NLL is better.

**How much memory could this save?** In a separate trial with 27 replacements, we could remove about 0.74% of the bytes used by learned parameters. We could not keep the NLL increase within 0.03 nats per token. Even a useful rule may save little space.

## Three approaches to compression

| Approach | What we have tested | What remains to be demonstrated |
|---|---|---|
| Reversible weight storage and computation on packed data | [SmolLM2-135M on Intel Arc 130V](docs/en/smol-sycl.md) matched ONNX DirectML bit for bit in 109 out of 109 cases. In a separate run, ordinary `generate` peaked at 600.02 MiB of process memory. | How much memory the whole run uses, including the GPU, and whether the results carry over to other devices and models. |
| Different precision for different parts of the network | In a Qwen3-0.6B experiment with equal package sizes, assigning precision by its effect on predictions beat assigning it by weight error alone on 43 of 48 texts. It won on 26 texts against INT4 G256 and on 27 against INT4 with a fitted scale, both of similar size. The original model won on all 48. | Whether we can identify the parts that need higher precision at lower cost and preserve answer quality. |
| Functions in place of selected computations | The attention experiment showed that a readable rule could capture some of a head’s behavior. | Whether we save memory and time after physically removing weights and accounting for the cost of the function. |

It also helps to compare different models at similar file sizes. In a [Qwen2.5 trial with GGUF files](docs/qwen2-iq32.md) of about 8 GB each, 14B IQ4_XS passed 8 of 24 tasks and 32B IQ1_M passed 3. The task scores were statistically inconclusive. The 14B model predicted text better in all eight windows. Of the two, we would test 14B on a laptop first.

## Where trials stopped

- **Recognizing blocks.** Across seven new graphs, the tool found 24 of the 30 block types we looked for. On BLOOM it found only 2 of 5, below the required minimum of 60% per graph.
- **Changing an answer.** The version with a condition changed fewer answers to unrelated questions, but still triggered on similar questions that called for a different answer. Getting one target question right is insufficient evidence that the model has learned a fact.
- **Choosing blocks for higher precision.** Two processes produced different results for the first batch of three texts. We stopped before the final evaluation. We still do not know whether the cheaper selection method matches a full search.

## What we propose to do next

We are pursuing two questions. When we discover a rule, can we predict what will change if we intervene in the model? When we compress a model, what happens to its size, answer quality and runtime? We would combine the methods once each has shown a benefit on its own.

1. **Check the weight formats.** Compare seven ways of reconstructing weights on Qwen3-0.6B and SmolLM2-360M. Even a large drop in reconstruction error cannot establish that answers improved. That requires a separate test on text.
2. **Trace a reproducibility problem.** We plan to compare the first and subsequent calls on synthetic data in fresh processes. If the discrepancy recurs, we will look for the first layer where the results diverge. We will set a trial limit in advance.
3. **Test rules on a larger model.** In a separate trial on SmolLM2-360M, check repeatability on synthetic inputs before screening 480 heads against five rules, for 2,400 pairs. Select at most one pair. First check whether replacing the head’s output with its mean hurts predictions. Then require the rule to recover at least 80% of that loss and beat simpler alternatives. If there is no candidate or the measurement lacks precision, the 432 texts reserved for final evaluation stay unused. One successful pair cannot establish that the rule works for other heads.
4. **Test how useful the debugger is.** Before intervening in the model, record which answers we expect to change. Check whether our predictions beat always guessing that nothing will change. Include similar questions where the answer should stay the same.
5. **Try `if` in `net` graphs.** Check both branches and the choice between them. The verifier should catch a change to a weight used only in `else`, even if the test data always takes the first branch. Measure separately how much work the model actually skips.
6. **After the attention trial, look inside [feed-forward layers (FFNs)](docs/podprzestrzenie-25.md).** Choose one layer and one behavior. Test whether a function can take over the work of a small group of neurons. On new texts, compare the effect with removing the group, replacing it with its mean, using a mismatched rule and changing random groups of similar size and activity.
7. **Compare execution on a laptop.** First run the same version on both sides to estimate measurement noise. Use the same byte budget for the entire package, including headers, scales, the vocabulary table and normalization parameters. Compare quality, peak memory, unpacking time, time to first token and generation speed.

On the same hardware we aim to retain **at least 99% of the original throughput** in tokens per second. We allow at most a 1% drop. If the uncertainty interval crosses the threshold, the result stays inconclusive. We check bitwise agreement for lossless modes and assess answer quality separately when changing precision.

ONNX remains the default. Support for additional CPUs, GPUs and NPUs needs measurements on each device.
