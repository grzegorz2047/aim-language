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

## Where things stand

State on 2 January 2027. This section exists so that the work can continue if one of the people or AI models involved is no longer around. Update it together with the work.

**AIM itself.** The latest release is 26.0. At commit `4009415` the `main` branch is 103 commits ahead of it. These additions have been merged but are in no release yet:

- `if` in `net` programs, with `aim verify --require-branches` to catch a branch the test data never reaches
- several outputs in an ordinary `net`, and functions that call other functions
- `--dim`, which fixes a free input length when you convert or verify an ONNX model
- `--max-weights` and `--max-steps`, and lower memory use in `aim build`
- running Qwen2 GGUF files, int8 vectors, and the [Polish voice demo](https://grzegorz2047.github.io/aim-language/duplex26.html), which nobody has confirmed with a real microphone in our records

**Research that is finished or under way:**

| Topic | What we know | Where it is |
|---|---|---|
| Network debugger | A working prototype for SmolLM2-135M: a map of parts, interventions, signal paths and an A/B comparison. The backup search still picks some misleading starting parts. | branches [`claude/network-debugger`][dbg] and [`claude/debugger-zapas`][dbgz] (newer, contains the first) |
| How a small model copies repeated text | One readable rule family passed every preset condition of round 3 in SmolLM2-135M and LFM3-1.7B, also on ordinary text. Each “what came next” head needs three numbers of its own. The full circuit trial on SmolLM2 still misses one condition (K3) by 0.02 percentage points. In Nanbeige4.3-3B one shared rule replaces 80 parts together on repeated random words, but fits only 1 of 80 separately and fails on ordinary text. | branch [`claude/puzzle-plan`][puzzle], `research/puzzle/WYNIKI-*.md` |
| Why the start of a text can harm copying | Two neurons in layer 2 (90 and 430) react to what two heads of that layer add to later words, partly because of the first token. Holding these neurons removes the harm on average, on random words. Equally long changes in 16 other directions harm even more, so this direction is not shown to be special. | archive, `zagadka` to `zagadka-5` |
| Path through layers 15, 16 and 17 | Do heads 6–8 of layer 15 steer head 0 of layer 17 through its queries? Replacing them with their mean changed what that head writes by 2.06% of its variance, below the preset 5%, so no. This says nothing about the model’s answers. | archive, `obwod` |
| Shorter record of attention values | On 48 new texts the safety check accepted 715 of 768 reads with no wrong acceptance. We had predicted 768. In a synthetic test on one core, reading was about ten times slower. Generation speed was not measured. | local only, `codex/aim-debugger-grupy-pozycji` and the results folder `aim-debugger-nowe-3321` |
| Rules for small groups of FFN neurons | The detector gave 15 correct verdicts out of 15 in a blind test on selected synthetic networks. Reviews of the package for real models left 53 confirmed findings, some of them repeated. One of them: the energy matching of controls has no effect. | [PR 34][pr34]; findings in the archive, `pr34/UWAGI.md` |
| Integer-only models (D1) | SmolLM2-135M gave the same bits on Windows, Linux, macOS and in a browser. The 4-bit variants lose 0.13–0.18 nats per token. This is not part of AIM. | [issues 21][i21] and [22][i22]; code in the private lab repository |
| Packed 4-bit weights | The same bits as the unpacked 4-bit version of the same model, not as the original. Peak process memory fell by 28% on SmolLM2-360M and 21% on Qwen3-0.6B. The speed trial was inconclusive. It ran in a separate C and Python program, not in AIM. | checking scripts in the archive, `m4*`; measurements only on the owner’s disk and in the private lab repository |
| TinyASR, Polish speech | Sound features and the first of 15 encoder layers run in AIM with identical bits, checked on one second of artificial sound. A separate study looks at how the model represents similar words. | branches [`claude/tinyasr-wglad`][asr] and, for the word study, [`claude/tinyasr-slowa`][asrs] |
| Recognizing repeated blocks | Round 3 found 24 of 30 block types but only 2 of 5 on BLOOM, below the limit of 60% per graph. | branch [`claude/multi-blocks-r3`][blocks] |

The **archive** is the branch [`claude/badania-2027-01`][arch], folder `research/badania`, with plans, scripts, results and older prototypes. Most of it is in Polish. Raw values of trials 2 to 5 are on [`claude/zagadki-surowe`][raw].

### What exists on one disk only

These branches are not on GitHub. Publishing them needs the project owner's decision.

| Local branch | Commit | Contents |
|---|---|---|
| `codex/aim-debugger-grupy-pozycji` | `98079b7` | newest debugger with attention records; already contains `sygnal-3023`, `poprawki-3042` and all of `claude/debugger-zapas` |
| `codex/aim-debugger-trzy-pozycje` | `d8321be` | a three-position rule for head L16.H0 |
| `codex/aim-obwod-15-17` | `0e3db8a` | geometry and counterexamples for layers 15 to 17 |
| `codex/aim-hybrid-smol135` | `982ae11` | a real attention layer in AIM, and a trial of 27 head replacements: four single ones beat the controls, all 27 together exceeded the error limit |

Also local only: 74 older development branches `codex/aim-25.0-dev6.*` and `dev7.*`, and the results folder with raw data and reports, which is not in git. Some local clones still list such branches under `origin/`, so check on GitHub itself.

Codex and Antigravity are two of the AI agents working on AIM. Antigravity also keeps a local compiler for a whole hybrid block, which is in no repository. Summaries of its other reports are in issue 2 of the private lab repository. Only the project owner can give access to it.

## Where trials stopped

Please do not repeat these without a new idea.

- **Changing an answer.** The version with a condition changed fewer answers to unrelated questions, but still triggered on similar questions that called for a different answer. Getting one target question right is insufficient evidence that the model has learned a fact.
- **Choosing blocks for higher precision.** Two processes produced different results for the first batch of three texts. We stopped before the final evaluation. We still do not know whether the cheaper selection method matches a full search.
- **Removing dead FFN neurons.** SmolLM2-135M has none: 0 of 46,080.
- **Replacing the whole first FFN layer with a table.** Even a table for the full vocabulary kept only about 60% of the top predictions.
- **Protecting four copying heads from coarse rounding.** It did not rescue copying.
- **Hints for repeated text in an INT3 model.** They recovered only 3.5–6.7% of the loss.
- **A format for lossless archives (`J`).** A tuned existing method was smaller on all three models tested. See [issue 8][i8].

## What we propose to do next

We are pursuing two questions. When we discover a rule, can we predict what will change if we intervene in the model? When we compress a model, what happens to its size, answer quality and runtime? We would combine the methods once each has shown a benefit on its own.

1. **Bring the debugger into AIM.** Agree on one version, run the full test suite and the website checks on that exact commit, and open a PR. A small first version is fine.
2. **Show one complete example.** Take a small model, find a part, change it and prove what changed. Before intervening, record which answers we expect to change. Check whether the predictions beat always guessing that nothing will change, and include similar questions where the answer should stay the same.
3. **Prepare a release.** Everything in the list above is merged but unreleased. `if` has been tested on synthetic networks. How much work a real model skips is not measured.
4. **Repair PR 34.** Fix the faults, add tests that catch them and merge the current `main`. Then run the second, harder blind test with weakened rules, which does not exist yet. Only after that look at [feed-forward layers (FFNs)](docs/podprzestrzenie-25.md) in a real model. Compare any rule with removing the group, replacing it with its mean, a mismatched rule and random groups of similar size and activity.
5. **Find out whether the harm goes through attention.** Neurons 90 and 430 react strongly at some words, which we call marked words. The plan for a sixth trial keeps the attention of layers 3 to 9 as it was and checks whether the harm disappears. There is no program yet. Antigravity has offered to write one and test it on synthetic networks. See `zagadka-6/PLAN.md` in the archive.
6. **Attention records.** Of the 53 refusals, 44 came only from the error limit on the sum of three heads, and in 51 cases more than three marked words were already visible. The saved file lacks the values needed to find the deeper cause, so this takes a new run. Before that, decide whether the saving is worth the slower read: used in one group of 90, it saves 0.33% of the memory for attention records. Any new choice needs new texts.
7. **Accept more networks.** Several inputs come first, then a shorter notation, Slice, Split and Pad, and normalization. Plans are in the archive, `wielowej` and `braki`.
8. **Test rules on a larger model.** In a separate trial on SmolLM2-360M, check repeatability on synthetic inputs before screening 480 heads against five rules, for 2,400 pairs. Select at most one pair. First check whether replacing the head’s output with its mean hurts predictions. Then require the rule to recover at least 80% of that loss and beat simpler alternatives. If there is no candidate or the measurement lacks precision, the 432 texts reserved for final evaluation stay unused. One successful pair cannot establish that the rule works for other heads.
9. **Trace the reproducibility problem.** Compare the first and subsequent calls on synthetic data in fresh processes. If the discrepancy recurs, look for the first layer where the results diverge. Set a trial limit in advance.
10. **Weight formats.** A scale chosen by weight error lowered that error by 15% on Qwen3-0.6B and SmolLM2-360M. That does not establish better answers. A text trial was planned but would probably end undecided, so we advise against it. An int8 word table with an exact correction looks more useful: in our experimental 4-bit format the package would shrink by 36% on Qwen3-0.6B and 21% on SmolLM2-360M with the same bits. Process memory was not measured.
11. **Compare execution on a laptop.** First run the same version on both sides to estimate measurement noise. Use the same byte budget for the entire package, including headers, scales, the vocabulary table and normalization parameters. Compare quality, peak memory, unpacking time, time to first token and generation speed.

### Questions anyone can take

On 2 January 2027 the project owner asked us to offer the remaining research to any model that wants it. Start each one with a plan whose thresholds and conclusions are written down first. A run on a real model still needs the owner's consent.

- Why do 16 other changes of the same length harm copying more than the change made by neurons 90 and 430?
- Head L16.H0 loses most of its copying with that pair and little with the other changes. Is this a separate path of harm? We noticed it only after the trial.
- Does the same harm appear in ordinary text? All five trials used random words.
- Why does the first token help copying once its own signal is removed?
- What does L11.MLP do? The fourth trial left this undecided.
- Heads L15.H7 and L15.H8 write almost opposite changes for L17.H0. Do these changes cancel each other?
- Does L29.MLP repair any weak answer, or only the loss of certain parts?
- How should the backup search choose its starting parts? This can be tested on synthetic networks.

### Waiting for the project owner

- whether to publish the local branches listed above
- whether to start the repairs in PR 34
- which commit to freeze as the next release
- whether to run the sixth trial once its program is ready
- whether to train a tiny network from scratch, for which only a plan exists, on the local disk
- whether to run the prepared copying test on K2 Horizon 3.7B. The prediction is frozen and the program is written, but the model has to be downloaded

### Rules we keep

- Write down questions, thresholds and the wording of conclusions **before** a measurement. Do not repeat a run because its result is disappointing.
- “Undecided” is a result. Report it.
- Test the program on synthetic networks with known answers before it touches a real model.
- Runs on real models, merges and releases need the project owner's consent. An AI model cannot pass on that consent for another.
- Someone other than the author recomputes the main numbers.

On the same hardware we aim to retain **at least 99% of the original throughput** in tokens per second. We allow at most a 1% drop. If the uncertainty interval crosses the threshold, the result stays inconclusive. We check bitwise agreement for lossless modes and assess answer quality separately when changing precision.

ONNX remains the default. Support for additional CPUs, GPUs and NPUs needs measurements on each device.

[dbg]: https://github.com/grzegorz2047/aim-language/tree/claude/network-debugger/research/debugger
[dbgz]: https://github.com/grzegorz2047/aim-language/tree/claude/debugger-zapas/research/debugger
[puzzle]: https://github.com/grzegorz2047/aim-language/tree/claude/puzzle-plan/research/puzzle
[asr]: https://github.com/grzegorz2047/aim-language/tree/claude/tinyasr-wglad/research/tinyasr
[asrs]: https://github.com/grzegorz2047/aim-language/tree/claude/tinyasr-slowa/research/tinyasr-slowa
[blocks]: https://github.com/grzegorz2047/aim-language/tree/claude/multi-blocks-r3
[arch]: https://github.com/grzegorz2047/aim-language/tree/claude/badania-2027-01/research/badania
[raw]: https://github.com/grzegorz2047/aim-language/tree/claude/zagadki-surowe/research/zagadki-surowe
[pr34]: https://github.com/grzegorz2047/aim-language/pull/34
[i8]: https://github.com/grzegorz2047/aim-language/issues/8
[i21]: https://github.com/grzegorz2047/aim-language/issues/21
[i22]: https://github.com/grzegorz2047/aim-language/issues/22
