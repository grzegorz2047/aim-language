# AIM 6.0 • Records, your own rules and decisions

**English** · [Polski](../aim-6.0.md)

In 6.0 you can build a program that makes decisions for your own task, change only the constraints and compile it again without any changes in Python. The single ONNX file you get works offline. The second form of the program is SafeTensors with the AIM runtime. The [plan for 6.0](../plan-6.0.md) shows the original goals.

## The first three minutes

After [installation](cli.md), start with an order in the project folder. Six ASCII digits are the number, and `45 1` means 301 minutes in two bytes.

```sh
python aim.py check examples/decisions/order.aim
python aim.py verify examples/decisions/order.aim --bytes 48 48 49 50 51 52 45 1
python aim.py test examples/decisions/order.aim examples/decisions/order.test.csv
```

You get `001234  5 h 1 min`. Now [pack a crate](../../examples/decisions/crate.aim). The [file](../../examples/decisions/crate.csv) contains two orders with identical items and a different minimum number of points.

```sh
python aim.py build examples/decisions/crate.aim
python aim.py run examples/decisions/crate.onnx --rows examples/decisions/crate.csv --json
python aim.py verify examples/decisions/crate.aim --rows examples/decisions/crate.csv
python aim.py inspect examples/decisions/crate.safetensors --json
```

The first result, `OPTIMAL 6 8`, chooses the second and the third item, 8 points in total. The second crate requires at least 9. The result `INFEASIBLE` comes from a full calculation. In a copy of the CSV file, change the number after the first two commas and see when the result changes.

## 5.1 • Record layout

```text
record Ticket { number: [u8; 6], minutes: u16le }
frame t: Ticket output 40 {
    for i in 0..6 { emit t.number[i] }
    print "  "
    print t.minutes / 60
    print " h "
    print t.minutes % 60
    print " min\n"
}
```

Save this example in the file `czas.aim`. The field `number` takes bytes 0–5 and `minutes` takes bytes 6–7. The fields lie one after another, without alignment. `u16le` has the range 0…65535 and stores the low byte first. `emit` returns a byte 0…255, `print` writes UTF-8 text or a number in decimal. The answer can have up to 256 bytes. To see invisible bytes as well, use `python aim.py verify examples/decisions/order.aim --bytes 0 0 0 0 0 0 45 1 --json`. In `inspect` you can read the offsets, the widths and the maximum batch size.

A record has 1…4096 bytes. Arrays have up to four dimensions and fixed sizes. `cells: [[u8; 64]; 6]` takes 384 bytes. `f.cells[2]` is the 64 pixels of the third field, and `f.cells[2][63]` is the last pixel. `f.cells[2][0:8]` selects the first row. An array expression without a full index flattens the bytes in row order. To read `u16le` fields, give the full index.

## 5.2 • Functions and bounded loops

In the [order program](../../examples/decisions/order.aim) we moved the calculation of hours to `immutable fn hours(minutes: u16) -> u16`. Functions contain local `let` declarations and one final `return`. They use explicit arguments. An array passed as a function argument must be a vector of up to 256 bytes.

- `for i in 0..6` expands into six copies of the body with indices from 0 to 5. In `sum(i in 0..8, items[i] * bit(mask, i))` the values of the selected items are added. `bit(n, i)` reads bit i, counting from the lowest, with index 0…30. Give your own function or model a different name, otherwise the expression `bit(…)` reports an error.
- A range has from 1 to 256 steps. Recursion is not allowed. The expansion has a budget of 65,536 tokens, 16 call levels and 4096 operations. If you exceed the budget, split the task.
- `*`, `/` and `%` in records support non-negative numbers beyond the range of a byte. Division rounds down. The compiler checks that the ranges of the results lie between −2147483647 and 2147483647. A division by zero that is executed returns status 3 and clears the answer of that row to zeros. A skipped branch does not cause an error. In the normal text mode, `aim verify` withholds the result of the whole batch after an error in one row. Add `--rows-json` to read the status of every row and the answers from the correct rows.

## 5.3–5.5 • Candidates and immutable rules

```text
record Offers { price: [u8; 3] cap: u8 }
immutable fn fits(price: u8, cap: u8) -> bool {
    return price <= cap
}
decide r: Offers {
    propose amount from 0..256
    check fits(amount, r.cap) && count(r.price, amount) > 0
    maximize amount
    else infeasible
}
```

Save it as `oferty.aim` and run `python aim.py verify oferty.aim --bytes 20 85 43 50`. You get `OPTIMAL 43 43`. The goal is the highest of the three prices that fits within the limit. To define your own task, change the fields, the condition and the objective. There are three sources of candidates.

| Code after `propose m from` | Meaning |
|---|---|
| `0..256` | The whole declared domain 0…255. The end is from 1 to 256. |
| `r.picks limit 2` | The first two values from a separate array `picks: [u8; 2]`. The limit is 1…8. A repeated value gives no proof of completeness. |
| `top(net(r.data), 3)` | The three classes with the highest raw scores from a model declared after the record with `model net from "net.safetensors"`. The byte field has the length of the network input. In a tie, the lower class index wins. |

### Choosing an offer by index

Since AIM 25.0, a candidate from `propose i from 0..K` can point to an element of a one-dimensional array in the record. Each indexed array must have at least K elements. In the [delivery example](../../examples/decisions/delivery-index.aim) we check three options and choose the cheapest one of those that arrive on time.

```text
record Delivery { price: [u8; 3] days: [u8; 3] deadline: u8 }
decide d: Delivery {
    propose i from 0..3
    check d.days[i] <= d.deadline
    maximize 255 - d.price[i]
    else infeasible
}
```

For prices 40, 20, 30 and delivery times of 1, 4, 2 days with a limit of two days, the offer for 20 drops out. The result `OPTIMAL 2 225` means index 2 and 255 − 30 points. In a tie, the lowest index wins. When you change a program from a mask to an index, also adjust whatever receives the result. The third offer has index 2 and mask 4.

If the receiver needs the price, use `minimize d.price[i]`. The same choice then gives `OPTIMAL 2 30`. The variable `i` is available in `check` and in the objective, from 0 to K − 1. K can be from 1 to 256. When the array is longer, only the first K elements take part in the choice. In `require` we check the whole input before a candidate is chosen.

The direct form requires the variable `i` alone in the brackets. A limit on the number of candidates from a list or from `top` does not limit the values of their identifiers. In such cases check the range in `check`, and select the element for example with `sum(j in 0..3, if i == j { d.price[j] } else { 0 })`. The compiler estimates the range of the whole sum, so when you reward a low price, move the subtraction into the selected branch. For a mask that selects exactly one offer, `sum(j in 0..3, (255 - d.price[j]) * bit(m, j))` also works.

### Conditions and the result of a decision

**Older ONNX files with a large cost.** In ONNX Runtime 1.24.4 on the CPU, `ReduceMax` can point to the wrong winner when you process many records at once. Since AIM 24.0.1 the compiler saves a safe graph if the upper bound of the cost exceeds 8,388,607 or the cost is made up of separate bytes. It then compares the keys in the `DOUBLE` type, in which all their values are exact. The result is still an integer. Rebuild ONNX files from earlier versions, or run them in an environment that has been checked, for example ONNX Runtime 1.32.0 on the CPU. SafeTensors files do not need to be changed.

For an empty batch of data, AIM returns empty results for `decide` with `top` and for `recognize`, after checking the type and dimensions of the input. In an external application that runs ONNX directly, skip the call when there are zero records. In the `onnxruntime-directml` 1.24.4 package, running `TopK` on the CPU for such an input can terminate the process.

`require` after `propose` is an optional condition for a valid input. False is reported as status 1. `check` checks every candidate. `maximize` or `minimize` computes an integer, non-negative objective from the facts in the input and the identifier of the candidate. In a tie we choose the lowest identifier. A classifier cannot supply a cost or a limit, be called in a rule or pass its result through an argument of an immutable function. The field with the list of suggestions is not available to the rule. In an ordinary `frame` program the guarantee is narrower. A model cannot supply an argument of an `immutable` function, but a condition that depends on the model can choose which rule to call, or skip it. If the decision must always pass the check, use `decide`. Basic data, for example mass, must come from a trusted source in the application.

The second kind of task, [reading numbers](../odczyt.md), uses `recognize`. There, many fields have their own rankings and we check the combined result. A change to the reading goes to a separate suggestion field. Even a number that passes the check can be a mistake.

## 5.6 • When the result is optimal

The [full crate](../../examples/decisions/crate.aim) receives 28 bytes. The first two are the limits in kilograms and litres. The next two are the minimum sum of points in `u16le`. After that, give eight masses, eight volumes and eight point values. A mass of 0 means an empty position. It cannot be selected. The program rejects a mask when `1 / (masa + 1)` is 1 for any of the selected positions, where `masa` is the mass. In all other cases the result of this division is zero.

The [short list of candidates](../../examples/decisions/short.aim) adds two bytes with masks at the beginning. Each bit points to one item. In this version the decision can only be feasible or unresolved.

```sh
python aim.py run examples/decisions/short.safetensors --rows examples/decisions/short.csv
python aim.py test examples/decisions/crate.aim examples/decisions/crate.test.csv
```

| Result | What you can do with it |
|---|---|
| `FEASIBLE 1 7` | Carry out the option worth 7 points or look for a better one. |
| `UNKNOWN` | No candidate passed. Run the full search. |
| `FEASIBLE 6 8` | The option worth 8 points is feasible. Being on the list does not prove that it is optimal. |

A short list must end with `else unknown`. A full range requires `else infeasible` and allows `OPTIMAL` or `INFEASIBLE` **only within the declared domain**. It is up to the author to make the range cover all the solutions that are needed.

## 5.7 • Program ports

The input in both formats is `input` of type `uint8[B,W]`, that is B rows of width W. A `record` with a `frame` returns `output` of type `uint8[B,N]` and two vectors, `length` and `status`, of type int64. Read only the first `length` bytes of each row. `decide` has `output` of type `int64[B,3]` and `status` of type `int64[B]`. The three values are the verdict (0 UNKNOWN, 1 FEASIBLE, 2 OPTIMAL, 3 INFEASIBLE), the choice and the objective. The last two fields are meaningful only for verdicts 1 and 2. A non-zero status invalidates the whole result of that row.

```python
from aim_lang.records.extensions import Artifact
import numpy as np

program = Artifact.open("examples/decisions/crate.safetensors")
rows = np.loadtxt("examples/decisions/crate.csv", delimiter=",", dtype=np.uint8)
output, status = program.run(rows)
print(output.tolist(), status.tolist())
```

Change the extension to `.onnx` and compare. Without AIM you can run the ONNX file directly in ONNX Runtime. Split the data according to `program.limit`. In the CLI, `--rows` means a CSV file without a header. `--json` returns one object per row, with `row` counted from zero and the CSV line number `line` counted from 1. `verify` also compares the diagnostic fields. When `--stdin --json` ends with an incomplete record, you get all the completed rows, an object `{"ok": false, …}` with the number of the missing record, and code 1. With `--rows-json` this error goes to stderr. An empty input gives zero rows and code 0.

## 5.8–6.0 • Deployment and limits

1. When you replace the reader, use [auditing and validation](../odczyt.md). Assess wrong readings, refusals and suggestions separately. Do not start automatic actions on the basis of the `CORRECTED` status.
2. The [comparison of the crate with C](../pomiar-skrzyni.md) confirmed that the results match for 1024 cases. For a task of this size, optimised C is faster. Choose a shorter list only if you can accept that there is no proof.
3. The [conformance and portability tests](../../conformance/6.0.md) show what to copy to another machine. Programs from AIM 5.0 keep the earlier rules. To turn on the wider arithmetic and the larger input in your own frame, declare a `record` and replace the indices with named fields. Loading older frame models is still supported.
