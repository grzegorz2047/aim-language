# Field ranges, scales and units in AIM 18.0

**English** · [Polski](../miary-18.md)

A temperature of 1.5 °C is lower than 2 °C. With a precision of one tenth of a degree, the model stores these numbers as 15 and 20. When you declare a scale, you can write the threshold in degrees and the compiler takes care of the conversion.

The examples below are four independent programs. Run them in a separate folder after [installing the CLI](cli.md). Save the source and JSON files in UTF-8. The `build` command saves the ONNX and SafeTensors models next to the source. The next call replaces both files.

## 17.5 · Limit the number of items

In `sztuki.aim`, save a program that accepts at most 500 items. The field `sztuki` is the number of items.

```text
record Zamowienie {
    sztuki: u16le in 0..=500
}
frame z: Zamowienie output 3 {
    print z.sztuki
}
```

In the file `sztuki.json`, give a whole number.

```json
{"sztuki":500}
```

```sh
aim build sztuki.aim
aim run sztuki.onnx --values "@sztuki.json"
aim run sztuki.safetensors --values "@sztuki.json"
```

The expected result is `500`. The operator `..=` includes both ends of the range. The value 501 fits in `u16le`, but it is outside the declared range. The compiler uses this range to work out the bounds of the calculations and the width of the printed output. This is why three places are enough even for the largest allowed value.

The range check also works inside the model, even for a field that is not used in the calculation. If you pass a raw frame with an invalid field, the model gives the row status 1 and returns an answer of length zero. The row status is separate from the exit code of the CLI process.

## 18.0 · Compare a temperature with a threshold

Save the following program in `prog.aim`. It prints `do 2 °C` (up to 2 °C) or `ponad 2 °C` (above 2 °C).

```text
record Pogoda {
    temperatura: i16le scale 10 unit "°C" in -60.0..=60.0
}
frame p: Pogoda output 11 {
    if p.temperatura <= 2.0 {
        print "do 2 °C"
    } else {
        print "ponad 2 °C"
    }
}
```

In `pogoda.json`, use text with a decimal point and give the unit.

```json
{"temperatura":{"value":"1.5","unit":"°C"}}
```

```sh
aim build prog.aim
aim run prog.onnx --values "@pogoda.json"
aim run prog.safetensors --values "@pogoda.json"
```

You get `do 2 °C`. Change the value to `"2.0"` and check what happens at the boundary. Only at `"2.1"` do you get `ponad 2 °C`. Then change `scale 10` to `scale 100`, rebuild the program and repeat the test. The results stay the same. For 1.5 °C the new model expects the number 150 in the frame. The previous one expected 15.

In AIM code, write the decimal part in both bounds of a field with a scale and in comparisons. The form `p.temperatura <= 2` is ambiguous and the compiler rejects it. The form `p.temperatura <= 2.05` needs a scale of at least 100. To compare two fields with a scale, they must have identical main units and the same scale.

## Accept grams or kilograms

In `masa.aim`, save a program for packages from one gram to ten kilograms. The field `masa` is the mass.

```text
record Paczka {
    masa: u16le scale 1000 unit "kg" also "g" 1 in 0.001..=10.000
}
frame p: Paczka output 7 {
    print raw(p.masa)
    print " g"
}
```

A scale of 1000 means that one kilogram is 1000 raw units. The form `also "g" 1` means that one gram equals one raw unit. Both factors refer to the same number in the model. AIM applies only the factor that belongs to the unit you gave. You always write the range after `in` in the main unit.

Create two files. In `kg.json`, give the mass in kilograms.

```json
{"masa":{"value":"0.520","unit":"kg"}}
```

In `g.json`, give the same mass in grams.

```json
{"masa":{"value":"520","unit":"g"}}
```

```sh
aim build masa.aim
aim run masa.onnx --values "@kg.json"
aim run masa.safetensors --values "@g.json"
```

Both commands that run the program return `520 g`. An attempt to give `"0.5201"` kg would need a fraction of a gram. AIM reports a precision error. Extra zeros at the end of the fractional part are allowed.

Do you want to share this program with someone who has not installed the CLI? [Build an HTML form](pakowanie-html.md#a-form-with-units-and-a-range) with the command `aim pack masa.aim`. In the browser you can use a comma or a point and choose the unit from a list.

### When to use raw

`raw(p.masa)` returns a whole number **without the unit and without information about the scale**. In the example above it keeps the range from 1 to 10000. With `scale 1000 unit "kg"` one raw unit equals one gram, so the program adds `" g"`. When you change the scale, also check the description of the result in the [tests of the whole program](test-programu.md).

**Before you add or subtract, check the scale and the main unit of both fields.** Two packages of one kilogram each can have different raw values.

| Field | Declaration | Value | Result of `raw` |
|---|---|---|---|
| `p.a` | `scale 1000 unit "kg"` | 1.000 kg | `1000` |
| `p.b` | `scale 100 unit "kg"` | 1.00 kg | `100` |

The expression `raw(p.a) + raw(p.b)` gives `1100`. You cannot read this result as the mass of both packages in grams. If both fields should hold grams, declare `scale 1000 unit "kg"` for both, check the ranges and rebuild the model. For the same two packages the sum is then `2000`, which is 2 kg.

To check a threshold, `p.masa <= 2.0` is enough. In such a comparison AIM takes the scale of the field into account.

## Subtract two meter readings

An energy meter shows 1234.500 kWh in the morning and 1234.567 kWh in the evening. In `licznik.aim`, save a program that checks the order of the readings and prints the difference in watt-hours. In this example we assume a single meter that is not reset. The field `rano` is the morning reading and `wieczorem` is the evening one.

```text
record Odczyty {
    rano: u24le scale 1000 unit "kWh" also "Wh" 1 in 0.000..=16777.215
    wieczorem: u24le scale 1000 unit "kWh" also "Wh" 1 in 0.000..=16777.215
}
frame p: Odczyty output 24 {
    if p.wieczorem < p.rano {
        print "Sprawdź odczyty"
    } else {
        print raw(p.wieczorem) - raw(p.rano)
        print " Wh"
    }
}
```

In `odczyty.json`, write both readings.

```json
{
    "rano":{"value":"1234.500","unit":"kWh"},
    "wieczorem":{"value":"1234.567","unit":"kWh"}
}
```

```sh
aim build licznik.aim
aim run licznik.onnx --values "@odczyty.json"
aim run licznik.safetensors --values "@odczyty.json"
```

The result is `67 Wh`. In the second field you can also give the equivalent `{"value":"1234567","unit":"Wh"}`. Swap the readings and check that you see `Sprawdź odczyty` (Check the readings) instead of a negative value.

When you integrate the program with a device, you can also check its raw frame. For the original example the first three bytes are `68 214 18`, and the next three are `135 214 18`. Each field has the type `u24le`. The least significant byte goes at the beginning of the field.

## Rules and common mistakes

| Situation | What to do |
|---|---|
| A whole number without a unit | Give only the range, for example `sztuki: u16le in 1..=500`. You can still use the field without `raw`. |
| A field with a scale | Give the scale, the main unit and both bounds, for example `scale 1 unit "g" in 1.0..=500.0`. |
| A value with a decimal comma in JSON | Write `"2.50"`. The field `value` is text of up to 64 characters with ASCII digits, an optional minus sign and an optional part after the point. Leave out exponents and unnecessary leading zeros. |
| An additional unit | Use another `also`, for example `also "g" 1`. The limit is 31 different additional units. Upper and lower case matter. A symbol can have up to 32 characters, including letters, digits, `_`, `%`, `°`, `.`, `/` and `-`. |
| Conversion factor and range | Each factor is a power of 10 from 1 to 1000000. After conversion, both bounds must fit in the type of the field. |
| `let x=p.masa`, a call to a numeric function, or arithmetic | Compare the field directly. If you need a whole number, [check the unit and the scale](#when-to-use-raw) before you use `raw(p.masa)`. This also applies to `print` and `emit`. |
| Two fields with a scale have different main units | Write both fields in the same unit and scale. Convert the bounds to match. AIM does not work out relationships between symbols on its own. |
| An array | Since stage 18.1 a [range for each element](../jezyk-18-1.md) is allowed, for example `[u8 in 1..=5; 2]`. A scale is still available only for a scalar field. |
| `action`, `decide` or fields with `?` | The ranges and scales from this chapter require an ordinary `record` with a `frame`. |

### Older models

Older weights keep their own way of storing numbers. For example, in a model without a declared scale the value `15` can mean 15 items or 1.5 °C. Read the description of the program before you prepare the data. Changing only the source file does not change the weights. After you add a range or a unit, rebuild the model, change the input data and repeat the tests in both formats.

When you use `--values` with a new model, AIM reads the declarations from the weights. If another application passes bytes directly, it is responsible for converting them. A wrong scale can give a number that lies within the correct range. This mistake cannot be detected from the bytes alone.
