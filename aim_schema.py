"""Jeden układ bajtów dla formularza, JSON, gramatyki i CSV."""
import html
import json
from functools import lru_cache
from pathlib import Path
import re

from aim_lang.tools import csv_lookup
from aim_measures import parse_decimal, validate_measure
from aim_records import FIELD_BYTES, Record
from aim_resolve import ResolveRecord, has_unknowns


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Powtórzony klucz {key!r}.")
        result[key] = value
    return result


def _integer(token):
    if len(token) > 128:
        raise ValueError("Liczba całkowita w JSON ma za wiele cyfr.")
    return int(token)


def _invalid_constant(token):
    raise ValueError(f"Niedozwolona stała JSON {token!r}.")


class _Decoder(json.JSONDecoder):
    def raw_decode(self, text, idx=0):
        try:
            value, end = super().raw_decode(text, idx)
        except RecursionError as exc:
            raise ValueError("Zbyt głęboko zagnieżdżony JSON.") from exc

        def check_depth(item, depth):
            if isinstance(item, (list, dict)):
                if depth >= 64:
                    raise ValueError("Przekroczono 64 poziomy zagnieżdżenia JSON.")
                for child in item.values() if isinstance(item, dict) else item:
                    check_depth(child, depth + 1)

        check_depth(value, 0)
        return value, end


def decoder():
    return _Decoder(object_pairs_hook=_unique, parse_int=_integer, parse_constant=_invalid_constant)


def decode(text):
    return json.loads(text, cls=_Decoder, object_pairs_hook=_unique, parse_int=_integer,
                      parse_constant=_invalid_constant)


class Question(ValueError):
    """Niedookreślone pole wymaga decyzji użytkownika, nie podstawienia zera."""
    def __init__(self, field, message):
        super().__init__(message)
        self.field = field


def _object(props):
    return dict(type="object", properties=props, required=list(props), additionalProperties=False)


def _literal(token):
    return json.dumps(token, ensure_ascii=False)


def _blocks(low, high):
    """Split an unsigned interval into fixed decimal prefixes and free suffixes."""
    while low <= high:
        width = 1
        while low and low % (width*10) == 0 and low + width*10 - 1 <= high:
            width *= 10
        yield str(low//width), len(str(width))-1
        low += width


def _integer_rule(low, high):
    """Rozkład przedziału na prefiksy dziesiętne, bez zer wiodących."""
    if low < 0:
        minus = '"-" (' + _integer_rule(max(1, -high), -low) + ')'
        return minus if high < 0 else minus + " | " + _integer_rule(0, high)
    return " | ".join(_literal(prefix) + " [0-9]" * free for prefix, free in _blocks(low, high))


def _decimal_blocks(low, high, places, digits, *, canonical=False):
    """Raw bounds -> exact spellings with 'digits' decimal places. # denotes one digit."""
    quantum = 10 ** (places - digits)
    for sign, start, end in (("", max(0, low), high), ("-", max(int(canonical), -high), -low)):
        for prefix, free in _blocks((start + quantum - 1) // quantum, end // quantum):
            token = (prefix + "#" * free).zfill(digits + 1)
            if digits:
                token = token[:-digits] + "." + token[-digits:]
            yield sign + token


@lru_cache(maxsize=128)
def _decimal_pattern(low, high, scale):
    """Match all lossless strings accepted by parse_decimal, including trailing zeros."""
    places = len(str(scale)) - 1
    alternatives = []
    for digits in range(places + 1):
        branches = [token.replace(".", r"\.").replace("#", "[0-9]")
                    for token in _decimal_blocks(low, high, places, digits)]
        if branches:
            branch = "(?:" + "|".join(branches) + ")"
            if digits == places:
                branch += "0*" if digits else r"(?:\.0+)?"
            alternatives.append(branch)
    # Unlike $, this also excludes a final newline in different regexp engines.
    return "^(?:" + "|".join(alternatives) + r")(?![\s\S])"


def _decimal_rule(low, high, scale):
    """GBNF generates canonical JSON strings with exactly the unit's precision."""
    places = len(str(scale)) - 1
    choices = []
    for token in _decimal_blocks(low, high, places, places, canonical=True):
        choices.append(" ".join("[0-9]" if part == "#" else _literal(part)
                                for part in re.findall(r"#|[^#]+", token)))
    quote = _literal('"')
    return quote + " (" + " | ".join(choices) + ") " + quote


def _unit_map(name, spec, minimum, maximum):
    if (not isinstance(spec, dict) or set(spec) - {"base", "conversions"}
            or not isinstance(spec.get("conversions", {}), dict)):
        raise ValueError(f"Niepoprawny opis jednostki pola {name}.")
    base = spec.get("base")
    aliases = spec.get("conversions", {})
    if not isinstance(base, str) or base in aliases or len(aliases) > 31:
        raise ValueError(f"Jednostka bazowa pola {name} musi być jednoznaczna.")
    units = {base: 1, **aliases}
    for unit, k in units.items():
        if (not isinstance(unit, str) or not re.fullmatch(r"[\w%°./-]{1,32}", unit)
                or type(k) is not int or not 1 <= k <= max(1,maximum)):
            raise ValueError(f"Niepoprawna jednostka lub mnożnik pola {name}.")
        if (minimum+k-1)//k > maximum//k:
            raise ValueError(f"Żadna całkowita liczba {unit} nie mieści się w zakresie pola {name}.")
    return units


class RecordLayout:
    """Wspólne kodowanie pól odczytanych z programu lub pliku wag."""

    def __init__(self, fields, width, domains, *, units=None, measures=None):
        self.fields, self.width, self.domains = fields, width, domains
        self.measures = {} if measures is None else measures
        if not isinstance(self.measures, dict) or self.measures.keys() - fields.keys():
            raise ValueError("Opis aim.measures musi odnosić się do znanych pól rekordu.")
        if self.measures and units is not None:
            raise ValueError("Format 18 zawiera własne zakresy i jednostki. Pomiń --units.")
        units = {} if units is None else units
        if not isinstance(units, dict):
            raise ValueError("Opis jednostek musi być obiektem JSON.")
        for name in units:
            if name not in self.fields:
                raise ValueError(f"Opis jednostek odnosi się do nieznanego pola {name!r}.")
        self.units, self.layout = {}, []
        for name, f in self.fields.items():
            size = FIELD_BYTES[f.element]
            bounds = (-32768, 32768) if f.element == "i16le" else (0, 1 << (size*8))
            low, stop = self.domains.get(name, bounds)
            if name in self.measures:
                m = self.measures[name]
                validate_measure(name, m, low, stop-1)
                if f.shape and "scale" in m:
                    raise ValueError(f"Skalę można podać tylko dla pola skalarnego ({name}).")
                low, stop = m["low"], m["high"] + 1
            if name in units:
                if f.shape:
                    raise ValueError("Jednostki dotyczą wyłącznie pól skalarnych.")
                self.units[name] = _unit_map(name, units[name], low, stop-1)
            self.layout.append(dict(name=name, shape=list(f.shape), size=size, low=low,
                                    high=stop-1, units=self.units.get(name, {})))

    def _scaled_value(self, name, value):
        spec = self.measures[name]
        if not isinstance(value, dict) or value.keys() - {"unit", "value"}:
            raise ValueError(f"Pole {name} wymaga obiektu z polami value i unit.")
        unit = value.get("unit")
        if not isinstance(unit, str) or unit not in spec["units"]:
            choices = ", ".join(spec["units"])
            raise Question(name, f"W jakiej jednostce podano pole {name}? Wybierz spośród {choices}.")
        if value.get("value") is None:
            raise Question(name, f"Jaką wartość ma pole {name} w {unit}?")
        try:
            raw = parse_decimal(value["value"], spec["units"][unit])
        except ValueError as exc:
            raise ValueError(f"Pole {name}. {exc}") from exc
        if not spec["low"] <= raw <= spec["high"]:
            scale = spec["scale"]
            places = len(str(scale)) - 1
            def show(n):
                sign = "-" if n < 0 else ""
                whole, fraction = divmod(abs(n), scale)
                return f"{sign}{whole}" + (f".{fraction:0{places}d}" if places else "")

            low, high = show(spec["low"]), show(spec["high"])
            raise ValueError(f"Pole {name} wymaga wartości w zakresie {low}…{high} {spec['unit']}.")
        return raw

    def encode(self, values):
        if not isinstance(values, dict):
            raise ValueError("Oczekiwano obiektu JSON z polami rekordu.")
        for name in values:
            if name not in self.fields:
                raise ValueError(f"Nieznane pole rekordu {name!r}.")
        raw = bytearray()

        def append(f, value, shape):
            if value is None:
                raise Question(f["name"], f"Jaką wartość ma pole {f['name']}?")
            if shape:
                if not isinstance(value, list) or len(value) != shape[0]:
                    raise ValueError(f"Pole {f['name']} wymaga tablicy o wymiarach {f['shape']}.")
                for part in value:
                    append(f, part, shape[1:])
                return
            k = 1
            if "scale" in self.measures.get(f["name"], {}):
                value = self._scaled_value(f["name"], value)
            elif f["units"]:
                if isinstance(value, dict) and value.keys() - {"value", "unit"}:
                    raise ValueError(f"Pole {f['name']} przyjmuje wyłącznie value i unit.")
                if not isinstance(value, dict):
                    raise Question(f["name"], f"Podaj wartość i jednostkę pola {f['name']}.")
                unit = value.get("unit")
                if not isinstance(unit, str) or unit not in f["units"]:
                    base = next(iter(f["units"]))
                    raise Question(f["name"], f"Ile {base} oznacza jednostka pola {f['name']}? "
                                   "Wskaż znaną jednostkę lub uzupełnij przelicznik.")
                k, value = f["units"][unit], value.get("value")
                if value is None:
                    raise Question(f["name"], f"Jaką wartość ma pole {f['name']}?")
            if type(value) is not int or not f["low"] <= value*k <= f["high"]:
                suffix = " po przeliczeniu" if f["units"] else ""
                raise ValueError(f"Pole {f['name']} wymaga liczby całkowitej w zakresie "
                                 f"{f['low']}…{f['high']}{suffix}.")
            raw.extend((value*k).to_bytes(f["size"], "little", signed=f["low"] < 0))

        for f in self.layout:
            append(f, values.get(f["name"]), f["shape"])
        return bytes(raw)


class Schema(RecordLayout):
    """Kontrolowany zapis liczbowy. Jednostki dotyczą pojedynczych skalarów."""
    def __init__(self, source, base_dir=".", *, units=None):
        self.source, self.base_dir = source, Path(base_dir)
        parser = (ResolveRecord if has_unknowns(source) else Record)(source, base_dir)
        self.action = parser.action
        domains = getattr(parser, "domains", {})
        if parser.decision:
            from decisions import compile_decision
            compile_decision(parser, domains=domains or None, safe_only=True)
        else:
            parser.parse()
        super().__init__(parser.fields, parser.width, domains, units=units,
                         measures=getattr(parser, "measures", None))

    def json_schema(self):
        return self._schema({})

    def _schema(self, decimals):
        props = {}
        remaining = 4 << 20
        for f in self.layout:
            low, high = f["low"], f["high"]
            desc = dict(type="integer", minimum=low, maximum=high)
            for n in reversed(f["shape"]):
                desc = dict(type="array", minItems=n, maxItems=n, items=desc)
            measure = self.measures.get(f["name"], {})
            if "scale" in measure:
                choices = []
                for unit, factor in measure["units"].items():
                    pattern = _decimal_pattern(low, high, factor)
                    remaining -= len(pattern)
                    if remaining < 0:
                        raise ValueError("Wzorce wartości przekraczają 4 MiB. Użyj --values.")
                    decimals[pattern] = low, high, factor
                    value = dict(type="string", maxLength=64, pattern=pattern)
                    choices.append(_object(dict(value=value, unit=dict(const=unit))))
                desc = dict(oneOf=choices)
            elif f["units"]:
                choices = []
                for unit, factor in f["units"].items():
                    lo, hi = (low+factor-1)//factor, high//factor
                    choices.append(_object(dict(value=dict(type="integer", minimum=lo, maximum=hi),
                                                unit=dict(const=unit))))
                desc = dict(oneOf=choices)
            props[f["name"]] = desc
        return {"$schema": "https://json-schema.org/draft/2020-12/schema", **_object(props)}

    def grammar(self):
        """GBNF dla kanonicznej kolejności kluczy w kompletnej postaci JSON."""
        numeric = {}
        decimals, decimal_rules = {}, {}

        def emit(s):
            if "const" in s:
                return _literal(_literal(s["const"]))
            if "oneOf" in s:
                return "(" + " | ".join(emit(option) for option in s["oneOf"]) + ")"
            if s["type"] == "integer":
                bounds = s["minimum"], s["maximum"]
                return numeric.setdefault(bounds, "n"+str(len(numeric)))
            if s["type"] == "string":
                bounds = decimals[s["pattern"]]
                return decimal_rules.setdefault(bounds, "d"+str(len(decimal_rules)))
            if s["type"] == "array":
                child = emit(s["items"])
                return '"[" ws ' + ' ws "," ws '.join([child]*s["minItems"]) + ' ws "]"'
            parts = [_literal(_literal(name))+' ws ":" ws '+emit(spec)
                     for name, spec in s["properties"].items()]
            return '"{" ws ' + ' ws "," ws '.join(parts) + ' ws "}"'

        root = emit(self._schema(decimals))
        lines = ["root ::= ws " + root + " ws", r"ws ::= [ \t\n\r]*"]
        lines.extend(f"{name} ::= {_integer_rule(*bounds)}" for bounds, name in numeric.items())
        lines.extend(f"{name} ::= {_decimal_rule(*bounds)}" for bounds, name in decimal_rules.items())
        return "\n".join(lines)+"\n"

    def read_csv(self, text, *, delimiter=","):
        names, records = csv_lookup.table(text, delimiter)
        unit_columns = {name+"_unit" for name in self.units}
        unit_columns.update(name+"_unit" for name, spec in self.measures.items() if "scale" in spec)
        if unit_columns.intersection(self.fields):
            raise ValueError("Nazwa kolumny jednostki koliduje z polem rekordu.")
        expected = set(self.fields) | unit_columns
        if set(names) - expected:
            raise ValueError("Obca kolumna w CSV. Wymagane pola: " + ", ".join(sorted(expected)))
        for key in sorted(expected-set(names)):
            raise Question(key, f"Brakuje kolumny {key}. Uzupełnisz ją?")
        output = []
        for i, record in enumerate(records, 1):
            values = {}
            try:
                for name, field in self.fields.items():
                    cell = record[name]
                    if not cell:
                        raise Question(name, f"Jaką wartość ma pole {name}?")
                    if field.shape:
                        values[name] = decode(cell)
                    elif "scale" in self.measures.get(name, {}):
                        values[name] = dict(value=cell, unit=record[name+"_unit"])
                    elif re.fullmatch("-?[0-9]{1,8}" if field.element == "i16le" else "[0-9]{1,8}", cell):
                        amount = int(cell)
                        values[name] = dict(value=amount, unit=record[name+"_unit"]) if name in self.units else amount
                    else:
                        raise ValueError(f"Pole {name} wymaga cyfr ASCII.")
                output.append(self.encode(values))
            except Question as exc:
                raise Question(exc.field, f"Rekord {i}. {exc}") from exc
            except ValueError as exc:
                raise ValueError(f"Rekord {i}. {exc}") from exc
        return output

    def form(self):
        fields = []
        layout = []
        for index, original in enumerate(self.layout):
            f = original.copy()
            if "scale" in self.measures.get(f["name"], {}):
                f.update(scaled=True, units=self.measures[f["name"]]["units"])
            layout.append(f)
            suffix = " (tablica JSON)" if f["shape"] else ""
            if f.get("scaled"):
                suffix = " (liczba z kropką)"
            fields.append(f'<label for="q{index}">{html.escape(f["name"])}{suffix}</label>'
                          f'<input id="q{index}" required autocomplete="off"'
                          + (' inputmode="numeric"' if not f["shape"] and f['low'] >= 0
                             and not f.get("scaled") else '') + '>')
            if f["units"]:
                options = "".join(f'<option>{html.escape(name)}</option>' for name in f["units"])
                fields.append(f'<label for="u{index}">Jednostka {html.escape(f["name"])}</label>'
                              f'<select id="u{index}" required><option value="">Wybierz…</option>{options}</select>')
        data = json.dumps(layout, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        return FORM.replace("@FIELDS@", "".join(fields)).replace("@DATA@", _literal(data))


FORM = r"""<!doctype html><html lang="pl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AIM · Przygotuj rekord</title>
<style>
*{box-sizing:border-box}body{font:1.04rem/1.5 system-ui;color:#172e35;background:#edf3f0;margin:0}
main{width:min(38rem,100%);margin:4vh auto;padding:clamp(1rem,5vw,2.4rem);background:white;border-radius:20px}
h1{font-size:1.8rem;line-height:1.2}label{display:block;font-weight:600;margin-top:1rem}
input,select,button{padding:.75rem;font:inherit;width:100%;border:1px solid #6c887f;border-radius:.5rem}
button{color:white;background:#076355;margin:1.5rem 0 .8rem;font-weight:bold}
pre,output{white-space:pre-wrap;overflow-wrap:anywhere;display:block;margin:0 0 .8rem}
:focus-visible{outline:3px solid #b46504;outline-offset:3px}
</style><main><b>AIM / REKORD</b><h1>Przygotuj dane</h1>
<p>Formularz działa lokalnie. Podaj liczby całkowite, a dla pól ze skalą możesz użyć kropki dziesiętnej.</p>
<form id="record" novalidate>@FIELDS@<button>Przelicz na bajty</button></form>
<output id="result" aria-live="polite"></output><pre id="payload"></pre></main>
<script>
const fields=JSON.parse(@DATA@), find=id=>document.getElementById(id);
function encodeRecord(values){
  const bytes=[];
  function append(f,x,dim){
    if(dim<f.shape.length){
      if(!Array.isArray(x)||x.length!==f.shape[dim])throw Error("Sprawdź wymiary pola "+f.name);
      for(const value of x)append(f,value,dim+1);
      return;
    }
    let factor=1;
    if(Object.keys(f.units).length){
      if(!x||!Object.hasOwn(f.units,x.unit))throw Error("Wybierz jednostkę pola "+f.name+".");
      factor=f.units[x.unit]; x=x.value;
    }
    if(f.scaled){
      if(typeof x!=="string"||x.length>64||!/^(-?)(0|[1-9][0-9]*)(\.[0-9]+)?$/.test(x))
        throw Error("Podaj liczbę z kropką dla pola "+f.name+".");
      const [whole,fraction=""]=x.replace(/^-/,"").split(".");
      const places=String(factor).length-1;
      if(/[1-9]/.test(fraction.slice(places)))throw Error("Zbyt dokładna wartość pola "+f.name+".");
      x=Number(whole+fraction.slice(0,places).padEnd(places,"0"))*(x.startsWith("-")?-1:1);
      factor=1;
    }
    if(!Number.isSafeInteger(x)||x<Math.ceil(f.low/factor)||x>Math.floor(f.high/factor))
      throw Error("Sprawdź zakres pola "+f.name+" po przeliczeniu ("+f.low+"–"+f.high+").");
    let n=x*factor;
    if(n<0)n+=256**f.size;
    for(let i=0;i<f.size;i++){bytes.push(n%256);n=Math.floor(n/256)}
  }
  for(const f of fields)append(f,values[f.name],0);
  return bytes;
}
const form=find("record"),result=find("result"),payload=find("payload");
form.oninput=()=>{result.textContent=payload.textContent=""};
form.onsubmit=event=>{
  event.preventDefault(); form.oninput();
  try{
    const values=Object.create(null);
    fields.forEach((f,i)=>{
      const s=find("q"+i).value;
      if(!f.scaled&&!f.shape.length&&!(f.low<0?/^-?[0-9]{1,8}$/:/^[0-9]{1,8}$/).test(s))throw Error("Podaj liczbę dla pola "+f.name+".");
      const x=f.shape.length?JSON.parse(s):f.scaled?s:Number(s);
      values[f.name]=Object.keys(f.units).length?{value:x,unit:find("u"+i).value}:x;
    });
    result.textContent=encodeRecord(values).join(" ");
    payload.textContent=JSON.stringify(values,null,2);
  }catch(e){result.textContent=e instanceof SyntaxError?"Sprawdź zapis tablicy JSON.":e.message}
};
</script></html>
"""


def register(subparsers):
    from aim_lang.tools import actions
    csv_lookup.register(subparsers)
    actions.register(subparsers)
    p = subparsers.add_parser("schema", help="Schemat, gramatyka, formularz lub bajty rekordu")
    p.add_argument("source", type=Path)
    p.add_argument("--units", type=Path)
    p.add_argument("--format", choices=("json", "gbnf", "form"), default="json")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--values", help="JSON lub @plik.json")
    group.add_argument("--csv", type=Path)
    p.add_argument("--delimiter", choices=(",", ";", "tab"), default=",")
    p.add_argument("-o", "--output", type=Path)


def _json(text):
    if text.startswith("@"):
        text = csv_lookup.load(text[1:]).removeprefix("\ufeff")
    return decode(text)


def run(args):
    if args.command == "csv-check":
        return csv_lookup.run(args)
    source = args.source.read_text("utf-8-sig")
    units = decode(args.units.read_text("utf-8-sig")) if args.units else None
    if args.units and not isinstance(units, dict):
        raise ValueError("Opis jednostek musi być obiektem JSON.")
    schema = Schema(source, args.source.parent, units=units)
    if args.command == "action":
        from aim_lang.tools.actions import run_action
        return run_action(schema, args, _json(args.values))
    if (args.values is not None or args.csv) and args.format != "json":
        raise ValueError("Do kodowania danych użyj --values albo --csv bez formatowania.")
    try:
        if args.values is not None:
            result = dict(status="OK", bytes=list(schema.encode(_json(args.values))))
        elif args.csv:
            rows = schema.read_csv(csv_lookup.load(args.csv), delimiter="\t" if args.delimiter == "tab" else args.delimiter)
            result = dict(status="OK", rows=[list(r) for r in rows])
        else:
            result = {"json": schema.json_schema, "gbnf": schema.grammar, "form": schema.form}[args.format]()
    except Question as exc:
        result = dict(status="ASK", field=exc.field, question=str(exc))
    text = result if isinstance(result, str) else json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text)
    else:
        print(text)
    return 0
