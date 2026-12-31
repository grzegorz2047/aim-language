"""aim pack: jeden plik HTML z programem ramkowym, formularzem i kontrolą wyników przy starcie."""
import base64
import html
import json
import math
from pathlib import Path

import numpy as np

from .wasm import compile_plan
from aim_lang.frames.program import FrameProgram, metadata
from aim_lang.core.program_tests import _describe, _frame_runner, _parse_case, _text_difference

CHECKS = 256
MAX_EXAMPLES = 100
SIZES = {"u8": 1, "u16le": 2, "i16le": 2, "u24le": 3}


def load(source):
    """Gotowe wagi albo źródło kompilowane w pamięci. Źródło nie trafia do strony."""
    source = Path(source)
    suffix = source.suffix.lower()
    if suffix == ".safetensors":
        raw = source.read_bytes()
    elif suffix == ".aim":
        from aim_lang.records.extensions import compile_pair, source_kind
        from aim_lang.frames.program import frame_source
        text = source.read_text("utf-8-sig")
        if source_kind(text) == "record":
            raw = compile_pair(text, source.parent)[0]
        elif not source_kind(text) and frame_source(source):
            from aim_lang.frames.compiler import compile_frames
            raw = compile_frames(text, source.parent)[0]
        else:
            raise ValueError("aim pack obsługuje programy frame oraz record z jedną ramką.")
    else:
        raise ValueError("Podaj program .aim albo .safetensors.")
    kind = metadata(raw, ".safetensors").get("aim.kind")
    if kind == "decide":
        from aim_lang.records.extensions import Artifact
        return raw, Artifact(raw, ".safetensors")
    if kind not in ("frames", "record"):
        raise ValueError("aim pack obsługuje programy frame oraz record z jedną ramką.")
    return raw, FrameProgram(raw, ".safetensors")


def fields(raw, width):
    """Opis pól pochodzi z pliku, więc sprawdź każdy typ i rozmiar przed budową formularza."""
    try:
        meta = metadata(raw, ".safetensors")
        layout = json.loads(meta.get("aim.layout", "null"))
        measures = {}
        if "aim.measures" in meta or meta.get("aim.format") == "18":
            from aim_lang.records.values import record_layout
            schema = record_layout(meta)
            layout = {name: layout[name] for name in schema.fields}
            measures = schema.measures
    except RecursionError as error:
        raise ValueError("Uszkodzony opis pól rekordu.") from error
    if layout is None:
        return [dict(name="Bajty wejścia", bytes=1, count=width, shape=str(width))]
    result, end = [], 0
    for name, f in layout.items() if isinstance(layout, dict) else [("", None)]:
        shape = f.get("shape") if isinstance(f, dict) else None
        size = SIZES.get(str(f.get("element"))) if isinstance(shape, list) else None
        if (size is None or any(type(n) is not int or n < 1 for n in shape)
                or type(f.get("offset")) is not int or f["offset"] != end
                or type(f.get("size")) is not int or f["size"] != math.prod(shape) * size):
            raise ValueError("Uszkodzony lub nieobsługiwany opis pól rekordu.")
        end += f["size"]
        result.append(dict(name=name, bytes=size, count=math.prod(shape), shape=" × ".join(map(str, shape))))
        if f["element"] == "i16le":
            result[-1]["signed"] = True
        if name in measures:
            result[-1].update(measures[name])
            if "units" in measures[name]:
                # Nawet jednostka "__proto__" pozostaje zwykłym napisem w skrypcie HTML.
                result[-1]["units"] = list(measures[name]["units"].items())
    if end != width:
        raise ValueError("Opis pól nie zgadza się z szerokością rekordu.")
    return result


def examples(path, width, layout=None, *, run=None, built=False):
    """Wejścia z pliku testów. Przez run porównaj też odpowiedzi modelu z oczekiwanymi.

    Puste wiersze są pomijane. built oznacza gotowe wagi, które mogą być starsze od programu.
    """
    rows, wrong = [], []
    for number, line in enumerate(Path(path).read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        try:
            data, expected, label = _parse_case(line, number, layout)
            if len(data) != width:
                raise ValueError(f"Program wymaga {width} bajtów, podano {len(data)}.")
        except ValueError as error:
            raise ValueError(f"{path}, wiersz {number}: {error}") from error
        rows.append(list(data))
        if run and len(rows) <= MAX_EXAMPLES and (actual := run(data)) != expected:
            wrong.append(f"{path}, wiersz {number}: Wejście {label}. Test oczekuje {_describe(expected)}, "
                         f"model podaje {_describe(actual)}{_text_difference(expected, actual)}.")
    if not 1 <= len(rows) <= MAX_EXAMPLES:
        raise ValueError(f"Podaj od 1 do {MAX_EXAMPLES} przykładów.")
    if wrong:
        advice = ("Po zmianie programu powtórz aim build. Jeśli model jest aktualny, popraw test."
                  if built else "Popraw program albo test.")
        raise ValueError(f"{wrong[0]} Niezgodne odpowiedzi: {len(wrong)} z {len(rows)}. "
                         f"Nie zapisano pliku HTML. {advice}")
    return np.array(rows, np.uint8)


def samples(width, count=CHECKS):
    """Ten sam przepis ma sample() na stronie. Tylko małe liczby całkowite."""
    result = np.zeros((count, width), np.uint8)
    for k in range(count):
        r = (k * 7919 + 13) % 65521
        for i in range(width):
            r = (r * 171 + 11213) % 65521
            result[k, i] = (r % 256, r % 4, r % 256 if r % 97 < 20 else 0, 48 + r % 10)[k % 4]
    return result


def fnv(values):
    h = 2166136261
    for value in values:
        h = (h ^ value) * 16777619 & 0xFFFFFFFF
    return h


def digest(output, length, status):
    """FNV-1a z całego wiersza wyjścia, długości i statusu."""
    return [fnv((*row.tolist(), int(n) & 255, int(n) >> 8, int(code)))
            for row, n, code in zip(output, length, status)]


def page(source, *, title=None, cases=None):
    from .page_sequence import sequential, page as seq_page
    if sequential(Path(source)):
        if cases is not None:
            raise ValueError("--examples wymaga ramki o stałym układzie pól.")
        return seq_page(Path(source), title)
    raw, program = load(source)
    built = Path(source).suffix.lower() != ".aim"
    meta = metadata(raw, ".safetensors")
    layout = None
    if cases is not None and meta.get("aim.kind") in ("record", "decide"):
        from aim_lang.records.values import record_layout
        layout = record_layout(meta)
    if getattr(program, "kind", None) == "decide":
        from .page_decide import decision_page
        return decision_page(raw, program, title or Path(source).stem, cases, built=built, layout=layout)
    module, spec = compile_plan(program.plan, program.networks)
    shown = (np.zeros((0, program.width), np.uint8) if cases is None else
             examples(cases, program.width, layout, run=_frame_runner(program), built=built))
    rows = np.concatenate([shown, samples(program.width)])
    parts = np.array_split(rows, -(-len(rows) // program.limit))
    output, length, status = map(np.concatenate, zip(*(program.run(p) for p in parts)))
    data = dict(spec, fields=fields(raw, program.width), examples=shown.tolist(), checks=CHECKS,
                want=digest(output, length, status), sum=fnv(module),
                wasm=base64.b64encode(module).decode())
    action = meta.get("aim.action")
    if action:
        data["action"] = json.loads(action)
    title = title or Path(source).stem
    # „<” w JSON nie może zamknąć elementu script, także w nazwie pola.
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    before, after = TEMPLATE.split("@DATA@")
    distinct = len(np.unique(np.column_stack([output, length, status]), axis=0))
    text = before.replace("@TITLE@", html.escape(title)) + body + after
    return text, dict(module_bytes=len(module), checks=len(rows), distinct=distinct,
                      sha256=program.digest)


def create(source, output=None, *, title=None, cases=None):
    output = Path(output) if output else Path(source).with_suffix(".html")
    if output.suffix.lower() != ".html":
        raise ValueError("Plik wynikowy musi mieć rozszerzenie .html.")
    text, report = page(source, title=title, cases=cases)
    data = text.encode("utf-8")         # błąd kodowania ma wystąpić przed utworzeniem pliku
    try:
        file = output.open("xb")
    except FileExistsError as error:
        raise ValueError(f"Plik {output} już istnieje. Podaj inną nazwę w -o.") from error
    try:
        with file:
            file.write(data)
    except BaseException:
        output.unlink(missing_ok=True)  # usuwa tylko plik utworzony przed chwilą powyżej
        raise
    return dict(output=str(output), bytes=len(data), **report)


def register(commands):
    parser = commands.add_parser("pack", help="Zapisz program jako jeden plik HTML do przeglądarki")
    parser.add_argument("source", type=Path, nargs="?", metavar="PROGRAM", help="Plik .aim, .safetensors lub wiązanie .json")
    parser.add_argument("--from-csv", type=Path, metavar="DANE.csv", help="Zbuduj pomocnika do porównania dwóch kolumn")
    parser.add_argument("--key", help="Unikalny identyfikator wiersza")
    parser.add_argument("--before", help="Kolumna referencyjna")
    parser.add_argument("--after", help="Kolumna ze zmienioną wartością")
    parser.add_argument("--delimiter", choices=(",", ";"), help="Separator CSV, domyślnie przecinek")
    parser.add_argument("--wizard", action="store_true", help="Wybierz kolumny w terminalu")
    parser.add_argument("--confirm", metavar="KOD", help="Sprawdź, czy paczka odpowiada podglądowi")
    parser.add_argument("--include", action="append", metavar="ID", help="Źródło asystenta lub wiązania do publikacji, powtórz dla każdego ID")
    parser.add_argument("--preview", action="store_true", help="Sprawdź zakres danych przed zapisem")
    parser.add_argument("--tolerance", type=int, help="Próg drugiej wersji reguły w trybie obserwacji")
    parser.add_argument("--html", action="store_true", help="Format wyniku. Na razie jedyny, więc domyślny")
    parser.add_argument("-o", "--output", type=Path, metavar="PLIK.html", help="Domyślnie PROGRAM.html")
    parser.add_argument("--title", help="Nagłówek strony, domyślnie nazwa programu")
    parser.add_argument("--examples", type=Path, metavar="TESTY.csv",
                        help="Sprawdź odpowiedzi i umieść w pliku wejścia z testów jako gotowe przykłady")
    parser.add_argument("--json", action="store_true", help="Wypisz raport JSON")


def command(args):
    if getattr(args, "confirm", None) is not None:
        raise ValueError("--confirm dotyczy tylko paczki asystenta.")
    if args.from_csv:
        from .table import command as table_command
        return table_command(args)
    if not args.source or any(x is not None for x in (args.key, args.before, args.after, args.tolerance, args.delimiter)) or args.wizard or args.preview:
        raise ValueError("Podaj program albo użyj --from-csv DANE.csv z opcjami tabeli.")
    report = create(args.source, args.output, title=args.title, cases=args.examples)
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    elif report.get("kind") == "sequential":
        print(f"{report['output']} · {report['bytes']} B · program sekwencyjny · {report['states']} stanów")
    else:
        print(f"{report['output']} · {round(report['bytes'] / 1024)} KB, kontrola przy starcie: "
              f"wejść {report['checks']}, różnych wyników {report['distinct']}")
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>@TITLE@</title>
<style>
:root{color-scheme:light dark;--bg:#f5f7f6;--card:#fff;--ink:#17211f;--soft:#52615d;--line:#7f918b;--accent:#0b6b57;--on:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#0d1315;--card:#151d20;--ink:#e8f0ed;--soft:#a3b3ae;--line:#5f737c;--accent:#76e0c1;--on:#0d1315}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.5 system-ui,sans-serif}
main{max-width:760px;margin:auto;padding:28px 18px 48px}
h1{font-size:32px;line-height:1.2;margin:0 0 20px;overflow-wrap:anywhere}
h2{font-size:20px;margin:0 0 8px}p{margin:0}
.soft{color:var(--soft);font-size:15px}
form{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:16px}
form>div{min-width:0}.wide{grid-column:1/-1}
label{display:block;font-weight:600;overflow-wrap:anywhere}label span{font-weight:400;color:var(--soft);font-size:15px}
input,textarea,select,button{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:8px;min-height:44px;padding:8px 12px}
input,textarea{width:100%;margin-top:4px}textarea{font-family:ui-monospace,Consolas,monospace;font-size:15px;resize:vertical}
.top{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.top select{min-height:36px;padding:4px 8px;font-size:15px}
.measure{display:flex;align-items:end;gap:6px}.measure input{min-width:0}.measure select{max-width:52%}
.conversion{margin-top:4px;overflow-wrap:anywhere}
button{background:var(--accent);border-color:var(--accent);color:var(--on);font-weight:600;padding:0 22px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
#result{margin:0 0 24px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:0;font:inherit;font-size:19px}
#raw{margin-top:12px;overflow-wrap:anywhere}
.examples{margin-bottom:18px}#check{margin-top:18px}
</style>
</head>
<body>
<main>
<h1>@TITLE@</h1>
<noscript><style>#result{display:none}</style><p>Ta strona wymaga włączonego JavaScriptu.</p></noscript>
<p class="examples" id="examples" hidden><label for="example">Gotowy przykład</label> <select id="example"></select></p>
<section id="result" aria-label="Wynik"><div role="status" aria-live="polite"><h2 id="head">Uruchamiam program…</h2><pre id="text"></pre></div><p id="raw" class="soft"></p></section>
<form id="form" novalidate></form>
<p id="check" class="soft"></p>
</main>
<script>
'use strict';
const data=@DATA@;
const $=id=>document.getElementById(id);
let engine=null,memory;

function node(tag,text,cls){const e=document.createElement(tag);if(text)e.textContent=text;if(cls)e.className=cls;return e;}
function show(head,text,raw){$('head').textContent=head;$('text').textContent=text||'';$('raw').textContent=raw||'';}
function execute(row){
  if(data.policy)return decide(row);
  memory.set(row,0);
  const r=engine.run();
  return {output:memory.slice(data.at,data.at+data.output),length:r&65535,status:r>>>16};
}
// Te same wejścia policzył oryginalny program podczas pakowania.
function sample(k){
  const x=new Uint8Array(data.input);
  let r=(k*7919+13)%65521;
  for(let i=0;i<x.length;i++){r=(r*171+11213)%65521;x[i]=[r%256,r%4,r%97<20?r%256:0,48+r%10][k%4];}
  return x;
}
function fnv(list){let h=2166136261;for(const v of list)h=Math.imul(h^v,16777619)>>>0;return h;}
const digest=a=>fnv([...a.output,a.length&255,a.length>>8,a.status]);
function verify(){
  let bad=0;
  data.want.forEach((w,k)=>{bad+=digest(execute(k<data.examples.length?data.examples[k]:sample(k-data.examples.length)))!==w;});
  return bad;
}

// Skale to potęgi dziesiątki. Przesuwamy przecinek w napisie bez zaokrąglania.
function measure(f,i,box,label,field,hint){
  const units=new Map(f.units),picker=node('select'),line=node('div','','measure');
  const converted=node('p','','soft conversion');
  converted.id='c'+i;field.setAttribute('aria-describedby',converted.id);
  field.inputMode=f.low<0?'text':'decimal';
  picker.id='u'+i;picker.setAttribute('aria-label',f.name+': jednostka');
  for(const name of units.keys())picker.append(new Option(name,name));
  line.append(field);
  if(units.size>1)line.append(picker);
  box.append(label,line,converted);$('form').append(box);
  let unit;
  const places=u=>String(units.get(u)).length-1;
  function display(n,u){
    const p=places(u),t=String(Math.abs(n)).padStart(p+1,'0');
    const tail=t.slice(t.length-p).replace(/0+$/,'');
    return (n<0?'-':'')+t.slice(0,t.length-p)+(tail?','+tail:'');
  }
  const range=()=>display(f.low,unit)+'…'+display(f.high,unit)+' '+unit;
  function choose(u){
    unit=picker.value=u;
    hint.textContent=' · '+range();
  }
  function parse(){
    const text=field.value.trim();
    if(text.length>64||!(/^-?(?:0|[1-9][0-9]*)(?:[.,][0-9]+)?$/).test(text))
      throw Error(f.name+': podaj liczbę od '+display(f.low,unit)+' do '+display(f.high,unit)+' '+unit+'.');
    const [whole,fraction='']=text.split(/[.,]/),p=places(unit);
    if(/[1-9]/.test(fraction.slice(p)))
      throw Error(f.name+': najmniejszy krok to '+display(1,unit)+' '+unit+'.');
    const n=Number(whole+fraction.slice(0,p).padEnd(p,'0'));
    if(!Number.isSafeInteger(n)||n<f.low||n>f.high)throw Error(f.name+': dozwolony zakres to '+range()+'.');
    return n;
  }
  function read(){
    converted.textContent='';
    const n=parse(),other=unit===f.unit?[...units.keys()].find(u=>u!==unit):f.unit;
    if(other)converted.textContent='= '+display(n,other)+' '+other;
    return Array.from({length:f.bytes},(_,j)=>(n >>> (8*j))&255);
  }
  function write(b){
    const n=b.reduceRight((v,x)=>256*v+x,0);
    choose(f.unit);
    field.value=display(f.signed&&n>=32768?n-65536:n,unit);
  }
  // Najpierw przelicz dotychczasową wartość, dopiero potem odśwież wynik.
  picker.oninput=e=>e.stopPropagation();
  picker.onchange=()=>{
    try{
      if(field.value.trim())field.value=display(parse(),picker.value);
      choose(picker.value);update();
    }catch(e){picker.value=unit;show('Nie zmieniono jednostki',e.message+' Popraw lub wyczyść pole.');}
  };
  choose(f.unit);
  return {read,write};
}

const inputs=data.fields.map((f,i)=>{
  const box=node('div'),label=node('label',f.name),min=f.low??(f.signed?-32768:0),max=f.high??(f.signed?32767:256**f.bytes-1),many=f.count>1||f.shape!=='';
  label.htmlFor='f'+i;
  const hint=node('span');label.append(hint);
  // Jednowierszowe pole zamienia wklejony koniec wiersza na spację, czyli zmienia dane.
  const field=node(many&&(f.bytes===1||f.count>12)?'textarea':'input');
  field.id='f'+i;field.autocomplete='off';field.spellcheck=false;
  const invalid=on=>{if(on)field.setAttribute('aria-invalid','true');else field.removeAttribute('aria-invalid');};
  if(f.scale)return {...measure(f,i,box,label,field,hint),invalid,size:f.bytes};
  let mode=null;
  if(many){
    box.className='wide';field.rows=f.count>12?Math.min(6,Math.ceil(f.count/16)+1):1;
    const top=node('div','','top');top.append(label);
    if(f.bytes===1){
      mode=node('select');mode.id='m'+i;mode.setAttribute('aria-label',f.name+': sposób wpisywania');
      mode.append(new Option('liczby','n'),new Option('tekst','t'));top.append(mode);
    }
    box.append(top,field);
  }else{field.inputMode=f.signed?'text':'numeric';box.append(label,field);}
  $('form').append(box);
  function numbers(){
    if(f.domain&&field.value.trim()==='')return Array(f.bytes).fill(0);
    const list=field.value.trim()?field.value.trim().split(/[\s,;]+/):[];
    if(list.length!==f.count||!list.every(v=>(f.signed?/^-?\d{1,8}$/:/^\d{1,8}$/).test(v)&&Number(v)>=min&&Number(v)<=max))
      throw Error(f.name+': podaj '+(f.count===1?'liczbę całkowitą':f.count+' liczb całkowitych')+' od '+min+' do '+max+'.');
    return list.flatMap(v=>Array.from({length:f.bytes},(_,j)=>(Number(v) >>> (8*j))&255));
  }
  function text(){
    const b=[...new TextEncoder().encode(field.value)];
    if(b.length>f.count)throw Error(f.name+': tekst zajmuje '+b.length+' bajtów, a mieści się '+f.count+'.');
    return b.concat(Array(f.count-b.length).fill(0));   // reszta pola to zera
  }
  const read=()=>mode&&mode.value==='t'?text():numbers();
  // setupUnknowns pokazuje dziedzinę pola opcjonalnego pod kontrolką.
  const describe=()=>{hint.textContent=f.domain?'':mode&&mode.value==='t'?' · tekst, bajtów UTF-8 do '+f.count:
    !many?' · '+min+'–'+max:' · '+(f.count===1?'liczba':'liczby: '+f.shape+',')+' '+min+'–'+max;};
  const write=b=>{
    if(mode)mode.value='n';
    describe();
    field.value=Array.from({length:f.count},(_,k)=>b.slice(k*f.bytes,(k+1)*f.bytes).reduceRight((v,x)=>256*v+x,0)).map(x=>f.signed&&x>=32768?x-65536:x).join(' ');
  };
  let last='n';describe();
  if(mode)mode.onchange=()=>{
    const next=mode.value,old=field.value;mode.value=last;
    try{
      const b=last==='t'||old.trim()?read():Array(f.count).fill(0);
      if(next==='t'){
        let end=b.length;while(end&&!b[end-1])end--;
        const s=readable(new Uint8Array(b.slice(0,end)));
        field.value=s===null?'':s;
        // Przeglądarka może zmienić znaki, np. końce wierszy. Dane muszą zostać te same.
        if(s===null||text().join()!==b.join())throw Error(f.name+': tych liczb nie da się pokazać jako tekst. Najpierw wyczyść pole.');
      }else write(b);
      mode.value=last=next;describe();update();
    }catch(e){mode.value=last;field.value=old;show('Nie zmieniono sposobu wpisywania',e.message);}
  };
  return {read,write:b=>{write(b);last='n';},invalid,size:f.count*f.bytes};
});

function fill(row){let at=0;for(const i of inputs){i.write(row.slice(at,at+i.size));at+=i.size;}}
function readable(bytes){
  try{
    const s=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes);
    return /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]/.test(s)?null:s;
  }catch(e){return null;}
}
function update(){
  if(!engine)return;
  const row=[];let problem='';
  for(const i of inputs){
    try{row.push(...i.read());i.invalid(false);}
    catch(e){i.invalid(true);problem=problem||e.message;}
  }
  if(problem)return show('Popraw dane',problem);
  if(data.policy)return displayDecision(row);
  const a=execute(row),bytes=a.output.slice(0,a.length),s=readable(bytes);
  if(a.status)return show('Program odrzucił te dane','','Status '+a.status+'.');
  if(data.action){
    const params=Object.keys(data.action.params);
    if(a.length===1&&bytes[0]===1)return show('Propozycja',data.action.name+' ('+params.join(', ')+')','Podgląd. Nie wykonano działania.');
    if(a.length===1&&params[bytes[0]-2])return show('Potrzebna informacja','Sprawdź pole '+params[bytes[0]-2]+'.');
    return show('Brak propozycji','');
  }
  if(!a.length)return show('Wynik jest pusty','Dla tych danych program niczego nie wypisał.');
  // Jeden bajt może być liczbą albo znakiem i strona nie wie, co miał na myśli autor.
  if(a.length===1)return show('Wynik',s===null||!s.trim()?String(bytes[0]):'Liczba '+bytes[0]+' lub znak „'+s+'”');
  if(s===null||!s.trim())return show('Wynik',[...bytes].join(' '),'Liczba bajtów: '+a.length+'.');
  show('Wynik',s,'Jako liczby: '+[...bytes].join(' '));
}
$('form').oninput=()=>{$('example').value='';update();};
$('form').onsubmit=e=>{e.preventDefault();update();};

(async()=>{
  try{
    const code=Uint8Array.from(atob(data.wasm),c=>c.charCodeAt(0));
    // Próby nie dotykają każdej wagi. Uszkodzony plik wykrywa dopiero suma całego modułu.
    if(fnv(code)!==data.sum)throw Error('Plik jest uszkodzony. Pobierz go jeszcze raz.');
    engine=(await WebAssembly.instantiate(code)).instance.exports;memory=new Uint8Array(engine.memory.buffer);
    const bad=verify();
    if(bad)throw Error('Wyniki różnią się od oryginału w '+bad+' z '+data.want.length+' prób.');
    $('check').textContent='Kontrola przy starcie: '+data.want.length+' prób zgodnych ze spakowanym modelem. Obliczenia wykonuje to urządzenie, strona niczego nie wysyła.';
    if(data.examples.length){
      $('examples').hidden=false;
      $('example').append(new Option('Własne dane',''));
      data.examples.forEach((_,i)=>$('example').append(new Option('Przykład '+(i+1),i)));
      $('example').value='0';
      $('example').onchange=()=>{const k=$('example').value;if(k!=='')fill(data.examples[k]);update();};
    }
    fill(data.examples[0]||new Uint8Array(data.input));
    if(data.policy)setupUnknowns();
    if(!data.examples.length&&data.fields.some(f=>f.low!==undefined)){
      data.fields.forEach((f,i)=>{if(f.low!==undefined)$('f'+i).value='';});
      show('Uzupełnij dane','Wpisz wartości w podanych zakresach.');
    }else update();
    document.documentElement.dataset.ready=data.want.length;
  }catch(e){engine=null;show('Nie można uruchomić programu','Sprawdź plik, zaktualizuj przeglądarkę albo użyj innej.','Szczegóły: '+e.message);}
})();
</script>
</body>
</html>
"""
